"""第三轮 F 组替代协议：强制答案提示下的思考模型打分。

这是**替代协议**，不是 Qwen3.5 原生思考边界协议。原 `round3_score.py` 的
thinking 模式要求生成中自然出现 `</think`/`<channel|>` 边界；Qwen3.5-4B
在 256 token 内没有出现该边界，原协议因此标为不兼容。本脚本不改原文件，
只做一份显式标注的替代实验：

1. 用原生 chat template 开启思考，原提示末尾（`<think>` 之后）追加固定
   字符串 `\n\nFinal answer (Yes or No):`；
2. 对“原提示 + 固定提示”的完整序列再做一次前向；
3. 在固定提示后的答案起点用 FP32 计算 `log P(Yes) - log P(No)`。

同时记录 greedy 生成是否自然出现思考边界、是否耗尽 256 token 预算。生成
的思考内容**不进入**打分序列；打分只依赖原提示与固定提示。所有输出标注
`schema=round3-scores-thinking-alt-v1`、`protocol=thinking-alt`，不得与
原生 thinking 分数混表。

输入只读证据文件的 query/history/候选原文；不读 qrels。分片、断点续跑与
原子写和 `round3_score.py` 一致。
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import REPO, dump, fingerprint, sha
from methods.round3_prompts import build_prompt, fit_prompt, prompt_sha

SCHEMA = 'round3-scores-thinking-alt-v1'
PROTOCOL = 'thinking-alt'
FORCED_CUE = '\n\nFinal answer (Yes or No):'
THINKING_MARKERS = ('</think', '<channel|>', '</analysis>')
DEFAULT_DOMAINS = ['biology', 'earth_science', 'economics', 'hardware', 'law',
                   'medicalsciences', 'politics', 'psychology', 'robotics',
                   'sustainable_living', 'drones']


def load_config(path):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {'schema': 'round3-placeholder', 'domains': DEFAULT_DOMAINS,
            'models': {}, 'score': {}}


def config_sha(path):
    path = Path(path)
    return sha(path) if path.exists() else fingerprint(load_config(path))


def domain_list(cfg, requested):
    return list(requested) if requested else list(cfg.get('domains') or DEFAULT_DOMAINS)


def gpu_snapshot():
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,uuid',
             '--format=csv,noheader'], text=True, timeout=20)
    except Exception as error:  # pragma: no cover - diagnostic only
        text = f'unavailable: {error}'
    return {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'nvidia_smi': text}


def git_sha():
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True,
            timeout=20, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def load_model(key, device='cuda'):
    """固定走 src/data/round3_models.load。"""
    from data.round3_models import load as round3_load
    torch, tokenizer, model, meta = round3_load(key, device=device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    return torch, tokenizer, model, meta


def _padded(tokenizer, token_lists, device):
    batch = tokenizer.pad({'input_ids': token_lists}, padding=True,
                          return_tensors='pt')
    return {k: v.to(device) for k, v in batch.items()}


def _topic_hash(topic):
    return int(hashlib.sha256(topic.encode('utf-8')).hexdigest(), 16)


def assigned(topic, shard, shards):
    return _topic_hash(topic) % shards == shard


def _final_path(root, model, domain, split):
    return Path(root) / 'scores-thinking-alt' / model / 'first' / domain / f'{split}.json'


def _shard_path(root, model, domain, split, shard, shards):
    return (Path(root) / 'scores-thinking-alt' / model / 'first' / domain /
            f'shard-{shard}-of-{shards}.{split}.json')


def _evidence_path(root, domain, split):
    return Path(root) / 'evidence' / domain / f'{split}.json'


def _candidate_items(topic, max_items=None):
    """只取首块协议的前 30 篇；只读 query/history/first_text。"""
    query = topic.get('query', '')
    history = topic.get('history') or ''
    items = []
    for candidate in topic.get('candidates') or []:
        doc = candidate.get('doc_id')
        text = candidate.get('first_text')
        if doc is None or not isinstance(text, str) or not text:
            continue
        items.append({'doc_id': str(doc), 'passage': text,
                      'query': query, 'history': history})
        if max_items and len(items) >= max_items:
            break
    return items


def _find_boundary(tokenizer, generated_ids):
    pieces = [tokenizer.decode([token], skip_special_tokens=False)
              for token in generated_ids]
    text = ''.join(pieces)
    for marker in THINKING_MARKERS:
        position = text.find(marker)
        if position >= 0:
            return marker, text[position:position + 200]
    return None, text[-200:]


class AltScorer:
    def __init__(self, torch, tokenizer, model, args):
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.args = args
        self.device = next(model.parameters()).device
        self.max_tokens = args.max_input_tokens
        self.cue_ids = [int(i) for i in tokenizer.encode(FORCED_CUE,
                                                         add_special_tokens=False)]
        self.label_ids = {}
        self.label_errors = {}
        for label in ('Yes', 'No'):
            text = ' ' + label
            ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
            self.label_ids[label] = ids
            if len(ids) != 1:
                self.label_errors[label] = f'label_not_single_token:{ids}'

    def _is_oom(self, error):
        return (isinstance(error, self.torch.cuda.OutOfMemoryError)
                or 'out of memory' in str(error).lower())

    def _generate(self, prompts):
        self.tokenizer.padding_side = 'left'
        inputs = _padded(self.tokenizer, [p['input_ids'] for p in prompts], self.device)
        width = inputs['input_ids'].shape[1]
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs, do_sample=False,
                max_new_tokens=self.args.max_thinking_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id)
        eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple, set)) else [eos])
        eos_ids.discard(None)
        records = []
        for row, prompt in enumerate(prompts):
            generated = outputs[row, width:].tolist()
            stops = [i for i, token in enumerate(generated) if token in eos_ids]
            eos_hit = bool(stops)
            if stops:
                generated = generated[:stops[0]]
            marker, tail = _find_boundary(self.tokenizer, generated)
            records.append({
                'thought_tokens': len(generated),
                'natural_boundary': marker is not None,
                'boundary_marker': marker,
                'budget_exhausted': len(generated) >= self.args.max_thinking_tokens,
                'eos_hit': eos_hit,
                'thought_tail': tail if marker is None else None,
            })
        return records

    def _forward_scores(self, prompts):
        """在固定提示后的答案起点做 FP32 条件概率比较。"""
        seqs, starts, valid = [], [], []
        for prompt in prompts:
            seq = prompt['input_ids'] + self.cue_ids
            if self.tokenizer.decode(seq) != prompt['text'] + FORCED_CUE:
                valid.append(('cue_boundary_unverified', None))
                continue
            for label in ('Yes', 'No'):
                if self.label_errors.get(label):
                    valid.append((self.label_errors[label], None))
                    break
                if self.tokenizer.decode(seq + self.label_ids[label]) != \
                        prompt['text'] + FORCED_CUE + ' ' + label:
                    valid.append((f'label_boundary_unverified:{label}', None))
                    break
            else:
                valid.append((None, seq))
                seqs.append(seq)
                starts.append(len(prompt['input_ids']) + len(self.cue_ids) - 1)
        values = [None] * len(prompts)
        if not seqs:
            return values, valid
        self.tokenizer.padding_side = 'right'
        inputs = _padded(self.tokenizer, seqs, self.device)
        positions = (inputs['attention_mask'].cumsum(-1) - 1).clamp_min(0)
        inputs['position_ids'] = positions.masked_fill(
            inputs['attention_mask'] == 0, 0)
        with self.torch.inference_mode():
            try:
                logits = self.model(**inputs).logits
            except TypeError:
                inputs.pop('position_ids', None)
                logits = self.model(**inputs).logits
        mask = inputs['attention_mask']
        width = logits.shape[1]
        out = []
        for row, start in zip(range(len(seqs)), starts):
            length = int(mask[row].sum())
            first_real = width - length
            begin = first_real + start
            values_logits = logits[row, begin, :].float()
            logp = self.torch.log_softmax(values_logits, dim=-1)
            yes = self.label_ids['Yes'][0]
            no = self.label_ids['No'][0]
            out.append(float(logp[yes] - logp[no]))
        index = 0
        for position, (reason, seq) in enumerate(valid):
            if seq is not None:
                values[position] = out[index]
                index += 1
        return values, valid

    def run_items(self, items):
        prompts, flags = [], []
        for item in items:
            prompt, trunc = fit_prompt(
                self.tokenizer, {'query': item['query'], 'history': item['history']},
                item['passage'], thinking=True, template='native',
                max_tokens=self.max_tokens)
            prompts.append(prompt)
            flags.append(trunc)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]['input_ids']))
        sorted_prompts = [prompts[i] for i in order]
        generated = [None] * len(prompts)
        batch = max(1, int(self.args.batch_size))
        index = 0
        while index < len(sorted_prompts):
            chunk = sorted_prompts[index:index + batch]
            try:
                records = self._generate(chunk)
            except Exception as error:
                if not self._is_oom(error):
                    raise
                self.torch.cuda.empty_cache()
                gc.collect()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            for offset, record in enumerate(records):
                generated[index + offset] = record
            index += len(chunk)
        scores, validity = self._forward_scores(sorted_prompts)
        result = [None] * len(prompts)
        for slot, original in enumerate(order):
            record = dict(generated[slot] or {})
            reason, _ = validity[slot]
            score = scores[slot]
            parse_ok = score is not None and reason is None
            record.update({
                'score': score,
                'parse_ok': parse_ok,
                'reason': reason,
                'forced_cue': FORCED_CUE,
                'forced_cue_sha': hashlib.sha256(FORCED_CUE.encode('utf-8')).hexdigest(),
                'prompt_tokens': len(prompts[original]['input_ids']),
                'cue_tokens': len(self.cue_ids),
                'truncated': bool(flags[original].get('history_truncated') or
                                  flags[original].get('passage_truncated') or
                                  flags[original].get('query_truncated')),
                'truncation': flags[original],
                'input_sha': fingerprint(prompts[original]['input_ids']),
            })
            result[original] = record
        return result


def _header(args, cfg, model_meta, evidence_path, domain):
    return {
        'schema': SCHEMA,
        'model': args.model,
        'model_meta': model_meta,
        'protocol': PROTOCOL,
        'thinking': True,
        'alternative_protocol': True,
        'domain': domain,
        'split': args.split,
        'config_sha': config_sha(args.config),
        'prompt_sha': prompt_sha('native'),
        'evidence_sha': sha(evidence_path),
        'forced_cue': FORCED_CUE,
        'forced_cue_sha': hashlib.sha256(FORCED_CUE.encode('utf-8')).hexdigest(),
        'max_input_tokens': args.max_input_tokens,
        'max_thinking_tokens': args.max_thinking_tokens,
        'limit': args.limit,
        'max_items': args.max_items,
        'sample': bool(args.limit or args.max_items),
        'code_sha': os.environ.get('ROUND3_CODE_SHA') or git_sha(),
        'gpu': gpu_snapshot(),
    }


def _compatible(payload, header):
    keys = ('schema', 'model', 'protocol', 'thinking', 'domain', 'split',
            'config_sha', 'prompt_sha', 'evidence_sha', 'forced_cue_sha',
            'label_tokens', 'max_input_tokens', 'max_thinking_tokens',
            'limit', 'max_items')
    return all(payload.get(key) == header.get(key) for key in keys)


def _write_payload(path, header, topics, stats):
    payload = {**header, 'topics': dict(sorted(topics.items())), 'stats': stats}
    dump(path, payload)


def _zero_topic():
    return {'scores': {}, 'records': {}, 'input_sha': None, 'prompt_tokens': 0,
            'seconds': 0.0, 'parse_ok': True, 'failures': {},
            'thought_tokens': 0, 'budget_exhausted': 0,
            'natural_boundary': 0}


def _absorb_topic(topic_output, items, records):
    topic_output['prompt_tokens'] = max(
        [topic_output['prompt_tokens']] + [r['prompt_tokens'] for r in records])
    topic_output['seconds'] += sum(r.get('seconds', 0.0) for r in records)
    for item, record in zip(items, records):
        doc = item['doc_id']
        topic_output['scores'][doc] = record['score']
        topic_output['records'][doc] = record
        topic_output['thought_tokens'] += int(record.get('thought_tokens') or 0)
        topic_output['budget_exhausted'] += int(bool(record.get('budget_exhausted')))
        topic_output['natural_boundary'] += int(bool(record.get('natural_boundary')))
        if not record['parse_ok']:
            topic_output['parse_ok'] = False
            topic_output['failures'][doc] = record.get('reason') or 'score_failed'
        if record['input_sha']:
            topic_output['input_sha'] = record['input_sha']
    return topic_output


def run_domain(args, cfg, scorer, domain):
    if scorer.torch.cuda.is_available():
        scorer.torch.cuda.reset_peak_memory_stats()
    evidence_path = _evidence_path(args.output_root, domain, args.split)
    if not evidence_path.exists():
        print(f'MISSING evidence {evidence_path}', flush=True)
        return None
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    source = evidence.get('topics') or {}
    rows = {}
    for topic, value in source.items():
        if isinstance(value, dict):
            rows[topic] = {'query': value.get('query', ''),
                           'history': value.get('history') or ''}
    all_topics = sorted(rows)
    if args.limit:
        all_topics = all_topics[:args.limit]
    topics = [t for t in all_topics if assigned(t, args.shard, args.shards)]
    header = _header(args, cfg, scorer.model_meta, evidence_path, domain)
    header['label_tokens'] = {k: list(v) for k, v in scorer.label_ids.items()}
    header['label_errors'] = dict(scorer.label_errors)
    header['thinking_markers'] = list(THINKING_MARKERS)
    final = _final_path(args.output_root, args.model, domain, args.split)
    if args.resume and final.exists():
        payload = json.loads(final.read_text(encoding='utf-8'))
        if _compatible(payload, header) and set(payload.get('topics') or {}) == set(all_topics):
            print(f'RESUME complete {final}', flush=True)
            return final
    target = (_final_path(args.output_root, args.model, domain, args.split)
              if args.shards == 1 else
              _shard_path(args.output_root, args.model, domain, args.split,
                          args.shard, args.shards))
    done = {}
    if args.resume and target.exists():
        old = json.loads(target.read_text(encoding='utf-8'))
        if _compatible(old, header):
            done = {k: v for k, v in (old.get('topics') or {}).items()
                    if k in topics}
    stats = {'pairs': 0, 'failed': 0, 'seconds': 0.0, 'thought_tokens': 0,
             'budget_exhausted': 0, 'natural_boundary': 0}
    for topic in topics:
        if topic in done:
            stats['pairs'] += len(done[topic].get('scores') or {})
            stats['failed'] += len(done[topic].get('failures') or {})
            stats['thought_tokens'] += int(done[topic].get('thought_tokens') or 0)
            stats['budget_exhausted'] += int(done[topic].get('budget_exhausted') or 0)
            stats['natural_boundary'] += int(done[topic].get('natural_boundary') or 0)
            stats['seconds'] += float(done[topic].get('seconds') or 0.0)
            continue
        items = _candidate_items(source[topic], args.max_items)
        tick = time.perf_counter()
        if not items:
            output = _zero_topic()
            output['parse_ok'] = False
            output['failures']['_'] = 'empty_candidates'
        else:
            try:
                records = scorer.run_items(items)
            except Exception as error:
                if not scorer._is_oom(error):
                    raise
                scorer.torch.cuda.empty_cache()
                gc.collect()
                output = _zero_topic()
                output['parse_ok'] = False
                output['failures']['_'] = f'oom:{error}'
                output['seconds'] = time.perf_counter() - tick
                done[topic] = output
                _write_payload(target, header, done, {**stats, 'seconds':
                                                       time.perf_counter() - tick})
                continue
            elapsed = time.perf_counter() - tick
            share = elapsed / max(1, len(records))
            for record in records:
                record['seconds'] = share
            output = _absorb_topic(_zero_topic(), items, records)
            output['seconds'] = elapsed
        done[topic] = output
        stats['pairs'] += len(output['scores'])
        stats['failed'] += len(output['failures'])
        stats['thought_tokens'] += output['thought_tokens']
        stats['budget_exhausted'] += output['budget_exhausted']
        stats['natural_boundary'] += output['natural_boundary']
        stats['seconds'] += output['seconds']
        write_stats = {
            **stats,
            'peak_gpu_gb': scorer.torch.cuda.max_memory_allocated() / 1e9
            if scorer.torch.cuda.is_available() else 0.0,
        }
        _write_payload(target, header, done, write_stats)
        print(f'SCORED {args.model}/{domain}/{args.split} '
              f'{len(done)}/{len(topics)} {topic}', flush=True)
    if args.shards > 1 and set(done) == set(topics):
        merged = merge_shards(args, header, all_topics)
        if merged is not None:
            print(f'MERGED {merged}', flush=True)
        else:
            print(f'SHARD complete {target}; waiting for other shards', flush=True)
        return target
    return target


def merge_shards(args, header, expected_topics):
    folder = Path(args.output_root) / 'scores-thinking-alt' / args.model / 'first' / header['domain']
    shard_files = [folder / f'shard-{i}-of-{args.shards}.{args.split}.json'
                   for i in range(args.shards)]
    if not all(path.exists() for path in shard_files):
        return None
    topics = {}
    stats = {'pairs': 0, 'failed': 0, 'seconds': 0.0, 'thought_tokens': 0,
             'budget_exhausted': 0, 'natural_boundary': 0,
             'peak_gpu_gb': 0.0, 'shards': len(shard_files)}
    for path in shard_files:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not _compatible(payload, header):
            raise ValueError(f'分片 {path} 与当前配置不一致')
        overlap = set(topics) & set(payload.get('topics') or {})
        if overlap:
            raise ValueError(f'分片 topic 重叠: {sorted(overlap)[:3]}')
        topics.update(payload.get('topics') or {})
        value = payload.get('stats') or {}
        for key in ('pairs', 'failed', 'thought_tokens', 'budget_exhausted',
                    'natural_boundary'):
            stats[key] += int(value.get(key) or 0)
        stats['seconds'] += float(value.get('seconds') or 0.0)
        stats['peak_gpu_gb'] = max(stats['peak_gpu_gb'],
                                   float(value.get('peak_gpu_gb') or 0.0))
    if set(topics) != set(expected_topics):
        return None
    stats['gpu_hours'] = stats['seconds'] / 3600.0
    target = _final_path(args.output_root, args.model, header['domain'], args.split)
    _write_payload(target, header, topics, stats)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['valid', 'dev', 'fit'], default='valid')
    parser.add_argument('--domains', nargs='+')
    parser.add_argument('--limit', type=int, help='小样本：排序后的前 N 个 topic')
    parser.add_argument('--max-items', type=int, help='小样本：每 topic 最多 N 篇')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-thinking-tokens', type=int, default=256)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--config', type=Path, default=REPO / 'configs/round3.json')
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards, '分片编号必须小于分片总数'
    assert args.batch_size > 0 and args.max_thinking_tokens > 0
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    cfg = load_config(args.config)
    if args.max_input_tokens is None:
        score_cfg = cfg.get('score') or {}
        args.max_input_tokens = int(score_cfg.get('max_length', 4096))
    if not args.output_root.exists():
        raise FileNotFoundError(f'输出根不存在（须先建立 T）: {args.output_root}')
    torch, tokenizer, model, meta = load_model(args.model, args.device)
    scorer = AltScorer(torch, tokenizer, model, args)
    scorer.model_meta = meta
    print(f'LOADED {args.model} {meta}', flush=True)
    for domain in domain_list(cfg, args.domains):
        run_domain(args, cfg, scorer, domain)


if __name__ == '__main__':
    main()
