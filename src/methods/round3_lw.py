r"""第三轮联合排序（LightOn LW 四篇窗口）实现。

官方规则出处（2026-12 从 hf-mirror 读取模型卡，revision 见输出 model_meta）：
- https://huggingface.co/lightonai/LightOn-rerank-LW-4B
- https://huggingface.co/lightonai/LightOn-rerank-LW-2B
模型卡明确：每个提示放 4 篇候选，模型生成 ``[2] > [4] > [1] > [3]`` 形式的完整排列；
大于 4 篇时用 window=4、stride=2 的滑窗，自列表底部向顶部推进；无法解析时回退到窗口输入
顺序（官方评测回退率约 0.01%）。4B 必须在 assistant 回合前加 ``<think\n\n</think\n\n>``，
2B 的官方 PROMPT 不含该前缀。官方 user 模板为::

    Query: {query}

    Rank these passages from most to least relevant:
    [1]: ...
    [2]: ...
    [3]: ...
    [4]: ...

    Ranking:

30 篇候选按官方 ``range(len-4, -1, -2)`` 得到 26,24,...,0（0 基），即 1 基位置
27-30、25-28、…、1-4，共 14 个窗口；窗口内只出现临时编号 1-4，不出现文档 ID、
N01 名次或检索分。

初始顺序：主结果 ``--order shuffle``。对每个 (seed=42, domain, topic, doc_id) 计算
SHA-256 键并升序排列。这与“先对全域文档做一次与标注无关的随机排列，再取候选相对顺序”
等价（每个文档获得独立均匀键），且与标注、检索分、模型无关，2B/4B 共用。``--order n01``
保留证据文件中的候选顺序，用于检查位置效应；``initial_ranking`` 完整保存实际起始顺序。

解析：优先官方 ``PERM_RE``（四个方括号编号），其次容忍省略方括号的同一形式；最终要求
1-4 恰好各出现一次。非法输出保留窗口输入顺序，记录 raw、原因与回退次数；统计按窗口位置
和按 topic 的失败率。

输出 ``T/scores/<model>/lw/<domain>/<split>.json``（分片时先写
``<split>.shard{i}of{n}.json``，全部到齐后原子合并）。每 topic 记录最终 30 篇名次、
14 个窗口的排列/原始输出/耗时/显存、initial_order 标记；顶层记录模型、模板、证据与
配置指纹、每窗口失败表和吞吐。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import os
import re
import subprocess
import time

from common.base import REPO, dump, fingerprint, sha

WINDOW, STRIDE = 4, 2
MODEL_SPEC = {
    'lighton-lw-2b': ('lightonai/LightOn-rerank-LW-2B', 'LightOn-rerank-LW-2B'),
    'lighton-lw-4b': ('lightonai/LightOn-rerank-LW-4B', 'LightOn-rerank-LW-4B'),
}
PERM_RE = re.compile(r'\[([1-4])\]\s*>\s*\[([1-4])\]\s*>\s*\[([1-4])\]\s*>\s*\[([1-4])\]')
TOL_RE = re.compile(r'\[?([1-4])\]?\s*>\s*\[?([1-4])\]?\s*>\s*\[?([1-4])\]?\s*>\s*\[?([1-4])\]?')
THINK = '<think>\n\n</think>\n\n'
PREAMBLE = '<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n'


def load_cfg():
    path = REPO / 'configs/round3.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def latest_root():
    roots = [p for p in (REPO / 'runs').glob('round3-*') if (p / 'evidence').is_dir()]
    return sorted(roots)[-1] if roots else None


def slug(text):
    return re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')


def resolve_model(a):
    if a.model in MODEL_SPEC:
        key = a.model
        repo, dirname = MODEL_SPEC[key]
        cands = [a.models_root / key, a.models_root / dirname]
    else:
        path = Path(a.model).expanduser()
        key, repo, dirname = slug(path.name), str(a.model), path.name
        cands = [path]
    local = next((p for p in cands if (p / 'config.json').exists()), None)
    if local is None:
        if a.from_hf:
            local = repo
        elif a.dry_run:
            local = cands[0]
        else:
            raise SystemExit(f'模型未就绪：{cands}；等待下载完成或加 --from-hf')
    revision = None
    verified = Path(local) / 'verified.json'
    if verified.exists():
        try:
            revision = json.loads(verified.read_text(encoding='utf-8')).get('revision')
        except ValueError:
            revision = None
    meta = a.models_root / '_meta' / (repo.replace('/', '_') + '.json')
    if revision is None and meta.exists():
        try:
            revision = json.loads(meta.read_text(encoding='utf-8')).get('sha')
        except ValueError:
            revision = None
    return key, str(local), repo, revision


def think_prefix(key, a):
    if a.think_prefix == 'yes':
        return THINK
    if a.think_prefix == 'no':
        return ''
    return THINK if '4b' in key else ''


def template_sha(prefix):
    user = 'Query: {q}\n\nRank these passages from most to least relevant:\n{b}\n\nRanking:'
    return hashlib.sha256((PREAMBLE + user + prefix).encode()).hexdigest()


def query_block(topic):
    history = (topic.get('history') or '').strip()
    query = (topic.get('query') or '').strip()
    if not history:
        return query
    return f'Conversation History:\n{history}\n\nCurrent question:\n{query}'


def build_prompt(query, texts, prefix):
    body = '\n'.join(f'[{i + 1}]: {t}' for i, t in enumerate(texts))
    user = (f'Query: {query}\n\nRank these passages from most to least relevant:\n'
            f'{body}\n\nRanking:')
    return PREAMBLE.format(user=user) + prefix


def parse_permutation(raw):
    """只接受 1-4 各出现一次的完整排列；返回 (perm, method, reason)。"""
    if not raw or not raw.strip():
        return None, None, 'empty'
    match = PERM_RE.search(raw)
    method = 'official'
    if match is None:
        match, method = TOL_RE.search(raw), 'tolerant'
    if match is None:
        return None, None, 'no_permutation'
    perm = [int(g) for g in match.groups()]
    if sorted(perm) != [1, 2, 3, 4]:
        return None, None, 'not_complete_permutation'
    return perm, method, None


def positions_for(n):
    positions = list(range(max(0, n - WINDOW), -1, -STRIDE))
    if positions and positions[-1] != 0:
        positions.append(0)
    return positions


def shuffled_order(domain, topic, doc_ids, seed=42):
    def key(doc):
        text = f'round3-lw-shuffle|{seed}|{domain}|{topic}|{doc}'
        return hashlib.sha256(text.encode()).hexdigest()
    return sorted(doc_ids, key=lambda d: (key(d), d))


def candidate_text(candidate, protocol):
    if protocol == 'first':
        return candidate.get('first_text') or candidate.get('text')
    for name in ('best_text', 'best_chunk_text', 'chunk_text'):
        value = candidate.get(name)
        if isinstance(value, str) and value:
            return value
    return None


def topic_inputs(topic, protocol):
    ids, texts, fallback = [], [], 0
    for candidate in topic.get('candidates') or []:
        doc_id = candidate.get('doc_id')
        text = candidate_text(candidate, protocol)
        if text is None:
            text = candidate.get('first_text') or candidate.get('text') or ''
            fallback += 1
        ids.append(doc_id)
        texts.append(text)
    return ids, texts, fallback


def load_evidence(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'topics' not in payload:
        raise ValueError(f'{path} 缺少 topics')
    return payload


def gpu_guard(a):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    allowed = {str(x) for x in load_cfg().get('gpus', [2, 3])}
    if not a.allow_any_gpu and visible not in allowed:
        raise SystemExit(f'CUDA_VISIBLE_DEVICES={visible!r} 不在授权卡 {sorted(allowed)}；'
                         '如确需其他卡请显式加 --allow-any-gpu')
    return visible


def _model_class(torch):
    import transformers
    for name in ('AutoModelForImageTextToText', 'AutoModelForMultimodalLM', 'AutoModelForCausalLM'):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise SystemExit('当前 transformers 没有可用的多模态生成模型类')


def load_model(a, path):
    import torch
    import transformers
    local = Path(path).is_dir()
    kwargs = {'local_files_only': local}
    processor = transformers.AutoProcessor.from_pretrained(path, **kwargs)
    tokenizer = getattr(processor, 'tokenizer', processor)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {'dtype': torch.bfloat16}
    if a.attn:
        model_kwargs['attn_implementation'] = a.attn
    try:
        model = _model_class(torch).from_pretrained(path, **model_kwargs, **kwargs)
    except TypeError:
        model_kwargs.pop('dtype', None)
        model_kwargs['torch_dtype'] = torch.bfloat16
        model = _model_class(torch).from_pretrained(path, **model_kwargs, **kwargs)
    model = model.to(a.device).eval()

    def encode(texts):
        try:
            batch = processor(text=texts, padding=True, return_tensors='pt')
        except (TypeError, ValueError):
            batch = tokenizer(texts, padding=True, return_tensors='pt')
        return {k: v for k, v in batch.items() if k in ('input_ids', 'attention_mask')}

    return torch, tokenizer, model, encode


def generate_batch(a, torch, tokenizer, model, encode, prompts):
    batch = encode(prompts)
    device = a.device
    inputs = {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in batch.items()}
    width = int(inputs['input_ids'].shape[1])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id,
                                eos_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - tick
    new = output[:, width:]
    raws = tokenizer.batch_decode(new, skip_special_tokens=True)
    eos = tokenizer.eos_token_id
    tokens = []
    for row in new.tolist():
        tokens.append(row.index(eos) if eos in row else len(row))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    current = torch.cuda.memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    return raws, tokens, seconds, peak, current


def topic_record(a, state, ids, texts, fallback, prefix_sha):
    failed = sum(1 for w in state['windows'] if w['fallback'])
    return {
        'initial_order': a.order,
        'initial_ranking': state['initial'],
        'final_ranking': state['order'],
        'final_ranks': {d: i + 1 for i, d in enumerate(state['order'])},
        'candidate_count': len(ids),
        'best_text_fallback': fallback,
        'window_count': len(state['windows']),
        'expected_windows': len(state['all_positions']),
        'rounds_executed': len(state['windows']),
        'partial': len(state['windows']) < len(state['all_positions']),
        'failed_windows': failed,
        'failure_rate': failed / len(state['windows']) if state['windows'] else 0.0,
        'windows': state['windows'],
        'seconds': state['seconds'],
        'output_tokens': state['tokens'],
        'gpu_alloc_gb': state['gpu_alloc'],
        'gpu_peak_gb': state['peak'],
        'input_sha': fingerprint({'ids': ids, 'texts': texts,
                                  'query': state['query'], 'history': state['history']}),
        'prompt_sha': prefix_sha,
    }


def build_stats(topics):
    windows = [w for t in topics.values() for w in t['windows']]
    failures = {}
    for w in windows:
        row = failures.setdefault(str(w['round']), {'windows': 0, 'failed': 0})
        row['windows'] += 1
        row['failed'] += 1 if w['fallback'] else 0
    for row in failures.values():
        row['failure_rate'] = row['failed'] / row['windows'] if row['windows'] else 0.0
    failed = sum(1 for w in windows if w['fallback'])
    seconds = sum(t['seconds'] for t in topics.values())
    tokens = sum(t['output_tokens'] for t in topics.values())
    return {
        'topics': len(topics),
        'rounds_per_topic': sorted({t['window_count'] for t in topics.values()}),
        'windows': len(windows),
        'failed_windows': failed,
        'failure_rate': failed / len(windows) if windows else 0.0,
        'window_failures': failures,
        'seconds': seconds,
        'generated_tokens': tokens,
        'tokens_per_second': tokens / seconds if seconds else 0.0,
        'peak_gpu_gb': max([t.get('gpu_peak_gb', 0.0) for t in topics.values()] or [0.0]),
    }


def merge_shards(final, outdir, split, shards):
    if shards <= 1:
        return
    paths = [outdir / f'{split}.shard{i}of{shards}.json' for i in range(shards)]
    if not all(p.exists() for p in paths):
        return
    payloads = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    fingerprint_value = payloads[0]['run_fingerprint']
    if any(p['run_fingerprint'] != fingerprint_value for p in payloads):
        raise SystemExit('分片指纹不一致，拒绝合并')
    merged = {k: v for k, v in payloads[0].items()
              if k not in ('topics', 'stats', 'shard', 'complete')}
    topics = {}
    for payload in payloads:
        topics.update(payload['topics'])
    merged.update(topics=topics, stats=build_stats(topics), shard=[0, 1],
                  complete=all(p['complete'] for p in payloads))
    dump(final, merged)
    print(f'MERGE {final} topics={len(topics)}', flush=True)


def run_domain(a, root, domain, key, path, repo, revision, torch, tokenizer, model, encode):
    split = a.split
    evidence_path = root / 'evidence' / domain / f'{split}.json'
    evidence = load_evidence(evidence_path)
    evidence_sha = sha(evidence_path)
    prefix = think_prefix(key, a)
    prefix_sha = template_sha(prefix)
    config_path = REPO / 'configs/round3.json'
    run_fingerprint = fingerprint({
        'schema': 'round3-lw-v1', 'model': key, 'repo': repo, 'revision': revision,
        'protocol': a.protocol, 'initial_order': a.order, 'window': WINDOW,
        'stride': STRIDE, 'prompt_sha': prefix_sha,
        'max_rounds': a.max_rounds, 'seed': a.seed, 'evidence_sha': evidence_sha,
    })
    all_topics = sorted(evidence['topics'])
    targets = [t for t in all_topics
               if int(hashlib.sha256(t.encode()).hexdigest(), 16) % a.shards == a.shard]
    if a.limit_topics:
        targets = targets[:a.limit_topics]
    outdir = root / 'scores' / key / 'lw' / domain
    name = split if a.shards == 1 else f'{split}.shard{a.shard}of{a.shards}'
    out_path = outdir / f'{name}.json'
    final_path = outdir / f'{split}.json'

    if a.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding='utf-8'))
        if payload.get('run_fingerprint') != run_fingerprint:
            raise SystemExit(f'{out_path} 与当前运行指纹不一致，不能续跑')
    else:
        payload = {
            'schema': 'round3-lw-v1', 'model': key, 'progress': 'running',
            'model_meta': {'repo': repo, 'revision': revision, 'precision': 'bf16',
                           'path': path, 'thinking_prefix': bool(prefix)},
            'protocol': a.protocol, 'initial_order': a.order,
            'order_method': 'sha256-keyed-full-domain-permutation-seed42',
            'template': 'official-listwise-window4-stride2-bottom-up',
            'prompt_sha': prefix_sha, 'domain': domain, 'split': split,
            'config_sha': sha(config_path) if config_path.exists() else '',
            'source_sha': sha(Path(__file__)), 'evidence_sha': evidence_sha,
            'run_fingerprint': run_fingerprint, 'shard': [a.shard, a.shards],
            'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'topics': {}, 'stats': {},
        }
    payload['topics'] = payload.get('topics', {})
    payload.update(partial_sample=bool(a.limit_topics or a.max_rounds),
                   complete=False, updated_at=time.time())

    states, by_topic = {}, {}
    for topic in targets:
        if a.resume and topic in payload['topics']:
            continue
        ids, texts, fallback = topic_inputs(evidence['topics'][topic], a.protocol)
        if len(ids) < 2:
            raise SystemExit(f'{domain}/{topic} 候选不足 2 篇')
        initial = list(ids) if a.order == 'n01' else shuffled_order(domain, topic, ids, a.seed)
        all_positions = positions_for(len(initial))
        positions = all_positions[:a.max_rounds] if a.max_rounds else all_positions
        states[topic] = {
            'order': list(initial), 'initial': list(initial), 'all_positions': all_positions,
            'positions': positions, 'idx': 0, 'windows': [], 'by_id': dict(zip(ids, texts)),
            'seconds': 0.0, 'tokens': 0, 'gpu_alloc': 0.0, 'peak': 0.0,
            'query': evidence['topics'][topic].get('query', ''),
            'history': evidence['topics'][topic].get('history', ''),
        }
        by_topic[topic] = fallback

    order = [t for t in targets if t in states]

    def save():
        payload['stats'] = build_stats(payload['topics'])
        payload['complete'] = (not payload['partial_sample']
                               and all(t in payload['topics'] and
                                       not payload['topics'][t]['partial'] for t in targets))
        payload['updated_at'] = time.time()
        dump(out_path, payload)

    while True:
        active = [t for t in order if states[t]['idx'] < len(states[t]['positions'])]
        if not active:
            break
        batch = []
        for topic in active[:a.batch_size]:
            state = states[topic]
            pos = state['positions'][state['idx']]
            end = min(pos + WINDOW, len(state['order']))
            pos = max(0, end - WINDOW)
            docs = state['order'][pos:end]
            padded = docs + [docs[-1]] * (WINDOW - len(docs))
            texts = [state['by_id'][d] for d in padded]
            prompt = build_prompt(query_block(evidence['topics'][topic]), texts, prefix)
            batch.append((topic, pos, end, docs, prompt, WINDOW - len(docs)))
        raws, tokens, batch_seconds, peak, current = generate_batch(
            a, torch, tokenizer, model, encode, [item[4] for item in batch])
        for (topic, pos, end, docs, _, pad), raw, n_tokens in zip(batch, raws, tokens):
            state = states[topic]
            real = len(docs)
            perm, method, reason = parse_permutation(raw)
            if perm is not None:
                perm = [j for j in perm if j <= real]
                if sorted(perm) != list(range(1, real + 1)):
                    perm, method, reason = None, None, 'padded_duplicate'
            if perm is None:
                perm, method = list(range(1, real + 1)), 'fallback'
            state['order'][pos:end] = [docs[j - 1] for j in perm]
            state['windows'].append({
                'round': state['idx'] + 1,
                'start': pos + 1, 'end': end, 'input_docs': docs,
                'pad_count': pad, 'raw_output': raw, 'perm': perm,
                'parse_method': method, 'fallback': reason,
                'seconds': batch_seconds / len(batch),
                'batch_seconds': batch_seconds, 'batch_size': len(batch),
                'output_tokens': n_tokens, 'gpu_alloc_gb': current,
                'gpu_peak_gb': peak,
            })
            state['idx'] += 1
            state['seconds'] += batch_seconds / len(batch)
            state['tokens'] += n_tokens
            state['gpu_alloc'], state['peak'] = current, max(state['peak'], peak)
            if state['idx'] == len(state['positions']):
                payload['topics'][topic] = topic_record(
                    a, state, list(state['by_id']), list(state['by_id'].values()),
                    by_topic.get(topic, 0), prefix_sha)
                print(f'LW {domain} {split} {topic} windows={state["idx"]} '
                      f'failed={payload["topics"][topic]["failed_windows"]} '
                      f'seconds={state["seconds"]:.2f}', flush=True)
        save()

    save()
    merge_shards(final_path, outdir, split, a.shards)
    print(f'DONE {domain} {split} topics={len(payload["topics"])} '
          f'windows={payload["stats"].get("windows")} '
          f'failure_rate={payload["stats"].get("failure_rate")} '
          f'peak_gpu={payload["stats"].get("peak_gpu_gb"):.2f}GB', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='LightOn LW 四篇滑动窗口联合排序')
    p.add_argument('--model', required=True, help='lighton-lw-2b/lighton-lw-4b 或本地目录')
    p.add_argument('--split', required=True, choices=['fit', 'valid', 'train', 'dev'])
    p.add_argument('--domains', nargs='+')
    p.add_argument('--root', type=Path, help='运行根 T；默认取最新的 runs/round3-*')
    p.add_argument('--protocol', choices=['first', 'best'], default='first')
    p.add_argument('--order', choices=['shuffle', 'n01'], default='shuffle')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit-topics', type=int, default=0)
    p.add_argument('--max-rounds', type=int, default=0, help='仅试跑：限制每轮窗口数')
    p.add_argument('--max-new-tokens', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--attn', help='如 flash_attention_2；默认 leave unset')
    p.add_argument('--models-root', type=Path,
                   default=Path.home() / 'models/reteco-round3')
    p.add_argument('--from-hf', action='store_true')
    p.add_argument('--allow-any-gpu', action='store_true')
    p.add_argument('--think-prefix', choices=['auto', 'yes', 'no'], default='auto')
    p.add_argument('--dry-run', action='store_true', help='只打印首个窗口提示，不加载模型')
    a = p.parse_args()
    if a.shards < 1 or not 0 <= a.shard < a.shards:
        p.error('--shard/--shards 非法')
    a.models_root = a.models_root.expanduser()
    return a


def main():
    a = parse_args()
    root = a.root or latest_root()
    if root is None:
        raise SystemExit('找不到 runs/round3-*，请用 --root 指定 T')
    root = Path(root)
    key, path, repo, revision = resolve_model(a)
    if not a.dry_run and Path(path).is_dir():
        incomplete = list(Path(path).glob('.cache/huggingface/download/*.incomplete'))
        if incomplete:
            raise SystemExit(f'模型下载未完成，不能推理：{incomplete[0]}')
    evidence_dir = root / 'evidence'
    if a.domains:
        domains = a.domains
    else:
        domains = sorted(p.name for p in evidence_dir.iterdir()
                         if (p / f'{a.split}.json').exists())
    if not domains:
        raise SystemExit(f'{evidence_dir} 下没有 {a.split} 证据')

    if a.dry_run:
        domain = domains[0]
        evidence = load_evidence(evidence_dir / domain / f'{a.split}.json')
        topic = sorted(evidence['topics'])[0]
        ids, texts, fallback = topic_inputs(evidence['topics'][topic], a.protocol)
        initial = list(ids) if a.order == 'n01' else shuffled_order(domain, topic, ids, a.seed)
        positions = positions_for(len(initial))
        pos = positions[0]
        docs = initial[pos:pos + WINDOW]
        by_id = dict(zip(ids, texts))
        prefix = think_prefix(key, a)
        prompt = build_prompt(query_block(evidence['topics'][topic]),
                              [by_id[d] for d in docs], prefix)
        dumped = {
            'model': key, 'domain': domain, 'split': a.split, 'topic': topic,
            'candidate_count': len(ids), 'initial_order': a.order,
            'initial_first8': initial[:8], 'window_count': len(positions),
            'positions_1based': [[p + 1, min(p + WINDOW, len(initial))] for p in positions],
            'first_window_docs': docs, 'best_text_fallback': fallback,
            'prompt_chars': len(prompt), 'prompt_head': prompt[:800],
            'prompt_tail': prompt[-300:],
            'doc_id_leaks': sum(1 for d in ids if d and d in prompt),
            'has_numbers_1_4': all(f'[{i}]:' in prompt for i in range(1, 5)),
        }
        print(json.dumps(dumped, ensure_ascii=False, indent=2))
        return

    gpu_guard(a)
    torch, tokenizer, model, encode = load_model(a, path)
    print(f'LOAD {key} repo={repo} revision={revision} gpu={os.environ.get("CUDA_VISIBLE_DEVICES")}',
          flush=True)
    for domain in domains:
        run_domain(a, root, domain, key, path, repo, revision,
                   torch, tokenizer, model, encode)


if __name__ == '__main__':
    main()
