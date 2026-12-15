"""第三轮逐篇 Yes/No 打分。

输入只来自 `T/evidence/...` 与 `configs/round3.json`；不重新检索、不读取 qrels。
关闭思考时在答案起点用 FP32 计算 log P(Yes) - log P(No)。开启思考时按原生
模板生成至多固定数量的推理 token，定位答案边界后在同一位置重新计算分差；
无法稳定定位时标为 incompatible，不伪造分数。

分片按 topic 稳定哈希；每片原子写临时文件后 rename；`--resume` 可继续。
"""
import argparse
import gc
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import REPO, dump, fingerprint, sha
from methods.round3_prompts import (LABELS, PROMPT_SHA, build_prompt, fit_prompt,
                                    label_continuations, prompt_sha)

SCHEMA = 'round3-scores-v1'
# Qwen3.5 的 hybrid linear attention 会优先导入 fla/Triton；若本机 Triton 无法
# 编译（缺 Python.h），参考 PyTorch 路径才是可复现的正确路径。
if os.environ.get('ROUND3_DISABLE_FLA') == '1':
    sys.modules['fla'] = None
PROTOCOLS = ('first', 'best', 'top100', 'bm25_30', 'diver_30', 'union_30', 'fullcorpus')
CANDIDATE_PROTOCOLS = ('first', 'best', 'top100', 'bm25_30', 'diver_30', 'union_30')
DEFAULT_DOMAINS = ['biology', 'earth_science', 'economics', 'hardware', 'law',
                   'medicalsciences', 'politics', 'psychology', 'robotics',
                   'sustainable_living', 'drones']
SOURCE_KEYS = {'bm25_30': 'bm25', 'diver_30': 'diver', 'union_30': 'union'}
THINKING_MARKERS = ('</think', '<channel|>', '</analysis>')


def load_config(path):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    # 允许在配置尚未发布时做提示/分词检查；真正加载模型时会再次报错。
    return {'schema': 'round3-placeholder', 'domains': DEFAULT_DOMAINS, 'models': {}}


def config_sha(path):
    path = Path(path)
    return sha(path) if path.exists() else fingerprint(load_config(path))


def domain_list(cfg, requested):
    if requested:
        return list(requested)
    return list(cfg.get('domains') or DEFAULT_DOMAINS)


def gpu_snapshot():
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,uuid',
             '--format=csv,noheader'], text=True, timeout=20)
    except Exception as error:  # pragma: no cover - diagnostic only
        text = f'unavailable: {error}'
    return {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), 'nvidia_smi': text}


def model_dir(key, cfg):
    spec = (cfg.get('models') or {}).get(key)
    if not spec:
        raise KeyError(f'configs/round3.json 缺少模型键: {key}')
    value = spec.get('path') or str(Path.home() / 'models/reteco-round3' / key)
    return Path(value).expanduser()


def model_meta(key, cfg, root):
    spec = dict((cfg.get('models') or {}).get(key) or {})
    meta = {'repo': spec.get('repo'), 'revision': spec.get('revision'),
            'precision': spec.get('precision', 'bf16'),
            'architecture': spec.get('architecture') or spec.get('arch')}
    verified = Path(root) / 'verified.json'
    if verified.exists():
        record = json.loads(verified.read_text(encoding='utf-8'))
        meta.update({k: record.get(k) for k in ('repo', 'revision', 'precision', 'architecture', 'license')})
    return {k: v for k, v in meta.items() if v is not None}


def _device_map_mode(requested, count, need_multi):
    if requested == 'single' or count <= 1 or not need_multi:
        return None
    return 'auto'


def load_model(key, cfg, device_map='auto'):
    """优先使用 src/data/round3_models.py；缺失时按配置直接加载。"""
    spec = (cfg.get('models') or {}).get(key) or {}
    need_multi = int(spec.get('devices', 1)) > 1 or 'fp8' in str(
        spec.get('precision', '')).lower()
    root = model_dir(key, cfg)
    if not root.exists():
        raise FileNotFoundError(f'模型目录不存在: {root}')
    try:
        from data.round3_models import load as round3_load  # type: ignore
    except Exception:
        round3_load = None
    if round3_load is not None:
        import torch
        parameters = inspect.signature(round3_load).parameters
        visible = torch.cuda.device_count()
        # round3_models.load 的参数名是 device；'0,1' 会走双卡 90% 显存切分。
        target = '0,1' if device_map == 'auto' and visible > 1 and need_multi else 'cuda'
        kwargs = {'device': target} if 'device' in parameters else {}
        torch, tokenizer, model, meta = round3_load(key, **kwargs)
        meta = dict(meta)
        if meta.get('max_memory') is None and isinstance(meta.get('load'), dict):
            meta['max_memory'] = meta['load'].get('max_memory')
        meta['per_device_allocated_gb'] = {
            i: torch.cuda.memory_allocated(i) / 1e9 for i in range(visible)}
        meta['per_device_reserved_gb'] = {
            i: torch.cuda.memory_reserved(i) / 1e9 for i in range(visible)}
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'left'
        return torch, tokenizer, model, meta

    import torch
    from transformers import AutoTokenizer

    fp8 = 'fp8' in str(spec.get('precision', '')).lower() or bool(
        (json.loads((root / 'config.json').read_text(encoding='utf-8')).get('quantization_config')
         if (root / 'config.json').exists() else None))
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    kwargs = {'local_files_only': True, 'attn_implementation': 'sdpa'}
    if fp8:
        kwargs['dtype'] = 'auto'
    else:
        kwargs['dtype'] = torch.bfloat16
    visible = torch.cuda.device_count()
    mode = _device_map_mode(device_map, visible, need_multi)
    if mode:
        kwargs['device_map'] = mode
        kwargs['max_memory'] = {
            i: f'{int(torch.cuda.get_device_properties(i).total_memory * 0.9 / (1024 ** 3))}GiB'
            for i in range(visible)}

    model = None
    errors = []
    for name in ('AutoModelForImageTextToText', 'AutoModelForMultimodalLM',
                 'AutoModelForCausalLM'):
        try:
            import transformers
            loader = getattr(transformers, name)
            model = loader.from_pretrained(root, **kwargs)
            break
        except Exception as error:  # 架构由 Transformers 版本决定
            errors.append(f'{name}: {error}')
    if model is None:
        raise RuntimeError('无法加载模型:\n' + '\n'.join(errors))
    if not mode:
        model = model.to('cuda')
    model = model.eval()
    torch.cuda.synchronize()
    meta = model_meta(key, cfg, root)
    meta['dtype'] = 'auto' if fp8 else 'bfloat16'
    meta['device_map'] = mode or 'single'
    meta['visible_devices'] = visible
    meta['max_memory'] = kwargs.get('max_memory')
    meta['per_device_allocated_gb'] = {
        i: torch.cuda.memory_allocated(i) / 1e9 for i in range(visible)}
    meta['per_device_reserved_gb'] = {
        i: torch.cuda.memory_reserved(i) / 1e9 for i in range(visible)}
    return torch, tokenizer, model, meta


# --------------------------------------------------------------------------- evidence

def load_evidence(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    topics = data.get('topics')
    if topics is None:
        topics = {k: v for k, v in data.items() if isinstance(v, dict)}
    return data, topics


def _doc_id(item):
    for key in ('doc_id', 'document_id', 'parent_id', 'id'):
        value = item.get(key)
        if value is not None:
            return str(value)
    raise KeyError(f'候选缺少 doc_id: {sorted(item)}')


def _text(item, best=False):
    keys = (('best_text', 'best_chunk_text', 'text', 'content', 'passage', 'first_text')
            if best else ('first_text', 'text', 'content', 'passage'))
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    return ''


def _best_text(topic, item):
    text = _text(item, best=True)
    if text:
        return text
    doc = _doc_id(item)
    for key in ('best_texts', 'best_chunks'):
        value = topic.get(key)
        if isinstance(value, dict) and isinstance(value.get(doc), str):
            return value[doc]
    chunks = topic.get('chunks') or topic.get('docs')
    if isinstance(chunks, dict) and isinstance(chunks.get(doc), list):
        index = item.get('best_chunk')
        if isinstance(index, int) and 0 <= index < len(chunks[doc]):
            block = chunks[doc][index]
            if isinstance(block, str):
                return block
            if isinstance(block, dict):
                return _text(block)
    return ''


def candidate_items(topic, protocol):
    """返回 [(doc_id, passage, extra)]；候选集合完全来自证据文件。"""
    if protocol == 'first':
        raw = topic.get('candidates') or []
        return [(_doc_id(c), _text(c), {'n01_rank': c.get('n01_rank')}) for c in raw]
    if protocol == 'best':
        raw = topic.get('candidates') or []
        items, missing = [], 0
        for c in raw:
            text = _best_text(topic, c)
            if not text:
                missing += 1
            items.append((_doc_id(c), text, {'n01_rank': c.get('n01_rank'),
                                             'best_chunk': c.get('best_chunk'),
                                             'best_text_missing': not bool(text)}))
        if missing:
            raise ValueError(f'best 协议缺少 {missing} 篇最佳块文本')
        return items
    if protocol == 'top100':
        raw = topic.get('n01_100') or topic.get('top100') or []
        if not raw:
            raise ValueError('top100 协议缺少 topic.n01_100')
        return [(_doc_id(c), _text(c), {'n01_rank': c.get('n01_rank')}) for c in raw]
    source = SOURCE_KEYS[protocol]
    raw = topic.get('source_30')
    if isinstance(raw, dict):
        raw = raw.get(source) or raw.get(protocol) or []
        rows = list(raw)
    else:
        rows = [c for c in (raw or []) if str(c.get('source', source)).lower() == source]
        if not rows and raw:
            rows = list(raw)
    if not rows:
        raise ValueError(f'{protocol} 协议缺少 topic.source_30.{source}')
    return [(_doc_id(c), _text(c), {'source': c.get('source'),
                                    'source_rank': c.get('source_rank') or c.get('rank')})
            for c in rows]


def _normalise_blocks(blocks):
    result = []
    for index, block in enumerate(blocks or []):
        if isinstance(block, str):
            result.append({'chunk': index, 'text': block})
        elif isinstance(block, dict):
            chunk = block.get('chunk', block.get('chunk_id', block.get('index', index)))
            result.append({'chunk': chunk, 'text': _text(block),
                           'begin': block.get('begin'), 'end': block.get('end'),
                           'tokens': block.get('tokens')})
        elif isinstance(block, (list, tuple)) and len(block) >= 4:
            # round3_fullcorpus.py 的紧凑清单: [doc_id, chunk, begin, end, tokens]
            result.append({'chunk': block[1], 'begin': block[2], 'end': block[3],
                           'tokens': block[4] if len(block) > 4 else None, 'text': ''})
        else:
            raise TypeError(f'未知块结构: {type(block)}')
    return result


class FullCorpusResolver:
    """按 DIVER 冻结 token 数恢复全库块原文；只读语料与分词器，不重新检索。"""

    def __init__(self, domain):
        from common.base import corpus, model_path
        from transformers import AutoTokenizer
        self.ids, self.texts = corpus(domain)
        self.text_by_id = dict(zip(self.ids, self.texts))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path('diver'),
                                                       local_files_only=True)
        self.cache = {}

    def _tokens(self, doc_id):
        if doc_id not in self.cache:
            self.cache[doc_id] = self.tokenizer.encode(self.text_by_id[doc_id],
                                                       add_special_tokens=False)
        return self.cache[doc_id]

    def text(self, doc_id, begin, end):
        tokens = self._tokens(doc_id)
        return self.tokenizer.decode(tokens[int(begin):int(end)], skip_special_tokens=True)


def load_fullcorpus(path):
    data, topics = load_evidence(path)
    result = {}
    for topic, value in topics.items():
        grouped = {}
        if isinstance(value, list):
            for entry in value:
                doc = _doc_id(entry)
                grouped.setdefault(doc, []).extend(_normalise_blocks(entry.get('blocks') or
                                                                    [entry]))
        else:
            documents = value.get('documents') or value.get('docs')
            if isinstance(documents, dict):
                for doc, doc_value in documents.items():
                    blocks = doc_value.get('blocks') if isinstance(doc_value, dict) else doc_value
                    grouped[str(doc)] = _normalise_blocks(blocks)
            elif isinstance(documents, list):
                for entry in documents:
                    grouped[_doc_id(entry)] = _normalise_blocks(entry.get('blocks') or [])
            elif value.get('chunks'):
                for entry in value['chunks']:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 4:
                        grouped.setdefault(str(entry[0]), []).append(
                            {'chunk': entry[1], 'begin': entry[2], 'end': entry[3],
                             'tokens': entry[4] if len(entry) > 4 else None, 'text': ''})
                    else:
                        doc = _doc_id(entry)
                        grouped.setdefault(doc, []).extend(_normalise_blocks([entry]))
            elif value.get('blocks'):
                for entry in value['blocks']:
                    doc = _doc_id(entry)
                    grouped.setdefault(doc, []).extend(_normalise_blocks([entry]))
            else:
                raise ValueError(f'fullcorpus 话题 {topic} 缺少块清单')
        result[topic] = grouped
    return data, result


# --------------------------------------------------------------------------- scoring

def _last_index(attention_mask):
    return attention_mask.sum(dim=1) - 1


def torch_nonzero_first(mask_row):
    for index, value in enumerate(mask_row.tolist()):
        if value:
            return index
    return 0


def _padded(tokenizer, token_lists, device):
    batch = tokenizer.pad({'input_ids': token_lists}, padding=True, return_tensors='pt')
    return {k: v.to(device) for k, v in batch.items()}


class Scorer:
    def __init__(self, torch, tokenizer, model, args, cfg):
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.args = args
        self.cfg = cfg
        self.max_tokens = args.max_input_tokens
        self.device = next(model.parameters()).device
        self.oom_events = []
        self.batch_consistency = None
        self.batch_fallback = False
        tokenizer.padding_side = 'left'

    def _forward_logits(self, token_lists):
        # 前向打分用右 padding：因果模型/线性注意力的左侧 pad 会污染真实 token，
        # 右 pad 不影响真实前缀，批量与单条才能一致。生成本身另用左 padding。
        previous = self.tokenizer.padding_side
        self.tokenizer.padding_side = 'right'
        try:
            inputs = _padded(self.tokenizer, token_lists, self.device)
        finally:
            self.tokenizer.padding_side = previous
        # 右 padding 下位置编号按真实 token 连续计算，pad 位置填 0。
        positions = (inputs['attention_mask'].cumsum(-1) - 1).clamp_min(0)
        inputs['position_ids'] = positions.masked_fill(inputs['attention_mask'] == 0, 0)
        with self.torch.inference_mode():
            try:
                logits = self.model(**inputs).logits
            except TypeError:
                inputs.pop('position_ids', None)
                logits = self.model(**inputs).logits
        return logits, inputs['attention_mask']

    def _conditional_logprob(self, token_lists, starts):
        """对每个序列从 starts[i] 起的 token 求条件对数概率和。"""
        logits, mask = self._forward_logits(token_lists)
        result = []
        width = logits.shape[1]
        for row, (ids, mask_row, start) in enumerate(zip(token_lists, mask, starts)):
            length = int(mask_row.sum())
            # _forward_logits 固定右 padding：真实 token 从 0 开始，
            # 不能沿用左 padding 的 width-length 偏移。
            first_real = int(torch_nonzero_first(mask_row))
            begin = first_real + start
            if begin < 1:
                raise ValueError('标签起点必须晚于第一个 token')
            positions = logits[row, begin - 1:width - 1, :].float()
            targets = self.torch.tensor(ids[start:], device=positions.device, dtype=self.torch.long)
            logp = self.torch.log_softmax(positions, dim=-1)
            result.append(float(logp[self.torch.arange(len(targets), device=logp.device),
                                    targets].sum()))
        return result

    def _single_token_scores(self, prompts, yes_id, no_id):
        token_lists = [p['input_ids'] for p in prompts]
        logits, mask = self._forward_logits(token_lists)
        indices = _last_index(mask)
        rows = self.torch.arange(logits.shape[0], device=logits.device)
        values = logits[rows, indices, :].float()
        logp = self.torch.log_softmax(values, dim=-1)
        return (logp[:, yes_id] - logp[:, no_id]).cpu().tolist()

    def _multi_token_scores(self, prompts, yes_ids, no_ids):
        starts = [len(p['input_ids']) for p in prompts]
        yes = self._conditional_logprob([p['input_ids'] + yes_ids for p in prompts], starts)
        no = self._conditional_logprob([p['input_ids'] + no_ids for p in prompts], starts)
        return [float(y - n) for y, n in zip(yes, no)]

    def _is_oom(self, error):
        return (isinstance(error, self.torch.cuda.OutOfMemoryError)
                or 'out of memory' in str(error).lower())

    def _run_oom(self, function, prompts):
        batch = max(1, int(self.args.batch_size))
        results, index = [], 0
        while index < len(prompts):
            chunk = prompts[index:index + batch]
            try:
                output = function(chunk)
            except Exception as error:
                if not self._is_oom(error):
                    raise
                self.torch.cuda.empty_cache()
                gc.collect()
                self.oom_events.append({'prompts': len(chunk), 'batch': batch,
                                        'action': 'halve' if batch > 1 else 'fail'})
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            results.extend(output)
            index += len(chunk)
        return results

    def score_nonthinking(self, prompts):
        forms = [label_continuations(self.tokenizer, prompts[0], label) for label in LABELS]
        if not all(form[2] for form in forms):
            raise ValueError('答案起点标签 token 边界无法验证: ' +
                             ', '.join(f'{label}={form[0]}' for label, form in zip(LABELS, forms)))
        yes_ids, no_ids = forms[0][1], forms[1][1]
        if len(yes_ids) == 1 and len(no_ids) == 1:
            values = self._run_oom(lambda chunk: self._single_token_scores(
                chunk, yes_ids[0], no_ids[0]), prompts)
        else:
            values = self._run_oom(lambda chunk: self._multi_token_scores(
                chunk, yes_ids, no_ids), prompts)
        return values, {'yes_form': forms[0][0], 'no_form': forms[1][0],
                        'yes_tokens': yes_ids, 'no_tokens': no_ids,
                        'yes_tokens_n': len(yes_ids), 'no_tokens_n': len(no_ids)}

    def _boundary(self, prompt, generated_ids):
        """在生成 token 中定位答案边界；返回边界 token 数、文本与状态。"""
        pieces = [self.tokenizer.decode([token], skip_special_tokens=False)
                  for token in generated_ids]
        text = ''.join(pieces)
        found = None
        for marker in THINKING_MARKERS:
            position = text.find(marker)
            if position < 0:
                continue
            end = position + len(marker)
            if marker.startswith('</') and '>' in text[position:]:
                end = text.find('>', position) + 1
            while end < len(text) and text[end] in ' \t\r\n':
                end += 1
            found = end
            break
        if found is None:
            return None, None, {'reason': 'thinking_boundary_not_found',
                                'generated_tokens': len(generated_ids)}
        consumed, total = 0, 0
        for index, piece in enumerate(pieces):
            total += len(piece)
            if total >= found:
                consumed = index + 1
                break
        boundary_text = prompt['text'] + ''.join(pieces[:consumed])
        return consumed, boundary_text, {'generated_tokens': len(generated_ids),
                                         'thinking_tokens': consumed,
                                         'answer_text': text[found:][:200]}

    def score_thinking(self, prompts):
        batch = max(1, int(self.args.batch_size))
        records = []
        index = 0
        while index < len(prompts):
            chunk = prompts[index:index + batch]
            inputs = _padded(self.tokenizer, [p['input_ids'] for p in chunk], self.device)
            width = inputs['input_ids'].shape[1]
            try:
                with self.torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs, do_sample=False,
                        max_new_tokens=self.args.max_thinking_tokens,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id)
            except Exception as error:
                if not self._is_oom(error):
                    raise
                self.torch.cuda.empty_cache()
                gc.collect()
                self.oom_events.append({'prompts': len(chunk), 'batch': batch,
                                        'action': 'halve' if batch > 1 else 'fail',
                                        'stage': 'generate'})
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            chunk_records = [None] * len(chunk)
            boundary_rows, boundary_positions = [], []
            for row, prompt in enumerate(chunk):
                generated = outputs[row, width:].tolist()
                eos = self.tokenizer.eos_token_id
                eos_ids = set(eos if isinstance(eos, (list, tuple, set)) else [eos])
                eos_ids.discard(None)
                stops = [i for i, token in enumerate(generated) if token in eos_ids]
                if stops:
                    generated = generated[:stops[0]]
                consumed, boundary_text, stat = self._boundary(prompt, generated)
                if consumed is None:
                    stat['thinking_truncated'] = len(generated) >= self.args.max_thinking_tokens
                    chunk_records[row] = {'prompt': prompt, 'score': None, 'parse_ok': False,
                                          'reason': stat['reason'], **stat}
                    continue
                boundary_prompt = {**prompt, 'text': boundary_text,
                                   'input_ids': prompt['input_ids'] + generated[:consumed]}
                try:
                    forms = [label_continuations(self.tokenizer, boundary_prompt, label)
                             for label in LABELS]
                except Exception as error:
                    chunk_records[row] = {'prompt': prompt, 'score': None, 'parse_ok': False,
                                          'reason': f'label_error:{error}', **stat}
                    continue
                if not all(form[2] for form in forms):
                    chunk_records[row] = {'prompt': prompt, 'score': None, 'parse_ok': False,
                                          'reason': 'label_boundary_unverified', **stat}
                    continue
                boundary_rows.append((boundary_prompt, forms, stat))
                boundary_positions.append(row)
            if boundary_rows:
                # 同一模型同一答案边界的标签形式应一致；不一致时逐条处理，避免错配。
                signatures = {tuple(tuple(form[1]) for form in row[1]) for row in boundary_rows}
                if len(signatures) == 1:
                    yes_ids, no_ids = boundary_rows[0][1][0][1], boundary_rows[0][1][1][1]
                    boundary_prompts = [row[0] for row in boundary_rows]
                    if len(yes_ids) == 1 and len(no_ids) == 1:
                        values = self._run_oom(lambda items: self._single_token_scores(
                            items, yes_ids[0], no_ids[0]), boundary_prompts)
                    else:
                        values = self._run_oom(lambda items: self._multi_token_scores(
                            items, yes_ids, no_ids), boundary_prompts)
                    for (_, _, stat), position, value in zip(boundary_rows, boundary_positions,
                                                             values):
                        answer = (stat.get('answer_text') or '').strip()
                        parsed = any(answer.lower().startswith(label.lower()) for label in LABELS)
                        chunk_records[position] = {
                            'prompt': chunk[position], 'score': float(value),
                            'parse_ok': parsed, 'reason': None if parsed
                            else 'answer_not_yes_no', **stat}
                else:
                    for position, (boundary_prompt, forms, stat) in zip(boundary_positions,
                                                                        boundary_rows):
                        if len(forms[0][1]) == 1 and len(forms[1][1]) == 1:
                            value = self._single_token_scores(
                                [boundary_prompt], forms[0][1][0], forms[1][1][0])[0]
                        else:
                            value = self._multi_token_scores(
                                [boundary_prompt], forms[0][1], forms[1][1])[0]
                        answer = (stat.get('answer_text') or '').strip()
                        parsed = any(answer.lower().startswith(label.lower()) for label in LABELS)
                        chunk_records[position] = {'prompt': boundary_prompt, 'score': float(value),
                                                   'parse_ok': parsed,
                                                   'reason': None if parsed
                                                   else 'answer_not_yes_no', **stat}
            for row in range(len(chunk_records)):
                if chunk_records[row] is None:
                    chunk_records[row] = {'prompt': chunk[row], 'score': None,
                                          'parse_ok': False, 'reason': 'missing_result'}
                chunk_records[row]['prompt'] = chunk[row]
            records.extend(chunk_records)
            index += len(chunk)
        return records

    def score(self, items):
        """items: [{'topic','doc_id','chunk','passage','flags'}]"""
        prompts, meta = [], []
        for item in items:
            prompt, flags = fit_prompt(self.tokenizer, item['row'], item['passage'],
                                       thinking=self.args.thinking,
                                       template=self.args.template,
                                       max_tokens=self.max_tokens)
            prompts.append(prompt)
            meta.append({**item, 'flags': flags, 'prompt': prompt})
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]['input_ids']))
        sorted_prompts = [prompts[i] for i in order]
        if self.args.thinking:
            scored = self.score_thinking(sorted_prompts)
            label_info = {'mode': 'thinking'}
        else:
            try:
                values, label_info = self.score_nonthinking(sorted_prompts)
                scored = [{'prompt': p, 'score': v, 'parse_ok': True, 'reason': None}
                          for p, v in zip(sorted_prompts, values)]
            except ValueError as error:
                scored = [{'prompt': p, 'score': None, 'parse_ok': False,
                           'reason': str(error)} for p in sorted_prompts]
                label_info = {'mode': 'nonthinking', 'error': str(error)}
        result = [None] * len(prompts)
        for position, record in zip(order, scored):
            record['meta'] = meta[position]
            result[position] = record
        return result, label_info

    def consistency_check(self, items):
        """首个非全失败 topic 内，用 batch 与单条各跑一次并记录最大差。"""
        if self.args.thinking or not items:
            return None
        sample = items[:min(2, len(items))]
        batched, _ = self.score(sample)
        old = self.args.batch_size
        self.args.batch_size = 1
        try:
            single, _ = self.score(sample)
        finally:
            self.args.batch_size = old
        pairs = [(a['score'], b['score'], a['meta']['doc_id'])
                 for a, b in zip(batched, single) if a['score'] is not None and b['score'] is not None]
        if not pairs:
            return {'checked': 0}
        maximum = max(abs(a - b) for a, b, _ in pairs)
        dtype = next(self.model.parameters()).dtype
        atol = 5e-4 if dtype in (self.torch.float32, self.torch.float64) else 0.25
        return {'checked': len(pairs), 'max_abs_diff': maximum,
                'atol': atol, 'within_tolerance': maximum <= atol,
                'dtype': str(dtype).replace('torch.', ''),
                'same_sign': all((a > 0) == (b > 0) for a, b, _ in pairs),
                'docs': [p[2] for p in pairs]}


# --------------------------------------------------------------------------- output

def _topic_seconds(records):
    return sum(record['meta'].get('seconds', 0.0) for record in records)


def _score_directory(root, model, protocol, template):
    folder = Path(root) / 'scores' / model / protocol
    if template == 'author':
        return folder
    return folder


def _file_stem(split, template, thinking=False, sample=False):
    stem = split + ('.thinking' if thinking else '') + ('.sample' if sample else '')
    return stem if template == 'native' else f'{stem}.author'


def _shard_path(root, model, protocol, domain, split, shard, shards, template,
                thinking=False, sample=False):
    stem = _file_stem(split, template, thinking, sample)
    return (Path(root) / 'scores' / model / protocol / domain /
            f'shard-{shard}-of-{shards}.{stem}.json')


def _final_path(root, model, protocol, domain, split, template, thinking=False,
                sample=False):
    stem = _file_stem(split, template, thinking, sample)
    return Path(root) / 'scores' / model / protocol / domain / f'{stem}.json'


def _topic_hash(topic):
    return int(hashlib.sha256(topic.encode('utf-8')).hexdigest(), 16)


def assigned(topic, shard, shards):
    return _topic_hash(topic) % shards == shard


def _common_header(model, protocol, split, domain, template, thinking, cfg_path, cfg,
                   evidence_path, meta_model, model_meta_value):
    return {
        'schema': SCHEMA,
        'model': model,
        'model_meta': model_meta_value,
        'protocol': protocol,
        'template': template,
        'thinking': bool(thinking),
        'domain': domain,
        'split': split,
        'config_sha': config_sha(cfg_path),
        'prompt_sha': prompt_sha(template),
        'evidence_sha': sha(evidence_path),
        'evidence_file': str(evidence_path),
        'max_input_tokens': meta_model.get('max_input_tokens'),
        'max_thinking_tokens': meta_model.get('max_thinking_tokens'),
        'limit': meta_model.get('limit'),
        'max_items': meta_model.get('max_items'),
        'sample': bool(meta_model.get('sample')),
        'code_sha': os.environ.get('ROUND3_CODE_SHA') or _git_sha(),
        'gpu': gpu_snapshot(),
    }


def _git_sha():
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                       text=True, timeout=20, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _is_truncated(flags):
    return bool(flags.get('history_truncated') or flags.get('passage_truncated')
                or flags.get('query_truncated'))


def _record_topic(records, topics_output, protocol, topic, key, flags, prompt):
    if protocol == 'fullcorpus':
        doc = topics_output.setdefault(topic, {'docs': {}, 'input_sha': None,
                                               'prompt_tokens': 0, 'seconds': 0.0,
                                               'truncated': False, 'parse_ok': True,
                                               'thinking_tokens': 0})
        entry = doc['docs'].setdefault(key[0], {'blocks': [], 'max': None, 'first': None,
                                                'max_chunk': None, 'parse_ok': True})
        for record in records:
            block = record['meta'].get('chunk')
            entry['blocks'].append({
                'chunk': block,
                'score': record['score'],
                'parse_ok': record['parse_ok'],
                'reason': record['reason'],
                'truncated': _is_truncated(flags),
                'prompt_tokens': len(prompt['input_ids']),
                'seconds': record['meta'].get('seconds', 0.0),
                'thinking_tokens': record.get('thinking_tokens', 0),
            })
            if record['score'] is not None and (entry['max'] is None or record['score'] > entry['max']):
                entry['max'] = record['score']
                entry['max_chunk'] = block
        entry['first'] = entry['blocks'][0]['score'] if entry['blocks'] else None
        entry['parse_ok'] = all(b['parse_ok'] for b in entry['blocks'])
        doc['seconds'] += sum(r['meta'].get('seconds', 0.0) for r in records)
        doc['prompt_tokens'] = max(doc['prompt_tokens'], len(prompt['input_ids']))
        doc['truncated'] = doc['truncated'] or _is_truncated(flags)
        doc['parse_ok'] = doc['parse_ok'] and entry['parse_ok']
        doc['thinking_tokens'] += sum(r.get('thinking_tokens', 0) for r in records)
        return
    topic_output = topics_output.setdefault(topic, {
        'scores': {}, 'input_sha': None, 'prompt_tokens': 0, 'seconds': 0.0,
        'truncated': False, 'parse_ok': True, 'thinking_tokens': 0,
        'failures': {},
    })
    for record in records:
        doc = record['meta']['doc_id']
        topic_output['scores'][doc] = record['score']
        if record['score'] is None:
            topic_output['parse_ok'] = False
            topic_output['failures'][doc] = record['reason']
    topic_output['prompt_tokens'] = max(topic_output['prompt_tokens'], len(prompt['input_ids']))
    topic_output['prompt_tokens_total'] = topic_output.get('prompt_tokens_total', 0) + len(prompt['input_ids'])
    topic_output['seconds'] += sum(r['meta'].get('seconds', 0.0) for r in records)
    topic_output['truncated'] = topic_output['truncated'] or _is_truncated(flags)
    topic_output['parse_ok'] = topic_output['parse_ok'] and all(r['parse_ok'] for r in records)
    topic_output['thinking_tokens'] += sum(r.get('thinking_tokens', 0) for r in records)
    hashes = topic_output.setdefault('input_shas', {})
    hashes[doc] = fingerprint(prompt['input_ids'])
    topic_output['input_sha'] = fingerprint(hashes)


def _add_views(topics_output, topics_source, protocol):
    """top100 保留全部 100 条分数，同时给出前 30/前 100 两种截取视图。"""
    if protocol != 'top100':
        return
    for topic, output in topics_output.items():
        ids = list(output['scores'])
        ordered = ids[:100]
        output['views'] = {
            'top30': [{'doc_id': d, 'score': output['scores'][d]} for d in ordered[:30]],
            'top100': [{'doc_id': d, 'score': output['scores'][d]} for d in ordered],
        }


def _topic_stats(topics_output):
    pairs = failed = 0
    for value in topics_output.values():
        if 'docs' in value:
            for doc in value['docs'].values():
                for block in doc['blocks']:
                    pairs += 1
                    failed += 0 if block['parse_ok'] else 1
        else:
            pairs += len(value['scores'])
            failed += len(value.get('failures') or {})
    return pairs, failed


def _merge_shards(root, model, protocol, domain, split, shards, template, header,
                  expected_topics):
    thinking = bool(header.get('thinking'))
    sample = bool(header.get('sample'))
    shard_files = [_shard_path(root, model, protocol, domain, split, i, shards, template,
                               thinking, sample) for i in range(shards)]
    if not all(path.exists() for path in shard_files):
        return None
    topics, stats_list = {}, []
    for path in shard_files:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for key in ('model', 'protocol', 'template', 'thinking', 'domain', 'split',
                    'config_sha', 'prompt_sha', 'evidence_sha'):
            if payload.get(key) != header.get(key):
                raise ValueError(f'分片 {path} 的 {key} 与当前配置不一致')
        overlap = set(topics) & set(payload['topics'])
        if overlap:
            raise ValueError(f'分片 topic 重叠: {sorted(overlap)[:3]}')
        topics.update(payload['topics'])
        stats_list.append(payload.get('stats') or {})
    if set(topics) != set(expected_topics):
        # 另一分片可能仍在逐 topic 写检查点；等它完成后再合并，不能提前失败。
        missing = sorted(set(expected_topics) - set(topics))
        extra = sorted(set(topics) - set(expected_topics))
        print(f'MERGE wait {domain}/{split}: missing={missing[:3]} extra={extra[:3]}',
              flush=True)
        return None
    pairs, failed = _topic_stats(topics)
    seconds = sum(float(s.get('seconds') or 0.0) for s in stats_list)
    tokens = sum(int(s.get('prompt_tokens_total') or 0) for s in stats_list)
    generated = sum(int(s.get('generated_tokens_total') or 0) for s in stats_list)
    peak = max([float(s.get('peak_gpu_gb') or 0.0) for s in stats_list] or [0.0])
    payload = {**header,
               'topics': dict(sorted(topics.items())),
               'stats': {'pairs': pairs, 'failed': failed, 'peak_gpu_gb': peak,
                         'seconds': seconds, 'gpu_hours': seconds / 3600.0,
                         'tokens_per_second': tokens / seconds if seconds else None,
                         'all_tokens_per_second': (tokens + generated) / seconds if seconds else None,
                         'prompt_tokens_total': tokens,
                         'generated_tokens_total': generated,
                         'shards': len(shard_files),
                         'shard_stats': stats_list}}
    target = _final_path(root, model, protocol, domain, split, template, thinking,
                         sample)
    dump(target, payload)
    return target


def _resume_match(payload, header):
    keys = ('model', 'protocol', 'template', 'thinking', 'domain', 'split',
            'config_sha', 'prompt_sha', 'evidence_sha')
    same = all(payload.get(key) == header.get(key) for key in keys)
    # 上下文、思考预算与小样本范围可为 CLI 覆盖，不能只依赖配置文件哈希。
    return same and payload.get('max_input_tokens') == header.get('max_input_tokens') \
        and payload.get('max_thinking_tokens') == header.get('max_thinking_tokens') \
        and payload.get('limit') == header.get('limit') \
        and payload.get('max_items') == header.get('max_items') \
        and bool(payload.get('sample')) == bool(header.get('sample'))


def _evidence_path(root, domain, split, protocol):
    if protocol == 'fullcorpus':
        direct = Path(root) / 'evidence' / domain / 'fullcorpus.json'
        if direct.exists():
            return direct
        fallback = Path(root) / 'evidence' / 'drones' / 'fullcorpus.json'
        return fallback if fallback.exists() else direct
    return Path(root) / 'evidence' / domain / f'{split}.json'


def _build_items(topic, row, protocol, topics_source, resolver=None, max_items=None):
    if protocol == 'fullcorpus':
        items = []
        for doc_id, blocks in topics_source[topic].items():
            for block in blocks:
                text = block.get('text') or ''
                if not text:
                    if resolver is None:
                        raise ValueError('fullcorpus 块缺少原文且未提供恢复器')
                    text = resolver.text(doc_id, block['begin'], block['end'])
                items.append({'topic': topic, 'doc_id': doc_id, 'chunk': block['chunk'],
                              'passage': text, 'row': row})
                if max_items and len(items) >= max_items:
                    return items
        return items
    return [{'topic': topic, 'doc_id': doc_id, 'chunk': None, 'passage': text,
             'row': row, 'extra': extra}
            for doc_id, text, extra in candidate_items(topics_source[topic], protocol)][:max_items]


def run_domain(args, cfg, scorer, domain):
    if scorer.torch.cuda.is_available():
        scorer.torch.cuda.reset_peak_memory_stats()
    evidence_path = _evidence_path(args.output_root, domain, args.split, args.protocol)
    if not evidence_path.exists():
        print(f'MISSING evidence {evidence_path}', flush=True)
        return None
    if args.protocol == 'fullcorpus':
        evidence, topics_source = load_fullcorpus(evidence_path)
        resolver = FullCorpusResolver(domain)
        # fullcorpus 的 topics_source 是 {topic: {doc: blocks}}，query/history
        # 只在 evidence['topics'] 中；不能从块字典取值，否则全库输入为空问题。
        row_source = evidence.get('topics') or {}
    else:
        evidence, topics_source = load_evidence(evidence_path)
        resolver = None
        row_source = topics_source
    rows = {}
    for topic, value in row_source.items():
        if isinstance(value, dict):
            rows[topic] = {'topic': topic, 'query': value.get('query', ''),
                           'history': value.get('history') or '',
                           'conversation': value.get('conversation'),
                           'depth': value.get('depth', 0)}
    all_topics = sorted(rows)
    if args.limit:
        all_topics = all_topics[:args.limit]
    topics = [t for t in all_topics if assigned(t, args.shard, args.shards)]
    sample = bool(args.limit or args.max_items)
    header = _common_header(args.model, args.protocol, args.split, domain, args.template,
                            args.thinking, args.config, cfg, evidence_path,
                            {'max_input_tokens': scorer.max_tokens,
                             'max_thinking_tokens': args.max_thinking_tokens,
                             'limit': args.limit, 'max_items': args.max_items,
                             'sample': sample},
                            scorer.model_meta)
    final = _final_path(args.output_root, args.model, args.protocol, domain, args.split,
                        args.template, args.thinking, sample)
    if args.resume and final.exists():
        payload = json.loads(final.read_text(encoding='utf-8'))
        # 只有 final 覆盖本次全部期望 topic 才可跳过；部分小样本 final 不能挡住全量。
        if _resume_match(payload, header) and set(payload.get('topics') or {}) == set(all_topics):
            print(f'RESUME complete {final}', flush=True)
            return final
        print(f'RESUME final incomplete ({len(payload.get("topics") or {})}/{len(all_topics)}); '
              f'补跑缺失 topic', flush=True)
    shard_path = _shard_path(args.output_root, args.model, args.protocol, domain, args.split,
                             args.shard, args.shards, args.template, args.thinking, sample)
    done = {}
    if args.resume and shard_path.exists():
        old = json.loads(shard_path.read_text(encoding='utf-8'))
        if _resume_match(old, header):
            done = {k: v for k, v in (old.get('topics') or {}).items() if k in set(topics)}
    started = time.perf_counter()
    if scorer.batch_consistency is None:
        sample_topic = next((t for t in topics if t not in done), None)
        if sample_topic is not None:
            sample_items = _build_items(sample_topic, rows[sample_topic], args.protocol,
                                        topics_source, resolver, args.max_items)
            if sample_items:
                scorer.batch_consistency = scorer.consistency_check(sample_items[:2])
                check = scorer.batch_consistency or {}
                if check and (not check.get('within_tolerance', True)
                              or not check.get('same_sign', True)):
                    # 批量与单条不一致时退回逐条，保证最终分数不依赖批组合。
                    scorer.batch_fallback = True
                    args.batch_size = 1
                    print(f'BATCH FALLBACK {args.model}/{domain}: '
                          f'max_abs_diff={check.get("max_abs_diff")} -> batch_size=1',
                          flush=True)
    totals = {'pairs': 0, 'failed': 0, 'prompt_tokens_total': 0,
              'generated_tokens_total': 0, 'seconds': 0.0}
    last_label_info = None

    def write_shard(current_done):
        payload = {**header,
                   'prompt_sha': prompt_sha(args.template),
                   'topics': current_done,
                   'stats': {'pairs': totals['pairs'], 'failed': totals['failed'],
                             'peak_gpu_gb': scorer.torch.cuda.max_memory_allocated() / 1e9
                             if scorer.torch.cuda.is_available() else 0.0,
                             'seconds': time.perf_counter() - started,
                             'prompt_tokens_total': totals['prompt_tokens_total'],
                             'generated_tokens_total': totals['generated_tokens_total'],
                             'oom_events': scorer.oom_events,
                             'batch_consistency': scorer.batch_consistency,
                             'batch_fallback_to_single': scorer.batch_fallback},
                   'label_info': last_label_info}
        dump(shard_path, payload)

    for topic in topics:
        if topic in done:
            continue
        tick = time.perf_counter()
        items = _build_items(topic, rows[topic], args.protocol, topics_source, resolver,
                             args.max_items)
        if not items:
            done[topic] = {'scores': {}, 'input_sha': None, 'prompt_tokens': 0,
                           'seconds': 0.0, 'truncated': False, 'parse_ok': False,
                           'thinking_tokens': 0, 'failures': {'_': 'empty_candidates'}}
            write_shard(done)
            continue
        records = []
        tick = time.perf_counter()
        try:
            scored, label_info = scorer.score(items)
        except Exception as error:
            if not scorer._is_oom(error):
                raise
            scorer.torch.cuda.empty_cache()
            gc.collect()
            scorer.oom_events.append({'topic': topic, 'prompt_items': len(items),
                                      'batch': args.batch_size, 'action': 'topic_failed'})
            done[topic] = {'scores': {}, 'input_sha': None, 'prompt_tokens': 0,
                           'seconds': time.perf_counter() - tick, 'truncated': False,
                           'parse_ok': False, 'thinking_tokens': 0,
                           'failures': {'_': f'oom:{error}'}}
            print(f'OOM topic failed {topic}', flush=True)
            write_shard(done)
            continue
        elapsed = time.perf_counter() - tick
        share = elapsed / max(1, len(scored))
        for record in scored:
            record['meta']['seconds'] = share
        records.extend(scored)
        topics_output = {}
        # 同一 topic 的分数按 doc 汇总；fullcorpus 按块汇总。
        for item, record in zip(items, records):
            _record_topic([record], topics_output, args.protocol, topic,
                          (item['doc_id'], item.get('chunk')), record['meta']['flags'],
                          record['prompt'])
            totals['prompt_tokens_total'] += len(record['prompt']['input_ids'])
            totals['generated_tokens_total'] += int(record.get('generated_tokens') or 0)
            totals['seconds'] += record['meta'].get('seconds', 0.0)
            totals['pairs'] += 1
            totals['failed'] += 0 if record['parse_ok'] else 1
        done[topic] = topics_output[topic]
        _add_views({topic: done[topic]}, topics_source, args.protocol)
        last_label_info = label_info
        print(f'SCORED {args.model}/{args.protocol}/{domain}/{args.split} '
              f'{len(done)}/{len(topics)} {topic}', flush=True)
        write_shard(done)
    # 分片完成且覆盖本片全部 topic 后尝试合并；其他分片未完成时保留分片。
    if set(done) == set(topics):
        merged = _merge_shards(args.output_root, args.model, args.protocol, domain,
                               args.split, args.shards, args.template, header, all_topics)
        if merged is not None:
            print(f'MERGED {merged}', flush=True)
        else:
            print(f'SHARD complete {shard_path}; waiting for other shards', flush=True)
    return shard_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['valid', 'dev', 'fit'], default='valid')
    parser.add_argument('--protocol', choices=PROTOCOLS, required=True)
    parser.add_argument('--domains', nargs='+')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--max-thinking-tokens', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=REPO / 'configs/round3.json')
    parser.add_argument('--template', choices=['native', 'author'], default='native')
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--limit', type=int, help='小样本验证，仅取排序后的前 N 个 topic')
    parser.add_argument('--max-items', type=int, help='小样本验证，每个 topic 最多 N 篇/块')
    parser.add_argument('--device-map', choices=['auto', 'single'], default='auto')
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards, '分片编号必须小于分片总数'
    assert args.batch_size > 0 and args.max_thinking_tokens > 0
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    cfg = load_config(args.config)
    if args.max_input_tokens is None:
        score_cfg = cfg.get('score') or cfg.get('scoring') or {}
        args.max_input_tokens = int(score_cfg.get('max_length',
                                                  score_cfg.get('max_input_tokens', 4096)))
    if not args.output_root.exists():
        raise FileNotFoundError(f'输出根不存在（须先建立 T）: {args.output_root}')
    torch, tokenizer, model, meta = load_model(args.model, cfg, args.device_map)
    scorer = Scorer(torch, tokenizer, model, args, cfg)
    scorer.model_meta = meta
    print(f'LOADED {args.model} {meta}', flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for domain in domain_list(cfg, args.domains):
        run_domain(args, cfg, scorer, domain)


if __name__ == '__main__':
    main()
