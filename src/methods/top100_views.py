"""百篇候选重排：四种文本视角（LightOn-PW-4B 与本地 Qwen3.5-4B）。

本模块只负责对基线固定前 100 中的前 30 篇逐篇打分，四种视角：

- query_only：LightOn-PW-4B，空历史，原片段（full_best_chunk），native 模板；
- current_chunk：LightOn-PW-4B，给定历史，current_best_chunk 片段，native 模板；
- author_prompt：LightOn-PW-4B，给定历史，原片段，author 模板；
- qwen_check：本地 Qwen3.5-4B，给定历史，原片段，native 任务，使用自身 chat template。

统一协议：
- 关闭思考（enable_thinking=False），max_input_tokens=4096；
- 用 round3_prompts.fit_prompt/build_messages 构造提示；
- 用实际 tokenizer 通过 label_continuations 校验回答边界，不满足必须 raise；
- 取 Yes 与 No 的条件对数概率差：单 token 取答案边界最后有效位置的 FP32
  logits 差，多 token 使用完整条件对数概率差；
- 任何 history/passage/query 截断标志非零都必须 raise（协议不符），并记录
  untruncated token 数；
- 按逐对完整输入签名缓存原始分数；p（features_lighton.raw_diff）被视为
  native/full_chunk/history 已缓存条目参与复用。

输入输出：
- 输入：source_root 下的 `shared/<split>/<domain>/`（queries.json、
  candidates.jsonl/meta、features_lighton.npz/meta、bge_candidate_scores.npz/meta）、
  `indexes/bge/<domain>/`、官方语料及调用方传入的 baseline 字典；
- 输出：`<root>/views/<split>/<view_id>/<domain>.npz` 与 `.meta.json`（原子写）。

所有模型均为本地权重，禁止联网与商业 API；不读取 qrels 或任何标签。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (REPO, atomic_json, atomic_npz, candidate_order_hash,
                          config as load_cfg, enforce_offline_env, fingerprint,
                          query_keys_hash, read_json, sha256_file)
from methods import joint_lighton as jl
from methods import round3_prompts as r3p

SCHEMA_OUTPUT = 'top100-views-v1'
SCHEMA_META = 'top100-views-meta-v1'
SCHEMA_PAIR = 'top100-views-pair-v1'
VIEW_IDS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')
SPLITS = ('train', 'dev')
MAX_INPUT_TOKENS = 4096
THINKING = False

VIEW_SPECS = {
    'query_only': {
        'model': 'lighton', 'template': 'native', 'history': 'empty',
        'chunk': 'full', 'passage': 'full',
    },
    'current_chunk': {
        'model': 'lighton', 'template': 'native', 'history': 'given',
        'chunk': 'current', 'passage': 'current',
    },
    'author_prompt': {
        'model': 'lighton', 'template': 'author', 'history': 'given',
        'chunk': 'full', 'passage': 'full',
    },
    'qwen_check': {
        'model': 'qwen', 'template': 'native', 'history': 'given',
        'chunk': 'full', 'passage': 'full',
    },
}

# 与 src/retrieval/joint_bge.py 写入 bge_candidate_scores.meta.json 的定义逐字一致。
EXPECTED_TEXT_SHA_DEFINITION = (
    'sha256(utf8(best full-view chunk text)); single-chunk docs use original content; '
    'otherwise tokenizer.decode(content_tokens[begin:end], skip_special_tokens=False)')

TRUNC_HISTORY = 1
TRUNC_PASSAGE = 2
TRUNC_QUERY = 4


class TruncationProtocolError(ValueError):
    """提示触发 history/passage/query 截断，违反固定协议。"""


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _code_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
            text=True, timeout=20, stderr=subprocess.DEVNULL).strip() or None
    except Exception:  # pragma: no cover - 诊断字段
        return None


def normalize_history(value: Any) -> str:
    text = str(value or '')
    return text if text.strip() else ''


def _is_truncated(flags: Mapping[str, Any]) -> bool:
    return bool(flags.get('history_truncated') or flags.get('passage_truncated')
                or flags.get('query_truncated'))


def _flags_to_int(flags: Mapping[str, Any]) -> int:
    value = 0
    if flags.get('history_truncated'):
        value |= TRUNC_HISTORY
    if flags.get('passage_truncated'):
        value |= TRUNC_PASSAGE
    if flags.get('query_truncated'):
        value |= TRUNC_QUERY
    return value


# --------------------------------------------------------------------------- 模型身份

def _validate_max_input(spec: Mapping[str, Any], label: str) -> None:
    if 'max_input_tokens' in spec and spec['max_input_tokens'] is not None:
        if int(spec['max_input_tokens']) != MAX_INPUT_TOKENS:
            raise ValueError(
                f'{label}.max_input_tokens={spec["max_input_tokens"]} '
                f'与固定协议 {MAX_INPUT_TOKENS} 不一致')


def _qwen_spec(cfg: Mapping[str, Any]) -> dict:
    raw = cfg.get('qwen') if isinstance(cfg, Mapping) else None
    if raw is None:
        raise ValueError('配置缺少 qwen 段（本地 Qwen3.5-4B 目录/键）')
    if isinstance(raw, str):
        spec: dict = {'dir': raw}
    elif isinstance(raw, Mapping):
        spec = dict(raw)
    else:
        raise ValueError(f'qwen 配置类型非法: {type(raw).__name__}')
    key = str(spec.get('key') or spec.get('model_key') or 'qwen3.5-4b')
    registry = None
    try:
        from data import round3_models  # type: ignore
        registry = round3_models.meta(key)
    except Exception:
        registry = None
    directory = spec.get('dir') or spec.get('path') or spec.get('model_dir')
    if directory is None:
        if registry is None:
            raise ValueError(f'qwen 配置缺少目录，且无法从模型注册表解析键 {key}')
        directory = registry['dir']
    directory = Path(str(directory)).expanduser()
    repo = spec.get('repo')
    revision = spec.get('revision')
    if registry is not None:
        repo = repo or registry.get('repo')
        revision = revision or registry.get('revision')
    if not repo or not revision:
        raise ValueError(f'qwen 配置或模型注册表缺少 repo/revision: key={key}')
    precision = str(spec.get('precision', 'bfloat16')).lower()
    if precision not in ('bfloat16', 'bf16'):
        raise ValueError(f'本协议只允许 BF16 前向: {spec.get("precision")}')
    if isinstance(spec.get('thinking'), bool) and spec.get('thinking'):
        raise ValueError('本协议关闭 Qwen 思考，配置不得启用 thinking')
    template = str(spec.get('template', 'native'))
    if template != 'native':
        raise ValueError(f'qwen_check 只允许 native 任务模板: {template}')
    if spec.get('native_prompt_version') is not None and \
            spec.get('native_prompt_version') != r3p.PROMPT_VERSION:
        raise ValueError(
            f'qwen 模板协议版本不一致: {r3p.PROMPT_VERSION} != '
            f'{spec.get("native_prompt_version")}')
    _validate_max_input(spec, 'qwen')
    return {
        'key': key, 'dir': directory, 'repo': str(repo), 'revision': str(revision),
        'license': spec.get('license') or (registry or {}).get('license'),
        'precision': 'bfloat16', 'template': 'native',
        'prompt_sha': r3p.prompt_sha('native'),
        'prompt_version': r3p.PROMPT_VERSION, 'thinking': False,
    }


def _qwen_identity(cfg: Mapping[str, Any]) -> dict:
    spec = _qwen_spec(cfg)
    root = Path(spec['dir'])
    if not root.exists():
        raise FileNotFoundError(f'Qwen 模型目录不存在: {root}')
    verified = root / 'verified.json'
    if not verified.exists():
        raise FileNotFoundError(f'Qwen 缺少 verified.json: {verified}')
    record = read_json(verified)
    if record.get('repo') != spec['repo']:
        raise ValueError(f'Qwen repo 不一致: {record.get("repo")} != {spec["repo"]}')
    if record.get('revision') != spec['revision']:
        raise ValueError(
            f'Qwen revision 不一致: {record.get("revision")} != {spec["revision"]}')
    if record.get('key') is not None and str(record['key']) != spec['key']:
        raise ValueError(f'Qwen verified 键不一致: {record.get("key")} != {spec["key"]}')
    if record.get('dir') is not None:
        try:
            record_dir = Path(str(record['dir'])).expanduser().resolve()
        except Exception:
            record_dir = None
        if record_dir is not None and record_dir != root.resolve():
            raise ValueError(f'Qwen verified 目录不一致: {record.get("dir")} != {root}')
    for item in record.get('files', []):
        local = root / str(item['file'])
        if not local.exists():
            raise FileNotFoundError(f'Qwen 权重缺文件: {local}')
        if 'bytes' in item and local.stat().st_size != int(item['bytes']):
            raise ValueError(f'Qwen 文件大小不一致: {item["file"]}')
    model_sha = sha256_file(verified)
    return {
        'view_id': 'qwen_check',
        'key': spec['key'],
        'family': 'qwen',
        'repo': spec['repo'],
        'revision': spec['revision'],
        'model_sha': model_sha,
        'dir': str(root),
        'license': spec.get('license'),
        'precision': 'bfloat16',
        'template': 'native',
        'thinking': False,
        'prompt_sha': r3p.prompt_sha('native'),
        'prompt_version': r3p.PROMPT_VERSION,
        'max_input_tokens': MAX_INPUT_TOKENS,
    }


def model_identity_for(view_id: str, cfg: Mapping[str, Any],
                       source_root: Path | str | None = None) -> dict:
    """返回并校验某个视角的模型身份。

    LightOn 视角复用 joint_lighton.model_identity（按视角强制 native/author 模板）；
    qwen_check 校验本地目录 verified.json 的 repo/revision/dir 与文件大小。
    """
    del source_root  # 预留接口；身份只依赖本地模型目录与配置
    if view_id not in VIEW_IDS:
        raise ValueError(f'未知文本视角: {view_id!r}; 可选 {VIEW_IDS}')
    if VIEW_SPECS[view_id]['model'] == 'qwen':
        return _qwen_identity(cfg)
    if 'lighton' not in cfg:
        raise ValueError('配置缺少 lighton 段')
    spec = dict(cfg['lighton'])
    _validate_max_input(spec, 'lighton')
    if spec.get('native_prompt_version') is None:
        spec['native_prompt_version'] = r3p.PROMPT_VERSION
    template = VIEW_SPECS[view_id]['template']
    adjusted = dict(cfg)
    adjusted['lighton'] = dict(spec, template=template, thinking=False)
    info = jl.model_identity(adjusted)
    if info.get('template') != template:
        raise ValueError(f'LightOn 模板不一致: {info.get("template")} != {template}')
    expected_sha = r3p.prompt_sha(template)
    if info.get('prompt_sha') != expected_sha:
        raise ValueError('LightOn prompt_sha 与固定模板不一致')
    if bool(info.get('thinking', False)):
        raise ValueError('LightOn 身份必须关闭思考')
    result = dict(info)
    result.update({
        'view_id': view_id,
        'family': 'lighton',
        'template': template,
        'prompt_sha': expected_sha,
        'thinking': False,
        'max_input_tokens': MAX_INPUT_TOKENS,
    })
    return result


# --------------------------------------------------------------------------- 签名

def view_pair_signature(model_info: Mapping[str, Any], template: str,
                        prompt_sha_value: str, max_input_tokens: int,
                        query_row: Mapping[str, Any], doc_id: str,
                        chunk_index: int, text_sha: str,
                        history: str | None = None) -> str:
    """逐对完整输入签名；任何模型/模板/输入/预算变化都会得到新签名。"""
    for key in ('repo', 'revision', 'model_sha'):
        if not model_info.get(key):
            raise ValueError(f'model_info 缺少 {key}')
    if bool(query_row.get('thinking', False)):
        raise ValueError('查询行不得启用 thinking')
    if history is None:
        history_value = normalize_history(query_row.get('history'))
    else:
        history_value = normalize_history(history)
    payload = {
        'schema': SCHEMA_PAIR,
        'model_repo': str(model_info['repo']),
        'model_revision': str(model_info['revision']),
        'model_sha': str(model_info['model_sha']),
        'template': str(template),
        'prompt_sha': str(prompt_sha_value),
        'thinking': False,
        'max_input_tokens': int(max_input_tokens),
        'split': str(query_row.get('split', '')),
        'domain': str(query_row.get('domain', '')),
        'conversation': str(query_row.get('conversation', '')),
        'turn': int(query_row.get('turn', 0)),
        'topic': str(query_row.get('topic', '')),
        'query': str(query_row.get('query', '')),
        'history': history_value,
        'doc_id': str(doc_id),
        'chunk_index': int(chunk_index),
        'text_sha': str(text_sha),
    }
    return fingerprint(payload)


# --------------------------------------------------------------------------- 提示与边界

def build_view_prompt(tokenizer, query_row: Mapping[str, Any], passage: str,
                      view_id: str, max_input_tokens: int = MAX_INPUT_TOKENS
                      ) -> tuple[dict, dict]:
    """按视角固定历史/模板构造提示并检查截断（不修改输入）。"""
    spec = VIEW_SPECS[view_id]
    history = '' if spec['history'] == 'empty' else normalize_history(
        query_row.get('history'))
    row = {'query': str(query_row.get('query', '')), 'history': history}
    prompt, flags = r3p.fit_prompt(
        tokenizer, row, passage or '', thinking=False, template=spec['template'],
        max_tokens=int(max_input_tokens))
    if not prompt.get('input_ids'):
        raise ValueError(f'{view_id}: 生成空提示词')
    if int(len(prompt['input_ids'])) > int(max_input_tokens):
        raise TruncationProtocolError(
            f'{view_id}: 提示 token 数 {len(prompt["input_ids"])} 超过上限 {max_input_tokens}')
    if _is_truncated(flags):
        raise TruncationProtocolError(
            f'{view_id}: 提示发生截断 history={bool(flags.get("history_truncated"))} '
            f'passage={bool(flags.get("passage_truncated"))} '
            f'query={bool(flags.get("query_truncated"))}')
    if int(flags.get('max_input_tokens') or 0) != int(max_input_tokens):
        raise ValueError('fit_prompt 返回的 max_input_tokens 不一致')
    return prompt, flags


def validate_answer_boundary(tokenizer, prompt: Mapping[str, Any]) -> dict:
    """用实际 tokenizer 校验 Yes/No 回答边界，不满足必须 raise。"""
    if not prompt.get('input_ids'):
        raise ValueError('空提示词无法校验回答边界')
    forms = []
    for label in r3p.LABELS:
        form = r3p.label_continuations(tokenizer, prompt, label)
        if not form[2]:
            raise ValueError(
                f'答案起点标签 token 边界无法验证: {label}={form[0]!r}')
        if not form[1]:
            raise ValueError(f'标签 {label} 分词为空')
        forms.append(form)
    return {
        'yes_form': forms[0][0], 'no_form': forms[1][0],
        'yes_tokens': [int(x) for x in forms[0][1]],
        'no_tokens': [int(x) for x in forms[1][1]],
        'yes_tokens_n': len(forms[0][1]),
        'no_tokens_n': len(forms[1][1]),
        'boundary_exact': True,
    }


# --------------------------------------------------------------------------- 打分器

class QwenScorer(jl.LightOnScorer):
    """本地 Qwen3.5-4B 非思考打分器（BF16 前向，FP32 Yes/No 条件概率差）。

    前向打分固定右 padding，position_ids/attention_mask 处理与 LightOn 一致；
    额外记录左/右 padding 一致性、batch/single 一致性、梯度无关状态，并继承
    OOM 自动减批逻辑。
    """

    def __init__(self, torch, tokenizer, model, batch_size: int = 8,
                 max_input_tokens: int = MAX_INPUT_TOKENS, template: str = 'native'):
        if template != 'native':
            raise ValueError(f'QwenScorer 只支持 native 任务模板: {template}')
        super().__init__(torch, tokenizer, model, batch_size=batch_size,
                         max_input_tokens=max_input_tokens, template=template)
        self.padding_consistency: dict | None = None
        self.padding_fallback = False
        self.grad_free = True
        self.model_requires_grad = False
        for parameter in model.parameters():
            if hasattr(parameter, 'requires_grad_'):
                parameter.requires_grad_(False)
            if getattr(parameter, 'requires_grad', False):
                self.model_requires_grad = True

    def _forward_logits_side(self, token_lists, side: str):
        previous = self.tokenizer.padding_side
        self.tokenizer.padding_side = side
        try:
            inputs = self._padded(token_lists)
        finally:
            self.tokenizer.padding_side = previous
        positions = (inputs['attention_mask'].cumsum(-1) - 1).clamp_min(0)
        inputs['position_ids'] = positions.masked_fill(inputs['attention_mask'] == 0, 0)
        with self.torch.inference_mode():
            try:
                logits = self.model(**inputs).logits
            except TypeError:
                inputs.pop('position_ids', None)
                logits = self.model(**inputs).logits
        return logits, inputs['attention_mask']

    def _single_token_scores_side(self, prompts, yes_id, no_id, side: str):
        token_lists = [list(map(int, p['input_ids'])) for p in prompts]
        logits, mask = self._forward_logits_side(token_lists, side)
        indices = []
        for row, ids in enumerate(token_lists):
            mask_row = mask[row].tolist()
            first_real = 0
            for idx, value in enumerate(mask_row):
                if value:
                    first_real = idx
                    break
            indices.append(int(first_real) + len(ids) - 1)
        rows = self.torch.arange(logits.shape[0], device=logits.device)
        columns = self.torch.tensor(indices, device=logits.device,
                                    dtype=self.torch.long)
        values = logits[rows, columns, :].float()
        logp = self.torch.log_softmax(values, dim=-1)
        return (logp[:, yes_id] - logp[:, no_id]).cpu().tolist()

    def _conditional_logprob_side(self, token_lists, starts, side: str):
        logits, mask = self._forward_logits_side(token_lists, side)
        result = []
        width = logits.shape[1]
        for row, (ids, mask_row, start) in enumerate(zip(token_lists, mask, starts)):
            first_real = 0
            for idx, value in enumerate(mask_row.tolist()):
                if value:
                    first_real = idx
                    break
            begin = int(first_real) + int(start)
            if begin < 1:
                raise ValueError('标签起点必须晚于第一个 token')
            positions = logits[row, begin - 1:width - 1, :].float()
            targets = self.torch.tensor(ids[start:], device=positions.device,
                                        dtype=self.torch.long)
            logp = self.torch.log_softmax(positions, dim=-1)
            result.append(float(logp[
                self.torch.arange(len(targets), device=logp.device), targets].sum()))
        return result

    def _scores_with_side(self, prompts, yes_ids, no_ids, side: str):
        if len(yes_ids) == 1 and len(no_ids) == 1:
            return self._single_token_scores_side(prompts, yes_ids[0], no_ids[0], side)
        starts = [len(p['input_ids']) for p in prompts]
        yes = self._conditional_logprob_side(
            [list(map(int, p['input_ids'])) + list(yes_ids) for p in prompts],
            starts, side)
        no = self._conditional_logprob_side(
            [list(map(int, p['input_ids'])) + list(no_ids) for p in prompts],
            starts, side)
        return [float(y - n) for y, n in zip(yes, no)]

    def padding_consistency_check(self, prompts: Sequence[Mapping[str, Any]]
                                  ) -> dict | None:
        if not prompts:
            return None
        sample = list(prompts[:2])
        forms = [r3p.label_continuations(self.tokenizer, sample[0], label)
                 for label in r3p.LABELS]
        if not all(form[2] for form in forms):
            raise ValueError('答案起点标签 token 边界无法验证: ' +
                             ', '.join(f'{label}={form[0]}'
                                       for label, form in zip(r3p.LABELS, forms)))
        yes_ids, no_ids = forms[0][1], forms[1][1]
        right = self._scores_with_side(sample, yes_ids, no_ids, 'right')
        left = self._scores_with_side(sample, yes_ids, no_ids, 'left')
        maximum = max(abs(a - b) for a, b in zip(right, left))
        dtype = next(self.model.parameters()).dtype
        atol = 5e-4 if dtype in (self.torch.float32, self.torch.float64) else 0.25
        result = {
            'checked': len(sample), 'max_abs_diff': float(maximum), 'atol': atol,
            'within_tolerance': bool(maximum <= atol),
            'same_sign': all((a > 0) == (b > 0) for a, b in zip(right, left)),
            'right_scores': [float(x) for x in right],
            'left_scores': [float(x) for x in left],
            'scoring_padding': 'right',
        }
        self.padding_consistency = result
        if not result['within_tolerance'] or not result['same_sign']:
            self.padding_fallback = True
            self.batch_fallback = True
            self.batch_size = 1
        return result

    def consistency_check(self, prompts: Sequence[Mapping[str, Any]]
                          ) -> dict | None:
        if not prompts:
            return None
        sample = list(prompts[:2])
        batch_result = None
        saved = self.batch_size
        if len(sample) >= 2:
            batch_result = super().consistency_check(sample)
        padding_result = self.padding_consistency_check(sample)
        # super() 可能因 batch 不一致把 batch_size 降到 1；一致性检查后再统一处理。
        self.batch_size = max(1, int(saved))
        dtype = next(self.model.parameters()).dtype
        atol = 5e-4 if dtype in (self.torch.float32, self.torch.float64) else 0.25
        within = True
        same_sign = True
        maximum = 0.0
        if batch_result is not None:
            within = within and bool(batch_result.get('within_tolerance'))
            same_sign = same_sign and bool(batch_result.get('same_sign'))
            maximum = max(maximum, float(batch_result.get('max_abs_diff', 0.0)))
            atol = batch_result.get('atol', atol)
        if padding_result is not None:
            within = within and bool(padding_result.get('within_tolerance'))
            same_sign = same_sign and bool(padding_result.get('same_sign'))
            maximum = max(maximum, float(padding_result.get('max_abs_diff', 0.0)))
        result = {
            'checked': len(sample),
            'max_abs_diff': float(maximum),
            'atol': atol,
            'within_tolerance': bool(within),
            'same_sign': bool(same_sign),
            'dtype': str(dtype).replace('torch.', ''),
            'batch': batch_result,
            'padding': padding_result,
            'padding_sides': ['right', 'left'],
            'grad_free': bool(self.grad_free and not self.model_requires_grad),
            'model_requires_grad': bool(self.model_requires_grad),
        }
        self.consistency = result
        if not within or not same_sign:
            self.batch_fallback = True
            self.batch_size = 1
        return result


def load_qwen_scorer(cfg: Mapping[str, Any], batch_size: int | None = None,
                     max_input_tokens: int | None = None,
                     template: str = 'native', device: str = 'cuda',
                     model_info: Mapping[str, Any] | None = None,
                     scorer_cls=QwenScorer) -> QwenScorer:
    """加载本地 Qwen3.5-4B；优先 round3_models.load，禁止联网回退。"""
    enforce_offline_env()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    info = dict(model_info or model_identity_for('qwen_check', cfg))
    if template != 'native':
        raise ValueError(f'Qwen 打分仅支持 native 模板: {template}')
    max_input_tokens = int(max_input_tokens or MAX_INPUT_TOKENS)
    if max_input_tokens != MAX_INPUT_TOKENS:
        raise ValueError(f'Qwen max_input_tokens 必须为 {MAX_INPUT_TOKENS}')
    spec = _qwen_spec(cfg)
    if batch_size is None:
        qwen_cfg = cfg.get('qwen') if isinstance(cfg.get('qwen'), Mapping) else {}
        batch_size = qwen_cfg.get('batch_size', 8)
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError('batch_size 必须为正')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('本地 Qwen 打分需要 CUDA GPU；请在服务器分配卡上运行')
    torch.manual_seed(int(cfg.get('seed', 42)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_root = Path(info['dir'])
    torch2, tokenizer, model, meta = None, None, None, None
    loaded = False
    fallback_error = None
    try:
        from data import round3_models  # type: ignore
        entry = round3_models.meta(spec['key'])
        if Path(str(entry['dir'])).expanduser().resolve() == model_root.resolve():
            torch2, tokenizer, model, meta = round3_models.load(
                spec['key'], device=device, verify_sizes=True,
                trust_remote_code=False)
            loaded = True
    except Exception as error:
        fallback_error = repr(error)
    if not loaded:
        import transformers
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(model_root), local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'left'
        model = None
        errors = []
        for name in ('AutoModelForImageTextToText', 'AutoModelForCausalLM',
                     'AutoModelForMultimodalLM'):
            loader = getattr(transformers, name, None)
            if loader is None:
                continue
            try:
                model = loader.from_pretrained(
                    str(model_root), local_files_only=True, trust_remote_code=False,
                    dtype=torch.bfloat16, attn_implementation='sdpa',
                    device_map={'': device})
                break
            except Exception as error:
                errors.append(f'{name}: {error}')
        if model is None:
            raise RuntimeError('无法本地加载 Qwen 模型:\n' + '\n'.join(errors))
        model = model.eval()
        torch2 = torch
        meta = {k: info[k] for k in ('repo', 'revision', 'license', 'precision')}
        meta['fallback_reason'] = fallback_error
    if meta.get('repo') not in (None, spec['repo']) or \
            meta.get('revision') not in (None, spec['revision']):
        raise ValueError('已加载 Qwen 权重与配置版本不一致')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    if torch2.cuda.is_available():
        torch2.cuda.reset_peak_memory_stats()
    scorer = scorer_cls(torch2, tokenizer, model, batch_size=batch_size,
                        max_input_tokens=max_input_tokens, template='native')
    scorer.model_meta = {**info, **{k: v for k, v in meta.items()
                                    if k in ('load', 'dtype', 'class')}}
    scorer.gpu = jl.gpu_snapshot()
    return scorer


def load_view_scorer(view_id: str, cfg: Mapping[str, Any], device: str = 'cuda',
                     batch_size: int | None = None,
                     max_input_tokens: int = MAX_INPUT_TOKENS,
                     template: str | None = None,
                     model_info: Mapping[str, Any] | None = None):
    """按视角加载本地打分器；LightOn 复用 joint_lighton.load_lighton_scorer。"""
    info = dict(model_info or model_identity_for(view_id, cfg))
    template = template or VIEW_SPECS[view_id]['template']
    if view_id == 'qwen_check':
        return load_qwen_scorer(cfg, batch_size=batch_size,
                                max_input_tokens=max_input_tokens,
                                template='native', device=device,
                                model_info=info)
    adjusted = dict(cfg)
    adjusted['lighton'] = dict(cfg['lighton'], template=template, thinking=False)
    scorer = jl.load_lighton_scorer(
        adjusted, batch_size=batch_size, max_input_tokens=max_input_tokens,
        template=template, device=device)
    scorer.model_meta = info
    return scorer


def load_prompt_tokenizer(view_id: str, cfg: Mapping[str, Any],
                          model_info: Mapping[str, Any] | None = None):
    """只加载分词器（不加载模型权重），用于构造并校验提示。"""
    enforce_offline_env()
    info = model_info or model_identity_for(view_id, cfg)
    directory = Path(str(info['dir']))
    if not directory.exists():
        raise FileNotFoundError(f'模型分词器目录不存在: {directory}')
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None and getattr(tokenizer, 'eos_token', None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# --------------------------------------------------------------------------- 调用注入

def _invoke_callable(fn, context: Mapping[str, Any], ordered: Sequence[Any]):
    """按参数名或位置调用可注入工厂（兼容多种测试替身签名）。"""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*ordered)
    params = [p for p in signature.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL
                  for p in signature.parameters.values())
    if varargs and not params:
        return fn(*ordered)
    if any(p.kind == inspect.Parameter.POSITIONAL_ONLY for p in params):
        n = len([p for p in params if p.default is inspect.Parameter.empty])
        n = n or len(params) or len(ordered)
        return fn(*ordered[:n])
    kwargs = {}
    missing = False
    for param in params:
        if param.name in context:
            kwargs[param.name] = context[param.name]
        elif param.default is inspect.Parameter.empty:
            missing = True
            break
    if not missing:
        try:
            return fn(**kwargs)
        except TypeError as error:
            # 若替身使用非常规参数名，退回标准位置顺序（仅对签名不匹配情况）。
            if 'unexpected keyword argument' not in str(error) and \
                    'positional argument' not in str(error):
                raise
    n = len([p for p in params if p.default is inspect.Parameter.empty])
    if n == 0:
        n = len(params)
    return fn(*(ordered[:max(1, n)] if n else ordered))


def _resolve_prompt_tokenizer(factory, view_id: str, cfg: Mapping[str, Any],
                              model_info: Mapping[str, Any], source_root: Path):
    context = {
        'view_id': view_id, 'cfg': cfg, 'config': cfg,
        'model_info': model_info, 'info': model_info, 'identity': model_info,
        'model': model_info, 'source_root': source_root,
    }
    if factory is None:
        return load_prompt_tokenizer(view_id, cfg, model_info)
    return _invoke_callable(factory, context, (view_id, cfg, model_info))


def _resolve_scorer_factory(factory, view_id: str, cfg: Mapping[str, Any],
                            device: str, batch_size: int | None,
                            max_input_tokens: int, template: str,
                            model_info: Mapping[str, Any]):
    if factory is None:
        return load_view_scorer(view_id, cfg, device=device, batch_size=batch_size,
                                max_input_tokens=max_input_tokens,
                                template=template, model_info=model_info)
    context = {
        'view_id': view_id, 'cfg': cfg, 'config': cfg, 'device': device,
        'batch_size': batch_size, 'max_input_tokens': max_input_tokens,
        'max_tokens': max_input_tokens, 'template': template,
        'model_info': model_info, 'info': model_info, 'identity': model_info,
        'model': model_info,
    }
    ordered = (view_id, cfg, device, batch_size, max_input_tokens, template,
               model_info)
    return _invoke_callable(factory, context, ordered)


# --------------------------------------------------------------------------- 源数据与基线校验

def _default_candidate_cfg(cfg: Mapping[str, Any]) -> dict:
    result = dict(cfg)
    candidate = dict(cfg.get('candidate') or {})
    candidate.setdefault('pool_size', 150)
    result['candidate'] = candidate
    return result


def _load_source_data(source_root: Path, cfg: Mapping[str, Any], split: str,
                      domain: str) -> dict:
    base = source_root / 'shared' / split / domain
    if not (base / 'queries.json').exists():
        raise FileNotFoundError(f'缺少查询表（域缺失）: {base / "queries.json"}')
    queries = jl.load_query_table(source_root, split, domain)
    candidates_by_topic, cand_meta = jl.load_candidate_table(
        source_root, split, domain, queries, _default_candidate_cfg(cfg))
    src_topics = [str(q['topic']) for q in queries]
    src_docs = [[str(c['doc_id']) for c in items] for items in candidates_by_topic]
    pool = len(src_docs[0])
    if pool <= 0 or any(len(row) != pool for row in src_docs):
        raise ValueError(f'{domain}/{split}: 候选池大小不一致')
    qhash = query_keys_hash(queries)
    chash = candidate_order_hash(src_topics, src_docs)

    fpath = base / 'features_lighton.npz'
    fmeta_path = base / 'features_lighton.meta.json'
    if not fpath.exists() or not fmeta_path.exists():
        raise FileNotFoundError(f'缺少 features_lighton: {fpath}')
    fmeta = read_json(fmeta_path)
    if fmeta.get('split') not in (None, split) or fmeta.get('domain') not in (None, domain):
        raise jl.CacheProtocolError('features_lighton.meta split/domain 与路径不一致')
    if 'query_hash' in fmeta and fmeta.get('query_hash') != qhash:
        raise jl.CacheProtocolError('features_lighton.meta query_hash 不一致')
    if 'candidate_hash' in fmeta and fmeta.get('candidate_hash') != chash:
        raise jl.CacheProtocolError('features_lighton.meta candidate_hash 不一致')
    if fmeta.get('truncated_pairs') not in (None, 0) and \
            int(fmeta.get('truncated_pairs') or 0) != 0:
        raise jl.CacheProtocolError('features_lighton 含截断对，违反固定协议')
    trunc_counts = fmeta.get('truncation_counts') or {}
    if any(int(v or 0) != 0 for v in trunc_counts.values()):
        raise jl.CacheProtocolError('features_lighton 截断计数非零，违反固定协议')
    if fmeta.get('template') not in (None, 'native'):
        raise jl.CacheProtocolError('features_lighton 模板不是 native')
    if fmeta.get('prompt_sha') not in (None, r3p.prompt_sha('native')):
        raise jl.CacheProtocolError('features_lighton prompt_sha 与 native 模板不一致')
    if fmeta.get('prompt_version') not in (None, r3p.PROMPT_VERSION):
        raise jl.CacheProtocolError('features_lighton 提示协议版本不一致')
    if fmeta.get('thinking') not in (None, False):
        raise jl.CacheProtocolError('features_lighton 必须关闭思考')
    if fmeta.get('max_input_tokens') is not None and \
            int(fmeta['max_input_tokens']) != MAX_INPUT_TOKENS:
        raise jl.CacheProtocolError('features_lighton max_input_tokens 与固定协议不一致')
    with np.load(fpath, allow_pickle=False) as data:
        for key in ('raw_diff', 'best_chunk'):
            if key not in data.files:
                raise jl.CacheProtocolError(f'features_lighton.npz 缺少 {key}')
        raw_diff = np.asarray(data['raw_diff'], dtype=np.float64)
        features_best_chunk = np.asarray(data['best_chunk'])
    if raw_diff.ndim != 2 or raw_diff.shape != (len(src_topics), pool):
        raise jl.CacheProtocolError(
            f'features_lighton raw_diff 形状 {raw_diff.shape} != {(len(src_topics), pool)}')
    if features_best_chunk.shape != raw_diff.shape:
        raise jl.CacheProtocolError('features_lighton best_chunk 形状不一致')
    if not np.isfinite(raw_diff).all():
        raise jl.CacheProtocolError('features_lighton raw_diff 含非有限值')
    if not np.issubdtype(features_best_chunk.dtype, np.integer):
        if not np.isfinite(features_best_chunk.astype(np.float64)).all() or \
                np.any(features_best_chunk.astype(np.float64) !=
                       np.floor(features_best_chunk.astype(np.float64))):
            raise jl.CacheProtocolError('features_lighton best_chunk 非整数')
    features_best_chunk = features_best_chunk.astype(np.int64)

    bpath = base / 'bge_candidate_scores.npz'
    bmeta_path = base / 'bge_candidate_scores.meta.json'
    if not bpath.exists() or not bmeta_path.exists():
        raise FileNotFoundError(f'缺少 bge_candidate_scores: {bpath}')
    bmeta = read_json(bmeta_path)
    if bmeta.get('text_sha_definition') != EXPECTED_TEXT_SHA_DEFINITION:
        raise jl.CacheProtocolError(
            'bge_candidate_scores.meta text_sha_definition 与固定定义不符')
    if bmeta.get('split') not in (None, split) or bmeta.get('domain') not in (None, domain):
        raise jl.CacheProtocolError('bge_candidate_scores.meta split/domain 不一致')
    if bmeta.get('scores_sha256') is not None and \
            bmeta['scores_sha256'] != sha256_file(bpath):
        raise jl.CacheProtocolError('bge_candidate_scores 文件哈希与 meta 不一致')
    with np.load(bpath, allow_pickle=False) as data:
        for key in ('full_best_chunk', 'current_best_chunk', 'chunk_count', 'text_sha'):
            if key not in data.files:
                raise jl.CacheProtocolError(f'bge_candidate_scores.npz 缺少 {key}')
        bge_topics_value = data['topics'] if 'topics' in data.files else None
        full_best_chunk = np.asarray(data['full_best_chunk'])
        current_best_chunk = np.asarray(data['current_best_chunk'])
        chunk_count = np.asarray(data['chunk_count'])
        text_sha = np.asarray(data['text_sha'], dtype=str)
    if bge_topics_value is None:
        bge_topics_value = bmeta.get('topics')
    if bge_topics_value is not None:
        bge_topics = [str(x) for x in list(bge_topics_value)]
        if len(bge_topics) != len(set(bge_topics)):
            raise jl.CacheProtocolError('bge_candidate_scores topics 重复')
        if set(bge_topics) != set(src_topics):
            raise jl.CacheProtocolError('bge_candidate_scores topics 与查询表不一致')
        order = {topic: idx for idx, topic in enumerate(bge_topics)}
        reorder = [order[t] for t in src_topics]
        full_best_chunk = full_best_chunk[reorder]
        current_best_chunk = current_best_chunk[reorder]
        chunk_count = chunk_count[reorder]
        text_sha = text_sha[reorder]
    for name, array in (('full_best_chunk', full_best_chunk),
                        ('current_best_chunk', current_best_chunk),
                        ('chunk_count', chunk_count),
                        ('text_sha', text_sha)):
        if array.shape != (len(src_topics), pool):
            raise jl.CacheProtocolError(
                f'bge_candidate_scores {name} 形状 {array.shape} != '
                f'{(len(src_topics), pool)}')
    full_best_chunk = full_best_chunk.astype(np.int64)
    current_best_chunk = current_best_chunk.astype(np.int64)
    chunk_count = chunk_count.astype(np.int64)
    if not np.array_equal(full_best_chunk, features_best_chunk):
        raise jl.CacheProtocolError(
            'features_lighton.best_chunk != bge_candidate_scores.full_best_chunk')
    if np.any(chunk_count < 1):
        raise jl.CacheProtocolError('bge_candidate_scores chunk_count < 1')
    if np.any(full_best_chunk < 0) or np.any(full_best_chunk >= chunk_count):
        raise jl.MissingBestChunkError('bge_candidate_scores full_best_chunk 越界')
    if np.any(current_best_chunk < 0) or np.any(current_best_chunk >= chunk_count):
        raise jl.MissingBestChunkError('bge_candidate_scores current_best_chunk 越界')
    for row in text_sha:
        for value in row:
            if len(str(value)) != 64:
                raise jl.CacheProtocolError('bge_candidate_scores text_sha 长度非法')
    return {
        'queries': queries,
        'topics': src_topics,
        'docs': src_docs,
        'pool': pool,
        'raw_diff': raw_diff,
        'features_meta': fmeta,
        'bge_meta': bmeta,
        'bge_full_best_chunk': full_best_chunk,
        'bge_current_best_chunk': current_best_chunk,
        'bge_chunk_count': chunk_count,
        'bge_text_sha': text_sha,
        'candidate_meta': cand_meta,
    }


def _as_int(value: Any, context: str) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f'{context}: 非法整数: {value!r}')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or float(value) != math.floor(float(value)):
            raise ValueError(f'{context}: 非法整数: {value!r}')
        return int(value)
    try:
        return int(str(value).strip())
    except Exception as error:
        raise ValueError(f'{context}: 非法整数: {value!r}') from error


def _row_sequence(value: Any, topics: Sequence[str], name: str) -> list:
    if isinstance(value, Mapping):
        missing = [t for t in topics if t not in value]
        if missing:
            raise ValueError(f'baseline[{name}] 缺少 topic: {missing[:3]}')
        extra = set(value) - set(topics)
        if extra:
            raise ValueError(f'baseline[{name}] 含额外 topic: {sorted(extra)[:3]}')
        return [value[t] for t in topics]
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            raise ValueError(f'baseline[{name}] 形状非法')
        rows = list(value)
    elif isinstance(value, (list, tuple)):
        rows = list(value)
    else:
        raise ValueError(f'baseline[{name}] 类型非法: {type(value).__name__}')
    if len(rows) != len(topics):
        raise ValueError(f'baseline[{name}] 行数 {len(rows)} != {len(topics)}')
    return rows


def _validate_features_identity(fmeta: Mapping[str, Any], cfg: Mapping[str, Any],
                                model_info: Mapping[str, Any] | None) -> None:
    lighton = cfg.get('lighton') if isinstance(cfg, Mapping) else None
    if isinstance(lighton, Mapping):
        for meta_key, cfg_key in (('model_repo', 'repo'), ('model_revision', 'revision')):
            if fmeta.get(meta_key) is not None and lighton.get(cfg_key) is not None and \
                    str(fmeta[meta_key]) != str(lighton[cfg_key]):
                raise jl.CacheProtocolError(
                    f'features_lighton.{meta_key} 与配置不一致: '
                    f'{fmeta[meta_key]} != {lighton[cfg_key]}')
    if model_info is not None and fmeta.get('model_sha') is not None and \
            fmeta.get('model_sha') != model_info.get('model_sha'):
        raise jl.CacheProtocolError('features_lighton.model_sha 与当前 LightOn 身份不一致')


def _normalize_baseline(baseline: Mapping[str, Any], src: Mapping[str, Any],
                        cfg: Mapping[str, Any], split: str, domain: str) -> dict:
    if not isinstance(baseline, Mapping):
        raise ValueError('baseline 必须为字典')
    if 'topics' not in baseline or 'query_rows' not in baseline or \
            'base_index' not in baseline or 'doc_ids' not in baseline:
        raise ValueError('baseline 缺少 topics/query_rows/base_index/doc_ids')
    raw_topics = baseline['topics']
    if isinstance(raw_topics, np.ndarray):
        raw_topics = raw_topics.tolist()
    topics = [str(t) for t in list(raw_topics)]
    if not topics or any(not t for t in topics):
        raise ValueError('baseline topics 为空或含空 topic')
    if len(topics) != len(set(topics)):
        raise ValueError('baseline topics 重复键')
    src_topics = src['topics']
    if set(topics) != set(src_topics):
        missing = sorted(set(src_topics) - set(topics))
        extra = sorted(set(topics) - set(src_topics))
        raise ValueError(f'baseline topics 与查询表不一致: missing={missing[:3]} '
                         f'extra={extra[:3]}')
    src_of = {topic: idx for idx, topic in enumerate(src_topics)}
    src_index = np.asarray([src_of[t] for t in topics], dtype=np.int64)
    n_queries = len(topics)
    src_queries = src['queries']

    query_rows = _row_sequence(baseline['query_rows'], topics, 'query_rows')
    canonical_rows = []
    for i, topic in enumerate(topics):
        row = query_rows[i]
        if not isinstance(row, Mapping):
            raise ValueError(f'baseline query_rows[{i}] 不是对象')
        src_row = src_queries[int(src_index[i])]
        if row.get('topic') is not None and str(row['topic']) != topic:
            raise ValueError(f'baseline query_rows topic 不一致: {row.get("topic")} != {topic}')
        for field, expected in (('split', split), ('domain', domain)):
            if row.get(field) is not None and str(row[field]) != str(expected):
                raise ValueError(f'baseline query_rows {field} 不一致: {row[field]}')
        if row.get('query') is None or str(row['query']) != str(src_row['query']):
            raise ValueError(f'{topic}: baseline query 与官方查询不一致')
        if row.get('conversation') is not None and \
                str(row['conversation']) != str(src_row['conversation']):
            raise ValueError(f'{topic}: baseline conversation 不一致')
        if row.get('turn') is not None and \
                _as_int(row['turn'], f'{topic}.turn') != int(src_row['turn']):
            raise ValueError(f'{topic}: baseline turn 不一致')
        if row.get('history') is not None and \
                normalize_history(row.get('history')) != \
                normalize_history(src_row.get('history')):
            raise ValueError(f'{topic}: baseline history 不一致')
        canonical_rows.append(dict(src_row))

    pool = int(src['pool'])
    docs150_value = baseline.get('docs150')
    if docs150_value is not None:
        docs_rows = _row_sequence(docs150_value, topics, 'docs150')
        for i in range(n_queries):
            row = docs_rows[i]
            if isinstance(row, Mapping) or isinstance(row, (str, bytes)):
                raise ValueError(f'baseline docs150[{i}] 格式非法')
            docs_row = [str(x) for x in list(row)]
            if len(docs_row) != pool:
                raise ValueError(f'baseline docs150[{i}] 长度 {len(docs_row)} != {pool}')
            if docs_row != src['docs'][int(src_index[i])]:
                raise jl.CacheProtocolError(
                    f'{topics[i]}: baseline docs150 与原始候选顺序不一致')

    base_index_rows = _row_sequence(baseline['base_index'], topics, 'base_index')
    doc_ids_rows = _row_sequence(baseline['doc_ids'], topics, 'doc_ids')
    base_index_full = []
    doc_ids_full = []
    for i in range(n_queries):
        bi_row = base_index_rows[i]
        di_row = doc_ids_rows[i]
        if isinstance(bi_row, (str, bytes)) or isinstance(bi_row, Mapping) or \
                isinstance(di_row, (str, bytes)) or isinstance(di_row, Mapping):
            raise ValueError('baseline base_index/doc_ids 行格式非法')
        bi_list = [_as_int(x, f'{topics[i]}.base_index') for x in list(bi_row)]
        di_list = [str(x) for x in list(di_row)]
        if len(bi_list) < 30 or len(di_list) < 30:
            raise ValueError(f'{topics[i]}: base_index/doc_ids 至少需要 30 列')
        base_index_full.append(bi_list)
        doc_ids_full.append(di_list)
    doc_widths = {len(row) for row in doc_ids_full}
    if len(doc_widths) != 1:
        raise ValueError('baseline doc_ids 各行列数不一致')
    doc_ids_width = doc_widths.pop()

    base_index = np.empty((n_queries, 30), dtype=np.int32)
    doc_ids_matrix = [[None] * 30 for _ in range(n_queries)]
    src_docs = src['docs']
    for i in range(n_queries):
        src_row = int(src_index[i])
        bi_row = base_index_full[i]
        di_row = doc_ids_full[i]
        seen_cols: set[int] = set()
        seen_docs: set[str] = set()
        for j in range(30):
            col = int(bi_row[j])
            if not (0 <= col < pool):
                raise ValueError(f'{topics[i]}: base_index={col} 超出候选范围')
            if col in seen_cols:
                raise ValueError(f'{topics[i]}: base_index 前30列重复 {col}')
            seen_cols.add(col)
            doc = di_row[j]
            if not doc:
                raise ValueError(f'{topics[i]}: doc_id 为空')
            if doc in seen_docs:
                raise ValueError(f'{topics[i]}: 前30篇 doc_id 重复 {doc}')
            seen_docs.add(doc)
            if doc != src_docs[src_row][col]:
                raise jl.CacheProtocolError(
                    f'{topics[i]}: doc_ids[{j}]={doc} 与 base_index/docs150 不一致')
            base_index[i, j] = col
            doc_ids_matrix[i][j] = doc
    doc_ids = np.asarray(doc_ids_matrix, dtype=str)

    full_top = src['bge_full_best_chunk'][src_index][
        np.arange(n_queries)[:, None], base_index].astype(np.int64)
    current_top = src['bge_current_best_chunk'][src_index][
        np.arange(n_queries)[:, None], base_index].astype(np.int64)
    count_top = src['bge_chunk_count'][src_index][
        np.arange(n_queries)[:, None], base_index].astype(np.int64)
    sha_source = src['bge_text_sha'][src_index]
    sha_top_matrix = [[None] * 30 for _ in range(n_queries)]
    for i in range(n_queries):
        for j in range(30):
            sha_top_matrix[i][j] = str(sha_source[i, int(base_index[i, j])])
    sha_top = np.asarray(sha_top_matrix, dtype=str)

    # 可选基线字段一致性检查（存在则必须与源数组逐项一致）。
    def verify_field(keys, name, expected_int, expected_sha=None):
        value = None
        used_key = None
        for key in keys:
            if baseline.get(key) is not None:
                value = baseline[key]
                used_key = key
                break
        if value is None:
            return
        rows = _row_sequence(value, topics, used_key)
        for i in range(n_queries):
            row = rows[i]
            if isinstance(row, Mapping):
                cells = []
                for j in range(30):
                    doc = str(doc_ids[i, j])
                    if doc not in row:
                        raise ValueError(
                            f'{topics[i]}: baseline[{used_key}] 缺少文档 {doc}')
                    cells.append(row[doc])
            elif isinstance(row, (str, bytes)):
                raise ValueError(f'{topics[i]}: baseline[{used_key}] 行格式非法')
            else:
                row_list = list(row)
                width = len(row_list)
                if width == 30:
                    cells = row_list
                elif width == pool:
                    cells = [row_list[int(base_index[i, j])] for j in range(30)]
                elif width == doc_ids_width:
                    cells = row_list[:30]
                elif width >= 30:
                    # 基线可能同时提供按前 100 篇顺序排列、但本表只切片前 30
                    # 的数组；前 30 列与 top30 对齐。
                    cells = row_list[:30]
                else:
                    raise ValueError(
                        f'{topics[i]}: baseline[{used_key}] 列数 {width} 无法对齐')
            for j, cell in enumerate(cells):
                if expected_int is not None:
                    actual = _as_int(cell, f'{used_key}[{i},{j}]')
                    if actual != int(expected_int[i, j]):
                        raise jl.CacheProtocolError(
                            f'{topics[i]}: baseline[{used_key}] 与源不一致: '
                            f'{actual} != {int(expected_int[i, j])}')
                else:
                    if str(cell) != str(expected_sha[i, j]):
                        raise jl.CacheProtocolError(
                            f'{topics[i]}: baseline[{used_key}] 哈希与源不一致')

    verify_field(('full_best_chunk', 'bge_best_chunk', 'bge_full_best_chunk'),
                 'full_best_chunk', full_top)
    verify_field(('current_best_chunk', 'bge_current_best_chunk'),
                 'current_best_chunk', current_top)
    verify_field(('lighton_best_chunk',), 'lighton_best_chunk', full_top)
    verify_field(('bge_chunk_count', 'chunk_count'), 'chunk_count', count_top)
    verify_field(('bge_text_sha', 'text_sha'), 'bge_text_sha', None, sha_top)

    baseline_payload = {
        'schema': 'top100-baseline-v1',
        'split': split,
        'domain': domain,
        'topics': topics,
        'base_index': base_index.tolist(),
        'doc_ids': doc_ids.tolist(),
    }
    return {
        'topics': topics,
        'src_index': src_index,
        'query_rows': canonical_rows,
        'base_index': base_index,
        'doc_ids': doc_ids,
        'chunk_full_index': full_top,
        'chunk_current_index': current_top,
        'chunk_count': count_top,
        'full_text_sha': sha_top,
        'baseline_hash': fingerprint(baseline_payload),
        'topic_doc_hash': fingerprint([topics, doc_ids.tolist()]),
    }


# --------------------------------------------------------------------------- 文本恢复

def _resolve_passages(source_root: Path, cfg: Mapping[str, Any], domain: str,
                      baseline: Mapping[str, Any], view_id: str,
                      resolver_factory=None,
                      bge_tokenizer_factory=None) -> dict:
    index_dir = source_root / 'indexes' / 'bge' / domain
    reader = jl.BgeIndexReader(index_dir)
    from common import joint as common_joint
    corpus_ids, corpus_texts = common_joint.corpus(domain, cfg)
    if resolver_factory is not None:
        context = {
            'reader': reader, 'corpus_ids': corpus_ids, 'corpus_texts': corpus_texts,
            'ids': corpus_ids, 'texts': corpus_texts, 'cfg': cfg, 'config': cfg,
            'domain': domain,
        }
        resolver = _invoke_callable(
            resolver_factory, context, (reader, corpus_ids, corpus_texts, cfg))
    else:
        tokenizer_getter = None
        if bge_tokenizer_factory is not None:
            context = {'cfg': cfg, 'config': cfg, 'domain': domain}
            tokenizer_getter = lambda: _invoke_callable(
                bge_tokenizer_factory, context, (cfg,))
        else:
            tokenizer_getter = lambda: jl.load_bge_tokenizer(cfg)
        resolver = jl.ChunkTextResolver(
            reader, corpus_ids, corpus_texts, tokenizer_getter=tokenizer_getter)

    n_queries = len(baseline['topics'])
    full_texts = [[None] * 30 for _ in range(n_queries)]
    full_shas = [[None] * 30 for _ in range(n_queries)]
    current_texts = [[None] * 30 for _ in range(n_queries)]
    current_shas = [[None] * 30 for _ in range(n_queries)]
    extract_full = {'full_text_single_chunk': 0, 'bge_chunk_boundary_decode': 0}
    extract_current = {'full_text_single_chunk': 0, 'bge_chunk_boundary_decode': 0}
    need_current = VIEW_SPECS[view_id]['passage'] == 'current'
    for i in range(n_queries):
        src_row = baseline['src_index'][i]
        for j in range(30):
            doc_id = str(baseline['doc_ids'][i, j])
            col = int(baseline['base_index'][i, j])
            if doc_id not in reader.doc_index:
                raise jl.MissingBestChunkError(f'BGE 索引缺少文档: {doc_id}')
            reader_count = int(reader.chunk_counts[reader.doc_index[doc_id]])
            source_count = int(baseline['chunk_count'][i, j])
            if reader_count != source_count:
                raise jl.CacheProtocolError(
                    f'{baseline["topics"][i]}/{doc_id}: BGE 索引块数 {reader_count} '
                    f'!= bge_candidate_scores.chunk_count {source_count}')
            full_chunk = int(baseline['chunk_full_index'][i, j])
            current_chunk = int(baseline['chunk_current_index'][i, j])
            if not (0 <= full_chunk < reader_count):
                raise jl.MissingBestChunkError(
                    f'{doc_id}: full_best_chunk={full_chunk} 超出块数 {reader_count}')
            if not (0 <= current_chunk < reader_count):
                raise jl.MissingBestChunkError(
                    f'{doc_id}: current_best_chunk={current_chunk} '
                    f'超出块数 {reader_count}')
            text, source = resolver.resolve(doc_id, full_chunk)
            sha = jl.hash_text(text)
            expected_sha = str(baseline['full_text_sha'][i, j])
            if sha != expected_sha:
                raise jl.CacheProtocolError(
                    f'{baseline["topics"][i]}/{doc_id}: 全文块文本哈希不一致 '
                    f'{sha[:12]} != {expected_sha[:12]}')
            full_texts[i][j] = text
            full_shas[i][j] = sha
            extract_full[source] = extract_full.get(source, 0) + 1
            if need_current:
                current_text, current_source = resolver.resolve(doc_id, current_chunk)
                current_sha = jl.hash_text(current_text)
                current_texts[i][j] = current_text
                current_shas[i][j] = current_sha
                extract_current[current_source] = extract_current.get(current_source, 0) + 1
    return {
        'full_texts': full_texts, 'full_shas': full_shas,
        'current_texts': current_texts, 'current_shas': current_shas,
        'extraction': extract_full if not need_current else {
            'full': extract_full, 'current': extract_current},
    }


# --------------------------------------------------------------------------- 输出与缓存工具

def _view_paths(root: Path, split: str, view_id: str, domain: str
                ) -> tuple[Path, Path]:
    folder = root / 'views' / split / view_id
    return folder / f'{domain}.npz', folder / f'{domain}.meta.json'


def _signature_hash(topics: Sequence[str], signatures: Any) -> str:
    matrix = np.asarray(signatures, dtype=str)
    payload = [[str(topics[i]), [str(x) for x in matrix[i].tolist()]]
               for i in range(len(topics))]
    return fingerprint(payload)


def _load_sibling_cache(root: Path, split: str, domain: str,
                        exclude_view: str) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    base = root / 'views' / split
    if not base.exists():
        return entries
    for other in VIEW_IDS:
        if other == exclude_view:
            continue
        npz_path, meta_path = _view_paths(root, split, other, domain)
        if not npz_path.exists() or not meta_path.exists():
            continue
        try:
            meta = read_json(meta_path)
            expected_sha = meta.get('file_sha256')
            if not expected_sha or expected_sha != sha256_file(npz_path):
                continue
            with np.load(npz_path, allow_pickle=False) as data:
                for field in ('signatures', 'raw_score', 'topics'):
                    if field not in data.files:
                        raise ValueError(field)
                signatures = np.asarray(data['signatures'], dtype=str)
                raw_score = np.asarray(data['raw_score'], dtype=np.float64)
                topics = [str(x) for x in data['topics'].tolist()]
            if raw_score.ndim != 2 or signatures.ndim != 2 or \
                    raw_score.shape != signatures.shape or \
                    raw_score.shape[0] != len(topics):
                continue
            if not np.isfinite(raw_score).all():
                continue
        except Exception:
            continue
        for i in range(raw_score.shape[0]):
            for j in range(raw_score.shape[1]):
                signature = str(signatures[i, j])
                if not signature or signature in entries:
                    continue
                entries[signature] = {
                    'score': float(raw_score[i, j]),
                    'source': f'view:{other}',
                    'prompt_tokens': None,
                    'untruncated_tokens': None,
                }
    return entries


def _expected_meta_identity(model_info: Mapping[str, Any], template: str) -> dict:
    return {
        'model_key': model_info.get('key'),
        'model_repo': model_info.get('repo'),
        'model_revision': model_info.get('revision'),
        'model_sha': model_info.get('model_sha'),
        'template': template,
        'prompt_sha': model_info.get('prompt_sha'),
        'thinking': False,
        'max_input_tokens': MAX_INPUT_TOKENS,
    }


def _resume_check(npz_path: Path, meta_path: Path, expected_meta: Mapping[str, Any],
                  baseline: Mapping[str, Any], expected_chunk_index: np.ndarray
                  ) -> tuple[bool, dict | None, str | None]:
    if not npz_path.exists() and not meta_path.exists():
        return False, None, 'absent'
    if not npz_path.exists() or not meta_path.exists():
        return False, None, 'incomplete_files'
    try:
        meta = read_json(meta_path)
    except Exception as error:
        return False, None, f'bad_meta:{error}'
    for key in ('schema', 'view_id', 'split', 'domain', 'baseline_hash',
                'baseline_topic_doc_hash', 'config_sha', 'file_sha256',
                'signature_hash'):
        if key not in meta:
            return False, None, f'meta_missing:{key}'
    for key, value in expected_meta.items():
        if meta.get(key) != value:
            return False, None, f'meta_mismatch:{key}'
    if meta.get('schema') != SCHEMA_META:
        return False, None, 'schema_mismatch'
    if meta.get('baseline_hash') != baseline['baseline_hash'] or \
            meta.get('baseline_topic_doc_hash') != baseline['topic_doc_hash']:
        return False, None, 'baseline_hash_mismatch'
    if meta.get('code_sha') is not None and \
            expected_meta.get('code_sha') is not None and \
            meta.get('code_sha') != expected_meta.get('code_sha'):
        return False, None, 'code_sha_mismatch'
    actual_sha = sha256_file(npz_path)
    if meta.get('file_sha256') != actual_sha:
        return False, None, 'file_sha_mismatch'
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            required = ('topics', 'doc_ids', 'base_index', 'raw_score',
                        'chunk_index', 'text_sha', 'signatures')
            for field in required:
                if field not in data.files:
                    return False, None, f'npz_missing:{field}'
            topics = [str(x) for x in data['topics'].tolist()]
            doc_ids = np.asarray(data['doc_ids'], dtype=str)
            base_index = np.asarray(data['base_index'], dtype=np.int64)
            raw_score = np.asarray(data['raw_score'], dtype=np.float64)
            chunk_index = np.asarray(data['chunk_index'], dtype=np.int64)
            text_sha = np.asarray(data['text_sha'], dtype=str)
            signatures = np.asarray(data['signatures'], dtype=str)
    except Exception as error:
        return False, None, f'bad_npz:{error}'
    n_queries = len(baseline['topics'])
    shape = (n_queries, 30)
    if topics != list(baseline['topics']):
        return False, None, 'topics_mismatch'
    for name, array in (('doc_ids', doc_ids), ('base_index', base_index),
                        ('raw_score', raw_score), ('chunk_index', chunk_index),
                        ('text_sha', text_sha), ('signatures', signatures)):
        if array.shape != shape:
            return False, None, f'shape_mismatch:{name}'
    if not np.array_equal(doc_ids, baseline['doc_ids']):
        return False, None, 'doc_ids_mismatch'
    if not np.array_equal(base_index, baseline['base_index'].astype(np.int64)):
        return False, None, 'base_index_mismatch'
    if not np.array_equal(chunk_index, expected_chunk_index.astype(np.int64)):
        return False, None, 'chunk_index_mismatch'
    if not np.isfinite(raw_score).all():
        return False, None, 'nonfinite_score'
    if any(len(str(text_sha[i, j])) != 64 for i in range(n_queries)
           for j in range(30)):
        return False, None, 'bad_text_sha'
    if any(not str(signatures[i, j]) for i in range(n_queries) for j in range(30)):
        return False, None, 'empty_signature'
    signature_hash = _signature_hash(topics, signatures)
    if meta.get('signature_hash') != signature_hash:
        return False, None, 'signature_hash_mismatch'
    counts = meta.get('counts') or {}
    if int(counts.get('pairs', -1)) != n_queries * 30 or \
            int(counts.get('truncated', 0)) != 0:
        return False, None, 'counts_mismatch'
    return True, meta, None


# --------------------------------------------------------------------------- 主流程

def score_domain(source_root: Path | str, root: Path | str, cfg: Mapping[str, Any],
                 split: str, domain: str, view_id: str,
                 baseline: Mapping[str, Any], device: str = 'cuda',
                 batch_size: int | None = None, resume: bool = True,
                 scorer_factory=None, prompt_tokenizer_factory=None,
                 resolver_factory=None, bge_tokenizer_factory=None,
                 model_info: Mapping[str, Any] | None = None,
                 config_path: Path | str | None = None,
                 config_sha_value: str | None = None) -> dict:
    """对单个域计算一个文本视角，原子写出 NPZ 与 meta，返回摘要。

    baseline 至少包含：topics、query_rows、base_index、doc_ids、docs150，
    以及可选的 full_best_chunk/current_best_chunk/bge_text_sha/bge_chunk_count
    （存在时与源数组逐项核对，任何不一致都会拒绝）。
    """
    if view_id not in VIEW_IDS:
        raise ValueError(f'未知文本视角: {view_id!r}; 可选 {VIEW_IDS}')
    if split not in SPLITS:
        raise ValueError(f'未知 split: {split!r}; 可选 {SPLITS}')
    source_root = Path(source_root)
    root = Path(root)
    spec = VIEW_SPECS[view_id]
    template = spec['template']
    if template not in ('native', 'author'):
        raise ValueError(f'未知模板: {template}')
    if template == 'author' and view_id != 'author_prompt':
        raise ValueError('author 模板只用于 author_prompt 视角')

    started = time.perf_counter()
    src = _load_source_data(source_root, cfg, split, domain)
    norm = _normalize_baseline(baseline, src, cfg, split, domain)
    info = dict(model_info or model_identity_for(view_id, cfg, source_root))
    if info.get('template') != template:
        raise ValueError(
            f'模型身份模板 {info.get("template")} 与视角模板 {template} 不一致')
    if info.get('prompt_sha') != r3p.prompt_sha(template):
        raise ValueError('模型身份 prompt_sha 与视角模板不一致')
    if bool(info.get('thinking', False)):
        raise ValueError('模型身份必须关闭 thinking')
    if 'lighton' in cfg and isinstance(cfg['lighton'], Mapping):
        if src['features_meta'].get('model_sha') is not None:
            # 对 LightOn 视角核对 p 来源模型；qwen 视角也核对配置文件中的版本。
            lighton_view_info = info if spec['model'] == 'lighton' else None
            _validate_features_identity(src['features_meta'], cfg, lighton_view_info)

    cfg_sha = config_sha_value
    if cfg_sha is None:
        if config_path is not None and Path(config_path).exists():
            cfg_sha = sha256_file(config_path)
        else:
            cfg_sha = fingerprint(cfg)
    code_sha = _code_sha()

    header = {
        'schema': SCHEMA_META,
        'view_id': view_id,
        'split': split,
        'domain': domain,
        'model': info,
        'model_key': info.get('key'),
        'model_repo': info.get('repo'),
        'model_revision': info.get('revision'),
        'model_sha': info.get('model_sha'),
        'model_precision': info.get('precision'),
        'template': template,
        'prompt_sha': info.get('prompt_sha'),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': False,
        'max_input_tokens': MAX_INPUT_TOKENS,
        'history_mode': spec['history'],
        'chunk_source': spec['chunk'],
        'passage_source': spec['passage'],
        'baseline_hash': norm['baseline_hash'],
        'baseline_topic_doc_hash': norm['topic_doc_hash'],
        'config_sha': cfg_sha,
        'code_sha': code_sha,
    }
    expected_chunk_index = (norm['chunk_current_index'] if spec['chunk'] == 'current'
                            else norm['chunk_full_index']).astype(np.int32)
    npz_path, meta_path = _view_paths(root, split, view_id, domain)

    if resume:
        ok, stored_meta, reason = _resume_check(
            npz_path, meta_path, header, norm, expected_chunk_index)
        if ok and stored_meta is not None:
            return {
                'status': 'resumed',
                'view_id': view_id,
                'split': split,
                'domain': domain,
                'npz': str(npz_path),
                'meta_path': str(meta_path),
                'counts': stored_meta.get('counts'),
                'seconds': 0.0,
                'peak_gpu_gb': float(stored_meta.get('peak_gpu_gb', 0.0)),
                'file_sha256': stored_meta.get('file_sha256'),
                'signature_hash': stored_meta.get('signature_hash'),
                'baseline_hash': stored_meta.get('baseline_hash'),
                'resume_reason': 'valid',
            }
        invalidated = reason
    else:
        invalidated = 'resume_disabled'

    # 重新计算前先让旧产物失效，避免失败时残留看似有效的输出。
    for path in (meta_path, npz_path):
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    resolved = _resolve_passages(
        source_root, cfg, domain, norm, view_id,
        resolver_factory=resolver_factory,
        bge_tokenizer_factory=bge_tokenizer_factory)

    n_queries = len(norm['topics'])
    topics = list(norm['topics'])
    doc_ids = norm['doc_ids']
    base_index = norm['base_index'].astype(np.int32)

    # 构造签名缓存条目：先放入 p（LightOn native/full/history）来源。
    entries: dict[str, dict] = {}
    if spec['model'] == 'lighton':
        native_info = dict(info)
        native_info['template'] = 'native'
        native_info['prompt_sha'] = r3p.prompt_sha('native')
        native_prompt_sha = native_info['prompt_sha']
        for i in range(n_queries):
            row = norm['query_rows'][i]
            src_row = int(norm['src_index'][i])
            for j in range(30):
                col = int(base_index[i, j])
                signature = view_pair_signature(
                    native_info, 'native', native_prompt_sha, MAX_INPUT_TOKENS,
                    row, str(doc_ids[i, j]), int(norm['chunk_full_index'][i, j]),
                    str(norm['full_text_sha'][i, j]))
                entries.setdefault(signature, {
                    'score': float(src['raw_diff'][src_row, col]),
                    'source': 'p',
                    'prompt_tokens': None,
                    'untruncated_tokens': None,
                })
    for signature, entry in _load_sibling_cache(root, split, domain, view_id).items():
        entries.setdefault(signature, entry)

    tokenizer = _resolve_prompt_tokenizer(
        prompt_tokenizer_factory, view_id, cfg, info, source_root)

    raw_scores = np.empty((n_queries, 30), dtype=np.float32)
    chunk_index = np.empty((n_queries, 30), dtype=np.int32)
    text_sha_matrix = [[None] * 30 for _ in range(n_queries)]
    signatures_matrix = [[None] * 30 for _ in range(n_queries)]
    prompt_tokens = np.empty((n_queries, 30), dtype=np.int32)
    untruncated_tokens = np.empty((n_queries, 30), dtype=np.int32)
    trunc_flags = np.zeros((n_queries, 30), dtype=np.uint8)

    new_pairs: list[dict] = []
    seen_signatures: set[str] = set()
    label_info: dict | None = None
    cache_sources = {'p': 0, 'view': 0, 'computed': 0}
    boundary_validated = False

    for i in range(n_queries):
        row = norm['query_rows'][i]
        for j in range(30):
            if spec['passage'] == 'current':
                passage = resolved['current_texts'][i][j]
                passage_sha = resolved['current_shas'][i][j]
                used_chunk = int(norm['chunk_current_index'][i, j])
            else:
                passage = resolved['full_texts'][i][j]
                passage_sha = resolved['full_shas'][i][j]
                used_chunk = int(norm['chunk_full_index'][i, j])
            prompt, flags = build_view_prompt(
                tokenizer, row, passage, view_id, MAX_INPUT_TOKENS)
            if prompt.get('prompt_sha') != r3p.prompt_sha(template):
                raise ValueError('提示 prompt_sha 与固定模板不一致')
            if not boundary_validated:
                label_info = validate_answer_boundary(tokenizer, prompt)
                boundary_validated = True
            effective_history = ('' if spec['history'] == 'empty'
                                 else normalize_history(row.get('history')))
            signature = view_pair_signature(
                info, template, info['prompt_sha'], MAX_INPUT_TOKENS, row,
                str(doc_ids[i, j]), used_chunk, str(passage_sha),
                history=effective_history)
            if signature in seen_signatures:
                raise jl.CacheProtocolError(
                    f'{topics[i]}/{doc_ids[i, j]}: 目标对出现重复签名')
            seen_signatures.add(signature)
            signatures_matrix[i][j] = signature
            chunk_index[i, j] = used_chunk
            text_sha_matrix[i][j] = str(passage_sha)
            used_tokens = int(len(prompt['input_ids']))
            untruncated = int(flags.get('untruncated_tokens', used_tokens))
            prompt_tokens[i, j] = used_tokens
            untruncated_tokens[i, j] = untruncated
            trunc_flags[i, j] = _flags_to_int(flags)
            if int(untruncated) > MAX_INPUT_TOKENS:
                raise TruncationProtocolError(
                    f'{topics[i]}/{doc_ids[i, j]}: untruncated token 数 '
                    f'{untruncated} 超过上限 {MAX_INPUT_TOKENS}')
            if signature in entries:
                cached = entries[signature]
                score = float(cached['score'])
                if not math.isfinite(score):
                    raise jl.CacheProtocolError('缓存分数非有限')
                raw_scores[i, j] = score
                source_kind = str(cached.get('source', 'cache'))
                if source_kind == 'p':
                    cache_sources['p'] += 1
                else:
                    cache_sources['view'] += 1
            else:
                new_pairs.append({
                    'i': i, 'j': j, 'signature': signature, 'prompt': prompt,
                    'tokens': used_tokens,
                })

    computed = 0
    consistency_result: dict | None = None
    oom_events: list = []
    batch_fallback = False
    peak_memory = 0.0
    scorer_device = str(device)
    scorer_used = False
    if new_pairs:
        scorer = _resolve_scorer_factory(
            scorer_factory, view_id, cfg, device, batch_size, MAX_INPUT_TOKENS,
            template, info)
        scorer_used = True
        scorer_device = str(getattr(scorer, 'device', device))
        if hasattr(scorer, 'consistency_check') and \
                getattr(scorer, 'consistency', None) is None and \
                not getattr(scorer, 'consistency_checked', False):
            sample_items = sorted(
                new_pairs, key=lambda item: len(item['prompt']['input_ids']))[:2]
            sample_prompts = [item['prompt'] for item in sample_items]
            try:
                consistency_result = scorer.consistency_check(sample_prompts)
            finally:
                try:
                    setattr(scorer, 'consistency_checked', True)
                except Exception:
                    pass
            if consistency_result is not None and \
                    (not consistency_result.get('within_tolerance', True) or
                     not consistency_result.get('same_sign', True)):
                if hasattr(scorer, 'batch_size'):
                    scorer.batch_size = 1
                if hasattr(scorer, 'batch_fallback'):
                    scorer.batch_fallback = True
        order = sorted(range(len(new_pairs)),
                       key=lambda idx: len(new_pairs[idx]['prompt']['input_ids']))
        sorted_pairs = [new_pairs[idx] for idx in order]
        sorted_prompts = [item['prompt'] for item in sorted_pairs]
        try:
            result = scorer.score_prompts(sorted_prompts)
        except ValueError as error:
            raise ValueError(f'{view_id}/{domain}: 标签边界或打分失败: {error}') from error
        if isinstance(result, tuple) and len(result) == 2:
            values, scorer_label_info = result
        else:
            values, scorer_label_info = result, {}
        if len(values) != len(sorted_pairs):
            raise RuntimeError(
                f'打分返回数量 {len(values)} != 候选数 {len(sorted_pairs)}')
        values = [float(v) for v in values]
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError(f'{view_id}/{domain}: 打分输出非有限值')
        for item, value in zip(sorted_pairs, values):
            raw_scores[item['i'], item['j']] = value
            computed += 1
        cache_sources['computed'] = computed
        if label_info is None and isinstance(scorer_label_info, Mapping) and \
                scorer_label_info.get('yes_tokens'):
            label_info = dict(scorer_label_info)
        if consistency_result is None:
            consistency_result = getattr(scorer, 'consistency', None)
        if consistency_result is None:
            consistency_result = {'checked': 0, 'reason': 'insufficient_prompts'}
        oom_events = list(getattr(scorer, 'oom_events', []) or [])
        batch_fallback = bool(getattr(scorer, 'batch_fallback', False))
        if hasattr(scorer, 'peak_gpu_gb'):
            try:
                peak_memory = float(scorer.peak_gpu_gb())
            except Exception:
                peak_memory = 0.0
    else:
        cache_sources['computed'] = 0
        consistency_result = {'checked': 0, 'reason': 'all_cache_hits'}

    if not np.isfinite(raw_scores).all():
        raise RuntimeError(f'{view_id}/{domain}: 输出分数含非有限值')
    if cache_sources['p'] + cache_sources['view'] + computed != n_queries * 30:
        raise RuntimeError('内部错误：缓存计数与目标对数不一致')
    truncated_pairs = int(sum(1 for i in range(n_queries) for j in range(30)
                              if int(trunc_flags[i, j]) != 0))
    if truncated_pairs != 0:
        raise TruncationProtocolError('存在截断对，违反固定协议')

    text_sha = np.asarray(text_sha_matrix, dtype=str)
    signatures = np.asarray(signatures_matrix, dtype=str)
    signature_hash = _signature_hash(topics, signatures)
    counts = {
        'pairs': int(n_queries * 30),
        'cache_hits': int(cache_sources['p'] + cache_sources['view']),
        'computed': int(computed),
        'truncated': int(truncated_pairs),
        'prompt_tokens': int(prompt_tokens.sum()),
        'untruncated_tokens': int(untruncated_tokens.sum()),
        'max_prompt_tokens': int(prompt_tokens.max()) if n_queries else 0,
        'max_untruncated_tokens': int(untruncated_tokens.max()) if n_queries else 0,
        'cache_sources': {
            'p': int(cache_sources['p']),
            'view': int(cache_sources['view']),
            'computed': int(computed),
        },
    }
    npz_arrays = {
        'topics': np.asarray(topics, dtype=str),
        'doc_ids': np.asarray(doc_ids.tolist(), dtype=str),
        'base_index': base_index.astype(np.int32),
        'raw_score': raw_scores.astype(np.float32),
        'chunk_index': chunk_index.astype(np.int32),
        'text_sha': np.asarray(text_sha.tolist(), dtype=str),
        'signatures': np.asarray(signatures.tolist(), dtype=str),
        'prompt_tokens': prompt_tokens.astype(np.int32),
        'untruncated_tokens': untruncated_tokens.astype(np.int32),
        'trunc_flags': trunc_flags.astype(np.uint8),
    }
    atomic_npz(npz_path, **npz_arrays)
    file_sha = sha256_file(npz_path)
    seconds = time.perf_counter() - started
    counts_with_timing = {**counts, 'seconds': float(seconds),
                          'peak_gpu_gb': float(peak_memory)}
    meta = dict(header)
    meta.update({
        'schema': SCHEMA_META,
        'view_id': view_id,
        'split': split,
        'domain': domain,
        'model': info,
        'model': info,
        'model_identity': info,
        'model_key': info.get('key'),
        'model_repo': info.get('repo'),
        'model_revision': info.get('revision'),
        'model_sha': info.get('model_sha'),
        'model_precision': info.get('precision'),
        'template': template,
        'prompt_sha': info.get('prompt_sha'),
        'prompt_version': r3p.PROMPT_VERSION,
        'thinking': False,
        'max_input_tokens': MAX_INPUT_TOKENS,
        'history_mode': spec['history'],
        'chunk_source': spec['chunk'],
        'passage_source': spec['passage'],
        'baseline_hash': norm['baseline_hash'],
        'baseline_topic_doc_hash': norm['topic_doc_hash'],
        'config_sha': cfg_sha,
        'code_sha': code_sha,
        'counts': counts_with_timing,
        'stats': counts_with_timing,
        'truncation_counts': {
            'history': int(sum(1 for x in trunc_flags.flatten() if int(x) & TRUNC_HISTORY)),
            'passage': int(sum(1 for x in trunc_flags.flatten() if int(x) & TRUNC_PASSAGE)),
            'query': int(sum(1 for x in trunc_flags.flatten() if int(x) & TRUNC_QUERY)),
        },
        'truncated_pairs': int(truncated_pairs),
        'seconds': float(seconds),
        'gpu_snapshot': jl.gpu_snapshot(),
        'device': scorer_device,
        'peak_memory': float(peak_memory),
        'peak_memory_unit': 'GB',
        'peak_gpu_gb': float(peak_memory),
        'consistency': consistency_result,
        'batch_fallback': bool(batch_fallback),
        'oom_events': oom_events,
        'scorer_used': bool(scorer_used),
        'label_info': label_info,
        'extraction': resolved['extraction'],
        'resume_invalidated_reason': invalidated,
        'signature_hash': signature_hash,
        'file_sha256': file_sha,
        'npz_sha256': file_sha,
        'npz_file': f'views/{split}/{view_id}/{domain}.npz',
        'meta_file': f'views/{split}/{view_id}/{domain}.meta.json',
        'written_at_utc': _utc_now(),
    })
    atomic_json(meta_path, meta)
    return {
        'status': 'written',
        'view_id': view_id,
        'split': split,
        'domain': domain,
        'npz': str(npz_path),
        'meta_path': str(meta_path),
        'counts': counts,
        'file_sha256': file_sha,
        'signature_hash': signature_hash,
        'baseline_hash': norm['baseline_hash'],
        'counts': counts_with_timing,
        'seconds': float(seconds),
        'peak_memory': float(peak_memory),
        'peak_gpu_gb': float(peak_memory),
        'consistency': consistency_result,
        'resume_invalidated_reason': invalidated,
    }


def score_domains(source_root: Path | str, root: Path | str, cfg: Mapping[str, Any],
                  split: str, view_id: str, baseline: Any,
                  domains: Sequence[str] | None = None,
                  **kwargs) -> list[dict]:
    """对多个域依次打分；baseline 可为单域字典、域映射或 callable(domain)。"""
    if domains is None:
        if isinstance(baseline, Mapping) and 'topics' not in baseline:
            domains = list(baseline.keys())
        else:
            domains = list(cfg.get('domains') or [])
    results = []
    for domain in list(domains):
        if callable(baseline):
            domain_baseline = baseline(domain)
        elif isinstance(baseline, Mapping) and 'topics' not in baseline:
            if domain not in baseline:
                raise KeyError(f'baseline 缺少域: {domain}')
            domain_baseline = baseline[domain]
        else:
            domain_baseline = baseline
        results.append(score_domain(
            source_root, root, cfg, split, domain, view_id, domain_baseline, **kwargs))
    return results


# --------------------------------------------------------------------------- CLI

def _load_top100_module():
    try:
        return importlib.import_module('common.top100')
    except Exception:
        return None


def _build_cli_baseline(top100, source_root: Path, root: Path, cfg: Mapping[str, Any],
                        split: str, domain: str, view_id: str):
    if top100 is None:
        raise RuntimeError(
            'common.top100 不可用，CLI 无法构造 baseline；请使用 score_domain API 传入')
    context = {
        'source_root': source_root, 'root': root, 'cfg': cfg, 'config': cfg,
        'split': split, 'domain': domain, 'view_id': view_id,
    }
    ordered = (source_root, root, cfg, split, domain)
    queries = None
    loader_queries = getattr(top100, 'load_queries_source', None)
    if callable(loader_queries):
        try:
            queries = _invoke_callable(loader_queries, context, ordered)
        except Exception:
            queries = None
        if queries is not None:
            context.update({'queries': queries, 'query_rows': queries,
                            'queries_source': queries, 'source_queries': queries})
    loader = getattr(top100, 'load_baseline', None)
    if not callable(loader):
        raise RuntimeError('common.top100 缺少 load_baseline')
    baseline = _invoke_callable(loader, context, ordered)
    if isinstance(baseline, Mapping) and 'topics' not in baseline and domain in baseline:
        baseline = baseline[domain]
    return baseline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__ or 'top100 views')
    default_cfg = REPO / 'configs/top100_ranking.json'
    if not default_cfg.exists():
        default_cfg = REPO / 'configs/joint_ranking.json'
    parser.add_argument('--config', type=Path, default=default_cfg)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=list(SPLITS), required=True)
    parser.add_argument('--view', choices=list(VIEW_IDS), required=True)
    parser.add_argument('--domains', nargs='+')
    parser.add_argument('--domain', action='append', dest='domain_list')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--resume', action='store_true', default=False)
    args = parser.parse_args(argv)
    enforce_offline_env()
    cfg = load_cfg(args.config)
    domains: list[str] = []
    for item in list(args.domains or []) + list(args.domain_list or []):
        if item not in domains:
            domains.append(item)
    if not domains:
        domains = list(cfg.get('domains') or [])
    if not domains:
        raise ValueError('未指定 --domains/--domain，且配置没有 domains')
    unknown = [d for d in domains if cfg.get('domains') and d not in cfg['domains']]
    if unknown:
        raise ValueError(f'未知领域: {unknown}')
    if not args.source_root.exists():
        raise FileNotFoundError(f'source_root 不存在: {args.source_root}')
    top100 = _load_top100_module()
    results = []
    for domain in domains:
        baseline = _build_cli_baseline(
            top100, args.source_root, args.root, cfg, args.split, domain, args.view)
        results.append(score_domain(
            args.source_root, args.root, cfg, args.split, domain, args.view,
            baseline, device=args.device, batch_size=args.batch_size,
            resume=bool(args.resume), config_path=args.config))
    print(json.dumps({'view_id': args.view, 'split': args.split,
                      'results': results}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
