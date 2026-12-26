"""RETECO 2a 最佳方案消融：H 组历史输入变体的精确实现与缓存。

做什么：
- 精确解析给定 conversation_history，只保留最近一轮完整问答块（保留原始
  角色标记、文本、顺序与内部换行），提供 full / none / last 三种历史变体；
- 用冻结 LightOn-PW-4B（p）与折外 LoRA 适配器（t）对原基线前 100 篇文档
  逐篇打分，生成 H 组 none 与 last 的 Train OOF 原始分缓存；
- 对首轮空历史、单轮历史 last == full 以及无法解析时回退 full 的输入直接
  复用原 features_lighton.raw_diff 投影（p）或 adapter_t/train 的 t，不做前向；
- 按 tokenizer token ids 哈希、模型身份、模板、prompt 版本、输入上限和片段
  哈希去重提示；任何截断直接报错，不写无效缓存；
- 五折 LoRA 只使用每行所属外折的适配器（B_f），按折合并回基线顺序，审计
  折泄漏并独立核验首轮/单轮历史不变量。

关键约束：
- 只读 source_root（旧 S / R），绝不修改来源，不读取 Dev 数据或标签；
- 所有输出写在调用方给定的独立 root 下，先写临时文件再原子替换；
- 只使用本地模型与离线环境；缺失文件、哈希不符、非有限分数、截断或对齐
  失败均直接抛错，不伪造分数。
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import top100 as T  # noqa: E402
from common import top100_ablation as ABL  # noqa: E402
from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_npz,
    enforce_offline_env,
    fingerprint,
    read_json,
    sha256_file,
)
from methods import joint_lighton as JL  # noqa: E402
from methods import round3_prompts as r3p  # noqa: E402
from methods import top100_adapter as TA  # noqa: E402
from policy import joint_history as JH  # noqa: E402

SCHEMA_SCORE_META = 'top100-history-score-v1'
SCHEMA_INVARIANTS = 'top100-history-invariants-v1'

BASE_DEPTH = 100
MAX_INPUT_TOKENS = 4096
TEMPLATE = 'native'
THINKING = False
VARIANTS = ('none', 'last')
FULL_VARIANT = 'full'

REUSE_PLAIN = 'original_p'
REUSE_LORA = 'original_t'
REUSE_DEDUPE = 'dedupe'
REUSE_COMPUTED = 'computed'
ALLOWED_REUSE = (REUSE_PLAIN, REUSE_LORA, REUSE_DEDUPE, REUSE_COMPUTED)

TRUNC_HISTORY = 1
TRUNC_PASSAGE = 2
TRUNC_QUERY = 4

FALLBACK_POLICY = 'full_if_unreliable'
PAIR_SIGNATURE_NOTE = 'model+template+prompt+max_tokens+history+doc+chunk+text_sha'


class HistoryProtocolError(ValueError):
    """历史输入或缓存协议不一致。"""


class TruncationProtocolError(HistoryProtocolError):
    """提示发生 history/passage/query 截断，违反固定协议。"""

    def __init__(self, message: str, *, counts: Mapping[str, int] | None = None,
                 examples: Sequence[Mapping[str, Any]] | None = None):
        super().__init__(message)
        self.counts = dict(counts or {})
        self.examples = [dict(e) for e in (examples or [])]


# --------------------------------------------------------------------------- 基础工具

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _sha_text(text: Any) -> str:
    return hashlib.sha256(str('' if text is None else text).encode('utf-8')).hexdigest()


def _normalize_history(value: Any) -> str:
    """与 round3_prompts._history 一致：仅空白视为无历史。"""
    text = '' if value is None else str(value)
    return text if text.strip() else ''


def _code_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
            text=True, timeout=20, stderr=subprocess.DEVNULL).strip() or None
    except Exception:  # pragma: no cover - 诊断字段
        return None


def _gpu_snapshot() -> dict:
    try:
        return dict(JL.gpu_snapshot())
    except Exception as error:  # pragma: no cover - 诊断字段
        return {'unavailable': str(error)}


def _canonical_config_sha(cfg: Mapping[str, Any]) -> str:
    try:
        return ABL.config_canonical_sha(cfg)
    except Exception:
        cleaned = {k: v for k, v in cfg.items() if not str(k).startswith('_')}
        return fingerprint(cleaned)


def _config_raw_sha(cfg: Mapping[str, Any]) -> str | None:
    path = cfg.get('_config_path') or cfg.get('config_path')
    if path:
        p = Path(str(path))
        if p.is_file():
            return sha256_file(p)
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


# --------------------------------------------------------------------------- 历史解析与变体

def _diagnose_history(text: str) -> str:
    """定位 parse_history_answers 返回不可靠的具体原因。"""
    lines = text.splitlines()
    mode: str | None = None
    cur_q: str | None = None
    cur_a: list[str] = []
    pairs = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        mq = JH._Q_RE.match(line)
        ma = JH._A_RE.match(line)
        if mq:
            if cur_q is None:
                cur_q = mq.group(1).strip()
                cur_a = []
                mode = 'q'
            elif mode == 'q':
                return 'incomplete_question_before_next_question'
            else:
                ans = '\n'.join(cur_a).strip()
                if not cur_q:
                    return 'empty_question'
                if not ans:
                    return 'empty_answer'
                pairs += 1
                cur_q = mq.group(1).strip()
                cur_a = []
                mode = 'q'
        elif ma:
            if cur_q is None:
                return 'answer_before_question'
            if mode == 'a':
                return 'consecutive_answer_markers'
            cur_a.append(ma.group(1).strip())
            mode = 'a'
        else:
            if mode == 'a':
                cur_a.append(line)
            elif mode == 'q':
                cur_q = (cur_q + ' ' + line).strip() if cur_q else line
            else:
                return 'text_before_first_role_marker'
    if cur_q is not None:
        if mode != 'a':
            return 'unterminated_question'
        if not cur_q:
            return 'empty_question'
        if not '\n'.join(cur_a).strip():
            return 'empty_answer'
        pairs += 1
    if pairs == 0:
        return 'no_complete_qa_pair'
    return 'parse_history_answers_unreliable'


def _extract_body_after_preamble(text: str) -> tuple[str | None, bool]:
    """允许概述性前导文字（例如 'Earlier discussion covered:'）出现在首个角色标记前。

    只有当首个角色标记为 Q、且去掉前导后 parse_history_answers 可靠时才接受；
    前导不进入 last 问答块，也不改变原始角色标记/文本/顺序。
    """
    lines = text.splitlines(keepends=True)
    first = None
    for idx, raw in enumerate(lines):
        st = raw.strip()
        if not st:
            continue
        if JH._Q_RE.match(st):
            first = idx
            break
        if JH._A_RE.match(st):
            return None, False
        # 其他前导行允许，但不得为空（空已跳过）
    if first is None:
        return None, False
    body = ''.join(lines[first:])
    parsed = JH.parse_history_answers(body)
    if parsed.get('reliable') and parsed.get('pairs'):
        return body, True
    return None, False


def extract_last_full_turn(history: str) -> dict:
    """从原始 history 提取最后一个完整问答块（保留原文与内部换行）。

    先用 joint_history.parse_history_answers 验证边界；空/纯空白历史视为
    可靠空历史。若仅因概述性前导文字出现在首个 Q 标记前导致不可靠，则在验证
    去掉前导后的 Q/A 序列仍严格可靠时提取最后完整问答块。其余解析失败返回
    history=None、raw_span=None 与原因，由调用方按固定策略回退到 full。
    """
    text = history if isinstance(history, str) else ''
    if not text.strip():
        return {'history': '', 'reliable': True, 'reason': None,
                'raw_span': '', 'pairs': 0}
    parsed = JH.parse_history_answers(text)
    preamble_ignored = False
    working = text
    if not parsed.get('reliable'):
        if _diagnose_history(text) == 'text_before_first_role_marker':
            body, ok = _extract_body_after_preamble(text)
            if ok and body is not None:
                parsed = JH.parse_history_answers(body)
                working = body
                preamble_ignored = True
            else:
                return {'history': None, 'reliable': False,
                        'reason': _diagnose_history(text), 'raw_span': None,
                        'pairs': len(parsed.get('pairs') or [])}
        else:
            return {'history': None, 'reliable': False,
                    'reason': _diagnose_history(text), 'raw_span': None,
                    'pairs': len(parsed.get('pairs') or [])}
    pairs = list(parsed.get('pairs') or [])
    if not pairs:
        return {'history': None, 'reliable': False,
                'reason': 'parse_history_answers_unreliable', 'raw_span': None,
                'pairs': 0}
    if len(pairs) == 1 and not preamble_ignored:
        # 单块历史即整个原始历史；逐字节保留确保 last == full。
        return {'history': text, 'reliable': True, 'reason': None,
                'raw_span': text, 'pairs': 1}
    lines = working.splitlines(keepends=True)
    q_indices: list[int] = []
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if stripped and JH._Q_RE.match(stripped):
            q_indices.append(idx)
    if len(q_indices) != len(pairs):
        return {'history': None, 'reliable': False,
                'reason': 'question_marker_count_mismatch', 'raw_span': None,
                'pairs': len(pairs)}
    start = q_indices[-1]
    end = len(lines) - 1
    while end >= start and not lines[end].strip():
        end -= 1
    if end < start:
        return {'history': None, 'reliable': False,
                'reason': 'empty_last_turn_span', 'raw_span': None,
                'pairs': len(pairs)}
    raw_span = ''.join(lines[start:end + 1])
    recheck = JH.parse_history_answers(raw_span)
    if not recheck.get('reliable') or list(recheck.get('pairs') or []) != [pairs[-1]]:
        return {'history': None, 'reliable': False,
                'reason': 'span_reparse_mismatch', 'raw_span': None,
                'pairs': len(pairs)}
    return {'history': raw_span, 'reliable': True, 'reason': None,
            'raw_span': raw_span, 'pairs': len(pairs)}


def resolve_history_variant(history: str, variant: str) -> dict:
    """按 full / none / last 解析历史输入，并记录回退策略字段。

    full -> 原始字符串；none -> 空串；last -> extract_last_full_turn。
    解析不可靠时函数本身不静默替换，只返回 reliable=False、history=None，
    pipeline 可据 fallback_history 应用 full 回退并统计回退率。
    """
    if variant not in ('full', 'none', 'last'):
        raise ValueError(f'未知历史变体: {variant!r}')
    raw = history if isinstance(history, str) else ''
    base = {'variant': variant, 'fallback_policy': FALLBACK_POLICY,
            'fallback_history': raw, 'fallback_applied': False}
    if variant == 'full':
        return {**base, 'history': raw, 'reliable': True, 'reason': None,
                'raw_span': raw, 'pairs': None}
    if variant == 'none':
        return {**base, 'history': '', 'reliable': True, 'reason': None,
                'raw_span': '', 'pairs': 0}
    extracted = extract_last_full_turn(raw)
    return {**base, **extracted}


def _resolve_variant_for_row(full_history: str, variant: str) -> dict:
    """供打分与审计共用：解析变体并在不可靠时应用固定 full 回退。"""
    resolved = resolve_history_variant(full_history, variant)
    norm_full = _normalize_history(full_history)
    if variant == 'last' and not resolved['reliable']:
        effective = _normalize_history(resolved['fallback_history'])
        return {
            'variant': variant,
            'effective_history': effective,
            'reliable': False,
            'fallback_applied': True,
            'reason': resolved['reason'],
            'raw_span': resolved['raw_span'],
            'pairs': resolved['pairs'],
            'full_normalized': norm_full,
        }
    effective = _normalize_history(resolved['history'])
    return {
        'variant': variant,
        'effective_history': effective,
        'reliable': True,
        'fallback_applied': False,
        'reason': resolved['reason'],
        'raw_span': resolved['raw_span'],
        'pairs': resolved['pairs'],
        'full_normalized': norm_full,
    }


# --------------------------------------------------------------------------- 提示与协议

def _flags_to_int(flags: Mapping[str, Any]) -> int:
    value = 0
    if flags.get('history_truncated'):
        value |= TRUNC_HISTORY
    if flags.get('passage_truncated'):
        value |= TRUNC_PASSAGE
    if flags.get('query_truncated'):
        value |= TRUNC_QUERY
    return value


def _truncation_components(flags: Mapping[str, Any]) -> dict[str, Any]:
    return {
        'flag': _flags_to_int(flags),
        'history': bool(flags.get('history_truncated')),
        'passage': bool(flags.get('passage_truncated')),
        'query': bool(flags.get('query_truncated')),
    }


def _validate_answer_boundary(tokenizer, prompt: Mapping[str, Any]) -> dict:
    """校验 Yes/No 回答边界 token 化；不满足必须 raise。"""
    if not prompt.get('input_ids'):
        raise ValueError('空提示词无法校验回答边界')
    forms = []
    for label in r3p.LABELS:
        form = r3p.label_continuations(tokenizer, prompt, label)
        if not form[2]:
            raise ValueError(f'答案起点标签 token 边界无法验证: {label}={form[0]!r}')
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


def _build_plain_prompt(tokenizer, query: str, history: str, passage: str,
                        max_tokens: int) -> tuple[dict, dict]:
    row = {'query': str(query or ''), 'history': _normalize_history(history)}
    prompt, flags = r3p.fit_prompt(
        tokenizer, row, passage or '', thinking=THINKING, template=TEMPLATE,
        max_tokens=int(max_tokens))
    if not prompt.get('input_ids'):
        raise ValueError('空提示词')
    return prompt, flags


def _build_lora_prompt(tokenizer, query: str, history: str, passage: str,
                       max_tokens: int) -> tuple[dict, dict]:
    row = {'query': str(query or ''), 'history': _normalize_history(history)}
    return TA.build_pair_prompt(tokenizer, row, passage or '', int(max_tokens))


def _prompt_protocol_state(prompt: Mapping[str, Any], flags: Mapping[str, Any],
                           max_tokens: int) -> dict[str, Any]:
    used = int(len(prompt.get('input_ids') or []))
    untruncated = int(flags.get('untruncated_tokens', used))
    comps = _truncation_components(flags)
    max_flag = flags.get('max_input_tokens')
    if max_flag is not None and int(max_flag) != int(max_tokens):
        raise ValueError(
            f'fit_prompt 返回 max_input_tokens={max_flag} != {max_tokens}')
    truncated = bool(comps['flag'] or used > int(max_tokens)
                     or untruncated > int(max_tokens))
    return {'used_tokens': used, 'untruncated_tokens': untruncated,
            'flag': int(comps['flag']), 'truncated': truncated,
            'components': comps}


def _token_ids_sha(input_ids: Sequence[int]) -> str:
    return fingerprint([int(x) for x in input_ids])


def _model_identity_digest(info: Mapping[str, Any]) -> str:
    return fingerprint({str(k): _jsonable(v) for k, v in info.items()})


def _prompt_dedupe_key(model_identity_sha: str, template: str,
                       prompt_sha_value: str, max_tokens: int,
                       prompt_input_sha: str, passage_sha: str) -> str:
    """提示去重键：token ids 哈希 + 模型身份 + 模板/提示/上限 + 片段哈希。"""
    return fingerprint({
        'schema': 'top100-history-prompt-dedupe-v1',
        'model_identity_sha256': str(model_identity_sha),
        'template': str(template),
        'prompt_sha': str(prompt_sha_value),
        'max_input_tokens': int(max_tokens),
        'prompt_input_sha': str(prompt_input_sha),
        'passage_sha': str(passage_sha),
    })


def _query_row_for_signature(domain: str, row: Mapping[str, Any],
                             history: str) -> dict:
    return {
        'split': 'train',
        'domain': str(domain),
        'conversation': str(row.get('conversation', '')),
        'turn': int(row.get('turn', 0)),
        'topic': str(row.get('topic', '')),
        'query': str(row.get('query', '')),
        'history': _normalize_history(history),
    }


def _plain_pair_signature(model_info: Mapping[str, Any], query_row: Mapping[str, Any],
                          doc_id: str, best_chunk: int, text_sha: str,
                          prompt_sha_value: str, max_tokens: int) -> str:
    return JL.pair_signature(
        model_info, TEMPLATE, prompt_sha_value, int(max_tokens), query_row,
        str(doc_id), int(best_chunk), str(text_sha))


def _lora_pair_signature(model_info: Mapping[str, Any], adapter_sha: str,
                         query_row: Mapping[str, Any], doc_id: str,
                         best_chunk: int, text_sha: str,
                         prompt_input_sha: str, prompt_sha_value: str,
                         max_tokens: int) -> str:
    return TA.pair_signature(
        model_info, str(adapter_sha), TEMPLATE, prompt_sha_value, int(max_tokens),
        query_row, str(doc_id), int(best_chunk), str(text_sha),
        prompt_input_sha=str(prompt_input_sha))


def _to_float_list(values: Any) -> list[float]:
    if hasattr(values, 'detach'):
        values = values.detach()
    if hasattr(values, 'float'):
        values = values.float()
    if hasattr(values, 'cpu'):
        values = values.cpu()
    if isinstance(values, np.ndarray):
        values = values.tolist()
    elif hasattr(values, 'tolist'):
        values = values.tolist()
    return [float(x) for x in list(values)]


# --------------------------------------------------------------------------- 来源、基线与模型加载

def _model_identity(cfg: Mapping[str, Any]) -> dict:
    """固定 native/无思考/4096 的 LightOn 冻结模型身份。"""
    spec = dict(cfg.get('lighton') or {})
    if 'max_input_tokens' in spec and spec['max_input_tokens'] is not None:
        if int(spec['max_input_tokens']) != MAX_INPUT_TOKENS:
            raise ValueError(
                f'lighton.max_input_tokens={spec["max_input_tokens"]} '
                f'与固定协议 {MAX_INPUT_TOKENS} 不一致')
    if str(spec.get('template', TEMPLATE)) != TEMPLATE:
        raise ValueError(f'LightOn 模板必须为 {TEMPLATE!r}: {spec.get("template")!r}')
    if bool(spec.get('thinking', False)):
        raise ValueError('LightOn 协议必须关闭 thinking')
    info = JL.model_identity(dict(cfg))
    if info.get('template') != TEMPLATE:
        raise ValueError(f'LightOn 身份模板不一致: {info.get("template")}')
    if info.get('prompt_sha') != r3p.prompt_sha(TEMPLATE):
        raise ValueError('LightOn 身份 prompt_sha 与固定 native 模板不一致')
    if bool(info.get('thinking', False)):
        raise ValueError('LightOn 身份必须关闭 thinking')
    return info


def _resolve_roots(cfg: Mapping[str, Any], source_root: Path | str | None
                   ) -> tuple[Path, Path]:
    """返回 (旧 S 基线/语料/索引根, 旧 R 适配器/adapter_t 根)，只读。"""
    src = Path(source_root).expanduser().resolve() if source_root is not None else None
    cfg_s = cfg_r = None
    try:
        cfg_s, cfg_r = ABL.source_roots(cfg)
        cfg_s = Path(cfg_s).resolve()
        cfg_r = Path(cfg_r).resolve()
    except Exception:
        cfg_s = cfg_r = None

    def has_shared(p: Path | None) -> bool:
        return p is not None and (p / 'shared' / 'train').is_dir()

    def has_adapter(p: Path | None) -> bool:
        return p is not None and (
            (p / 'models' / 'adapters').is_dir() or (p / 'adapter_t').is_dir())

    if has_shared(src):
        S = src
    elif cfg_s is not None and has_shared(cfg_s):
        S = cfg_s
    elif src is not None:
        S = src
    elif cfg_s is not None:
        S = cfg_s
    else:
        raise FileNotFoundError('无法确定只读来源 S 根')

    if has_adapter(src) and not has_shared(src):
        R = src
    elif cfg_r is not None and (cfg_r.exists() or has_adapter(cfg_r)):
        R = cfg_r
    elif has_adapter(src):
        R = src
    elif cfg_r is not None:
        R = cfg_r
    elif src is not None:
        R = src
    else:
        raise FileNotFoundError('无法确定只读来源 R 根')
    return S, R


def _guard_root_outside_sources(root: Path, S: Path, R: Path) -> None:
    rr = root.resolve()
    for label, src in (('S', S), ('R', R)):
        try:
            sr = src.resolve()
        except OSError:
            continue
        if rr == sr:
            raise ValueError(f'输出 root 不得等于只读来源 {label}: {root}')
        try:
            rr.relative_to(sr)
            raise ValueError(f'输出 root 不得位于只读来源 {label} 内: {root}')
        except ValueError as error:
            if str(error).startswith('输出 root 不得位于'):
                raise
        try:
            sr.relative_to(rr)
            raise ValueError(f'只读来源 {label} 不得位于输出 root 内: {root}')
        except ValueError as error:
            if str(error).startswith('只读来源'):
                raise


def _original_p_from_source(S: Path, domain: str, base: Mapping[str, Any],
                            topics: Sequence[str], cfg: Mapping[str, Any]) -> np.ndarray:
    """读取并校验 features_lighton.raw_diff 经 base_index 投影得到的 p。"""
    n = len(topics)
    p_base = np.asarray(base['p'], dtype=np.float32)
    if p_base.shape != (n, BASE_DEPTH):
        raise ValueError(f'{domain}: baseline p 形状 {p_base.shape} != {(n, BASE_DEPTH)}')
    if not np.isfinite(p_base).all():
        raise ValueError(f'{domain}: baseline p 含非有限值')
    path = Path(S) / 'shared' / 'train' / domain / 'features_lighton.npz'
    if not path.is_file():
        return p_base
    with np.load(path, allow_pickle=False) as data:
        if 'raw_diff' not in data.files:
            raise ValueError(f'{path}: 缺少 raw_diff')
        raw = np.asarray(data['raw_diff'], dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != n:
            raise ValueError(f'{path}: raw_diff 形状 {raw.shape} 与基线 {n} 行不一致')
        if 'topics' in data.files:
            stored = [str(t) for t in np.asarray(data['topics']).tolist()]
            if len(stored) != len(set(stored)) or set(stored) != set(topics):
                raise ValueError(f'{path}: raw_diff topics 与基线不一致')
            if stored != list(topics):
                order = {t: i for i, t in enumerate(stored)}
                raw = raw[[order[str(t)] for t in topics]]
    bi = np.asarray(base['base_index'], dtype=np.int64)
    if bi.shape != (n, BASE_DEPTH):
        raise ValueError(f'{domain}: base_index 形状错误 {bi.shape}')
    rows = np.arange(n, dtype=np.int64)[:, None]
    projected = np.asarray(raw[rows, bi], dtype=np.float32)
    if not np.isfinite(projected).all():
        raise ValueError(f'{path}: 投影 p 含非有限值')
    if projected.shape != p_base.shape:
        raise ValueError(f'{domain}: 投影 p 形状 {projected.shape} != {p_base.shape}')
    max_diff = float(np.max(np.abs(projected.astype(np.float64) - p_base.astype(np.float64))))
    if max_diff > 1e-6:
        raise ValueError(
            f'{domain}: features_lighton.raw_diff[base_index] 与 baseline p 最大差 {max_diff}')
    return projected


def _load_domain_baseline(cfg: Mapping[str, Any], source_root: Path | str,
                          domain: str) -> dict:
    """只读加载 Train 基线前百及每行查询/片段元数据，对齐到 baseline 行序。"""
    S = Path(source_root)
    legacy = ABL.legacy_config(cfg) if hasattr(ABL, 'legacy_config') else dict(cfg)
    base = None
    try:
        cfg_s, _ = ABL.source_roots(cfg)
        if Path(cfg_s).resolve() == S.resolve():
            base = ABL.load_train_baseline(cfg, domain)
    except Exception:
        base = None
    if base is None:
        base = T.load_baseline(S, 'train', domain, legacy)
    domain_bundle = TA._load_baseline_domain(S, 'train', domain, cfg)
    domain_rows = list(domain_bundle['rows'])
    topics = [str(t) for t in base['topics']]
    n = len(topics)
    if n == 0 or len(set(topics)) != n:
        raise ValueError(f'{domain}: baseline topics 为空或重复')
    if len(domain_rows) != n:
        raise ValueError(f'{domain}: baseline 行数 {len(domain_rows)} != {n}')
    row_by_topic = {}
    for row in domain_rows:
        t = str(row['topic'])
        if t in row_by_topic:
            raise ValueError(f'{domain}: 存在重复 topic {t}')
        row_by_topic[t] = row
    if set(row_by_topic) != set(topics):
        raise ValueError(f'{domain}: baseline topics 与查询表不一致')
    doc_ids = np.asarray(base['doc_ids'], dtype=str)
    base_index = np.asarray(base['base_index'], dtype=np.int64)
    if doc_ids.shape != (n, BASE_DEPTH) or base_index.shape != (n, BASE_DEPTH):
        raise ValueError(f'{domain}: baseline doc_ids/base_index 形状错误')
    chunks = np.zeros((n, BASE_DEPTH), dtype=np.int64)
    fold_arr = np.asarray(base['fold'], dtype=np.int64)
    if fold_arr.shape != (n,):
        raise ValueError(f'{domain}: baseline fold 形状错误')
    query_rows = list(base.get('query_rows') or [])
    if len(query_rows) != n:
        raise ValueError(f'{domain}: baseline query_rows 行数 {len(query_rows)} != {n}')
    depths = base.get('depth')
    ordered: list[dict] = []
    for i, topic in enumerate(topics):
        row = dict(row_by_topic[topic])
        got_docs = [str(d) for d in row.get('doc_ids') or []]
        if got_docs != doc_ids[i].tolist():
            raise ValueError(f'{domain}/{topic}: doc_ids 与 baseline 不一致')
        got_base = [int(x) for x in row.get('base_index') or []]
        if got_base != base_index[i].tolist():
            raise ValueError(f'{domain}/{topic}: base_index 与 baseline 不一致')
        got_chunks = [int(x) for x in row.get('chunks') or []]
        if len(got_chunks) != BASE_DEPTH:
            raise ValueError(f'{domain}/{topic}: chunks 长度 {len(got_chunks)} != {BASE_DEPTH}')
        if 'full_best_chunk' in base:
            fbc = np.asarray(base['full_best_chunk'], dtype=np.int64)
            if fbc.shape != (n, BASE_DEPTH) or fbc[i].tolist() != got_chunks:
                raise ValueError(f'{domain}/{topic}: chunks 与 baseline full_best_chunk 不一致')
        chunks[i] = np.asarray(got_chunks, dtype=np.int64)
        qrow = query_rows[i]
        for field in ('query', 'history', 'conversation', 'turn'):
            if field not in qrow or qrow[field] is None:
                continue
            if field == 'turn':
                if int(row['turn']) != int(qrow['turn']):
                    raise ValueError(f'{domain}/{topic}: turn 与 baseline 不一致')
            elif field == 'history':
                if _normalize_history(row.get('history')) != _normalize_history(qrow['history']):
                    raise ValueError(f'{domain}/{topic}: history 与 baseline 不一致')
            elif str(row.get(field, '')) != str(qrow[field]):
                raise ValueError(f'{domain}/{topic}: {field} 与 baseline 不一致')
        shas = row.get('text_shas')
        if shas is None or len(shas) != BASE_DEPTH:
            raise ValueError(f'{domain}/{topic}: text_shas 长度不为 {BASE_DEPTH}')
        row['text_shas'] = ['' if x is None else str(x) for x in shas]
        row['fold'] = int(fold_arr[i])
        if depths is not None and i < len(depths):
            row['depth'] = int(np.asarray(depths)[i])
        elif 'depth' in qrow:
            row['depth'] = int(qrow['depth'])
        else:
            row['depth'] = 0
        ordered.append(row)
    p = _original_p_from_source(S, domain, base, topics, cfg)
    features_path = S / 'shared' / 'train' / domain / 'features_lighton.npz'
    text_shas = np.asarray([r['text_shas'] for r in ordered], dtype=str)
    baseline_hash = base.get('baseline_hash')
    if not baseline_hash:
        baseline_hash = fingerprint({
            'schema': 'top100-history-baseline-v1', 'domain': domain,
            'topics': topics, 'doc_ids': doc_ids.tolist(),
            'base_index': base_index.tolist(),
        })
    return {
        'domain': domain,
        'split': 'train',
        'topics': topics,
        'rows': ordered,
        'doc_ids': doc_ids,
        'base_index': base_index,
        'chunks': chunks,
        'text_shas': text_shas,
        'p': np.asarray(p, dtype=np.float32),
        'fold': fold_arr,
        'depth': np.asarray([r['depth'] for r in ordered], dtype=np.int64),
        'baseline_hash': str(baseline_hash),
        'p_source_sha256': (sha256_file(features_path)
                            if features_path.is_file() else ''),
        'query_hash': base.get('query_hash'),
        'candidate_hash': base.get('candidate_hash'),
    }


def _load_domain_resolver(source_root: Path | str, domain: str,
                          cfg: Mapping[str, Any]):
    _, _, resolver = TA._load_corpus_and_resolver(
        Path(source_root), domain, dict(cfg))
    return resolver


def _resolve_passage_cached(cache: dict, resolver, doc_id: str, chunk: int,
                            supplied_sha: str | None) -> dict:
    key = (str(doc_id), int(chunk))
    cached = cache.get(key)
    if cached is None:
        supplied = str(supplied_sha) if supplied_sha else None
        resolved = TA._resolve_passage(resolver, str(doc_id), int(chunk), supplied)
        cached = {
            'passage': resolved['passage'],
            'text_sha': resolved['text_sha'],
            'extraction': resolved.get('extraction'),
            'best_chunk': int(chunk),
        }
        cache[key] = cached
    elif supplied_sha and str(supplied_sha) != cached['text_sha']:
        raise ValueError(
            f'{doc_id}: 候选 bge_text_sha 与回取片段原文哈希不一致')
    return cached


def _load_original_t(R: Path | str, cfg: Mapping[str, Any], domain: str,
                     baseline: Mapping[str, Any]) -> dict:
    """只读加载 adapter_t/train/<domain>.npz 的 t（对齐基线行序）。"""
    t = ABL.load_adapter_t(Path(R), cfg, domain, baseline)
    path = Path(R) / 'adapter_t' / 'train' / f'{domain}.npz'
    return {
        't': np.asarray(t, dtype=np.float32),
        'path': str(path),
        'sha256': sha256_file(path) if path.is_file() else None,
    }


def _load_adapter_info(R: Path | str, cfg: Mapping[str, Any], fold: int) -> dict:
    fold = int(fold)
    target_dir = Path(TA._adapter_dir(Path(R), fold))
    if target_dir.name == 'full' or 'full' in target_dir.parts[-2:]:
        raise ValueError(f'禁止使用全量适配器: {target_dir}')
    if target_dir.name != f'fold{fold}':
        raise ValueError(f'适配器目录 {target_dir} 与 fold{fold} 不一致')
    meta, sha = TA._adapter_meta_and_sha(target_dir, fold)
    if meta.get('fold') != fold:
        raise ValueError(f'{target_dir}: meta.fold={meta.get("fold")} != {fold}')
    return {
        'fold': fold,
        'dir': target_dir,
        'meta': meta,
        'sha256': sha,
        'adapter_file': meta.get('adapter_file'),
    }


def _collect_adapter_infos(R: Path | str, cfg: Mapping[str, Any]) -> dict[int, dict]:
    n_folds = int((cfg.get('folds') or {}).get('n', 5))
    if n_folds < 1:
        raise ValueError(f'folds.n 非法: {n_folds}')
    infos = {}
    for fold in range(n_folds):
        infos[fold] = _load_adapter_info(R, cfg, fold)
    return infos


def _load_plain_tokenizer(cfg: Mapping[str, Any]):
    return TA._load_tokenizer_only(dict(cfg))


def _load_lora_tokenizer(cfg: Mapping[str, Any]):
    return TA._load_tokenizer_only(dict(cfg))


def _load_plain_scorer(cfg: Mapping[str, Any], device: str, max_tokens: int):
    spec = dict(cfg.get('lighton') or {})
    batch_size = int(spec.get('batch_size', 8))
    return JL.load_lighton_scorer(
        dict(cfg), batch_size=batch_size, max_input_tokens=int(max_tokens),
        template=TEMPLATE, device=device)


def _load_lora_model(cfg: Mapping[str, Any], target_dir: Path,
                     adapter_meta: Mapping[str, Any], tokenizer, device: str):
    return TA._load_inference_model(
        dict(cfg), Path(target_dir), dict(adapter_meta), device, tokenizer=tokenizer)


def _score_lora_prompts(model, tokenizer, prompts: Sequence[Mapping[str, Any]],
                        device: str):
    return TA._score_prompts_tensor(
        model, tokenizer, list(prompts), device, padding_side='right')


# --------------------------------------------------------------------------- 缓存路径、期望与校验

def _history_score_paths(root: Path | str, kind: str, variant: str,
                         domain: str) -> tuple[Path, Path]:
    base = Path(root) / 'cache' / 'history_scores' / kind / variant
    return base / f'{domain}.npz', base / f'{domain}.meta.json'


def _unlink_quiet(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            if Path(path).exists():
                Path(path).unlink()
        except OSError:
            pass


def _module_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def _lora_model_descriptor(base_info: Mapping[str, Any],
                           adapter_infos: Mapping[int, Mapping[str, Any]]) -> dict:
    return {
        'base': dict(base_info),
        'base_identity_sha256': _model_identity_digest(base_info),
        'adapters': {
            str(int(f)): {
                'fold': int(f),
                'dir': str(info['dir']),
                'adapter_file': info.get('adapter_file'),
                'adapter_sha256': info['sha256'],
            }
            for f, info in sorted(adapter_infos.items())
        },
        'full_adapter_used': False,
    }


def _lora_model_identity_sha(base_info: Mapping[str, Any],
                             adapter_infos: Mapping[int, Mapping[str, Any]]) -> str:
    return _model_identity_digest(_lora_model_descriptor(base_info, adapter_infos))


def _expected_for_domain(*, kind: str, variant: str, domain: str,
                         baseline: Mapping[str, Any], k: int, partial: bool,
                         max_rows_per_domain: int | None, cfg: Mapping[str, Any],
                         model_info: Mapping[str, Any], model_identity_sha: str,
                         prompt_sha: str, max_tokens: int,
                         adapter_infos: Mapping[int, Mapping[str, Any]] | None = None,
                         original_t_sha256: str | None = None,
                         baseline_extra: Mapping[str, Any] | None = None
                         ) -> dict[str, Any]:
    topics = [str(t) for t in list(baseline['topics'])[:k]]
    doc_ids = np.asarray(baseline['doc_ids'][:k], dtype=str)
    base_index = np.asarray(baseline['base_index'][:k], dtype=np.int64)
    text_shas = np.asarray(baseline['text_shas'][:k], dtype=str)
    folds = (np.asarray(baseline['fold'][:k], dtype=np.int64)
             if kind == 'lora' else None)
    extra = dict(baseline_extra or {})
    meta = {
        'kind': kind,
        'variant': variant,
        'domain': domain,
        'split': 'train',
        'rows': int(k),
        'partial': bool(partial),
        'max_rows_per_domain': (None if max_rows_per_domain is None
                                else int(max_rows_per_domain)),
        'topics_sha': fingerprint(topics),
        'doc_ids_sha': fingerprint(doc_ids.tolist()),
        'base_index_sha': fingerprint(base_index.tolist()),
        'text_sha_source_sha': fingerprint(text_shas.tolist()),
        'baseline_hash': str(baseline.get('baseline_hash')),
        'p_source_sha256': str(extra.get('p_source_sha256') or ''),
        'original_t_sha256': str(original_t_sha256 or ''),
        'config_sha': _canonical_config_sha(cfg),
        'config_raw_sha256': str(_config_raw_sha(cfg) or ''),
        'code_sha': str(_code_sha() or ''),
        'module_sha256': _module_sha256(),
        'model_identity_sha': str(model_identity_sha),
        'base_model_identity_sha': _model_identity_digest(model_info),
        'prompt_sha': str(prompt_sha),
        'prompt_version': r3p.PROMPT_VERSION,
        'template': TEMPLATE,
        'max_input_tokens': int(max_tokens),
        'thinking': THINKING,
    }
    if kind == 'lora':
        infos = adapter_infos or {}
        meta['fold_sha'] = fingerprint(folds.tolist())
        meta['adapter_sha256_by_fold'] = {
            str(int(f)): str(info['sha256']) for f, info in sorted(infos.items())
        }
    return {
        'meta': meta,
        'arrays': {
            'topics': topics,
            'doc_ids': doc_ids,
            'base_index': base_index,
            'text_shas': text_shas,
            'folds': folds,
        },
    }


def _validate_existing_score(npz_path: Path, meta_path: Path, expected: Mapping[str, Any],
                             kind: str, variant: str, origin_label: str,
                             adapter_infos: Mapping[int, Mapping[str, Any]] | None = None
                             ) -> tuple[bool, str, dict | None]:
    """校验已有缓存签名、覆盖、形状与计数；仅哈希完全一致才复用。"""
    if not npz_path.is_file() or not meta_path.is_file():
        return False, 'missing_file', None
    try:
        meta = read_json(meta_path)
    except Exception as error:
        return False, f'meta_unreadable:{type(error).__name__}', None
    if meta.get('schema') != SCHEMA_SCORE_META:
        return False, 'schema_mismatch', meta
    if meta.get('complete') is not True:
        return False, 'not_complete', meta
    exp = expected['meta']
    for key in ('kind', 'variant', 'domain', 'split', 'rows', 'partial',
                'topics_sha', 'doc_ids_sha', 'base_index_sha', 'text_sha_source_sha',
                'baseline_hash', 'p_source_sha256', 'original_t_sha256', 'config_sha',
                'config_raw_sha256', 'code_sha', 'module_sha256', 'model_identity_sha',
                'base_model_identity_sha', 'prompt_sha', 'prompt_version', 'template',
                'max_input_tokens', 'thinking'):
        if meta.get(key) != exp.get(key):
            return False, f'meta_mismatch:{key}', meta
    if kind == 'lora':
        if meta.get('fold_sha') != exp.get('fold_sha'):
            return False, 'meta_mismatch:fold_sha', meta
        if meta.get('adapter_sha256_by_fold') != exp.get('adapter_sha256_by_fold'):
            return False, 'meta_mismatch:adapter_sha256_by_fold', meta
    npz_sha = meta.get('npz_sha256') or (meta.get('hashes') or {}).get('npz_sha256')
    if not npz_sha:
        return False, 'npz_sha_missing', meta
    try:
        if sha256_file(npz_path) != str(npz_sha):
            return False, 'npz_sha_mismatch', meta
    except OSError as error:
        return False, f'npz_unreadable:{type(error).__name__}', meta
    n = int(exp['rows'])
    pairs = n * BASE_DEPTH
    counts = meta.get('counts') or {}
    if int(counts.get('pairs', -1)) != pairs:
        return False, 'counts_pairs_mismatch', meta
    required = ('topics', 'raw_score', 'input_sha', 'input_row_sha', 'signatures',
                'reuse_source', 'trunc_flags', 'prompt_tokens',
                'untruncated_tokens', 'doc_ids', 'base_index', 'text_sha',
                'history_sha', 'reliable_flags', 'fallback_flags')
    if kind == 'lora':
        required = required + ('fold',)
    try:
        data = np.load(npz_path, allow_pickle=False)
    except Exception as error:
        return False, f'npz_unreadable:{type(error).__name__}', meta
    with data as z:
        missing = [k for k in required if k not in z.files]
        if missing:
            return False, f'npz_missing:{missing[0]}', meta
        arrays = {k: np.asarray(z[k]) for k in required}
    arr_exp = expected['arrays']
    try:
        if [str(x) for x in arrays['topics'].tolist()] != list(arr_exp['topics']):
            return False, 'npz_topics_mismatch', meta
        if arrays['raw_score'].shape != (n, BASE_DEPTH):
            return False, 'npz_raw_score_shape', meta
        raw = np.asarray(arrays['raw_score'], dtype=np.float32)
        if not np.isfinite(raw).all():
            return False, 'npz_raw_score_nonfinite', meta
        if not np.array_equal(np.asarray(arrays['doc_ids'], dtype=str),
                              arr_exp['doc_ids']):
            return False, 'npz_doc_ids_mismatch', meta
        if not np.array_equal(np.asarray(arrays['base_index'], dtype=np.int64),
                              arr_exp['base_index']):
            return False, 'npz_base_index_mismatch', meta
        for key in ('input_sha', 'signatures'):
            a = arrays[key]
            if a.shape != (n, BASE_DEPTH) or any(not str(x) for x in a.reshape(-1).tolist()):
                return False, f'npz_{key}_invalid', meta
        if arrays['input_row_sha'].shape != (n,):
            return False, 'npz_input_row_sha_shape', meta
        src = arrays['reuse_source']
        if src.shape != (n, BASE_DEPTH):
            return False, 'npz_reuse_source_shape', meta
        flat_src = [str(x) for x in src.reshape(-1).tolist()]
        allowed = {origin_label, REUSE_DEDUPE, REUSE_COMPUTED}
        if any(x not in allowed for x in flat_src):
            return False, 'npz_reuse_source_invalid', meta
        trunc = arrays['trunc_flags']
        if trunc.shape != (n, BASE_DEPTH) or int(np.count_nonzero(trunc)) != 0:
            return False, 'npz_trunc_flags_invalid', meta
        pt = arrays['prompt_tokens']
        ut = arrays['untruncated_tokens']
        if pt.shape != (n, BASE_DEPTH) or ut.shape != (n, BASE_DEPTH):
            return False, 'npz_token_shape', meta
        if int(pt.min()) <= 0 or int(pt.max()) > int(exp['max_input_tokens']):
            return False, 'npz_prompt_tokens_invalid', meta
        if int(ut.max()) > int(exp['max_input_tokens']):
            return False, 'npz_untruncated_tokens_invalid', meta
        tsha = np.asarray(arrays['text_sha'], dtype=str)
        if tsha.shape != (n, BASE_DEPTH):
            return False, 'npz_text_sha_shape', meta
        base_tsha = np.asarray(arr_exp['text_shas'], dtype=str)
        mask = base_tsha != ''
        if mask.any() and not np.array_equal(tsha[mask], base_tsha[mask]):
            return False, 'npz_text_sha_mismatch', meta
        for key in ('history_sha', 'reliable_flags', 'fallback_flags'):
            if arrays[key].shape != (n,):
                return False, f'npz_{key}_shape', meta
        if kind == 'lora':
            if not np.array_equal(np.asarray(arrays['fold'], dtype=np.int64),
                                  np.asarray(arr_exp['folds'], dtype=np.int64)):
                return False, 'npz_fold_mismatch', meta
            if meta.get('full_adapter_used') is True:
                return False, 'full_adapter_used', meta
            fold_audit = meta.get('fold_audit') or {}
            if fold_audit.get('leakage_free') is not True:
                return False, 'fold_audit_not_leakage_free', meta
            if len(set(flat_src)) == 1 and flat_src[0] not in allowed:
                return False, 'npz_reuse_source_invalid', meta
        orig_count = flat_src.count(origin_label)
        dedupe_count = flat_src.count(REUSE_DEDUPE)
        computed_count = flat_src.count(REUSE_COMPUTED)
        if orig_count + dedupe_count + computed_count != pairs:
            return False, 'npz_reuse_source_sum', meta
        for key, got in (('reused', orig_count), ('dedupe_hits', dedupe_count),
                         ('computed', computed_count)):
            if int(counts.get(key, -1)) != got:
                return False, f'counts_{key}_mismatch', meta
        if int(counts.get('cache_hits', -1)) != orig_count + dedupe_count:
            return False, 'counts_cache_hits_mismatch', meta
        if int(counts.get('truncated_pairs', 0)) != 0:
            return False, 'counts_truncated_nonzero', meta
        dedupe_meta = meta.get('dedupe') or {}
        if kind == 'lora':
            folds_v = np.asarray(arrays['fold'], dtype=np.int64)
            shas_v = np.asarray(arrays['input_sha'])
            actual_unique = len({
                (int(folds_v[i]), str(shas_v[i, j]))
                for i in range(n) for j in range(BASE_DEPTH)})
        else:
            actual_unique = len(set(
                str(x) for x in arrays['input_sha'].reshape(-1).tolist()))
        if dedupe_meta and int(dedupe_meta.get('unique_input_shas', -1)) != actual_unique:
            return False, 'dedupe_unique_mismatch', meta
        if adapter_infos is not None and kind == 'lora':
            current = {str(int(f)): str(info['sha256'])
                       for f, info in sorted(adapter_infos.items())}
            if meta.get('adapter_sha256_by_fold') != current:
                return False, 'adapter_sha_changed', meta
    except (KeyError, ValueError, TypeError) as error:
        return False, f'npz_validation_error:{type(error).__name__}', meta
    return True, 'valid', meta


def _resumed_summary(kind: str, variant: str, domain: str, npz_path: Path,
                     meta_path: Path, meta: Mapping[str, Any]) -> dict:
    counts = dict(meta.get('counts') or {})
    return {
        'kind': kind, 'variant': variant, 'domain': domain,
        'status': 'resumed', 'resumed': True,
        'npz': str(npz_path), 'meta': str(meta_path),
        'rows': int(meta.get('rows', counts.get('rows', 0))),
        'pairs': int(counts.get('pairs', 0)),
        'counts': counts,
        'seconds': 0.0,
        'peak_gpu_gb': float(counts.get('peak_gpu_gb', meta.get('peak_gpu_gb', 0.0)) or 0.0),
        'partial': bool(meta.get('partial', False)),
        'baseline_hash': meta.get('baseline_hash'),
        'topics_sha': meta.get('topics_sha'),
        'reuse_counts': dict(meta.get('reuse_counts') or {}),
        'parse': dict(meta.get('parse') or {}),
        'dedupe': dict(meta.get('dedupe') or {}),
        'fold_audit': dict(meta.get('fold_audit') or {}) if kind == 'lora' else None,
        'resume_reason': 'valid',
        'resume_invalidated_reason': None,
    }


# --------------------------------------------------------------------------- 提示准备

def _prepare_domain_state(*, kind: str, variant: str, domain: str,
                          baseline: Mapping[str, Any], k: int,
                          original_scores: np.ndarray,
                          model_info: Mapping[str, Any],
                          base_model_identity_sha: str,
                          model_identity_sha: str,
                          prompt_sha: str, max_tokens: int,
                          tokenizer, resolver,
                          adapter_infos: Mapping[int, Mapping[str, Any]] | None,
                          global_unique: dict, key_scores: dict) -> dict:
    """构建一个域/变体的全部提示、签名、复用与待前向键。"""
    started_at = time.perf_counter()
    rows_all = list(baseline['rows'])
    rows = rows_all[:k]
    topics = [str(t) for t in list(baseline['topics'])[:k]]
    doc_ids = np.asarray(baseline['doc_ids'][:k], dtype=str)
    base_index = np.asarray(baseline['base_index'][:k], dtype=np.int64)
    chunks = (np.asarray(baseline['chunks'][:k], dtype=np.int64)
              if 'chunks' in baseline else np.zeros((k, BASE_DEPTH), dtype=np.int64))
    text_shas_base = (np.asarray(baseline['text_shas'][:k], dtype=str)
                      if 'text_shas' in baseline else
                      np.full((k, BASE_DEPTH), '', dtype=str))
    folds_all = np.asarray(baseline.get('fold'), dtype=np.int64)
    folds = folds_all[:k] if kind == 'lora' else None
    if kind == 'lora':
        if folds is None or folds.shape != (k,):
            raise ValueError(f'{domain}: lora 需要与行数一致的 fold 数组')
        for f in folds.tolist():
            if int(f) not in (adapter_infos or {}):
                raise ValueError(f'{domain}: 缺少 fold{int(f)} 适配器身份')
    orig = np.asarray(original_scores, dtype=np.float32)[:k]
    if orig.shape != (k, BASE_DEPTH) or not np.isfinite(orig).all():
        raise ValueError(f'{domain}: 原分数形状/有限性错误 {orig.shape}')

    raw_score = np.full((k, BASE_DEPTH), np.nan, dtype=np.float32)
    prompt_tokens = np.zeros((k, BASE_DEPTH), dtype=np.int32)
    untruncated_tokens = np.zeros((k, BASE_DEPTH), dtype=np.int32)
    trunc_flags = np.zeros((k, BASE_DEPTH), dtype=np.uint8)
    chunk_matrix = np.zeros((k, BASE_DEPTH), dtype=np.int32)
    input_sha_rows: list[list[str]] = [['' for _ in range(BASE_DEPTH)] for _ in range(k)]
    signatures_rows: list[list[str]] = [['' for _ in range(BASE_DEPTH)] for _ in range(k)]
    reuse_rows: list[list[str]] = [['' for _ in range(BASE_DEPTH)] for _ in range(k)]
    text_sha_rows: list[list[str]] = [['' for _ in range(BASE_DEPTH)] for _ in range(k)]
    history_sha = ['' for _ in range(k)]
    reliable_flags = np.zeros(k, dtype=np.uint8)
    fallback_flags = np.zeros(k, dtype=np.uint8)

    pending_pairs: list[tuple[int, int, str]] = []
    passage_cache: dict[tuple[str, int], dict] = {}
    label_info: dict | None = None
    trunc_counts = {'history': 0, 'passage': 0, 'query': 0}
    truncated_pairs = 0
    trunc_examples: list[dict] = []
    parse_stats = {
        'variant': variant,
        'rows': int(k),
        'empty_history_rows': 0,
        'with_history_rows': 0,
        'parse_attempted': bool(variant == 'last'),
        'unreliable_rows': 0,
        'reliable_rows': 0,
        'fallback_rows': 0,
        'failure_reasons': {},
    }
    key_conflicts = 0
    original_label = REUSE_PLAIN if kind == 'plain' else REUSE_LORA

    for i, row in enumerate(rows):
        full_history = str(row.get('history', '') or '')
        norm_full = _normalize_history(full_history)
        if norm_full:
            parse_stats['with_history_rows'] += 1
        else:
            parse_stats['empty_history_rows'] += 1
        rv = _resolve_variant_for_row(full_history, variant)
        eff_hist = str(rv['effective_history'])
        history_sha[i] = _sha_text(eff_hist)
        reliable_flags[i] = 1 if rv['reliable'] else 0
        fallback_flags[i] = 1 if rv['fallback_applied'] else 0
        if variant == 'last':
            if rv['reliable']:
                parse_stats['reliable_rows'] += 1
            else:
                parse_stats['unreliable_rows'] += 1
                parse_stats['fallback_rows'] += 1
                reason = str(rv.get('reason') or 'unreliable')
                parse_stats['failure_reasons'][reason] = (
                    parse_stats['failure_reasons'].get(reason, 0) + 1)
        else:
            parse_stats['reliable_rows'] += 1
        reuse_direct = (eff_hist == norm_full)

        if kind == 'lora':
            fold_i = int(folds[i])
            adapter_info = (adapter_infos or {}).get(fold_i)
            if adapter_info is None:
                raise ValueError(f'{domain}: 缺少 fold{fold_i} 适配器')
            adapter_sha = str(adapter_info['sha256'])
            dedupe_model_sha = fingerprint({
                'base_identity_sha256': base_model_identity_sha,
                'adapter_sha256': adapter_sha,
                'fold': fold_i,
            })
        else:
            fold_i = None
            adapter_sha = None
            dedupe_model_sha = base_model_identity_sha

        query_sig_row = _query_row_for_signature(domain, row, eff_hist)
        for j in range(BASE_DEPTH):
            doc_id = str(doc_ids[i, j])
            chunk = int(chunks[i, j])
            supplied = text_shas_base[i, j]
            supplied = str(supplied) if supplied else None
            passage_info = _resolve_passage_cached(
                passage_cache, resolver, doc_id, chunk, supplied)
            passage = passage_info['passage']
            text_sha = str(passage_info['text_sha'])
            if kind == 'plain':
                prompt, flags = _build_plain_prompt(
                    tokenizer, str(row.get('query', '')), eff_hist, passage, max_tokens)
            else:
                prompt, flags = _build_lora_prompt(
                    tokenizer, str(row.get('query', '')), eff_hist, passage, max_tokens)
            state_proto = _prompt_protocol_state(prompt, flags, max_tokens)
            if state_proto['truncated']:
                truncated_pairs += 1
                comps = state_proto['components']
                for name in ('history', 'passage', 'query'):
                    if comps.get(name):
                        trunc_counts[name] += 1
                if len(trunc_examples) < 5:
                    trunc_examples.append({
                        'domain': domain, 'variant': variant, 'topic': str(row['topic']),
                        'doc_id': doc_id, 'best_chunk': chunk,
                        'used_tokens': state_proto['used_tokens'],
                        'untruncated_tokens': state_proto['untruncated_tokens'],
                        'flags': int(state_proto['flag']),
                    })
                trunc_flags[i, j] = state_proto['flag']
                continue
            if label_info is None:
                label_info = _validate_answer_boundary(tokenizer, prompt)
            used = int(state_proto['used_tokens'])
            untruncated = int(state_proto['untruncated_tokens'])
            prompt_tokens[i, j] = used
            untruncated_tokens[i, j] = untruncated
            chunk_matrix[i, j] = chunk
            text_sha_rows[i][j] = text_sha
            ids_sha = _token_ids_sha(prompt['input_ids'])
            input_sha_rows[i][j] = ids_sha
            if kind == 'plain':
                sig = _plain_pair_signature(
                    model_info, query_sig_row, doc_id, chunk, text_sha,
                    prompt_sha, max_tokens)
            else:
                sig = _lora_pair_signature(
                    model_info, str(adapter_sha), query_sig_row, doc_id, chunk,
                    text_sha, ids_sha, prompt_sha, max_tokens)
            signatures_rows[i][j] = sig
            dedupe_key = _prompt_dedupe_key(
                dedupe_model_sha, TEMPLATE, prompt_sha, max_tokens, ids_sha, text_sha)
            if reuse_direct:
                score = float(orig[i, j])
                if not math.isfinite(score):
                    raise ValueError(f'{domain}/{row["topic"]}/{doc_id}: 原分数非有限')
                raw_score[i, j] = score
                reuse_rows[i][j] = original_label
                if dedupe_key in key_scores:
                    if abs(float(key_scores[dedupe_key]) - score) > 1e-4:
                        key_conflicts += 1
                else:
                    key_scores[dedupe_key] = score
            elif dedupe_key in key_scores:
                raw_score[i, j] = float(key_scores[dedupe_key])
                reuse_rows[i][j] = REUSE_DEDUPE
            else:
                pending_pairs.append((i, j, dedupe_key))
                if dedupe_key not in global_unique:
                    global_unique[dedupe_key] = {
                        'prompt': prompt,
                        'owner': (domain, i, j),
                        'targets': [],
                        'fold': fold_i,
                        'domain': domain,
                    }
                else:
                    entry_fold = global_unique[dedupe_key].get('fold')
                    if kind == 'lora' and entry_fold != fold_i:
                        raise RuntimeError(
                            f'{domain}/{row["topic"]}: 去重键跨折冲突 {entry_fold}!={fold_i}')
                global_unique[dedupe_key]['targets'].append((domain, i, j))

    if truncated_pairs:
        raise TruncationProtocolError(
            f'{domain}/{variant}: 存在 {truncated_pairs} 对提示触发截断 '
            f'(history={trunc_counts["history"]}, passage={trunc_counts["passage"]}, '
            f'query={trunc_counts["query"]}); 固定协议禁止截断',
            counts=trunc_counts, examples=trunc_examples)

    input_sha_arr = np.asarray(input_sha_rows, dtype=str)
    signatures_arr = np.asarray(signatures_rows, dtype=str)
    reuse_arr = np.asarray(reuse_rows, dtype=str)
    text_sha_arr = np.asarray(text_sha_rows, dtype=str)
    if input_sha_arr.shape != (k, BASE_DEPTH) or (input_sha_arr == '').any():
        raise RuntimeError(f'{domain}/{variant}: input_sha 未完整填充')
    if signatures_arr.shape != (k, BASE_DEPTH) or (signatures_arr == '').any():
        raise RuntimeError(f'{domain}/{variant}: signatures 未完整填充')
    if (text_sha_arr == '').any():
        raise RuntimeError(f'{domain}/{variant}: text_sha 未完整填充')
    if int(prompt_tokens.min()) <= 0:
        raise RuntimeError(f'{domain}/{variant}: prompt_tokens 未填充')
    input_row_sha = np.asarray(
        [fingerprint(input_sha_rows[i]) for i in range(k)], dtype=str)
    history_sha_arr = np.asarray(history_sha, dtype=str)
    if (history_sha_arr == '').any():
        raise RuntimeError(f'{domain}/{variant}: history_sha 未填充')
    return {
        'kind': kind, 'variant': variant, 'domain': domain,
        'rows': int(k), 'topics': topics,
        'doc_ids': doc_ids, 'base_index': base_index,
        'chunks': chunks, 'folds': folds,
        'raw_score': raw_score,
        'input_sha': input_sha_arr,
        'input_row_sha': input_row_sha,
        'signatures': signatures_arr,
        'reuse_source': reuse_arr,
        'trunc_flags': trunc_flags,
        'prompt_tokens': prompt_tokens,
        'untruncated_tokens': untruncated_tokens,
        'text_sha': text_sha_arr,
        'history_sha': history_sha_arr,
        'reliable_flags': reliable_flags,
        'fallback_flags': fallback_flags,
        'pending_pairs': pending_pairs,
        'parse': parse_stats,
        'label_info': label_info,
        'truncation_counts': {'history': 0, 'passage': 0, 'query': 0},
        'text_sha_source_sha': fingerprint(text_shas_base.tolist()),
        'key_conflicts': int(key_conflicts),
        'started_at': float(started_at),
        'resume_invalidated_reason': None,
    }


# --------------------------------------------------------------------------- 前向

def _run_plain_forward(cfg: Mapping[str, Any], device: str,
                       to_forward: Mapping[str, Mapping[str, Any]],
                       max_tokens: int) -> dict:
    if not to_forward:
        return {'score_map': {}, 'peak_gpu_gb': 0.0, 'oom_events': [],
                'batch_fallback': False, 'batch_sizes_used': [],
                'label_info': None, 'scorer_used': False}
    scorer = _load_plain_scorer(cfg, device, max_tokens)
    ordered = sorted(to_forward.items(),
                     key=lambda item: (len(item[1]['prompt']['input_ids']), item[0]))
    prompts = [entry['prompt'] for _, entry in ordered]
    result = scorer.score_prompts(prompts)
    if isinstance(result, tuple) and len(result) == 2:
        values_raw, label_info = result
    else:
        values_raw, label_info = result, {}
    values = _to_float_list(values_raw)
    if len(values) != len(prompts):
        raise RuntimeError(f'LightOn 打分返回数量 {len(values)} != {len(prompts)}')
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError('LightOn 打分返回非有限值')
    score_map = {str(key): float(value)
                 for (key, _), value in zip(ordered, values)}
    peak = 0.0
    if hasattr(scorer, 'peak_gpu_gb'):
        try:
            peak = float(scorer.peak_gpu_gb())
        except Exception:
            peak = 0.0
    return {
        'score_map': score_map,
        'peak_gpu_gb': peak,
        'oom_events': list(getattr(scorer, 'oom_events', []) or []),
        'batch_fallback': bool(getattr(scorer, 'batch_fallback', False)),
        'batch_sizes_used': [],
        'label_info': label_info if isinstance(label_info, Mapping) else None,
        'scorer_used': True,
    }


def _run_lora_forward(cfg: Mapping[str, Any], device: str, tokenizer,
                      to_forward: Mapping[str, Mapping[str, Any]],
                      adapter_infos: Mapping[int, Mapping[str, Any]],
                      initial_batch: int) -> dict:
    if not to_forward:
        return {'score_map': {}, 'peak_gpu_gb': 0.0, 'peak_by_fold': {},
                'oom_events': [], 'batch_fallback': False,
                'batch_sizes_used': [], 'model_loads': []}
    groups: dict[int, list[tuple[str, Mapping[str, Any]]]] = {}
    for key, entry in to_forward.items():
        fold = int(entry['fold'])
        if fold not in adapter_infos:
            raise ValueError(f'待打分键 {key} 指向未知 fold={fold}')
        if key in {k for k, _ in groups.get(fold, [])}:
            raise RuntimeError(f'重复的待打分键: {key}')
        groups.setdefault(fold, []).append((str(key), entry))
    torch_mod = getattr(TA, 'torch', None)
    score_map: dict[str, float] = {}
    peak_by_fold: dict[int, float] = {}
    oom_events: list[dict] = []
    batch_fallback = False
    batch_sizes_used: set[int] = set()
    model_loads: list[dict] = []
    peak_gpu = 0.0
    try:
        for fold in sorted(groups):
            info = adapter_infos[fold]
            target_dir = Path(info['dir'])
            if target_dir.name != f'fold{fold}' or 'full' in target_dir.parts[-2:]:
                raise ValueError(f'禁止加载非本折/全量适配器: {target_dir}')
            loaded = _load_lora_model(cfg, target_dir, info['meta'], tokenizer, device)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                tok_out, model = loaded
            else:
                tok_out, model = tokenizer, loaded
            scoring_tokenizer = tok_out if tok_out is not None else tokenizer
            model_loads.append({'fold': int(fold), 'dir': str(target_dir),
                                'adapter_sha256': str(info['sha256'])})
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.reset_peak_memory_stats()
            if hasattr(model, 'eval'):
                model.eval()
            items = sorted(groups[fold],
                           key=lambda item: (len(item[1]['prompt']['input_ids']), item[0]))
            current_batch = max(1, int(initial_batch))
            pos = 0
            no_grad = (torch_mod.no_grad() if torch_mod is not None
                       else contextlib.nullcontext())
            peak_fold = 0.0
            try:
                with no_grad:
                    while pos < len(items):
                        chunk = items[pos:pos + current_batch]
                        chunk_prompts = [entry['prompt'] for _, entry in chunk]
                        try:
                            values_raw = _score_lora_prompts(
                                model, scoring_tokenizer, chunk_prompts, device)
                        except Exception as error:
                            if not TA._is_oom(error):
                                raise
                            if torch_mod is not None and torch_mod.cuda.is_available():
                                torch_mod.cuda.empty_cache()
                            gc.collect()
                            if current_batch == 1:
                                raise
                            oom_events.append({
                                'fold': int(fold), 'batch': int(current_batch),
                                'prompts': len(chunk),
                                'action': 'halve', 'error': str(error)[:200]})
                            current_batch = max(1, current_batch // 2)
                            batch_fallback = True
                            continue
                        values = _to_float_list(values_raw)
                        if len(values) != len(chunk):
                            raise RuntimeError(
                                f'fold{fold}: 适配器打分返回数量 {len(values)} != {len(chunk)}')
                        if not all(math.isfinite(v) for v in values):
                            raise RuntimeError(f'fold{fold}: 适配器打分返回非有限值')
                        batch_sizes_used.add(len(chunk))
                        for (key, _), value in zip(chunk, values):
                            score_map[key] = float(value)
                        pos += len(chunk)
                if torch_mod is not None and torch_mod.cuda.is_available():
                    peak_fold = float(torch_mod.cuda.max_memory_allocated()) / 1e9
            finally:
                try:
                    del model
                except Exception:
                    pass
                gc.collect()
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            peak_by_fold[int(fold)] = peak_fold
            peak_gpu = max(peak_gpu, peak_fold)
    finally:
        gc.collect()
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    return {
        'score_map': score_map,
        'peak_gpu_gb': peak_gpu,
        'peak_by_fold': peak_by_fold,
        'oom_events': oom_events,
        'batch_fallback': bool(batch_fallback),
        'batch_sizes_used': sorted(batch_sizes_used),
        'model_loads': model_loads,
    }


# --------------------------------------------------------------------------- 收尾写出

def _finalize_and_write_domain(*, state: Mapping[str, Any], expected: Mapping[str, Any],
                               score_map: Mapping[str, float],
                               owner_map: Mapping[str, tuple[str, int, int]],
                               peak_gpu_gb: float, runtime: Mapping[str, Any],
                               kind: str, variant: str, domain: str,
                               root: Path, origin_label: str,
                               model_info: Mapping[str, Any],
                               model_payload: Mapping[str, Any],
                               model_identity_sha: str, base_model_sha: str,
                               prompt_sha: str, max_tokens: int,
                               n_full: int, partial: bool,
                               original_t_sha256: str,
                               adapter_infos: Mapping[int, Mapping[str, Any]] | None
                               ) -> dict:
    k = int(state['rows'])
    pairs = k * BASE_DEPTH
    if (not partial) and k != int(n_full):
        raise RuntimeError(
            f'{domain}/{variant}: 全量覆盖校验失败 rows={k} != baseline={n_full}')
    raw = np.asarray(state['raw_score'], dtype=np.float32)
    reuse = np.asarray(state['reuse_source'], dtype=str).copy()
    for (i, j, key) in state['pending_pairs']:
        if reuse[i, j] != '':
            continue
        if key not in score_map:
            raise RuntimeError(
                f'{domain}/{variant}: 待打分键 {key} 缺少模型分数')
        raw[i, j] = float(score_map[key])
        owner = owner_map.get(key)
        if owner == (domain, i, j):
            reuse[i, j] = REUSE_COMPUTED
        else:
            reuse[i, j] = REUSE_DEDUPE
    if raw.shape != (k, BASE_DEPTH) or not np.isfinite(raw).all():
        raise RuntimeError(f'{domain}/{variant}: raw_score 形状或有限性错误')
    allowed = {origin_label, REUSE_DEDUPE, REUSE_COMPUTED}
    flat_src = [str(x) for x in reuse.reshape(-1).tolist()]
    if any(x not in allowed for x in flat_src):
        missing_count = sum(1 for x in flat_src if x not in allowed)
        raise RuntimeError(f'{domain}/{variant}: reuse_source 存在 {missing_count} 个未填充值')
    trunc = np.asarray(state['trunc_flags'])
    if int(np.count_nonzero(trunc)) != 0:
        raise RuntimeError(f'{domain}/{variant}: trunc_flags 非零')
    pt = np.asarray(state['prompt_tokens'])
    ut = np.asarray(state['untruncated_tokens'])
    if int(pt.min()) <= 0 or int(ut.max()) > int(max_tokens):
        raise RuntimeError(f'{domain}/{variant}: token 计数非法')
    orig_count = flat_src.count(origin_label)
    dedupe_count = flat_src.count(REUSE_DEDUPE)
    computed_count = flat_src.count(REUSE_COMPUTED)
    if orig_count + dedupe_count + computed_count != pairs:
        raise RuntimeError(f'{domain}/{variant}: reuse_source 计数不守恒')
    input_sha = state['input_sha']
    if kind == 'lora':
        folds_for_hash = np.asarray(state['folds'], dtype=np.int64)
        unique_input = len({
            (int(folds_for_hash[i]), str(input_sha[i, j]))
            for i in range(k) for j in range(BASE_DEPTH)
        })
    else:
        unique_input = len(set(str(x) for x in input_sha.reshape(-1).tolist()))
    parse = dict(state['parse'])
    unreliable = int(parse.get('unreliable_rows', 0))
    fallback = int(parse.get('fallback_rows', 0))
    with_hist = int(parse.get('with_history_rows', 0))
    parse.update({
        'fallback_policy': FALLBACK_POLICY,
        'unreliable_rate_all': (unreliable / float(k)) if k else 0.0,
        'fallback_rate_all': (fallback / float(k)) if k else 0.0,
        'fallback_rate_with_history': ((fallback / float(with_hist))
                                       if with_hist else 0.0),
    })
    fold_audit = None
    if kind == 'lora':
        infos = adapter_infos or {}
        fold_audit = {
            'folds': sorted(int(f) for f in infos),
            'full_adapter_used': False,
            'leakage_free': True,
            'checked': ('每行只使用其基线折 fold 对应的 fold{f} 适配器打分；'
                        'B_f 外折行合并回基线顺序，未加载 full 适配器'),
        }
        folds = np.asarray(state['folds'], dtype=np.int64)
        per_fold = {}
        for f in sorted(int(x) for x in infos):
            mask_rows = folds == f
            rows_f = int(mask_rows.sum())
            pairs_f = rows_f * BASE_DEPTH
            sub_src = [str(x) for x in reuse[mask_rows].reshape(-1).tolist()]
            rec_f = sub_src.count(origin_label)
            ded_f = sub_src.count(REUSE_DEDUPE)
            com_f = sub_src.count(REUSE_COMPUTED)
            computed_topics = [
                str(state['topics'][i]) for i in range(k)
                if bool(mask_rows[i]) and any(str(x) == REUSE_COMPUTED
                                              for x in reuse[i].tolist())
            ]
            fold_topics = [str(state['topics'][i]) for i in range(k) if bool(mask_rows[i])]
            info = infos[f]
            per_fold[str(f)] = {
                'rows': rows_f,
                'pairs': pairs_f,
                'reused': rec_f,
                'dedupe_hits': ded_f,
                'computed': com_f,
                'adapter_dir': str(info['dir']),
                'adapter_sha256': str(info['sha256']),
                'fold_rows_topics_sha': fingerprint(sorted(fold_topics)),
                'computed_rows_topics_sha': fingerprint(sorted(computed_topics)),
            }
            if rec_f + ded_f + com_f != pairs_f:
                fold_audit['leakage_free'] = False
        fold_audit['per_fold'] = per_fold
        if not fold_audit['leakage_free']:
            raise RuntimeError(f'{domain}/{variant}: fold 审计计数不守恒')
    seconds = time.perf_counter() - float(state.get('started_at', time.perf_counter()))
    counts = {
        'rows': int(k),
        'pairs': int(pairs),
        'computed': int(computed_count),
        'reused': int(orig_count),
        'dedupe_hits': int(dedupe_count),
        'cache_hits': int(orig_count + dedupe_count),
        'unique_input_shas': int(unique_input),
        'prompt_tokens': int(pt.sum()),
        'untruncated_tokens': int(ut.sum()),
        'tokens': int(pt.sum()),
        'truncated_pairs': 0,
        'seconds': float(seconds),
        'peak_gpu_gb': float(peak_gpu_gb),
    }
    reuse_counts = {
        origin_label: int(orig_count),
        REUSE_DEDUPE: int(dedupe_count),
        REUSE_COMPUTED: int(computed_count),
    }
    dedupe_info = {
        'key_fields': ['model_identity_sha256', 'template', 'prompt_sha',
                       'max_input_tokens', 'prompt_input_sha', 'passage_sha'],
        'pairs': int(pairs),
        'unique_input_shas': int(unique_input),
        'duplicate_pairs': int(pairs - unique_input),
        'meta_dedupe_hits': int(dedupe_count),
        'key_score_conflicts': int(state.get('key_conflicts', 0)),
    }
    npz_path, meta_path = _history_score_paths(root, kind, variant, domain)
    text_sha = np.asarray(state['text_sha'], dtype=str)
    arrays = {
        'topics': np.asarray(state['topics'], dtype=str),
        'raw_score': raw.astype(np.float32),
        'input_sha': np.asarray(input_sha, dtype=str),
        'input_row_sha': np.asarray(state['input_row_sha'], dtype=str),
        'signatures': np.asarray(state['signatures'], dtype=str),
        'reuse_source': np.asarray(reuse, dtype=str),
        'trunc_flags': trunc.astype(np.uint8),
        'prompt_tokens': pt.astype(np.int32),
        'untruncated_tokens': ut.astype(np.int32),
        'doc_ids': np.asarray(state['doc_ids'], dtype=str),
        'base_index': np.asarray(state['base_index'], dtype=np.int32),
        'chunk': np.asarray(state['chunks'], dtype=np.int32),
        'text_sha': text_sha,
        'history_sha': np.asarray(state['history_sha'], dtype=str),
        'reliable_flags': np.asarray(state['reliable_flags'], dtype=np.uint8),
        'fallback_flags': np.asarray(state['fallback_flags'], dtype=np.uint8),
    }
    if kind == 'lora':
        arrays['fold'] = np.asarray(state['folds'], dtype=np.int32)
    atomic_npz(npz_path, **arrays)
    npz_sha = sha256_file(npz_path)
    meta = dict(expected['meta'])
    meta.update({
        'schema': SCHEMA_SCORE_META,
        'complete': True,
        'written_at_utc': _utc_now(),
        'counts': counts,
        'reuse_counts': reuse_counts,
        'parse': parse,
        'dedupe': dedupe_info,
        'truncation_counts': {'history': 0, 'passage': 0, 'query': 0},
        'fallback_policy': FALLBACK_POLICY,
        'runtime': dict(runtime),
        'label_info': state.get('label_info'),
        'coverage': {
            'rows_expected': int(n_full),
            'rows_written': int(k),
            'pairs_expected': int(n_full * BASE_DEPTH),
            'pairs_written': int(pairs),
            'partial': bool(partial),
            'full_coverage': bool(k == n_full),
        },
        'resume_invalidated_reason': state.get('resume_invalidated_reason'),
        'computed': int(computed_count),
        'reused': int(orig_count),
        'cache_hits': int(orig_count + dedupe_count),
        'pairs': int(pairs),
        'tokens': int(pt.sum()),
        'seconds': float(seconds),
        'peak_gpu_gb': float(peak_gpu_gb),
        'model_identity': _jsonable(model_payload),
        'model_identity_sha': str(model_identity_sha),
        'base_model_identity_sha': str(base_model_sha),
        'model': _jsonable(model_payload),
        'full_adapter_used': (False if kind == 'lora' else None),
        'fold_audit': fold_audit,
        'npz_sha256': npz_sha,
    })
    if kind == 'lora':
        meta['original_t_sha256'] = str(original_t_sha256 or '')
        meta['adapter_sha256_by_fold'] = dict(expected['meta']['adapter_sha256_by_fold'])
    meta['hashes'] = {
        'baseline_hash': expected['meta']['baseline_hash'],
        'topics_sha': expected['meta']['topics_sha'],
        'doc_ids_sha': expected['meta']['doc_ids_sha'],
        'base_index_sha': expected['meta']['base_index_sha'],
        'text_sha_source_sha': expected['meta']['text_sha_source_sha'],
        'text_sha_actual_sha': fingerprint(text_sha.tolist()),
        'config_sha': expected['meta']['config_sha'],
        'config_raw_sha256': expected['meta']['config_raw_sha256'],
        'code_sha': expected['meta']['code_sha'],
        'module_sha256': expected['meta']['module_sha256'],
        'prompt_sha': str(prompt_sha),
        'p_source_sha256': expected['meta']['p_source_sha256'],
        'original_t_sha256': expected['meta']['original_t_sha256'],
        'npz_sha256': npz_sha,
    }
    meta['config'] = {
        'canonical_sha256': expected['meta']['config_sha'],
        'raw_sha256': expected['meta']['config_raw_sha256'],
        'path': str(expected['meta'].get('config_path', '') or ''),
        'protocol': {
            'template': TEMPLATE,
            'prompt_version': r3p.PROMPT_VERSION,
            'prompt_sha': str(prompt_sha),
            'max_input_tokens': int(max_tokens),
            'thinking': THINKING,
        },
    }
    meta['code_sha'] = expected['meta']['code_sha']
    meta['module_sha256'] = expected['meta']['module_sha256']
    atomic_json(meta_path, _jsonable(meta))
    return {
        'kind': kind, 'variant': variant, 'domain': domain,
        'status': 'written', 'resumed': False,
        'npz': str(npz_path), 'meta': str(meta_path),
        'rows': int(k), 'pairs': int(pairs),
        'counts': counts, 'reuse_counts': reuse_counts,
        'seconds': float(seconds),
        'peak_gpu_gb': float(peak_gpu_gb),
        'partial': bool(partial),
        'baseline_hash': expected['meta']['baseline_hash'],
        'topics_sha': expected['meta']['topics_sha'],
        'parse': parse,
        'dedupe': dedupe_info,
        'fold_audit': fold_audit,
        'resume_reason': None,
        'resume_invalidated_reason': state.get('resume_invalidated_reason'),
        'npz_sha256': npz_sha,
    }


# --------------------------------------------------------------------------- 主入口

def _parse_variants(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        tokens = value.replace(',', ' ').split()
    elif value is None:
        tokens = ['none', 'last']
    else:
        tokens = []
        for item in value:
            tokens.extend(str(item).replace(',', ' ').split())
    out: list[str] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token == FULL_VARIANT:
            raise ValueError('full 变体直接复用原 p/t，不得重算；仅支持 none/last')
        if token not in VARIANTS:
            raise ValueError(f'未知历史变体: {token!r}; 可选 {VARIANTS}')
        if token not in out:
            out.append(token)
    if not out:
        raise ValueError('variants 不能为空')
    return tuple(out)


def _score_history_variants(kind: str, cfg: Mapping[str, Any],
                            source_root: Path | str | None, root: Path | str,
                            *, domains: Sequence[str] | None,
                            variants: Any, device: str, resume: bool,
                            max_rows_per_domain: int | None) -> dict:
    if kind not in ('plain', 'lora'):
        raise ValueError(f'未知历史打分类型: {kind!r}')
    enforce_offline_env()
    variant_list = _parse_variants(variants)
    root = Path(root).expanduser()
    if max_rows_per_domain is not None:
        if isinstance(max_rows_per_domain, bool) or not isinstance(max_rows_per_domain, int) \
                or max_rows_per_domain < 1:
            raise ValueError(f'max_rows_per_domain 必须为正整数或 None: {max_rows_per_domain!r}')
    S, R = _resolve_roots(cfg, source_root)
    _guard_root_outside_sources(root, S, R)
    domain_list = list(domains) if domains is not None else list(cfg.get('domains') or [])
    if not domain_list:
        raise ValueError('domains 不能为空')
    if len(set(domain_list)) != len(domain_list):
        raise ValueError('domains 存在重复')
    model_info = _model_identity(cfg)
    base_model_sha = _model_identity_digest(model_info)
    prompt_sha = r3p.prompt_sha(TEMPLATE)
    max_tokens = MAX_INPUT_TOKENS
    adapter_infos = None
    lora_descriptor = None
    acfg = None
    initial_batch = 8
    if kind == 'lora':
        adapter_infos = _collect_adapter_infos(R, cfg)
        lora_descriptor = _lora_model_descriptor(model_info, adapter_infos)
        model_identity_sha = _model_identity_digest(lora_descriptor)
        acfg = TA.adapter_config(cfg)
        if str(acfg.get('template')) != TEMPLATE or int(acfg.get('max_input_tokens')) != max_tokens:
            raise ValueError('适配器协议模板/上限与 native 4096 不一致')
        initial_batch = max(1, int(acfg.get('score_batch_size', 8)))
    else:
        model_identity_sha = base_model_sha

    baselines: dict[str, dict] = {}
    orig_t_info: dict[str, dict] = {}
    for domain in domain_list:
        base = _load_domain_baseline(cfg, S, domain)
        n = len(base['topics'])
        if n <= 0:
            raise ValueError(f'{domain}: 基线为空')
        if kind == 'lora' and int(np.asarray(base['fold']).min()) < 0:
            raise ValueError(f'{domain}: baseline fold 非法')
        baselines[domain] = base
        if kind == 'lora':
            info = _load_original_t(R, cfg, domain, base)
            t_arr = np.asarray(info['t'], dtype=np.float32)
            if t_arr.shape != (n, BASE_DEPTH) or not np.isfinite(t_arr).all():
                raise ValueError(f'{domain}: 原 t 形状/有限性错误 {t_arr.shape}')
            orig_t_info[domain] = {**info, 't': t_arr}

    origin_label = REUSE_PLAIN if kind == 'plain' else REUSE_LORA
    resolvers: dict[str, Any] = {}
    tokenizer = None
    output = {
        'kind': kind,
        'root': str(root),
        'source_root_S': str(S),
        'source_root_R': str(R) if kind == 'lora' else None,
        'domains': domain_list,
        'variants': list(variant_list),
        'model_identity': model_info,
        'base_model_identity_sha': base_model_sha,
        'model_identity_sha': model_identity_sha,
        'results': {v: {} for v in variant_list},
        'totals': {},
    }

    for variant in variant_list:
        variant_start = time.perf_counter()
        global_unique: dict[str, dict] = {}
        key_scores: dict[str, float] = {}
        prepared: dict[str, dict] = {}
        summaries: dict[str, dict] = {}
        for domain in domain_list:
            baseline = baselines[domain]
            n_full = len(baseline['topics'])
            k = n_full if max_rows_per_domain is None else min(n_full, int(max_rows_per_domain))
            if k <= 0:
                raise ValueError(f'{domain}: 有效行数为 0')
            partial = bool(k < n_full)
            original_scores = (baseline['p'] if kind == 'plain'
                               else orig_t_info[domain]['t'])
            baseline_extra = {'p_source_sha256': str(baseline.get('p_source_sha256') or '')}
            expected = _expected_for_domain(
                kind=kind, variant=variant, domain=domain, baseline=baseline, k=k,
                partial=partial, max_rows_per_domain=max_rows_per_domain, cfg=cfg,
                model_info=model_info, model_identity_sha=model_identity_sha,
                prompt_sha=prompt_sha, max_tokens=max_tokens,
                adapter_infos=adapter_infos,
                original_t_sha256=(orig_t_info[domain]['sha256']
                                   if kind == 'lora' else ''),
                baseline_extra=baseline_extra)
            expected['meta']['config_path'] = str(
                cfg.get('_config_path') or cfg.get('config_path') or '')
            npz_path, meta_path = _history_score_paths(root, kind, variant, domain)
            invalidated_reason = None
            if resume:
                valid, reason, stored_meta = _validate_existing_score(
                    npz_path, meta_path, expected, kind, variant, origin_label,
                    adapter_infos)
                if valid and stored_meta is not None:
                    summaries[domain] = _resumed_summary(
                        kind, variant, domain, npz_path, meta_path, stored_meta)
                    continue
                invalidated_reason = reason
            else:
                invalidated_reason = 'resume_disabled'
            _unlink_quiet([npz_path, meta_path])
            if tokenizer is None:
                tokenizer = (_load_lora_tokenizer(cfg) if kind == 'lora'
                             else _load_plain_tokenizer(cfg))
            if domain not in resolvers:
                resolvers[domain] = _load_domain_resolver(S, domain, cfg)
            state = _prepare_domain_state(
                kind=kind, variant=variant, domain=domain, baseline=baseline,
                k=k, original_scores=original_scores, model_info=model_info,
                base_model_identity_sha=base_model_sha,
                model_identity_sha=model_identity_sha, prompt_sha=prompt_sha,
                max_tokens=max_tokens, tokenizer=tokenizer,
                resolver=resolvers[domain], adapter_infos=adapter_infos,
                global_unique=global_unique, key_scores=key_scores)
            state['resume_invalidated_reason'] = invalidated_reason
            prepared[domain] = state

        if prepared:
            if kind == 'lora':
                for key, entry in global_unique.items():
                    fold_key = entry.get('fold')
                    for (td, ti, tj) in entry['targets']:
                        tstate = prepared.get(td)
                        if tstate is None:
                            raise RuntimeError(
                                f'折泄漏审计失败: 目标域 {td} 不在本次准备集合')
                        if int(tstate['folds'][ti]) != int(fold_key):
                            raise RuntimeError(
                                f'折泄漏审计失败: key fold={fold_key} 目标 {td}/{ti} '
                                f'fold={int(tstate["folds"][ti])}')
            # 1) 由直接复用原分登记的键先服务其重复提示
            for key in list(global_unique.keys()):
                if key not in key_scores:
                    continue
                value = float(key_scores[key])
                entry = global_unique[key]
                for (td, ti, tj) in entry['targets']:
                    tstate = prepared.get(td)
                    if tstate is None:
                        continue
                    if kind == 'lora' and \
                            int(tstate['folds'][ti]) != int(entry['fold']):
                        raise RuntimeError('折泄漏审计失败: 复用键跨折')
                    if str(tstate['reuse_source'][ti, tj]) != '':
                        raise RuntimeError('内部错误：重复键目标已被填充')
                    tstate['raw_score'][ti, tj] = value
                    tstate['reuse_source'][ti, tj] = REUSE_DEDUPE
                del global_unique[key]
            owner_map = {key: entry['owner'] for key, entry in global_unique.items()}
            to_forward = global_unique
            if kind == 'plain':
                fwd = _run_plain_forward(cfg, device, to_forward, max_tokens)
                peak_by_fold = {}
            else:
                fwd = _run_lora_forward(
                    cfg, device, tokenizer, to_forward, adapter_infos or {},
                    initial_batch)
                peak_by_fold = dict(fwd.get('peak_by_fold') or {})
            score_map = fwd['score_map']
            if len(score_map) != len(to_forward):
                raise RuntimeError(
                    f'{variant}: 前向返回 {len(score_map)} 个键 != {len(to_forward)}')
            gpu_snap = _gpu_snapshot()
            for domain, state in prepared.items():
                if kind == 'plain':
                    dom_peak = (float(fwd['peak_gpu_gb'])
                                if any(owner[0] == domain
                                       for owner in owner_map.values()) else 0.0)
                else:
                    folds_owned = {int(entry['fold']) for entry in to_forward.values()
                                   if entry['owner'][0] == domain}
                    dom_peak = max([float(peak_by_fold.get(f, 0.0))
                                    for f in folds_owned] or [0.0])
                runtime = {
                    'device': str(device),
                    'oom_events': list(fwd.get('oom_events') or []),
                    'batch_fallback': bool(fwd.get('batch_fallback', False)),
                    'batch_sizes_used': list(fwd.get('batch_sizes_used') or []),
                    'model_loads': list(fwd.get('model_loads') or []),
                    'gpu': gpu_snap,
                    'peak_scope': ('variant_shared_forward' if kind == 'plain'
                                   else 'fold_shared_forward'),
                }
                model_payload = model_info if kind == 'plain' else lora_descriptor
                baseline = baselines[domain]
                n_full = len(baseline['topics'])
                expected = _expected_for_domain(
                    kind=kind, variant=variant, domain=domain, baseline=baseline,
                    k=int(state['rows']),
                    partial=bool(int(state['rows']) < n_full),
                    max_rows_per_domain=max_rows_per_domain, cfg=cfg,
                    model_info=model_info, model_identity_sha=model_identity_sha,
                    prompt_sha=prompt_sha, max_tokens=max_tokens,
                    adapter_infos=adapter_infos,
                    original_t_sha256=(orig_t_info[domain]['sha256']
                                       if kind == 'lora' else ''),
                    baseline_extra={'p_source_sha256': str(baseline.get('p_source_sha256') or '')})
                expected['meta']['config_path'] = str(
                    cfg.get('_config_path') or cfg.get('config_path') or '')
                summaries[domain] = _finalize_and_write_domain(
                    state=state, expected=expected, score_map=score_map,
                    owner_map=owner_map, peak_gpu_gb=dom_peak, runtime=runtime,
                    kind=kind, variant=variant, domain=domain, root=root,
                    origin_label=origin_label, model_info=model_info,
                    model_payload=model_payload,
                    model_identity_sha=model_identity_sha,
                    base_model_sha=base_model_sha, prompt_sha=prompt_sha,
                    max_tokens=max_tokens, n_full=n_full,
                    partial=bool(int(state['rows']) < n_full),
                    original_t_sha256=(orig_t_info[domain]['sha256']
                                       if kind == 'lora' else ''),
                    adapter_infos=adapter_infos)
        output['results'][variant] = summaries
        totals = {
            'domains': len(summaries),
            'written': sum(1 for s in summaries.values() if s['status'] == 'written'),
            'resumed': sum(1 for s in summaries.values() if s['status'] == 'resumed'),
            'rows': sum(int(s.get('rows', 0)) for s in summaries.values()),
            'pairs': sum(int(s.get('pairs', 0)) for s in summaries.values()),
        }
        for key in ('computed', 'reused', 'dedupe_hits', 'cache_hits',
                    'prompt_tokens', 'untruncated_tokens', 'truncated_pairs'):
            totals[key] = sum(int((s.get('counts') or {}).get(key, 0))
                              for s in summaries.values())
        totals['seconds'] = float(time.perf_counter() - variant_start)
        totals['peak_gpu_gb'] = max(
            [float(s.get('peak_gpu_gb', 0.0)) for s in summaries.values()] or [0.0])
        output['totals'][variant] = totals
    output['seconds'] = float(sum(float(v.get('seconds', 0.0))
                                  for v in output['totals'].values()))
    return output


def score_plain_history(cfg: Mapping[str, Any], source_root: Path | str | None,
                        root: Path | str, *, domains: Sequence[str] | None = None,
                        variants: Any = VARIANTS, device: str = 'cuda',
                        resume: bool = True,
                        max_rows_per_domain: int | None = None) -> dict:
    """H 组冻结 LightOn 历史变体（none/last）的纯前向原始分。"""
    return _score_history_variants(
        'plain', cfg, source_root, root, domains=domains, variants=variants,
        device=device, resume=resume, max_rows_per_domain=max_rows_per_domain)


def score_lora_history(cfg: Mapping[str, Any], source_root: Path | str | None,
                       root: Path | str, *, domains: Sequence[str] | None = None,
                       variants: Any = VARIANTS, device: str = 'cuda',
                       resume: bool = True,
                       max_rows_per_domain: int | None = None) -> dict:
    """H 组折外 LoRA 历史变体（none/last）的原始分，按行 fold 分折打分。"""
    return _score_history_variants(
        'lora', cfg, source_root, root, domains=domains, variants=variants,
        device=device, resume=resume, max_rows_per_domain=max_rows_per_domain)


# --------------------------------------------------------------------------- 不变量审计

def _load_cache_if_exists(root: Path, kind: str, variant: str, domain: str
                          ) -> tuple[dict | None, dict | None, str | None]:
    npz_path, meta_path = _history_score_paths(root, kind, variant, domain)
    if not npz_path.is_file() and not meta_path.is_file():
        return None, None, 'missing'
    if not npz_path.is_file() or not meta_path.is_file():
        return None, None, 'missing_one_file'
    try:
        meta = read_json(meta_path)
        with np.load(npz_path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        return arrays, meta, None
    except Exception as error:
        return None, None, f'load_error:{type(error).__name__}'


def _input_hash_dedupe_stats(arrays: Mapping[str, np.ndarray],
                             fold_arr: np.ndarray | None = None,
                             tol: float = 1e-4) -> dict:
    sha = np.asarray(arrays['input_sha'])
    raw = np.asarray(arrays['raw_score'], dtype=np.float64)
    if sha.ndim != 2 or sha.shape != raw.shape:
        raise ValueError(f'input_sha/raw_score 形状不一致: {sha.shape} vs {raw.shape}')
    n, width = sha.shape
    groups: dict[tuple[int, str], list[float]] = {}
    for i in range(n):
        f = int(fold_arr[i]) if fold_arr is not None else 0
        shas = sha[i].tolist()
        vals = raw[i].tolist()
        for j in range(width):
            key = (f, str(shas[j]))
            groups.setdefault(key, []).append(float(vals[j]))
    duplicate_groups = {k: v for k, v in groups.items() if len(v) > 1}
    duplicate_pairs = sum(len(v) - 1 for v in duplicate_groups.values())
    max_diff = max((max(v) - min(v) for v in duplicate_groups.values()), default=0.0)
    row_hashes = arrays.get('input_row_sha')
    row_unique = (len(set(str(x) for x in np.asarray(row_hashes).tolist()))
                  if row_hashes is not None else None)
    return {
        'pairs': int(n * width),
        'unique_input_shas': int(len(groups)),
        'duplicate_pairs': int(duplicate_pairs),
        'duplicate_groups': int(len(duplicate_groups)),
        'max_abs_score_diff_among_duplicates': float(max_diff),
        'tolerance': float(tol),
        'duplicates_consistent': bool(max_diff <= tol),
        'unique_input_row_shas': row_unique,
    }


def _issue(issues: list[dict], code: str, **detail: Any) -> None:
    issues.append({'code': str(code), **{k: _jsonable(v) for k, v in detail.items()}})


def audit_history_invariants(root: Path | str, cfg: Mapping[str, Any],
                             source_root: Path | str | None,
                             domains: Sequence[str] | None = None) -> dict:
    """独立核验 H 首轮/单轮/回退/去重/截断与折泄漏不变量并写 JSON。"""
    root = Path(root).expanduser()
    S, R = _resolve_roots(cfg, source_root)
    domain_list = list(domains) if domains is not None else list(cfg.get('domains') or [])
    if not domain_list:
        raise ValueError('domains 不能为空')
    if len(set(domain_list)) != len(domain_list):
        raise ValueError('domains 存在重复')

    model_info = None
    model_error = None
    try:
        model_info = _model_identity(cfg)
    except Exception as error:
        model_error = f'{type(error).__name__}: {error}'
    base_model_sha = _model_identity_digest(model_info) if model_info is not None else None
    adapter_infos = None
    adapter_error = None
    try:
        adapter_infos = _collect_adapter_infos(R, cfg)
    except Exception as error:
        adapter_error = f'{type(error).__name__}: {error}'
    lora_sha = ( _lora_model_identity_sha(model_info, adapter_infos)
                 if model_info is not None and adapter_infos is not None else None)

    issues: list[dict] = []
    missing: list[str] = []
    per_domain: dict[str, dict] = {}
    agg_parse_fail = 0
    agg_fallback = 0
    agg_with_history = 0
    agg_rows = 0
    agg_reasons: dict[str, int] = {}
    agg_trunc = 0
    agg_hash = {
        'pairs': 0, 'unique_input_shas': 0, 'duplicate_pairs': 0,
        'duplicate_groups': 0, 'max_abs_score_diff_among_duplicates': 0.0,
        'duplicates_consistent': True, 'unique_input_row_shas': 0,
    }
    first_checks: dict[str, dict[str, list[dict]]] = {
        'plain': {'none': [], 'last': []},
        'lora': {'none': [], 'last': []},
    }
    single_last_checks: dict[str, list[dict]] = {'plain': [], 'lora': []}
    all_single_bytes_equal = True
    all_single_info_count = 0
    parse_meta_checks: list[dict] = []

    for domain in domain_list:
        baseline = _load_domain_baseline(cfg, S, domain)
        topics = [str(t) for t in baseline['topics']]
        n = len(topics)
        rows = list(baseline['rows'])
        full_histories = [str(r.get('history', '') or '') for r in rows]
        norm_hist = [_normalize_history(h) for h in full_histories]
        base_doc_ids = np.asarray(baseline['doc_ids'], dtype=str)
        base_index = np.asarray(baseline['base_index'], dtype=np.int64)
        base_text_sha = np.asarray(baseline['text_shas'], dtype=str)
        base_folds = np.asarray(baseline['fold'], dtype=np.int64)
        orig_p = np.asarray(baseline['p'], dtype=np.float32)

        cache_map: dict[tuple[str, str], tuple[dict | None, dict | None, str | None]] = {}
        for kind in ('plain', 'lora'):
            for variant in VARIANTS:
                cache_map[(kind, variant)] = _load_cache_if_exists(
                    root, kind, variant, domain)
        need_t = any(cache_map[('lora', v)][0] is not None for v in VARIANTS)
        orig_t = None
        orig_t_error = None
        if need_t:
            try:
                orig_t = np.asarray(
                    _load_original_t(R, cfg, domain, baseline)['t'], dtype=np.float32)
                if orig_t.shape != (n, BASE_DEPTH) or not np.isfinite(orig_t).all():
                    raise ValueError(f't 形状/有限性错误: {orig_t.shape}')
            except Exception as error:
                orig_t_error = f'{type(error).__name__}: {error}'
                _issue(issues, 'original_t_unavailable', domain=domain,
                       detail=orig_t_error)

        first_idx = [i for i, h in enumerate(norm_hist) if h == '']
        depth0_idx = [i for i, r in enumerate(rows)
                      if int(r.get('depth', -1)) == 0]
        depth_mismatch = sorted(set(first_idx) ^ set(depth0_idx))
        indep_last = [_resolve_variant_for_row(h, 'last') for h in full_histories]
        parse_fail_indices = [i for i, x in enumerate(indep_last) if not x['reliable']]
        fallback_indices = [i for i, x in enumerate(indep_last)
                            if x['fallback_applied']]
        reasons: dict[str, int] = {}
        for i in parse_fail_indices:
            reason = str(indep_last[i].get('reason') or 'unreliable')
            reasons[reason] = reasons.get(reason, 0) + 1
            agg_reasons[reason] = agg_reasons.get(reason, 0) + 1
        single_info: list[dict] = []
        for i, h in enumerate(full_histories):
            if not h.strip():
                continue
            parsed = JH.parse_history_answers(h)
            if parsed.get('reliable') and len(parsed.get('pairs') or []) == 1:
                ext = extract_last_full_turn(h)
                bytes_equal = bool(
                    ext.get('reliable') and ext.get('history') is not None and
                    str(ext['history']).encode('utf-8') == h.encode('utf-8'))
                single_info.append({
                    'index': i, 'topic': str(rows[i]['topic']),
                    'bytes_equal': bytes_equal,
                    'extract_reliable': bool(ext.get('reliable')),
                    'reason': ext.get('reason'),
                })
        single_idx = [s['index'] for s in single_info]
        single_bad = [s for s in single_info if not s['bytes_equal']]
        if single_bad:
            all_single_bytes_equal = False
            _issue(issues, 'single_turn_bytes_mismatch', domain=domain,
                   count=len(single_bad), examples=single_bad[:5])
        all_single_info_count += len(single_info)
        with_history = sum(1 for h in norm_hist if h)

        domain_stats: dict[str, Any] = {
            'rows': int(n),
            'first_turn_empty_history_rows': len(first_idx),
            'depth0_rows': len(depth0_idx),
            'first_turn_depth_mismatch_count': len(depth_mismatch),
            'first_turn_depth_mismatch_examples': [str(rows[i]['topic'])
                                                   for i in depth_mismatch[:5]],
            'single_prior_turn_rows': len(single_info),
            'single_prior_turn_bytes_equal': bool(not single_bad),
            'single_prior_turn_mismatch_examples': single_bad[:5],
            'parse_failures': len(parse_fail_indices),
            'parse_failure_reasons': reasons,
            'fallback_rows': len(fallback_indices),
            'fallback_rate_all_rows': (len(fallback_indices) / float(n)) if n else 0.0,
            'fallback_rate_with_history': (
                len(fallback_indices) / float(with_history)) if with_history else 0.0,
            'with_history_rows': int(with_history),
            'variants': {'plain': {}, 'lora': {}},
            'first_turn_checks': {'plain': {'none': None, 'last': None},
                                  'lora': {'none': None, 'last': None}},
            'single_prior_turn_last_checks': {'plain': None, 'lora': None},
        }
        agg_parse_fail += len(parse_fail_indices)
        agg_fallback += len(fallback_indices)
        agg_with_history += with_history
        agg_rows += n

        for kind in ('plain', 'lora'):
            origin_label = REUSE_PLAIN if kind == 'plain' else REUSE_LORA
            orig_arr = None
            if kind == 'plain':
                orig_arr = orig_p
            elif orig_t is not None:
                orig_arr = orig_t
            for variant in VARIANTS:
                tag = f'{kind}/{variant}/{domain}'
                arrays, meta, err = cache_map[(kind, variant)]
                if err is not None or arrays is None or meta is None:
                    missing.append(f'{tag}:{err or "missing"}')
                    domain_stats['variants'][kind][variant] = {
                        'status': 'missing', 'error': err or 'missing'}
                    continue
                local_issues: list[dict] = []
                try:
                    raw = np.asarray(arrays['raw_score'], dtype=np.float32)
                    if raw.ndim != 2 or raw.shape[1] != BASE_DEPTH:
                        raise ValueError(f'raw_score 形状错误 {raw.shape}')
                    k = int(raw.shape[0])
                    if k <= 0:
                        raise ValueError('raw_score 为空')
                    if not np.isfinite(raw).all():
                        raise ValueError('raw_score 含非有限值')
                    if meta.get('schema') != SCHEMA_SCORE_META or meta.get('complete') is not True:
                        local_issues.append({'code': 'meta_incomplete'})
                    if meta.get('kind') != kind or meta.get('variant') != variant or \
                            meta.get('domain') != domain:
                        local_issues.append({'code': 'meta_identity_mismatch'})
                    if partial_flag := (bool(meta.get('partial')) or k < n):
                        local_issues.append({
                            'code': 'incomplete_coverage',
                            'rows_written': k, 'rows_expected': n,
                            'meta_partial': bool(meta.get('partial'))})
                    topics_arr = [str(x) for x in arrays['topics'].tolist()]
                    if topics_arr != topics[:k]:
                        local_issues.append({'code': 'topics_alignment_mismatch'})
                    if not np.array_equal(np.asarray(arrays['doc_ids'], dtype=str),
                                          base_doc_ids[:k]):
                        local_issues.append({'code': 'doc_ids_mismatch'})
                    if not np.array_equal(np.asarray(arrays['base_index'], dtype=np.int64),
                                          base_index[:k]):
                        local_issues.append({'code': 'base_index_mismatch'})
                    if kind == 'lora':
                        if 'fold' not in arrays:
                            local_issues.append({'code': 'fold_missing'})
                        else:
                            folds_arr = np.asarray(arrays['fold'], dtype=np.int64)
                            if not np.array_equal(folds_arr, base_folds[:k]):
                                local_issues.append({'code': 'fold_alignment_mismatch'})
                            fold_audit = meta.get('fold_audit') or {}
                            if fold_audit.get('leakage_free') is not True or \
                                    meta.get('full_adapter_used') is not False:
                                local_issues.append({'code': 'fold_leakage_audit_failed'})
                            if adapter_infos is not None:
                                meta_shas = meta.get('adapter_sha256_by_fold') or {}
                                current_shas = {
                                    str(int(f)): str(info['sha256'])
                                    for f, info in sorted(adapter_infos.items())}
                                if meta_shas != current_shas:
                                    local_issues.append({'code': 'adapter_identity_mismatch'})
                    tsha = np.asarray(arrays['text_sha'], dtype=str)
                    base_slice = base_text_sha[:k]
                    mask = base_slice != ''
                    if tsha.shape != base_slice.shape or (
                            mask.any() and not np.array_equal(tsha[mask], base_slice[mask])):
                        local_issues.append({'code': 'text_sha_mismatch'})
                    reuse = np.asarray(arrays['reuse_source'], dtype=str)
                    if reuse.shape != (k, BASE_DEPTH):
                        raise ValueError(f'reuse_source 形状错误 {reuse.shape}')
                    flat_src = [str(x) for x in reuse.reshape(-1).tolist()]
                    allowed = {origin_label, REUSE_DEDUPE, REUSE_COMPUTED}
                    if any(x not in allowed for x in flat_src):
                        local_issues.append({'code': 'reuse_source_invalid'})
                    orig_count = flat_src.count(origin_label)
                    dedupe_count = flat_src.count(REUSE_DEDUPE)
                    computed_count = flat_src.count(REUSE_COMPUTED)
                    pairs = k * BASE_DEPTH
                    if orig_count + dedupe_count + computed_count != pairs:
                        local_issues.append({'code': 'reuse_source_count_mismatch'})
                    meta_counts = meta.get('counts') or {}
                    for key, want in (('reused', orig_count),
                                      ('dedupe_hits', dedupe_count),
                                      ('computed', computed_count),
                                      ('pairs', pairs)):
                        if int(meta_counts.get(key, -1)) != int(want):
                            local_issues.append({
                                'code': 'meta_count_mismatch', 'field': key,
                                'meta': meta_counts.get(key), 'actual': int(want)})
                    trunc = np.asarray(arrays['trunc_flags'])
                    trunc_pairs = int(np.count_nonzero(trunc))
                    if trunc_pairs:
                        local_issues.append({'code': 'truncation_nonzero',
                                             'pairs': trunc_pairs})
                    meta_trunc = meta.get('truncation_counts') or {}
                    if any(int(meta_trunc.get(x, 0) or 0) != 0
                           for x in ('history', 'passage', 'query')):
                        local_issues.append({'code': 'meta_truncation_nonzero'})
                    hash_stats = _input_hash_dedupe_stats(
                        arrays, np.asarray(arrays['fold']) if kind == 'lora' else None,
                        tol=0.25)
                    if not hash_stats['duplicates_consistent']:
                        local_issues.append({
                            'code': 'duplicate_score_inconsistent',
                            'max_abs_diff': hash_stats['max_abs_score_diff_among_duplicates']})
                    meta_dedupe = meta.get('dedupe') or {}
                    if meta_dedupe and int(meta_dedupe.get(
                            'unique_input_shas', -1)) != hash_stats['unique_input_shas']:
                        local_issues.append({'code': 'meta_dedupe_unique_mismatch'})
                    # 独立历史变体期望（前缀 k 行）
                    if variant == 'none':
                        exp_eff = [''] * k
                        exp_rel = [True] * k
                        exp_fb = [False] * k
                    else:
                        exp_eff = [str(indep_last[i]['effective_history']) for i in range(k)]
                        exp_rel = [bool(indep_last[i]['reliable']) for i in range(k)]
                        exp_fb = [bool(indep_last[i]['fallback_applied']) for i in range(k)]
                    exp_hist_sha = [_sha_text(x) for x in exp_eff]
                    hist_sha_arr = [str(x) for x in arrays['history_sha'].tolist()]
                    rel_arr = [int(x) for x in arrays['reliable_flags'].tolist()]
                    fb_arr = [int(x) for x in arrays['fallback_flags'].tolist()]
                    hist_mismatch = sum(1 for a, b in zip(hist_sha_arr, exp_hist_sha)
                                        if a != b)
                    rel_mismatch = sum(1 for a, b in zip(rel_arr, exp_rel)
                                       if a != int(b))
                    fb_mismatch = sum(1 for a, b in zip(fb_arr, exp_fb)
                                      if a != int(b))
                    if hist_mismatch or rel_mismatch or fb_mismatch:
                        local_issues.append({
                            'code': 'history_meta_mismatch',
                            'history_sha': hist_mismatch,
                            'reliable_flags': rel_mismatch,
                            'fallback_flags': fb_mismatch})
                    # 独立解析统计与 meta 对比（前缀）
                    indep_unreliable_k = sum(1 for x in exp_fb if x)
                    indep_reasons_k: dict[str, int] = {}
                    if variant == 'last':
                        for i in range(k):
                            if not indep_last[i]['reliable']:
                                r = str(indep_last[i].get('reason') or 'unreliable')
                                indep_reasons_k[r] = indep_reasons_k.get(r, 0) + 1
                    meta_parse = meta.get('parse') or {}
                    if meta_parse:
                        if int(meta_parse.get('unreliable_rows', -1)) != indep_unreliable_k or \
                                int(meta_parse.get('fallback_rows', -1)) != indep_unreliable_k:
                            local_issues.append({
                                'code': 'meta_parse_count_mismatch',
                                'meta_unreliable': meta_parse.get('unreliable_rows'),
                                'indep_unreliable': indep_unreliable_k,
                                'meta_fallback': meta_parse.get('fallback_rows')})
                        if dict(meta_parse.get('failure_reasons') or {}) != indep_reasons_k:
                            local_issues.append({
                                'code': 'meta_parse_reason_mismatch',
                                'meta': meta_parse.get('failure_reasons') or {},
                                'indep': indep_reasons_k})
                    parse_meta_checks.append({
                        'domain': domain, 'kind': kind, 'variant': variant,
                        'meta': meta_parse, 'indep_unreliable': indep_unreliable_k,
                        'indep_reasons': indep_reasons_k})
                    # 不变量行：变体历史字节与 full 相同 -> 必须复用原分
                    invariant_rows = [i for i in range(k)
                                      if _normalize_history(exp_eff[i]) == norm_hist[i]]
                    inv_score_ok = True
                    inv_reuse_ok = True
                    inv_max_diff = 0.0
                    if orig_arr is not None and invariant_rows:
                        o = orig_arr[:k]
                        got = raw[invariant_rows]
                        want = o[invariant_rows]
                        inv_max_diff = float(np.max(np.abs(
                            got.astype(np.float64) - want.astype(np.float64)))) if len(invariant_rows) else 0.0
                        inv_score_ok = bool(np.array_equal(got, want))
                        inv_reuse_ok = all(
                            all(str(x) == origin_label for x in reuse[r].tolist())
                            for r in invariant_rows)
                        if not inv_score_ok or not inv_reuse_ok:
                            local_issues.append({
                                'code': 'invariant_reuse_mismatch',
                                'rows': len(invariant_rows),
                                'score_equal': inv_score_ok,
                                'reuse_original': inv_reuse_ok,
                                'max_abs_diff': inv_max_diff})
                    # 首轮：p_none/p_full、t_none/t_full
                    ft_rows = [i for i in first_idx if i < k]
                    ft_score_eq = True
                    ft_reuse_ok = True
                    ft_max_diff = 0.0
                    if orig_arr is not None and ft_rows:
                        o = orig_arr[:k]
                        got = raw[ft_rows]
                        want = o[ft_rows]
                        ft_max_diff = float(np.max(np.abs(
                            got.astype(np.float64) - want.astype(np.float64))))
                        ft_score_eq = bool(np.array_equal(got, want))
                        ft_reuse_ok = all(
                            all(str(x) == origin_label for x in reuse[r].tolist())
                            for r in ft_rows)
                    ft_check = {
                        'rows': len(ft_rows),
                        'score_equal': ft_score_eq if orig_arr is not None else None,
                        'reuse_original': ft_reuse_ok if orig_arr is not None else None,
                        'max_abs_diff': ft_max_diff if orig_arr is not None else None,
                    }
                    domain_stats['first_turn_checks'][kind][variant] = ft_check
                    if orig_arr is not None:
                        first_checks[kind][variant].append({
                            'domain': domain, **ft_check})
                        if not ft_score_eq or not ft_reuse_ok:
                            local_issues.append({
                                'code': 'first_turn_invariant_failed',
                                'kind': kind, 'variant': variant,
                                **ft_check})
                    # 单轮历史：last 必须等于 full 且复用原分
                    if variant == 'last':
                        st_rows = [i for i in single_idx if i < k]
                        st_score_eq = True
                        st_reuse_ok = True
                        st_max_diff = 0.0
                        if orig_arr is not None and st_rows:
                            o = orig_arr[:k]
                            got = raw[st_rows]
                            want = o[st_rows]
                            st_max_diff = float(np.max(np.abs(
                                got.astype(np.float64) - want.astype(np.float64))))
                            st_score_eq = bool(np.array_equal(got, want))
                            st_reuse_ok = all(
                                all(str(x) == origin_label for x in reuse[r].tolist())
                                for r in st_rows)
                        st_check = {
                            'rows': len(st_rows),
                            'score_equal': st_score_eq if orig_arr is not None else None,
                            'reuse_original': st_reuse_ok if orig_arr is not None else None,
                            'max_abs_diff': st_max_diff if orig_arr is not None else None,
                        }
                        domain_stats['single_prior_turn_last_checks'][kind] = st_check
                        if orig_arr is not None:
                            single_last_checks[kind].append({'domain': domain, **st_check})
                            if not st_score_eq or not st_reuse_ok:
                                local_issues.append({
                                    'code': 'single_turn_last_not_reused',
                                    'kind': kind, **st_check})
                    # 回退行：last 必须回退为 full 并复用原分
                    if variant == 'last' and orig_arr is not None:
                        fb_rows = [i for i in fallback_indices if i < k]
                        fb_ok = True
                        fb_max_diff = 0.0
                        if fb_rows:
                            o = orig_arr[:k]
                            got = raw[fb_rows]
                            want = o[fb_rows]
                            fb_max_diff = float(np.max(np.abs(
                                got.astype(np.float64) - want.astype(np.float64))))
                            fb_ok = bool(
                                np.array_equal(got, want) and all(
                                    all(str(x) == origin_label for x in reuse[r].tolist())
                                    for r in fb_rows))
                            if not fb_ok:
                                local_issues.append({
                                    'code': 'fallback_not_full_reuse',
                                    'kind': kind, 'rows': len(fb_rows),
                                    'max_abs_diff': fb_max_diff})
                    # 模型身份核对
                    if kind == 'plain' and model_info is not None:
                        if meta.get('model_identity_sha') != base_model_sha:
                            local_issues.append({'code': 'model_identity_mismatch'})
                    if kind == 'lora' and lora_sha is not None:
                        if meta.get('model_identity_sha') != lora_sha:
                            local_issues.append({'code': 'model_identity_mismatch'})
                    agg_trunc += trunc_pairs
                    for key in ('pairs', 'unique_input_shas', 'duplicate_pairs',
                                'duplicate_groups', 'unique_input_row_shas'):
                        if hash_stats.get(key) is not None:
                            agg_hash[key] += int(hash_stats[key])
                    agg_hash['max_abs_score_diff_among_duplicates'] = max(
                        agg_hash['max_abs_score_diff_among_duplicates'],
                        float(hash_stats['max_abs_score_diff_among_duplicates']))
                    agg_hash['duplicates_consistent'] = bool(
                        agg_hash['duplicates_consistent'] and
                        hash_stats['duplicates_consistent'])
                    variant_result = {
                        'status': 'present',
                        'rows': k,
                        'partial': bool(partial_flag),
                        'reuse_counts': {
                            origin_label: orig_count,
                            REUSE_DEDUPE: dedupe_count,
                            REUSE_COMPUTED: computed_count,
                        },
                        'truncation_pairs': trunc_pairs,
                        'input_hash': hash_stats,
                        'history_meta_mismatches': {
                            'history_sha': hist_mismatch,
                            'reliable_flags': rel_mismatch,
                            'fallback_flags': fb_mismatch,
                        },
                        'invariant_rows': len(invariant_rows),
                        'invariant_score_equal': inv_score_ok,
                        'invariant_reuse_original': inv_reuse_ok,
                        'invariant_max_abs_diff': inv_max_diff,
                        'fold_audit': (meta.get('fold_audit') if kind == 'lora' else None),
                        'issues': local_issues,
                    }
                    domain_stats['variants'][kind][variant] = variant_result
                    if local_issues:
                        for item in local_issues:
                            payload = {'domain': domain, 'kind': kind,
                                       'variant': variant}
                            payload.update(dict(item))
                            issues.append(_jsonable(payload))
                except Exception as error:
                    _issue(issues, 'cache_validation_error', domain=domain,
                           kind=kind, variant=variant,
                           detail=f'{type(error).__name__}: {error}')
                    domain_stats['variants'][kind][variant] = {
                        'status': 'error',
                        'error': f'{type(error).__name__}: {error}'}
        per_domain[domain] = domain_stats

    # 汇总首轮检查
    def _first_summary(kind: str, variant: str) -> dict:
        rows = first_checks[kind][variant]
        if not rows:
            return {'checked': False, 'rows': 0, 'score_equal': None,
                    'reuse_original': None, 'max_abs_diff': None,
                    'by_domain': []}
        return {
            'checked': True,
            'rows': sum(int(r['rows']) for r in rows),
            'score_equal': all(bool(r['score_equal']) for r in rows),
            'reuse_original': all(bool(r['reuse_original']) for r in rows),
            'max_abs_diff': max([float(r['max_abs_diff'] or 0.0) for r in rows] or [0.0]),
            'by_domain': rows,
        }

    def _single_last_summary(kind: str) -> dict:
        rows = single_last_checks[kind]
        if not rows:
            return {'checked': False, 'rows': 0, 'score_equal': None,
                    'reuse_original': None, 'max_abs_diff': None}
        return {
            'checked': True,
            'rows': sum(int(r['rows']) for r in rows),
            'score_equal': all(bool(r['score_equal']) for r in rows),
            'reuse_original': all(bool(r['reuse_original']) for r in rows),
            'max_abs_diff': max([float(r['max_abs_diff'] or 0.0) for r in rows] or [0.0]),
        }

    first_summary = {
        'plain': {'none': _first_summary('plain', 'none'),
                  'last': _first_summary('plain', 'last')},
        'lora': {'none': _first_summary('lora', 'none'),
                 'last': _first_summary('lora', 'last')},
    }
    single_last_summary = {
        'plain': _single_last_summary('plain'),
        'lora': _single_last_summary('lora'),
    }
    for kind in ('plain', 'lora'):
        for variant in VARIANTS:
            chk = first_summary[kind][variant]
            if chk['checked'] and (chk['score_equal'] is False or
                                   chk['reuse_original'] is False):
                pass  # 已在局部 issues 记录
    ok = bool(not issues and not missing)
    audit = {
        'schema': SCHEMA_INVARIANTS,
        'ok': ok,
        'written_at_utc': _utc_now(),
        'root': str(root),
        'source_root_S': str(S),
        'source_root_R': str(R),
        'domains': domain_list,
        'policy': {
            'fallback': FALLBACK_POLICY,
            'first_turn': 'empty history -> p_none==p_full and t_none==t_full; last also reuses full',
            'single_prior_turn': 'one prior QA pair -> last bytes==full and p/t reused equal',
            'dedupe': 'token ids hash + model identity + template/prompt_sha/max_tokens + passage sha',
        },
        'summary': {
            'domains_checked': len(domain_list),
            'rows': int(agg_rows),
            'with_history_rows': int(agg_with_history),
            'parse_failures': int(agg_parse_fail),
            'parse_failure_reasons': agg_reasons,
            'parse_failure_rate_all_rows': (agg_parse_fail / float(agg_rows)) if agg_rows else 0.0,
            'parse_failure_rate_with_history': (agg_parse_fail / float(agg_with_history))
                                               if agg_with_history else 0.0,
            'fallback_rows': int(agg_fallback),
            'fallback_rate_all_rows': (agg_fallback / float(agg_rows)) if agg_rows else 0.0,
            'fallback_rate_with_history': (agg_fallback / float(agg_with_history))
                                          if agg_with_history else 0.0,
            'first_turn': first_summary,
            'first_turn_equalities': {
                'p_none_equals_p_full': first_summary['plain']['none']['score_equal'],
                't_none_equals_t_full': first_summary['lora']['none']['score_equal'],
                'p_last_equals_p_full': first_summary['plain']['last']['score_equal'],
                't_last_equals_t_full': first_summary['lora']['last']['score_equal'],
            },
            'single_prior_turn': {
                'rows': int(all_single_info_count),
                'bytes_equal': bool(all_single_bytes_equal),
                'last_reused': single_last_summary,
            },
            'truncation': {
                'pairs': int(agg_trunc),
                'ok': bool(agg_trunc == 0),
            },
            'input_hash_dedupe': agg_hash,
            'meta_parse_checks': parse_meta_checks,
            'missing': missing,
            'issues': issues,
            'issue_count': len(issues),
            'missing_count': len(missing),
            'ok': ok,
        },
        'per_domain': per_domain,
    }
    out_path = root / 'checks' / 'history_invariants.json'
    atomic_json(out_path, _jsonable(audit))
    audit['report_path'] = str(out_path)
    return audit


# --------------------------------------------------------------------------- CLI

def cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='H 组历史输入变体打分 worker')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--source-root', type=Path, default=None)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kind', choices=('plain', 'lora'), required=True)
    parser.add_argument('--variants', nargs='+', default=None)
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-rows-per-domain', type=int, default=None)
    args = parser.parse_args(argv)
    enforce_offline_env()
    cfg = ABL.load_config(args.config) if args.config is not None else ABL.load_config()
    source_root = args.source_root
    if source_root is None:
        try:
            source_root = ABL.source_roots(cfg)[0]
        except Exception:
            source_root = None
    variants = _parse_variants(args.variants)
    if args.kind == 'plain':
        result = score_plain_history(
            cfg, source_root, args.root, domains=args.domains,
            variants=variants, device=args.device, resume=bool(args.resume),
            max_rows_per_domain=args.max_rows_per_domain)
    else:
        result = score_lora_history(
            cfg, source_root, args.root, domains=args.domains,
            variants=variants, device=args.device, resume=bool(args.resume),
            max_rows_per_domain=args.max_rows_per_domain)
    summary = {
        'kind': args.kind,
        'root': str(args.root),
        'domains': result.get('domains'),
        'variants': result.get('variants'),
        'totals': result.get('totals'),
    }
    print(json.dumps(_jsonable({'stage': 'history-score', 'ok': True,
                                'summary': summary}), ensure_ascii=False))
    return 0


main = cli_main


__all__ = [
    'SCHEMA_SCORE_META', 'SCHEMA_INVARIANTS', 'HistoryProtocolError',
    'TruncationProtocolError', 'extract_last_full_turn', 'resolve_history_variant',
    'score_plain_history', 'score_lora_history', 'audit_history_invariants',
    'cli_main', 'main',
]


if __name__ == '__main__':
    raise SystemExit(cli_main())
