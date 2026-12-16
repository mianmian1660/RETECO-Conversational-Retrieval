#!/usr/bin/env python3
"""Alibaba Cloud Bailian (DashScope) Top-40 Rerank Feature Factory for src/mlp/.

Selects Top-K (default 40) candidates strictly inside each query's BM25 Top-100 pool
using a zero-shot, zero-leakage hybrid funnel (`0.3*Z(B1) + 0.7*Z(q37f_full_maxp)`),
then scores those Top-K documents via DashScope's native Text Rerank HTTP API
(`qwen3.7-text-rerank`) for:
  - `full`: current question + left-truncated conversation history
  - `curr`: current question only (T1 / depth==0 automatically reuses `full` at ¥0 cost!)

Strict interrupt-safe checkpoint/resume (zero wasted re-runs):
  1. Completed domains/splits are verified by `topics`, `candidates_hash`, and `funnel_hash` and skipped.
  2. Each `(domain, split, view)` saves its own `raw_rerank/<split>_<view>.npz` independently.
  3. During a split/view, an atomic checkpoint `raw_rerank/.<split>_<view>_ckpt.npz` is
     saved every 5 completed queries AND immediately on Ctrl+C / any exception.

Usage (from repo root):
    # 1) Dry-run on 10 queries of `drones` (writes to `*_dryrun` dir)
    .venv-mlp/bin/python src/mlp/extract_bailian_rerank.py --dry-run-domain drones --limit-queries 10

    # 2) Full 11-domain extraction (full + curr views, Top-40, interrupt-safe resume)
    .venv-mlp/bin/python src/mlp/extract_bailian_rerank.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
import numpy as np

import common.base as C
from mlp.extract_bailian_emb import (
    DualRateLimiter,
    _ContentFilterError,
    _MalformedResponseError,
    _atomic_savez,
    _format_duration,
    _load_corpus_subset,
    _load_queries_by_topic,
    compute_candidates_hash,
    left_truncate_text,
    resolve_data_dir,
)

DEFAULT_RERANK_ENDPOINT = (
    'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank'
)
DEFAULT_RERANK_MODEL = 'qwen3.7-text-rerank'
DEFAULT_RERANK_INSTRUCT = (
    'Given a conversational search query, rank passages by how directly and accurately '
    'they answer the current question.'
)
RERANK_PRICE_RMB_PER_MILLION = 0.50


def query_wise_zscore(scores: np.ndarray) -> np.ndarray:
    """Row-wise Z-score normalization safe against zero-variance rows."""
    arr = np.asarray(scores, dtype=np.float64)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    safe = np.where(std > 1e-8, std, 1.0)
    return np.where(std > 1e-8, (arr - mean) / safe, 0.0).astype(np.float32)


def load_scores_blend_matrix(
    root: Path,
    domain: str,
    split: str,
    topics: list,
    candidates: np.ndarray,
    doc_ids_all: list,
    methods: list,
    weights: list = None,
) -> np.ndarray:
    """Build per-query Z-scored blend matrix (N_q, K_pool) from Stage-1 `.scores.json` runs.

    For `train`, strictly loads `<method>_oof.scores.json` (zero in-fold leakage).
    For `dev`, loads `<method>.scores.json`.
    """
    if not methods:
        raise ValueError('scores_blend funnel requires at least one method in --funnel-methods')
    w_list = [1.0 / len(methods)] * len(methods) if not weights else [float(w) for w in weights]
    if len(w_list) != len(methods):
        raise ValueError(f'funnel_weights length ({len(w_list)}) != funnel_methods length ({len(methods)})')

    n_q, pool_k = candidates.shape
    blended = np.zeros((n_q, pool_k), dtype=np.float32)

    for m, w in zip(methods, w_list):
        fname = f'{m}_oof.scores.json' if split == 'train' else f'{m}.scores.json'
        path = Path(root) / domain / split / fname
        if not path.exists():
            raise FileNotFoundError(f'Missing Stage-1 funnel score file: {path}')
        raw = json.loads(path.read_text(encoding='utf-8'))
        mat = np.zeros((n_q, pool_k), dtype=np.float32)
        for qi, tp in enumerate(topics):
            entry = raw[tp]
            smap = (
                {str(k): float(v) for k, v in entry.items()}
                if isinstance(entry, dict)
                else {str(d): float(s) for d, s in entry}
            )
            for ci, doc_idx in enumerate(candidates[qi].tolist()):
                mat[qi, ci] = smap[doc_ids_all[int(doc_idx)]]
        blended += float(w) * query_wise_zscore(mat)
    return blended


def load_reuse_rerank_lookup(
    reuse_rerank_dir: Path,
    reuse_base_root: Path,
    domain: str,
    split: str,
    view: str,
    expected_model: str = None,
    expected_instruct: str = None,
) -> dict:
    """Load exact pointwise `(topic -> {doc_id: score})` from an existing raw_rerank archive."""
    raw_path = Path(reuse_rerank_dir) / domain / 'raw_rerank' / f'{split}_{view}.npz'
    if not raw_path.exists():
        return {}
    base_dir = Path(reuse_base_root) / 'mlp_data' / domain
    old_doc_ids = json.loads((base_dir / 'document_ids.json').read_text(encoding='utf-8'))
    with np.load(base_dir / f'{split}.npz') as base_npz:
        old_cands = base_npz['candidates']
    with np.load(raw_path) as rr:
        if expected_model and 'model' in rr.files and str(rr['model']) != expected_model:
            raise ValueError(
                f'Reuse rerank model mismatch: cached={str(rr["model"])} vs current={expected_model}'
            )
        if expected_instruct and 'instruct' in rr.files and str(rr['instruct']) != expected_instruct:
            raise ValueError('Reuse rerank instruct mismatch! Aborting reuse to prevent mixing score spaces.')
        rr_topics = rr['topics'].tolist()
        top_pos = rr['top_positions']
        scores = rr['scores']
        valid_mask = rr['valid_mask']

    lookup = {}
    for qi, tp in enumerate(rr_topics):
        dmap = {}
        for j in range(top_pos.shape[1]):
            if bool(valid_mask[qi, j]):
                did = old_doc_ids[int(old_cands[qi, int(top_pos[qi, j])])]
                dmap[did] = float(scores[qi, j])
        lookup[tp] = dmap
    return lookup


def select_funnel_topk(
    bm25_raw: np.ndarray,
    emb_full_maxp: np.ndarray = None,
    top_k: int = 40,
    funnel_mode: str = 'hybrid',
    b1_weight: float = 0.3,
    emb_weight: float = 0.7,
    custom_funnel_scores: np.ndarray = None,
) -> np.ndarray:
    """Select Top-K positions (in 0..K_pool-1) strictly within each query's candidate pool.

    Returns int32 array of shape (N_queries, min(top_k, K_pool)).
    """
    n_q, pool_k = bm25_raw.shape
    k = min(int(top_k), pool_k)
    if funnel_mode == 'b1':
        funnel = np.asarray(bm25_raw, dtype=np.float32)
    elif funnel_mode == 'emb':
        if emb_full_maxp is None:
            raise ValueError('funnel_mode=emb requires embedding features')
        funnel = np.asarray(emb_full_maxp, dtype=np.float32)
    elif funnel_mode == 'hybrid':
        if emb_full_maxp is None:
            raise ValueError('funnel_mode=hybrid requires embedding features')
        funnel = b1_weight * query_wise_zscore(bm25_raw) + emb_weight * query_wise_zscore(emb_full_maxp)
    elif funnel_mode == 'scores_blend':
        if custom_funnel_scores is None:
            raise ValueError('funnel_mode=scores_blend requires custom_funnel_scores')
        funnel = np.asarray(custom_funnel_scores, dtype=np.float32)
    else:
        raise ValueError(f'Unknown funnel_mode: {funnel_mode}')

    top_pos = np.zeros((n_q, k), dtype=np.int32)
    for qi in range(n_q):
        top_pos[qi] = np.argsort(-funnel[qi], kind='stable')[:k]
    return top_pos


def compute_funnel_hash(top_positions: np.ndarray) -> str:
    arr = np.ascontiguousarray(top_positions, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def truncate_document_for_rerank(
    text: str,
    max_words: int = 1200,
    max_chars: int = 5500,
) -> str:
    """Safely truncate a document before sending to DashScope Rerank (prevents HTTP 400)."""
    s = (text or '').strip()
    if not s:
        return '.'
    if max_words > 0:
        words = s.split()
        if len(words) > max_words:
            s = ' '.join(words[:max_words])
    if max_chars > 0 and len(s) > max_chars:
        s = s[:max_chars].strip()
    return s if s else '.'


def build_rerank_query_text(
    row: dict,
    view: str,
    max_history_chars: int = 2400,
    max_query_chars: int = 1500,
) -> str:
    """Build query string for `full` (current + recent history) or `curr` (current only)."""
    curr = (row.get('query') or '').strip()
    if max_query_chars > 0 and len(curr) > max_query_chars:
        curr = curr[:max_query_chars].strip()
    if view == 'curr':
        return curr if curr else '.'
    if view == 'full':
        raw_hist = (row.get('history') or '').strip()
        if raw_hist == 'No previous conversation.':
            raw_hist = ''
        if not raw_hist:
            return curr if curr else '.'
        hist = left_truncate_text(raw_hist, max_history_chars)
        return f'{curr}\n\nConversation History:\n{hist}' if curr else hist
    raise ValueError(f'Unknown rerank view: {view}')


def estimate_rerank_tokens(query: str, documents: list, instruct: str = '') -> int:
    """Conservative DashScope rerank token estimate: len(docs)*(q_tok + inst_tok) + sum(d_tok)."""
    q_tok = max(1, len(query) // 3) + (max(1, len(instruct) // 3) if instruct else 0)
    d_tok = sum(max(1, len(d) // 3) for d in documents)
    return len(documents) * q_tok + d_tok


def enforce_request_token_budget(
    query: str,
    documents: list,
    instruct: str = '',
    max_request_tokens: int = 95_000,
) -> list:
    """Ensure a single Rerank request stays safely below DashScope's 120k total token cap."""
    est = estimate_rerank_tokens(query, documents, instruct)
    if est <= max_request_tokens or not documents:
        return list(documents)
    q_tok = max(1, len(query) // 3) + (max(1, len(instruct) // 3) if instruct else 0)
    avail_doc_tok = max(len(documents) * 50, max_request_tokens - len(documents) * q_tok)
    per_doc_chars = max(150, int((avail_doc_tok // max(len(documents), 1)) * 3))
    return [d[:per_doc_chars].strip() or '.' for d in documents]


def _parse_rerank_response(raw: str, n_docs: int):
    """Parse DashScope native or OpenAI-compatible rerank JSON -> (scores float32, total_tokens)."""
    data = json.loads(raw)
    results = None
    if isinstance(data.get('output'), dict) and isinstance(data['output'].get('results'), list):
        results = data['output']['results']
    elif isinstance(data.get('results'), list):
        results = data['results']

    if not isinstance(results, list) or len(results) != n_docs:
        raise _MalformedResponseError(
            f'Unexpected DashScope rerank results count (expected {n_docs}): {raw[:500]}'
        )

    scores = np.zeros(n_docs, dtype=np.float32)
    seen = set()
    for pos, item in enumerate(results):
        if not isinstance(item, dict) or 'relevance_score' not in item or item['relevance_score'] is None:
            raise _MalformedResponseError(
                f'Malformed rerank entry at pos={pos}: {str(item)[:300]} | raw={raw[:300]}'
            )
        idx = int(item['index']) if 'index' in item else pos
        if idx < 0 or idx >= n_docs:
            raise _MalformedResponseError(f'Out-of-range rerank index={idx} for n_docs={n_docs}')
        val = float(item['relevance_score'])
        if not np.isfinite(val):
            raise _MalformedResponseError(f'Non-finite relevance_score at index={idx}: {val}')
        scores[idx] = val
        seen.add(idx)

    if len(seen) != n_docs:
        raise _MalformedResponseError(f'Incomplete rerank indices ({len(seen)}/{n_docs}): {raw[:350]}')

    used = int((data.get('usage') or {}).get('total_tokens', 0))
    return scores, used


def build_rerank_sidecar_schema(views: list, prefix: str = 'q37r', top_k: int = 40) -> dict:
    """Build Sidecar meta.json schema for single-view (`full`) or dual-view (`full`, `curr`)."""
    p = prefix
    top_flag = f'{p}_in_top{top_k}'
    has_full = 'full' in views
    has_curr = 'curr' in views

    feature_names = []
    branch_map = {}
    score_gap_features = []
    history_only_cross_features = []

    if has_full:
        feature_names += [f'{p}_full_score', f'{p}_full_logit']
        branch_map[f'{p}_full_score'] = 'cross'
        branch_map[f'{p}_full_logit'] = 'cross'
        score_gap_features += [f'{p}_full_score', f'{p}_full_logit']

    feature_names.append(top_flag)
    branch_map[top_flag] = 'cross'

    if has_curr:
        feature_names += [f'{p}_curr_score', f'{p}_curr_logit']
        branch_map[f'{p}_curr_score'] = 'current'
        branch_map[f'{p}_curr_logit'] = 'current'
        score_gap_features += [f'{p}_curr_score', f'{p}_curr_logit']

    if has_full and has_curr:
        feature_names.append(f'{p}_q_minus_f')
        branch_map[f'{p}_q_minus_f'] = 'cross'
        history_only_cross_features.append(f'{p}_q_minus_f')

    return {
        'feature_names': feature_names,
        'branch_map': branch_map,
        'turn_level_features': [],
        'score_gap_features': score_gap_features,
        'history_only_cross_features': history_only_cross_features,
    }


def scores_to_logit(scores: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Numerically safe logit transform log(p / (1 - p)) for probabilities in [0, 1]."""
    p = np.clip(np.asarray(scores, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def build_rerank_features(
    pool_size: int,
    depths: np.ndarray,
    top_positions: np.ndarray,
    views: list,
    raw_by_view: dict,
    score_pad_delta: float = 0.05,
    logit_pad_delta: float = 1.0,
) -> np.ndarray:
    """Package raw Top-K rerank scores into (N_queries, pool_size, D_extra) float32 tensor.

    Un-reranked candidates (positions outside Top-K) are smoothly filled just below each
    query's lowest valid reranked score/logit so Query-wise Z-score preserves Top-K
    resolution without introducing artificial outliers.
    """
    n_q = len(depths)
    has_full = 'full' in views
    has_curr = 'curr' in views
    cols = []

    full_logit_mat = None
    curr_logit_mat = None
    in_top_mat = np.zeros((n_q, pool_size), dtype=np.float32)

    # Mark in_top_k mask using primary view's valid mask
    primary_view = 'full' if has_full else views[0]
    prim_valid = raw_by_view[primary_view]['valid_mask']
    for qi in range(n_q):
        pos = top_positions[qi]
        in_top_mat[qi, pos] = prim_valid[qi].astype(np.float32)

    def _expand_view(view_name: str):
        raw_sc = np.asarray(raw_by_view[view_name]['scores'], dtype=np.float32)
        valid = np.asarray(raw_by_view[view_name]['valid_mask'], dtype=bool)
        sc_mat = np.zeros((n_q, pool_size), dtype=np.float32)
        lg_mat = np.zeros((n_q, pool_size), dtype=np.float32)
        for qi in range(n_q):
            pos = top_positions[qi]
            v = valid[qi]
            if np.any(v):
                valid_sc = raw_sc[qi, v]
                valid_lg = scores_to_logit(valid_sc)
                pad_sc = float(valid_sc.min()) - score_pad_delta
                pad_lg = float(valid_lg.min()) - logit_pad_delta
                sc_mat[qi, :] = pad_sc
                lg_mat[qi, :] = pad_lg
                valid_pos = pos[v]
                sc_mat[qi, valid_pos] = valid_sc
                lg_mat[qi, valid_pos] = valid_lg
        return sc_mat, lg_mat

    if has_full:
        full_sc_mat, full_logit_mat = _expand_view('full')
        cols.extend([full_sc_mat, full_logit_mat])

    cols.append(in_top_mat)

    if has_curr:
        curr_sc_mat, curr_logit_mat = _expand_view('curr')
        cols.extend([curr_sc_mat, curr_logit_mat])

    if has_full and has_curr:
        diff_mat = np.zeros((n_q, pool_size), dtype=np.float32)
        for qi in range(n_q):
            if int(depths[qi]) > 0:
                both_valid = raw_by_view['full']['valid_mask'][qi] & raw_by_view['curr']['valid_mask'][qi]
                if np.any(both_valid):
                    vpos = top_positions[qi][both_valid]
                    diff_mat[qi, vpos] = curr_logit_mat[qi, vpos] - full_logit_mat[qi, vpos]
        cols.append(diff_mat)

    out = np.stack(cols, axis=-1).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('Non-finite values detected in computed rerank features')
    return out


class DashScopeRerankClient:
    """Native DashScope Text Rerank HTTP client with rate limiting, retries, and bisection fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_RERANK_MODEL,
        endpoint: str = DEFAULT_RERANK_ENDPOINT,
        timeout: float = 90.0,
        max_retries: int = 6,
        rpm: float = 1500.0,
        tpm: float = 5_000_000.0,
        max_request_tokens: int = 95_000,
    ):
        if not api_key:
            raise ValueError('DASHSCOPE_API_KEY is empty. Export DASHSCOPE_API_KEY before running.')
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.max_request_tokens = int(max_request_tokens)
        self.limiter = DualRateLimiter(rpm=rpm, tpm=tpm)
        self._usage_lock = threading.Lock()
        self.total_tokens = 0
        self.total_requests = 0
        self.skipped_docs = 0

    def _call_once_with_retries(self, query: str, documents: list, instruct: str) -> np.ndarray:
        safe_docs = enforce_request_token_budget(
            query, documents, instruct=instruct, max_request_tokens=self.max_request_tokens
        )
        params = {
            'top_n': len(safe_docs),
            'return_documents': False,
        }
        if instruct:
            params['instruct'] = instruct

        payload = {
            'model': self.model,
            'input': {
                'query': query,
                'documents': safe_docs,
            },
            'parameters': params,
        }
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        est_tok = estimate_rerank_tokens(query, safe_docs, instruct)

        last_err = None
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire(est_tok)
            req = urllib.request.Request(
                self.endpoint,
                data=body,
                headers={
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json',
                },
                method='POST',
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode('utf-8')
                scores, used = _parse_rerank_response(raw, len(safe_docs))
                with self._usage_lock:
                    self.total_tokens += used
                    self.total_requests += 1
                return scores

            except urllib.error.HTTPError as e:
                err_body = ''
                try:
                    err_body = e.read().decode('utf-8', errors='replace')
                except Exception:
                    pass
                status = e.code
                if status in (401, 403, 404):
                    raise RuntimeError(
                        f'DashScope Rerank HTTP {status} (non-retryable): {err_body[:500]}'
                    ) from e
                if status in (400, 422):
                    low = err_body.lower()
                    if (
                        'datainspectionfailed' in low
                        or 'inappropriate' in low
                        or 'invalidparameter' in low
                        or 'input' in low
                        or 'length' in low
                        or 'token' in low
                    ):
                        raise _ContentFilterError(f'DashScope Rerank HTTP {status}: {err_body[:500]}') from e
                    raise RuntimeError(
                        f'DashScope Rerank HTTP {status} (non-retryable): {err_body[:500]}'
                    ) from e
                last_err = RuntimeError(f'DashScope Rerank HTTP {status}: {err_body[:300]}')
                retry_after = e.headers.get('Retry-After') if e.headers else None
                base_wait = float(retry_after) if (retry_after and retry_after.isdigit()) else min(2.0 ** attempt, 30.0)
            except (
                _MalformedResponseError,
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                json.JSONDecodeError,
                OSError,
            ) as e:
                last_err = e
                base_wait = min(2.0 ** attempt, 30.0)

            if attempt < self.max_retries:
                jitter = random.uniform(0.1, 0.6)
                time.sleep(base_wait + jitter)

        if isinstance(last_err, _MalformedResponseError):
            raise last_err
        raise RuntimeError(f'DashScope rerank failed after {self.max_retries + 1} attempts: {last_err}')

    def rerank(self, query: str, documents: list, instruct: str = '') -> tuple:
        """Score `documents` for one `query` -> (scores float32[M], valid_mask bool[M]).

        If a 40-doc request hits content filtering or a malformed item, automatically
        bisects the document list so all valid documents get exact scores and only
        genuinely rejected documents fall back to (score=0.0, valid=False).
        """
        n = len(documents)
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
        try:
            sc = self._call_once_with_retries(query, documents, instruct=instruct)
            return sc, np.ones(n, dtype=bool)
        except (_ContentFilterError, _MalformedResponseError) as exc:
            if n > 1:
                mid = n // 2
                print(
                    f'\n  [warn] rerank of {n} docs hit recoverable error '
                    f'({str(exc)[:160]}), bisecting into {mid}+{n - mid}...',
                    flush=True,
                )
                l_sc, l_v = self.rerank(query, documents[:mid], instruct=instruct)
                r_sc, r_v = self.rerank(query, documents[mid:], instruct=instruct)
                return np.concatenate([l_sc, r_sc]), np.concatenate([l_v, r_v])

            print(
                f'\n  [warn] single doc rejected by DashScope Rerank (fallback valid=False): '
                f'doc={repr(documents[0][:70])} | err={str(exc)[:200]}',
                flush=True,
            )
            with self._usage_lock:
                self.skipped_docs += 1
            return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=bool)


def rerank_split_view(
    client,
    topics: list,
    depths: np.ndarray,
    query_texts: list,
    doc_lists: list,
    instruct: str,
    funnel_hash: str,
    workers: int = 8,
    checkpoint_path: Path = None,
    checkpoint_every: int = 5,
    reuse_t1_from: dict = None,
    prefill_scores: np.ndarray = None,
    prefill_valid: np.ndarray = None,
    label: str = '',
    price_rmb_per_million: float = RERANK_PRICE_RMB_PER_MILLION,
) -> dict:
    """Rerank all queries for one (domain, split, view) with tight per-5-query checkpoint/resume.

    When `prefill_scores`/`prefill_valid` are provided (incremental reuse from a prior Rerank
    archive), already-scored `(query, doc)` slots are preserved verbatim at ¥0 cost and ONLY
    missing delta documents are sent to the API.
    """
    n_q = len(topics)
    top_k = len(doc_lists[0]) if n_q > 0 else 0
    scores = np.zeros((n_q, top_k), dtype=np.float32)
    valid_mask = np.zeros((n_q, top_k), dtype=bool)
    done = np.zeros(n_q, dtype=bool)

    topics_hash = hashlib.sha256(
        json.dumps(topics).encode('utf-8')
    ).hexdigest()[:16]

    # 1) Load mid-run checkpoint if present and matching
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            ck = np.load(checkpoint_path)
            if (
                int(ck['n_q']) == n_q
                and int(ck['top_k']) == top_k
                and str(ck['funnel_hash']) == funnel_hash
                and str(ck['topics_hash']) == topics_hash
                and ck['scores'].shape == (n_q, top_k)
            ):
                scores = ck['scores'].astype(np.float32, copy=True)
                valid_mask = ck['valid_mask'].astype(bool, copy=True)
                done = ck['done'].astype(bool, copy=True)
                print(
                    f'  [resume] {label}: loaded checkpoint {int(done.sum())}/{n_q} queries '
                    f'from {checkpoint_path.name}',
                    flush=True,
                )
        except Exception as exc:
            print(f'  [warn] ignoring corrupt checkpoint {checkpoint_path}: {exc}', flush=True)

    # 2) Reuse T1 (depth == 0) directly from `full` view at ¥0 cost!
    reused_t1 = 0
    if reuse_t1_from is not None:
        ref_scores = reuse_t1_from['scores']
        ref_valid = reuse_t1_from['valid_mask']
        for qi in range(n_q):
            if not done[qi] and int(depths[qi]) == 0:
                scores[qi] = ref_scores[qi]
                valid_mask[qi] = ref_valid[qi]
                done[qi] = True
                reused_t1 += 1
        if reused_t1 > 0:
            print(f'  [{label}] reused {reused_t1} T1 queries directly from `full` view (¥0)', flush=True)

    # 3) Prefill pointwise scores from prior Rerank archive (¥0 incremental reuse!)
    reused_slots = 0
    reused_full_q = 0
    delta_docs_total = 0
    if prefill_scores is not None and prefill_valid is not None:
        for qi in range(n_q):
            if done[qi]:
                continue
            pv = prefill_valid[qi]
            if np.any(pv):
                scores[qi, pv] = prefill_scores[qi, pv]
                valid_mask[qi, pv] = True
                reused_slots += int(pv.sum())
            miss_cnt = int((~valid_mask[qi]).sum())
            if miss_cnt == 0:
                done[qi] = True
                reused_full_q += 1
            else:
                delta_docs_total += miss_cnt
        total_pending_slots = reused_slots + delta_docs_total
        if total_pending_slots > 0:
            pct_r = 100.0 * reused_slots / total_pending_slots
            print(
                f'  [{label}] incremental reuse: {reused_slots:,}/{total_pending_slots:,} slots '
                f'({pct_r:.1f}%) reused at ¥0 ({reused_full_q} full queries skipped) -> '
                f'sending {delta_docs_total:,} delta docs',
                flush=True,
            )

    pending = [qi for qi in range(n_q) if not done[qi]]
    if not pending:
        if checkpoint_path is not None and checkpoint_path.exists():
            checkpoint_path.unlink()
        return {
            'scores': scores,
            'valid_mask': valid_mask,
            'reused_t1': reused_t1,
            'reused_slots': reused_slots,
            'delta_docs': 0,
        }

    t0 = time.perf_counter()
    completed_new = 0
    total_new = len(pending)
    start_done = int(done.sum())
    is_tty = bool(getattr(sys.stdout, 'isatty', lambda: False)())
    last_log_t = 0.0
    bar_width = 22

    def _save_ckpt():
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_name(checkpoint_path.name + '.tmp.npz')
        np.savez(
            tmp,
            n_q=np.int64(n_q),
            top_k=np.int64(top_k),
            funnel_hash=np.asarray(funnel_hash),
            topics_hash=np.asarray(topics_hash),
            scores=scores,
            valid_mask=valid_mask,
            done=done,
        )
        tmp.replace(checkpoint_path)

    def _render_progress(final: bool = False):
        nonlocal last_log_t
        now = time.perf_counter()
        if not final and not is_tty and (now - last_log_t) < 5.0 and completed_new < total_new:
            return
        last_log_t = now
        done_cnt = int(done.sum())
        pct = 100.0 * done_cnt / max(n_q, 1)
        filled = int(round(bar_width * done_cnt / max(n_q, 1)))
        bar = '#' * filled + '-' * (bar_width - filled)
        elapsed = max(now - t0, 1e-6)
        rate = max(done_cnt - start_done, 0) / elapsed
        rem = max(n_q - done_cnt, 0)
        eta_str = _format_duration(rem / rate) if rate > 1e-6 else '--m--s'
        est_cost = client.total_tokens / 1_000_000.0 * price_rmb_per_million
        line = (
            f'  [{label}] [{bar}] {pct:5.1f}% {done_cnt}/{n_q}q '
            f'{rate:4.1f}q/s ETA {eta_str} | tok={client.total_tokens:,} (¥{est_cost:.3f})'
        )
        if is_tty:
            end_ch = '\n' if final else ''
            print(f'\r{line}', end=end_ch, flush=True)
        else:
            print(line, flush=True)

    def _run_one(qi: int):
        miss_slots = [j for j in range(top_k) if not valid_mask[qi, j]]
        if not miss_slots:
            return qi, miss_slots, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
        sub_docs = [doc_lists[qi][j] for j in miss_slots]
        sc, vmask = client.rerank(query_texts[qi], sub_docs, instruct=instruct)
        return qi, miss_slots, sc, vmask

    if workers <= 1:
        try:
            for qi in pending:
                _, miss_slots, sc, vmask = _run_one(qi)
                if miss_slots:
                    scores[qi, miss_slots] = sc
                    valid_mask[qi, miss_slots] = vmask
                done[qi] = True
                completed_new += 1
                if checkpoint_path is not None and (completed_new % checkpoint_every == 0):
                    _save_ckpt()
                _render_progress(final=(completed_new == total_new))
        except BaseException:
            if is_tty:
                print('', flush=True)
            _save_ckpt()
            raise
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_run_one, qi): qi for qi in pending}
            try:
                for fut in as_completed(futures):
                    qi, miss_slots, sc, vmask = fut.result()
                    if miss_slots:
                        scores[qi, miss_slots] = sc
                        valid_mask[qi, miss_slots] = vmask
                    done[qi] = True
                    completed_new += 1
                    if checkpoint_path is not None and (completed_new % checkpoint_every == 0):
                        _save_ckpt()
                    _render_progress(final=(completed_new == total_new))
            except BaseException:
                if is_tty:
                    print('', flush=True)
                for f in futures:
                    f.cancel()
                _save_ckpt()
                raise

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink()
    return {
        'scores': scores,
        'valid_mask': valid_mask,
        'reused_t1': reused_t1,
        'reused_slots': reused_slots,
        'delta_docs': delta_docs_total,
    }


def extract_domain_rerank(
    domain: str,
    mlp_data_root: Path,
    emb_dir: Path,
    data_dir: Path,
    out_dir: Path,
    splits: list,
    views: list,
    client,
    model: str,
    instruct: str,
    prefix: str = 'q37r',
    top_k: int = 40,
    funnel_mode: str = 'hybrid',
    b1_weight: float = 0.3,
    emb_weight: float = 0.7,
    funnel_methods: list = None,
    funnel_weights: list = None,
    reuse_rerank_dir: Path = None,
    reuse_base_root: Path = None,
    max_doc_words: int = 1200,
    max_doc_chars: int = 5500,
    max_history_chars: int = 2400,
    max_query_chars: int = 1500,
    workers: int = 8,
    checkpoint_every: int = 5,
    recompute_features_only: bool = False,
    limit_queries: int = None,
) -> dict:
    """Extract Top-K rerank raw scores & Sidecar features for one domain across splits and views."""
    t_dom = time.perf_counter()
    tok_before = client.total_tokens if client is not None else 0

    src_dir = mlp_data_root / domain
    doc_ids_all = json.loads((src_dir / 'document_ids.json').read_text(encoding='utf-8'))
    dom_out = out_dir / domain
    raw_dir = dom_out / 'raw_rerank'
    schema = build_rerank_sidecar_schema(views=views, prefix=prefix, top_k=top_k)
    n_feats = len(schema['feature_names'])

    # Prepare split inputs & deterministic Top-K funnel positions
    split_inputs = {}
    needed_doc_ids = set()
    for split in splits:
        npz = np.load(src_dir / f'{split}.npz')
        rows_meta = json.loads((src_dir / f'{split}.rows.json').read_text(encoding='utf-8'))
        candidates = npz['candidates']
        bm25_raw = npz['bm25_raw']
        depths = npz['depths']

        emb_full = None
        custom_funnel = None
        full_topics = [r['topic'] for r in rows_meta]
        if funnel_mode in ('hybrid', 'emb'):
            emb_npz = np.load(emb_dir / domain / f'{split}.npz')
            emb_topics = emb_npz['topics'].tolist()
            assert emb_topics == full_topics, f'{domain}/{split}: emb topics mismatch'
            assert str(emb_npz['candidates_hash']) == compute_candidates_hash(candidates), (
                f'{domain}/{split}: emb candidates_hash mismatch'
            )
            emb_full = emb_npz['features'][:, :, 0]
        elif funnel_mode == 'scores_blend':
            custom_funnel = load_scores_blend_matrix(
                root=mlp_data_root.parent,
                domain=domain,
                split=split,
                topics=full_topics,
                candidates=candidates,
                doc_ids_all=doc_ids_all,
                methods=funnel_methods,
                weights=funnel_weights,
            )

        if limit_queries is not None:
            n_lim = min(int(limit_queries), len(rows_meta))
            rows_meta = rows_meta[:n_lim]
            candidates = candidates[:n_lim]
            bm25_raw = bm25_raw[:n_lim]
            depths = depths[:n_lim]
            if emb_full is not None:
                emb_full = emb_full[:n_lim]
            if custom_funnel is not None:
                custom_funnel = custom_funnel[:n_lim]

        topics = [r['topic'] for r in rows_meta]
        cand_hash = compute_candidates_hash(candidates)
        top_pos = select_funnel_topk(
            bm25_raw=bm25_raw,
            emb_full_maxp=emb_full,
            top_k=top_k,
            funnel_mode=funnel_mode,
            b1_weight=b1_weight,
            emb_weight=emb_weight,
            custom_funnel_scores=custom_funnel,
        )
        funnel_hash = compute_funnel_hash(top_pos)
        split_inputs[split] = {
            'topics': topics,
            'candidates': candidates,
            'depths': depths,
            'candidates_hash': cand_hash,
            'top_positions': top_pos,
            'funnel_hash': funnel_hash,
        }
        # Collect only doc_ids appearing in Top-K funnel
        for qi in range(len(topics)):
            for pos in top_pos[qi].tolist():
                needed_doc_ids.add(doc_ids_all[int(candidates[qi, pos])])

    # Check if entire domain is already complete & hash-verified
    all_done = True
    for split in splits:
        info = split_inputs[split]
        feat_path = dom_out / f'{split}.npz'
        if not feat_path.exists():
            all_done = False
            break
        ex = np.load(feat_path)
        if (
            str(ex['candidates_hash']) != info['candidates_hash']
            or ex['topics'].tolist() != info['topics']
            or ex['features'].shape != (len(info['topics']), info['candidates'].shape[1], n_feats)
        ):
            all_done = False
            break
        for v in views:
            rp = raw_dir / f'{split}_{v}.npz'
            if not rp.exists():
                all_done = False
                break
            rex = np.load(rp)
            if (
                str(rex['funnel_hash']) != info['funnel_hash']
                or rex['topics'].tolist() != info['topics']
            ):
                all_done = False
                break
        if not all_done:
            break

    if all_done and not recompute_features_only:
        print(f'[{domain}] already complete and hash-verified, skipping.', flush=True)
        return {
            'domain': domain,
            'skipped': True,
            'elapsed_s': round(time.perf_counter() - t_dom, 2),
        }

    # Lazy-load truncated doc texts only if any split/view actually needs API calls
    doc_text_cache = None

    def _get_doc_texts():
        nonlocal doc_text_cache
        if doc_text_cache is None:
            raw_texts = _load_corpus_subset(data_dir, domain, needed_doc_ids)
            doc_text_cache = {
                did: truncate_document_for_rerank(
                    txt, max_words=max_doc_words, max_chars=max_doc_chars
                )
                for did, txt in raw_texts.items()
            }
        return doc_text_cache

    split_stats = {}
    for split in splits:
        info = split_inputs[split]
        topics = info['topics']
        candidates = info['candidates']
        depths = info['depths']
        top_pos = info['top_positions']
        funnel_hash = info['funnel_hash']
        n_q, pool_k = candidates.shape

        raw_by_view = {}
        raw_queries_by_topic = None
        doc_lists = None

        # Always process `full` before `curr` so `curr` can reuse T1 from `full` at ¥0!
        ordered_views = [v for v in ('full', 'curr') if v in views]
        for view in ordered_views:
            raw_path = raw_dir / f'{split}_{view}.npz'
            loaded = None
            if raw_path.exists():
                ex = np.load(raw_path)
                if (
                    str(ex['funnel_hash']) == funnel_hash
                    and str(ex['candidates_hash']) == info['candidates_hash']
                    and ex['topics'].tolist() == topics
                    and ex['scores'].shape == top_pos.shape
                ):
                    loaded = {
                        'scores': ex['scores'].astype(np.float32),
                        'valid_mask': ex['valid_mask'].astype(bool),
                        'reused_t1': 0,
                    }
                    print(
                        f'[{domain}:{split}:{view}] reused completed raw rerank file ({n_q} queries)',
                        flush=True,
                    )

            if loaded is None:
                if recompute_features_only:
                    raise FileNotFoundError(f'Missing raw rerank file for offline recompute: {raw_path}')
                if raw_queries_by_topic is None:
                    raw_queries_by_topic = _load_queries_by_topic(data_dir, domain, split)
                if doc_lists is None:
                    dmap = _get_doc_texts()
                    doc_lists = [
                        [dmap[doc_ids_all[int(candidates[qi, pos])]] for pos in top_pos[qi].tolist()]
                        for qi in range(n_q)
                    ]
                q_texts = [
                    build_rerank_query_text(
                        raw_queries_by_topic[t],
                        view=view,
                        max_history_chars=max_history_chars,
                        max_query_chars=max_query_chars,
                    )
                    for t in topics
                ]
                reuse_src = raw_by_view.get('full') if view == 'curr' else None
                prefill_sc = None
                prefill_vm = None
                if reuse_rerank_dir is not None and reuse_base_root is not None:
                    reuse_map = load_reuse_rerank_lookup(
                        reuse_rerank_dir=reuse_rerank_dir,
                        reuse_base_root=reuse_base_root,
                        domain=domain,
                        split=split,
                        view=view,
                        expected_model=model,
                        expected_instruct=instruct,
                    )
                    if reuse_map:
                        prefill_sc = np.zeros(top_pos.shape, dtype=np.float32)
                        prefill_vm = np.zeros(top_pos.shape, dtype=bool)
                        for qi, tp in enumerate(topics):
                            tmap = reuse_map.get(tp)
                            if not tmap:
                                continue
                            for j, pos in enumerate(top_pos[qi].tolist()):
                                did = doc_ids_all[int(candidates[qi, pos])]
                                if did in tmap:
                                    prefill_sc[qi, j] = tmap[did]
                                    prefill_vm[qi, j] = True

                loaded = rerank_split_view(
                    client=client,
                    topics=topics,
                    depths=depths,
                    query_texts=q_texts,
                    doc_lists=doc_lists,
                    instruct=instruct,
                    funnel_hash=funnel_hash,
                    workers=workers,
                    checkpoint_path=raw_dir / f'.{split}_{view}_ckpt.npz',
                    checkpoint_every=checkpoint_every,
                    reuse_t1_from=reuse_src,
                    prefill_scores=prefill_sc,
                    prefill_valid=prefill_vm,
                    label=f'{domain}:{split}:{view}',
                )
                _atomic_savez(
                    raw_path,
                    topics=np.asarray(topics),
                    top_positions=top_pos,
                    scores=loaded['scores'],
                    valid_mask=loaded['valid_mask'],
                    candidates_hash=np.asarray(info['candidates_hash']),
                    funnel_hash=np.asarray(funnel_hash),
                    model=np.asarray(model),
                    view=np.asarray(view),
                    instruct=np.asarray(instruct),
                )

            raw_by_view[view] = loaded

        # Package Sidecar features (strictly NO labels)
        feats = build_rerank_features(
            pool_size=pool_k,
            depths=depths,
            top_positions=top_pos,
            views=ordered_views,
            raw_by_view=raw_by_view,
        )
        _atomic_savez(
            dom_out / f'{split}.npz',
            features=feats,
            topics=np.asarray(topics),
            candidates_hash=np.asarray(info['candidates_hash']),
            funnel_hash=np.asarray(funnel_hash),
        )

        st = {'queries': n_q, 'feature_shape': list(feats.shape)}
        for v in ordered_views:
            sc = raw_by_view[v]['scores']
            vm = raw_by_view[v]['valid_mask']
            valid_vals = sc[vm]
            st[f'{v}_mean'] = round(float(valid_vals.mean()), 5) if len(valid_vals) else 0.0
            st[f'{v}_max'] = round(float(valid_vals.max()), 5) if len(valid_vals) else 0.0
            st[f'{v}_invalid_docs'] = int((~vm).sum())
        split_stats[split] = st

    dom_tokens = (client.total_tokens - tok_before) if client is not None else 0
    elapsed = round(time.perf_counter() - t_dom, 2)
    print(
        f'[{domain}] done in {elapsed:.1f}s | api_tokens={dom_tokens:,}',
        flush=True,
    )
    return {
        'domain': domain,
        'skipped': False,
        'api_tokens': int(dom_tokens),
        'elapsed_s': elapsed,
        'splits': split_stats,
    }


def main():
    p = argparse.ArgumentParser(
        description='Extract DashScope Qwen3.7 Top-40 Rerank raw scores & Sidecar features.'
    )
    p.add_argument('--root', type=Path, default=Path('runs/mlp-v2'))
    p.add_argument('--emb-tag', default='q37_emb_flash', help='Embedding sidecar tag used for hybrid funnel')
    p.add_argument('--data-dir', type=Path, default=None)
    p.add_argument('--domains', nargs='+', default=None)
    p.add_argument('--splits', nargs='+', default=['train', 'dev'], choices=['train', 'dev'])
    p.add_argument('--views', nargs='+', default=['full', 'curr'], choices=['full', 'curr'])
    p.add_argument('--top-k', type=int, default=40, help='Candidates per query sent to Rerank')
    p.add_argument('--funnel-mode', default='hybrid', choices=['hybrid', 'b1', 'emb', 'scores_blend'])
    p.add_argument('--b1-weight', type=float, default=0.3)
    p.add_argument('--emb-weight', type=float, default=0.7)
    p.add_argument('--funnel-methods', nargs='+', default=None, help='Stage-1 method names for funnel-mode=scores_blend')
    p.add_argument('--funnel-weights', nargs='+', type=float, default=None, help='Blend weights for --funnel-methods')
    p.add_argument('--reuse-rerank-dir', type=Path, default=None, help='Prior q37_rerank_topK dir for ¥0 pointwise reuse')
    p.add_argument('--reuse-base-root', type=Path, default=None, help='Experiment root matching --reuse-rerank-dir (e.g. runs/mlp-v2)')
    p.add_argument('--model', default=DEFAULT_RERANK_MODEL)
    p.add_argument('--endpoint', default=DEFAULT_RERANK_ENDPOINT)
    p.add_argument('--instruct', default=DEFAULT_RERANK_INSTRUCT)
    p.add_argument('--tag', default=None, help='Sidecar tag (default: q37_rerank_top<K>)')
    p.add_argument('--prefix', default='q37r')
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--max-doc-words', type=int, default=1200)
    p.add_argument('--max-doc-chars', type=int, default=5500)
    p.add_argument('--max-history-chars', type=int, default=2400)
    p.add_argument('--max-query-chars', type=int, default=1500)
    p.add_argument('--max-request-tokens', type=int, default=95_000)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--rpm', type=float, default=1500.0)
    p.add_argument('--tpm', type=float, default=5_000_000.0)
    p.add_argument('--timeout', type=float, default=90.0)
    p.add_argument('--max-retries', type=int, default=6)
    p.add_argument('--checkpoint-every', type=int, default=5, help='Save atomic checkpoint every N queries')
    p.add_argument('--recompute-features-only', action='store_true')
    p.add_argument('--dry-run-domain', default=None)
    p.add_argument('--limit-queries', type=int, default=None)
    args = p.parse_args()

    if (args.reuse_rerank_dir is not None) != (args.reuse_base_root is not None):
        p.error('--reuse-rerank-dir and --reuse-base-root must be provided together')
    if args.funnel_mode == 'scores_blend' and not args.funnel_methods:
        p.error('--funnel-mode scores_blend requires --funnel-methods')

    # Keep canonical order (full before curr) so curr reuses T1 from full
    views = [v for v in ('full', 'curr') if v in args.views]
    tag = args.tag or f'q37_rerank_top{args.top_k}'
    mlp_data_root = args.root / 'mlp_data'
    emb_dir = args.root / 'extra_features' / args.emb_tag
    data_dir = resolve_data_dir(mlp_data_root, args.data_dir)

    if args.dry_run_domain:
        domains = [args.dry_run_domain]
        limit_queries = args.limit_queries if args.limit_queries is not None else 10
        out_dir = args.out_dir or (args.root / 'extra_features' / f'{tag}_dryrun')
    else:
        domains = args.domains or C.config()['domains']
        limit_queries = args.limit_queries
        out_dir = args.out_dir or (args.root / 'extra_features' / tag)

    client = None
    if not args.recompute_features_only:
        api_key = os.environ.get('DASHSCOPE_API_KEY', '').strip()
        client = DashScopeRerankClient(
            api_key=api_key,
            model=args.model,
            endpoint=args.endpoint,
            timeout=args.timeout,
            max_retries=args.max_retries,
            rpm=args.rpm,
            tpm=args.tpm,
            max_request_tokens=args.max_request_tokens,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / 'meta.json'
    prev_domain_stats = {}
    prev_tokens = 0
    prev_requests = 0
    if meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding='utf-8'))
            prev_domain_stats = dict(prev_meta.get('domain_stats') or {})
            prev_tokens = int(prev_meta.get('total_api_tokens', 0))
            prev_requests = int(prev_meta.get('total_api_requests', 0))
        except Exception:
            pass

    t_all = time.perf_counter()
    domain_stats = dict(prev_domain_stats)
    schema = build_rerank_sidecar_schema(views=views, prefix=args.prefix, top_k=args.top_k)

    def _write_meta():
        run_tok = client.total_tokens if client is not None else 0
        run_req = client.total_requests if client is not None else 0
        run_sk = getattr(client, 'skipped_docs', 0) if client is not None else 0
        tot_tok = prev_tokens + run_tok
        tot_req = prev_requests + run_req
        cost = tot_tok / 1_000_000.0 * RERANK_PRICE_RMB_PER_MILLION
        meta_obj = {
            'tag': tag,
            'prefix': args.prefix,
            'model': args.model,
            'endpoint': args.endpoint,
            'instruct': args.instruct,
            'views': views,
            'top_k': args.top_k,
            'funnel_mode': args.funnel_mode,
            'funnel_methods': args.funnel_methods,
            'funnel_weights': args.funnel_weights,
            'reuse_rerank_dir': str(args.reuse_rerank_dir) if args.reuse_rerank_dir else None,
            'b1_weight': args.b1_weight,
            'emb_weight': args.emb_weight,
            'emb_tag': args.emb_tag,
            'max_doc_words': args.max_doc_words,
            'max_doc_chars': args.max_doc_chars,
            'max_history_chars': args.max_history_chars,
            'dry_run': bool(args.dry_run_domain),
            'limit_queries': limit_queries,
            'splits': list(args.splits),
            'domains': list(domains),
            'last_run_api_requests': run_req,
            'last_run_api_tokens': run_tok,
            'last_run_skipped_docs': run_sk,
            'total_api_requests': tot_req,
            'total_api_tokens': tot_tok,
            'estimated_cost_rmb': round(cost, 4),
            'elapsed_s': round(time.perf_counter() - t_all, 2),
            'domain_stats': domain_stats,
            **schema,
        }
        C.dump(meta_path, meta_obj)
        return meta_obj

    for dom_idx, dom in enumerate(domains, 1):
        print(f'\n=== [{dom_idx}/{len(domains)}] domain: {dom} ===', flush=True)
        stat = extract_domain_rerank(
            domain=dom,
            mlp_data_root=mlp_data_root,
            emb_dir=emb_dir,
            data_dir=data_dir,
            out_dir=out_dir,
            splits=args.splits,
            views=views,
            client=client,
            model=args.model,
            instruct=args.instruct,
            prefix=args.prefix,
            top_k=args.top_k,
            funnel_mode=args.funnel_mode,
            b1_weight=args.b1_weight,
            emb_weight=args.emb_weight,
            funnel_methods=args.funnel_methods,
            funnel_weights=args.funnel_weights,
            reuse_rerank_dir=args.reuse_rerank_dir,
            reuse_base_root=args.reuse_base_root,
            max_doc_words=args.max_doc_words,
            max_doc_chars=args.max_doc_chars,
            max_history_chars=args.max_history_chars,
            max_query_chars=args.max_query_chars,
            workers=args.workers,
            checkpoint_every=args.checkpoint_every,
            recompute_features_only=args.recompute_features_only,
            limit_queries=limit_queries,
        )
        if stat.get('skipped') and dom in prev_domain_stats:
            domain_stats[dom] = prev_domain_stats[dom]
        else:
            domain_stats[dom] = stat
        _write_meta()

    meta = _write_meta()
    print(
        f'\n[done] saved to {out_dir} | run_requests={meta["last_run_api_requests"]:,} | '
        f'run_tokens={meta["last_run_api_tokens"]:,} | cumulative_tokens={meta["total_api_tokens"]:,} | '
        f'skipped_docs={meta["last_run_skipped_docs"]} | est_cost=¥{meta["estimated_cost_rmb"]:.4f} | '
        f'elapsed={meta["elapsed_s"]:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
