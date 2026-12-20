#!/usr/bin/env python3
"""Alibaba Cloud Bailian (DashScope) Embedding Feature Factory for src/mlp/.

Encodes ONLY unique BM25 Top-100 candidate documents (deduplicated across train+dev
per domain) and 7 conversational query views using DashScope's native Text Embedding
HTTP API (`qwen3.7-text-embedding-flash` by default, or `qwen3.7-text-embedding`).

Outputs per domain under `<out_dir>/<domain>/`:
  - `train.npz`, `dev.npz`: 14-dim Sidecar feature tensors aligned with `mlp_data`
    (verified via `topics` order and `candidates_hash`, strictly without labels).
  - `raw_embeddings/` (enabled by default): L2-normalized `float16` vectors for
    unique domain documents (`docs.npz`) and 7-view queries (`{train,dev}_queries.npz`),
    enabling future offline feature derivation at zero extra API cost.
  - `<out_dir>/meta.json`: Sidecar schema (`feature_names`, `branch_map`,
    `turn_level_features`, `score_gap_features`, `history_only_cross_features`)
    plus token usage and timing statistics.

Usage (from repo root):
    # 1) Dry-run on 10 queries of `drones` (writes to `*_dryrun` dir, costs a few cents)
    DASHSCOPE_API_KEY=... .venv-mlp/bin/python src/mlp/extract_bailian_emb.py \
        --dry-run-domain drones --limit-queries 10

    # 2) Full 11-domain extraction with automatic per-domain & mid-domain checkpoint/resume
    DASHSCOPE_API_KEY=... .venv-mlp/bin/python src/mlp/extract_bailian_emb.py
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
import re
import threading
import time
import urllib.error
import urllib.request
import numpy as np

import common.base as C
from mlp.prepare import (
    ASSISTANT_LINE_RE,
    TURN_HEADER_RE,
    USER_LINE_RE,
    extract_last_turn,
    extract_user_history,
)

DEFAULT_ENDPOINT = (
    'https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding'
)
DEFAULT_MODEL = 'qwen3.7-text-embedding-flash'
DEFAULT_INSTRUCT = (
    'Given a conversational search query, retrieve relevant passages that answer the question.'
)

MODEL_DEFAULTS = {
    'qwen3.7-text-embedding-flash': {
        'dimension': 1024,
        'tag': 'q37_emb_flash',
        'prefix': 'q37f',
        'price_rmb_per_million': 0.125,
    },
    'qwen3.7-text-embedding': {
        'dimension': 2560,
        'tag': 'q37_emb',
        'prefix': 'q37s',
        'price_rmb_per_million': 0.50,
    },
}

QUERY_VIEWS = ('full', 'curr', 'hist', 'last', 'first', 'uhist', 'ahist')
ASSISTANT_CONTENT_RE = re.compile(r'^(?:Assistant|Answer|A\d*|System)\s*:\s*(.*)$', re.I)


def compute_candidates_hash(candidates: np.ndarray) -> str:
    """Deterministic SHA256 fingerprint of a (N, K) integer candidate index matrix."""
    arr = np.ascontiguousarray(candidates, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def left_truncate_text(text: str, max_chars: int) -> str:
    """Keep the rightmost `max_chars` characters (preserving recent turns), aligned on whitespace."""
    s = (text or '').strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    tail = s[-max_chars:]
    # Trim partial leading line/word if we can do so without losing > 10% of budget
    nl = tail.find('\n')
    if 0 < nl <= max(200, max_chars // 10):
        return tail[nl + 1:].strip()
    sp = tail.find(' ')
    if 0 < sp <= 80:
        return tail[sp + 1:].strip()
    return tail.strip()


def extract_first_question(history: str) -> str:
    """Extract the first user turn (Q1) from conversation_history; empty if no history."""
    text = (history or '').strip()
    if not text:
        return ''
    first_lines = []
    started = False
    found_labels = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_user = USER_LINE_RE.match(stripped)
        if m_user:
            found_labels = True
            if started:
                break
            started = True
            if m_user.group(1).strip():
                first_lines.append(m_user.group(1).strip())
            continue
        if ASSISTANT_LINE_RE.match(stripped):
            found_labels = True
            if started:
                break
            continue
        if started:
            first_lines.append(stripped)
    if found_labels and first_lines:
        return '\n'.join(first_lines).strip()
    blocks = [b.strip() for b in TURN_HEADER_RE.split(text) if b.strip()]
    if blocks:
        return blocks[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ''


def extract_assistant_history(history: str) -> str:
    """Extract assistant answers (A:) from conversation_history; empty if none exist."""
    text = (history or '').strip()
    if not text:
        return ''
    asst_chunks = []
    collecting = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_asst = ASSISTANT_CONTENT_RE.match(stripped)
        if m_asst:
            collecting = True
            if m_asst.group(1).strip():
                asst_chunks.append(m_asst.group(1).strip())
            continue
        if USER_LINE_RE.match(stripped):
            collecting = False
            continue
        if collecting:
            asst_chunks.append(stripped)
    return '\n'.join(asst_chunks).strip()


def build_query_views(
    row: dict,
    max_history_chars: int = 12000,
    max_asst_chars: int = 8000,
) -> dict:
    """Build the 7 query view strings for one conversation turn."""
    curr = (row.get('query') or '').strip()
    raw_hist = (row.get('history') or '').strip()
    if raw_hist == 'No previous conversation.':
        raw_hist = ''

    if not raw_hist:
        return {
            'full': curr,
            'curr': curr,
            'hist': '',
            'last': '',
            'first': '',
            'uhist': '',
            'ahist': '',
        }

    hist = left_truncate_text(raw_hist, max_history_chars)
    full = f'{curr}\n\nConversation History:\n{hist}' if curr else hist
    last = left_truncate_text(extract_last_turn(raw_hist), max_history_chars)
    first = left_truncate_text(extract_first_question(raw_hist), max_history_chars)
    uhist = left_truncate_text(extract_user_history(raw_hist), max_history_chars)
    ahist = left_truncate_text(extract_assistant_history(raw_hist), max_asst_chars)
    return {
        'full': full,
        'curr': curr,
        'hist': hist,
        'last': last,
        'first': first,
        'uhist': uhist,
        'ahist': ahist,
    }


def chunk_document(
    text: str,
    max_chunk_chars: int = 6000,
    overlap_chars: int = 500,
    max_chunks: int = 2,
) -> list:
    """Split long documents into at most `max_chunks` chunks (<= max_chunk_chars each).

    90%+ of RETECO candidate documents fit in 1 chunk; very long documents get
    head + continuation/tail chunks so both beginning and end are represented
    without wasting tokens on redundant overlap.
    """
    s = (text or '').strip()
    if not s:
        return []
    if len(s) <= max_chunk_chars or max_chunks <= 1:
        return [s[:max_chunk_chars].strip()] if s[:max_chunk_chars].strip() else []

    if max_chunks == 2:
        c0 = s[:max_chunk_chars].strip()
        rem_start = max(0, max_chunk_chars - overlap_chars)
        if len(s) - rem_start <= max_chunk_chars:
            c1 = s[rem_start:].strip()
        else:
            c1 = s[-max_chunk_chars:].strip()
        chunks = [c for c in (c0, c1) if c]
        return chunks

    stride = max(1, max_chunk_chars - overlap_chars)
    chunks = []
    pos = 0
    while pos < len(s) and len(chunks) < max_chunks:
        piece = s[pos:pos + max_chunk_chars].strip()
        if piece:
            chunks.append(piece)
        if pos + max_chunk_chars >= len(s):
            break
        pos += stride
    return chunks


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array in float32, preserving zero rows safely."""
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = np.where(norms > 1e-12, arr / safe, 0.0)
    return out.astype(np.float32, copy=False)


def estimate_tokens(texts: list, instruct: str = '') -> int:
    """Conservative token estimate (~3 chars/token for English technical text)."""
    extra = max(1, len(instruct) // 3) if instruct else 0
    return sum(max(1, len(t) // 3) + extra for t in texts)


def build_sidecar_schema(prefix: str) -> dict:
    """Return the 14-dim Sidecar feature schema metadata matching mlp_v3_bailian_plan.md."""
    p = prefix
    feature_names = [
        f'{p}_full_maxp',
        f'{p}_curr_maxp',
        f'{p}_hist_maxp',
        f'{p}_last_maxp',
        f'{p}_first_maxp',
        f'{p}_uhist_maxp',
        f'{p}_ahist_maxp',
        f'{p}_full_meanp',
        f'{p}_full_top2_meanp',
        f'{p}_sem_q_minus_h',
        f'{p}_joint_chunk',
        f'{p}_prf_top5_sim',
        f'{p}_topic_sim_hist',
        f'{p}_topic_sim_last',
    ]
    branch_map = {
        f'{p}_full_maxp': 'cross',
        f'{p}_curr_maxp': 'current',
        f'{p}_hist_maxp': 'history',
        f'{p}_last_maxp': 'history',
        f'{p}_first_maxp': 'history',
        f'{p}_uhist_maxp': 'history',
        f'{p}_ahist_maxp': 'history',
        f'{p}_full_meanp': 'cross',
        f'{p}_full_top2_meanp': 'cross',
        f'{p}_sem_q_minus_h': 'cross',
        f'{p}_joint_chunk': 'cross',
        f'{p}_prf_top5_sim': 'cross',
        f'{p}_topic_sim_hist': 'context',
        f'{p}_topic_sim_last': 'context',
    }
    turn_level_features = [f'{p}_topic_sim_hist', f'{p}_topic_sim_last']
    score_gap_features = [
        f'{p}_full_maxp',
        f'{p}_curr_maxp',
        f'{p}_hist_maxp',
        f'{p}_last_maxp',
        f'{p}_first_maxp',
        f'{p}_uhist_maxp',
        f'{p}_ahist_maxp',
    ]
    history_only_cross_features = [f'{p}_sem_q_minus_h', f'{p}_joint_chunk']
    return {
        'feature_names': feature_names,
        'branch_map': branch_map,
        'turn_level_features': turn_level_features,
        'score_gap_features': score_gap_features,
        'history_only_cross_features': history_only_cross_features,
    }


def compute_14_features(
    candidates: np.ndarray,
    depths: np.ndarray,
    doc_corpus_indices: np.ndarray,
    doc_chunk_offsets: np.ndarray,
    doc_chunk_vectors: np.ndarray,
    query_vectors: np.ndarray,
    query_valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute the 14-dim Sidecar feature tensor (N_queries, K, 14) in float32.

    All vectors are assumed L2-normalized (zero vector if empty/invalid).
    View axis order in `query_vectors` (N, 7, D):
      0: full, 1: curr, 2: hist, 3: last, 4: first, 5: uhist, 6: ahist
    """
    n_q, k_c = candidates.shape
    out = np.zeros((n_q, k_c, 14), dtype=np.float32)
    if n_q == 0 or k_c == 0:
        return out

    corpus_to_local = {int(cid): i for i, cid in enumerate(doc_corpus_indices.tolist())}
    chunk_vecs_f32 = np.asarray(doc_chunk_vectors, dtype=np.float32)
    q_vecs_f32 = np.asarray(query_vectors, dtype=np.float32)
    valid_mask = np.asarray(query_valid_mask, dtype=bool)
    offsets_arr = np.asarray(doc_chunk_offsets, dtype=np.int64)
    dim = q_vecs_f32.shape[-1]

    for qi in range(n_q):
        cands = candidates[qi]
        has_hist = (int(depths[qi]) > 0) and bool(valid_mask[qi, 2])
        has_last = (int(depths[qi]) > 0) and bool(valid_mask[qi, 3])

        # Gather all chunks across this query's K candidates into one contiguous matmul
        all_chunk_idx = []
        cand_spans = []
        cur = 0
        for cid in cands.tolist():
            li = corpus_to_local[int(cid)]
            lo = int(offsets_arr[li])
            hi = int(offsets_arr[li + 1])
            n_ch = hi - lo
            if n_ch > 0:
                all_chunk_idx.extend(range(lo, hi))
            cand_spans.append((cur, cur + n_ch))
            cur += n_ch

        if all_chunk_idx:
            sub_vecs = chunk_vecs_f32[all_chunk_idx]  # (C_total, D)
            q_mat = q_vecs_f32[qi]  # (7, D)
            sims = q_mat @ sub_vecs.T  # (7, C_total)
        else:
            sub_vecs = np.zeros((0, dim), dtype=np.float32)
            sims = np.zeros((7, 0), dtype=np.float32)

        best_chunk_global = np.full(k_c, -1, dtype=np.int64)
        for ci, (lo, hi) in enumerate(cand_spans):
            if hi <= lo:
                continue
            block = sims[:, lo:hi]  # (7, n_ch)
            maxp = block.max(axis=1)  # (7,)
            out[qi, ci, 0:7] = maxp

            full_ch = block[0]
            out[qi, ci, 7] = float(full_ch.mean())
            if full_ch.shape[0] >= 2:
                top2 = np.partition(full_ch, -2)[-2:]
                out[qi, ci, 8] = float(top2.mean())
            else:
                out[qi, ci, 8] = float(full_ch[0])

            if has_hist:
                out[qi, ci, 9] = float(maxp[1] - maxp[2])
                out[qi, ci, 10] = float((block[1] * block[2]).max())

            best_local = int(np.argmax(full_ch))
            best_chunk_global[ci] = lo + best_local

        # Feature 11: PRF Top-5 centroid similarity
        full_scores = out[qi, :, 0]
        top_k = min(5, k_c)
        top_order = np.argsort(-full_scores, kind='stable')[:top_k]
        prf_vecs = [sub_vecs[best_chunk_global[ci]] for ci in top_order if best_chunk_global[ci] >= 0]
        if prf_vecs and len(all_chunk_idx) > 0:
            centroid = np.mean(np.stack(prf_vecs, axis=0), axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-12:
                centroid = (centroid / c_norm).astype(np.float32)
                prf_chunk_sims = sub_vecs @ centroid  # (C_total,)
                for ci, (lo, hi) in enumerate(cand_spans):
                    if hi > lo:
                        out[qi, ci, 11] = float(prf_chunk_sims[lo:hi].max())

        # Features 12..13: Query-level semantic topic drift signals (for gate_net)
        if has_hist and bool(valid_mask[qi, 1]):
            out[qi, :, 12] = float(np.dot(q_vecs_f32[qi, 1], q_vecs_f32[qi, 2]))
        if has_last and bool(valid_mask[qi, 1]):
            out[qi, :, 13] = float(np.dot(q_vecs_f32[qi, 1], q_vecs_f32[qi, 3]))

    if not np.isfinite(out).all():
        raise ValueError('Non-finite values detected in computed 14-dim embedding features')
    return out


class DualRateLimiter:
    """Thread-safe smooth dual token bucket (RPM + TPM) to avoid per-second burst 429s."""

    def __init__(self, rpm: float = 1200.0, tpm: float = 800_000.0, burst_seconds: float = 1.5):
        self.req_rate = max(rpm / 60.0, 0.1)
        self.tok_rate = max(tpm / 60.0, 100.0)
        self.req_cap = max(1.0, self.req_rate * burst_seconds)
        self.tok_cap = max(2000.0, self.tok_rate * burst_seconds)
        self.req_tokens = self.req_cap
        self.tok_tokens = self.tok_cap
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, est_tokens: int):
        cost_tok = float(max(1, est_tokens))
        while True:
            with self._lock:
                now = time.monotonic()
                dt = max(0.0, now - self.last_refill)
                if dt > 0:
                    self.req_tokens = min(self.req_cap, self.req_tokens + dt * self.req_rate)
                    self.tok_tokens = min(self.tok_cap, self.tok_tokens + dt * self.tok_rate)
                    self.last_refill = now
                need_req = max(0.0, 1.0 - self.req_tokens)
                # Cap single-request wait against bucket size so huge texts still proceed smoothly
                eff_tok = min(cost_tok, self.tok_cap)
                need_tok = max(0.0, eff_tok - self.tok_tokens)
                if need_req <= 0.0 and need_tok <= 0.0:
                    self.req_tokens -= 1.0
                    self.tok_tokens -= eff_tok
                    return
                wait_s = max(need_req / self.req_rate, need_tok / self.tok_rate)
            time.sleep(min(max(wait_s, 0.01), 2.0))


class _ContentFilterError(RuntimeError):
    """Raised when DashScope rejects an input batch due to content inspection or bad item."""


class _MalformedResponseError(RuntimeError):
    """Raised when DashScope returns HTTP 200 with missing/malformed embedding entries."""


def _parse_embeddings_response(raw: str, n_texts: int, dimension: int):
    """Parse DashScope native embedding JSON into (L2-normalized float32 vecs, total_tokens)."""
    data = json.loads(raw)
    output = data.get('output') or {}
    items = output.get('embeddings')
    if not isinstance(items, list) or len(items) != n_texts:
        raise _MalformedResponseError(f'Unexpected DashScope response: {raw[:500]}')

    has_explicit_idx = any(
        isinstance(it, dict) and ('text_index' in it or 'index' in it)
        for it in items
    )
    vecs = np.zeros((n_texts, dimension), dtype=np.float32)
    seen = set()
    for pos, item in enumerate(items):
        if not isinstance(item, dict) or 'embedding' not in item or item['embedding'] is None:
            raise _MalformedResponseError(
                f'Malformed embedding entry at pos={pos}: {str(item)[:300]} | raw={raw[:300]}'
            )
        if has_explicit_idx:
            if 'text_index' in item:
                idx = int(item['text_index'])
            elif 'index' in item:
                idx = int(item['index'])
            else:
                raise _MalformedResponseError(
                    f'Missing text_index at pos={pos}: keys={list(item.keys())} | raw={raw[:350]}'
                )
        else:
            idx = pos

        if idx < 0 or idx >= n_texts:
            raise _MalformedResponseError(f'Out-of-range text_index={idx} for n_texts={n_texts}')
        emb = np.asarray(item['embedding'], dtype=np.float32)
        if emb.shape != (dimension,):
            raise _MalformedResponseError(
                f'Dimension mismatch at idx={idx}: expected ({dimension},), got {emb.shape}'
            )
        if not np.isfinite(emb).all():
            raise _MalformedResponseError(f'Non-finite embedding returned for idx={idx}')
        vecs[idx] = emb
        seen.add(idx)

    if len(seen) != n_texts:
        raise _MalformedResponseError(f'Incomplete text_index set ({len(seen)}/{n_texts}): raw={raw[:350]}')

    used = int((data.get('usage') or {}).get('total_tokens', 0))
    return l2_normalize(vecs), used


class DashScopeEmbeddingClient:
    """Native DashScope Text Embedding HTTP client with retries, rate limiting, and usage tracking."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        dimension: int = 1024,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 60.0,
        max_retries: int = 6,
        rpm: float = 1200.0,
        tpm: float = 800_000.0,
    ):
        if not api_key:
            raise ValueError('DASHSCOPE_API_KEY is empty. Export DASHSCOPE_API_KEY before running.')
        self.api_key = api_key
        self.model = model
        self.dimension = int(dimension)
        self.endpoint = endpoint
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.limiter = DualRateLimiter(rpm=rpm, tpm=tpm)
        self._usage_lock = threading.Lock()
        self.total_tokens = 0
        self.total_requests = 0
        self.skipped_items = 0

    def _call_once_with_retries(self, texts: list, text_type: str, instruct: str) -> np.ndarray:
        params = {
            'dimension': self.dimension,
            'text_type': text_type,
        }
        if text_type == 'query' and instruct:
            params['instruct'] = instruct

        payload = {
            'model': self.model,
            'input': {'texts': list(texts)},
            'parameters': params,
        }
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        est_tok = estimate_tokens(texts, instruct if text_type == 'query' else '')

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
                vecs, used = _parse_embeddings_response(raw, len(texts), self.dimension)
                with self._usage_lock:
                    self.total_tokens += used
                    self.total_requests += 1
                return vecs

            except urllib.error.HTTPError as e:
                err_body = ''
                try:
                    err_body = e.read().decode('utf-8', errors='replace')
                except Exception:
                    pass
                status = e.code
                if status in (401, 403, 404):
                    raise RuntimeError(
                        f'DashScope HTTP {status} (non-retryable): {err_body[:500]}'
                    ) from e
                if status in (400, 422):
                    low = err_body.lower()
                    if (
                        'datainspectionfailed' in low
                        or 'inappropriate' in low
                        or 'invalidparameter' in low
                        or 'input' in low
                    ):
                        raise _ContentFilterError(f'DashScope HTTP {status}: {err_body[:500]}') from e
                    raise RuntimeError(
                        f'DashScope HTTP {status} (non-retryable): {err_body[:500]}'
                    ) from e
                last_err = RuntimeError(f'DashScope HTTP {status}: {err_body[:300]}')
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
        raise RuntimeError(f'DashScope embed_batch failed after {self.max_retries + 1} attempts: {last_err}')

    def embed_batch(self, texts: list, text_type: str = 'document', instruct: str = '') -> np.ndarray:
        """Embed a batch of up to 20 non-empty strings -> (len(texts), dimension) L2-normalized float32.

        If a multi-item batch hits a per-item content filter or malformed item response,
        automatically bisects the batch so valid items succeed and only genuinely rejected
        individual items fall back to a zero vector with a logged warning.
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if len(texts) > 20:
            raise ValueError(f'DashScope embedding batch size must be <= 20, got {len(texts)}')

        try:
            return self._call_once_with_retries(texts, text_type=text_type, instruct=instruct)
        except (_ContentFilterError, _MalformedResponseError) as exc:
            if len(texts) > 1:
                mid = len(texts) // 2
                print(
                    f'\n  [warn] batch of {len(texts)} hit recoverable DashScope item error '
                    f'({str(exc)[:180]}), bisecting into {mid}+{len(texts) - mid}...',
                    flush=True,
                )
                left = self.embed_batch(texts[:mid], text_type=text_type, instruct=instruct)
                right = self.embed_batch(texts[mid:], text_type=text_type, instruct=instruct)
                return np.concatenate([left, right], axis=0)

            # Single offending item: log and return zero vector so full-corpus run completes cleanly
            preview = repr(texts[0][:80])
            print(
                f'\n  [warn] single item rejected by DashScope (zero-vector fallback): '
                f'text={preview} | err={str(exc)[:220]}',
                flush=True,
            )
            with self._usage_lock:
                self.skipped_items += 1
            return np.zeros((1, self.dimension), dtype=np.float32)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f'{h:d}h{m:02d}m{s:02d}s'
    return f'{m:02d}m{s:02d}s'


def encode_texts_batched(
    client,
    texts: list,
    text_type: str,
    instruct: str = '',
    batch_size: int = 20,
    workers: int = 8,
    checkpoint_path: Path = None,
    checkpoint_every_batches: int = 50,
    label: str = '',
    price_rmb_per_million: float = 0.125,
) -> np.ndarray:
    """Encode a list of non-empty strings concurrently with mid-run checkpoint/resume.

    Returns L2-normalized float16 array of shape (len(texts), dimension).
    """
    n = len(texts)
    dim = int(client.dimension)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float16)

    vectors = np.zeros((n, dim), dtype=np.float16)
    done = np.zeros(n, dtype=bool)
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode('utf-8'))
        h.update(b'\x00')
    text_hash = h.hexdigest()[:16]

    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            ck = np.load(checkpoint_path)
            if (
                int(ck['n']) == n
                and int(ck['dim']) == dim
                and str(ck['text_hash']) == text_hash
                and ck['vectors'].shape == (n, dim)
            ):
                vectors = ck['vectors'].astype(np.float16, copy=True)
                done = ck['done'].astype(bool, copy=True)
                print(
                    f'  [resume] {label}: loaded checkpoint {int(done.sum())}/{n} items from {checkpoint_path.name}',
                    flush=True,
                )
        except Exception as exc:
            print(f'  [warn] ignoring corrupt checkpoint {checkpoint_path}: {exc}', flush=True)

    pending_indices = [i for i in range(n) if not done[i]]
    if not pending_indices:
        return vectors

    batches = [
        pending_indices[start:start + batch_size]
        for start in range(0, len(pending_indices), batch_size)
    ]

    t0 = time.perf_counter()
    completed_batches = 0
    total_batches = len(batches)
    start_done = int(done.sum())
    is_tty = bool(getattr(sys.stdout, 'isatty', lambda: False)())
    last_log_t = 0.0
    bar_width = 22

    def _run_batch(idxs: list):
        sub_texts = [texts[i] for i in idxs]
        vecs = client.embed_batch(sub_texts, text_type=text_type, instruct=instruct)
        return idxs, vecs

    def _render_progress(final: bool = False):
        nonlocal last_log_t
        now = time.perf_counter()
        if not final and not is_tty and (now - last_log_t) < 5.0 and completed_batches < total_batches:
            return
        last_log_t = now
        done_cnt = int(done.sum())
        pct = 100.0 * done_cnt / max(n, 1)
        filled = int(round(bar_width * done_cnt / max(n, 1)))
        bar = '#' * filled + '-' * (bar_width - filled)
        elapsed = max(now - t0, 1e-6)
        new_done = max(done_cnt - start_done, 0)
        rate = new_done / elapsed
        rem_items = max(n - done_cnt, 0)
        eta_str = _format_duration(rem_items / rate) if rate > 1e-6 else '--m--s'
        est_cost = client.total_tokens / 1_000_000.0 * price_rmb_per_million
        line = (
            f'  [{label}] [{bar}] {pct:5.1f}% {done_cnt}/{n} '
            f'({completed_batches}/{total_batches}b) '
            f'{rate:5.1f}/s ETA {eta_str} | tok={client.total_tokens:,} (¥{est_cost:.3f})'
        )
        if is_tty:
            end_ch = '\n' if final else ''
            print(f'\r{line}', end=end_ch, flush=True)
        else:
            print(line, flush=True)

    def _save_ckpt():
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_name(checkpoint_path.name + '.tmp.npz')
        np.savez(
            tmp,
            n=np.int64(n),
            dim=np.int64(dim),
            text_hash=np.asarray(text_hash),
            vectors=vectors,
            done=done,
        )
        tmp.replace(checkpoint_path)

    if workers <= 1:
        for idxs in batches:
            _, vecs = _run_batch(idxs)
            vectors[idxs] = vecs.astype(np.float16)
            done[idxs] = True
            completed_batches += 1
            if checkpoint_path is not None and (completed_batches % checkpoint_every_batches == 0):
                _save_ckpt()
            _render_progress(final=(completed_batches == total_batches))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_run_batch, idxs): idxs for idxs in batches}
            try:
                for fut in as_completed(futures):
                    idxs, vecs = fut.result()
                    vectors[idxs] = vecs.astype(np.float16)
                    done[idxs] = True
                    completed_batches += 1
                    if checkpoint_path is not None and (completed_batches % checkpoint_every_batches == 0):
                        _save_ckpt()
                    _render_progress(final=(completed_batches == total_batches))
            except BaseException:
                if is_tty:
                    print('', flush=True)
                # Persist whatever finished before propagating error or KeyboardInterrupt
                _save_ckpt()
                raise

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink()
    return vectors


def _load_corpus_subset(data_dir: Path, domain: str, needed_doc_ids: set) -> dict:
    """Stream documents.jsonl and keep only texts whose doc_id is in `needed_doc_ids`."""
    texts = {}
    path = data_dir / domain / 'documents.jsonl'
    with path.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            did = r['doc_id']
            if did in needed_doc_ids:
                texts[did] = r['content']
                if len(texts) == len(needed_doc_ids):
                    break
    missing = needed_doc_ids - set(texts.keys())
    if missing:
        raise KeyError(f'Domain {domain}: {len(missing)} candidate doc_ids missing from {path}')
    return texts


def _load_queries_by_topic(data_dir: Path, domain: str, split: str) -> dict:
    """Load raw query/history records from benchmark_<split>.json keyed by topic."""
    path = data_dir / domain / f'benchmark_{split}.json'
    conversations = json.loads(path.read_text(encoding='utf-8'))
    by_topic = {}
    for conv in conversations:
        for depth, turn in enumerate(conv['turns']):
            history = turn.get('conversation_history', '')
            if history == 'No previous conversation.':
                history = ''
            topic = f"{conv['id']}_turn_{turn['turn_id']}"
            by_topic[topic] = {
                'topic': topic,
                'conversation': str(conv['id']),
                'depth': depth,
                'query': turn['query'],
                'history': history,
                'domain': domain,
            }
    return by_topic


def _atomic_savez(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract_domain(
    domain: str,
    mlp_data_root: Path,
    data_dir: Path,
    out_dir: Path,
    splits: list,
    client,
    model: str,
    dimension: int,
    instruct: str,
    prefix: str,
    max_chunk_chars: int = 6000,
    overlap_chars: int = 500,
    max_chunks_per_doc: int = 2,
    max_history_chars: int = 12000,
    max_asst_chars: int = 8000,
    batch_size: int = 20,
    workers: int = 8,
    save_raw: bool = True,
    recompute_features_only: bool = False,
    limit_queries: int = None,
    price_rmb_per_million: float = 0.125,
) -> dict:
    """Extract raw embeddings + 14-dim sidecar features for one domain across requested splits."""
    t_dom = time.perf_counter()
    tok_before = client.total_tokens if client is not None else 0

    src_dir = mlp_data_root / domain
    doc_ids_all = json.loads((src_dir / 'document_ids.json').read_text(encoding='utf-8'))

    split_inputs = {}
    needed_corpus_idx = set()
    for split in splits:
        npz = np.load(src_dir / f'{split}.npz')
        rows_meta = json.loads((src_dir / f'{split}.rows.json').read_text(encoding='utf-8'))
        candidates = npz['candidates']
        depths = npz['depths']
        if limit_queries is not None:
            n_lim = min(int(limit_queries), len(rows_meta))
            rows_meta = rows_meta[:n_lim]
            candidates = candidates[:n_lim]
            depths = depths[:n_lim]

        topics = [r['topic'] for r in rows_meta]
        cand_hash = compute_candidates_hash(candidates)
        split_inputs[split] = {
            'rows_meta': rows_meta,
            'topics': topics,
            'candidates': candidates,
            'depths': depths,
            'candidates_hash': cand_hash,
        }
        needed_corpus_idx.update(int(x) for x in np.unique(candidates).tolist())

    dom_out = out_dir / domain
    raw_dir = dom_out / 'raw_embeddings'
    docs_raw_path = raw_dir / 'docs.npz'

    # Check if all target feature files (and raw files if save_raw) are already complete & aligned
    all_done = True
    for split in splits:
        feat_path = dom_out / f'{split}.npz'
        if not feat_path.exists():
            all_done = False
            break
        existing = np.load(feat_path)
        if (
            str(existing['candidates_hash']) != split_inputs[split]['candidates_hash']
            or existing['topics'].tolist() != split_inputs[split]['topics']
            or existing['features'].shape != (len(split_inputs[split]['topics']), split_inputs[split]['candidates'].shape[1], 14)
        ):
            all_done = False
            break
        if save_raw and not (raw_dir / f'{split}_queries.npz').exists():
            all_done = False
            break
    if save_raw and not docs_raw_path.exists():
        all_done = False

    if all_done and not recompute_features_only:
        print(f'[{domain}] already complete and hash-verified, skipping.', flush=True)
        return {
            'domain': domain,
            'skipped': True,
            'unique_docs': len(needed_corpus_idx),
            'elapsed_s': round(time.perf_counter() - t_dom, 2),
        }

    sorted_corpus_idx = np.asarray(sorted(needed_corpus_idx), dtype=np.int32)
    sorted_doc_ids = [doc_ids_all[int(i)] for i in sorted_corpus_idx.tolist()]

    # --- Step 1: Document chunk embeddings (domain-deduplicated across train+dev) ---
    doc_chunk_offsets = None
    doc_chunk_vectors = None
    if docs_raw_path.exists():
        loaded_docs = np.load(docs_raw_path)
        if (
            np.array_equal(loaded_docs['corpus_indices'].astype(np.int32), sorted_corpus_idx)
            and loaded_docs['chunk_vectors'].shape[1] == dimension
        ):
            doc_chunk_offsets = loaded_docs['chunk_offsets'].astype(np.int32)
            doc_chunk_vectors = loaded_docs['chunk_vectors'].astype(np.float16)
            print(
                f'[{domain}] reused cached doc embeddings: {len(sorted_corpus_idx)} docs, '
                f'{len(doc_chunk_vectors)} chunks',
                flush=True,
            )

    if doc_chunk_vectors is None:
        if recompute_features_only:
            raise FileNotFoundError(
                f'Cannot recompute features without cached doc embeddings: {docs_raw_path}'
            )
        doc_text_map = _load_corpus_subset(data_dir, domain, set(sorted_doc_ids))
        all_chunks = []
        offsets = [0]
        for did in sorted_doc_ids:
            chs = chunk_document(
                doc_text_map[did],
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
                max_chunks=max_chunks_per_doc,
            )
            all_chunks.extend(chs)
            offsets.append(len(all_chunks))
        doc_chunk_offsets = np.asarray(offsets, dtype=np.int32)
        print(
            f'[{domain}] encoding {len(sorted_corpus_idx)} unique docs ({len(all_chunks)} chunks)...',
            flush=True,
        )
        doc_chunk_vectors = encode_texts_batched(
            client=client,
            texts=all_chunks,
            text_type='document',
            instruct='',
            batch_size=batch_size,
            workers=workers,
            checkpoint_path=raw_dir / '.docs_ckpt.npz',
            label=f'{domain}:docs',
            price_rmb_per_million=price_rmb_per_million,
        )
        if save_raw:
            _atomic_savez(
                docs_raw_path,
                corpus_indices=sorted_corpus_idx,
                doc_ids=np.asarray(sorted_doc_ids),
                chunk_offsets=doc_chunk_offsets,
                chunk_vectors=doc_chunk_vectors,
                model=np.asarray(model),
                dimension=np.int32(dimension),
            )

    # --- Step 2: 7-view query embeddings & 14-dim Sidecar features per split ---
    split_stats = {}
    for split in splits:
        info = split_inputs[split]
        topics = info['topics']
        n_q = len(topics)
        q_raw_path = raw_dir / f'{split}_queries.npz'
        q_vectors = None
        q_valid = None

        if q_raw_path.exists():
            loaded_q = np.load(q_raw_path)
            if (
                loaded_q['topics'].tolist() == topics
                and loaded_q['views'].tolist() == list(QUERY_VIEWS)
                and loaded_q['vectors'].shape == (n_q, len(QUERY_VIEWS), dimension)
            ):
                q_vectors = loaded_q['vectors'].astype(np.float16)
                q_valid = loaded_q['valid_mask'].astype(bool)
                print(f'[{domain}:{split}] reused cached 7-view query embeddings ({n_q} queries)', flush=True)

        unique_q_texts_count = 0
        if q_vectors is None:
            if recompute_features_only:
                raise FileNotFoundError(
                    f'Cannot recompute features without cached query embeddings: {q_raw_path}'
                )
            raw_by_topic = _load_queries_by_topic(data_dir, domain, split)
            view_texts = [[None] * len(QUERY_VIEWS) for _ in range(n_q)]
            unique_texts = []
            text_to_uid = {}
            for qi, topic in enumerate(topics):
                row = raw_by_topic[topic]
                vmap = build_query_views(
                    row,
                    max_history_chars=max_history_chars,
                    max_asst_chars=max_asst_chars,
                )
                for vi, vname in enumerate(QUERY_VIEWS):
                    s = vmap[vname]
                    view_texts[qi][vi] = s
                    if s and s not in text_to_uid:
                        text_to_uid[s] = len(unique_texts)
                        unique_texts.append(s)

            unique_q_texts_count = len(unique_texts)
            print(
                f'[{domain}:{split}] encoding {unique_q_texts_count} unique query view strings '
                f'({n_q} queries x {len(QUERY_VIEWS)} views)...',
                flush=True,
            )
            uniq_vecs = encode_texts_batched(
                client=client,
                texts=unique_texts,
                text_type='query',
                instruct=instruct,
                batch_size=batch_size,
                workers=workers,
                checkpoint_path=raw_dir / f'.{split}_queries_ckpt.npz',
                label=f'{domain}:{split}:queries',
                price_rmb_per_million=price_rmb_per_million,
            )
            q_vectors = np.zeros((n_q, len(QUERY_VIEWS), dimension), dtype=np.float16)
            q_valid = np.zeros((n_q, len(QUERY_VIEWS)), dtype=bool)
            for qi in range(n_q):
                for vi in range(len(QUERY_VIEWS)):
                    s = view_texts[qi][vi]
                    if s:
                        q_vectors[qi, vi] = uniq_vecs[text_to_uid[s]]
                        q_valid[qi, vi] = True

            if save_raw:
                _atomic_savez(
                    q_raw_path,
                    topics=np.asarray(topics),
                    views=np.asarray(QUERY_VIEWS),
                    vectors=q_vectors,
                    valid_mask=q_valid,
                    model=np.asarray(model),
                    dimension=np.int32(dimension),
                    instruct=np.asarray(instruct),
                )

        # Compute 14-dim Sidecar features (strictly no labels)
        feats = compute_14_features(
            candidates=info['candidates'],
            depths=info['depths'],
            doc_corpus_indices=sorted_corpus_idx,
            doc_chunk_offsets=doc_chunk_offsets,
            doc_chunk_vectors=doc_chunk_vectors,
            query_vectors=q_vectors,
            query_valid_mask=q_valid,
        )
        _atomic_savez(
            dom_out / f'{split}.npz',
            features=feats,
            topics=np.asarray(topics),
            candidates_hash=np.asarray(info['candidates_hash']),
        )
        split_stats[split] = {
            'queries': n_q,
            'unique_query_strings': unique_q_texts_count,
            'feature_shape': list(feats.shape),
            'full_maxp_mean': round(float(feats[:, :, 0].mean()), 5) if n_q else 0.0,
            'full_maxp_max': round(float(feats[:, :, 0].max()), 5) if n_q else 0.0,
            'curr_maxp_mean': round(float(feats[:, :, 1].mean()), 5) if n_q else 0.0,
        }

    dom_tokens = (client.total_tokens - tok_before) if client is not None else 0
    elapsed = round(time.perf_counter() - t_dom, 2)
    print(
        f'[{domain}] done in {elapsed:.1f}s | unique_docs={len(sorted_corpus_idx)} '
        f'chunks={len(doc_chunk_vectors)} | api_tokens={dom_tokens:,}',
        flush=True,
    )
    return {
        'domain': domain,
        'skipped': False,
        'unique_docs': int(len(sorted_corpus_idx)),
        'doc_chunks': int(len(doc_chunk_vectors)),
        'api_tokens': int(dom_tokens),
        'elapsed_s': elapsed,
        'splits': split_stats,
    }


def resolve_data_dir(mlp_data_root: Path, explicit_data_dir: Path = None) -> Path:
    if explicit_data_dir is not None:
        return explicit_data_dir
    schema_path = mlp_data_root / 'schema.json'
    if schema_path.exists():
        try:
            schema = json.loads(schema_path.read_text(encoding='utf-8'))
            if schema.get('data_dir'):
                return Path(schema['data_dir'])
        except Exception:
            pass
    return C.DATA


def main():
    p = argparse.ArgumentParser(
        description='Extract DashScope Qwen3.7 embeddings & 14-dim Sidecar features for RETECO Track 2a.'
    )
    p.add_argument('--root', type=Path, default=Path('runs/mlp-v2'), help='MLP experiment root containing mlp_data/')
    p.add_argument('--data-dir', type=Path, default=None, help='Raw RETECO Track 2a dataset directory')
    p.add_argument('--domains', nargs='+', default=None, help='Domains to process (default: all 11)')
    p.add_argument('--splits', nargs='+', default=['train', 'dev'], choices=['train', 'dev'])
    p.add_argument('--model', default=DEFAULT_MODEL, help='DashScope embedding model name')
    p.add_argument('--dimension', type=int, default=None, help='Embedding output dimension')
    p.add_argument('--tag', default=None, help='Sidecar tag under <root>/extra_features/<tag>/')
    p.add_argument('--prefix', default=None, help='Feature name prefix (e.g. q37f or q37s)')
    p.add_argument('--out-dir', type=Path, default=None, help='Explicit output directory override')
    p.add_argument('--endpoint', default=DEFAULT_ENDPOINT, help='DashScope native embedding endpoint URL')
    p.add_argument('--instruct', default=DEFAULT_INSTRUCT, help='English retrieval instruction for query encoding')
    p.add_argument('--max-chunk-chars', type=int, default=6000)
    p.add_argument('--overlap-chars', type=int, default=500)
    p.add_argument('--max-chunks-per-doc', type=int, default=2)
    p.add_argument('--max-history-chars', type=int, default=12000)
    p.add_argument('--max-asst-chars', type=int, default=8000)
    p.add_argument('--batch-size', type=int, default=20, help='Texts per API call (max 20)')
    p.add_argument('--workers', type=int, default=8, help='Concurrent HTTP worker threads')
    p.add_argument('--rpm', type=float, default=1200.0, help='Client-side requests/min cap')
    p.add_argument('--tpm', type=float, default=800_000.0, help='Client-side estimated tokens/min cap')
    p.add_argument('--timeout', type=float, default=60.0)
    p.add_argument('--max-retries', type=int, default=6)
    p.add_argument('--no-save-raw', action='store_true', help='Do not persist raw float16 embedding vectors')
    p.add_argument(
        '--recompute-features-only',
        action='store_true',
        help='Offline mode: recompute 14-dim .npz features from existing raw_embeddings/ without API calls',
    )
    p.add_argument('--dry-run-domain', default=None, help='Run a small sanity check on a single domain')
    p.add_argument('--limit-queries', type=int, default=None, help='Limit queries per split (for dry-run)')
    args = p.parse_args()

    defaults = MODEL_DEFAULTS.get(args.model, {
        'dimension': 1024,
        'tag': re.sub(r'[^a-z0-9_]+', '_', args.model.lower()).strip('_'),
        'prefix': 'emb',
        'price_rmb_per_million': 0.125,
    })
    dimension = args.dimension or defaults['dimension']
    tag = args.tag or defaults['tag']
    prefix = args.prefix or defaults['prefix']
    save_raw = not args.no_save_raw

    mlp_data_root = args.root / 'mlp_data'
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
        client = DashScopeEmbeddingClient(
            api_key=api_key,
            model=args.model,
            dimension=dimension,
            endpoint=args.endpoint,
            timeout=args.timeout,
            max_retries=args.max_retries,
            rpm=args.rpm,
            tpm=args.tpm,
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
    price_pm = float(defaults['price_rmb_per_million'])
    for dom_idx, dom in enumerate(domains, 1):
        print(f'\n=== [{dom_idx}/{len(domains)}] domain: {dom} ===', flush=True)
        stat = extract_domain(
            domain=dom,
            mlp_data_root=mlp_data_root,
            data_dir=data_dir,
            out_dir=out_dir,
            splits=args.splits,
            client=client,
            model=args.model,
            dimension=dimension,
            instruct=args.instruct,
            prefix=prefix,
            max_chunk_chars=args.max_chunk_chars,
            overlap_chars=args.overlap_chars,
            max_chunks_per_doc=args.max_chunks_per_doc,
            max_history_chars=args.max_history_chars,
            max_asst_chars=args.max_asst_chars,
            batch_size=args.batch_size,
            workers=args.workers,
            save_raw=save_raw,
            recompute_features_only=args.recompute_features_only,
            limit_queries=limit_queries,
            price_rmb_per_million=price_pm,
        )
        if stat.get('skipped') and dom in prev_domain_stats:
            domain_stats[dom] = prev_domain_stats[dom]
        else:
            domain_stats[dom] = stat

    run_tokens = client.total_tokens if client is not None else 0
    run_requests = client.total_requests if client is not None else 0
    run_skipped = getattr(client, 'skipped_items', 0) if client is not None else 0
    total_tokens = prev_tokens + run_tokens
    total_requests = prev_requests + run_requests
    est_cost_rmb = total_tokens / 1_000_000.0 * float(defaults['price_rmb_per_million'])

    schema = build_sidecar_schema(prefix)
    meta = {
        'tag': tag,
        'prefix': prefix,
        'model': args.model,
        'dimension': dimension,
        'instruct': args.instruct,
        'endpoint': args.endpoint,
        'views': list(QUERY_VIEWS),
        'save_raw': save_raw,
        'max_chunk_chars': args.max_chunk_chars,
        'overlap_chars': args.overlap_chars,
        'max_chunks_per_doc': args.max_chunks_per_doc,
        'dry_run': bool(args.dry_run_domain),
        'limit_queries': limit_queries,
        'splits': list(args.splits),
        'domains': list(domains),
        'last_run_api_requests': run_requests,
        'last_run_api_tokens': run_tokens,
        'last_run_skipped_items': run_skipped,
        'total_api_requests': total_requests,
        'total_api_tokens': total_tokens,
        'estimated_cost_rmb': round(est_cost_rmb, 4),
        'elapsed_s': round(time.perf_counter() - t_all, 2),
        'domain_stats': domain_stats,
        **schema,
    }
    C.dump(meta_path, meta)

    print(
        f'\n[done] saved to {out_dir} | run_requests={run_requests:,} | '
        f'run_tokens={run_tokens:,} | cumulative_tokens={total_tokens:,} | '
        f'skipped_items={run_skipped} | est_cost=¥{est_cost_rmb:.4f} | '
        f'elapsed={meta["elapsed_s"]:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
