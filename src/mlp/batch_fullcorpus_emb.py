#!/usr/bin/env python3
"""Alibaba Cloud Bailian (DashScope) Batch API (50% off) Full-Corpus Embedding Pipeline.

Completes full-corpus (507,141 docs) vector indexing for RETECO Track 2a using
`qwen3.7-text-embedding-flash` (1024-dim) via DashScope's OpenAI-compatible Batch API
(`/compatible-mode/v1/files` + `/compatible-mode/v1/batches`, ¥0.063 / million tokens):

  1. `prepare`        — Reuses all 68,448 already-encoded docs from `q37_emb_flash`,
                        chunks only the remaining ~438,693 docs, and writes Batch JSONL
                        shards (<= 40,000 lines & <= 200 MB per shard) + `state.json`.
  2. `submit`         — Idempotently uploads pending JSONL shards and creates Batch jobs
                        (never double-submits; persists `state.json` after every step).
  3. `status`         — Polls all submitted Batch jobs and prints live progress & cost.
  4. `download-merge` — Downloads completed outputs, streams into L2-normalized `float16`,
                        and merges with cached 68k docs into complete per-domain
                        `index/<domain>/full_docs.npz` (aligned 1-to-1 with `documents.jsonl`).
  5. `run`            — One-click end-to-end pipeline (prepare -> submit -> poll -> merge).
                        Safe to Ctrl+C or turn off PC while jobs run in the cloud;
                        re-running resumes from `state.json` with zero duplicate charges.

Usage (from repo root):
    # 1) Tiny dry-run on `drones` (20 new docs + 3 overlap docs to verify Batch == Native vectors!)
    .venv-mlp/bin/python src/mlp/batch_fullcorpus_emb.py run --dry-run-domain drones --limit-docs 20

    # 2) Full 11-domain one-click run (interrupt-safe; ~¥8.5 total)
    .venv-mlp/bin/python src/mlp/batch_fullcorpus_emb.py run
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
import numpy as np

import common.base as C
from mlp.extract_bailian_emb import (
    DEFAULT_MODEL,
    MODEL_DEFAULTS,
    _atomic_savez,
    chunk_document,
    l2_normalize,
    resolve_data_dir,
)

DEFAULT_COMPAT_BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
BATCH_PRICE_FACTOR = 0.5  # Batch offline API is 50% of real-time price (¥0.0625 / M tok for flash)
TERMINAL_STATUSES = frozenset({'completed', 'failed', 'expired', 'cancelled'})
ACTIVE_STATUSES = frozenset({'validating', 'in_progress', 'finalizing', 'cancelling'})


def make_custom_id(domain: str, corpus_idx: int, chunk_idx: int, is_verify: bool = False) -> str:
    tag = 'v' if is_verify else 'd'
    return f'{tag}:{domain}:{corpus_idx}:{chunk_idx}'


def parse_custom_id(custom_id: str) -> tuple:
    parts = custom_id.split(':')
    if len(parts) != 4 or parts[0] not in ('d', 'v'):
        raise ValueError(f'Unexpected custom_id format: {custom_id}')
    return parts[0] == 'v', parts[1], int(parts[2]), int(parts[3])


def _load_existing_domain_doc_ids(emb_dir: Path, domain: str) -> dict:
    """Load already-encoded doc_ids from `q37_emb_flash/<domain>/raw_embeddings/docs.npz`.

    Returns dict: doc_id -> (chunk_vectors float16 [n_ch, D]).
    """
    path = emb_dir / domain / 'raw_embeddings' / 'docs.npz'
    if not path.exists():
        return {}
    npz = np.load(path)
    doc_ids = npz['doc_ids'].tolist()
    offsets = npz['chunk_offsets'].astype(np.int64)
    vecs = npz['chunk_vectors'].astype(np.float16)
    cached = {}
    for i, did in enumerate(doc_ids):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        cached[str(did)] = vecs[lo:hi]
    return cached


def _iter_corpus_docs(data_dir: Path, domain: str):
    path = data_dir / domain / 'documents.jsonl'
    with path.open(encoding='utf-8') as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            yield idx, str(r['doc_id']), str(r.get('content') or '')


def prepare_batch_shards(
    root: Path,
    data_dir: Path,
    domains: list,
    emb_dir: Path,
    work_dir: Path,
    model: str = DEFAULT_MODEL,
    dimension: int = 1024,
    max_chunk_chars: int = 6000,
    overlap_chars: int = 500,
    max_chunks_per_doc: int = 2,
    max_lines_per_shard: int = 40_000,
    max_bytes_per_shard: int = 180 * 1024 * 1024,
    limit_docs: int = None,
    verify_overlap_docs: int = 0,
) -> dict:
    """Generate Batch API JSONL shards for all un-encoded corpus documents and initialize state.json."""
    state_path = work_dir / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('prepared'):
            print(
                f'[prepare] existing state.json found ({len(state["shards"])} shards), '
                'skipping shard regeneration to preserve submitted batch IDs.',
                flush=True,
            )
            return state

    shards_dir = work_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / 'outputs').mkdir(parents=True, exist_ok=True)
    (work_dir / 'index').mkdir(parents=True, exist_ok=True)

    shards = []
    domain_summary = {}
    total_corpus_docs = 0
    total_reused_docs = 0
    total_new_docs = 0
    total_new_chunks = 0
    total_est_tokens = 0

    for dom in domains:
        cached = _load_existing_domain_doc_ids(emb_dir, dom)
        part_idx = 0
        cur_lines = 0
        cur_bytes = 0
        cur_fh = None
        cur_path = None
        dom_shards = []

        def _open_next_shard():
            nonlocal part_idx, cur_lines, cur_bytes, cur_fh, cur_path
            if cur_fh is not None:
                cur_fh.close()
                dom_shards.append({
                    'shard_id': cur_path.stem,
                    'domain': dom,
                    'jsonl_path': str(cur_path),
                    'lines': cur_lines,
                    'bytes': cur_bytes,
                    'input_file_id': None,
                    'batch_id': None,
                    'status': 'prepared',
                    'output_file_id': None,
                    'error_file_id': None,
                    'request_counts': {},
                    'usage_tokens': 0,
                    'downloaded': False,
                })
            cur_path = shards_dir / f'{dom}_part{part_idx:02d}.jsonl'
            part_idx += 1
            cur_lines = 0
            cur_bytes = 0
            cur_fh = cur_path.open('w', encoding='utf-8')

        def _write_line(custom_id: str, text: str):
            nonlocal cur_lines, cur_bytes, total_est_tokens
            rec = {
                'custom_id': custom_id,
                'method': 'POST',
                'url': '/v1/embeddings',
                'body': {
                    'model': model,
                    'input': text,
                    'dimensions': dimension,
                },
            }
            line_str = json.dumps(rec, ensure_ascii=False) + '\n'
            line_b = len(line_str.encode('utf-8'))
            if cur_fh is None or cur_lines >= max_lines_per_shard or (cur_bytes + line_b) > max_bytes_per_shard:
                _open_next_shard()
            cur_fh.write(line_str)
            cur_lines += 1
            cur_bytes += line_b
            total_est_tokens += max(1, len(text) // 3)

        dom_total = 0
        dom_reused = 0
        dom_new = 0
        dom_new_chunks = 0
        dom_verify = 0

        for corpus_idx, did, content in _iter_corpus_docs(data_dir, dom):
            dom_total += 1
            if did in cached:
                dom_reused += 1
                # In dry-run mode, optionally re-encode a few already-cached docs to verify Batch == Native space
                if dom_verify < verify_overlap_docs and len(cached[did]) > 0:
                    chs = chunk_document(
                        content,
                        max_chunk_chars=max_chunk_chars,
                        overlap_chars=overlap_chars,
                        max_chunks=max_chunks_per_doc,
                    )
                    if len(chs) == len(cached[did]):
                        for ci, ch in enumerate(chs):
                            _write_line(make_custom_id(dom, corpus_idx, ci, is_verify=True), ch)
                        dom_verify += 1
                continue

            if limit_docs is not None and dom_new >= int(limit_docs):
                continue

            chs = chunk_document(
                content,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
                max_chunks=max_chunks_per_doc,
            )
            dom_new += 1
            for ci, ch in enumerate(chs):
                _write_line(make_custom_id(dom, corpus_idx, ci, is_verify=False), ch)
                dom_new_chunks += 1

        if cur_fh is not None and cur_lines > 0:
            cur_fh.close()
            dom_shards.append({
                'shard_id': cur_path.stem,
                'domain': dom,
                'jsonl_path': str(cur_path),
                'lines': cur_lines,
                'bytes': cur_bytes,
                'input_file_id': None,
                'batch_id': None,
                'status': 'prepared',
                'output_file_id': None,
                'error_file_id': None,
                'request_counts': {},
                'usage_tokens': 0,
                'downloaded': False,
            })
        elif cur_fh is not None:
            cur_fh.close()
            cur_path.unlink(missing_ok=True)

        shards.extend(dom_shards)
        total_corpus_docs += dom_total
        total_reused_docs += dom_reused
        total_new_docs += dom_new
        total_new_chunks += dom_new_chunks
        domain_summary[dom] = {
            'corpus_docs': dom_total,
            'reused_cached_docs': dom_reused,
            'new_docs': dom_new,
            'new_chunks': dom_new_chunks,
            'verify_overlap_docs': dom_verify,
            'shards': [s['shard_id'] for s in dom_shards],
            'merged': False,
        }
        print(
            f'[prepare:{dom:18s}] corpus={dom_total:6d} | reused={dom_reused:5d} | '
            f'new={dom_new:6d} ({dom_new_chunks:6d} chunks, {len(dom_shards)} shard(s))',
            flush=True,
        )

    defaults = MODEL_DEFAULTS.get(model, {'price_rmb_per_million': 0.125})
    batch_price_pm = float(defaults['price_rmb_per_million']) * BATCH_PRICE_FACTOR
    est_cost_rmb = total_est_tokens / 1_000_000.0 * batch_price_pm

    state = {
        'prepared': True,
        'model': model,
        'dimension': dimension,
        'emb_dir': str(emb_dir),
        'data_dir': str(data_dir),
        'max_chunk_chars': max_chunk_chars,
        'overlap_chars': overlap_chars,
        'max_chunks_per_doc': max_chunks_per_doc,
        'limit_docs': limit_docs,
        'batch_price_rmb_per_million': batch_price_pm,
        'totals': {
            'corpus_docs': total_corpus_docs,
            'reused_docs': total_reused_docs,
            'new_docs': total_new_docs,
            'new_chunks': total_new_chunks,
            'shards': len(shards),
            'est_tokens': total_est_tokens,
            'est_cost_rmb': round(est_cost_rmb, 4),
        },
        'domains': domain_summary,
        'shards': shards,
    }
    C.dump(state_path, state)
    print(
        f'\n[prepare done] total_corpus={total_corpus_docs:,} | reused={total_reused_docs:,} | '
        f'new_docs={total_new_docs:,} ({total_new_chunks:,} chunks across {len(shards)} shards) | '
        f'est_tokens≈{total_est_tokens:,} | est_batch_cost≈¥{est_cost_rmb:.2f}',
        flush=True,
    )
    return state


class DashScopeBatchClient:
    """Zero-dependency HTTP client for DashScope OpenAI-compatible Files & Batches API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_COMPAT_BASE_URL,
        timeout: float = 180.0,
        max_retries: int = 5,
    ):
        if not api_key:
            raise ValueError('DASHSCOPE_API_KEY is empty. Export DASHSCOPE_API_KEY before running.')
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)

    def _request_json(self, method: str, path: str, body_bytes: bytes = None, content_type: str = 'application/json') -> dict:
        url = f'{self.base_url}{path}'
        headers = {'Authorization': f'Bearer {self.api_key}'}
        if body_bytes is not None:
            headers['Content-Type'] = content_type

        last_err = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                err_body = ''
                try:
                    err_body = e.read().decode('utf-8', errors='replace')
                except Exception:
                    pass
                if e.code in (400, 401, 403, 404, 422):
                    raise RuntimeError(f'Batch API HTTP {e.code} ({method} {path}): {err_body[:600]}') from e
                last_err = RuntimeError(f'Batch API HTTP {e.code} ({method} {path}): {err_body[:400]}')
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, json.JSONDecodeError, OSError) as e:
                last_err = e

            if attempt < self.max_retries:
                time.sleep(min(2.0 ** attempt, 30.0) + random.uniform(0.1, 0.6))

        raise RuntimeError(f'Batch API failed after retries ({method} {path}): {last_err}')

    def upload_file(self, jsonl_path: Path) -> str:
        """Upload a JSONL file with purpose=batch using streaming multipart/form-data."""
        boundary = f'----BailianBatch{uuid.uuid4().hex}'
        filename = jsonl_path.name
        prefix = (
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="purpose"\r\n\r\n'
            f'batch\r\n'
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f'Content-Type: application/jsonl\r\n\r\n'
        ).encode('utf-8')
        suffix = f'\r\n--{boundary}--\r\n'.encode('utf-8')
        file_bytes = jsonl_path.read_bytes()
        body = prefix + file_bytes + suffix
        resp = self._request_json(
            'POST',
            '/files',
            body_bytes=body,
            content_type=f'multipart/form-data; boundary={boundary}',
        )
        file_id = resp.get('id')
        if not file_id:
            raise RuntimeError(f'Upload response missing file id: {resp}')
        return str(file_id)

    def create_batch(self, input_file_id: str, completion_window: str = '24h') -> dict:
        payload = json.dumps({
            'input_file_id': input_file_id,
            'endpoint': '/v1/embeddings',
            'completion_window': completion_window,
        }).encode('utf-8')
        return self._request_json('POST', '/batches', body_bytes=payload)

    def get_batch(self, batch_id: str) -> dict:
        return self._request_json('GET', f'/batches/{batch_id}')

    def download_file_content(self, file_id: str, dest_path: Path, label: str = ''):
        """Stream file content to disk atomically with gzip support and live MB/s progress."""
        url = f'{self.base_url}/files/{file_id}/content'
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept-Encoding': 'gzip',
        }
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_name(dest_path.name + '.tmp')
        tag = label or dest_path.stem

        last_err = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, headers=headers, method='GET')
            t0 = time.perf_counter()
            last_log = t0
            wire_bytes = 0
            out_bytes = 0
            try:
                with urllib.request.urlopen(req, timeout=max(self.timeout, 300.0)) as resp:
                    is_gzip = (resp.headers.get('Content-Encoding') or '').lower() == 'gzip'
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gzip else None
                    total_len = resp.headers.get('Content-Length')
                    total_mb = (int(total_len) / 1e6) if (total_len and total_len.isdigit()) else None
                    with tmp.open('wb') as out_f:
                        while True:
                            chunk = resp.read(512 * 1024)
                            if not chunk:
                                break
                            wire_bytes += len(chunk)
                            if decomp is not None:
                                data = decomp.decompress(chunk)
                                if data:
                                    out_f.write(data)
                                    out_bytes += len(data)
                            else:
                                out_f.write(chunk)
                                out_bytes += len(chunk)
                            now = time.perf_counter()
                            if (now - last_log) >= 8.0:
                                rate_kb = (wire_bytes / 1024.0) / max(now - t0, 1e-6)
                                pct_s = f'/{total_mb:.1f}MB' if total_mb else ''
                                gz_s = ' [gzip]' if is_gzip else ''
                                print(
                                    f'  [dl:{tag}] {wire_bytes / 1e6:.1f}MB{pct_s} '
                                    f'({rate_kb / 1024.0:.2f} MB/s){gz_s}',
                                    flush=True,
                                )
                                last_log = now
                        if decomp is not None:
                            tail = decomp.flush()
                            if tail:
                                out_f.write(tail)
                                out_bytes += len(tail)
                tmp.replace(dest_path)
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f'  [dl-done:{tag}] {out_bytes / 1e6:.1f}MB '
                    f'(wire {wire_bytes / 1e6:.1f}MB in {dt:.1f}s, {wire_bytes / 1e6 / dt:.2f} MB/s)',
                    flush=True,
                )
                return
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, zlib.error) as e:
                last_err = e
                tmp.unlink(missing_ok=True)
            if attempt < self.max_retries:
                time.sleep(min(2.0 ** attempt, 30.0) + random.uniform(0.1, 0.6))
        raise RuntimeError(f'Failed to download file {file_id}: {last_err}')


def submit_pending_shards(
    client,
    work_dir: Path,
    state: dict,
    max_active_batches: int = 6,
    completion_window: str = '24h',
) -> int:
    """Idempotently upload & submit pending shards up to `max_active_batches` concurrent jobs."""
    state_path = work_dir / 'state.json'
    active_count = sum(1 for s in state['shards'] if s.get('batch_id') and s.get('status') in ACTIVE_STATUSES)
    submitted_now = 0

    for s in state['shards']:
        if s.get('batch_id') and s.get('status') not in ('failed', 'expired', 'cancelled'):
            continue
        if active_count >= max_active_batches:
            break

        jsonl_path = Path(s['jsonl_path'])
        if not s.get('input_file_id'):
            print(
                f'[upload] {s["shard_id"]} ({s["lines"]:,} lines, {s["bytes"] / 1e6:.1f} MB)...',
                flush=True,
            )
            s['input_file_id'] = client.upload_file(jsonl_path)
            s['status'] = 'uploaded'
            C.dump(state_path, state)

        print(f'[submit] {s["shard_id"]} (file={s["input_file_id"]})...', flush=True)
        resp = client.create_batch(s['input_file_id'], completion_window=completion_window)
        s['batch_id'] = str(resp['id'])
        s['status'] = str(resp.get('status', 'validating'))
        s['request_counts'] = resp.get('request_counts') or {}
        C.dump(state_path, state)

        active_count += 1
        submitted_now += 1
        print(f'  -> batch_id={s["batch_id"]} status={s["status"]}', flush=True)

    return submitted_now


def poll_batches(client, work_dir: Path, state: dict) -> dict:
    """Refresh status for all submitted non-terminal batches and print a compact summary."""
    state_path = work_dir / 'state.json'
    for s in state['shards']:
        if not s.get('batch_id'):
            continue
        if s.get('status') in TERMINAL_STATUSES and (s.get('output_file_id') or s.get('status') != 'completed'):
            continue
        resp = client.get_batch(s['batch_id'])
        s['status'] = str(resp.get('status', s['status']))
        s['request_counts'] = resp.get('request_counts') or {}
        if resp.get('output_file_id'):
            s['output_file_id'] = str(resp['output_file_id'])
        if resp.get('error_file_id'):
            s['error_file_id'] = str(resp['error_file_id'])
    C.dump(state_path, state)

    counts = {'prepared': 0, 'active': 0, 'completed': 0, 'failed': 0}
    done_lines = 0
    total_lines = 0
    for s in state['shards']:
        total_lines += int(s['lines'])
        st = s.get('status', 'prepared')
        rc = s.get('request_counts') or {}
        comp = int(rc.get('completed', s['lines'] if st == 'completed' else 0))
        done_lines += comp
        if st == 'completed':
            counts['completed'] += 1
        elif st in ACTIVE_STATUSES:
            counts['active'] += 1
        elif st in ('failed', 'expired', 'cancelled'):
            counts['failed'] += 1
        else:
            counts['prepared'] += 1

    pct = 100.0 * done_lines / max(total_lines, 1)
    now_str = time.strftime('%H:%M:%S')
    active_desc = ', '.join(
        f'{s["shard_id"]}:{s.get("status")}({int((s.get("request_counts") or {}).get("completed", 0))}/{s["lines"]})'
        for s in state['shards']
        if s.get('status') in ACTIVE_STATUSES
    )
    extra = f' | {active_desc}' if active_desc else ''
    print(
        f'[{now_str} status] shards: completed={counts["completed"]}/{len(state["shards"])} '
        f'active={counts["active"]} pending={counts["prepared"]} failed={counts["failed"]} | '
        f'lines={done_lines:,}/{total_lines:,} ({pct:.1f}%){extra}',
        flush=True,
    )
    return counts


def parse_batch_output_jsonl(output_path: Path, dimension: int) -> tuple:
    """Stream-parse a DashScope Batch output JSONL file.

    Returns:
      vectors_by_key: dict[(domain, corpus_idx, chunk_idx)] -> float16[D] (L2-normalized)
      verify_by_key:  dict[(domain, corpus_idx, chunk_idx)] -> float16[D] (for dry-run equivalence check)
      total_tokens:   int
      failed_count:   int
    """
    vectors_by_key = {}
    verify_by_key = {}
    total_tokens = 0
    failed_count = 0

    with output_path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj.get('custom_id')
            if not cid:
                failed_count += 1
                continue
            is_verify, dom, corpus_idx, chunk_idx = parse_custom_id(cid)
            resp = obj.get('response') or {}
            status_code = int(resp.get('status_code', 0))
            body = resp.get('body') or {}
            data_items = body.get('data') or []
            if status_code != 200 or not data_items or 'embedding' not in data_items[0]:
                failed_count += 1
                continue
            emb = np.asarray(data_items[0]['embedding'], dtype=np.float32)
            if emb.shape != (dimension,) or not np.isfinite(emb).all():
                failed_count += 1
                continue
            vec_f16 = l2_normalize(emb[None, :])[0].astype(np.float16)
            usage = body.get('usage') or {}
            total_tokens += int(usage.get('total_tokens', 0))
            key = (dom, corpus_idx, chunk_idx)
            if is_verify:
                verify_by_key[key] = vec_f16
            else:
                vectors_by_key[key] = vec_f16

    return vectors_by_key, verify_by_key, total_tokens, failed_count


def download_and_merge_completed_domains(
    client,
    work_dir: Path,
    state: dict,
    cleanup_jsonl: bool = False,
    verify_min_cos: float = 0.95,
    download_workers: int = 6,
) -> list:
    """Download outputs concurrently for completed domains and merge with cached 68k docs into full_docs.npz."""
    state_path = work_dir / 'state.json'
    out_dir = work_dir / 'outputs'
    index_root = work_dir / 'index'
    emb_dir = Path(state['emb_dir'])
    data_dir = Path(state['data_dir'])
    dimension = int(state['dimension'])
    model = state['model']
    is_dryrun = state.get('limit_docs') is not None
    shard_by_id = {s['shard_id']: s for s in state['shards']}

    # Step 1: Identify all ready domains and download all missing output shards concurrently!
    ready_domains = []
    pending_downloads = []
    for dom, dinfo in state['domains'].items():
        if dinfo.get('merged'):
            continue
        dom_shards = [shard_by_id[sid] for sid in dinfo['shards']]
        if not all(s.get('status') == 'completed' for s in dom_shards):
            continue
        ready_domains.append((dom, dinfo, dom_shards))
        for s in dom_shards:
            out_path = out_dir / f'{s["shard_id"]}_out.jsonl'
            if not s.get('downloaded') or not out_path.exists():
                if not s.get('output_file_id'):
                    raise RuntimeError(f'Completed shard {s["shard_id"]} missing output_file_id')
                pending_downloads.append((s, out_path))

    if pending_downloads:
        state_lock = threading.Lock()
        n_workers = max(1, min(int(download_workers), len(pending_downloads)))
        print(
            f'[download] fetching {len(pending_downloads)} shard(s) concurrently (workers={n_workers})...',
            flush=True,
        )

        def _dl_shard(s_obj, dst: Path):
            print(f'[download-start] {s_obj["shard_id"]} (file={s_obj["output_file_id"]})', flush=True)
            try:
                client.download_file_content(s_obj['output_file_id'], dst, label=s_obj['shard_id'])
            except TypeError:
                client.download_file_content(s_obj['output_file_id'], dst)
            if s_obj.get('error_file_id'):
                err_path = out_dir / f'{s_obj["shard_id"]}_err.jsonl'
                try:
                    client.download_file_content(s_obj['error_file_id'], err_path, label=f'{s_obj["shard_id"]}_err')
                except TypeError:
                    client.download_file_content(s_obj['error_file_id'], err_path)
            with state_lock:
                s_obj['downloaded'] = True
                C.dump(state_path, state)
            return s_obj['shard_id']

        if n_workers <= 1:
            for s_obj, dst in pending_downloads:
                _dl_shard(s_obj, dst)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(_dl_shard, s_obj, dst) for s_obj, dst in pending_downloads]
                for fut in as_completed(futs):
                    fut.result()

    merged_now = []
    for dom, dinfo, dom_shards in ready_domains:

        # 2) Stream-parse all output shards for this domain
        batch_vecs = {}
        verify_vecs = {}
        dom_tokens = 0
        dom_failed = 0
        for s in dom_shards:
            out_path = out_dir / f'{s["shard_id"]}_out.jsonl'
            bv, vv, tok, fail = parse_batch_output_jsonl(out_path, dimension=dimension)
            batch_vecs.update(bv)
            verify_vecs.update(vv)
            s['usage_tokens'] = tok
            dom_tokens += tok
            dom_failed += fail

        # 3) Verify Batch vs Native vector-space equivalence when overlap docs were included
        cached = _load_existing_domain_doc_ids(emb_dir, dom)
        if verify_vecs:
            # Build corpus_idx -> doc_id lookup
            idx_to_did = {ci: did for ci, did, _ in _iter_corpus_docs(data_dir, dom)}
            cos_vals = []
            for (v_dom, cidx, ch_i), bvec in verify_vecs.items():
                if v_dom != dom:
                    continue
                did = idx_to_did[cidx]
                if did in cached and ch_i < len(cached[did]):
                    nvec = cached[did][ch_i].astype(np.float32)
                    cos = float(np.dot(bvec.astype(np.float32), nvec))
                    cos_vals.append(cos)
            if cos_vals:
                min_cos = min(cos_vals)
                print(
                    f'[verify:{dom}] Batch vs Native equivalence on {len(cos_vals)} overlap chunks: '
                    f'min_cos={min_cos:.6f}, mean_cos={float(np.mean(cos_vals)):.6f}',
                    flush=True,
                )
                dinfo['verify_min_cos'] = round(min_cos, 6)
                if min_cos < verify_min_cos:
                    raise RuntimeError(
                        f'Batch vs Native vector mismatch (min_cos={min_cos:.4f} < {verify_min_cos:.2f})! '
                        'Aborting merge to prevent mixing incompatible vector spaces.'
                    )

        # 4) Merge cached 68k vectors + newly batch-encoded vectors into complete full_docs.npz
        doc_ids_out = []
        chunk_offsets = [0]
        vec_list = []
        valid_list = []
        reused_docs = 0
        new_encoded_docs = 0
        missing_docs = 0

        for corpus_idx, did, content in _iter_corpus_docs(data_dir, dom):
            if did in cached:
                arr = cached[did]
                for row_v in arr:
                    vec_list.append(row_v)
                    valid_list.append(bool(np.linalg.norm(row_v.astype(np.float32)) > 0.5))
                chunk_offsets.append(len(vec_list))
                doc_ids_out.append(did)
                reused_docs += 1
                continue

            # Gather chunks from batch_vecs
            found_chunks = []
            ch_i = 0
            while (dom, corpus_idx, ch_i) in batch_vecs:
                found_chunks.append(batch_vecs[(dom, corpus_idx, ch_i)])
                ch_i += 1

            if found_chunks:
                for row_v in found_chunks:
                    vec_list.append(row_v)
                    valid_list.append(True)
                chunk_offsets.append(len(vec_list))
                doc_ids_out.append(did)
                new_encoded_docs += 1
            else:
                if not is_dryrun:
                    # Empty doc or single doc rejected by content moderation -> zero vector placeholder
                    vec_list.append(np.zeros(dimension, dtype=np.float16))
                    valid_list.append(False)
                    chunk_offsets.append(len(vec_list))
                    doc_ids_out.append(did)
                    missing_docs += 1

        chunk_vectors = (
            np.stack(vec_list, axis=0).astype(np.float16)
            if vec_list
            else np.zeros((0, dimension), dtype=np.float16)
        )
        valid_mask = np.asarray(valid_list, dtype=bool)
        offsets_arr = np.asarray(chunk_offsets, dtype=np.int32)

        idx_path = index_root / dom / 'full_docs.npz'
        _atomic_savez(
            idx_path,
            doc_ids=np.asarray(doc_ids_out),
            chunk_offsets=offsets_arr,
            chunk_vectors=chunk_vectors,
            valid_mask=valid_mask,
            model=np.asarray(model),
            dimension=np.int32(dimension),
        )

        if cleanup_jsonl:
            for s in dom_shards:
                (out_dir / f'{s["shard_id"]}_out.jsonl').unlink(missing_ok=True)
                Path(s['jsonl_path']).unlink(missing_ok=True)

        dinfo['merged'] = True
        dinfo['merged_docs'] = len(doc_ids_out)
        dinfo['merged_chunks'] = int(len(chunk_vectors))
        dinfo['merged_reused_docs'] = reused_docs
        dinfo['merged_new_docs'] = new_encoded_docs
        dinfo['merged_missing_or_empty_docs'] = missing_docs
        dinfo['usage_tokens'] = dom_tokens
        dinfo['failed_lines'] = dom_failed
        C.dump(state_path, state)
        merged_now.append(dom)

        price_pm = float(state.get('batch_price_rmb_per_million', 0.0625))
        print(
            f'[merged:{dom}] docs={len(doc_ids_out):,} (reused={reused_docs:,} + new={new_encoded_docs:,}, '
            f'empty/failed={missing_docs}) | chunks={len(chunk_vectors):,} | '
            f'tokens={dom_tokens:,} (¥{dom_tokens / 1e6 * price_pm:.4f}) -> {idx_path}',
            flush=True,
        )

    return merged_now


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add_common(sp):
        sp.add_argument('--root', type=Path, default=Path('runs/mlp-v2'))
        sp.add_argument('--emb-tag', default='q37_emb_flash', help='Existing partial embedding tag to reuse')
        sp.add_argument('--data-dir', type=Path, default=None)
        sp.add_argument('--domains', nargs='+', default=None)
        sp.add_argument('--model', default=DEFAULT_MODEL)
        sp.add_argument('--dimension', type=int, default=1024)
        sp.add_argument('--base-url', default=DEFAULT_COMPAT_BASE_URL)
        sp.add_argument('--work-dir', type=Path, default=None)
        sp.add_argument('--dry-run-domain', default=None, help='Tiny sanity test on one domain')
        sp.add_argument('--limit-docs', type=int, default=None, help='Max new docs per domain (for dry-run)')
        sp.add_argument('--verify-overlap-docs', type=int, default=None, help='Overlap docs to verify Batch==Native')

    for cmd_name in ('prepare', 'submit', 'status', 'download-merge', 'run'):
        sp = sub.add_parser(cmd_name)
        add_common(sp)
        if cmd_name in ('prepare', 'run'):
            sp.add_argument('--max-lines-per-shard', type=int, default=40_000)
            sp.add_argument('--max-chunk-chars', type=int, default=6000)
            sp.add_argument('--overlap-chars', type=int, default=500)
            sp.add_argument('--max-chunks-per-doc', type=int, default=2)
        if cmd_name in ('submit', 'run'):
            sp.add_argument('--max-active-batches', type=int, default=6)
            sp.add_argument('--completion-window', default='24h')
        if cmd_name in ('download-merge', 'run'):
            sp.add_argument('--cleanup-jsonl', action='store_true', help='Delete JSONL shards/outputs after merge')
            sp.add_argument('--verify-min-cos', type=float, default=0.95, help='Minimum Batch vs Native cosine threshold')
            sp.add_argument('--download-workers', type=int, default=6, help='Concurrent shard download threads')
        if cmd_name == 'run':
            sp.add_argument('--poll-interval', type=int, default=30, help='Seconds between status polls')

    args = p.parse_args()
    emb_dir = args.root / 'extra_features' / args.emb_tag
    data_dir = resolve_data_dir(args.root / 'mlp_data', args.data_dir)

    if args.dry_run_domain:
        domains = [args.dry_run_domain]
        limit_docs = args.limit_docs if args.limit_docs is not None else 20
        verify_overlap = args.verify_overlap_docs if args.verify_overlap_docs is not None else 3
        work_dir = args.work_dir or (args.root / 'full_corpus_emb' / f'{args.emb_tag}_dryrun')
    else:
        domains = args.domains or C.config()['domains']
        limit_docs = args.limit_docs
        verify_overlap = args.verify_overlap_docs if args.verify_overlap_docs is not None else 0
        work_dir = args.work_dir or (args.root / 'full_corpus_emb' / args.emb_tag)

    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / 'state.json'

    if args.cmd == 'prepare':
        prepare_batch_shards(
            root=args.root, data_dir=data_dir, domains=domains, emb_dir=emb_dir,
            work_dir=work_dir, model=args.model, dimension=args.dimension,
            max_chunk_chars=args.max_chunk_chars, overlap_chars=args.overlap_chars,
            max_chunks_per_doc=args.max_chunks_per_doc,
            max_lines_per_shard=args.max_lines_per_shard,
            limit_docs=limit_docs, verify_overlap_docs=verify_overlap,
        )
        return

    client = DashScopeBatchClient(
        api_key=os.environ.get('DASHSCOPE_API_KEY', '').strip(),
        base_url=args.base_url,
    )

    if args.cmd == 'submit':
        state = json.loads(state_path.read_text(encoding='utf-8'))
        submit_pending_shards(
            client, work_dir, state,
            max_active_batches=args.max_active_batches,
            completion_window=args.completion_window,
        )
        return

    if args.cmd == 'status':
        state = json.loads(state_path.read_text(encoding='utf-8'))
        poll_batches(client, work_dir, state)
        return

    if args.cmd == 'download-merge':
        state = json.loads(state_path.read_text(encoding='utf-8'))
        poll_batches(client, work_dir, state)
        download_and_merge_completed_domains(
            client, work_dir, state,
            cleanup_jsonl=args.cleanup_jsonl,
            verify_min_cos=args.verify_min_cos,
            download_workers=args.download_workers,
        )
        return

    if args.cmd == 'run':
        state = prepare_batch_shards(
            root=args.root, data_dir=data_dir, domains=domains, emb_dir=emb_dir,
            work_dir=work_dir, model=args.model, dimension=args.dimension,
            max_chunk_chars=args.max_chunk_chars, overlap_chars=args.overlap_chars,
            max_chunks_per_doc=args.max_chunks_per_doc,
            max_lines_per_shard=args.max_lines_per_shard,
            limit_docs=limit_docs, verify_overlap_docs=verify_overlap,
        )
        while True:
            submit_pending_shards(
                client, work_dir, state,
                max_active_batches=args.max_active_batches,
                completion_window=args.completion_window,
            )
            counts = poll_batches(client, work_dir, state)
            download_and_merge_completed_domains(
                client, work_dir, state,
                cleanup_jsonl=args.cleanup_jsonl,
                verify_min_cos=args.verify_min_cos,
                download_workers=args.download_workers,
            )

            all_merged = all(d.get('merged') for d in state['domains'].values())
            if all_merged:
                tot_tok = sum(int(d.get('usage_tokens', 0)) for d in state['domains'].values())
                price_pm = float(state.get('batch_price_rmb_per_million', 0.0625))
                print(
                    f'\n[ALL DONE] Full-corpus index ready under {work_dir / "index"} | '
                    f'total_batch_tokens={tot_tok:,} | est_cost=¥{tot_tok / 1e6 * price_pm:.4f}',
                    flush=True,
                )
                return
            if counts['failed'] > 0 and counts['active'] == 0 and counts['prepared'] == 0:
                raise RuntimeError(
                    'Some batch shards failed/expired/cancelled. Check state.json and re-run to resubmit failed shards.'
                )
            time.sleep(max(5, int(args.poll_interval)))


if __name__ == '__main__':
    main()
