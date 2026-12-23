"""全候选本地 LightOn-PW-4B 逐篇重排与特征缓存。

做什么：
- 读取 `shared/<split>/<domain>/candidates.jsonl` 与 BGE 分块索引边界，
  对每轮 150 篇候选逐篇取 BGE 最佳块（单块短文直接用正文，多块按 BGE
  分块边界回取文本），再用 LightOn 自有分词器编码、本地 BF16 前向、
  FP32 取答案起点 Yes/No 对数概率差；
- 按逐对完整输入签名缓存原始分数（断点续跑只复用签名完全一致的项）；
- 输出 5 列无监督特征与 meta，供方法 2 及之后的 SetRank/LightGBM 使用。

输入输出：
- 输入：`R/shared/<split>/<domain>/{queries.json,candidates.jsonl,candidates.meta.json}`、
  `R/indexes/bge/<domain>/`、`configs/joint_ranking.json`、本地 LightOn 权重；
- 输出：`R/cache/lighton/<split>/<domain>.npz`（及 shard 缓存）、
  `R/shared/<split>/<domain>/features_lighton.npz` 与 `.meta.json`、
  `R/shared/<split>/<domain>/lighton_pairs.meta.json`。

关键约束：
- 仅本地权重 `local_files_only=True`、禁止任何在线/商业 API 与自动回退；
- 不读取 qrels；模型版本、模板、输入文本任何变化都会改变签名而不复用；
- 数值非有限、标签边界错位、缺块、缓存头不一致必须失败退出，不伪造分数；
- 方法1 的加载器不得读取本文件产出的列（由 policy/joint_features.py 白名单隔离）。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (CONFIG_PATH, REPO, atomic_json, atomic_npz, candidate_order_hash,
                          config as load_cfg, config_sha, corpus, enforce_offline_env,
                          fingerprint, query_keys_hash, read_json, read_jsonl,
                          sha256_file)
from methods import round3_prompts as r3p

SCHEMA_CACHE = 'joint-lighton-cache-v1'
SCHEMA_SHARD = 'joint-lighton-shard-v1'
SCHEMA_FEATURES = 'joint-lighton-features-v1'
COLUMNS = [
    'lighton_raw_diff',
    'lighton_z',
    'lighton_rank_pct',
    'lighton_gap_max',
    'lighton_minus_bge_rank',
]
MASKED_COLUMNS = ['lighton_minus_bge_rank']
TRUNC_HISTORY = 1
TRUNC_PASSAGE = 2
TRUNC_QUERY = 4
CACHE_ARRAY_NAMES = (
    'signatures', 'scores', 'prompt_tokens', 'trunc_flags', 'prompt_input_shas',
    'text_shas', 'topics', 'doc_ids', 'best_chunks',
)


class MissingBestChunkError(ValueError):
    """候选缺最佳块或块边界无法回取原文。"""


class CacheProtocolError(ValueError):
    """缓存/特征文件与当前协议或输入哈希不一致。"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _code_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
            text=True, timeout=20, stderr=subprocess.DEVNULL).strip() or None
    except Exception:
        return None


def gpu_snapshot() -> dict:
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,uuid',
             '--format=csv,noheader'], text=True, timeout=20)
    except Exception as error:  # pragma: no cover - 诊断字段
        text = f'unavailable: {error}'
    return {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'nvidia_smi': text}


# --------------------------------------------------------------------------- 模型与协议

def model_identity(cfg: Mapping[str, Any]) -> dict:
    """校验本地 LightOn 权重目录与配置 repo/revision/文件大小一致。"""
    spec = dict(cfg['lighton'])
    root = Path(spec['dir']).expanduser()
    if not root.exists():
        raise FileNotFoundError(f'LightOn 模型目录不存在: {root}')
    verified = root / 'verified.json'
    if verified.exists():
        record = read_json(verified)
        if record.get('repo') != spec['repo']:
            raise ValueError(f'LightOn repo 不一致: {record.get("repo")} != {spec["repo"]}')
        if record.get('revision') != spec['revision']:
            raise ValueError(
                f'LightOn revision 不一致: {record.get("revision")} != {spec["revision"]}')
        for item in record.get('files', []):
            local = root / item['file']
            if not local.exists():
                raise FileNotFoundError(f'LightOn 权重缺文件: {local}')
            if 'bytes' in item and local.stat().st_size != int(item['bytes']):
                raise ValueError(f'LightOn 文件大小不一致: {item["file"]}')
        model_sha = sha256_file(verified)
    else:
        # 由 verified.json 提供固定版本证明；缺失时拒绝假装校验通过。
        raise FileNotFoundError(f'LightOn 缺少 verified.json: {verified}')
    if spec.get('precision', 'bfloat16') not in ('bfloat16', 'bf16'):
        raise ValueError(f'本协议只允许 BF16 前向: {spec.get("precision")}')
    template = str(spec.get('template', 'native'))
    if template not in ('native', 'author'):
        raise ValueError(f'未知 LightOn 模板: {template}')
    if bool(spec.get('thinking', False)):
        raise ValueError('本协议关闭 LightOn 思考，配置不得启用 thinking')
    if r3p.PROMPT_VERSION != spec.get('native_prompt_version'):
        raise ValueError(
            f'模板协议版本不一致: {r3p.PROMPT_VERSION} != {spec.get("native_prompt_version")}')
    return {
        'key': spec.get('key', 'lighton-pw-4b'),
        'repo': spec['repo'],
        'revision': spec['revision'],
        'model_sha': model_sha,
        'dir': str(root),
        'license': record.get('license', spec.get('license')),
        'precision': 'bfloat16',
        'template': template,
        'thinking': False,
        'prompt_sha': r3p.prompt_sha(template),
        'prompt_version': r3p.PROMPT_VERSION,
    }


def prompt_sha_for(template: str = 'native') -> str:
    return r3p.prompt_sha(template)


def pair_signature(model_info: Mapping[str, Any], template: str, prompt_sha_value: str,
                   max_input_tokens: int, query_row: Mapping[str, Any], doc_id: str,
                   best_chunk: int, text_sha: str) -> str:
    """逐对完整输入签名；任何输入/模型/模板/预算变化都会得到新签名。"""
    payload = {
        'schema': 'joint-lighton-pair-v1',
        'model_repo': model_info['repo'],
        'model_revision': model_info['revision'],
        'model_sha': model_info['model_sha'],
        'template': template,
        'prompt_sha': prompt_sha_value,
        'thinking': False,
        'max_input_tokens': int(max_input_tokens),
        'split': str(query_row.get('split', '')),
        'domain': str(query_row.get('domain', '')),
        'conversation': str(query_row.get('conversation', '')),
        'turn': int(query_row.get('turn', 0)),
        'topic': str(query_row.get('topic', '')),
        'query': str(query_row.get('query', '')),
        'history': str(query_row.get('history', '') or ''),
        'doc_id': str(doc_id),
        'best_chunk': int(best_chunk),
        'text_sha': str(text_sha),
    }
    return fingerprint(payload)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def parse_shard_spec(value: Any, shards: int | None = None) -> tuple[int, int]:
    """接受 'i/n' 或整数（配合 --shards）；校验范围。"""
    if isinstance(value, int):
        if shards is None:
            raise ValueError('整数 --shard 需要配合 --shards n')
        idx, total = value, int(shards)
    else:
        text = str(value).strip()
        if '/' in text:
            left, right = text.split('/', 1)
            idx, total = int(left), int(right)
        elif shards is not None:
            idx, total = int(text), int(shards)
        else:
            raise ValueError(f'分片格式应为 i/n: {value!r}')
    if total <= 0 or not (0 <= idx < total):
        raise ValueError(f'非法分片编号: {idx}/{total}')
    return idx, total


def shard_for(domain: str, topic: str, shard: int, n_shards: int) -> bool:
    if n_shards == 1:
        return True
    digest = hashlib.sha256(f'{domain}\x00{topic}'.encode('utf-8')).hexdigest()
    return int(digest, 16) % n_shards == shard


# --------------------------------------------------------------------------- 分块原文

def load_bge_tokenizer(cfg: Mapping[str, Any]):
    """只加载 BGE 分词器（用于按分块边界回取文本），不加载模型权重。"""
    enforce_offline_env()
    spec = cfg['bge']
    directory = Path(spec['dir']).expanduser()
    if not directory.exists():
        raise FileNotFoundError(f'BGE 权重/分词器目录不存在: {directory}')
    verified = directory / 'verified.json'
    if verified.exists():
        record = read_json(verified)
        if record.get('repo') != spec['repo'] or record.get('revision') != spec['revision']:
            raise ValueError('BGE 权重版本与配置不一致')
    if not (directory / 'tokenizer_config.json').exists() and not (
            directory / 'tokenizer.json').exists():
        raise FileNotFoundError(f'BGE 分词器文件缺失: {directory}')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False)


class BgeIndexReader:
    """读取 BGE 索引的文档列表与分块边界；只做文本回取，不需要向量。"""

    def __init__(self, index_dir: Path | str):
        self.index_dir = Path(index_dir)
        meta_path = self.index_dir / 'documents.json'
        if not meta_path.exists():
            raise FileNotFoundError(f'BGE 索引缺少 documents.json: {meta_path}')
        meta = read_json(meta_path)
        self.meta = meta
        ids = [str(x) for x in meta.get('ids', [])]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f'BGE 索引 ids 缺失或重复: {meta_path}')
        self.ids = ids
        self.doc_index = {d: i for i, d in enumerate(ids)}
        counts = meta.get('chunk_counts')
        if counts is None:
            raise ValueError('BGE 索引 documents.json 缺少 chunk_counts')
        self.chunk_counts = np.asarray(counts, dtype=np.int64)
        if self.chunk_counts.shape != (len(ids),) or np.any(self.chunk_counts < 1):
            raise ValueError('BGE 索引 chunk_counts 形状或数值非法')
        total = int(self.chunk_counts.sum())
        begin, end = self._load_bounds(total)
        self.chunk_begin = begin.astype(np.int64)
        self.chunk_end = end.astype(np.int64)
        if np.any(self.chunk_begin < 0) or np.any(self.chunk_end <= self.chunk_begin):
            raise ValueError('BGE 索引分块边界非法（需 0 <= begin < end）')
        self.chunk_starts = np.zeros(len(ids), dtype=np.int64)
        if len(ids) > 1:
            self.chunk_starts[1:] = np.cumsum(self.chunk_counts[:-1])
        # 若存在 parents.npy/orders.npy，核对与本目录计数一致。
        for name, checker in (('parents.npy', self._check_parents),
                              ('orders.npy', self._check_orders)):
            path = self.index_dir / name
            if path.exists():
                checker(np.load(path, allow_pickle=False), total)
        self.token_counts = meta.get('token_counts')

    def _load_bounds(self, total: int) -> tuple[np.ndarray, np.ndarray]:
        bpath = self.index_dir / 'chunk_begin.npy'
        epath = self.index_dir / 'chunk_end.npy'
        if bpath.exists() and epath.exists():
            begin = np.load(bpath, allow_pickle=False)
            end = np.load(epath, allow_pickle=False)
        elif (self.index_dir / 'chunk_spans.npy').exists():
            spans = np.load(self.index_dir / 'chunk_spans.npy', allow_pickle=False)
            if spans.ndim != 2 or spans.shape[1] < 2:
                raise ValueError('chunk_spans.npy 形状应为 (num_chunks, >=2)')
            begin, end = spans[:, 0], spans[:, 1]
        elif 'chunk_begin' in self.meta and 'chunk_end' in self.meta:
            begin = np.asarray(self.meta['chunk_begin'])
            end = np.asarray(self.meta['chunk_end'])
        else:
            raise MissingBestChunkError(
                f'BGE 索引缺少分块边界（chunk_begin/end）: {self.index_dir}')
        begin = np.asarray(begin)
        end = np.asarray(end)
        if begin.shape != (total,) or end.shape != (total,):
            raise ValueError(
                f'BGE 分块边界数量 {begin.shape}/{end.shape} != chunk_counts 合计 {total}')
        return begin, end

    def _check_parents(self, parents: np.ndarray, total: int) -> None:
        if parents.shape != (total,):
            raise ValueError('parents.npy 长度与分块总数不一致')
        if 'parents.npy' in getattr(self, '_checked', ()):
            return
        if len(self.ids) > 1 and not np.array_equal(parents[self.chunk_starts], np.arange(len(self.ids))):
            raise ValueError('parents.npy 与 chunk_counts 的首块映射不一致')

    def _check_orders(self, orders: np.ndarray, total: int) -> None:
        if orders.shape != (total,):
            raise ValueError('orders.npy 长度与分块总数不一致')
        starts = self.chunk_starts
        if not np.all(orders[starts] == 0):
            raise ValueError('orders.npy 与 chunk_counts 的首块序号不一致')

    def global_chunk_index(self, doc_id: str, best_chunk: int) -> int:
        if doc_id not in self.doc_index:
            raise MissingBestChunkError(f'BGE 索引中不存在文档: {doc_id}')
        idx = self.doc_index[doc_id]
        count = int(self.chunk_counts[idx])
        if best_chunk is None or isinstance(best_chunk, bool):
            raise MissingBestChunkError(f'{doc_id}: 缺少 best_chunk')
        try:
            chunk = int(best_chunk)
        except (TypeError, ValueError) as error:
            raise MissingBestChunkError(f'{doc_id}: best_chunk 非法: {best_chunk!r}') from error
        if not (0 <= chunk < count):
            raise MissingBestChunkError(
                f'{doc_id}: best_chunk={chunk} 超出块数 {count}')
        return int(self.chunk_starts[idx]) + chunk


class ChunkTextResolver:
    """按 BGE 索引边界与 BGE 分词器回取候选最佳块文本。

    短文（单块）直接用原始正文；多块文档用 BGE 分词器编码正文后，按
    `chunk_begin/chunk_end` 解码对应 token 区间。LightOn 仅接收最终文本，
    不跨模型复用 token ID。
    """

    def __init__(self, reader: BgeIndexReader, corpus_ids: Sequence[str],
                 corpus_texts: Sequence[str], tokenizer_getter=None):
        if list(reader.ids) != [str(x) for x in corpus_ids]:
            raise ValueError('BGE 索引文档顺序与官方语料不一致')
        self.reader = reader
        self.texts = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
        self._tokenizer_getter = tokenizer_getter
        self._tokenizer = None
        self._tokens: dict[str, list[int]] = {}
        self._passage_cache: dict[tuple[str, int], tuple[str, str]] = {}

    def _get_tokenizer(self):
        if self._tokenizer is None:
            if self._tokenizer_getter is None:
                raise MissingBestChunkError('多块文档需要 BGE 分词器，但未提供')
            self._tokenizer = self._tokenizer_getter()
        return self._tokenizer

    def resolve(self, doc_id: str, best_chunk: Any) -> tuple[str, str]:
        doc_id = str(doc_id)
        if doc_id not in self.texts or doc_id not in self.reader.doc_index:
            raise MissingBestChunkError(f'语料或索引缺少文档: {doc_id}')
        idx = self.reader.doc_index[doc_id]
        count = int(self.reader.chunk_counts[idx])
        if best_chunk is None or isinstance(best_chunk, bool):
            raise MissingBestChunkError(f'{doc_id}: 缺少 best_chunk')
        try:
            chunk = int(best_chunk)
        except (TypeError, ValueError) as error:
            raise MissingBestChunkError(f'{doc_id}: best_chunk 非法: {best_chunk!r}') from error
        if not (0 <= chunk < count):
            raise MissingBestChunkError(f'{doc_id}: best_chunk={chunk} 超出块数 {count}')
        key = (doc_id, chunk)
        cached = self._passage_cache.get(key)
        if cached is not None:
            return cached
        content = self.texts[doc_id]
        if count == 1:
            if chunk != 0:
                raise MissingBestChunkError(f'{doc_id}: 单块文档 best_chunk 应为 0')
            if not content.strip():
                raise MissingBestChunkError(f'{doc_id}: 正文为空')
            result = (content, 'full_text_single_chunk')
            self._passage_cache[key] = result
            return result
        tokenizer = self._get_tokenizer()
        tokens = self._tokens.get(doc_id)
        if tokens is None:
            tokens = list(tokenizer.encode(content, add_special_tokens=False))
            if not tokens:
                raise MissingBestChunkError(f'{doc_id}: BGE 分词得到空正文')
            self._tokens[doc_id] = tokens
        global_idx = self.reader.global_chunk_index(doc_id, chunk)
        begin = int(self.reader.chunk_begin[global_idx])
        end = int(self.reader.chunk_end[global_idx])
        if begin < 0 or end <= begin or end > len(tokens):
            raise MissingBestChunkError(
                f'{doc_id}: 块边界 [{begin},{end}) 超出正文 token 数 {len(tokens)}')
        text = tokenizer.decode(tokens[begin:end], skip_special_tokens=False)
        if not isinstance(text, str) or not text.strip():
            raise MissingBestChunkError(f'{doc_id}: 块 {chunk} 回取文本为空')
        result = (text, 'bge_chunk_boundary_decode')
        self._passage_cache[key] = result
        return result


# --------------------------------------------------------------------------- 特征

def _row_ranks(raw_row: np.ndarray) -> np.ndarray:
    order = np.argsort(-raw_row, kind='stable')
    ranks = np.empty(len(raw_row), dtype=np.int64)
    ranks[order] = np.arange(1, len(raw_row) + 1, dtype=np.int64)
    return ranks


def compute_lighton_features(raw_diff: np.ndarray, bge_rank: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray]:
    """把原始 LightOn 分差转为 5 列特征与有效掩码。

    - lighton_z：查询内总体 z 分（标准差 <= 1e-8 时取 0）；
    - lighton_rank_pct：1 - (rank-1)/(K-1)，同分沿候选原顺序；
    - lighton_gap_max：max(score) - score；
    - lighton_minus_bge_rank：lighton_rank - bge_rank，bge_rank 缺失/非法时 NaN+mask false。
    """
    raw = np.asarray(raw_diff, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f'raw_diff 必须是二维 (N,K)，收到 {raw.shape}')
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f'raw_diff 不能为空: {raw.shape}')
    if not np.isfinite(raw).all():
        raise ValueError('LightOn 原始分差包含非有限值')
    n_queries, k = raw.shape
    bge = np.asarray(bge_rank, dtype=np.float64)
    if bge.shape != raw.shape:
        raise ValueError(f'bge_rank 形状 {bge.shape} != raw_diff {raw.shape}')
    mean = raw.mean(axis=1, keepdims=True)
    std = raw.std(axis=1, keepdims=True)
    z = np.where(std > 1e-8, (raw - mean) / np.where(std > 1e-8, std, 1.0), 0.0)
    ranks = np.stack([_row_ranks(row) for row in raw], axis=0)
    if k == 1:
        rank_pct = np.ones_like(raw)
    else:
        rank_pct = 1.0 - (ranks - 1.0) / float(k - 1)
    gap_max = raw.max(axis=1, keepdims=True) - raw
    bge_valid = np.isfinite(bge) & (bge > 0)
    minus = np.where(bge_valid, ranks.astype(np.float64) - bge, np.nan)
    features = np.stack([raw, z, rank_pct, gap_max, minus], axis=-1).astype(np.float32)
    mask = np.ones((n_queries, k, len(COLUMNS)), dtype=bool)
    mask[..., 4] = bge_valid
    if not np.isfinite(features[..., :4]).all():
        raise ValueError('LightOn 特征前四列出现非有限值')
    return features, mask


# --------------------------------------------------------------------------- 查询与候选加载

def load_query_table(root: Path | str, split: str, domain: str) -> list[dict]:
    path = Path(root) / 'shared' / split / domain / 'queries.json'
    if not path.exists():
        raise FileNotFoundError(f'缺少查询表: {path}')
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'查询表为空或格式错误: {path}')
    seen_topics = set()
    seen_keys = set()
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f'查询表行不是对象: {path}')
        for field in ('split', 'domain', 'conversation', 'turn', 'topic', 'query'):
            if field not in row:
                raise ValueError(f'查询表缺字段 {field}: {path}')
        if str(row['split']) != split or str(row['domain']) != domain:
            raise ValueError(f'查询表 split/domain 与路径不一致: {path}')
        topic = str(row['topic'])
        key = (str(row['conversation']), int(row['turn']))
        if topic in seen_topics or key in seen_keys:
            raise ValueError(f'查询主键重复: {domain}/{split}/{topic}')
        seen_topics.add(topic)
        seen_keys.add(key)
        item = dict(row)
        item['topic'] = topic
        item['conversation'] = str(row['conversation'])
        item['turn'] = int(row['turn'])
        item['query'] = str(row.get('query', ''))
        item['history'] = str(row.get('history', '') or '')
        item['depth'] = int(row.get('depth', 0))
        out.append(item)
    return out


def load_candidate_table(root: Path | str, split: str, domain: str,
                         queries: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]
                         ) -> tuple[list[list[dict]], dict]:
    base = Path(root) / 'shared' / split / domain
    cpath = base / 'candidates.jsonl'
    mpath = base / 'candidates.meta.json'
    if not cpath.exists() or not mpath.exists():
        raise FileNotFoundError(f'缺少候选表或其 meta: {cpath}')
    rows = read_jsonl(cpath)
    meta = read_json(mpath)
    expected_qhash = query_keys_hash(queries)
    if meta.get('query_hash') != expected_qhash:
        raise CacheProtocolError(
            f'candidates.meta.json query_hash 不一致: {meta.get("query_hash")} != {expected_qhash}')
    pool = int(cfg['candidate']['pool_size'])
    hashes = set()
    for item in queries:
        hashes.add(hashlib.sha256(str(item['topic']).encode()).hexdigest()[:16])
    by_topic: dict[str, list[dict]] = {}
    topic_order = [str(q['topic']) for q in queries]
    for row in rows:
        topic = str(row.get('topic', ''))
        if topic not in by_topic:
            by_topic[topic] = []
        by_topic[topic].append(dict(row))
    if set(by_topic) != set(topic_order):
        missing = sorted(set(topic_order) - set(by_topic))
        extra = sorted(set(by_topic) - set(topic_order))
        raise ValueError(f'候选表 topic 集合不一致: missing={missing[:3]} extra={extra[:3]}')
    qmap = {str(q['topic']): q for q in queries}
    ordered_topics: list[str] = []
    ordered_docs: list[list[str]] = []
    result: list[list[dict]] = []
    for topic in topic_order:
        items = by_topic[topic]
        if len(items) != pool:
            raise ValueError(f'{domain}/{split}/{topic}: 候选数 {len(items)} != {pool}')
        try:
            items = sorted(items, key=lambda r: int(r['merged_rank']))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{domain}/{split}/{topic}: merged_rank 缺失或非法') from error
        ranks = [int(r['merged_rank']) for r in items]
        if ranks != list(range(1, pool + 1)):
            raise ValueError(f'{domain}/{split}/{topic}: merged_rank 不是 1..{pool}')
        docs = [str(r.get('doc_id', '')) for r in items]
        if any(not d for d in docs) or len(set(docs)) != pool:
            raise ValueError(f'{domain}/{split}/{topic}: doc_id 缺失或重复')
        q = qmap[topic]
        for r in items:
            for field, expected in (('split', split), ('domain', domain),
                                    ('conversation', q['conversation']),
                                    ('turn', q['turn']), ('topic', topic)):
                if field in r and str(r[field]) != str(expected):
                    raise ValueError(
                        f'{domain}/{split}/{topic}: 候选行 {field}={r[field]!r} != {expected!r}')
            if 'best_chunk' in r and r.get('best_chunk') is None and 'bge_best_chunk' not in r:
                raise ValueError(f'{domain}/{split}/{topic}: 候选缺 bge_best_chunk')
        result.append(items)
        ordered_topics.append(topic)
        ordered_docs.append(docs)
    actual_hash = candidate_order_hash(ordered_topics, ordered_docs)
    if meta.get('candidate_hash') != actual_hash:
        raise CacheProtocolError(
            f'candidates.meta.json candidate_hash 不一致: '
            f'{meta.get("candidate_hash")} != {actual_hash}')
    if meta.get('split') not in (None, split) or meta.get('domain') not in (None, domain):
        raise ValueError('candidates.meta.json split/domain 与路径不一致')
    return result, meta


def _candidate_best_chunk(candidate: Mapping[str, Any]) -> int:
    value = candidate.get('bge_best_chunk', candidate.get('best_chunk'))
    return value


def _candidate_bge_rank(candidate: Mapping[str, Any]) -> float:
    value = candidate.get('bge_rank')
    if value is None or value == '':
        return float('nan')
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float('nan')
    return number if number > 0 else float('nan')


# --------------------------------------------------------------------------- 打分器

class LightOnScorer:
    """本地 LightOn 非思考逐篇打分器（BF16 前向，FP32 Yes/No 分差）。"""

    def __init__(self, torch, tokenizer, model, batch_size: int = 8,
                 max_input_tokens: int = 4096, template: str = 'native'):
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.batch_size = int(batch_size)
        self.max_tokens = int(max_input_tokens)
        self.template = template
        self.device = next(model.parameters()).device
        self.oom_events: list[dict] = []
        self.batch_fallback = False
        self.consistency: dict | None = None
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None and getattr(tokenizer, 'pad_token', None) is None:
            tokenizer.pad_token = tokenizer.eos_token

    def build_pair_prompt(self, query_row: Mapping[str, Any],
                          passage: str) -> tuple[dict, dict]:
        row = {'query': str(query_row.get('query', '')),
               'history': str(query_row.get('history', '') or '')}
        return r3p.fit_prompt(self.tokenizer, row, passage or '',
                              thinking=False, template=self.template,
                              max_tokens=self.max_tokens)

    def _padded(self, token_lists):
        batch = self.tokenizer.pad({'input_ids': token_lists},
                                   padding=True, return_tensors='pt')
        return {k: v.to(self.device) for k, v in batch.items()}

    def _forward_logits(self, token_lists):
        # 前向打分用右 padding：因果/线性注意力左 pad 会污染真实 token。
        previous = self.tokenizer.padding_side
        self.tokenizer.padding_side = 'right'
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

    def _conditional_logprob(self, token_lists, starts):
        logits, mask = self._forward_logits(token_lists)
        result = []
        width = logits.shape[1]
        for row, (ids, mask_row, start) in enumerate(zip(token_lists, mask, starts)):
            first_real_values = mask_row.tolist()
            first_real = 0
            for idx, value in enumerate(first_real_values):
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
            result.append(float(logp[self.torch.arange(len(targets), device=logp.device),
                                    targets].sum()))
        return result

    def _single_token_scores(self, prompts, yes_id, no_id):
        token_lists = [list(map(int, p['input_ids'])) for p in prompts]
        logits, mask = self._forward_logits(token_lists)
        indices = mask.sum(dim=1) - 1
        rows = self.torch.arange(logits.shape[0], device=logits.device)
        values = logits[rows, indices, :].float()
        logp = self.torch.log_softmax(values, dim=-1)
        return (logp[:, yes_id] - logp[:, no_id]).cpu().tolist()

    def _multi_token_scores(self, prompts, yes_ids, no_ids):
        starts = [len(p['input_ids']) for p in prompts]
        yes = self._conditional_logprob(
            [list(map(int, p['input_ids'])) + list(yes_ids) for p in prompts], starts)
        no = self._conditional_logprob(
            [list(map(int, p['input_ids'])) + list(no_ids) for p in prompts], starts)
        return [float(y - n) for y, n in zip(yes, no)]

    def _is_oom(self, error) -> bool:
        cuda_oom = getattr(self.torch.cuda, 'OutOfMemoryError', None)
        return bool(cuda_oom is not None and isinstance(error, cuda_oom)) or \
            'out of memory' in str(error).lower()

    def _run_oom(self, function, prompts):
        batch = max(1, int(self.batch_size))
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
                self.batch_size = batch
                continue
            results.extend(output)
            index += len(chunk)
        return results

    def score_prompts(self, prompts: Sequence[Mapping[str, Any]]) -> tuple[list[float], dict]:
        if not prompts:
            return [], {'yes_tokens': None, 'no_tokens': None}
        for p in prompts:
            if not p.get('input_ids'):
                raise ValueError('空提示词，无法打分')
        forms = [r3p.label_continuations(self.tokenizer, prompts[0], label)
                 for label in r3p.LABELS]
        if not all(form[2] for form in forms):
            raise ValueError('答案起点标签 token 边界无法验证: ' +
                             ', '.join(f'{label}={form[0]}'
                                       for label, form in zip(r3p.LABELS, forms)))
        yes_ids, no_ids = forms[0][1], forms[1][1]
        if len(yes_ids) == 1 and len(no_ids) == 1:
            values = self._run_oom(
                lambda chunk: self._single_token_scores(chunk, yes_ids[0], no_ids[0]),
                list(prompts))
        else:
            values = self._run_oom(
                lambda chunk: self._multi_token_scores(chunk, yes_ids, no_ids),
                list(prompts))
        if len(values) != len(prompts):
            raise RuntimeError(f'打分返回数量 {len(values)} != 提示数 {len(prompts)}')
        values = [float(v) for v in values]
        if not all(math.isfinite(v) for v in values):
            raise RuntimeError('LightOn 输出非有限分差')
        label_info = {
            'yes_form': forms[0][0], 'no_form': forms[1][0],
            'yes_tokens': [int(x) for x in yes_ids],
            'no_tokens': [int(x) for x in no_ids],
            'yes_tokens_n': len(yes_ids), 'no_tokens_n': len(no_ids),
        }
        return values, label_info

    def consistency_check(self, prompts: Sequence[Mapping[str, Any]]) -> dict | None:
        if len(prompts) < 2:
            return None
        saved = self.batch_size
        batch_values, _ = self.score_prompts(prompts[:2])
        self.batch_size = 1
        try:
            single_values, _ = self.score_prompts(prompts[:2])
        finally:
            self.batch_size = saved
        maximum = max(abs(a - b) for a, b in zip(batch_values, single_values))
        dtype = next(self.model.parameters()).dtype
        atol = 5e-4 if dtype in (self.torch.float32, self.torch.float64) else 0.25
        result = {
            'checked': len(batch_values), 'max_abs_diff': maximum, 'atol': atol,
            'within_tolerance': maximum <= atol,
            'dtype': str(dtype).replace('torch.', ''),
            'same_sign': all((a > 0) == (b > 0) for a, b in zip(batch_values, single_values)),
        }
        self.consistency = result
        if not result['within_tolerance'] or not result['same_sign']:
            self.batch_fallback = True
            self.batch_size = 1
        return result

    def peak_gpu_gb(self) -> float:
        if self.torch.cuda.is_available():
            return float(self.torch.cuda.max_memory_allocated()) / 1e9
        return 0.0


def load_lighton_scorer(cfg: Mapping[str, Any], batch_size: int | None = None,
                        max_input_tokens: int | None = None, template: str | None = None,
                        device: str = 'cuda', scorer_cls=LightOnScorer) -> LightOnScorer:
    """加载本地 LightOn-pw-4b；禁止联网与自动在线回退。"""
    enforce_offline_env()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    info = model_identity(cfg)
    spec = cfg['lighton']
    template = template or info['template']
    max_input_tokens = int(max_input_tokens or spec.get('max_input_tokens', 4096))
    batch_size = int(batch_size or spec.get('batch_size', 8))
    if batch_size <= 0 or max_input_tokens <= 0:
        raise ValueError('batch_size 与 max_input_tokens 必须为正')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('本地 LightOn 打分需要 CUDA GPU；请在服务器分配卡上运行')
    torch.manual_seed(int(cfg.get('seed', 42)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_root = Path(info['dir'])
    torch2, tokenizer, model, meta = None, None, None, None
    loaded = False
    fallback_error = None
    try:
        from data import round3_models  # type: ignore
        entry = round3_models.meta(spec.get('key', 'lighton-pw-4b'))
        if Path(entry['dir']).resolve() == model_root.resolve():
            torch2, tokenizer, model, meta = round3_models.load(
                spec.get('key', 'lighton-pw-4b'), device=device, verify_sizes=True,
                trust_remote_code=False)
            loaded = True
    except Exception as error:  # 回退到直接加载同一本地目录，不联网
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
        for name in ('AutoModelForImageTextToText', 'AutoModelForMultimodalLM',
                     'AutoModelForCausalLM'):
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
            raise RuntimeError('无法本地加载 LightOn 模型:\n' + '\n'.join(errors))
        model = model.eval()
        torch2 = torch
        meta = {k: info[k] for k in ('repo', 'revision', 'license', 'precision')}
        meta['fallback_reason'] = fallback_error
    if meta.get('repo') not in (None, spec['repo']) or meta.get('revision') not in (
            None, spec['revision']):
        raise ValueError('已加载 LightOn 权重与配置版本不一致')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    if torch2.cuda.is_available():
        torch2.cuda.reset_peak_memory_stats()
    scorer = scorer_cls(torch2, tokenizer, model, batch_size=batch_size,
                        max_input_tokens=max_input_tokens, template=template)
    scorer.model_meta = {**info, **{k: v for k, v in meta.items() if k in
                                    ('load', 'dtype', 'class')}}
    scorer.gpu = gpu_snapshot()
    return scorer


# --------------------------------------------------------------------------- 缓存读写

def _empty_arrays(keys: Iterable[str] = ()):
    return {name: np.asarray([], dtype=np.int32 if name == 'best_chunks' else
                             np.float32 if name == 'scores' else
                             np.uint8 if name == 'trunc_flags' else
                             np.int32 if name == 'prompt_tokens' else str)
            for name in keys}


def entries_to_arrays(entries: Mapping[str, Mapping[str, Any]]) -> dict:
    ordered = [entries[sig] for sig in sorted(entries)]
    return {
        'signatures': np.asarray([str(e['signature']) for e in ordered], dtype=str),
        'scores': np.asarray([float(e['score']) for e in ordered], dtype=np.float32),
        'prompt_tokens': np.asarray([int(e['prompt_tokens']) for e in ordered], dtype=np.int32),
        'trunc_flags': np.asarray([int(e['trunc_flags']) for e in ordered], dtype=np.uint8),
        'prompt_input_shas': np.asarray([str(e['prompt_input_sha']) for e in ordered], dtype=str),
        'text_shas': np.asarray([str(e['text_sha']) for e in ordered], dtype=str),
        'topics': np.asarray([str(e['topic']) for e in ordered], dtype=str),
        'doc_ids': np.asarray([str(e['doc_id']) for e in ordered], dtype=str),
        'best_chunks': np.asarray([int(e['best_chunk']) for e in ordered], dtype=np.int32),
    }


def arrays_to_entries(data: Mapping[str, Any]) -> dict[str, dict]:
    for name in CACHE_ARRAY_NAMES:
        if name not in data:
            raise CacheProtocolError(f'缓存数组缺少字段 {name}')
    arrays = {name: np.asarray(data[name]) for name in CACHE_ARRAY_NAMES}
    count = len(arrays['signatures'])
    for name, arr in arrays.items():
        if len(arr) != count:
            raise CacheProtocolError(f'缓存数组 {name} 长度不一致')
    entries: dict[str, dict] = {}
    for i in range(count):
        sig = str(arrays['signatures'][i])
        if not sig or sig in entries:
            raise CacheProtocolError(f'缓存签名重复或为空: {sig[:16]}')
        score = float(arrays['scores'][i])
        if not math.isfinite(score):
            raise CacheProtocolError(f'缓存含非有限分数: {sig[:16]}')
        entry = {
            'signature': sig,
            'score': score,
            'prompt_tokens': int(arrays['prompt_tokens'][i]),
            'trunc_flags': int(arrays['trunc_flags'][i]),
            'prompt_input_sha': str(arrays['prompt_input_shas'][i]),
            'text_sha': str(arrays['text_shas'][i]),
            'topic': str(arrays['topics'][i]),
            'doc_id': str(arrays['doc_ids'][i]),
            'best_chunk': int(arrays['best_chunks'][i]),
        }
        entries[sig] = entry
    return entries


def entries_signature_hash(entries: Mapping[str, Mapping[str, Any]]) -> str:
    # 缓存以 float32 落盘；哈希按同一精度规范化，避免保存前后精度差异误报。
    payload = [[sig, float(np.float32(entries[sig]['score']))]
               for sig in sorted(entries)]
    return fingerprint(payload)


def validate_entries(entries: Mapping[str, Mapping[str, Any]], model_info: Mapping[str, Any],
                     template: str, prompt_sha_value: str, max_input_tokens: int,
                     queries_by_topic: Mapping[str, Mapping[str, Any]]) -> None:
    for sig, entry in entries.items():
        fields = entry
        if not math.isfinite(float(fields['score'])):
            raise CacheProtocolError(f'缓存分数非有限: {sig[:16]}')
        if int(fields['prompt_tokens']) <= 0:
            raise CacheProtocolError(f'缓存 prompt_tokens 非法: {sig[:16]}')
        if len(str(fields['text_sha'])) != 64:
            raise CacheProtocolError(f'缓存 text_sha 非法: {sig[:16]}')
        topic = str(fields['topic'])
        if topic not in queries_by_topic:
            raise CacheProtocolError(f'缓存 topic 不在查询表: {topic}')
        expected = pair_signature(
            model_info, template, prompt_sha_value, max_input_tokens,
            queries_by_topic[topic], str(fields['doc_id']),
            int(fields['best_chunk']), str(fields['text_sha']))
        if expected != sig:
            raise CacheProtocolError(
                f'缓存签名与内容不一致（旧协议/损坏缓存）: topic={topic} '
                f'doc={fields["doc_id"]} stored={sig[:12]} expected={expected[:12]}')


def save_cache_npz(path: Path | str, entries: Mapping[str, Mapping[str, Any]]) -> Path:
    arrays = entries_to_arrays(entries) if entries else _empty_arrays(CACHE_ARRAY_NAMES)
    return atomic_npz(path, **arrays)


def load_cache_npz(path: Path | str) -> dict[str, dict]:
    path = Path(path)
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return arrays_to_entries({name: data[name] for name in data.files})


def _make_header(cfg: Mapping[str, Any], cfg_path: Path | str | None,
                 model_info: Mapping[str, Any], split: str, domain: str,
                 queries: Sequence[Mapping[str, Any]], candidates_by_topic: Sequence[Sequence[Mapping[str, Any]]],
                 max_input_tokens: int) -> dict:
    template = model_info['template']
    cfg_sha = config_sha(cfg_path) if cfg_path and Path(cfg_path).exists() else fingerprint(cfg)
    topics = [str(q['topic']) for q in queries]
    docs = [[str(c['doc_id']) for c in cands] for cands in candidates_by_topic]
    return {
        'schema': SCHEMA_FEATURES,
        'feature_version': 'joint-lighton-features-v1',
        'split': split,
        'domain': domain,
        'model_key': model_info.get('key'),
        'model_repo': model_info['repo'],
        'model_revision': model_info['revision'],
        'model_sha': model_info['model_sha'],
        'precision': 'bfloat16',
        'template': template,
        'thinking': False,
        'prompt_sha': model_info['prompt_sha'],
        'prompt_version': model_info['prompt_version'],
        'max_input_tokens': int(max_input_tokens),
        'columns': list(COLUMNS),
        'config_sha': cfg_sha,
        'query_hash': query_keys_hash(queries),
        'candidate_hash': candidate_order_hash(topics, docs),
    }


def _header_matches(stored: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    diffs = []
    for key, value in expected.items():
        if stored.get(key) != value:
            diffs.append(f'{key}: {stored.get(key)!r} != {value!r}')
    return diffs


# --------------------------------------------------------------------------- 打分流程

def _flags_to_int(flags: Mapping[str, Any]) -> int:
    value = 0
    if flags.get('history_truncated'):
        value |= TRUNC_HISTORY
    if flags.get('passage_truncated'):
        value |= TRUNC_PASSAGE
    if flags.get('query_truncated'):
        value |= TRUNC_QUERY
    return value


def score_pairs(scorer, query_row: Mapping[str, Any],
                pairs: Sequence[Mapping[str, Any]]) -> list[dict]:
    """对同一查询的若干新候选块打分；任何异常直接抛出，不返回伪分数。"""
    if not pairs:
        return []
    prompts, flags_list = [], []
    for pair in pairs:
        prompt, flags = scorer.build_pair_prompt(query_row, pair['passage'])
        if not prompt.get('input_ids'):
            raise RuntimeError(f'{query_row.get("topic")}/{pair["doc_id"]}: 空提示词')
        prompts.append(prompt)
        flags_list.append(flags)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]['input_ids']))
    sorted_prompts = [prompts[i] for i in order]
    try:
        values, label_info = scorer.score_prompts(sorted_prompts)
    except ValueError as error:
        raise RuntimeError(f'{query_row.get("topic")}: 标签边界或打分失败: {error}') from error
    if len(values) != len(prompts):
        raise RuntimeError('打分返回数量与候选数不一致')
    if not all(math.isfinite(float(v)) for v in values):
        raise RuntimeError(f'{query_row.get("topic")}: 非有限分差')
    result: list[dict | None] = [None] * len(prompts)
    for position, value in zip(order, values):
        prompt = prompts[position]
        flags = flags_list[position]
        result[position] = {
            'score': float(value),
            'prompt_tokens': int(len(prompt['input_ids'])),
            'trunc_flags': _flags_to_int(flags),
            'prompt_input_sha': fingerprint([int(x) for x in prompt['input_ids']]),
            'passed_truncation': bool(flags.get('history_truncated') or
                                      flags.get('passage_truncated') or
                                      flags.get('query_truncated')),
        }
    if any(item is None for item in result):
        raise RuntimeError('内部错误：打分结果缺失')
    return [item for item in result if item is not None]


def _shard_paths(root: Path, split: str, domain: str, shard: int, n_shards: int) -> tuple[Path, Path]:
    stem = f'{domain}.shard-{shard}-of-{n_shards}'
    cache_dir = root / 'cache' / 'lighton' / split
    return cache_dir / f'{stem}.npz', cache_dir / f'{stem}.meta.json'


def _final_cache_paths(root: Path, split: str, domain: str) -> tuple[Path, Path]:
    cache_dir = root / 'cache' / 'lighton' / split
    return cache_dir / f'{domain}.npz', cache_dir / f'{domain}.meta.json'


def _features_paths(root: Path, split: str, domain: str) -> tuple[Path, Path, Path]:
    base = root / 'shared' / split / domain
    return base / 'features_lighton.npz', base / 'features_lighton.meta.json', \
        base / 'lighton_pairs.meta.json'


def _features_complete(root: Path, split: str, domain: str, header: Mapping[str, Any],
                       n_queries: int, k: int) -> bool:
    fpath, mpath, _ = _features_paths(root, split, domain)
    if not fpath.exists() or not mpath.exists():
        return False
    meta = read_json(mpath)
    diffs = _header_matches(meta, header)
    if diffs:
        raise CacheProtocolError(
            f'已有 features_lighton 与当前协议不一致（旧缓存）: {diffs[:3]}')
    with np.load(fpath, allow_pickle=False) as data:
        for key in ('features', 'mask', 'raw_diff', 'best_chunk'):
            if key not in data.files:
                raise CacheProtocolError(f'已有 features_lighton.npz 缺少 {key}')
        shape = (n_queries, k, len(COLUMNS))
        if data['features'].shape != shape or data['mask'].shape != shape:
            raise CacheProtocolError(f'已有 features_lighton 形状 {data["features"].shape} != {shape}')
        if data['raw_diff'].shape != (n_queries, k) or data['best_chunk'].shape != (n_queries, k):
            raise CacheProtocolError('已有 features_lighton raw_diff/best_chunk 形状不一致')
        if not np.isfinite(data['raw_diff']).all():
            raise CacheProtocolError('已有 features_lighton raw_diff 含非有限值')
    return True


def _build_meta(header: Mapping[str, Any], entries: Mapping[str, Mapping[str, Any]],
                raw_diff: np.ndarray, mask: np.ndarray, candidates_by_topic,
                queries: Sequence[Mapping[str, Any]], stats: dict,
                lookup: Mapping[tuple[str, str], Mapping[str, Any]] | None = None) -> dict:
    n_queries, k = raw_diff.shape
    if lookup is None:
        lookup = {(str(e['topic']), str(e['doc_id'])): e for e in entries.values()}
    trunc_counts = {'history': 0, 'passage': 0, 'query': 0}
    prompt_tokens = 0
    for entry in entries.values():
        flags = int(entry['trunc_flags'])
        trunc_counts['history'] += int(bool(flags & TRUNC_HISTORY))
        trunc_counts['passage'] += int(bool(flags & TRUNC_PASSAGE))
        trunc_counts['query'] += int(bool(flags & TRUNC_QUERY))
        prompt_tokens += int(entry['prompt_tokens'])
    sig_matrix = []
    missing_counts = {name: int((~mask[..., i]).sum()) for i, name in enumerate(COLUMNS)}
    text_sha_stats = {'matched': 0, 'missing': 0, 'mismatched': 0,
                      'mismatched_examples': []}
    for i, (q, cands) in enumerate(zip(queries, candidates_by_topic)):
        topic = str(q['topic'])
        row = []
        for j, cand in enumerate(cands):
            doc_id = str(cand['doc_id'])
            best_chunk = int(_candidate_best_chunk(cand))
            entry = lookup.get((topic, doc_id))
            if entry is None or int(entry['best_chunk']) != best_chunk:
                raise CacheProtocolError(
                    f'{topic}/{doc_id}: 缓存条目缺失或 best_chunk 不一致')
            row.append(str(entry['signature']))
            supplied = cand.get('bge_text_sha')
            ours = str(entry['text_sha'])
            if not supplied:
                text_sha_stats['missing'] += 1
            elif str(supplied) == ours:
                text_sha_stats['matched'] += 1
            else:
                text_sha_stats['mismatched'] += 1
                if len(text_sha_stats['mismatched_examples']) < 5:
                    text_sha_stats['mismatched_examples'].append({
                        'topic': topic, 'doc_id': doc_id,
                        'candidate_sha': str(supplied), 'computed_sha': ours})
        sig_matrix.append([topic, row])
    extraction = dict(stats.get('extraction') or {})
    meta = dict(header)
    meta.update({
        'schema': SCHEMA_FEATURES,
        'columns': list(COLUMNS),
        'masked_columns': list(MASKED_COLUMNS),
        'query_hash': header['query_hash'],
        'candidate_hash': header['candidate_hash'],
        'feature_source': 'local_lighton_best_bge_chunk',
        'pair_signature_hash': fingerprint(sig_matrix),
        'pair_signature_count': int(n_queries * k),
        'total_pairs': int(n_queries * k),
        'missing_counts': missing_counts,
        'truncated_pairs': int(sum(1 for e in entries.values() if int(e.get('trunc_flags', 0)) != 0)),
        'truncation_counts': trunc_counts,
        'prompt_tokens_total': int(prompt_tokens),
        'extraction': extraction,
        'candidate_text_sha': text_sha_stats,
        'legacy_round3_reuse': {
            'enabled': False, 'hits': 0,
            'reason': ('round3 evidence chunks follow DIVER tokenizer boundaries; '
                       'default recompute, only byte-identical input signatures may reuse')},
        'failures': 0,
        'finite': True,
        'label_boundary': 'verified',
        'cache_hits': int(stats.get('cache_hits', 0)),
        'computed_pairs': int(stats.get('computed_pairs', 0)),
        'shards': int(stats.get('shards', 1)),
        'shard_stats': stats.get('shard_stats', []),
        'batch_fallback': bool(stats.get('batch_fallback', False)),
        'oom_events': stats.get('oom_events', []),
        'consistency': stats.get('consistency'),
        'gpu': stats.get('gpu', gpu_snapshot()),
        'seconds': stats.get('seconds'),
        'peak_gpu_gb': stats.get('peak_gpu_gb'),
        'code_sha': _code_sha(),
        'written_at_utc': _utc_now(),
    })
    return meta


def assemble_domain(root: Path | str, split: str, domain: str,
                    queries: Sequence[Mapping[str, Any]],
                    candidates_by_topic: Sequence[Sequence[Mapping[str, Any]]],
                    entries: Mapping[str, Mapping[str, Any]], header: Mapping[str, Any],
                    stats: dict) -> Path:
    """由已验证缓存组装 raw_diff/features/mask 并原子写出三个交付文件。"""
    root = Path(root)
    n_queries = len(queries)
    k = len(candidates_by_topic[0])
    lookup: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in entries.values():
        key = (str(entry['topic']), str(entry['doc_id']))
        if key in lookup:
            raise CacheProtocolError(f'同一查询/文档存在多个不同最佳块缓存: {key}')
        lookup[key] = entry
    raw = np.empty((n_queries, k), dtype=np.float64)
    best_chunks = np.empty((n_queries, k), dtype=np.int32)
    bge_ranks = np.empty((n_queries, k), dtype=np.float64)
    for i, (q, cands) in enumerate(zip(queries, candidates_by_topic)):
        if len(cands) != k:
            raise ValueError(f'{q["topic"]}: 候选数不一致 {len(cands)} != {k}')
        for j, cand in enumerate(cands):
            doc_id = str(cand['doc_id'])
            best_chunk = _candidate_best_chunk(cand)
            if best_chunk is None:
                raise MissingBestChunkError(f'{q["topic"]}/{doc_id}: 缺 bge_best_chunk')
            best_chunk = int(best_chunk)
            entry = lookup.get((str(q['topic']), doc_id))
            if entry is None:
                raise MissingBestChunkError(f'{q["topic"]}/{doc_id}: 缓存缺少该候选')
            if int(entry['best_chunk']) != best_chunk:
                raise CacheProtocolError(
                    f'{q["topic"]}/{doc_id}: 缓存 best_chunk={entry["best_chunk"]} != {best_chunk}')
            raw[i, j] = float(entry['score'])
            best_chunks[i, j] = best_chunk
            bge_ranks[i, j] = _candidate_bge_rank(cand)
    if not np.isfinite(raw).all():
        raise ValueError(f'{domain}/{split}: 组装后的 raw_diff 含非有限值')
    features, mask = compute_lighton_features(raw, bge_ranks)
    # 回取来源统计：由 BGE 索引块数决定（单块直接正文，多块边界解码）。
    reader = BgeIndexReader(root / 'indexes' / 'bge' / domain)
    extraction = {'full_text_single_chunk': 0, 'bge_chunk_boundary_decode': 0}
    for i, cands in enumerate(candidates_by_topic):
        for j, cand in enumerate(cands):
            doc_id = str(cand['doc_id'])
            idx = reader.doc_index.get(doc_id)
            if idx is None:
                raise MissingBestChunkError(f'BGE 索引缺少文档: {doc_id}')
            source = ('full_text_single_chunk' if int(reader.chunk_counts[idx]) == 1
                      else 'bge_chunk_boundary_decode')
            extraction[source] += 1
    used_entries = {str(lookup[(str(q['topic']), str(c['doc_id']))]['signature']):
                    lookup[(str(q['topic']), str(c['doc_id']))]
                    for q, cands in zip(queries, candidates_by_topic) for c in cands}
    stats = dict(stats)
    stats['extraction'] = extraction
    meta = _build_meta(header, used_entries, raw.astype(np.float32), mask,
                       candidates_by_topic, queries, stats, lookup=lookup)
    fpath, mpath, pair_meta_path = _features_paths(root, split, domain)
    atomic_npz(
        fpath,
        features=features,
        mask=mask,
        raw_diff=raw.astype(np.float32),
        best_chunk=best_chunks,
    )
    atomic_json(mpath, meta)
    atomic_json(pair_meta_path, {
        'schema': 'joint-lighton-pairs-v1',
        'split': split,
        'domain': domain,
        'total_pairs': meta['total_pairs'],
        'cache_hits': meta['cache_hits'],
        'computed_pairs': meta['computed_pairs'],
        'truncated_pairs': meta['truncated_pairs'],
        'truncation_counts': meta['truncation_counts'],
        'prompt_tokens_total': meta['prompt_tokens_total'],
        'template': meta['template'],
        'prompt_sha': meta['prompt_sha'],
        'model_repo': meta['model_repo'],
        'model_revision': meta['model_revision'],
        'model_sha': meta['model_sha'],
        'max_input_tokens': meta['max_input_tokens'],
        'pair_signature_hash': meta['pair_signature_hash'],
        'query_hash': meta['query_hash'],
        'candidate_hash': meta['candidate_hash'],
        'cache_file': str((root / 'cache/lighton' / split / f'{domain}.npz').relative_to(root)),
        'features_file': str(fpath.relative_to(root)),
    })
    return fpath


def _merge_domain(root: Path | str, split: str, domain: str,
                  queries: Sequence[Mapping[str, Any]],
                  candidates_by_topic: Sequence[Sequence[Mapping[str, Any]]],
                  header: Mapping[str, Any], n_shards: int, model_info: Mapping[str, Any],
                  template: str, prompt_sha_value: str, max_input_tokens: int) -> Path | None:
    shard_metas, combined = [], {}
    for shard in range(n_shards):
        npz_path, meta_path = _shard_paths(Path(root), split, domain, shard, n_shards)
        if not npz_path.exists() or not meta_path.exists():
            print(f'WAIT shard {shard}/{n_shards} not ready for {domain}/{split}', flush=True)
            return None
        smeta = read_json(meta_path)
        if smeta.get('shard_schema', smeta.get('schema')) != SCHEMA_SHARD:
            raise CacheProtocolError(f'分片 meta schema 错误: {meta_path}')
        diffs = _header_matches(smeta, header)
        if diffs:
            raise CacheProtocolError(f'分片 meta 与当前协议不一致: {diffs[:3]}')
        if not smeta.get('complete'):
            print(f'WAIT shard {shard}/{n_shards} incomplete for {domain}/{split}', flush=True)
            return None
        shard_entries = load_cache_npz(npz_path)
        validate_entries(shard_entries, model_info, template, prompt_sha_value,
                         max_input_tokens,
                         {str(q['topic']): q for q in queries})
        if smeta.get('signature_hash') is not None and \
                smeta.get('signature_hash') != entries_signature_hash(shard_entries):
            raise CacheProtocolError(f'分片缓存签名哈希不一致: {meta_path}')
        if smeta.get('entry_count') is not None and \
                int(smeta['entry_count']) != len(shard_entries):
            raise CacheProtocolError(f'分片缓存条目数不一致: {meta_path}')
        for sig, entry in shard_entries.items():
            if sig in combined and (
                    abs(combined[sig]['score'] - entry['score']) > 1e-9 or
                    combined[sig]['text_sha'] != entry['text_sha']):
                raise CacheProtocolError(f'分片缓存冲突: {sig[:16]}')
            combined[sig] = entry
        shard_metas.append(smeta)
    expected_topics = {str(q['topic']) for q in queries}
    done_topics: dict[str, int] = {}
    for shard, smeta in enumerate(shard_metas):
        for topic in smeta.get('queries_done', []):
            if topic in done_topics:
                raise CacheProtocolError(f'分片 queries_done 重复 topic: {topic}')
            done_topics[topic] = shard
    if set(done_topics) != expected_topics:
        raise CacheProtocolError(
            f'{domain}/{split}: 分片未覆盖全部查询: missing={sorted(expected_topics - set(done_topics))[:3]}')
    # 每片只允许包含分配给自己的 topic
    for shard, smeta in enumerate(shard_metas):
        for topic in smeta.get('queries_done', []):
            if not shard_for(domain, topic, shard, n_shards):
                raise CacheProtocolError(f'topic {topic} 出现在错误分片 {shard}')
    final_npz, final_meta = _final_cache_paths(Path(root), split, domain)
    save_cache_npz(final_npz, combined)
    aggregate = {
        'cache_hits': sum(int(m.get('cache_hits', 0)) for m in shard_metas),
        'computed_pairs': sum(int(m.get('computed_pairs', 0)) for m in shard_metas),
        'shards': n_shards,
        'shard_stats': [{k: m.get(k) for k in
                         ('shard', 'n_shards', 'cache_hits', 'computed_pairs', 'seconds',
                          'peak_gpu_gb', 'oom_events', 'batch_fallback', 'consistency', 'gpu')}
                        for m in shard_metas],
        'batch_fallback': any(bool(m.get('batch_fallback')) for m in shard_metas),
        'oom_events': [ev for m in shard_metas for ev in (m.get('oom_events') or [])],
        'consistency': next((m.get('consistency') for m in shard_metas
                             if m.get('consistency')), None),
        'gpu': gpu_snapshot(),
        'seconds': sum(float(m.get('seconds') or 0.0) for m in shard_metas),
        'peak_gpu_gb': max([float(m.get('peak_gpu_gb') or 0.0) for m in shard_metas] or [0.0]),
    }
    atomic_json(final_meta, {
        **header,
        'cache_schema': SCHEMA_CACHE,
        'entry_count': len(combined),
        'signature_hash': entries_signature_hash(combined),
        'shards': n_shards,
        'queries_done': sorted(done_topics),
    })
    return assemble_domain(root, split, domain, queries, candidates_by_topic, combined,
                           header, aggregate)


def _try_rebuild_from_final_cache(root: Path, split: str, domain: str,
                                  queries, candidates_by_topic, header,
                                  model_info, template, prompt_sha_value,
                                  max_input_tokens) -> Path | None:
    final_npz, final_meta = _final_cache_paths(root, split, domain)
    if not final_npz.exists() and not final_meta.exists():
        return None
    if not final_npz.exists() or not final_meta.exists():
        raise CacheProtocolError(f'最终缓存文件成对缺失: {final_npz}')
    meta = read_json(final_meta)
    diffs = _header_matches(meta, header)
    if diffs:
        raise CacheProtocolError(
            f'最终 LightOn 缓存与当前协议不一致（旧模型缓存）: {diffs[:3]}')
    entries = load_cache_npz(final_npz)
    if len(entries) != int(meta.get('entry_count', -1)):
        raise CacheProtocolError('最终缓存条目数不一致')
    if entries_signature_hash(entries) != meta.get('signature_hash'):
        raise CacheProtocolError('最终缓存签名哈希不一致')
    queries_by_topic = {str(q['topic']): q for q in queries}
    validate_entries(entries, model_info, template, prompt_sha_value, max_input_tokens,
                     queries_by_topic)
    stats = {
        'cache_hits': len(entries), 'computed_pairs': 0,
        'shards': int(meta.get('shards', 1)),
        'shard_stats': meta.get('shard_stats') or [],
        'batch_fallback': bool(meta.get('batch_fallback', False)),
        'oom_events': meta.get('oom_events') or [],
        'consistency': meta.get('consistency'),
        'gpu': meta.get('gpu'),
        'seconds': meta.get('seconds'),
        'peak_gpu_gb': meta.get('peak_gpu_gb'),
        'extraction': meta.get('extraction') or {},
    }
    return assemble_domain(root, split, domain, queries, candidates_by_topic, entries,
                           header, stats)


def process_domain(root: Path | str, cfg: Mapping[str, Any], cfg_path: Path | str | None,
                   split: str, domain: str, shard: int, n_shards: int,
                   batch_size: int | None = None, max_input_tokens: int | None = None,
                   limit_queries: int | None = None,
                   scorer_factory=None, resolver_factory=None,
                   model_info: Mapping[str, Any] | None = None) -> dict:
    """处理单个域的分片打分与合并；返回摘要（供 CLI/测试使用）。"""
    root = Path(root)
    model_info = dict(model_info or model_identity(cfg))
    template = model_info['template']
    prompt_sha_value = model_info['prompt_sha']
    max_input_tokens = int(max_input_tokens or cfg['lighton'].get('max_input_tokens', 4096))
    queries = load_query_table(root, split, domain)
    candidates_by_topic, _ = load_candidate_table(root, split, domain, queries, cfg)
    n_queries = len(queries)
    k = len(candidates_by_topic[0])
    header = _make_header(cfg, cfg_path, model_info, split, domain, queries,
                          candidates_by_topic, max_input_tokens)
    if _features_complete(root, split, domain, header, n_queries, k):
        print(f'RESUME complete {split}/{domain} features_lighton', flush=True)
        return {'domain': domain, 'split': split, 'status': 'resumed'}
    rebuilt = _try_rebuild_from_final_cache(
        root, split, domain, queries, candidates_by_topic, header, model_info,
        template, prompt_sha_value, max_input_tokens)
    if rebuilt is not None:
        print(f'REBUILT features from final cache {split}/{domain}', flush=True)
        return {'domain': domain, 'split': split, 'status': 'rebuilt'}

    queries_by_topic = {str(q['topic']): q for q in queries}
    assigned_topics = [str(q['topic']) for q in queries
                       if shard_for(domain, str(q['topic']), shard, n_shards)]
    if limit_queries is not None:
        assigned_topics = assigned_topics[:max(0, int(limit_queries))]
    assigned_set = set(assigned_topics)

    shard_npz, shard_meta_path = _shard_paths(root, split, domain, shard, n_shards)
    entries: dict[str, dict] = {}
    shard_meta: dict = {
        **header,
        'shard_schema': SCHEMA_SHARD,
        'shard': shard,
        'n_shards': n_shards,
        'complete': False,
        'queries_done': [],
        'queries_assigned': len(assigned_topics),
        'cache_hits': 0,
        'computed_pairs': 0,
        'extraction': {'full_text_single_chunk': 0, 'bge_chunk_boundary_decode': 0},
        'oom_events': [],
        'batch_fallback': False,
        'consistency': None,
        'seconds': 0.0,
        'peak_gpu_gb': 0.0,
        'gpu': gpu_snapshot(),
        'updated_at_utc': _utc_now(),
    }
    if shard_npz.exists() or shard_meta_path.exists():
        if not shard_npz.exists() or not shard_meta_path.exists():
            raise CacheProtocolError(f'分片缓存文件不完整: {shard_npz}')
        old_meta = read_json(shard_meta_path)
        if old_meta.get('shard_schema', old_meta.get('schema')) != SCHEMA_SHARD:
            raise CacheProtocolError(f'旧分片缓存 schema 不兼容: {shard_meta_path}')
        diffs = _header_matches(old_meta, header)
        if diffs:
            raise CacheProtocolError(f'旧分片缓存与当前协议不一致: {diffs[:3]}')
        entries = load_cache_npz(shard_npz)
        validate_entries(entries, model_info, template, prompt_sha_value,
                         max_input_tokens, queries_by_topic)
        for key in ('seconds', 'peak_gpu_gb', 'batch_fallback', 'oom_events',
                    'consistency', 'complete'):
            if key in old_meta:
                shard_meta[key] = old_meta[key]
        shard_meta['queries_done'] = [t for t in old_meta.get('queries_done', [])
                                      if t in assigned_set]

    # 语料与分块原文解析
    index_dir = root / 'indexes' / 'bge' / domain
    reader = BgeIndexReader(index_dir)
    corpus_ids, corpus_texts = corpus(domain, cfg)
    if resolver_factory is not None:
        resolver = resolver_factory(reader, corpus_ids, corpus_texts)
    else:
        resolver = ChunkTextResolver(
            reader, corpus_ids, corpus_texts,
            tokenizer_getter=lambda: load_bge_tokenizer(cfg))

    scorer = None
    started = time.perf_counter()

    def get_scorer():
        nonlocal scorer
        if scorer is None:
            if scorer_factory is None:
                scorer = load_lighton_scorer(cfg, batch_size=batch_size,
                                             max_input_tokens=max_input_tokens,
                                             template=template)
            else:
                scorer = scorer_factory(cfg, batch_size, max_input_tokens, template)
        return scorer

    def write_shard(complete: bool):
        save_cache_npz(shard_npz, entries)
        meta = dict(shard_meta)
        meta['complete'] = bool(complete)
        meta['entry_count'] = len(entries)
        meta['signature_hash'] = entries_signature_hash(entries)
        meta['seconds'] = shard_meta.get('seconds', 0.0) + (time.perf_counter() - started)
        meta['updated_at_utc'] = _utc_now()
        if scorer is not None and hasattr(scorer, 'peak_gpu_gb'):
            meta['peak_gpu_gb'] = max(float(meta.get('peak_gpu_gb') or 0.0),
                                      float(scorer.peak_gpu_gb()))
        if scorer is not None:
            meta['oom_events'] = list(getattr(scorer, 'oom_events', []) or [])
            meta['batch_fallback'] = bool(getattr(scorer, 'batch_fallback', False))
            meta['consistency'] = getattr(scorer, 'consistency', None)
        atomic_json(shard_meta_path, meta)

    topic_index = {str(q['topic']): i for i, q in enumerate(queries)}
    already_complete_shard = (
        bool(shard_meta.get('complete')) and
        set(assigned_topics) == set(shard_meta.get('queries_done', [])) and
        set(assigned_topics) == set(
            [str(q['topic']) for q in queries
             if shard_for(domain, str(q['topic']), shard, n_shards)]) and
        limit_queries is None)
    if already_complete_shard:
        stored_sig_hash = read_json(shard_meta_path).get('signature_hash')
        if stored_sig_hash != entries_signature_hash(entries):
            raise CacheProtocolError('分片缓存签名哈希与 meta 不一致')
        assigned_topics = []

    for topic in assigned_topics:
        query_row = queries_by_topic[topic]
        cands = candidates_by_topic[topic_index[topic]]
        pair_inputs = []
        for cand in cands:
            doc_id = str(cand['doc_id'])
            best_chunk_raw = _candidate_best_chunk(cand)
            if best_chunk_raw is None:
                raise MissingBestChunkError(f'{topic}/{doc_id}: 缺 bge_best_chunk')
            best_chunk = int(best_chunk_raw)
            passage, source = resolver.resolve(doc_id, best_chunk)
            text_sha = hash_text(passage)
            sig = pair_signature(model_info, template, prompt_sha_value, max_input_tokens,
                                 query_row, doc_id, best_chunk, text_sha)
            supplied = cand.get('bge_text_sha')
            pair_inputs.append({
                'doc_id': doc_id, 'best_chunk': best_chunk, 'passage': passage,
                'text_sha': text_sha, 'signature': sig,
                'supplied_text_sha': supplied,
            })
        new_pairs = [p for p in pair_inputs if p['signature'] not in entries]
        for p in pair_inputs:
            if p['signature'] in entries:
                shard_meta['cache_hits'] = int(shard_meta.get('cache_hits', 0)) + 1
        if new_pairs:
            active_scorer = get_scorer()
            if (getattr(active_scorer, 'consistency', None) is None and
                    not getattr(active_scorer, 'consistency_checked', False) and
                    hasattr(active_scorer, 'consistency_check')):
                sample_prompts = []
                for pair in new_pairs[:2]:
                    prompt, _flags = active_scorer.build_pair_prompt(
                        query_row, pair['passage'])
                    sample_prompts.append(prompt)
                active_scorer.consistency_check(sample_prompts)
                setattr(active_scorer, 'consistency_checked', True)
            results = score_pairs(active_scorer, query_row, new_pairs)
            for p, result in zip(new_pairs, results):
                entry = {
                    'signature': p['signature'],
                    'score': float(result['score']),
                    'prompt_tokens': int(result['prompt_tokens']),
                    'trunc_flags': int(result['trunc_flags']),
                    'prompt_input_sha': str(result['prompt_input_sha']),
                    'text_sha': p['text_sha'],
                    'topic': topic,
                    'doc_id': p['doc_id'],
                    'best_chunk': int(p['best_chunk']),
                }
                entries[p['signature']] = entry
                shard_meta['computed_pairs'] = int(shard_meta.get('computed_pairs', 0)) + 1
        done = set(shard_meta.get('queries_done', []))
        done.add(topic)
        shard_meta['queries_done'] = [t for t in assigned_topics if t in done]
        write_shard(False)
        print(f'SCORED {domain}/{split} shard {shard}/{n_shards} '
              f'{len(shard_meta["queries_done"])}/{len(assigned_topics)} {topic}', flush=True)

    expected_assigned = [str(q['topic']) for q in queries
                         if shard_for(domain, str(q['topic']), shard, n_shards)]
    all_assigned_processed = already_complete_shard or (
        set(assigned_topics) == set(expected_assigned))
    if limit_queries is None and not already_complete_shard:
        write_shard(all_assigned_processed)
    if limit_queries is not None:
        print(f'PARTIAL {domain}/{split}: limit_queries={limit_queries}; 不合并', flush=True)
        return {'domain': domain, 'split': split, 'status': 'partial',
                'entries': len(entries)}
    merged = _merge_domain(root, split, domain, queries, candidates_by_topic, header,
                           n_shards, model_info, template, prompt_sha_value,
                           max_input_tokens)
    if merged is not None:
        print(f'MERGED {split}/{domain} -> {merged}', flush=True)
        return {'domain': domain, 'split': split, 'status': 'merged', 'path': str(merged)}
    print(f'SHARD complete {domain}/{split} {shard}/{n_shards}; waiting for other shards',
          flush=True)
    return {'domain': domain, 'split': split, 'status': 'shard_complete',
            'entries': len(entries)}


def merge_only(root: Path | str, cfg: Mapping[str, Any], cfg_path: Path | str | None,
               split: str, domain: str, n_shards: int) -> dict:
    root = Path(root)
    model_info = model_identity(cfg)
    template = model_info['template']
    max_input_tokens = int(cfg['lighton'].get('max_input_tokens', 4096))
    queries = load_query_table(root, split, domain)
    candidates_by_topic, _ = load_candidate_table(root, split, domain, queries, cfg)
    header = _make_header(cfg, cfg_path, model_info, split, domain, queries,
                          candidates_by_topic, max_input_tokens)
    if _features_complete(root, split, domain, header, len(queries),
                          len(candidates_by_topic[0])):
        print(f'RESUME complete {split}/{domain} features_lighton', flush=True)
        return {'domain': domain, 'split': split, 'status': 'resumed'}
    merged = _merge_domain(root, split, domain, queries, candidates_by_topic, header,
                           n_shards, model_info, template, model_info['prompt_sha'],
                           max_input_tokens)
    if merged is None:
        raise RuntimeError(f'{domain}/{split}: 仍有分片未完成，无法合并')
    print(f'MERGED {split}/{domain} -> {merged}', flush=True)
    return {'domain': domain, 'split': split, 'status': 'merged', 'path': str(merged)}


# --------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='联合重排运行根 R')
    parser.add_argument('--stage', choices=['score', 'merge'], default='score')
    parser.add_argument('--split', choices=['train', 'dev'], required=True)
    parser.add_argument('--domains', nargs='+')
    parser.add_argument('--shard', default='0/1',
                        help="分片 'i/n'（也兼容整数配合 --shards）")
    parser.add_argument('--shards', type=int)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--max-input-tokens', type=int)
    parser.add_argument('--limit-queries', type=int,
                        help='只处理每片前 N 个查询做小样，不合并、不写最终特征')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    cfg = load_cfg(args.config)
    enforce_offline_env()
    shard, n_shards = parse_shard_spec(args.shard, args.shards)
    domains = list(args.domains or cfg['domains'])
    unknown = [d for d in domains if d not in cfg['domains']]
    if unknown:
        raise ValueError(f'未知领域: {unknown}')
    if not args.root.exists():
        raise FileNotFoundError(f'运行根不存在: {args.root}')
    results = []
    for domain in domains:
        if args.stage == 'merge':
            results.append(merge_only(args.root, cfg, args.config, args.split, domain,
                                      n_shards))
        else:
            results.append(process_domain(
                args.root, cfg, args.config, args.split, domain, shard, n_shards,
                batch_size=args.batch_size, max_input_tokens=args.max_input_tokens,
                limit_queries=args.limit_queries))
    print(json.dumps({'stage': args.stage, 'split': args.split, 'shard': f'{shard}/{n_shards}',
                      'results': results}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
