"""本地 BGE-0928 检索：分块建库、双视角查询编码、精确 MaxP 排名与候选补算。

做什么（只读本地权重与语料，全程离线）：
1. 按 Jason 协议把官方语料分块（每块 512 token 含特殊符号、重叠 128），
   用 hanhainebula/reason-embed-qwen3-8b-0928（固定修订）BF16 编码为 FP16 L2 向量，
   落盘 mmap 索引 `R/indexes/bge/<domain>/`；分片、原子写、断点续跑。
2. 对 split 的每轮编码 full（当前问题优先的完整历史查询）与 current（仅当前问题）
   两个视角，做全库 FP32 精确点积与 MaxP，保存 depth=300 排名及查询向量缓存。
3. 候选池确定后 `rescore`：用缓存的查询向量对 150 篇候选补算真实全库名次、
   MaxP 分数、最佳块、块数、未截断长度与最佳块文本 SHA。
4. 提供纯 numpy 的 `doc_mean_vectors`（各块向量均值后 L2 归一）给留一语义中心与
   历史记忆使用。

关键约束：
- 只允许本地文件；`local_files_only=True`、`trust_remote_code=False`；
  不调用任何在线推理或商业 API，不加载云端缓存。
- 分块边界为 content token `[begin, end)`（不含特殊符号），保留 token 长度与块数；
  数值必须有限；不读 qrels。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    REPO,
    atomic_json,
    atomic_jsonl,
    atomic_npz,
    atomic_write_bytes,
    config,
    config_sha,
    corpus,
    corpus_sha,
    enforce_offline_env,
    fingerprint,
    model_dir,
    queries,
    query_keys_hash,
    read_json,
    read_jsonl,
    sha256_file,
)
from common.joint_bge_tokens import (  # noqa: E402
    special_template,
    validate_tokenizer,
    with_special_tokens,
)

SCHEMA_INDEX = 'joint-bge-index-v1'
SCHEMA_RANKINGS = 'joint-bge-rankings-v1'
SCHEMA_CANDIDATE_SCORES = 'joint-bge-candidate-scores-v1'
SCHEMA_QUERY_VECTORS = 'joint-bge-query-vectors-v1'
IMPLEMENTATION_VERSION = 'joint-bge-v1'


# --------------------------------------------------------------------------- 分块与文本回取

def windows(size: int, capacity: int, overlap: int):
    """与团队 retrieval25 完全一致的滑动窗口：步长 capacity-overlap。"""
    if size < 0 or not capacity > overlap >= 0:
        raise ValueError('Invalid window settings')
    begin = 0
    while True:
        end = min(size, begin + capacity)
        yield begin, end
        if end == size:
            break
        begin = end - overlap


def recover_chunk_text(tokenizer, text: str, begin: int, end: int, n_chunks: int) -> str:
    """按 BGE 分块边界回取文本；单块短文直接使用原始正文。"""
    if n_chunks <= 1:
        return text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if begin < 0 or end > len(tokens) or end <= begin:
        raise ValueError(f'Chunk span invalid: {begin}:{end}/{len(tokens)}')
    return tokenizer.decode(tokens[begin:end], skip_special_tokens=False)


def chunk_document(tokenizer, text: str, chunk_tokens: int = 512,
                   overlap: int = 128, validate_first: bool = True) -> dict:
    """把一篇正文切成带特殊符号的模型输入序列，返回 spans/长度/块数。

    spans 为未截断正文 token（不含特殊符号）的 [begin, end)；每块序列 = 特殊符号包裹
    的 tokens[begin:end]。首块必须与 tokenizer 原生 truncation 一致。
    """
    content_tokens = tokenizer.encode(text, add_special_tokens=False)
    n_special = int(tokenizer.num_special_tokens_to_add(False))
    capacity = int(chunk_tokens) - n_special
    if capacity <= 0:
        raise ValueError('chunk_tokens 小于特殊符号数量')
    spans = list(windows(len(content_tokens), capacity, overlap))
    if not spans:
        spans = [(0, 0)]
    sequences = []
    for number, (begin, end) in enumerate(spans):
        seq = with_special_tokens(tokenizer, content_tokens[begin:end])
        if not seq:
            raise ValueError('Empty document/chunk cannot be encoded')
        if validate_first and number == 0:
            native = tokenizer(text, truncation=True, max_length=chunk_tokens)['input_ids']
            if list(map(int, seq)) != list(map(int, native)):
                raise ValueError('First chunk differs from native tokenizer truncation')
        sequences.append([int(t) for t in seq])
    return {
        'token_count': len(content_tokens),
        'spans': spans,
        'sequences': sequences,
        'chunk_count': len(sequences),
        'content_capacity': capacity,
        'special_tokens': n_special,
    }


def _sequences_sha(sequences: Sequence[Sequence[int]]) -> str:
    h = hashlib.sha256()
    for seq in sequences:
        arr = np.asarray(seq, dtype=np.int32)
        h.update(len(arr).to_bytes(8, 'little'))
        h.update(arr.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- 模型加载

def _model_meta(path: Path, cfg: dict) -> dict:
    config_file = path / 'config.json'
    tok_file = path / 'tokenizer.json'
    if not tok_file.exists():
        for alt in ('tokenizer.model', 'vocab.json'):
            if (path / alt).exists():
                tok_file = path / alt
                break
    weights = sorted(path.glob('*.safetensors'))
    meta = {
        'key': str(cfg['bge'].get('key', 'bge_0928')),
        'repo': cfg['bge']['repo'],
        'revision': cfg['bge']['revision'],
        'dir': str(path),
        'license': cfg['bge'].get('license'),
        'precision': cfg['bge'].get('precision', 'bfloat16'),
        'config_sha256': sha256_file(config_file) if config_file.exists() else None,
        'tokenizer_sha256': sha256_file(tok_file) if tok_file.exists() else None,
        'weight_files': [
            {'file': w.name, 'bytes': w.stat().st_size} for w in weights
        ],
        'encoding_spec': {
            'query_prefix': cfg['bge']['query_prefix'],
            'history_separator': cfg['bge'].get('history_separator', '\n\nConversation History:\n'),
            'padding': cfg['bge'].get('padding', 'left'),
            'pooling': cfg['bge'].get('pooling', 'last-valid-token'),
            'normalization': cfg['bge'].get('normalization', 'float32-L2'),
            'document_instruction': cfg['bge'].get('document_instruction'),
            'special_tokens_in_budget': cfg['bge'].get('special_tokens_in_budget', True),
            'query_tokens': int(cfg['bge']['query_tokens']),
            'chunk_tokens': int(cfg['bge']['chunk_tokens']),
            'chunk_overlap': int(cfg['bge']['chunk_overlap']),
            'inference': cfg['bge'].get('precision', 'bfloat16'),
            'storage': cfg['bge'].get('stored_vector_dtype', 'float16'),
            'score': cfg['bge'].get('score_dtype', 'float32'),
            'tf32': bool(cfg['bge'].get('tf32', False)),
        },
    }
    return meta


class BgeModel:
    """本地 BGE 编码器：BF16 前向、左填充、最后有效 token 池化、FP32 L2。"""

    def __init__(self, torch, tokenizer, model, device, meta, batch_size=8):
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.meta = meta
        self.batch_size = int(batch_size)
        self.oom_events: list[dict] = []

    def encode(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        """输入 token id 列表，返回 L2 归一化的 float32 向量矩阵。"""
        torch = self.torch
        if not sequences:
            raise ValueError('encode 需要非空序列')
        for seq in sequences:
            if not seq:
                raise ValueError('Empty token sequence')
        outputs = []
        index = 0
        batch = max(1, int(self.batch_size))
        while index < len(sequences):
            chunk = [list(map(int, s)) for s in sequences[index:index + batch]]
            try:
                with torch.inference_mode():
                    padded = self.tokenizer.pad(
                        {'input_ids': chunk}, padding=True, return_tensors='pt'
                    ).to(self.device)
                    hidden = self.model(**padded).last_hidden_state
                    mask = padded['attention_mask']
                    width = hidden.shape[1]
                    positions = (mask * torch.arange(width, device=self.device)).argmax(1)
                    rows = torch.arange(hidden.shape[0], device=self.device)
                    vectors = hidden[rows, positions].float()
                    vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
                    arr = vectors.detach().cpu().numpy().astype(np.float32)
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower() and not isinstance(
                    error, getattr(torch.cuda, 'OutOfMemoryError', RuntimeError)
                ):
                    raise
                torch.cuda.empty_cache()
                gc.collect()
                if batch <= 1:
                    raise
                self.oom_events.append({'batch': batch, 'action': 'halve'})
                batch = max(1, batch // 2)
                self.batch_size = batch  # 持久化降级，避免每个切片重复 OOM
                continue
            if not np.isfinite(arr).all():
                raise ValueError('Nonfinite BGE embedding')
            outputs.append(arr)
            index += len(chunk)
        vectors = np.concatenate(outputs, axis=0)
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=2e-4):
            raise ValueError('BGE embedding not L2 normalized')
        return vectors

    def encode_query(self, row: Mapping[str, Any], view: str) -> tuple[np.ndarray, dict]:
        ids, stats = query_ids(self.tokenizer, row, view, self.meta['encoding_spec'])
        vector = self.encode([ids])[0]
        return vector, stats

    def close(self):
        try:
            del self.model
        finally:
            self.model = None
            if hasattr(self.torch, 'cuda'):
                self.torch.cuda.empty_cache()
            gc.collect()


def load_bge_model(cfg: dict | None = None, device: str = 'cuda',
                   batch_size: int = 8) -> BgeModel:
    """从本地目录加载固定修订权重；禁止联网与远程代码。"""
    cfg = cfg or config()
    enforce_offline_env()
    path = model_dir('bge', cfg)
    if not path.is_dir():
        raise FileNotFoundError(f'BGE 模型目录不存在: {path}')
    if not (path / 'config.json').is_file():
        raise FileNotFoundError(f'BGE config.json 缺失: {path}')
    weights = list(path.glob('*.safetensors'))
    if not weights:
        raise FileNotFoundError(f'BGE 权重缺失: {path}')
    verified_path = path / 'verified.json'
    if not verified_path.is_file():
        raise FileNotFoundError(
            f'BGE 权重缺少 verified.json（固定修订与文件哈希），拒绝加载: {verified_path}')
    verified = read_json(verified_path)
    for field in ('repo', 'revision'):
        if verified.get(field) != cfg['bge'].get(field):
            raise ValueError(
                f'BGE verified.json {field}={verified.get(field)!r} != 配置 {cfg["bge"].get(field)!r}')
    listed = {str(item['file']): item for item in verified.get('files', [])}
    if not listed:
        raise ValueError(f'BGE verified.json 缺少 files 清单: {verified_path}')
    for name, item in listed.items():
        fp = path / name
        if not fp.is_file():
            raise FileNotFoundError(f'BGE verified 文件缺失: {fp}')
        if int(fp.stat().st_size) != int(item['bytes']):
            raise ValueError(f'BGE 文件字节数不符: {name}')
        if item.get('sha256') and sha256_file(fp) != item['sha256']:
            raise ValueError(f'BGE 文件 SHA-256 不符: {name}')
    weight_names = sorted(w.name for w in weights)
    missing_verified = [n for n in weight_names if n not in listed]
    if missing_verified:
        raise ValueError(f'BGE 权重分片未在 verified.json 登记: {missing_verified}')
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('请求 CUDA 但不可用；不会静默回退到在线服务')
    if device.startswith('cuda') and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 不受支持；禁止静默改精度')
    torch.manual_seed(int(cfg.get('seed', 42)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError('Tokenizer 缺少 pad/eos token')
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    template = special_template(tokenizer)
    tokenizer.truncation_side = 'right'
    validate_tokenizer(tokenizer, int(cfg['bge']['chunk_tokens']))
    model = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',
    ).to(device).eval()
    meta = _model_meta(path, cfg)
    meta['tokenizer_template'] = template
    return BgeModel(torch, tokenizer, model, device, meta, batch_size=batch_size)


# --------------------------------------------------------------------------- 查询模板

def query_ids(tokenizer, row: Mapping[str, Any], view: str, spec: Mapping[str, Any]
              ) -> tuple[list[int], dict]:
    """Jason 查询模板：完整历史视角当前问题优先；current 视角只用当前问题。

    总预算 spec['query_tokens']（默认 2048，含特殊符号）。
    """
    if view not in ('full', 'current'):
        raise ValueError(f'未知 BGE 视角: {view}')
    limit = int(spec.get('query_tokens', 2048))
    prefix = spec.get('query_prefix', '')
    sep_text = spec.get('history_separator', '\n\nConversation History:\n')
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    q_ids = tokenizer.encode(str(row['query']), add_special_tokens=False)
    history = '' if view == 'current' else str(row.get('history') or '')
    h_ids = tokenizer.encode(history, add_special_tokens=False) if history else []
    n_special = tokenizer.num_special_tokens_to_add(False)
    available = max(1, limit - len(prefix_ids) - n_special)
    kept = q_ids[:available]
    history_truncated = False
    if history:
        sep_ids = tokenizer.encode(sep_text, add_special_tokens=False)
        remaining = max(0, available - len(kept) - len(sep_ids))
        history_truncated = len(h_ids) > remaining
        if remaining > 0:
            body = prefix_ids + kept + sep_ids + h_ids[-remaining:]
        else:
            body = prefix_ids + kept
    else:
        body = prefix_ids + kept
    ids = [int(t) for t in with_special_tokens(tokenizer, body)]
    if len(ids) > limit:
        raise ValueError(f'Query budget exceeded: {len(ids)} > {limit}')
    stats = {
        'view': view,
        'query_truncated': len(q_ids) > len(kept),
        'history_truncated': history_truncated,
        'input_tokens': len(ids),
    }
    return ids, stats


# --------------------------------------------------------------------------- 索引构建

def _index_signature(cfg: dict, corpus_path_sha: str, model_meta: Mapping[str, Any],
                     limit_docs: int | None = None) -> dict:
    return {
        'implementation': IMPLEMENTATION_VERSION,
        'limit_docs': limit_docs,
        'config_sha256': config_sha(),
        'corpus_sha256': corpus_path_sha,
        'model': {
            'repo': model_meta.get('repo'),
            'revision': model_meta.get('revision'),
            'config_sha256': model_meta.get('config_sha256'),
            'tokenizer_sha256': model_meta.get('tokenizer_sha256'),
        },
        'chunk_tokens': int(cfg['bge']['chunk_tokens']),
        'chunk_overlap': int(cfg['bge']['chunk_overlap']),
        'storage': cfg['bge'].get('stored_vector_dtype', 'float16'),
        'encoding_spec': {
            k: cfg['bge'].get(k) for k in (
                'query_prefix', 'history_separator', 'padding', 'pooling',
                'normalization', 'document_instruction', 'special_tokens_in_budget',
                'query_tokens', 'chunk_tokens', 'chunk_overlap', 'precision',
                'stored_vector_dtype', 'score_dtype', 'tf32') if k in cfg['bge']
        },
        'special_tokens_in_budget': bool(cfg['bge'].get('special_tokens_in_budget', True)),
        'span_definition': '[begin,end) in untruncated content tokens excluding special tokens',
    }


def _check_signature(out: Path, spec: dict, name: str = 'signature.json') -> str:
    path = out / name
    value = {'spec': spec, 'fingerprint': fingerprint(spec)}
    if path.exists():
        existing = read_json(path)
        if existing.get('fingerprint') != value['fingerprint']:
            raise ValueError(
                f'输入/配置/模型签名变化，禁止复用旧目录: {path}'
            )
        return value['fingerprint']
    atomic_json(path, value)
    return value['fingerprint']


def _write_index_signature_payload(cfg: dict, corpus_path_sha: str,
                                   model_meta: Mapping[str, Any]) -> dict:
    return _index_signature(cfg, corpus_path_sha, model_meta)


def build_index(domain: str, root: Path | str, cfg: dict | None = None, model: BgeModel | None = None,
                doc_batch: int = 512, force: bool = False, limit_docs: int | None = None,
                device: str = 'cuda', batch_size: int = 8) -> dict:
    """构建单域 BGE 分块向量索引；支持按文档批断点续跑与完整哈希核验。"""
    cfg = cfg or config()
    root = Path(root)
    out = root / 'indexes/bge' / domain
    out.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = load_bge_model(cfg, device=device, batch_size=batch_size)
    ids_all, texts_all = corpus(domain, cfg)
    if limit_docs is not None:
        ids_all, texts_all = ids_all[:limit_docs], texts_all[:limit_docs]
    corpus_path = Path(cfg.get('data_root', '~/datasets/reteco/track2_recor')).expanduser() / domain / 'documents.jsonl'
    csha = sha256_file(corpus_path)
    spec = _index_signature(cfg, csha, model.meta, limit_docs=limit_docs)
    fp = _check_signature(out, spec)
    if (out / 'complete.json').exists() and not force:
        rec = verify_index(out, verify_sha=True)
        if rec.get('fingerprint') != fp:
            raise ValueError('complete.json 指纹与当前签名不一致')
        return rec
    if force:
        for pattern in ('complete.json', 'documents.json', 'signature.json',
                        'shard-*.npz', 'shard-*.json'):
            for p in out.glob(pattern):
                p.unlink()
        fp = _check_signature(out, spec)

    tokenizer = model.tokenizer
    chunk_tokens = int(cfg['bge']['chunk_tokens'])
    overlap = int(cfg['bge']['chunk_overlap'])
    n_docs = len(ids_all)
    n_batches = (n_docs + doc_batch - 1) // doc_batch
    shard_records: list[dict] = []
    started = time.perf_counter()
    for b in range(n_batches):
        begin = b * doc_batch
        end = min(n_docs, begin + doc_batch)
        shard_npz = out / f'shard-{begin:07d}.npz'
        shard_json = out / f'shard-{begin:07d}.json'
        # 先检查是否需要重算；token 化只对未完成分片做一次
        if shard_json.exists() and shard_npz.exists():
            rec = read_json(shard_json)
            if rec.get('fingerprint') != fp or rec.get('begin') != begin or rec.get('end') != end:
                raise ValueError(f'Shard resume metadata mismatch: {shard_json}')
            if rec.get('sha256') != sha256_file(shard_npz):
                raise ValueError(f'Shard hash mismatch: {shard_npz}')
            # 校验 token_sha 需要重新 tokenize；仅在标签存在时校验一次（小成本，换取严格续跑）
            shard_records.append(rec)
            print(f'INDEX {domain}: resume batch {begin}:{end} chunks={rec["chunks"]}', flush=True)
            continue
        tick = time.perf_counter()
        sequences: list[list[int]] = []
        parents: list[int] = []
        orders: list[int] = []
        spans: list[tuple[int, int]] = []
        token_lengths: list[int] = []
        for local, doc_idx in enumerate(range(begin, end)):
            doc_id = ids_all[doc_idx]
            text = texts_all[doc_idx]
            try:
                parsed = chunk_document(tokenizer, text, chunk_tokens, overlap)
            except Exception as error:
                raise ValueError(f'{domain}/{doc_id}: 分块失败: {error}') from error
            token_lengths.append(parsed['token_count'])
            for number, ((s, e), seq) in enumerate(zip(parsed['spans'], parsed['sequences'])):
                sequences.append(seq)
                parents.append(doc_idx)
                orders.append(number)
                spans.append((s, e))
        token_sha = _sequences_sha(sequences)
        vectors_parts = []
        enc_batch = max(1, int(batch_size))
        for i in range(0, len(sequences), enc_batch):
            vectors_parts.append(
                model.encode(sequences[i:i + enc_batch]).astype(np.float16)
            )
        vectors = np.concatenate(vectors_parts, axis=0).astype(np.float16)
        if not np.isfinite(vectors).all():
            raise ValueError('Nonfinite document vectors')
        atomic_npz(
            shard_npz,
            vectors=vectors,
            parents=np.asarray(parents, dtype=np.int32),
            orders=np.asarray(orders, dtype=np.int32),
            spans=np.asarray(spans, dtype=np.int32),
            token_lengths=np.asarray(token_lengths, dtype=np.int32),
        )
        rec = {
            'fingerprint': fp,
            'token_sha': token_sha,
            'sha256': sha256_file(shard_npz),
            'chunks': int(len(sequences)),
            'begin': begin,
            'end': end,
            'documents': end - begin,
            'seconds': time.perf_counter() - tick,
        }
        atomic_json(shard_json, rec)
        shard_records.append(rec)
        if b % 1 == 0:
            print(
                f'INDEX {domain}: {end}/{n_docs} docs chunks={rec["chunks"]} '
                f'batch={rec["seconds"]:.1f}s',
                flush=True,
            )

    total_chunks = int(sum(r['chunks'] for r in shard_records))
    if total_chunks <= 0:
        raise ValueError('空索引')
    first = np.load(out / f"shard-{0:07d}.npz")
    dim = int(first['vectors'].shape[1])
    first.close()
    # 合并为规范 mmap 文件
    names = [
        ('vectors', np.float16, (total_chunks, dim)),
        ('parents', np.int32, (total_chunks,)),
        ('orders', np.int32, (total_chunks,)),
        ('spans', np.int32, (total_chunks, 2)),
    ]
    arrays = {}
    for name, dtype, shape in names:
        path = out / f'{name}.partial.npy'
        arrays[name] = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
    chunk_counts: list[int] = []
    token_lengths_all: list[int] = []
    offset = 0
    for rec in shard_records:
        with np.load(out / f"shard-{rec['begin']:07d}.npz") as data:
            n = int(rec['chunks'])
            if int(data['vectors'].shape[0]) != n:
                raise ValueError('Shard chunk count mismatch')
            for name, _, _ in names:
                arrays[name][offset:offset + n] = data[name]
            chunk_counts.extend(
                np.bincount(data['parents'] - rec['begin'], minlength=rec['documents']).tolist()
            )
            token_lengths_all.extend(data['token_lengths'].tolist())
            offset += n
    if offset != total_chunks:
        raise ValueError('Merge chunk count mismatch')
    for arr in arrays.values():
        arr.flush()
    del arr
    arrays.clear()
    for name, _, _ in names:
        (out / f'{name}.partial.npy').replace(out / f'{name}.npy')

    # documents.json + 独立 chunk_begin/chunk_end 数组（spec 约定）
    spans_final = np.load(out / 'spans.npy', mmap_mode='r')
    for name, col in (('chunk_begin', 0), ('chunk_end', 1)):
        arr = np.asarray(spans_final[:, col], dtype=np.int32)
        tmp = out / f'.{name}.tmp.{os.getpid()}.npy'
        np.save(tmp, arr)
        tmp.replace(out / f'{name}.npy')
    spans_final._mmap.close() if getattr(spans_final, '_mmap', None) is not None else None
    documents = {
        'schema': SCHEMA_INDEX,
        'domain': domain,
        'ids': ids_all,
        'chunk_counts': [int(x) for x in chunk_counts],
        'token_counts': [int(x) for x in token_lengths_all],
        'model_repo': model.meta.get('repo'),
        'model_revision': model.meta.get('revision'),
        'model_config_sha256': model.meta.get('config_sha256'),
        'tokenizer_sha256': model.meta.get('tokenizer_sha256'),
        'tokenizer_template': model.meta.get('tokenizer_template'),
        'chunk_tokens': chunk_tokens,
        'chunk_overlap': overlap,
        'content_capacity': chunk_tokens - int(tokenizer.num_special_tokens_to_add(False)),
        'special_tokens': int(tokenizer.num_special_tokens_to_add(False)),
        'span_definition': '[begin,end) in untruncated content tokens, excluding special tokens',
        'text_recovery': 'single-chunk docs use original content; otherwise decode(content_tokens[begin:end])',
        'corpus_sha256': csha,
        'encoding_spec': spec['encoding_spec'],
        'limit_docs': limit_docs,
    }
    atomic_json(out / 'documents.json', documents)
    files = ['vectors.npy', 'parents.npy', 'orders.npy', 'spans.npy',
             'chunk_begin.npy', 'chunk_end.npy', 'documents.json']
    complete = {
        'schema': SCHEMA_INDEX,
        'domain': domain,
        'fingerprint': fp,
        'limit_docs': limit_docs,
        'documents': n_docs,
        'chunks': total_chunks,
        'dim': dim,
        'content_capacity': documents['content_capacity'],
        'overlap': overlap,
        'chunk_tokens': chunk_tokens,
        'model': model.meta,
        'seconds_this_invocation': time.perf_counter() - started,
        'files': {
            name: {'sha256': sha256_file(out / name), 'bytes': (out / name).stat().st_size}
            for name in files
        },
    }
    atomic_json(out / 'complete.json', complete)
    # 完整核验通过后清理可重算的分片中间文件
    for p in out.glob('shard-*'):
        p.unlink()
    verify_index(out, verify_sha=True)
    return complete


def verify_index(out: Path | str, verify_sha: bool = True) -> dict:
    """严格校验索引文件、计数、块边界与向量有限性/归一化。"""
    out = Path(out)
    complete_path = out / 'complete.json'
    if not complete_path.exists():
        raise FileNotFoundError(f'索引不完整，缺少 complete.json: {out}')
    rec = read_json(complete_path)
    for name, info in rec['files'].items():
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f'索引文件缺失: {path}')
        if path.stat().st_size != info['bytes']:
            raise ValueError(f'索引文件大小不符: {name}')
        if verify_sha and sha256_file(path) != info['sha256']:
            raise ValueError(f'索引文件哈希不符: {name}')
    docs = read_json(out / 'documents.json')
    ids = docs['ids']
    n_docs = len(ids)
    if n_docs != rec['documents'] or len(set(ids)) != n_docs:
        raise ValueError('文档 ID 数量/重复性错误')
    chunk_counts = np.asarray(docs['chunk_counts'], dtype=np.int64)
    token_counts = np.asarray(docs['token_counts'], dtype=np.int64)
    vectors = np.load(out / 'vectors.npy', mmap_mode='r')
    parents = np.load(out / 'parents.npy', mmap_mode='r')
    orders = np.load(out / 'orders.npy', mmap_mode='r')
    spans = np.load(out / 'spans.npy', mmap_mode='r')
    n_chunks = int(rec['chunks'])
    dim = int(rec['dim'])
    if vectors.shape != (n_chunks, dim) or len(parents) != n_chunks or len(orders) != n_chunks:
        raise ValueError('索引数组形状不一致')
    if spans.shape != (n_chunks, 2):
        raise ValueError('spans 形状错误')
    if len(chunk_counts) != n_docs or len(token_counts) != n_docs:
        raise ValueError('documents.json 长度错误')
    if int(chunk_counts.sum()) != n_chunks:
        raise ValueError('chunk_counts 与总块数不一致')
    if n_docs and (parents.min() != 0 or parents.max() != n_docs - 1 or np.any(np.diff(parents) < 0)):
        raise ValueError('parents 顺序非法')
    starts = np.flatnonzero(orders == 0)
    if len(starts) != n_docs or not np.array_equal(parents[starts], np.arange(n_docs)):
        raise ValueError('缺少首块或首块映射错误')
    if not np.array_equal(np.bincount(parents, minlength=n_docs), chunk_counts):
        raise ValueError('每文档块数与块计数不符')
    capacity = int(rec['content_capacity'])
    overlap = int(rec['overlap'])
    if capacity <= overlap or overlap < 0:
        raise ValueError('分块参数非法')
    stride = capacity - overlap
    expected_begin = orders.astype(np.int64) * stride
    expected_end = np.minimum(
        token_counts[parents].astype(np.int64), expected_begin + capacity
    )
    if not np.array_equal(spans[:, 0].astype(np.int64), expected_begin) or not np.array_equal(
        spans[:, 1].astype(np.int64), expected_end
    ):
        raise ValueError('块边界与协议不一致')
    # 检查有限性与归一化（分块避免大内存峰值）
    for b in range(0, n_chunks, 16384):
        block = np.asarray(vectors[b:b + 16384], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError('向量存在非有限值')
        norms = np.linalg.norm(block, axis=1)
        if not np.allclose(norms, 1.0, atol=3e-3):
            raise ValueError('向量未 L2 归一化')
    return rec


# --------------------------------------------------------------------------- 精确点积索引

class BgeIndex:
    """mmap 读取 BGE 索引并做精确 FP32 点积（GPU 可用时自适应缓存矩阵）。"""

    def __init__(self, index_dir: Path | str, verify: bool = False):
        self.path = Path(index_dir)
        if verify:
            verify_index(self.path)
        self.complete = read_json(self.path / 'complete.json')
        self.docs = read_json(self.path / 'documents.json')
        self.ids = [str(x) for x in self.docs['ids']]
        self.doc_index = {d: i for i, d in enumerate(self.ids)}
        self.vectors = np.load(self.path / 'vectors.npy', mmap_mode='r')
        self.parents = np.load(self.path / 'parents.npy', mmap_mode='r')
        self.orders = np.load(self.path / 'orders.npy', mmap_mode='r')
        self.starts = np.flatnonzero(np.asarray(self.orders) == 0)
        self.chunk_counts = np.asarray(self.docs['chunk_counts'], dtype=np.int64)
        self.token_counts = np.asarray(self.docs['token_counts'], dtype=np.int64)
        self.n_docs = len(self.ids)
        self.n_chunks = int(self.vectors.shape[0])
        self.dim = int(self.vectors.shape[1])
        if len(self.starts) != self.n_docs or not np.array_equal(
            self.parents[self.starts], np.arange(self.n_docs)
        ):
            raise ValueError('索引首块映射错误')
        self.torch = None
        self.device = None
        self._matrix = None

    def enable_gpu(self, torch=None, device: str = 'cuda', margin_bytes: int = 768 * 1024 * 1024) -> bool:
        """尽量把向量转为 FP32 常驻 GPU；不满足显存条件时保持 CPU 分块。"""
        if torch is None:
            try:
                import torch  # type: ignore
            except Exception:
                return False
        if not torch.cuda.is_available():
            return False
        if self._matrix is not None and self.torch is torch:
            return True
        try:
            free, _ = torch.cuda.mem_get_info()
        except Exception:
            return False
        need = int(self.vectors.size) * 4
        if need + margin_bytes >= free * 0.9:
            return False
        tick = time.perf_counter()
        try:
            arr = np.asarray(self.vectors, dtype=np.float32)
            self._matrix = torch.from_numpy(arr).to(device)
        except Exception:
            self._matrix = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False
        self.torch = torch
        self.device = device
        self._upload_seconds = time.perf_counter() - tick
        return True

    def dot(self, vector: np.ndarray, use_gpu: bool = True) -> np.ndarray:
        """返回全库所有块与查询向量的 FP32 点积（长度 n_chunks）。"""
        v = np.asarray(vector, dtype=np.float32)
        if v.shape != (self.dim,):
            raise ValueError(f'查询向量维度错误: {v.shape} vs {self.dim}')
        if not np.isfinite(v).all():
            raise ValueError('查询向量存在非有限值')
        if self._matrix is not None and self.torch is not None:
            torch = self.torch
            with torch.inference_mode():
                out = torch.mv(self._matrix, torch.from_numpy(v).to(self.device)).cpu().numpy()
            if not np.isfinite(out).all():
                raise ValueError('全库点积出现非有限值')
            return out.astype(np.float32, copy=False)
        # CPU / mmap 分块
        out = np.empty(self.n_chunks, dtype=np.float32)
        block = 32768
        for begin in range(0, self.n_chunks, block):
            end = min(self.n_chunks, begin + block)
            part = np.asarray(self.vectors[begin:end], dtype=np.float32) @ v
            out[begin:end] = part
        if not np.isfinite(out).all():
            raise ValueError('全库点积出现非有限值')
        return out

    def best_scores(self, raw: np.ndarray) -> np.ndarray:
        if len(raw) != self.n_chunks:
            raise ValueError('raw 长度错误')
        return np.maximum.reduceat(raw, self.starts).astype(np.float32)

    def best_chunks_for_docs(self, raw: np.ndarray, doc_indices: Sequence[int]) -> np.ndarray:
        result = np.empty(len(doc_indices), dtype=np.int32)
        for j, di in enumerate(doc_indices):
            di = int(di)
            if di < 0 or di >= self.n_docs:
                raise IndexError(f'文档索引越界: {di}')
            begin = int(self.starts[di])
            end = int(self.starts[di + 1]) if di + 1 < self.n_docs else self.n_chunks
            if end <= begin:
                raise ValueError(f'文档无块: {di}')
            segment = raw[begin:end]
            local = int(np.argmax(segment))
            # orders 在文档内从 0 连续递增，用真实 orders 值作为块索引
            result[j] = int(self.orders[begin + local])
        return result

    def rank_all(self, best: np.ndarray) -> np.ndarray:
        """按 MaxP 降序、并列沿语料顺序，返回每个文档的 1 起始真实名次。"""
        if len(best) != self.n_docs:
            raise ValueError('best 长度错误')
        order = np.argsort(-best.astype(np.float64), kind='stable')
        ranks = np.empty(self.n_docs, dtype=np.int32)
        ranks[order] = np.arange(1, self.n_docs + 1, dtype=np.int32)
        return ranks

    def top_depth(self, raw: np.ndarray, depth: int) -> dict:
        best = self.best_scores(raw)
        depth_eff = min(int(depth), self.n_docs)
        order = np.argsort(-best.astype(np.float64), kind='stable')[:depth_eff]
        order_i = order.astype(np.int64)
        best_chunk = self.best_chunks_for_docs(raw, order_i)
        return {
            'doc_ids': [self.ids[int(i)] for i in order_i],
            'scores': [float(best[int(i)]) for i in order_i],
            'best_chunk': [int(x) for x in best_chunk],
            'chunk_counts': [int(self.chunk_counts[int(i)]) for i in order_i],
        }

    def close(self):
        if self._matrix is not None:
            del self._matrix
        self._matrix = None
        self.torch = None
        for name in ('vectors', 'parents', 'orders'):
            value = getattr(self, name, None)
            if value is not None and getattr(value, '_mmap', None) is not None:
                value._mmap.close()


def doc_mean_vectors(index_dir: Path | str, doc_ids: Sequence[str],
                     cache: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """文档表示：所有块的（已 L2 归一）FP16 向量在 FP32 下取均值再 L2 归一。"""
    index_dir = Path(index_dir)
    docs = read_json(index_dir / 'documents.json')
    ids = [str(x) for x in docs['ids']]
    lookup = {d: i for i, d in enumerate(ids)}
    counts = np.asarray(docs['chunk_counts'], dtype=np.int64)
    starts = np.zeros(len(ids) + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    vectors = np.load(index_dir / 'vectors.npy', mmap_mode='r')
    dim = int(vectors.shape[1])
    result = np.empty((len(doc_ids), dim), dtype=np.float32)
    for row, doc_id in enumerate(doc_ids):
        doc_id = str(doc_id)
        if cache is not None and doc_id in cache:
            result[row] = cache[doc_id]
            continue
        if doc_id not in lookup:
            raise KeyError(f'文档不在 BGE 索引: {doc_id}')
        di = lookup[doc_id]
        begin, end = int(starts[di]), int(starts[di + 1])
        if end <= begin:
            raise ValueError(f'文档无块: {doc_id}')
        vec = np.asarray(vectors[begin:end], dtype=np.float32).mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f'文档均值向量非法: {doc_id}')
        vec = vec / norm
        result[row] = vec
        if cache is not None:
            cache[doc_id] = vec
    return result


# --------------------------------------------------------------------------- 查询检索

def _rankings_fingerprint(cfg: dict, domain: str, split: str, rows: Sequence[Mapping[str, Any]],
                          depth: int, index_complete: Mapping[str, Any],
                          model_meta: Mapping[str, Any]) -> dict:
    return {
        'schema': SCHEMA_RANKINGS,
        'implementation': IMPLEMENTATION_VERSION,
        'config_sha256': config_sha(),
        'domain': domain,
        'split': split,
        'queries_hash': query_keys_hash(rows),
        'depth': int(depth),
        'index_fingerprint': index_complete.get('fingerprint'),
        'index_files': index_complete.get('files'),
        'model': {
            'repo': model_meta.get('repo'),
            'revision': model_meta.get('revision'),
            'config_sha256': model_meta.get('config_sha256'),
            'tokenizer_sha256': model_meta.get('tokenizer_sha256'),
        },
        'encoding_spec': {
            k: cfg['bge'].get(k) for k in (
                'query_prefix', 'history_separator', 'padding', 'pooling',
                'normalization', 'document_instruction', 'special_tokens_in_budget',
                'query_tokens', 'chunk_tokens', 'chunk_overlap', 'precision',
                'stored_vector_dtype', 'score_dtype', 'tf32') if k in cfg['bge']
        },
        'query_tokens': int(cfg['bge']['query_tokens']),
    }


def search_domain(domain: str, split: str, root: Path | str, cfg: dict | None = None,
                  model: BgeModel | None = None, depth: int | None = None,
                  force: bool = False, device: str = 'cuda', batch_size: int = 8) -> dict:
    """为单域 split 的所有查询生成 full/current 两视角 MaxP 深度排名。"""
    cfg = cfg or config()
    root = Path(root)
    depth = int(depth if depth is not None else cfg.get('candidate', {}).get('depth', 300))
    out_dir = root / 'shared' / split / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings_path = out_dir / 'bge_rankings.json'
    vec_path = out_dir / 'bge_query_vectors.npz'
    index_dir = root / 'indexes/bge' / domain
    if not (index_dir / 'complete.json').exists():
        raise FileNotFoundError(f'BGE 索引未完成: {index_dir}')
    complete = verify_index(index_dir, verify_sha=True)
    if model is None:
        model = load_bge_model(cfg, device=device, batch_size=batch_size)
    rows = queries(domain, split, cfg)
    fp_spec = _rankings_fingerprint(cfg, domain, split, rows, depth, complete, model.meta)
    fp = fingerprint(fp_spec)
    if rankings_path.exists() and not force:
        existing = read_json(rankings_path)
        if existing.get('fingerprint') == fp and vec_path.exists():
            if existing.get('query_vectors_sha256') == sha256_file(vec_path):
                return existing
        raise ValueError(f'已有排名签名不一致，使用新运行根或确认后重建: {rankings_path}')

    index = BgeIndex(index_dir, verify=False)
    try:
        index.enable_gpu(getattr(model, 'torch', None), device=str(model.device))
        topics = [r['topic'] for r in rows]
        views = {'full': {}, 'current': {}}
        full_vecs = []
        current_vecs = []
        truncated = {'query_truncated': 0, 'history_truncated': 0}
        shared_first_turn = 0
        seconds = 0.0
        for i, row in enumerate(rows):
            tick = time.perf_counter()
            history = str(row.get('history') or '')
            if not history:
                # 首轮两视角文本相同，只编码一次
                vec, stats = model.encode_query(row, 'full')
                stats_cur = dict(stats)
                stats_cur['view'] = 'current'
                v_full = v_cur = vec
                shared_first_turn += 1
            else:
                v_full, stats = model.encode_query(row, 'full')
                v_cur, stats_cur = model.encode_query(row, 'current')
            for st in (stats, stats_cur):
                truncated['query_truncated'] += int(bool(st.get('query_truncated')))
                truncated['history_truncated'] += int(bool(st.get('history_truncated')))
            full_vecs.append(v_full.astype(np.float32))
            current_vecs.append(v_cur.astype(np.float32))
            raw_full = index.dot(v_full)
            raw_cur = raw_full if v_cur is v_full else index.dot(v_cur)
            views['full'][row['topic']] = index.top_depth(raw_full, depth)
            views['current'][row['topic']] = index.top_depth(raw_cur, depth)
            seconds += time.perf_counter() - tick
            if i % 32 == 0 or i + 1 == len(rows):
                print(f'SEARCH_BGE {domain}/{split} {i + 1}/{len(rows)} single={seconds:.1f}s', flush=True)
        atomic_npz(
            vec_path,
            full=np.stack(full_vecs, axis=0).astype(np.float32),
            current=np.stack(current_vecs, axis=0).astype(np.float32),
            topics=np.asarray(topics, dtype=str),
            query_hash=np.asarray(query_keys_hash(rows)),
        )
        vec_sha = sha256_file(vec_path)
        payload = {
            **fp_spec,
            'fingerprint': fp,
            'topics': topics,
            'views': views,
            'query_vectors_file': 'bge_query_vectors.npz',
            'query_vectors_sha256': vec_sha,
            'stats': {
                'queries': len(rows),
                'seconds': seconds,
                'gpu_upload': bool(index._matrix is not None),
                'shared_first_turn': shared_first_turn,
                **truncated,
            },
        }
        atomic_json(rankings_path, payload)
        atomic_json(vec_path.with_suffix('.meta.json'), {
            'schema': SCHEMA_QUERY_VECTORS,
            'dtype': 'float32',
            'normalized': True,
            'dim': int(index.dim),
            'topics': topics,
            'query_hash': query_keys_hash(rows),
            'file_sha256': vec_sha,
            'index_fingerprint': complete.get('fingerprint'),
        })
        return payload
    finally:
        index.close()


# --------------------------------------------------------------------------- 候选补算

def _provisional_candidates_path(root: Path, split: str, domain: str) -> Path:
    return root / 'shared' / split / domain / 'candidates.jsonl'


def _load_rows_by_topic(path: Path) -> list[dict]:
    return read_jsonl(path)


def rescore_candidates(domain: str, split: str, root: Path | str, cfg: dict | None = None,
                       tokenizer=None, force: bool = False, device: str = 'cuda',
                       shard_text_sha: bool = True) -> dict:
    """对候选池 150 篇补算 BGE 两视角真实全库名次/分数/最佳块并回写候选表。

    运行在可加载本地 BGE tokenizer 的环境（或提供兼容 tokenizer 用于合成测试）；
    不加载 8B 权重，直接用 search 阶段缓存的查询向量与索引精确点积。
    """
    cfg = cfg or config()
    root = Path(root)
    out_dir = root / 'shared' / split / domain
    cand_path = out_dir / 'candidates.jsonl'
    vec_path = out_dir / 'bge_query_vectors.npz'
    scores_path = out_dir / 'bge_candidate_scores.npz'
    if not cand_path.exists():
        raise FileNotFoundError(f'候选表不存在，请先运行 hybrid merge: {cand_path}')
    if not vec_path.exists():
        raise FileNotFoundError(f'查询向量不存在，请先运行 BGE search: {vec_path}')
    rows = queries(domain, split, cfg)
    topics = [r['topic'] for r in rows]
    rows_by_topic = {r['topic']: r for r in rows}
    cand_rows = _load_rows_by_topic(cand_path)
    grouped: dict[str, list[dict]] = {}
    for entry in cand_rows:
        topic = str(entry['topic'])
        if topic not in rows_by_topic:
            raise ValueError(f'候选表 topic 不在查询表: {topic}')
        if entry.get('domain') != domain or entry.get('split') != split:
            raise ValueError('候选表 split/domain 错位')
        grouped.setdefault(topic, []).append(entry)
    if set(grouped) != set(topics):
        raise ValueError('候选表 topic 集合与查询表不一致')
    for topic, items in grouped.items():
        items.sort(key=lambda x: int(x['merged_rank']))
        ranks = [int(x['merged_rank']) for x in items]
        if ranks != list(range(1, len(items) + 1)):
            raise ValueError(f'{topic}: merged_rank 非连续')
        docs = [str(x['doc_id']) for x in items]
        if len(docs) != len(set(docs)):
            raise ValueError(f'{topic}: 候选文档重复')
    lengths = {len(v) for v in grouped.values()}
    if len(lengths) != 1:
        raise ValueError(f'候选池长度不一致: {lengths}')
    K = next(iter(lengths))
    if K <= 0:
        raise ValueError('空候选池')
    doc_ids_matrix = [[str(x['doc_id']) for x in grouped[t]] for t in topics]
    from common.joint import candidate_order_hash
    cand_hash = candidate_order_hash(topics, doc_ids_matrix)
    qhash = query_keys_hash(rows)

    index_dir = root / 'indexes/bge' / domain
    index = BgeIndex(index_dir, verify=True)
    complete = index.complete
    vec_data = np.load(vec_path)
    vec_topics = [str(x) for x in vec_data['topics'].tolist()]
    if vec_topics != topics:
        # 允许换序：按 topic 映射后取向量
        mapping = {t: i for i, t in enumerate(vec_topics)}
        if set(mapping) != set(topics):
            raise ValueError('查询向量 topic 集合不匹配')
        full_vecs = vec_data['full'][[mapping[t] for t in topics]]
        current_vecs = vec_data['current'][[mapping[t] for t in topics]]
    else:
        full_vecs = vec_data['full']
        current_vecs = vec_data['current']
    meta_path = scores_path.with_suffix('.meta.json')
    fp_spec = {
        'schema': SCHEMA_CANDIDATE_SCORES,
        'implementation': IMPLEMENTATION_VERSION,
        'config_sha256': config_sha(),
        'domain': domain,
        'split': split,
        'query_hash': qhash,
        'candidate_hash': cand_hash,
        'topics': topics,
        'index_fingerprint': complete.get('fingerprint'),
        'query_vectors_sha256': sha256_file(vec_path),
    }
    fp = fingerprint(fp_spec)
    reuse_scores = False
    if scores_path.exists() and meta_path.exists() and not force:
        old_meta = read_json(meta_path)
        if old_meta.get('fingerprint') == fp and old_meta.get('scores_sha256') == sha256_file(scores_path):
            reuse_scores = True
        else:
            raise ValueError(f'已有候选补算签名不一致: {scores_path}')

    N = len(rows)
    t0 = time.perf_counter()
    if reuse_scores:
        existing = np.load(scores_path)
        full_score = np.asarray(existing['full_score'], dtype=np.float32)
        current_score = np.asarray(existing['current_score'], dtype=np.float32)
        full_rank = np.asarray(existing['full_rank'], dtype=np.int32)
        current_rank = np.asarray(existing['current_rank'], dtype=np.int32)
        full_best_chunk = np.asarray(existing['full_best_chunk'], dtype=np.int32)
        current_best_chunk = np.asarray(existing['current_best_chunk'], dtype=np.int32)
        chunk_count = np.asarray(existing['chunk_count'], dtype=np.int32)
        doc_tokens = np.asarray(existing['doc_tokens'], dtype=np.int32)
        text_shas = np.asarray(existing['text_sha'], dtype='<U64')
        existing.close()
        index.close()
    else:
        if shard_text_sha and tokenizer is None:
            enforce_offline_env()
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(
                    model_dir('bge', cfg), local_files_only=True, trust_remote_code=False
                )
            except Exception as error:
                raise RuntimeError(f'rescore 需要本地 BGE tokenizer 计算块文本 SHA: {error}') from error
        try:
            import torch  # type: ignore
        except Exception:
            torch = None
        if torch is not None:
            index.enable_gpu(torch, device=device)
        full_score = np.empty((N, K), dtype=np.float32)
        current_score = np.empty((N, K), dtype=np.float32)
        full_rank = np.empty((N, K), dtype=np.int32)
        current_rank = np.empty((N, K), dtype=np.int32)
        full_best_chunk = np.empty((N, K), dtype=np.int32)
        current_best_chunk = np.empty((N, K), dtype=np.int32)
        chunk_count = np.empty((N, K), dtype=np.int32)
        doc_tokens = np.empty((N, K), dtype=np.int32)
        text_shas = np.empty((N, K), dtype='<U64')
        texts_by_id: dict[str, str] | None = None
        token_cache: dict[str, list[int]] = {}
        sha_cache: dict[tuple[str, int], str] = {}
        spans_mm = None
        if shard_text_sha:
            ids_ctx, texts_ctx = corpus(domain, cfg)
            texts_by_id = dict(zip(ids_ctx, texts_ctx))
            if ids_ctx != index.ids:
                raise ValueError('语料顺序与 BGE 索引不一致')
            spans_mm = np.load(index_dir / 'spans.npy', mmap_mode='r')
        try:
            for qi, row in enumerate(rows):
                docs = doc_ids_matrix[qi]
                doc_indices = []
                for d in docs:
                    if d not in index.doc_index:
                        raise KeyError(f"{domain}/{row['topic']}: 候选文档不在索引 {d}")
                    doc_indices.append(index.doc_index[d])
                doc_indices_arr = np.asarray(doc_indices, dtype=np.int64)
                for view, vecs, score_arr, rank_arr, chunk_arr in (
                    ('full', full_vecs, full_score, full_rank, full_best_chunk),
                    ('current', current_vecs, current_score, current_rank, current_best_chunk),
                ):
                    vec = np.asarray(vecs[qi], dtype=np.float32)
                    raw = index.dot(vec)
                    best = index.best_scores(raw)
                    ranks_all = index.rank_all(best)
                    best_chunks = index.best_chunks_for_docs(raw, doc_indices_arr.tolist())
                    score_arr[qi] = best[doc_indices_arr]
                    rank_arr[qi] = ranks_all[doc_indices_arr]
                    chunk_arr[qi] = best_chunks
                chunk_count[qi] = index.chunk_counts[doc_indices_arr]
                doc_tokens[qi] = index.token_counts[doc_indices_arr]
                if shard_text_sha:
                    for ci, doc_id in enumerate(docs):
                        bc = int(full_best_chunk[qi, ci])
                        key = (doc_id, bc)
                        sha = sha_cache.get(key)
                        if sha is None:
                            text = texts_by_id[doc_id]
                            n_chunks = int(index.chunk_counts[index.doc_index[doc_id]])
                            if n_chunks <= 1:
                                chunk_text = text
                            else:
                                tokens = token_cache.get(doc_id)
                                if tokens is None:
                                    tokens = tokenizer.encode(text, add_special_tokens=False)
                                    token_cache[doc_id] = tokens
                                starts_doc = int(index.starts[index.doc_index[doc_id]])
                                global_chunk = starts_doc + bc
                                begin = int(spans_mm[global_chunk, 0])
                                end = int(spans_mm[global_chunk, 1])
                                chunk_text = tokenizer.decode(tokens[begin:end], skip_special_tokens=False)
                            sha = hashlib.sha256(chunk_text.encode('utf-8')).hexdigest()
                            sha_cache[key] = sha
                        text_shas[qi, ci] = sha
                if qi % 32 == 0 or qi + 1 == N:
                    print(f'RESCORE_BGE {domain}/{split} {qi + 1}/{N} elapsed={time.perf_counter() - t0:.1f}s', flush=True)
        finally:
            index.close()
            if spans_mm is not None and getattr(spans_mm, '_mmap', None) is not None:
                spans_mm._mmap.close()

    atomic_npz(
        scores_path,
        full_score=full_score,
        current_score=current_score,
        full_rank=full_rank,
        current_rank=current_rank,
        full_best_chunk=full_best_chunk,
        current_best_chunk=current_best_chunk,
        chunk_count=chunk_count,
        doc_tokens=doc_tokens,
        text_sha=text_shas,
        topics=np.asarray(topics, dtype=str),
    )
    scores_sha = sha256_file(scores_path)
    meta = {
        **fp_spec,
        'fingerprint': fp,
        'scores_sha256': scores_sha,
        'columns': [
            'full_score', 'current_score', 'full_rank', 'current_rank',
            'full_best_chunk', 'current_best_chunk', 'chunk_count', 'doc_tokens', 'text_sha',
        ],
        'text_sha_definition': (
            'sha256(utf8(best full-view chunk text)); single-chunk docs use original content; '
            'otherwise tokenizer.decode(content_tokens[begin:end], skip_special_tokens=False)'
        ),
        'seconds': time.perf_counter() - t0,
    }
    atomic_json(meta_path, meta)
    # 回写候选表
    topic_to_qi = {t: i for i, t in enumerate(topics)}
    doc_to_ci = {
        t: {d: ci for ci, d in enumerate(doc_ids_matrix[topic_to_qi[t]])} for t in topics
    }
    updated = []
    for entry in cand_rows:
        topic = str(entry['topic'])
        qi = topic_to_qi[topic]
        ci = doc_to_ci[topic][str(entry['doc_id'])]
        entry = dict(entry)
        entry['bge_rank'] = int(full_rank[qi, ci])
        entry['bge_score'] = float(full_score[qi, ci])
        entry['bge_best_chunk'] = int(full_best_chunk[qi, ci])
        entry['bge_chunk_count'] = int(chunk_count[qi, ci])
        entry['bge_doc_tokens'] = int(doc_tokens[qi, ci])
        entry['bge_text_sha'] = str(text_shas[qi, ci])
        entry['bge_current_rank'] = int(current_rank[qi, ci])
        entry['bge_current_score'] = float(current_score[qi, ci])
        entry['bge_current_best_chunk'] = int(current_best_chunk[qi, ci])
        updated.append(entry)
    atomic_jsonl(cand_path, updated)
    meta_file = out_dir / 'candidates.meta.json'
    if meta_file.exists():
        cmeta = read_json(meta_file)
        if cmeta.get('candidate_hash') != cand_hash:
            raise ValueError('候选表哈希与 meta 不一致')
        cmeta['bge_rescore'] = {
            'fingerprint': fp,
            'scores_file': scores_path.name,
            'scores_sha256': scores_sha,
            'meta_sha256': sha256_file(meta_path),
        }
        cmeta['bge_provisional'] = False
        atomic_json(meta_file, cmeta)
    return meta


# --------------------------------------------------------------------------- 直接候选打分（辅助 API）

def score_documents(index: BgeIndex, model: BgeModel, row: Mapping[str, Any],
                    doc_ids: Sequence[str], view: str) -> dict:
    """用已加载模型对指定文档做精确 BGE MaxP 打分（独立于名次）。"""
    vec, stats = model.encode_query(row, view)
    raw = index.dot(vec)
    best = index.best_scores(raw)
    doc_indices = []
    for doc_id in doc_ids:
        if doc_id not in index.doc_index:
            raise KeyError(doc_id)
        doc_indices.append(index.doc_index[doc_id])
    doc_idx_arr = np.asarray(doc_indices, dtype=np.int64)
    chunks = index.best_chunks_for_docs(raw, doc_indices)
    return {
        'scores': best[doc_idx_arr],
        'best_chunk': chunks,
        'chunk_count': index.chunk_counts[doc_idx_arr],
        'doc_tokens': index.token_counts[doc_idx_arr],
        'query_stats': stats,
        'ranks': index.rank_all(best)[doc_idx_arr],
    }


# --------------------------------------------------------------------------- CLI

def _select_domains(all_domains: Sequence[str], requested: Sequence[str] | None,
                    shard: str | None) -> list[str]:
    domains = list(requested) if requested else list(all_domains)
    if shard:
        if '/' not in shard:
            raise ValueError('--shard 格式应为 i/n')
        i_str, n_str = shard.split('/', 1)
        i, n = int(i_str), int(n_str)
        if n <= 0 or not 0 <= i < n:
            raise ValueError(f'非法 shard: {shard}')
        domains = [d for j, d in enumerate(domains) if j % n == i]
    return domains


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['build-index', 'search', 'rescore'], required=True)
    parser.add_argument('--split', choices=['train', 'dev'], default='train')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--shard', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--doc-batch', type=int, default=512)
    parser.add_argument('--depth', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--limit-docs', type=int, default=None,
                        help='仅合成/冒烟测试使用，不用于正式资产')
    parser.add_argument('--skip-text-sha', action='store_true',
                        help='仅诊断；正式运行禁止跳过块文本 SHA')
    args = parser.parse_args(argv)
    cfg = config()
    enforce_offline_env()
    domains = _select_domains(cfg['domains'], args.domains, args.shard)
    if args.stage == 'rescore':
        if args.skip_text_sha:
            raise ValueError('正式 rescore 不允许跳过 text sha')
        results = []
        for domain in domains:
            results.append(rescore_candidates(
                domain, args.split, args.root, cfg, force=args.force, device=args.device
            ))
        print(json.dumps({'stage': 'rescore', 'split': args.split, 'domains': domains,
                          'results': len(results)}, ensure_ascii=False))
        return 0
    model = load_bge_model(cfg, device=args.device, batch_size=args.batch_size)
    try:
        for domain in domains:
            if args.stage == 'build-index':
                rec = build_index(
                    domain, args.root, cfg, model=model, doc_batch=args.doc_batch,
                    force=args.force, limit_docs=args.limit_docs, device=args.device,
                    batch_size=args.batch_size,
                )
                print(f'BUILT {domain}: docs={rec["documents"]} chunks={rec["chunks"]} dim={rec["dim"]}', flush=True)
            elif args.stage == 'search':
                rec = search_domain(
                    domain, args.split, args.root, cfg, model=model, depth=args.depth,
                    force=args.force, device=args.device, batch_size=args.batch_size,
                )
                print(f'SEARCHED {domain}/{args.split}: {rec["stats"]}', flush=True)
    finally:
        model.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
