"""多源证据融合与历史感知重排：严格因果历史证据特征。

做什么：
- 只在同一域、同一对话内按真实轮次递增处理；
- 记忆来自此前轮次的无监督 LightOn 前五篇（倒数名次归一、跨轮按 0.7^轮距衰减），
  使用 BGE 文档表示（各块向量均值后 L2 归一）计算当前候选的余弦相似度；
- 仅从本轮给定的官方 conversation_history 解析此前回答，计算上一回答/全部历史
  回答的 BM25 分数、查询内标准分与稀有词覆盖率；无可靠问答边界时标缺失；
- 计算当前问题与历史实体重合、当前/完整历史检索前十重合、上一轮 BGE 与 LightOn
  前五重合；
- 输出 `history_features.npz` 与 `history_gate.npz`（带 mask 与元数据）。

关键约束：
- 首轮使用空记忆和显式无历史标记；每轮先读此前状态，完成当前特征后才更新；
- 禁止回读其他轮的 answer/gold/qrels，禁止用上一轮真实命中决定门控；
- 缺失值用 NaN + mask=False，绝不零填充；任何缺文件/损坏直接报错。
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    atomic_json,
    atomic_npz,
    config,
    corpus as official_corpus,
    read_json,
    save_feature_bundle,
)
from policy.joint_prior import load_domain_candidates  # noqa: E402

SCHEMA_FEATURES = 'joint-history-features-v1'
SCHEMA_GATE = 'joint-history-gate-v1'

HISTORY_COLUMNS = [
    'hist_mem_prev_max_cos',
    'hist_mem_prev_wmean_cos',
    'hist_mem_all_max_cos',
    'hist_mem_all_wmean_cos',
    'hist_mem_count',
    'hist_mem_last_dist',
    'hist_mem_present',
    'hist_ans_last_bm25_raw',
    'hist_ans_last_bm25_z',
    'hist_ans_all_bm25_raw',
    'hist_ans_all_bm25_z',
    'hist_ans_last_rare_cover',
    'hist_ans_all_rare_cover',
    'hist_ans_present',
    'hist_qh_entity_overlap',
    'hist_top10_overlap_bge_curr_full',
    'hist_top10_overlap_bm25_curr_full',
    'hist_prev_top5_overlap_bge_lighton',
]
COL = {name: idx for idx, name in enumerate(HISTORY_COLUMNS)}

MEMORY_COLUMNS = [
    'hist_mem_prev_max_cos',
    'hist_mem_prev_wmean_cos',
    'hist_mem_all_max_cos',
    'hist_mem_all_wmean_cos',
    'hist_mem_count',
    'hist_mem_last_dist',
    'hist_mem_present',
]

HISTORY_GATE_COLUMNS = [
    'has_history',
    'qh_entity_overlap',
    'hist_ans_present',
    'top10_overlap_bge_curr_full',
    'prev_top5_overlap_bge_lighton',
]
GCOL = {name: idx for idx, name in enumerate(HISTORY_GATE_COLUMNS)}

MASKABLE_COLUMNS = [
    'hist_mem_prev_max_cos',
    'hist_mem_prev_wmean_cos',
    'hist_mem_all_max_cos',
    'hist_mem_all_wmean_cos',
    'hist_mem_last_dist',
    'hist_ans_last_bm25_raw',
    'hist_ans_last_bm25_z',
    'hist_ans_all_bm25_raw',
    'hist_ans_all_bm25_z',
    'hist_ans_last_rare_cover',
    'hist_ans_all_rare_cover',
    'hist_qh_entity_overlap',
    'hist_top10_overlap_bge_curr_full',
    'hist_top10_overlap_bm25_curr_full',
    'hist_prev_top5_overlap_bge_lighton',
]

_Q_RE = re.compile(r'^\s*(?:Q|Question|User)\s*:\s*(.*)$', re.I)
_A_RE = re.compile(r'^\s*(?:A|Answer|Assistant)\s*:\s*(.*)$', re.I)
_IDENT_RE = re.compile(
    r'\b(?:[A-Z][A-Za-z0-9_-]{2,}|[a-z]+[_-][a-z0-9_-]+|[a-z]+\d+[a-z0-9]*)\b')
_QUOTE_RE = re.compile(r'["\u201c]([^"\u201d]{2,})["\u201d]')


# --------------------------------------------------------------------------- 文本解析与基础工具

def parse_history_answers(history: Any) -> dict[str, Any]:
    """只解析本轮给定 history 中的先前问答；边界不可靠时返回 reliable=False。"""
    text = history if isinstance(history, str) else ''
    has_history = bool(text.strip())
    result: dict[str, Any] = {
        'has_history': has_history,
        'reliable': False,
        'pairs': [],
        'last_answer': None,
        'all_answers': [],
    }
    if not has_history:
        return result
    lines = text.splitlines()
    pairs: list[tuple[str, str]] = []
    cur_q: Optional[str] = None
    cur_a: list[str] = []
    mode: Optional[str] = None
    reliable = True
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        mq = _Q_RE.match(line)
        ma = _A_RE.match(line)
        if mq:
            if mode == 'a' and cur_q is not None:
                ans = '\n'.join(cur_a).strip()
                if not ans:
                    reliable = False
                else:
                    pairs.append((cur_q, ans))
            elif mode == 'q' and cur_q is not None:
                reliable = False
            cur_q = mq.group(1).strip()
            cur_a = []
            mode = 'q'
        elif ma:
            if cur_q is None:
                reliable = False
                cur_q = ''
            elif mode == 'a':
                # 连续两个助手标记，无法可靠判断边界。
                reliable = False
            cur_a.append(ma.group(1).strip())
            mode = 'a'
        else:
            if mode == 'a':
                cur_a.append(line)
            elif mode == 'q':
                cur_q = (cur_q + ' ' + line).strip() if cur_q else line
            else:
                reliable = False
    if cur_q is not None:
        if mode == 'a':
            ans = '\n'.join(cur_a).strip()
            if not ans:
                reliable = False
            else:
                pairs.append((cur_q, ans))
        else:
            reliable = False
    if reliable and pairs and all(q and a for q, a in pairs):
        result['reliable'] = True
        result['pairs'] = pairs
        result['last_answer'] = pairs[-1][1]
        result['all_answers'] = [a for _, a in pairs]
    return result


def query_wise_z(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mean = arr.mean()
    std = arr.std()
    if std <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)


class IdfTable:
    """从词法索引提取 IDF；不允许静默回退到均匀权重。"""

    def __init__(self, lexical: Any):
        self._default = 1.0
        self._idf: Optional[dict[str, float]] = None
        raw_idf = getattr(lexical, 'idf', None)
        if isinstance(raw_idf, Mapping):
            self._idf = {str(k): float(v) for k, v in raw_idf.items()}
            return
        dictionary = getattr(lexical, 'dictionary', None)
        dfs = getattr(dictionary, 'dfs', None) if dictionary is not None else None
        token2id = getattr(dictionary, 'token2id', None) if dictionary is not None else None
        ids = getattr(lexical, 'ids', None)
        if dfs is None or token2id is None or ids is None:
            raise ValueError('词法对象缺少 IDF 来源（idf 映射或 dictionary.dfs/token2id）')
        n_docs = len(ids)
        if n_docs <= 0:
            raise ValueError('词法索引为空')
        self._default = math.log((n_docs + 1) / 1.0) + 1.0
        self._idf = {}
        for token, idx in token2id.items():
            df = dfs.get(idx)
            if df is None:
                df = dfs.get(int(idx), 0)
            self._idf[str(token)] = math.log((n_docs + 1) / (float(df) + 1.0)) + 1.0

    def get(self, token: str) -> float:
        if self._idf is None:
            return self._default
        return self._idf.get(str(token), self._default)


def _content_tokens(text: str, stop: frozenset[str], tokenize_fn: Callable[[str], list[str]]) -> set[str]:
    return {t for t in tokenize_fn(text or '') if t not in stop}


def extract_entities(text: str, stop: frozenset[str]) -> set[str]:
    """实体抽取：大写/标识符模式、带连字符词与引号短语，统一小写去停用词。"""
    text = text or ''
    found = {t.lower() for t in _IDENT_RE.findall(text)}
    for quoted in _QUOTE_RE.findall(text):
        for tok in re.findall(r'[A-Za-z0-9]+', quoted):
            found.add(tok.lower())
    return {t for t in found if t not in stop and len(t) >= 2}


def rare_terms(text: str, idf: IdfTable, quantile: float, stop: frozenset[str],
               tokenize_fn: Callable[[str], list[str]]) -> set[str]:
    """稀有词：回答内容词中 IDF 位于上分位（默认 50%）及以上者。"""
    words = sorted(_content_tokens(text, stop, tokenize_fn))
    if not words:
        return set()
    values = np.asarray([idf.get(w) for w in words], dtype=np.float64)
    threshold = float(np.quantile(values, float(quantile)))
    return {w for w, v in zip(words, values) if v >= threshold - 1e-12}


def memory_weights_for_entries(entries: Sequence[Mapping[str, Any]], current_depth: int,
                               decay: float = 0.7, top_k: int = 5) -> dict[str, float]:
    """聚合此前所有轮次记忆文档权重：每轮倒数名次归一后乘 0.7^轮距。"""
    all_weights: dict[str, float] = {}
    for entry in entries:
        source_depth = int(entry['depth'])
        gap = current_depth - source_depth
        if gap <= 0:
            raise ValueError(f'历史记忆轮次不严格早于当前轮: {source_depth} >= {current_depth}')
        docs = [str(d) for d in entry['top_docs'][:top_k]]
        if not docs:
            continue
        raw = np.asarray([1.0 / (r + 1) for r in range(len(docs))], dtype=np.float64)
        norm = raw / raw.sum()
        factor = float(decay) ** gap
        for doc, weight in zip(docs, norm.tolist()):
            all_weights[doc] = all_weights.get(doc, 0.0) + float(weight) * factor
    return all_weights


def _normalized_rank_weights(docs: Sequence[str]) -> dict[str, float]:
    if not docs:
        return {}
    raw = np.asarray([1.0 / (r + 1) for r in range(len(docs))], dtype=np.float64)
    norm = raw / raw.sum()
    return {str(d): float(w) for d, w in zip(docs, norm.tolist())}


# --------------------------------------------------------------------------- BGE 文档表示

class DocVectorStore:
    """只读 BGE 分块索引，按需计算候选文档的块均值 L2 表示。"""

    def __init__(self, index_dir: Path | str, dtype=np.float32):
        self.index_dir = Path(index_dir)
        docs_path = self.index_dir / 'documents.json'
        vec_path = self.index_dir / 'vectors.npy'
        par_path = self.index_dir / 'parents.npy'
        for path in (docs_path, vec_path, par_path):
            if not path.is_file():
                raise FileNotFoundError(f'缺少 BGE 索引文件: {path}')
        docs = read_json(docs_path)
        ids = [str(x) for x in docs.get('ids', [])]
        if not ids:
            raise ValueError(f'{docs_path} ids 为空')
        self.ids = ids
        self.id_to_index = {doc: i for i, doc in enumerate(ids)}
        if len(self.id_to_index) != len(ids):
            raise ValueError(f'{docs_path} 存在重复 id')
        counts = docs.get('chunk_counts')
        if counts is None or len(counts) != len(ids):
            raise ValueError(f'{docs_path} 缺少与 ids 等长的 chunk_counts')
        self.chunk_counts = np.asarray(counts, dtype=np.int64)
        if np.any(self.chunk_counts <= 0):
            raise ValueError('存在 chunk_counts<=0 的文档')
        self.starts = np.concatenate([[0], np.cumsum(self.chunk_counts)[:-1]]).astype(np.int64)
        self.vectors = np.load(vec_path, mmap_mode='r')
        self.parents = np.load(par_path, mmap_mode='r')
        total_chunks = int(self.chunk_counts.sum())
        if self.vectors.ndim != 2:
            raise ValueError(f'{vec_path} 必须为二维矩阵')
        if self.vectors.shape[0] != total_chunks or self.parents.shape != (total_chunks,):
            raise ValueError('BGE 索引 vectors/parents 与 chunk_counts 不一致')
        expected = np.repeat(np.arange(len(ids), dtype=np.int64), self.chunk_counts)
        if not np.array_equal(np.asarray(self.parents, dtype=np.int64), expected):
            raise ValueError('BGE 索引 parents 与 chunk_counts 不匹配（文档块顺序损坏）')
        self.dtype = dtype
        self.dim = int(self.vectors.shape[1])
        self._cache: dict[str, np.ndarray] = {}

    def vectors_for(self, doc_ids: Sequence[str]) -> np.ndarray:
        out = np.empty((len(doc_ids), self.dim), dtype=np.float32)
        for row, doc in enumerate(doc_ids):
            doc = str(doc)
            if doc not in self._cache:
                if doc not in self.id_to_index:
                    raise KeyError(f'{self.index_dir} 缺少文档 {doc!r}')
                p = self.id_to_index[doc]
                start = int(self.starts[p])
                count = int(self.chunk_counts[p])
                block = np.asarray(self.vectors[start:start + count], dtype=np.float32)
                if block.shape != (count, self.dim) or not np.isfinite(block).all():
                    raise ValueError(f'文档 {doc!r} 的块向量损坏或非有限')
                mean = block.mean(axis=0, dtype=np.float64)
                norm = float(np.linalg.norm(mean))
                if not np.isfinite(norm) or norm <= 1e-12:
                    raise ValueError(f'文档 {doc!r} 的块均值向量为零或非有限')
                self._cache[doc] = (mean / norm).astype(np.float32)
            out[row] = self._cache[doc]
        return out


# --------------------------------------------------------------------------- 外部资源默认加载

def _default_lexical_provider(domain: str, cfg: dict) -> Any:
    from common.base import REPO, LexicalIndex
    lex_root = Path(str(cfg['hybrid']['lexical_index_root']))
    if not lex_root.is_absolute():
        lex_root = REPO / lex_root
    return LexicalIndex(lex_root, domain)


def _default_corpus_provider(domain: str, cfg: dict) -> tuple[list[str], list[str]]:
    return official_corpus(domain, cfg)


def _bge_top_docs(rankings: Mapping[str, Any], view: str, topic: str, k: int) -> list[str]:
    try:
        entry = rankings['views'][view][topic]
    except (KeyError, TypeError) as error:
        raise ValueError(f'bge_rankings 缺少 views.{view}.{topic}') from error
    if isinstance(entry, Mapping):
        docs = entry.get('doc_ids')
    else:
        docs = entry
    if not isinstance(docs, list):
        raise ValueError(f'bge_rankings views.{view}.{topic} 缺少 doc_ids 列表')
    return [str(d) for d in docs[:k]]


def _overlap_fraction(a: Sequence[str], b: Sequence[str], denominator: int) -> float:
    if denominator <= 0:
        raise ValueError('重合度分母必须为正')
    return float(len(set(a) & set(b))) / float(denominator)


# --------------------------------------------------------------------------- 主构建

def build_history_files(root: Path | str, cfg: Optional[dict] = None,
                        domains: Optional[Sequence[str]] = None,
                        split: Optional[str] = None,
                        lexical_provider: Optional[Callable[[str, dict], Any]] = None,
                        corpus_provider: Optional[Callable[[str, dict], tuple[list[str], list[str]]]] = None,
                        write: bool = True) -> dict[str, Any]:
    """生成 `shared/<split>/<domain>/history_features.npz` 与 `history_gate.npz`。

    全部输入均来自给定历史、候选文本、无监督 LightOn 分数与 BGE 向量，不读取标签。
    """
    from common.base import STOP, tokenize  # 纯文本工具，无网络/模型依赖

    cfg = cfg or config()
    root = Path(root)
    domains = list(domains or cfg['domains'])
    splits = [split] if split else ['train', 'dev']
    if any(s not in ('train', 'dev') for s in splits):
        raise ValueError(f'未知 split: {splits}')
    pool = int(cfg['candidate']['pool_size'])
    top_k = int(cfg['history']['memory_top_k'])
    decay = float(cfg['history']['memory_turn_decay'])
    rare_q = float(cfg['history'].get('min_rare_idf_quantile', 0.5))
    lex_fn: Callable[[str, dict], Any] = lexical_provider or _default_lexical_provider
    corp_fn = corpus_provider or _default_corpus_provider
    outputs: dict[str, Any] = {}

    for sp in splits:
        for domain in domains:
            table = load_domain_candidates(root, sp, domain, cfg)
            rows = table['rows']
            doc_ids = table['doc_ids']
            n_queries = len(rows)
            n_cols = len(HISTORY_COLUMNS)
            n_gate = len(HISTORY_GATE_COLUMNS)
            features = np.full((n_queries, pool, n_cols), np.nan, dtype=np.float32)
            masks = np.zeros((n_queries, pool, n_cols), dtype=bool)
            gate = np.full((n_queries, n_gate), np.nan, dtype=np.float32)
            gate_mask = np.zeros((n_queries, n_gate), dtype=bool)

            lighton_path = root / 'shared' / sp / domain / 'features_lighton.npz'
            if not lighton_path.is_file():
                raise FileNotFoundError(f'缺少 LightOn 特征（历史记忆必需）: {lighton_path}')
            lighton_meta_path = lighton_path.with_suffix('.meta.json')
            if not lighton_meta_path.is_file():
                raise FileNotFoundError(f'缺少 LightOn 特征元数据: {lighton_meta_path}')
            lighton_meta = read_json(lighton_meta_path)
            if (lighton_meta.get('query_hash') != table['query_hash']
                    or lighton_meta.get('candidate_hash') != table['candidate_hash']):
                raise ValueError(f'{lighton_meta_path}: query/candidate 哈希与当前候选表不一致')
            raw_diff = np.asarray(np.load(lighton_path)['raw_diff'], dtype=np.float32)
            if raw_diff.shape != (n_queries, pool):
                raise ValueError(f'{lighton_path} raw_diff 形状 {raw_diff.shape} '
                                 f'!= ({n_queries},{pool})')
            if not np.isfinite(raw_diff).all():
                raise ValueError(f'{lighton_path} raw_diff 存在非有限值')
            lighton_order = np.argsort(-raw_diff, axis=1, kind='stable')
            top5_docs = [[str(doc_ids[i][j]) for j in lighton_order[i, :top_k].tolist()]
                         for i in range(n_queries)]

            bge_path = root / 'shared' / sp / domain / 'bge_rankings.json'
            if not bge_path.is_file():
                raise FileNotFoundError(f'缺少 BGE 深度排名: {bge_path}')
            bge_rankings = read_json(bge_path)
            if not isinstance(bge_rankings.get('views'), Mapping):
                raise ValueError(f'{bge_path} 缺少 views')
            if (bge_rankings.get('domain') != domain or bge_rankings.get('split') != sp
                    or bge_rankings.get('queries_hash') != table['query_hash']):
                raise ValueError(f'{bge_path}: domain/split/query 哈希与当前候选表不一致')

            lexical = lex_fn(domain, cfg)
            idf = IdfTable(lexical)
            lex_ids = [str(x) for x in getattr(lexical, 'ids', [])]
            if not lex_ids:
                raise ValueError(f'{domain} 词法索引缺少 ids')
            lex_lookup = getattr(lexical, 'lookup', None)
            if not isinstance(lex_lookup, Mapping):
                lex_lookup = {d: i for i, d in enumerate(lex_ids)}
            n_lex = len(lex_ids)

            corpus_ids, corpus_texts = corp_fn(domain, cfg)
            text_by_id = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
            doc_term_cache: dict[str, set[str]] = {}

            def doc_terms(doc: str) -> set[str]:
                if doc not in doc_term_cache:
                    if doc not in text_by_id:
                        raise KeyError(f'{domain} 语料缺少候选文档 {doc!r}')
                    doc_term_cache[doc] = _content_tokens(text_by_id[doc], STOP, tokenize)
                return doc_term_cache[doc]

            def fill_constant(idx: int, values: np.ndarray, valid: np.ndarray) -> None:
                features[:, :, idx] = values[:, None]
                masks[:, :, idx] = valid[:, None]

            # ---- 查询级回答证据、实体与前十重合（无标签、只读本轮给定历史）
            ans_last_raw = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_last_z = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_all_raw = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_all_z = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_last_cover = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_all_cover = np.full((n_queries, pool), np.nan, dtype=np.float32)
            ans_present = np.zeros(n_queries, dtype=np.float32)
            qh_overlap = np.full(n_queries, np.nan, dtype=np.float32)
            qh_valid = np.zeros(n_queries, dtype=bool)
            overlap_bge = np.full(n_queries, np.nan, dtype=np.float32)
            overlap_bge_valid = np.zeros(n_queries, dtype=bool)
            overlap_bm25 = np.full(n_queries, np.nan, dtype=np.float32)
            overlap_bm25_valid = np.zeros(n_queries, dtype=bool)
            has_history_arr = np.zeros(n_queries, dtype=np.float32)
            prev_overlap_bge_lighton = np.full(n_queries, np.nan, dtype=np.float32)
            prev_overlap_valid = np.zeros(n_queries, dtype=bool)

            for i, row in enumerate(rows):
                history = row.get('history', '') or ''
                has_hist = bool(history.strip())
                has_history_arr[i] = 1.0 if has_hist else 0.0
                parsed = parse_history_answers(history)
                if parsed['reliable']:
                    ans_present[i] = 1.0
                    docs_i = doc_ids[i]
                    idxs = []
                    for d in docs_i:
                        if d not in lex_lookup:
                            raise KeyError(f'{domain} 词法索引缺少候选文档 {d!r}')
                        idxs.append(int(lex_lookup[d]))
                    last_text = parsed['last_answer']
                    all_text = ' '.join(parsed['all_answers'])
                    s_last = np.asarray(lexical.scores(last_text), dtype=np.float32)
                    s_all = np.asarray(lexical.scores(all_text), dtype=np.float32)
                    if s_last.shape[0] != n_lex or s_all.shape[0] != n_lex:
                        raise ValueError('词法 BM25 返回向量长度与索引不一致')
                    r_last = s_last[idxs]
                    r_all = s_all[idxs]
                    ans_last_raw[i] = r_last
                    ans_all_raw[i] = r_all
                    ans_last_z[i] = query_wise_z(r_last)
                    ans_all_z[i] = query_wise_z(r_all)
                    rare_last = rare_terms(last_text, idf, rare_q, STOP, tokenize)
                    rare_all = rare_terms(all_text, idf, rare_q, STOP, tokenize)
                    if rare_last:
                        ans_last_cover[i] = np.asarray(
                            [len(rare_last & doc_terms(d)) / len(rare_last) for d in docs_i],
                            dtype=np.float32)
                    else:
                        ans_last_cover[i] = 0.0
                    if rare_all:
                        ans_all_cover[i] = np.asarray(
                            [len(rare_all & doc_terms(d)) / len(rare_all) for d in docs_i],
                            dtype=np.float32)
                    else:
                        ans_all_cover[i] = 0.0
                if has_hist:
                    # 实体重合（按 IDF 加权覆盖当前问题实体）。
                    q_ent = extract_entities(row['query'], STOP)
                    h_ent = extract_entities(history, STOP)
                    if q_ent:
                        denom = sum(idf.get(e) for e in q_ent)
                        if denom > 1e-12:
                            qh_overlap[i] = float(sum(idf.get(e) for e in q_ent & h_ent) / denom)
                        else:
                            qh_overlap[i] = 0.0
                        qh_valid[i] = True
                    # 当前问题 vs 完整历史：BGE 前十重合。
                    topic = str(row['topic'])
                    bge_curr = _bge_top_docs(bge_rankings, 'current', topic, 10)
                    bge_full = _bge_top_docs(bge_rankings, 'full', topic, 10)
                    overlap_bge[i] = _overlap_fraction(bge_curr, bge_full, 10)
                    overlap_bge_valid[i] = True
                    # 当前问题 vs 完整历史：BM25 前十重合。
                    curr_scores = np.asarray(lexical.scores(row['query']), dtype=np.float64)
                    full_text = row['query'] + f"\n\nConversation History:\n{history}"
                    full_scores = np.asarray(lexical.scores(full_text), dtype=np.float64)
                    if curr_scores.shape[0] != n_lex or full_scores.shape[0] != n_lex:
                        raise ValueError('词法 BM25 返回向量长度与索引不一致')
                    curr_top = [lex_ids[j] for j in np.argsort(-curr_scores, kind='stable')[:10]]
                    full_top = [lex_ids[j] for j in np.argsort(-full_scores, kind='stable')[:10]]
                    overlap_bm25[i] = _overlap_fraction(curr_top, full_top, 10)
                    overlap_bm25_valid[i] = True

            # ---- 按对话严格递增处理记忆：先读取此前状态，再更新当前轮状态。
            conv_indices: dict[str, list[int]] = {}
            for i, row in enumerate(rows):
                conv_indices.setdefault(str(row['conversation']), []).append(i)
            store = DocVectorStore(root / 'indexes/bge' / domain)
            for conv, idxs in conv_indices.items():
                ordered = sorted(idxs, key=lambda ii: (int(rows[ii]['depth']), int(rows[ii]['turn'])))
                depths = [int(rows[ii]['depth']) for ii in ordered]
                if len(set(depths)) != len(depths):
                    raise ValueError(f'{domain}/{conv} 存在重复 depth')
                state: list[dict[str, Any]] = []
                for i in ordered:
                    depth = int(rows[i]['depth'])
                    cand_docs = doc_ids[i]
                    base_idx = i
                    if not state:
                        # 首轮：空记忆 + 显式标记。
                        masks[base_idx, :, COL['hist_mem_count']] = True  # 0 值有效
                        masks[base_idx, :, COL['hist_mem_present']] = True
                        features[base_idx, :, COL['hist_mem_count']] = 0.0
                        features[base_idx, :, COL['hist_mem_present']] = 0.0
                    else:
                        prev_entry = state[-1]
                        prev_docs = [str(d) for d in prev_entry['top_docs'][:top_k]]
                        prev_weights_map = _normalized_rank_weights(prev_docs)
                        all_weights = memory_weights_for_entries(
                            state, depth, decay=decay, top_k=top_k)
                        if not all_weights:
                            raise ValueError(f'{domain}/{conv} 非首轮记忆权重为空')
                        memory_docs = sorted(set(all_weights) | set(prev_docs))
                        mem_index = {d: j for j, d in enumerate(memory_docs)}
                        cand_vecs = store.vectors_for(cand_docs)
                        mem_vecs = store.vectors_for(memory_docs)
                        cos = cand_vecs @ mem_vecs.T  # (K, M)，两侧均 L2 归一
                        if not np.isfinite(cos).all():
                            raise ValueError('历史记忆余弦出现非有限值')
                        # prev
                        prev_cols = [mem_index[d] for d in prev_docs]
                        prev_cos = cos[:, prev_cols]
                        prev_w = np.asarray([prev_weights_map[d] for d in prev_docs],
                                            dtype=np.float32)
                        prev_w = prev_w / prev_w.sum()
                        prev_max = prev_cos.max(axis=1)
                        prev_wmean = prev_cos @ prev_w
                        # all prior turns
                        all_vec_idx = [mem_index[d] for d in memory_docs]
                        all_w = np.asarray([all_weights.get(d, 0.0) for d in memory_docs],
                                           dtype=np.float32)
                        if all_w.sum() <= 0:
                            raise ValueError('全部历史记忆权重之和为零')
                        all_w = all_w / all_w.sum()
                        all_cos = cos[:, all_vec_idx]
                        all_max = all_cos.max(axis=1)
                        all_wmean = all_cos @ all_w
                        # count / last_dist
                        counts = np.zeros(len(cand_docs), dtype=np.float32)
                        last_dist = np.full(len(cand_docs), np.nan, dtype=np.float32)
                        last_dist_valid = np.zeros(len(cand_docs), dtype=bool)
                        count_by_doc: dict[str, int] = {}
                        last_depth_by_doc: dict[str, int] = {}
                        for entry in state:
                            s_depth = int(entry['depth'])
                            for d in {str(x) for x in entry['top_docs'][:top_k]}:
                                count_by_doc[d] = count_by_doc.get(d, 0) + 1
                                last_depth_by_doc[d] = max(last_depth_by_doc.get(d, s_depth), s_depth)
                        for j, d in enumerate(cand_docs):
                            if d in count_by_doc:
                                counts[j] = float(count_by_doc[d])
                                last_dist[j] = float(depth - last_depth_by_doc[d])
                                last_dist_valid[j] = True
                        features[base_idx, :, COL['hist_mem_prev_max_cos']] = prev_max
                        features[base_idx, :, COL['hist_mem_prev_wmean_cos']] = prev_wmean
                        features[base_idx, :, COL['hist_mem_all_max_cos']] = all_max
                        features[base_idx, :, COL['hist_mem_all_wmean_cos']] = all_wmean
                        features[base_idx, :, COL['hist_mem_count']] = counts
                        features[base_idx, :, COL['hist_mem_last_dist']] = last_dist
                        features[base_idx, :, COL['hist_mem_present']] = 1.0
                        masks[base_idx, :, COL['hist_mem_prev_max_cos']] = True
                        masks[base_idx, :, COL['hist_mem_prev_wmean_cos']] = True
                        masks[base_idx, :, COL['hist_mem_all_max_cos']] = True
                        masks[base_idx, :, COL['hist_mem_all_wmean_cos']] = True
                        masks[base_idx, :, COL['hist_mem_count']] = True
                        masks[base_idx, :, COL['hist_mem_last_dist']] = last_dist_valid
                        masks[base_idx, :, COL['hist_mem_present']] = True
                        # 上一轮 BGE 前五 vs LightOn 前五。
                        prev_row = rows[int(prev_entry['row_index'])]
                        prev_topic = str(prev_row['topic'])
                        prev_bge_top5 = _bge_top_docs(bge_rankings, 'full', prev_topic, 5)
                        prev_lig_top5 = top5_docs[int(prev_entry['row_index'])][:5]
                        prev_overlap_bge_lighton[i] = _overlap_fraction(
                            prev_bge_top5, prev_lig_top5, 5)
                        prev_overlap_valid[i] = True
                    # 完成当前轮特征后才把本轮无监督 LightOn top5 写入状态。
                    state.append({'depth': depth, 'top_docs': top5_docs[i], 'row_index': i})

            # ---- 写入查询级常量列与答案/重合特征
            for name, arr in (
                    ('hist_ans_last_bm25_raw', ans_last_raw),
                    ('hist_ans_last_bm25_z', ans_last_z),
                    ('hist_ans_all_bm25_raw', ans_all_raw),
                    ('hist_ans_all_bm25_z', ans_all_z),
                    ('hist_ans_last_rare_cover', ans_last_cover),
                    ('hist_ans_all_rare_cover', ans_all_cover)):
                valid = np.isfinite(arr)
                features[:, :, COL[name]] = np.where(valid, arr, np.nan).astype(np.float32)
                masks[:, :, COL[name]] = valid
            fill_constant(COL['hist_ans_present'], ans_present, np.ones(n_queries, dtype=bool))
            fill_constant(COL['hist_qh_entity_overlap'], qh_overlap, qh_valid)
            fill_constant(COL['hist_top10_overlap_bge_curr_full'], overlap_bge,
                          overlap_bge_valid)
            fill_constant(COL['hist_top10_overlap_bm25_curr_full'], overlap_bm25,
                          overlap_bm25_valid)
            fill_constant(COL['hist_prev_top5_overlap_bge_lighton'],
                          prev_overlap_bge_lighton, prev_overlap_valid)

            # ---- 校验并写出
            valid_needed = masks
            if not np.isfinite(features[valid_needed]).all():
                raise ValueError(f'{domain}/{sp} 历史特征在有效掩码处出现非有限值')
            if np.isnan(features[masks]).any():
                raise ValueError(f'{domain}/{sp} 有效掩码处存在 NaN')

            gate[:, GCOL['has_history']] = has_history_arr
            gate_mask[:, GCOL['has_history']] = True
            gate[:, GCOL['qh_entity_overlap']] = qh_overlap
            gate_mask[:, GCOL['qh_entity_overlap']] = qh_valid
            gate[:, GCOL['hist_ans_present']] = ans_present
            gate_mask[:, GCOL['hist_ans_present']] = True
            gate[:, GCOL['top10_overlap_bge_curr_full']] = overlap_bge
            gate_mask[:, GCOL['top10_overlap_bge_curr_full']] = overlap_bge_valid
            gate[:, GCOL['prev_top5_overlap_bge_lighton']] = prev_overlap_bge_lighton
            gate_mask[:, GCOL['prev_top5_overlap_bge_lighton']] = prev_overlap_valid
            if not np.isfinite(gate[gate_mask]).all():
                raise ValueError(f'{domain}/{sp} 历史门控输入在有效掩码处出现非有限值')

            common_meta = {
                'query_hash': table['query_hash'],
                'candidate_hash': table['candidate_hash'],
                'domain': domain,
                'split': sp,
                'input_sources': {
                    'lighton_features': str(lighton_path.relative_to(root)),
                    'bge_rankings': str(bge_path.relative_to(root)),
                    'bge_index': f'indexes/bge/{domain}',
                    'lexical_index_root': str(cfg['hybrid']['lexical_index_root']),
                },
                'definition': {
                    'memory_top_k': top_k,
                    'memory_turn_decay': decay,
                    'memory_source': 'previous turns unsupervised LightOn top5',
                    'doc_representation': 'BGE chunk vectors mean then L2 normalize (FP32)',
                    'rare_idf_quantile': rare_q,
                    'rare_cover_denominator': 'number of rare answer content terms',
                    'overlap_denominators': {'bge_top10': 10, 'bm25_top10': 10,
                                             'prev_top5': 5},
                    'first_turn': 'empty memory, explicit has_history=0, memory NaNs masked',
                },
            }
            meta = {
                'schema': SCHEMA_FEATURES,
                **common_meta,
                'columns': list(HISTORY_COLUMNS),
                'masked_columns': list(MASKABLE_COLUMNS),
            }
            path_feat = root / 'shared' / sp / domain / 'history_features.npz'
            if write:
                save_feature_bundle(path_feat, features, masks, meta)
                gate_path = root / 'shared' / sp / domain / 'history_gate.npz'
                atomic_npz(gate_path, gate=gate.astype(np.float32),
                           gate_mask=gate_mask.astype(bool))
                atomic_json(gate_path.with_suffix('.meta.json'), {
                    'schema': SCHEMA_GATE,
                    'domain': domain,
                    'split': sp,
                    'columns': list(HISTORY_GATE_COLUMNS),
                    'masked_columns': [
                        'qh_entity_overlap', 'top10_overlap_bge_curr_full',
                        'prev_top5_overlap_bge_lighton'],
                    'query_hash': table['query_hash'],
                    'candidate_hash': table['candidate_hash'],
                })
            outputs.setdefault(sp, {})[domain] = {
                'features_path': str(path_feat),
                'gate_path': str(root / 'shared' / sp / domain / 'history_gate.npz'),
                'rows': n_queries,
            }
    return outputs


# 编排层兼容别名（同名签名，按可用关键字调用）。
build_history_features = build_history_files
build_history = build_history_files


def load_history_bundle(root: Path | str, split: str, domain: str) -> dict[str, Any]:
    """读取并校验历史特征与历史门控，供 joint_features 使用。"""
    root = Path(root)
    fpath = root / 'shared' / split / domain / 'history_features.npz'
    gpath = root / 'shared' / split / domain / 'history_gate.npz'
    for path in (fpath, gpath):
        if not path.is_file():
            raise FileNotFoundError(f'缺少历史特征文件: {path}')
    fmeta = read_json(fpath.with_suffix('.meta.json'))
    if fmeta.get('schema') != SCHEMA_FEATURES or fmeta.get('columns') != HISTORY_COLUMNS:
        raise ValueError(f'{fpath} 历史特征 meta 不匹配')
    data = np.load(fpath)
    features = np.asarray(data['features'], dtype=np.float32)
    mask = np.asarray(data['mask'], dtype=bool)
    if features.shape[2] != len(HISTORY_COLUMNS) or mask.shape != features.shape:
        raise ValueError(f'{fpath} 历史特征形状/mask 错误')
    if not np.isfinite(features[mask]).all():
        raise ValueError(f'{fpath} 有效掩码处存在非有限值')
    gmeta = read_json(gpath.with_suffix('.meta.json'))
    if gmeta.get('schema') != SCHEMA_GATE or gmeta.get('columns') != HISTORY_GATE_COLUMNS:
        raise ValueError(f'{gpath} 历史门控 meta 不匹配')
    gdata = np.load(gpath)
    gate = np.asarray(gdata['gate'], dtype=np.float32)
    gate_mask = np.asarray(gdata['gate_mask'], dtype=bool)
    if gate.ndim != 2 or gate.shape[1] != len(HISTORY_GATE_COLUMNS) or gate_mask.shape != gate.shape:
        raise ValueError(f'{gpath} 历史门控形状/mask 错误')
    if not np.isfinite(gate[gate_mask]).all():
        raise ValueError(f'{gpath} 有效掩码处存在非有限值')
    return {'features': features, 'mask': mask, 'meta': fmeta,
            'gate': gate, 'gate_mask': gate_mask, 'gate_meta': gmeta}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description='生成严格因果历史证据特征')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'dev'], default=None)
    parser.add_argument('--domains', nargs='+', default=None)
    args = parser.parse_args(argv)
    result = build_history_files(args.root, domains=args.domains, split=args.split)
    count = sum(len(v) for v in result.values())
    print(f'历史特征生成完成: {count} 个域/划分')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
