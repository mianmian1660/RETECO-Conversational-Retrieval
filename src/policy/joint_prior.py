"""多源证据融合与历史感知重排：折内条件长度先验与共享候选读取工具。

做什么：
- 读取 `shared/<split>/<domain>/queries.json` 与 `candidates.jsonl`（按主键和
  `merged_rank` 还原顺序，并校验计数与哈希）；
- 拟合并逐行应用条件长度先验：
  父桶 = 领域组（bright 六域 / other 五域）× BGE 原排名档（1-3、4-10、11-30、
  31-100、其余补充候选）；子桶再按 BGE 未截断正文词元数（<=128、129-256、
  257-512、>512）细分；
  p=(P+alpha)/(N+2*alpha)，p'=(P_child+beta*p)/(N_child+beta)，
  特征 = logit(p') - logit(p)，空桶回退 0；
- 严格按折隔离标签：折内 A 行用排除自身整段对话后的计数；B 行只用 A 全部计数；
  全 Train 重拟合每行排除自身对话；Dev 只用完整 Train 计数，绝不读取 Dev 标签。

输入输出：
- 输入：运行根 root 下的 shared 表、folds、Train qrels（经标签提供者）；
- 输出：`shared/train/<domain>/prior_fold{0..4}.npz`、
  `shared/train/<domain>/prior_full_train_loo.npz`、
  `shared/dev/<domain>/prior_dev.npz` 及各自 `.meta.json`。

关键约束：
- 只统计当前拟合范围内自然出现的候选；禁止使用历史全量先验表；
- 只用 Train 标签且只通过显式标签入口读取；不把标签写入共享无关产物；
- 所有 NPZ/JSON 原子写入；不依赖任何在线服务。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.joint import (  # noqa: E402
    atomic_json,
    atomic_npz,
    candidate_order_hash,
    config,
    filtered_judgments,
    fingerprint,
    fold_assignment,
    load_folds,
    queries as official_queries,
    query_keys_hash,
    read_json,
    read_jsonl,
    save_feature_bundle,
    validate_folds,
)

SCHEMA = 'joint-prior-features-v1'
COLUMNS = ['prior_cond_logit_delta']
LENGTH_BIN_LABELS = ('<=128', '129-256', '257-512', '>512')
RANK_BAND_LABELS = ('1-3', '4-10', '11-30', '31-100', '101-150')
GROUP_LABELS = ('bright', 'other')
N_GROUPS = 2
N_BANDS = 5
N_LENGTHS = 4

SharedRow = dict[str, Any]
LabelsProvider = Callable[[str, str, Sequence[str], dict], Mapping[str, Mapping[str, int]]]


# --------------------------------------------------------------------------- 桶与平滑公式

def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} 必须为整数，收到 {value!r}')
    return int(value)


def length_bin(tokens: Any, bins: Sequence[int] = (128, 256, 512)) -> int:
    """BGE 未截断正文词元数分档：0=<=128，1=129-256，2=257-512，3=>512。"""
    tokens = _as_int(tokens, 'bge_doc_tokens')
    if tokens < 0:
        raise ValueError(f'bge_doc_tokens 不能为负: {tokens}')
    for idx, bound in enumerate(bins):
        if tokens <= bound:
            return idx
    return len(bins)


def rank_band(rank: Any) -> int:
    """BGE 原排名分档：0=1-3，1=4-10，2=11-30，3=31-100，4=其余补充候选。

    缺失（None）或超过 100 名统一归入“其余补充候选”。非法值直接报错。
    """
    if rank is None:
        return 4
    rank = _as_int(rank, 'bge_rank')
    if rank <= 0:
        raise ValueError(f'bge_rank 必须为正整数: {rank}')
    if rank <= 3:
        return 0
    if rank <= 10:
        return 1
    if rank <= 30:
        return 2
    if rank <= 100:
        return 3
    return 4


def domain_group_index(domain: str, cfg: dict) -> int:
    if domain in set(cfg['bright_domains']):
        return 0
    if domain in set(cfg['other_domains']):
        return 1
    raise ValueError(f'未知领域或缺少领域分组: {domain!r}')


def logit(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError(f'概率超出 (0,1): {p}')
    return math.log(p / (1.0 - p))


def prior_logit_delta(parent_P: int, parent_N: int, child_P: int, child_N: int,
                      parent_smoothing: float = 1.0, child_smoothing: float = 50.0) -> float:
    """计算单个候选的 logit(p') - logit(p)；空桶返回 0.0。"""
    parent_P, parent_N = int(parent_P), int(parent_N)
    child_P, child_N = int(child_P), int(child_N)
    if parent_N < 0 or parent_P < 0 or parent_P > parent_N:
        raise ValueError(f'非法父桶计数 P={parent_P}, N={parent_N}')
    if child_N < 0 or child_P < 0 or child_P > child_N:
        raise ValueError(f'非法子桶计数 P={child_P}, N={child_N}')
    if child_N > parent_N or child_P > parent_P:
        raise ValueError('子桶计数不能超过父桶')
    alpha = float(parent_smoothing)
    beta = float(child_smoothing)
    if alpha <= 0 or beta <= 0:
        raise ValueError('平滑参数必须为正')
    if parent_N == 0:
        if child_N != 0:
            raise ValueError('父桶为空而子桶非空')
        return 0.0
    p = (parent_P + alpha) / (parent_N + 2.0 * alpha)
    if child_N == 0:
        # p' = (0 + beta * p) / (0 + beta) = p，增量精确为 0。
        return 0.0
    p_child = (child_P + beta * p) / (child_N + beta)
    return logit(p_child) - logit(p)


# --------------------------------------------------------------------------- 计数结构

def empty_counts() -> dict[str, np.ndarray]:
    return {
        'parent_P': np.zeros((N_GROUPS, N_BANDS), dtype=np.int64),
        'parent_N': np.zeros((N_GROUPS, N_BANDS), dtype=np.int64),
        'child_P': np.zeros((N_GROUPS, N_BANDS, N_LENGTHS), dtype=np.int64),
        'child_N': np.zeros((N_GROUPS, N_BANDS, N_LENGTHS), dtype=np.int64),
    }


def copy_counts(counts: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.array(v, dtype=np.int64, copy=True) for k, v in counts.items()}


def accumulate_counts(counts: dict[str, np.ndarray], groups: Any, bands: Any,
                      lengths: Any, positives: Any) -> None:
    """把候选贡献累加进 counts。groups/bands/lengths/positives 形状一致。"""
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    bands = np.asarray(bands, dtype=np.int64).reshape(-1)
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    positives = np.asarray(positives, dtype=np.int64).reshape(-1)
    if not (groups.size == bands.size == lengths.size == positives.size):
        raise ValueError('计数输入形状不一致')
    if groups.size == 0:
        return
    if not np.all((groups >= 0) & (groups < N_GROUPS)):
        raise ValueError('领域组编号越界')
    if not np.all((bands >= 0) & (bands < N_BANDS)):
        raise ValueError('排名档编号越界')
    if not np.all((lengths >= 0) & (lengths < N_LENGTHS)):
        raise ValueError('长度档编号越界')
    if not np.all((positives == 0) | (positives == 1)):
        raise ValueError('正例标记必须为 0/1')
    parent_idx = groups * N_BANDS + bands
    child_idx = parent_idx * N_LENGTHS + lengths
    counts['parent_N'] += np.bincount(parent_idx, minlength=N_GROUPS * N_BANDS).reshape(
        N_GROUPS, N_BANDS).astype(np.int64)
    counts['parent_P'] += np.bincount(parent_idx, weights=positives,
                                      minlength=N_GROUPS * N_BANDS).reshape(
        N_GROUPS, N_BANDS).astype(np.int64)
    counts['child_N'] += np.bincount(child_idx, minlength=N_GROUPS * N_BANDS * N_LENGTHS
                                     ).reshape(N_GROUPS, N_BANDS, N_LENGTHS).astype(np.int64)
    counts['child_P'] += np.bincount(child_idx, weights=positives,
                                     minlength=N_GROUPS * N_BANDS * N_LENGTHS
                                     ).reshape(N_GROUPS, N_BANDS, N_LENGTHS).astype(np.int64)


def row_contribution(group: int, bands: np.ndarray, lengths: np.ndarray,
                     positives: np.ndarray) -> dict[str, np.ndarray]:
    contrib = empty_counts()
    group_arr = np.full(np.asarray(bands).shape, int(group), dtype=np.int64)
    accumulate_counts(contrib, group_arr, bands, lengths, positives)
    return contrib


def subtract_counts(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for key in ('parent_P', 'parent_N', 'child_P', 'child_N'):
        arr = np.asarray(a[key], dtype=np.int64) - np.asarray(b[key], dtype=np.int64)
        if np.any(arr < 0):
            raise ValueError(f'计数相减出现负数: {key}')
        out[key] = arr
    return out


def add_counts(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: np.asarray(a[key], dtype=np.int64) + np.asarray(b[key], dtype=np.int64)
            for key in ('parent_P', 'parent_N', 'child_P', 'child_N')}


def counts_digest(counts: Mapping[str, np.ndarray]) -> str:
    payload = {key: np.asarray(counts[key], dtype=np.int64).tolist()
               for key in ('parent_P', 'parent_N', 'child_P', 'child_N')}
    return fingerprint(payload)


def apply_counts_to_row(counts: Mapping[str, np.ndarray], group: int,
                        bands: np.ndarray, lengths: np.ndarray,
                        parent_smoothing: float = 1.0,
                        child_smoothing: float = 50.0) -> np.ndarray:
    """给一行内 K 个候选计算条件先验特征（float32, [K]）。"""
    bands = np.asarray(bands, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    if bands.shape != lengths.shape:
        raise ValueError('bands 与 lengths 形状不一致')
    out = np.zeros(bands.shape, dtype=np.float32)
    parent_P = np.asarray(counts['parent_P'])
    parent_N = np.asarray(counts['parent_N'])
    child_P = np.asarray(counts['child_P'])
    child_N = np.asarray(counts['child_N'])
    flat_bands = bands.reshape(-1)
    flat_lengths = lengths.reshape(-1)
    for idx, (b, l) in enumerate(zip(flat_bands.tolist(), flat_lengths.tolist())):
        out.reshape(-1)[idx] = prior_logit_delta(
            parent_P[group, b], parent_N[group, b],
            child_P[group, b, l], child_N[group, b, l],
            parent_smoothing=parent_smoothing, child_smoothing=child_smoothing)
    return out


# --------------------------------------------------------------------------- 共享候选表读取

def load_domain_candidates(root: Path | str, split: str, domain: str,
                           cfg: Optional[dict] = None) -> dict[str, Any]:
    """读取并校验一域一个划分的 queries.json 与 candidates.jsonl。

    文件行序可被打乱：先按 queries.json 的官方顺序、再按 merged_rank 还原。
    重复键、缺候选、重复文档、哈希不符均直接报错。
    """
    cfg = cfg or config()
    root = Path(root)
    base = root / 'shared' / split / domain
    qpath = base / 'queries.json'
    cpath = base / 'candidates.jsonl'
    mpath = base / 'candidates.meta.json'
    if not qpath.is_file():
        raise FileNotFoundError(f'缺少查询表: {qpath}')
    if not cpath.is_file():
        raise FileNotFoundError(f'缺少候选表: {cpath}')
    rows = read_json(qpath)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'查询表为空或格式错误: {qpath}')
    required = {'split', 'domain', 'conversation', 'turn', 'topic', 'depth', 'query', 'history'}
    seen_topics: set[str] = set()
    for row in rows:
        missing = required - set(row)
        if missing:
            raise ValueError(f'{qpath} 查询行缺少字段: {sorted(missing)}')
        if row['split'] != split or row['domain'] != domain:
            raise ValueError(f'{qpath} 查询行 split/domain 与路径不一致')
        topic = str(row['topic'])
        if topic in seen_topics:
            raise ValueError(f'{qpath} topic 重复: {topic}')
        seen_topics.add(topic)
    topic_to_index = {str(r['topic']): i for i, r in enumerate(rows)}
    pool_size = int(cfg['candidate']['pool_size'])
    buckets: list[list[dict]] = [[] for _ in rows]
    with cpath.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            topic = str(item.get('topic', ''))
            if topic not in topic_to_index:
                raise ValueError(f'{cpath}:{line_no} 出现未知 topic {topic!r}（跨域错位或标签缺失）')
            buckets[topic_to_index[topic]].append(item)
    aligned: list[list[dict]] = []
    doc_ids: list[list[str]] = []
    for i, (row, bucket) in enumerate(zip(rows, buckets)):
        if len(bucket) != pool_size:
            raise ValueError(
                f'{domain}/{split} topic={row["topic"]} 候选数 {len(bucket)} != {pool_size}')
        ranked: list[tuple[int, dict]] = []
        for item in bucket:
            if 'merged_rank' not in item or 'doc_id' not in item:
                raise ValueError(f'{domain}/{split} topic={row["topic"]} 候选行缺 merged_rank/doc_id')
            rank = item['merged_rank']
            if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
                raise ValueError(f'{domain}/{split} topic={row["topic"]} merged_rank 非整数')
            ranked.append((int(rank), item))
        ranked.sort(key=lambda pair: pair[0])
        ranks = [r for r, _ in ranked]
        if ranks != list(range(1, pool_size + 1)):
            raise ValueError(f'{domain}/{split} topic={row["topic"]} merged_rank 不连续或重复: {ranks[:5]}')
        docs = [str(item['doc_id']) for _, item in ranked]
        if len(docs) != len(set(docs)):
            raise ValueError(f'{domain}/{split} topic={row["topic"]} 存在重复 doc_id')
        aligned.append([item for _, item in ranked])
        doc_ids.append(docs)
    query_hash = query_keys_hash(rows)
    candidate_hash = candidate_order_hash([str(r['topic']) for r in rows], doc_ids)
    meta = None
    if mpath.is_file():
        meta = read_json(mpath)
        if 'query_hash' in meta and meta['query_hash'] != query_hash:
            raise ValueError(f'{mpath} query_hash 与查询表不一致')
        if 'candidate_hash' in meta and meta['candidate_hash'] != candidate_hash:
            raise ValueError(f'{mpath} candidate_hash 与候选表不一致')
    return {
        'root': root, 'split': split, 'domain': domain, 'rows': rows,
        'candidates': aligned, 'doc_ids': doc_ids,
        'query_hash': query_hash, 'candidate_hash': candidate_hash,
        'meta': meta,
    }


def candidate_cells(table: Mapping[str, Any], cfg: dict) -> dict[str, Any]:
    """从候选行提取领域组、排名档、长度档与文档矩阵。"""
    domain = table['domain']
    group = domain_group_index(domain, cfg)
    n_queries = len(table['rows'])
    pool = int(cfg['candidate']['pool_size'])
    bands = np.zeros((n_queries, pool), dtype=np.int64)
    lengths = np.zeros((n_queries, pool), dtype=np.int64)
    bins = cfg['prior']['length_bins']
    for i, bucket in enumerate(table['candidates']):
        if len(bucket) != pool:
            raise ValueError(f'{domain} 第 {i} 轮候选数不是 {pool}')
        for j, item in enumerate(bucket):
            if 'bge_doc_tokens' not in item or 'bge_rank' not in item:
                raise ValueError(
                    f'{domain}/{table["split"]} 候选缺 bge_doc_tokens/bge_rank: '
                    f'{item.get("doc_id")}')
            tokens = item['bge_doc_tokens']
            if tokens is None:
                raise ValueError(f'{domain}/{table["split"]} 候选缺少 bge_doc_tokens: {item.get("doc_id")}')
            lengths[i, j] = length_bin(tokens, bins)
            bands[i, j] = rank_band(item['bge_rank'])
    return {
        'group': group, 'bands': bands, 'lengths': lengths,
        'doc_ids': table['doc_ids'], 'n_queries': n_queries,
    }


def _labels_hash(parts: Iterable[tuple[str, str, Sequence[str]]]) -> str:
    payload = [[domain, topic, list(docs)] for domain, topic, docs in sorted(parts)]
    return fingerprint(payload)


def _positive_sets(labels: Mapping[str, Mapping[str, int]],
                   topics: Sequence[str], doc_ids: Sequence[Sequence[str]]) -> list[np.ndarray]:
    out = []
    for topic, docs in zip(topics, doc_ids):
        judged = labels.get(topic, {}) if labels else {}
        pos = {str(d) for d, rel in judged.items() if int(rel) > 0}
        out.append(np.asarray([1 if d in pos else 0 for d in docs], dtype=np.int64))
    return out


def build_prior_files(root: Path | str, cfg: Optional[dict] = None,
                      domains: Optional[Sequence[str]] = None,
                      labels_provider: Optional[LabelsProvider] = None,
                      folds: Optional[dict] = None,
                      write: bool = True,
                      include_dev: bool = True,
                      split: Optional[str] = None) -> dict[str, Any]:
    """生成六组共用的折内条件长度先验文件。

    labels_provider(domain, split, topics, cfg) 默认调用官方 Train qrels；
    Dev 阶段永不调用 provider(split='dev')。
    """
    cfg = cfg or config()
    root = Path(root)
    domains = list(domains or cfg['domains'])
    if split not in (None, 'train', 'dev'):
        raise ValueError(f'未知 split: {split}')
    do_train = split in (None, 'train')
    do_dev = bool(include_dev) and split in (None, 'dev')
    if folds is None:
        folds = load_folds(root)
        if labels_provider is None:
            validate_folds(folds, cfg)
    else:
        stored = folds.get('hash')
        if stored is not None:
            copy = {k: v for k, v in folds.items() if k != 'hash'}
            if stored != fingerprint(copy):
                raise ValueError('传入 folds 哈希校验失败')
    if int(folds.get('n_folds', 0)) != int(cfg['folds']['n']):
        raise ValueError('folds 折数与配置不一致')
    provider: LabelsProvider = labels_provider or (
        lambda domain, split, topics, c: filtered_judgments(domain, split, topics, c))
    if labels_provider is None and any(domain not in set(cfg['domains']) for domain in domains):
        raise ValueError('官方 qrels 模式只支持配置中的 11 域')

    prior_cfg = cfg['prior']
    parent_smoothing = float(prior_cfg.get('parent_smoothing', 1.0))
    child_smoothing = float(prior_cfg.get('child_smoothing', 50.0))
    bins = prior_cfg['length_bins']
    if list(bins) != [128, 256, 512]:
        raise ValueError(f'当前计划固定长度分档 [128,256,512]，收到 {bins}')

    assignments = {domain: fold_assignment(folds, domain) for domain in domains}

    train_tables: dict[str, dict[str, Any]] = {}
    cells_by_domain: dict[str, dict[str, Any]] = {}
    positives_by_domain: dict[str, list[np.ndarray]] = {}
    labels_by_domain: dict[str, Mapping[str, Mapping[str, int]]] = {}
    conv_contrib: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    global_counts = empty_counts()
    label_parts_train: list[tuple[str, str, list[str]]] = []

    for domain in domains:
        table = load_domain_candidates(root, 'train', domain, cfg)
        train_tables[domain] = table
        cells = candidate_cells(table, cfg)
        cells_by_domain[domain] = cells
        topics = [str(r['topic']) for r in table['rows']]
        labels = provider(domain, 'train', topics, cfg)
        labels_by_domain[domain] = labels
        positives = _positive_sets(labels, topics, table['doc_ids'])
        positives_by_domain[domain] = positives
        for i, topic in enumerate(topics):
            pos_docs = sorted(str(d) for d, rel in (labels.get(topic, {}) or {}).items()
                              if int(rel) > 0)
            label_parts_train.append((domain, topic, pos_docs))
        # 逐行累加全局计数与逐对话贡献。
        rows_by_conv: dict[str, list[int]] = {}
        for i, row in enumerate(table['rows']):
            rows_by_conv.setdefault(str(row['conversation']), []).append(i)
        for i in range(len(table['rows'])):
            group_arr = np.full(positives[i].shape, cells['group'], dtype=np.int64)
            accumulate_counts(global_counts, group_arr, cells['bands'][i],
                              cells['lengths'][i], positives[i])
        for conv, idxs in rows_by_conv.items():
            contrib = empty_counts()
            for i in idxs:
                group_arr = np.full(positives[i].shape, cells['group'], dtype=np.int64)
                accumulate_counts(contrib, group_arr, cells['bands'][i],
                                  cells['lengths'][i], positives[i])
            conv_contrib[(domain, conv)] = contrib
    # 校验折分配覆盖每域全部 Train 对话且对话不跨折。
    for domain in domains:
        fold_sets = [set(str(c) for c in folds['folds'][f]['conversations'].get(domain, []))
                     for f in range(int(cfg['folds']['n']))]
        seen_convs: set[str] = set()
        for fset in fold_sets:
            if seen_convs & fset:
                raise ValueError(f'{domain}: folds 对话跨折重复')
            seen_convs |= fset
        table_convs = {str(r['conversation']) for r in train_tables[domain]['rows']}
        if seen_convs != table_convs:
            raise ValueError(f'{domain}: folds 对话与 Train 表不一致')
        for f_idx, fset in enumerate(fold_sets):
            listed = set(str(t) for t in folds['folds'][f_idx].get('topics', {}).get(domain, []))
            expected = {str(r['topic']) for r in train_tables[domain]['rows']
                        if str(r['conversation']) in fset}
            if listed and listed != expected:
                raise ValueError(f'{domain}: fold {f_idx} topics 与对话分配不一致')

    # 校验全局计数与各对话贡献相加一致。
    summed = empty_counts()
    for contrib in conv_contrib.values():
        summed = add_counts(summed, contrib)
    if counts_digest(summed) != counts_digest(global_counts):
        raise RuntimeError('对话贡献聚合与全局计数不一致')

    full_label_hash = _labels_hash(label_parts_train)
    all_convs = sorted([[domain, conv] for domain in domains
                        for conv in {str(r['conversation']) for r in train_tables[domain]['rows']}])
    all_convs_hash = fingerprint(all_convs)
    all_fit_turns = sum(len(train_tables[d]['rows']) for d in domains)
    full_conv_hash = fingerprint(sorted([[d, c] for (d, c) in conv_contrib]))

    def make_meta(kind: str, domain: str, table: Mapping[str, Any], fold: Optional[int],
                  fit_convs_hash: str, fit_turns: int, fit_label_hash: str,
                  counts_used: Mapping[str, np.ndarray], split_out: str) -> dict:
        return {
            'schema': SCHEMA,
            'kind': kind,
            'fold': fold,
            'split': split_out,
            'domain': domain,
            'columns': list(COLUMNS),
            'masked_columns': [],
            'query_hash': table['query_hash'],
            'candidate_hash': table['candidate_hash'],
            'fit_scope': 'fold_A' if kind == 'fold' else (
                'full_train' if kind in ('full_train_loo', 'dev') else kind),
            'fit_conversations_hash': fit_convs_hash,
            'fit_turns': int(fit_turns),
            'fit_label_hash': fit_label_hash,
            'counts_digest': counts_digest(counts_used),
            'params': {
                'length_bins': list(bins),
                'rank_bands': list(prior_cfg['rank_bands']),
                'parent_smoothing': parent_smoothing,
                'child_smoothing': child_smoothing,
                'group_labels': list(GROUP_LABELS),
                'length_bin_labels': list(LENGTH_BIN_LABELS),
                'rank_band_labels': list(RANK_BAND_LABELS),
                'empty_bucket_value': 0.0,
            },
            'label_source': 'Train qrels only via filtered_judgments' if split_out == 'train'
            else 'Train qrels only; Dev labels never read',
        }

    def write_domain_file(split_out: str, domain: str, path: Path,
                          feats: np.ndarray, meta: dict) -> None:
        mask = np.ones(feats.shape, dtype=bool)
        if write:
            save_feature_bundle(path, feats, mask, meta)

    outputs: dict[str, Any] = {'folds': {}, 'full_train_loo': {}, 'dev': {}, 'summary': {}}

    if do_train:
        # ---- 五折：A = 非 f 折，B = f 折。
        for fold in range(int(cfg['folds']['n'])):
            b_pairs = {(d, str(c)) for d in domains
                       for c in folds['folds'][fold]['conversations'][d]}
            a_counts = copy_counts(global_counts)
            for domain, conv in b_pairs:
                a_counts = subtract_counts(a_counts, conv_contrib[(domain, conv)])
            a_convs_pairs = sorted(
                [domain, str(r['conversation'])]
                for domain in domains
                for r in train_tables[domain]['rows']
                if (domain, str(r['conversation'])) not in b_pairs)
            a_convs_set = sorted({(entry[0], entry[1]) for entry in a_convs_pairs})
            a_convs_hash = fingerprint([[d, c] for d, c in a_convs_set])
            a_turns = sum(1 for entry in a_convs_pairs)
            a_label_parts = []
            for domain in domains:
                table = train_tables[domain]
                labels = labels_by_domain[domain]
                for i, row in enumerate(table['rows']):
                    if (domain, str(row['conversation'])) in b_pairs:
                        continue
                    topic = str(row['topic'])
                    # 复用已读 Train 标签生成 A 的标签摘要（不涉及 B qrels）。
                    pos = sorted(str(d) for d, v in (labels.get(topic, {}) or {}).items()
                                 if int(v) > 0)
                    a_label_parts.append((domain, topic, pos))
            a_label_hash = _labels_hash(a_label_parts)
            for domain in domains:
                table = train_tables[domain]
                cells = cells_by_domain[domain]
                pos_rows = positives_by_domain[domain]
                assigns = assignments[domain]
                n_q = len(table['rows'])
                feats = np.zeros((n_q, int(cfg['candidate']['pool_size']), 1), dtype=np.float32)
                for i, row in enumerate(table['rows']):
                    conv = str(row['conversation'])
                    if assigns[conv] == fold:
                        counts_row = a_counts
                    else:
                        counts_row = subtract_counts(a_counts, conv_contrib[(domain, conv)])
                    delta = apply_counts_to_row(counts_row, cells['group'], cells['bands'][i],
                                                cells['lengths'][i], parent_smoothing,
                                                child_smoothing)
                    feats[i, :, 0] = delta
                if not np.isfinite(feats).all():
                    raise ValueError(f'先验特征出现非有限值: fold={fold} domain={domain}')
                meta = make_meta('fold', domain, table, fold, a_convs_hash, a_turns,
                                 a_label_hash, a_counts, 'train')
                meta['fit_conversations_count'] = len(a_convs_set)
                path = root / 'shared/train' / domain / f'prior_fold{fold}.npz'
                write_domain_file('train', domain, path, feats, meta)
                outputs['folds'].setdefault(str(fold), {})[domain] = {
                    'path': str(path), 'meta': meta}
            outputs['summary'][f'fold_{fold}'] = {
                'fit_conversations': len(a_convs_set), 'fit_turns': a_turns,
                'fit_label_hash': a_label_hash, 'counts_digest': counts_digest(a_counts)}

        # ---- 全 Train 重拟合：每行排除自身整段对话。
        full_conv_hash = fingerprint(sorted([[d, c] for (d, c) in conv_contrib]))
        for domain in domains:
            table = train_tables[domain]
            cells = cells_by_domain[domain]
            n_q = len(table['rows'])
            feats = np.zeros((n_q, int(cfg['candidate']['pool_size']), 1), dtype=np.float32)
            for i, row in enumerate(table['rows']):
                conv = str(row['conversation'])
                counts_row = subtract_counts(global_counts, conv_contrib[(domain, conv)])
                delta = apply_counts_to_row(counts_row, cells['group'], cells['bands'][i],
                                            cells['lengths'][i], parent_smoothing, child_smoothing)
                feats[i, :, 0] = delta
            if not np.isfinite(feats).all():
                raise ValueError(f'全 Train 先验出现非有限值: {domain}')
            meta = make_meta('full_train_loo', domain, table, None, full_conv_hash,
                             all_fit_turns, full_label_hash, global_counts, 'train')
            meta['fit_conversations_count'] = len(conv_contrib)
            path = root / 'shared/train' / domain / 'prior_full_train_loo.npz'
            write_domain_file('train', domain, path, feats, meta)
            outputs['full_train_loo'][domain] = {'path': str(path), 'meta': meta}
        outputs['summary']['full_train_loo'] = {
            'fit_conversations': len(conv_contrib), 'fit_turns': all_fit_turns,
            'fit_label_hash': full_label_hash, 'counts_digest': counts_digest(global_counts),
            'fit_conversations_hash': full_conv_hash}

    # ---- Dev：完整 Train 计数；绝不调用 dev 标签。
    if not do_dev:
        return outputs
    for domain in domains:
        dev_table = load_domain_candidates(root, 'dev', domain, cfg)
        dev_cells = candidate_cells(dev_table, cfg)
        n_q = len(dev_table['rows'])
        feats = np.zeros((n_q, int(cfg['candidate']['pool_size']), 1), dtype=np.float32)
        for i in range(n_q):
            delta = apply_counts_to_row(global_counts, dev_cells['group'],
                                        dev_cells['bands'][i], dev_cells['lengths'][i],
                                        parent_smoothing, child_smoothing)
            feats[i, :, 0] = delta
        if not np.isfinite(feats).all():
            raise ValueError(f'Dev 先验出现非有限值: {domain}')
        meta = make_meta('dev', domain, dev_table, None, full_conv_hash,
                         all_fit_turns, full_label_hash, global_counts, 'dev')
        meta['fit_conversations_count'] = len(conv_contrib)
        path = root / 'shared/dev' / domain / 'prior_dev.npz'
        write_domain_file('dev', domain, path, feats, meta)
        outputs['dev'][domain] = {'path': str(path), 'meta': meta}
    outputs['summary']['dev'] = {
        'fit_conversations': len(conv_contrib), 'fit_turns': all_fit_turns,
        'fit_label_hash': full_label_hash, 'counts_digest': counts_digest(global_counts),
        'fit_conversations_hash': full_conv_hash}
    return outputs


def load_prior_feature(root: Path | str, split: str, domain: str, fold: Optional[int],
                       cfg: Optional[dict] = None) -> tuple[np.ndarray, dict]:
    """读取并校验某折/Dev 的单个先验特征列 (N,K,1)。"""
    cfg = cfg or config()
    root = Path(root)
    if split == 'train':
        if fold is None:
            raise ValueError('Train 先验必须指定外折 fold')
        path = root / 'shared/train' / domain / f'prior_fold{int(fold)}.npz'
    elif split == 'dev':
        path = root / 'shared/dev' / domain / 'prior_dev.npz'
    else:
        raise ValueError(f'未知 split: {split}')
    if not path.is_file():
        raise FileNotFoundError(f'缺少先验特征文件: {path}')
    meta = read_json(path.with_suffix('.meta.json'))
    if meta.get('schema') != SCHEMA or meta.get('columns') != COLUMNS:
        raise ValueError(f'{path} 先验 meta 不匹配')
    data = np.load(path)
    features = np.asarray(data['features'], dtype=np.float32)
    mask = np.asarray(data['mask'], dtype=bool)
    if features.ndim != 3 or features.shape[2] != 1:
        raise ValueError(f'{path} 先验特征形状错误: {features.shape}')
    if mask.shape != features.shape or not mask.all():
        raise ValueError(f'{path} 先验 mask 必须全为有效')
    if not np.isfinite(features[mask]).all():
        raise ValueError(f'{path} 先验特征含非有限值')
    table = load_domain_candidates(root, split, domain, cfg)
    if meta.get('query_hash') != table['query_hash'] or \
            meta.get('candidate_hash') != table['candidate_hash']:
        raise ValueError(f'{path} 先验 key 哈希与共享候选表不一致')
    if features.shape[:2] != (len(table['rows']), int(cfg['candidate']['pool_size'])):
        raise ValueError(f'{path} 先验行数与共享候选表不一致')
    return features, meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description='生成折内条件长度先验文件')
    parser.add_argument('--root', type=Path, required=True, help='统一运行根 R')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--split', choices=['train', 'dev'], default=None,
                        help='只写指定划分（train 仅写折内先验；dev 仅写 Dev 先验）')
    parser.add_argument('--skip-dev', action='store_true',
                        help='Dev 共享候选尚未生成时只写 Train 先验')
    args = parser.parse_args(argv)
    summary = build_prior_files(args.root, domains=args.domains,
                                include_dev=not args.skip_dev, split=args.split)
    print(f'先验生成完成: {len(summary["folds"])} 折, '
          f'{len(summary["dev"])} 域 Dev')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
