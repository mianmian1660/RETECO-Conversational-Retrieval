"""合成测试夹具：为 top100 消融流水线与独立评测构造最小可运行输入。

仅使用临时目录内的合成查询、语料、qrels、S/R 只读来源缓存与配置；
不访问真实数据、模型权重、服务器或 Dev 标签。供
``tests/test_top100_ablation_pipeline_synthetic.py`` 使用。
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as J  # noqa: E402
from common import top100_ablation as C  # noqa: E402

REAL_CONFIG = ROOT / 'configs/top100_ablation.json'
POOL = 150
DEPTH = 100
VIEW_IDS = ('query_only', 'current_chunk', 'author_prompt', 'qwen_check')


# --------------------------------------------------------------------------- 写文件辅助

def _sha_text(text: Any) -> str:
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    J.atomic_json(path, obj)


def _write_npz(path: Path, **arrays: Any) -> None:
    J.atomic_npz(path, **arrays)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    J.atomic_jsonl(path, rows)


# --------------------------------------------------------------------------- 数据生成

def _conversation_benchmark(domains: Sequence[str],
                            conversations: Sequence[tuple[str, int]],
                            data_root: Path) -> None:
    for domain in domains:
        convs = []
        for conv, n_turns in conversations:
            turns = []
            for t in range(1, int(n_turns) + 1):
                turns.append({
                    'turn_id': t,
                    'query': f'{domain} {conv} question turn {t}',
                    'conversation_history': (
                        '' if t == 1 else
                        f'User: {domain} {conv} question {t - 1}\n'
                        f'Assistant: {domain} {conv} answer {t - 1}'),
                })
            convs.append({'id': str(conv), 'turns': turns})
        _write_json(data_root / domain / 'benchmark_train.json', convs)


def _corpus(domain: str) -> tuple[list[str], list[str], str]:
    ids = [f'{domain}_d{i:03d}' for i in range(POOL)]
    texts = [f'{domain} document text {i} unique body' for i in range(POOL)]
    outside = f'{domain}_outside'
    return ids, texts, outside


def _write_corpus_and_qrels(data_root: Path, domain: str,
                            positives_by_topic: Mapping[str, Sequence[str]]) -> None:
    ids, texts, outside = _corpus(domain)
    ddir = data_root / domain
    ddir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({'doc_id': d, 'content': t}, ensure_ascii=False)
             for d, t in zip(ids, texts)]
    lines.append(json.dumps({'doc_id': outside, 'content': f'{domain} outside doc'},
                            ensure_ascii=False))
    (ddir / 'documents.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    qlines = []
    for topic, docs in positives_by_topic.items():
        for doc in docs:
            qlines.append(f'{topic} 0 {doc} 1')
    (ddir / 'qrels_train.txt').write_text(
        '\n'.join(qlines) + ('\n' if qlines else ''), encoding='utf-8')


def _topics_for(conversations: Sequence[tuple[str, int]]) -> list[str]:
    return [f'{conv}_turn_{t}' for conv, n_turns in conversations
            for t in range(1, int(n_turns) + 1)]


def _make_cfg_template(tmp_path: Path, domains: Sequence[str], data_root: Path,
                       S: Path, R: Path, n_folds: int) -> dict:
    cfg = json.loads(REAL_CONFIG.read_text(encoding='utf-8'))
    cfg['domains'] = list(domains)
    cfg['data_root'] = str(data_root)
    cfg['source']['S']['root'] = str(S)
    cfg['source']['R']['root'] = str(R)
    cfg['source']['S']['freeze_git'] = 'synthetic-S-freeze'
    cfg['source']['R']['freeze_git'] = 'synthetic-R-freeze'
    cfg['matrix_source'] = {
        'path': str(tmp_path / 'missing_matrix_file.json'),
        'sha256': '0' * 64,
    }
    cfg['folds'] = {'n': int(n_folds), 'seed': 42,
                    'group_key': ['domain', 'conversation']}
    return cfg


# --------------------------------------------------------------------------- 主夹具

def build_pipeline_fixture(tmp_path: Path,
                           domains: Sequence[str] = ('biology',),
                           conversations: Sequence[tuple[str, int]] = (
                               ('c0', 2), ('c1', 2), ('c2', 1), ('c3', 1)),
                           n_folds: int = 2,
                           seed: int = 17) -> SimpleNamespace:
    """构造完整的最小 S/R 来源、数据根、配置和空运行根。

    返回 ``SimpleNamespace`` 字段：tmp_path, data_root, S, R, root, cfg, cfg_path,
    domains, conversations, topics, rows_by_domain, positives, baseline, folds。
    """
    tmp_path = Path(tmp_path)
    domains = [str(d) for d in domains]
    conversations = [(str(c), int(n)) for c, n in conversations]
    data_root = tmp_path / 'data'
    S = tmp_path / 'S'
    R = tmp_path / 'R'
    run_root = tmp_path / 'run'
    run_root.mkdir(parents=True, exist_ok=True)

    # 基准对话与话题
    _conversation_benchmark(domains, conversations, data_root)
    topics_all = _topics_for(conversations)

    # 先建立配置骨架以调用官方 white-list 查询器
    cfg = _make_cfg_template(tmp_path, domains, data_root, S, R, n_folds)

    # 每个域每话题 150 候选，分数不随候选下标单调，得到非平凡 base_index
    rng = np.random.default_rng(int(seed))
    rows_by_domain: dict[str, list[dict]] = {}
    positives: dict[str, dict[str, list[str]]] = {}
    scores_by_domain: dict[str, np.ndarray] = {}
    raw_diff_by_domain: dict[str, np.ndarray] = {}
    text_sha_by_domain: dict[str, np.ndarray] = {}
    docs150_by_domain: dict[str, np.ndarray] = {}

    for domain in domains:
        rows = J.queries(domain, 'train', cfg)
        topics = [str(r['topic']) for r in rows]
        if topics != topics_all:
            raise RuntimeError('合成查询 topics 顺序意外变化')
        rows_by_domain[domain] = rows
        ids, texts, outside = _corpus(domain)
        n = len(rows)
        scores = np.zeros((n, POOL), dtype=np.float32)
        raw_diff = rng.normal(0.0, 2.0, size=(n, POOL)).astype(np.float32)
        text_sha = np.empty((n, POOL), dtype='U64')
        pos_map: dict[str, list[str]] = {}
        docs150 = np.tile(np.asarray(ids, dtype=str), (n, 1))
        for qi, topic in enumerate(topics):
            # 每轮唯一且 penetrable 的分数
            scores[qi] = (np.arange(POOL, dtype=np.float32) * 0.0 +
                          rng.permutation(POOL).astype(np.float32) / 10.0)
            # 保证严格唯一（极小扰动）
            scores[qi] += (qi + 1) * 1e-4
            order = np.argsort(-scores[qi].astype(np.float64), kind='stable')
            in_top100 = [int(x) for x in order[:100]]
            outside_top = [int(x) for x in order[100:]]
            for j in range(POOL):
                text_sha[qi, j] = _sha_text(texts[j])
            # 数值打扰后确认唯一
            if len(set(scores[qi].tolist())) != POOL:
                scores[qi] = np.asarray(
                    rng.permutation(POOL).astype(np.float32) * 0.25, dtype=np.float32)
                order = np.argsort(-scores[qi].astype(np.float64), kind='stable')
                in_top100 = [int(x) for x in order[:100]]
                outside_top = [int(x) for x in order[100:]]
            conv, turn_s = topic.split('_turn_')
            t = int(turn_s)
            if domain == domains[0]:
                if (conv, t) == ('c0', 1):
                    pos_map[topic] = [ids[in_top100[2]], ids[in_top100[8]]]
                elif (conv, t) == ('c0', 2):
                    pos_map[topic] = [ids[in_top100[30]]]
                elif (conv, t) == ('c1', 1):
                    pos_map[topic] = [ids[outside_top[20]]]
                elif (conv, t) == ('c1', 2):
                    pos_map[topic] = [outside]
                elif (conv, t) == ('c2', 1):
                    pos_map[topic] = []  # R=0 无标注
                else:
                    pos_map[topic] = [ids[in_top100[0]]]
            else:
                if (conv, t) == ('c0', 1):
                    pos_map[topic] = [ids[in_top100[1]], ids[in_top100[9]]]
                elif (conv, t) == ('c0', 2):
                    pos_map[topic] = [ids[in_top100[40]]]
                elif (conv, t) == ('c1', 1):
                    pos_map[topic] = [ids[outside_top[5]]]
                elif (conv, t) == ('c1', 2):
                    pos_map[topic] = [outside]
                elif (conv, t) == ('c2', 1):
                    pos_map[topic] = []
                else:
                    pos_map[topic] = [ids[in_top100[0]]]
        positives[domain] = pos_map
        scores_by_domain[domain] = scores
        raw_diff_by_domain[domain] = raw_diff
        text_sha_by_domain[domain] = text_sha
        docs150_by_domain[domain] = docs150
        _write_corpus_and_qrels(data_root, domain, pos_map)

    # 官方折分
    folds = J.build_folds(cfg)
    J.atomic_json(S / 'folds' / 'folds.json', folds)
    fold_map_by_domain = {
        domain: J.fold_assignment(folds, domain) for domain in domains
    }
    cfg['source']['S']['folds_sha256'] = J.sha256_file(S / 'folds' / 'folds.json')

    # 更新配置中的域/折/计数，保留 82 行矩阵及固定检验族
    total_turns = 0
    total_convs = 0
    for domain in domains:
        rows = rows_by_domain[domain]
        total_turns += len(rows)
        total_convs += len({str(r['conversation']) for r in rows})
    cfg['design'].update({
        'split': 'train_oof',
        'domains': len(domains),
        'conversations': total_convs,
        'turns': total_turns,
        'folds': list(range(int(n_folds))),
        'pool_size': POOL,
        'depth': DEPTH,
    })
    cfg['ablation'].update({
        'folds': list(range(int(n_folds))),
        'turns': total_turns,
        'conversations': total_convs,
        'domains_count': len(domains),
    })
    cfg_path = tmp_path / 'top100_ablation.json'
    _write_json(cfg_path, cfg)
    cfg['_config_path'] = str(cfg_path)

    # 冻结占位文件（只作来源身份散列）
    _write_json(S / 'freeze' / 'frozen.json', {
        'schema': 'joint-frozen-v1', 'git_sha': cfg['source']['S']['freeze_git'],
        'config_sha': cfg['source']['S']['config_canonical_sha256'],
        'synthetic': True,
    })
    _write_json(R / 'freeze' / 'frozen.json', {
        'schema': 'top100-frozen-v1', 'git_sha': cfg['source']['R']['freeze_git'],
        'config_raw_sha256': cfg['source']['R']['config_raw_sha256'],
        'config_canonical_sha': cfg['source']['R']['config_canonical_sha256'],
        'synthetic': True,
    })
    _write_json(run_root / 'manifest.json', {
        'schema': 'top100-ablation-manifest-v1',
        'root': str(run_root),
        'created_utc': '2026-12-25T00:00:00Z',
        'config_path': str(cfg_path),
        'config_raw_sha256': C.config_raw_sha(cfg=cfg),
        'config_canonical_sha256': C.config_canonical_sha(cfg),
        'fixed_winner': 'A111',
        'winner_source_id': 'joint_evidence',
        'no_new_dev': True,
        'git_sha': 'synthetic-git-sha',
        'source_roots': {'S': str(S), 'R': str(R)},
        'note': 'synthetic test manifest',
    })

    # 写入 S/R 每域缓存与基线
    baseline: dict[str, dict] = {}
    for domain in domains:
        baseline[domain] = _populate_domain_sources(
            cfg, domain, S, R, rows_by_domain[domain], scores_by_domain[domain],
            raw_diff_by_domain[domain], text_sha_by_domain[domain],
            docs150_by_domain[domain], fold_map_by_domain[domain], seed=seed)
    _write_discount_predictions(R, cfg, domains, baseline, seed=seed)

    return SimpleNamespace(
        tmp_path=tmp_path, data_root=data_root, S=S, R=R, root=run_root,
        cfg=cfg, cfg_path=cfg_path, domains=domains,
        conversations=conversations, topics=topics_all,
        rows_by_domain=rows_by_domain, positives=positives,
        baseline=baseline, folds=folds,
    )


def _populate_domain_sources(cfg: dict, domain: str, S: Path, R: Path,
                             rows: list[dict], scores: np.ndarray,
                             raw_diff: np.ndarray, text_sha: np.ndarray,
                             docs150: np.ndarray, fold_map: Mapping[str, int],
                             *, seed: int = 17) -> dict:
    rng = np.random.default_rng(int(seed) + (100 if domain != 'biology' else 0))
    n = len(rows)
    topics = [str(r['topic']) for r in rows]
    ids, texts, outside = _corpus(domain)
    qhash = J.query_keys_hash(rows)
    chash = J.candidate_order_hash(topics, docs150.tolist())
    base = S / 'shared' / 'train' / domain
    base.mkdir(parents=True, exist_ok=True)
    _write_json(base / 'queries.json', rows)

    # candidates 按 merged_rank 1..150 写；bge 字段与特征一致
    cand_rows = []
    best_chunk = np.zeros((n, POOL), dtype=np.int32)
    chunk_count = np.ones((n, POOL), dtype=np.int32)
    bge_rank = np.zeros((n, POOL), dtype=np.int64)
    for qi, row in enumerate(rows):
        for j in range(POOL):
            doc = str(docs150[qi, j])
            text_idx = int(doc.rsplit('_d', 1)[1]) if '_d' in doc else j
            sha = _sha_text(texts[text_idx] if 0 <= text_idx < len(texts) else doc)
            if sha != str(text_sha[qi, j]):
                # text_sha 由 texts[j] 计算；调整二者一致
                sha = _sha_text(texts[j])
                text_sha[qi, j] = sha
            bge_rank[qi, j] = j + 1
            cand_rows.append({
                'schema': 'joint-candidate-v1', 'split': 'train', 'domain': domain,
                'conversation': row['conversation'], 'turn': row['turn'],
                'topic': row['topic'], 'doc_id': doc, 'merged_rank': j + 1,
                'bge_rank': j + 1, 'bge_best_chunk': 0,
                'bge_chunk_count': 1, 'bge_text_sha': sha,
            })
    _write_jsonl(base / 'candidates.jsonl', cand_rows)
    _write_json(base / 'candidates.meta.json', {
        'schema': 'joint-candidates-meta-v1', 'split': 'train', 'domain': domain,
        'query_hash': qhash, 'candidate_hash': chash, 'pool_size': POOL,
    })
    _write_npz(base / 'features_lighton.npz',
               raw_diff=raw_diff.astype(np.float32),
               best_chunk=best_chunk, topics=np.asarray(topics, dtype=str))
    _write_json(base / 'features_lighton.meta.json', {
        'schema': 'joint-lighton-features-v1', 'query_hash': qhash,
        'candidate_hash': chash,
    })
    _write_npz(base / 'bge_candidate_scores.npz',
               full_best_chunk=best_chunk, current_best_chunk=best_chunk,
               chunk_count=chunk_count, text_sha=text_sha.astype(str),
               topics=np.asarray(topics, dtype=str))
    _write_json(base / 'bge_candidate_scores.meta.json', {
        'schema': 'joint-bge-candidate-scores-v1', 'query_hash': qhash,
        'candidate_hash': chash,
    })

    # 旧基线（stable order on scores）
    order = np.argsort(-scores.astype(np.float64), axis=1, kind='stable')
    base_index = order[:, :DEPTH].astype(np.int64)
    rows_idx = np.arange(n, dtype=np.int64)[:, None]
    base_doc_ids = np.asarray(docs150, dtype=str)[rows_idx, base_index]
    fold_arr = np.asarray([int(fold_map[str(r['conversation'])]) for r in rows],
                          dtype=np.int64)
    _write_npz(S / 'oof' / 'joint_rerank' / f'{domain}.npz',
               scores=scores.astype(np.float32),
               topics=np.asarray(topics, dtype=str), fold=fold_arr)

    # R/adapter_t（100 列对齐基线位置）
    p_vals = np.take_along_axis(raw_diff.astype(np.float64), base_index, axis=1)
    t_vals = rng.normal(0.0, 2.0, size=(n, DEPTH)).astype(np.float32)
    _write_npz(R / 'adapter_t' / 'train' / f'{domain}.npz',
               topics=np.asarray(topics, dtype=str),
               raw_score=t_vals, base_index=base_index,
               doc_ids=np.asarray(base_doc_ids, dtype=str))

    # R/views 四视角 30 列
    for view in VIEW_IDS:
        vdir = R / 'views' / 'train' / view
        vdir.mkdir(parents=True, exist_ok=True)
        raw = rng.normal(0.0, 2.0, size=(n, 30)).astype(np.float32)
        _write_npz(vdir / f'{domain}.npz',
                   topics=np.asarray(topics, dtype=str), raw_score=raw,
                   base_index=base_index[:, :30],
                   doc_ids=np.asarray(base_doc_ids, dtype=str)[:, :30])

    # R/cache/loss_fused：discount_pair / first_hit；b_new_100 == fused_150[base_index]
    for method in ('discount_pair', 'first_hit'):
        fused = rng.normal(0.0, 2.0, size=(n, POOL)).astype(np.float32)
        b_new = np.take_along_axis(fused.astype(np.float64), base_index,
                                   axis=1).astype(np.float32)
        _write_npz(R / 'cache' / 'loss_fused' / method / f'{domain}.npz',
                   topics=np.asarray(topics, dtype=str),
                   b_new_100=b_new, fused_150=fused)

    # 种子重放与折扣分支缓存（每折包含全部行，按 fold 对齐）
    for f in range(int(cfg['folds']['n'])):
        sr = rng.normal(0.0, 2.0, size=(3, n, POOL)).astype(np.float32)
        lg = rng.normal(0.0, 2.0, size=(3, n, POOL)).astype(np.float32)
        fused = rng.normal(0.0, 2.0, size=(n, POOL)).astype(np.float32)
        _write_npz(R / 'cache' / 'lgbm_replay' / 'train' / f'fold{f}' /
                   f'{domain}.npz',
                   topics=np.asarray(topics, dtype=str),
                   setrank_seed_scores=sr, lgbm_seed_scores=lg,
                   fused=fused)

    # 历史打分缓存（供 H 组复用）
    for kind, variant in (('plain', 'full'), ('lora', 'full'),
                          ('plain', 'none'), ('lora', 'none')):
        arr = (p_vals.astype(np.float32) if kind == 'plain' else t_vals)
        if variant == 'none':
            arr = arr + rng.normal(0.0, 0.5, size=arr.shape).astype(np.float32)
        _write_npz(R / 'cache' / 'history_scores' / kind / variant /
                   f'{domain}.npz',
                   topics=np.asarray(topics, dtype=str),
                   raw_score=arr.astype(np.float32))

    return {
        'topics': topics, 'base_index': base_index, 'doc_ids': base_doc_ids,
        'fold': fold_arr, 'scores': scores, 'raw_diff': raw_diff,
    }


def _write_discount_predictions(R: Path, cfg: Mapping[str, Any],
                                domains: Sequence[str],
                                baseline: Mapping[str, Mapping[str, Any]],
                                *, seed: int = 17) -> None:
    """predictions_B.npz 为跨域共享文件，按 (domain, topic) 对齐；每折文件可含全部行。"""
    topics: list[str] = []
    doms: list[str] = []
    for domain in domains:
        ts = [str(t) for t in baseline[domain]['topics']]
        topics.extend(ts)
        doms.extend([str(domain)] * len(ts))
    n_all = len(topics)
    for f in range(int(cfg['folds']['n'])):
        for s, ms in enumerate((42, 43, 44)):
            rng = np.random.default_rng(int(seed) + 1000 * s + f + 7)
            disc = rng.normal(0.0, 2.0, size=(n_all, POOL)).astype(np.float32)
            _write_npz(R / 'models' / 'oof' / 'discount_pair' / f'fold{f}' /
                       f'seed{ms}' / 'predictions_B.npz',
                       topics=np.asarray(topics, dtype=str),
                       domains=np.asarray(doms, dtype=str),
                       scores=disc)


def write_history_cache(root: Path, domain: str, baseline: Mapping[str, Any],
                        kind: str, variant: str, *,
                        raw_score: np.ndarray | None = None,
                        seed: int = 23) -> Path:
    """写入运行根 ``cache/history_scores/<kind>/<variant>/<domain>.npz``。"""
    topics = [str(t) for t in baseline['topics']]
    n = len(topics)
    if raw_score is None:
        rng = np.random.default_rng(int(seed))
        raw_score = rng.normal(0.0, 2.0, size=(n, DEPTH)).astype(np.float32)
    arr = np.asarray(raw_score, dtype=np.float32)
    if arr.shape != (n, DEPTH) or not np.isfinite(arr).all():
        raise ValueError(f'raw_score 形状/数值错误: {arr.shape}')
    path = root / 'cache' / 'history_scores' / str(kind) / str(variant) / f'{domain}.npz'
    _write_npz(path, topics=np.asarray(topics, dtype=str), raw_score=arr)
    return path


def add_row_score_cache(root: Path, domain: str, baseline: Mapping[str, Any],
                        row_id: str, kind: str, *, seed: int = 5) -> None:
    """为 adapter_refit / ranker_refit 条件写入合成合并分数文件。"""
    rng = np.random.default_rng(int(seed))
    topics = [str(t) for t in baseline['topics']]
    n = len(topics)
    if kind == 'adapter':
        path = root / 'scores' / row_id / 'adapter_t' / f'{domain}.npz'
        _write_npz(path, topics=np.asarray(topics, dtype=str),
                   raw_score=rng.normal(0.0, 2.0, size=(n, DEPTH)).astype(np.float32),
                   base_index=np.asarray(baseline['base_index'], dtype=np.int64))
    elif kind == 'ranker':
        path = root / 'scores' / row_id / 'ranker' / f'{domain}.npz'
        _write_npz(path, topics=np.asarray(topics, dtype=str),
                   x150=rng.normal(0.0, 2.0, size=(n, POOL)).astype(np.float32),
                   g150=rng.normal(0.0, 2.0, size=(n, POOL)).astype(np.float32))
    else:
        raise ValueError(f'未知缓存类型: {kind}')


def write_minimal_manifest(root: Path, cfg: Mapping[str, Any]) -> Path:
    path = root / 'manifest.json'
    if path.is_file():
        return path
    _write_json(path, {
        'schema': 'top100-ablation-manifest-v1',
        'root': str(root),
        'created_utc': '2026-12-25T00:00:00Z',
        'config_path': str(cfg.get('_config_path')),
        'config_raw_sha256': C.config_raw_sha(cfg=dict(cfg)),
        'config_canonical_sha256': C.config_canonical_sha(dict(cfg)),
        'fixed_winner': 'A111',
        'winner_source_id': 'joint_evidence',
        'no_new_dev': True,
        'git_sha': 'synthetic-git-sha',
        'source_roots': {
            'S': str(C.source_roots(cfg)[0]),
            'R': str(C.source_roots(cfg)[1]),
        },
        'note': 'synthetic test manifest',
    })
    return path
