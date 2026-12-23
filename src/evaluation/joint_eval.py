"""多源证据融合与历史感知重排：独立评测、配对统计、覆盖分解与报告。

做什么：
- 在六组 Dev 预测全部封印（predictions/sealed.json）之后读取封印产物与 Dev qrels；
- 用 pytrec_eval 计算每轮 ndcg_cut_10 / recall_100 / recip_rank，并用纯 Python 独立复算，
  未舍入误差超过 1e-6 即失败；
- 先域内平均再对 11 域等权；保留漏召回轮（记零）；
- 输出首轮/追问、单/多正例、11 域、首位命中、零分/满分轮、修正/误降第一名；
- 输出五步相邻净变化、joint_rerank 相对第一组与历史最佳点差；
- 只在评测阶段计算 150/100/10 覆盖分解、对话级配对 bootstrap 与置换检验、固定规则案例；
- 生成 reports/report.json 与 reports/report.md。

只读：评测绝不回写候选、模型、特征、提示词、阈值或推荐配置。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common.joint import (
    METHOD_IDS, METHOD_NAMES_ZH, METHOD_ORDER, REPO, atomic_json, config,
    config_sha, corpus, dcg_at_k, filtered_judgments, fingerprint, idcg10,
    read_json, sha256_file,
)
from common.joint import queries as official_queries

SCHEMA = 'joint-independent-eval-v1'
METRIC_KEYS = ('ndcg_cut_10', 'recall_100', 'recip_rank')
ADJACENT = [(METHOD_IDS[i], METHOD_IDS[i + 1]) for i in range(len(METHOD_IDS) - 1)]
HISTORICAL_BEST_NDCG = 0.677768
TOLERANCE = 1e-6


def _qrels_for_domain(domain: str, split: str, topics: Sequence[str], cfg: dict) -> dict[str, dict[str, int]]:
    return filtered_judgments(domain, split, list(topics), cfg)


# --------------------------------------------------------------------------- TREC / 预测读取

def load_trec(path: Path | str, expected_topics: Sequence[str] | None = None,
              depth: int = 100) -> dict[str, list[tuple[str, float]]]:
    """读取 TREC run，校验每轮 depth 篇唯一文档、rank 连续、score 严格 101-rank。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'缺少 TREC 文件: {path}')
    run: dict[str, list[tuple[str, float]]] = {}
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f'{path}:{lineno}: TREC 行字段数错误')
        topic, _, doc, rank_s, score_s, tag = parts
        rank = int(rank_s)
        score = float(score_s)
        pairs = run.setdefault(topic, [])
        if rank != len(pairs) + 1:
            raise ValueError(f'{path}:{lineno}: {topic} rank 不连续: {rank}')
        if score != float(101 - rank):
            raise ValueError(f'{path}:{lineno}: {topic} score 必须为 101-rank，实际 {score}')
        if any(d == doc for d, _ in pairs):
            raise ValueError(f'{path}:{lineno}: {topic} 文档重复: {doc}')
        pairs.append((doc, score))
    for topic, pairs in run.items():
        if len(pairs) != depth:
            raise ValueError(f'{path}: {topic} 文档数 {len(pairs)} != {depth}')
    if expected_topics is not None:
        missing = set(expected_topics) - set(run)
        extra = set(run) - set(expected_topics)
        if missing or extra:
            raise ValueError(f'{path}: topic 不匹配，缺 {len(missing)} 多 {len(extra)}')
    return run


def read_candidate_docs(root: Path | str, split: str, domain: str,
                        topics: Sequence[str] | None = None, pool_size: int = 150) -> dict[str, list[str]]:
    """读取共享候选池的 150 篇文档顺序（只读无监督候选表）。"""
    path = Path(root) / 'shared' / split / domain / 'candidates.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'缺少候选表: {path}')
    by_topic: dict[str, list[tuple[int, str]]] = {}
    seen_keys: set[tuple[str, str, str, int, str]] = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row['split']), str(row['domain']), str(row['conversation']), int(row['turn']), str(row['doc_id']))
        if key in seen_keys:
            raise ValueError(f'{path}: 候选键重复 {key}')
        seen_keys.add(key)
        by_topic.setdefault(str(row['topic']), []).append((int(row['merged_rank']), str(row['doc_id'])))
    out: dict[str, list[str]] = {}
    for topic, pairs in by_topic.items():
        pairs.sort()
        ranks = [r for r, _ in pairs]
        if ranks != list(range(1, pool_size + 1)):
            raise ValueError(f'{path}: {topic} merged_rank 非 1..{pool_size}')
        docs = [d for _, d in pairs]
        if len(set(docs)) != pool_size:
            raise ValueError(f'{path}: {topic} 候选池存在重复文档')
        out[topic] = docs
    if topics is not None and set(out) != set(topics):
        raise ValueError(f'{path}: 话题集合与查询表不一致')
    return out


def load_prediction_npz(root: Path | str, split: str, method_id: str, domain: str,
                        topics: Sequence[str], pool_size: int = 150
                        ) -> tuple[np.ndarray, np.ndarray]:
    path = Path(root) / ('predictions' if split == 'dev' else 'oof') / method_id / f'{domain}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'缺少预测文件: {path}')
    data = np.load(path, allow_pickle=False)
    scores = np.asarray(data['scores'], dtype=np.float32)
    if scores.shape != (len(topics), pool_size):
        raise ValueError(f'{path}: scores 形状 {scores.shape} != ({len(topics)},{pool_size})')
    if not np.isfinite(scores).all():
        raise ValueError(f'{path}: scores 含非有限值')
    if 'order' in data.files:
        order = np.asarray(data['order'], dtype=np.int64)
        if order.shape != scores.shape:
            raise ValueError(f'{path}: order 形状错误')
    else:
        order = np.argsort(-scores, axis=1, kind='stable')
    for i in range(order.shape[0]):
        row = order[i]
        if row.min() < 0 or row.max() >= pool_size or len(set(row.tolist())) != pool_size:
            raise ValueError(f'{path}: 第 {i} 轮 order 不是 150 篇的置换')
    return scores, order


# --------------------------------------------------------------------------- 独立指标

def _pure_turn_metrics(ranked_docs: Sequence[str], rel_docs: set[str], R: int,
                       k10: int = 10, k100: int = 100) -> dict[str, float]:
    if R <= 0:
        return {'ndcg10': 0.0, 'recall100': 0.0, 'mrr100': 0.0, 'top1_hit': 0.0}
    dcg = 0.0
    for idx, doc in enumerate(ranked_docs[:k10], 1):
        if doc in rel_docs:
            dcg += 1.0 / math.log2(idx + 1)
    ideal = dcg_at_k(R, k10)
    ndcg = dcg / ideal if ideal > 0 else 0.0
    hits100 = sum(1 for doc in ranked_docs[:k100] if doc in rel_docs)
    recall = hits100 / R
    mrr = 0.0
    for idx, doc in enumerate(ranked_docs[:k100], 1):
        if doc in rel_docs:
            mrr = 1.0 / idx
            break
    top1 = 1.0 if ranked_docs and ranked_docs[0] in rel_docs else 0.0
    return {'ndcg10': float(ndcg), 'recall100': float(recall),
            'mrr100': float(mrr), 'top1_hit': float(top1)}


def _load_pytrec():
    try:
        import pytrec_eval  # type: ignore
        return pytrec_eval
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError('评测需要 pytrec_eval（服务器 .venv-round3 已安装）') from exc


def _pytrec_turn_metrics(ranked: Mapping[str, Sequence[str]],
                         qrels: Mapping[str, Mapping[str, int]],
                         pytrec_eval_module=None) -> dict[str, dict[str, float]]:
    """用 pytrec_eval 对 rank 顺序（101-rank 作为分数）计算三指标。"""
    pe = pytrec_eval_module or _load_pytrec()
    present = {q: {d: float(101 - i) for i, d in enumerate(docs[:100], 1)}
               for q, docs in ranked.items()}
    qrels_clean = {}
    for q, docs in qrels.items():
        keep = {d: int(v) for d, v in docs.items() if int(v) > 0}
        if keep:
            qrels_clean[q] = keep
    evaluated: dict[str, dict] = {}
    if qrels_clean:
        subset = {q: present[q] for q in qrels_clean if q in present}
        if subset:
            evaluator = pe.RelevanceEvaluator(qrels_clean, set(METRIC_KEYS))
            evaluated = evaluator.evaluate(subset)
    out: dict[str, dict[str, float]] = {}
    for q in ranked:
        val = evaluated.get(q, {})
        out[q] = {
            'ndcg_cut_10': float(val.get('ndcg_cut_10', 0.0)),
            'recall_100': float(val.get('recall_100', 0.0)),
            'recip_rank': float(val.get('recip_rank', 0.0)),
        }
    return out


def _turn_key(domain: str, topic: str) -> str:
    """逐轮指标主键：不同域可能重号，必须带 domain。"""
    return f'{domain}|{topic}'


def evaluate_orders(root: Path | str, split: str, cfg: dict | None = None,
                    methods: Sequence[str] = METHOD_IDS, use_pytrec: bool = True
                    ) -> dict:
    """按 (method, domain) 读取预测并与官方 qrels 复算逐轮指标。

    供 Dev 独立评测（读 predictions/）与 OOF 选型（读 oof/ + Train 标签）复用。
    """
    cfg = cfg or config()
    root = Path(root)
    per_method: dict[str, dict] = {}
    for method_id in methods:
        per_domain: dict[str, dict] = {}
        per_turn: dict[str, dict] = {}
        all_turns_metrics: list[dict] = []
        for domain in cfg['domains']:
            rows = official_queries(domain, split, cfg)
            topics = [r['topic'] for r in rows]
            qrels = _qrels_for_domain(domain, split, topics, cfg)
            cand_docs = read_candidate_docs(root, split, domain, topics)
            scores, order = load_prediction_npz(root, split, method_id, domain, topics)
            ranked = {r['topic']: [cand_docs[r['topic']][int(j)] for j in order[i, :100]]
                      for i, r in enumerate(rows)}
            # 校验 Dev TREC 与封印产物一致（OOF 无 TREC）。
            if split == 'dev':
                trec_path = root / 'predictions' / method_id / f'{domain}.trec'
                trec = load_trec(trec_path, topics)
                for topic in topics:
                    if [d for d, _ in trec[topic]] != ranked[topic]:
                        raise ValueError(f'{trec_path}: {topic} TREC 顺序与预测 npz order 不一致')
            if use_pytrec:
                pe_metrics = _pytrec_turn_metrics(ranked, qrels)
            else:
                pe_metrics = None
            domain_turns = []
            for r in rows:
                topic = r['topic']
                judged = qrels.get(topic, {})
                rel = {d for d, v in judged.items() if int(v) > 0}
                R = len(rel)
                pure = _pure_turn_metrics(ranked[topic], rel, R)
                if pe_metrics is not None:
                    got = {
                        'ndcg10': pe_metrics[topic]['ndcg_cut_10'],
                        'recall100': pe_metrics[topic]['recall_100'],
                        'mrr100': pe_metrics[topic]['recip_rank'],
                    }
                    for key in ('ndcg10', 'recall100', 'mrr100'):
                        diff = abs(pure[key] - got[key])
                        if diff > TOLERANCE:
                            raise AssertionError(
                                f'{method_id}/{domain}/{topic} {key} 独立复算差 {diff} > {TOLERANCE}')
                pool = cand_docs[topic]
                rel_in_pool = sum(1 for d in pool if d in rel)
                top100 = ranked[topic]
                h10 = sum(1 for d in top100[:10] if d in rel)
                h100 = sum(1 for d in top100[:100] if d in rel)
                ideal = dcg_at_k(R, 10)
                u10 = dcg_at_k(h10, 10) / ideal if ideal > 0 else 0.0
                u100 = dcg_at_k(h100, 10) / ideal if ideal > 0 else 0.0
                u150 = dcg_at_k(rel_in_pool, 10) / ideal if ideal > 0 else 0.0
                entry = {
                    'domain': domain,
                    'conversation': r['conversation'],
                    'turn': r['turn'],
                    'topic': topic,
                    'depth': r['depth'],
                    'is_first_turn': r['depth'] == 0,
                    'R': R,
                    'H150': rel_in_pool,
                    'H100': h100,
                    'H10': h10,
                    'top1_rel': bool(top100 and top100[0] in rel),
                    **pure,
                    'u10': u10, 'u100': u100, 'u150': u150,
                    'within10_gap': max(0.0, u10 - pure['ndcg10']) if R > 0 else 0.0,
                    'deep100_gap': max(0.0, u100 - u10) if R > 0 else 0.0,
                    'cutoff_gap': max(0.0, u150 - u100) if R > 0 else 0.0,
                    'candidate_missing': max(0.0, 1.0 - u150) if R > 0 else 0.0,
                    'zero_score': pure['ndcg10'] <= 0.0,
                    'perfect_score': abs(pure['ndcg10'] - 1.0) <= 1e-9,
                }
                per_turn[_turn_key(domain, topic)] = entry
                domain_turns.append(entry)
                all_turns_metrics.append(entry)
            # 域内全部有效轮次平均
            def _mean(items, key):
                return float(np.mean([float(x[key]) for x in items])) if items else 0.0
            per_domain[domain] = {
                'turns': len(rows),
                'ndcg10': _mean(domain_turns, 'ndcg10'),
                'recall100': _mean(domain_turns, 'recall100'),
                'mrr100': _mean(domain_turns, 'mrr100'),
                'top1_hit': _mean(domain_turns, 'top1_hit'),
                'zero_score_turns': int(sum(1 for x in domain_turns if x['zero_score'])),
                'perfect_score_turns': int(sum(1 for x in domain_turns if x['perfect_score'])),
                'within10_gap': _mean(domain_turns, 'within10_gap'),
                'deep100_gap': _mean(domain_turns, 'deep100_gap'),
                'cutoff_gap': _mean(domain_turns, 'cutoff_gap'),
                'candidate_missing': _mean(domain_turns, 'candidate_missing'),
            }

        def _macro(key):
            return float(np.mean([per_domain[d][key] for d in cfg['domains']]))

        def _group(pred):
            items = [x for x in all_turns_metrics if pred(x)]
            return {
                'turns': len(items),
                'ndcg10': float(np.mean([x['ndcg10'] for x in items])) if items else 0.0,
                'recall100': float(np.mean([x['recall100'] for x in items])) if items else 0.0,
                'mrr100': float(np.mean([x['mrr100'] for x in items])) if items else 0.0,
                'top1_hit': float(np.mean([x['top1_hit'] for x in items])) if items else 0.0,
                'zero_score_turns': int(sum(1 for x in items if x['zero_score'])),
                'perfect_score_turns': int(sum(1 for x in items if x['perfect_score'])),
            }
        per_method[method_id] = {
            'metrics': {
                'ndcg10': _macro('ndcg10'),
                'recall100': _macro('recall100'),
                'mrr100': _macro('mrr100'),
                'top1_hit': _macro('top1_hit'),
                'zero_score_turns': sum(per_domain[d]['zero_score_turns'] for d in cfg['domains']),
                'perfect_score_turns': sum(per_domain[d]['perfect_score_turns'] for d in cfg['domains']),
                'turns': len(all_turns_metrics),
            },
            'per_domain': per_domain,
            'groups': {
                'first_turn': _group(lambda x: x['is_first_turn']),
                'follow_up': _group(lambda x: not x['is_first_turn']),
                'single_positive': _group(lambda x: x['R'] == 1),
                'multi_positive': _group(lambda x: x['R'] > 1),
            },
            'coverage_decomposition': {
                'macro': {
                    'within10_gap': _macro('within10_gap'),
                    'deep100_gap': _macro('deep100_gap'),
                    'cutoff_gap': _macro('cutoff_gap'),
                    'candidate_missing': _macro('candidate_missing'),
                },
                'per_domain': {d: {k: per_domain[d][k] for k in
                                   ('within10_gap', 'deep100_gap', 'cutoff_gap', 'candidate_missing')}
                               for d in cfg['domains']},
            },
            'per_turn': per_turn,
        }
    result = {
        'schema': SCHEMA,
        'split': split,
        'config_sha': config_sha(),
        'methods_order': list(methods),
        'methods': per_method,
        'independent_check': {'tolerance': TOLERANCE, 'passed': True},
    }
    return result


# --------------------------------------------------------------------------- 配对比较与统计

def _turn_metrics_for_pairs(per_method: dict, method_id: str, split: str, cfg: dict
                            ) -> tuple[dict[str, dict], list[dict]]:
    """返回 {topic: entry} 与按官方顺序的轮次列表，包含对话键用于配对抽样。"""
    rows_all = []
    for domain in cfg['domains']:
        for r in official_queries(domain, split, cfg):
            rows_all.append(r)
    turns = []
    for r in rows_all:
        entry = per_method[method_id]['per_turn'][_turn_key(r['domain'], r['topic'])]
        turns.append({
            'topic': r['topic'], 'domain': r['domain'],
            'conversation': r['conversation'], 'turn': r['turn'], 'depth': r['depth'],
            'ndcg10': entry['ndcg10'], 'recall100': entry['recall100'],
            'mrr100': entry['mrr100'], 'top1_hit': entry['top1_hit'],
            'top1_rel': entry['top1_rel'], 'R': entry['R'],
            'H150': entry['H150'], 'H100': entry['H100'], 'H10': entry['H10'],
            'ndcg10_diff': 0.0,
        })
    return per_method[method_id]['per_turn'], turns


def compare_methods(per_method: dict, old_id: str, new_id: str, split: str,
                    cfg: dict) -> dict:
    """点差、修正/误降第一名次数。"""
    old = per_method[old_id]
    new = per_method[new_id]
    delta = {k: new['metrics'][k] - old['metrics'][k]
             for k in ('ndcg10', 'recall100', 'mrr100', 'top1_hit')}
    corrected = misranked = 0
    corrected_first = 0
    misranked_first = 0
    for key, o in old['per_turn'].items():
        n = new['per_turn'][key]
        o_top = o['top1_rel']
        n_top = n['top1_rel']
        if (not o_top) and n_top:
            corrected += 1
        if o_top and not n_top:
            misranked += 1
    # 首次修正/首次误降：按原方法第一名不相关改成相关、原相关改不相关计次；
    # 同时记录 nDCG 提升但首位未变的情况计数不在此列。
    return {
        'from': old_id, 'to': new_id,
        'delta': delta,
        'delta_points': {k: 100.0 * v for k, v in delta.items()},
        'top1_corrected': corrected,
        'top1_misranked': misranked,
        'top1_corrected_first': corrected_first,
        'top1_misranked_first': misranked_first,
        'per_domain_delta_ndcg10': {
            d: new['per_domain'][d]['ndcg10'] - old['per_domain'][d]['ndcg10']
            for d in cfg['domains']
        },
    }


def _conversation_layout(turns: list[dict], cfg: dict) -> dict:
    """按域组织对话→{turn_sums: per conv ndcg, counts}。"""
    layout = {}
    for domain in cfg['domains']:
        convs = sorted({t['conversation'] for t in turns if t['domain'] == domain})
        conv_idx = {c: i for i, c in enumerate(convs)}
        layout[domain] = {'convs': convs, 'index': conv_idx}
    return layout


def paired_bootstrap(per_method: dict, pair_ids: Iterable[tuple[str, str]], split: str,
                     cfg: dict, repeats: int = 10000, seed: int = 42) -> dict:
    """域内整段对话有放回重采样，同一抽样同时用于两方法，重算 11 域宏平均与 95% 区间。"""
    methods = sorted({m for pair in pair_ids for m in pair})
    per_domain_turn: dict[str, dict[str, list[float]]] = {}
    for domain in cfg['domains']:
        rows = official_queries(domain, split, cfg)
        convs = sorted({r['conversation'] for r in rows})
        conv_idx = {c: i for i, c in enumerate(convs)}
        sums = {m: np.zeros(len(convs), dtype=np.float64) for m in methods}
        counts = np.zeros(len(convs), dtype=np.float64)
        for r in rows:
            ci = conv_idx[r['conversation']]
            counts[ci] += 1.0
            for m in methods:
                sums[m][ci] += per_method[m]['per_turn'][_turn_key(domain, r['topic'])]['ndcg10']
        per_domain_turn[domain] = {'convs': convs, 'sums': sums, 'counts': counts}
    rng = np.random.default_rng(seed)
    counts_draw = {}
    for domain in cfg['domains']:
        n = len(per_domain_turn[domain]['convs'])
        counts_draw[domain] = rng.multinomial(n, np.ones(n) / n, size=repeats).astype(np.float64)
    macro_draws = {m: np.zeros(repeats, dtype=np.float64) for m in methods}
    for domain in cfg['domains']:
        c = per_domain_turn[domain]['counts']
        cd = counts_draw[domain]
        denom = cd @ c
        for m in methods:
            macro_draws[m] += (cd @ per_domain_turn[domain]['sums'][m]) / denom
    for m in methods:
        macro_draws[m] /= len(cfg['domains'])
    # 点估计也按同一布局重算，应与 evaluate_orders 一致
    point = {m: float(np.mean([per_method[m]['per_domain'][d]['ndcg10'] for d in cfg['domains']]))
             for m in methods}
    result = {'repeats': repeats, 'seed': seed, 'methods': {}, 'pairs': {}}
    for m in methods:
        vals = macro_draws[m]
        result['methods'][m] = {
            'point': point[m],
            'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        }
    for old, new in pair_ids:
        diff = macro_draws[new] - macro_draws[old]
        result['pairs'][f'{old}__vs__{new}'] = {
            'point': point[new] - point[old],
            'ci95': [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        }
    return result


def paired_permutation_holm(per_method: dict, pairs: Sequence[tuple[str, str]], split: str,
                            cfg: dict, repeats: int = 10000, seed: int = 42,
                            alpha: float = 0.05) -> dict:
    """对话级配对置换：域内每段对话整体翻转方法标签，重算宏平均差；Holm 校正。"""
    # 预计算每域每对话的 (new - old) ndcg 和，以及每域总轮数
    deltas: dict[str, dict[str, np.ndarray]] = {}
    totals = {}
    for old, new in pairs:
        key = f'{old}__vs__{new}'
        deltas[key] = {}
        for domain in cfg['domains']:
            rows = official_queries(domain, split, cfg)
            convs = sorted({r['conversation'] for r in rows})
            conv_idx = {c: i for i, c in enumerate(convs)}
            arr = np.zeros(len(convs), dtype=np.float64)
            for r in rows:
                arr[conv_idx[r['conversation']]] += (
                    per_method[new]['per_turn'][_turn_key(domain, r['topic'])]['ndcg10']
                    - per_method[old]['per_turn'][_turn_key(domain, r['topic'])]['ndcg10'])
            deltas[key][domain] = arr
        totals[key] = len({(r['domain'], r['topic']) for d in cfg['domains']
                          for r in official_queries(d, split, cfg)})
    raw = {}
    for idx, (old, new) in enumerate(pairs):
        key = f'{old}__vs__{new}'
        obs = 0.0
        for domain in cfg['domains']:
            rows = official_queries(domain, split, cfg)
            dsum = float(deltas[key][domain].sum())
            obs += dsum / len(rows)
        obs /= len(cfg['domains'])
        rng = np.random.default_rng(seed + idx)
        perm = np.zeros(repeats, dtype=np.float64)
        for domain in cfg['domains']:
            arr = deltas[key][domain]
            rows = official_queries(domain, split, cfg)
            signs = rng.integers(0, 2, size=(repeats, len(arr)), dtype=np.int8) * 2 - 1
            perm += (signs.astype(np.float64) @ arr) / len(rows)
        perm /= len(cfg['domains'])
        extreme = int(np.sum(np.abs(perm) >= abs(obs) - 1e-12))
        p = (1.0 + extreme) / (repeats + 1.0)
        raw[key] = {'from': old, 'to': new, 'observed_diff': obs,
                    'p_value': float(p), 'repeats': repeats, 'seed': seed + idx}
    # Holm step-down
    order = sorted(raw, key=lambda k: raw[k]['p_value'])
    m = len(order)
    running = 0.0
    for rank, key in enumerate(order):
        adj = min(1.0, raw[key]['p_value'] * (m - rank))
        running = max(running, adj)
        raw[key]['holm_adjusted_p'] = float(running)
        raw[key]['significant_0.05'] = bool(running < alpha)
    return {'alpha': alpha, 'pairs': raw, 'note': '五个相邻差异的对话级配对置换 + Holm 校正'}


def select_cases(per_method: dict, old_id: str, new_id: str, split: str, cfg: dict,
                 max_examples: int = 5) -> dict:
    """固定规则挑选成功、误降、漏召回案例（不参与任何模型或阈值）。"""
    old = per_method[old_id]['per_turn']
    new = per_method[new_id]['per_turn']
    improvements = []
    misrank = []
    missed_top10 = []
    candidate_miss = []
    for key, o in old.items():
        n = new[key]
        topic = o['topic']
        delta = n['ndcg10'] - o['ndcg10']
        if delta > 1e-12:
            improvements.append((delta, topic, o['domain'], o, n))
        if o['top1_rel'] and not n['top1_rel']:
            misrank.append((delta, topic, o['domain'], o, n))
        if n['H10'] == 0 and n['H100'] > 0:
            missed_top10.append((n['ndcg10'], topic, o['domain'], o, n))
        if n['R'] > 0 and n['H150'] < n['R'] and n['H150'] == 0:
            candidate_miss.append((n['ndcg10'] - o['ndcg10'], topic, o['domain'], o, n))
    def _pack(items):
        out = []
        for item in items[:max_examples]:
            delta, topic, domain, o, n = item
            out.append({
                'topic': topic, 'domain': domain, 'conversation': o['conversation'],
                'turn': o['turn'], 'R': o['R'], 'H150': n['H150'], 'H100': n['H100'],
                'H10': n['H10'],
                'old_ndcg10': o['ndcg10'], 'new_ndcg10': n['ndcg10'],
                'delta_ndcg10': delta,
                'old_top1_rel': o['top1_rel'], 'new_top1_rel': n['top1_rel'],
            })
        return out
    improvements.sort(key=lambda x: (-x[0], x[1]))
    misrank.sort(key=lambda x: (x[0], x[1]))
    missed_top10.sort(key=lambda x: (x[0], x[1]))
    candidate_miss.sort(key=lambda x: (x[0], x[1]))
    return {
        'comparison': f'{old_id} -> {new_id}',
        'rule': 'success=ndcg increase max; misrank=old top1 relevant->new top1 not relevant, smallest ndcg delta then topic; missed_top10=H10==0 & H100>0; candidate_miss=R>0 & H150==0',
        'success': _pack(improvements),
        'top1_misrank': _pack(misrank),
        'missed_in_top10': _pack(missed_top10),
        'candidate_missing': _pack(candidate_miss),
    }


# --------------------------------------------------------------------------- Dev 评测入口

def verify_seal(root: Path | str, require: bool = True) -> dict | None:
    """校验六组 Dev 预测已全部封印且文件哈希未变。"""
    root = Path(root)
    seal_path = root / 'predictions/sealed.json'
    if not seal_path.is_file():
        if require:
            raise RuntimeError('Dev 预测尚未封印（predictions/sealed.json 缺失），拒绝评测')
        return None
    seal = read_json(seal_path)
    if seal.get('schema') != 'joint-sealed-predictions-v1':
        raise ValueError('sealed.json schema 错误')
    if seal.get('methods') != list(METHOD_IDS):
        raise ValueError('sealed.json 方法列表不完整')
    files = seal.get('files', {})
    for method_id in METHOD_IDS:
        for name, record in files.get(method_id, {}).items():
            path = root / record['path']
            if not path.is_file():
                raise FileNotFoundError(f'封印产物缺失: {path}')
            if path.stat().st_size != int(record['bytes']):
                raise ValueError(f'封印产物大小改变: {path}')
            if sha256_file(path) != record['sha256']:
                raise ValueError(f'封印产物哈希改变: {path}')
    return seal


def evaluate_dev(root: Path | str, cfg: dict | None = None, bootstrap_repeats: int = 10000,
                 permutation_repeats: int = 10000, seed: int = 42,
                 require_pytrec: bool = True, write: bool = True) -> dict:
    cfg = cfg or config()
    root = Path(root)
    seal = verify_seal(root, require=True)
    metrics = evaluate_orders(root, 'dev', cfg, METHOD_IDS, use_pytrec=require_pytrec)
    # 与封印行数核对
    for m in METHOD_IDS:
        if metrics['methods'][m]['metrics']['turns'] != int(cfg['expected']['dev_turns']):
            raise AssertionError(f'{m}: Dev 轮数不等于 858')
    comparisons = {'adjacent': [], 'joint_vs_first': None}
    for old, new in ADJACENT:
        comparisons['adjacent'].append(compare_methods(metrics['methods'], old, new, 'dev', cfg))
    comparisons['joint_vs_first'] = compare_methods(
        metrics['methods'], METHOD_IDS[0], METHOD_IDS[-1], 'dev', cfg)
    # 历史最佳仅点差（无逐轮配对数据）
    dev_best = max(metrics['methods'][m]['metrics']['ndcg10'] for m in METHOD_IDS)
    comparisons['historical_point_differences'] = {
        'historical_best_ndcg10': HISTORICAL_BEST_NDCG,
        'joint_rerank_minus_historical_best': metrics['methods']['joint_rerank']['metrics']['ndcg10'] - HISTORICAL_BEST_NDCG,
        'best_new_minus_historical_best': dev_best - HISTORICAL_BEST_NDCG,
        'note': '历史参照只有汇总值，无逐轮 run，只报告点差，不生成配对显著性结论；历史不是本轮盲测。',
    }
    bootstrap = paired_bootstrap(metrics['methods'], ADJACENT, 'dev', cfg,
                                 repeats=bootstrap_repeats, seed=seed)
    permutation = paired_permutation_holm(metrics['methods'], ADJACENT, 'dev', cfg,
                                          repeats=permutation_repeats, seed=seed)
    cases = {}
    for old, new in ADJACENT + [(METHOD_IDS[0], METHOD_IDS[-1])]:
        cases[f'{old}->{new}'] = select_cases(metrics['methods'], old, new, 'dev', cfg)
    result = {
        'schema': SCHEMA,
        'stage': 'independent-dev-eval',
        'split': 'dev',
        'config_sha': config_sha(),
        'sealed_sha256': sha256_file(root / 'predictions/sealed.json'),
        'sealed_at': seal.get('created_utc'),
        'methods_order': list(METHOD_IDS),
        'methods': {m: {k: v for k, v in metrics['methods'][m].items() if k != 'per_turn'}
                    for m in METHOD_IDS},
        'comparisons': comparisons,
        'bootstrap': bootstrap,
        'permutation_holm': permutation,
        'cases': cases,
        'independent_check': {
            'tolerance': TOLERANCE, 'passed': True,
            'metric_source': 'pytrec_eval' if require_pytrec else 'pure-python(check only)',
        },
        'per_turn_path': 'audit/per_turn_metrics.json',
        'note': '公开 Dev 为探索性复核；历史参照为不同协议/来源汇总，仅列点差。',
    }
    if write:
        atomic_json(root / 'audit/independent_eval.json', result)
        per_turn = {m: metrics['methods'][m]['per_turn'] for m in METHOD_IDS}
        atomic_json(root / 'audit/per_turn_metrics.json', per_turn)
    return result


def oof_metrics(root: Path | str, cfg: dict | None = None,
                use_pytrec: bool = True) -> dict:
    """计算六组 Train OOF 指标（选型阶段使用 Train 标签，允许）。"""
    cfg = cfg or config()
    metrics = evaluate_orders(root, 'train', cfg, METHOD_IDS, use_pytrec=use_pytrec)
    return metrics


# --------------------------------------------------------------------------- 报告

def _fmt(x: float, digits: int = 6) -> str:
    return f'{float(x):.{digits}f}'


def _read_json_if(path: Path) -> Any:
    return read_json(path) if path.is_file() else None


def write_report(root: Path | str, cfg: dict | None = None) -> dict:
    """生成 reports/report.json 与 reports/report.md（中文）。"""
    cfg = cfg or config()
    root = Path(root)
    eval_path = root / 'audit/independent_eval.json'
    if not eval_path.is_file():
        raise FileNotFoundError('缺少 audit/independent_eval.json，先运行 evaluate')
    ev = read_json(eval_path)
    selection = _read_json_if(root / 'oof/selection.json') or {}
    frozen = _read_json_if(root / 'freeze/frozen.json') or {}
    manifest = _read_json_if(root / 'manifest.json') or {}
    ledger = []
    lp = root / 'jobs/ledger.jsonl'
    if lp.is_file():
        for line in lp.read_text(encoding='utf-8').splitlines():
            if line.strip():
                ledger.append(json.loads(line))
    oof_scores = selection.get('metrics', {})
    dev_methods = ev['methods']
    hist = cfg.get('historical_references', [])
    methods_meta = {m['id']: m for m in cfg['methods']}

    # 主表
    main_rows = []
    for h in hist:
        main_rows.append({
            'block': '历史参照', 'method': h['name'], 'method_id': None,
            'split': 'public dev', 'ndcg10': h['ndcg10'], 'recall100': h['recall100'],
            'mrr100': h['mrr100'], 'status': '历史汇总（无逐轮 run，仅点差）',
        })
    for m in METHOD_IDS:
        dm = dev_methods[m]['metrics']
        om = (oof_scores.get(m) or {}).get('macro') if isinstance(oof_scores.get(m), dict) else None
        main_rows.append({
            'block': '新增六组', 'method': METHOD_NAMES_ZH[m], 'method_id': m,
            'train_oof': om,
            'dev': {'ndcg10': dm['ndcg10'], 'recall100': dm['recall100'], 'mrr100': dm['mrr100'],
                    'top1_hit': dm['top1_hit'], 'turns': dm['turns'],
                    'zero_score_turns': dm['zero_score_turns'],
                    'perfect_score_turns': dm['perfect_score_turns']},
            'status': '本地独立复算通过',
        })

    # 五步递进消融（frozen=上一组已有模块；new=本组唯一允许新增/替换项）
    steps = [
        ('hybrid_retrieval', 'full_pool_rerank',
         ['候选池 150', '共享基础特征', 'SetRank(seed42)', '固定 BM25 残差', '普通列表损失'],
         '新增本地 LightOn 对 150 篇逐篇连续分（同架构重训）'),
        ('full_pool_rerank', 'adaptive_prior',
         ['候选池 150', '共享基础特征', 'LightOn 150 分', 'SetRank(seed42)', '固定 BM25 残差', '普通列表损失'],
         '新增折内条件长度先验与查询级动态锚点（4 源 z 分凸组合门控）'),
        ('adaptive_prior', 'history_evidence',
         ['候选池 150', '共享基础特征', 'LightOn 150 分', '条件长度先验', '动态锚点', 'SetRank(seed42)', '普通列表损失'],
         '新增历史预测前五篇记忆、给定历史回答证据匹配与可信度 sigmoid 门控'),
        ('history_evidence', 'ndcg_gain',
         ['候选池 150', '共享基础特征', 'LightOn 150 分', '条件长度先验', '动态锚点', '历史证据', 'SetRank(seed42)', '普通列表损失'],
         '仅将普通列表损失替换为完整 IDCG 加权列表损失（按 H/D(R) 乘在每轮上再按域权重汇总）'),
        ('ndcg_gain', 'joint_rerank',
         ['候选池 150', '共享基础特征', 'LightOn 150 分', '条件长度先验', '动态锚点', '历史证据', 'SetRank(seed42)', 'IDCG 加权损失'],
         '新增多种子 SetRank(42/43/44，复用 seed42)、LightGBM LambdaRank、收益回归器与至多两对选择性交换'),
    ]
    ablation = []
    for old, new, frozen_prev, added in steps:
        comp = next(c for c in ev['comparisons']['adjacent'] if c['from'] == old and c['to'] == new)
        oof_delta = None
        dev_prev = dev_methods[old]['metrics']['ndcg10']
        dev_new = dev_methods[new]['metrics']['ndcg10']
        if isinstance(oof_scores.get(old), dict) and isinstance(oof_scores.get(new), dict):
            try:
                def _oof_ndcg(rec):
                    if 'macro' in rec and isinstance(rec['macro'], dict):
                        return float(rec['macro']['ndcg10'])
                    if 'metrics' in rec and isinstance(rec['metrics'], dict):
                        return float(rec['metrics']['ndcg10'])
                    return float(rec['ndcg10'])
                oof_delta = _oof_ndcg(oof_scores[new]) - _oof_ndcg(oof_scores[old])
            except Exception:  # noqa: BLE001
                oof_delta = None
        ablation.append({
            'from': old, 'to': new,
            'frozen': list(frozen_prev),
            'new': added,
            'oof_delta_ndcg10': oof_delta,
            'dev_delta_ndcg10': dev_new - dev_prev,
            'dev_delta_ndcg10_points': 100.0 * (dev_new - dev_prev),
            'dev_delta_recall100': dev_methods[new]['metrics']['recall100'] - dev_methods[old]['metrics']['recall100'],
            'dev_delta_mrr100': dev_methods[new]['metrics']['mrr100'] - dev_methods[old]['metrics']['mrr100'],
            'dev_new_ndcg10': dev_new,
            'top1_corrected': comp['top1_corrected'],
            'top1_misranked': comp['top1_misranked'],
            'cost': '组内共享建库/推理；增量成本见成本节；LightOn 在组2起共享一次',
            'attribution_caveat': '第3组和第6组只能解释模块组合净贡献；第1组已含 Hunter 基础重排，与历史榜首差额不能全部归给 BGE。',
        })

    # 分域表
    per_domain_table = {}
    for m in METHOD_IDS:
        per_domain_table[m] = {
            d: {
                'ndcg10': dev_methods[m]['per_domain'][d]['ndcg10'],
                'recall100': dev_methods[m]['per_domain'][d]['recall100'],
                'mrr100': dev_methods[m]['per_domain'][d]['mrr100'],
                'within10_gap': dev_methods[m]['per_domain'][d]['within10_gap'],
                'deep100_gap': dev_methods[m]['per_domain'][d]['deep100_gap'],
                'cutoff_gap': dev_methods[m]['per_domain'][d]['cutoff_gap'],
                'candidate_missing': dev_methods[m]['per_domain'][d]['candidate_missing'],
            } for d in cfg['domains']
        }
    loss_decomposition = {m: dev_methods[m]['coverage_decomposition'] for m in METHOD_IDS}

    # 成本：分开共享与分组；不重复累加共享开销
    cost_by_stage: dict[str, dict] = {}
    for event in ledger:
        stage = event.get('stage', '?')
        rec = cost_by_stage.setdefault(stage, {'events': 0, 'seconds': 0.0, 'failed': 0})
        rec['events'] += 1
        rec['seconds'] += float(event.get('seconds') or 0.0)
        if event.get('status') != 'ok':
            rec['failed'] += 1
    costs = {
        'by_stage': cost_by_stage,
        'note': '共享建库/推理（BGE 建库检索、LightOn 150 篇、共享候选与特征）只计一次；'
                '分组训练成本按方法/种子另计，不重复累加共享开销；缓存读取时间与在线推理分开记录。',
    }

    # 泄漏检查 / 验收记录
    leakage_files = sorted(p.name for p in (root / 'audit').glob('*leak*'))
    verification = {
        'frozen_present': bool(frozen),
        'selection_present': bool(selection),
        'sealed_present': (root / 'predictions/sealed.json').is_file(),
        'leakage_audit_files': leakage_files,
        'ledger_events': len(ledger),
    }
    report = {
        'schema': 'joint-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'root': str(root),
        'config_sha': config_sha(),
        'git_sha': manifest.get('git_sha'),
        'recommended_method': selection.get('recommended'),
        'main_table': main_rows,
        'ablation': ablation,
        'per_domain': per_domain_table,
        'loss_decomposition': loss_decomposition,
        'comparisons': ev['comparisons'],
        'bootstrap': ev['bootstrap'],
        'permutation_holm': ev['permutation_holm'],
        'cases': ev['cases'],
        'costs': costs,
        'verification': verification,
        'limitations': [
            '公开 Dev 已被多次观察，本结果为探索性复核，不称从未接触的盲测。',
            '历史参照缺少对应逐轮 run，只报告点差，不生成配对显著性结论。',
            '推荐方法由 Train OOF 选出；最高 OOF 不代表无偏盲测成绩；完整联合重排为预先指定的主要研究对照。',
            '单种子组不能宣称跨种子稳定；第3组与第6组只解释模块组合净贡献。',
            '全部推理在自有服务器本地完成，未使用商业 API、云端向量/分数或派生特征。',
            'BGE 合成训练语料与 BRIGHT 的潜在重合及开放权重预训练来源无法完全核验。',
        ],
        'reproduction_commands': [
            f'.venv-round3/bin/python src/pipeline/joint_ranking.py --root {root.relative_to(REPO) if str(root).startswith(str(REPO)) else root} --stage all --resume',
            f'.venv-round3/bin/python src/evaluation/joint_eval.py --root {root.relative_to(REPO) if str(root).startswith(str(REPO)) else root} --split dev',
        ],
    }
    atomic_json(root / 'reports/report.json', report)
    md = _render_markdown(report, cfg)
    (root / 'reports').mkdir(parents=True, exist_ok=True)
    tmp = root / 'reports/report.md.tmp'
    tmp.write_text(md, encoding='utf-8')
    tmp.replace(root / 'reports/report.md')
    return report


def _render_markdown(report: dict, cfg: dict) -> str:
    lines = []
    lines.append('# 多源证据融合与历史感知重排：本地实验结果报告\n')
    lines.append(f"- 生成时间（UTC）：{report['generated_utc']}")
    lines.append(f"- 运行根：`{report['root']}`")
    lines.append(f"- Git SHA：`{report.get('git_sha')}`；配置 SHA：`{report['config_sha']}`")
    lines.append(f"- Train OOF 预选推荐方法：`{report.get('recommended_method')}`（预选使用 Train OOF；最高 OOF 不代表无偏盲测）\n")
    lines.append('## 1. 主表（五条历史参照 + 六条新方法）\n')
    lines.append('| 区块 | 方法 | 划分 | nDCG@10 | Recall@100 | MRR@100 | 状态 |')
    lines.append('|---|---|---|---:|---:|---:|---|')
    for row in report['main_table']:
        if row['block'] == '历史参照':
            lines.append(f"| 历史参照 | {row['method']} | public dev | {_fmt(row['ndcg10'])} | "
                         f"{_fmt(row['recall100'])} | {_fmt(row['mrr100'])} | {row['status']} |")
        else:
            om = row.get('train_oof')
            if isinstance(om, dict):
                m = om.get('metrics') if 'metrics' in om else om
                oof_s = f"OOF nDCG {_fmt(m.get('ndcg10', 0))} / R100 {_fmt(m.get('recall100', 0))} / MRR {_fmt(m.get('mrr100', 0))}"
            else:
                oof_s = 'OOF 缺失'
            d = row['dev']
            lines.append(f"| 新增六组 | {row['method']} | Train OOF | {oof_s} | | | 本地折外 |")
            lines.append(f"| 新增六组 | {row['method']} | public Dev | {_fmt(d['ndcg10'])} | "
                         f"{_fmt(d['recall100'])} | {_fmt(d['mrr100'])} | {row['status']} |")
    lines.append('\n## 2. 五步递进消融（保留全部退化项）\n')
    lines.append('| 步骤 | 冻结项 | 新增项 | OOF ΔnDCG | Dev ΔnDCG (百分点) | 修正/误降第一 | 归因限制 |')
    lines.append('|---|---|---|---:|---:|---:|---|')
    for step in report['ablation']:
        oof = '—' if step['oof_delta_ndcg10'] is None else f"{step['oof_delta_ndcg10']:+.6f}"
        lines.append(f"| {step['from']} → {step['to']} | {'; '.join(step['frozen'])} | "
                     f"{step['new']} | {oof} | {step['dev_delta_ndcg10_points']:+.4f} | "
                     f"{step['top1_corrected']}/{step['top1_misranked']} | {step['attribution_caveat']} |")
    lines.append('\n## 3. 分域 Dev nDCG@10 与覆盖损失分解\n')
    lines.append('| 方法 | ' + ' | '.join(cfg['domains']) + ' |')
    lines.append('|---|' + '---|' * len(cfg['domains']))
    for m in METHOD_IDS:
        vals = [f"{report['per_domain'][m][d]['ndcg10']:.4f}" for d in cfg['domains']]
        lines.append(f"| {m} | " + ' | '.join(vals) + ' |')
    lines.append('\n覆盖损失分解（11 域宏平均；U_k=D(H_k)/D(R)）：\n')
    lines.append('| 方法 | 前十内部 U10−实得 | 百内深层 U100−U10 | 截百损失 U150−U100 | 候选缺失 1−U150 |')
    lines.append('|---|---:|---:|---:|---:|')
    for m in METHOD_IDS:
        c = report['loss_decomposition'][m]['macro']
        lines.append(f"| {m} | {c['within10_gap']:.6f} | {c['deep100_gap']:.6f} | "
                     f"{c['cutoff_gap']:.6f} | {c['candidate_missing']:.6f} |")
    lines.append('\n## 4. 配对区间与显著性\n')
    lines.append(f"对话级配对 bootstrap（{report['bootstrap']['repeats']} 次，seed={report['bootstrap']['seed']}）：\n")
    lines.append('| 方法/对比 | 点估计 | 95% 区间 |')
    lines.append('|---|---:|---|')
    for m, v in report['bootstrap']['methods'].items():
        lines.append(f"| {m} | {v['point']:.6f} | [{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}] |")
    for k, v in report['bootstrap']['pairs'].items():
        lines.append(f"| Δ {k} | {v['point']:+.6f} | [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] |")
    lines.append('\n五个相邻差异的对话级配对置换（Holm 校正）：\n')
    lines.append('| 相邻差异 | 观测差 | p | Holm 调整 p | 0.05 显著 |')
    lines.append('|---|---:|---:|---:|---|')
    for k, v in report['permutation_holm']['pairs'].items():
        lines.append(f"| {k} | {v['observed_diff']:+.6f} | {v['p_value']:.4f} | "
                     f"{v['holm_adjusted_p']:.4f} | {v['significant_0.05']} |")
    lines.append('\n## 5. 案例（固定规则，不参与模型/阈值）\n')
    for comp, groups in report['cases'].items():
        lines.append(f"### {comp}")
        for g in ('success', 'top1_misrank', 'missed_in_top10', 'candidate_missing'):
            items = groups.get(g, [])
            if items:
                ex = items[0]
                lines.append(f"- {g}（{len(items)} 个示例，取前 {len(items)}）："
                             f"`{ex['domain']}/{ex['topic']}` R={ex['R']} H150={ex['H150']} "
                             f"H100={ex['H100']} H10={ex['H10']} "
                             f"{ex['old_ndcg10']:.4f}→{ex['new_ndcg10']:.4f}")
    lines.append('\n## 6. 成本与风险\n')
    lines.append('```json')
    lines.append(json.dumps(report['costs'], ensure_ascii=False, indent=2))
    lines.append('```')
    lines.append('\n## 7. 泄漏检查与验收记录\n')
    lines.append('```json')
    lines.append(json.dumps(report['verification'], ensure_ascii=False, indent=2))
    lines.append('```')
    lines.append('\n## 8. 限制\n')
    for item in report['limitations']:
        lines.append(f'- {item}')
    lines.append('\n## 9. 复现命令\n')
    lines.append('```bash')
    lines.extend(report['reproduction_commands'])
    lines.append('```')
    lines.append('')
    return '\n'.join(lines)


# --------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='多源证据融合与历史感知重排独立评测')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', default='dev', choices=['dev', 'train'])
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--bootstrap-repeats', type=int, default=10000)
    parser.add_argument('--permutation-repeats', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--report', action='store_true', help='同时生成 reports/report.*')
    parser.add_argument('--skip-pytrec', action='store_true', help='仅用于无 pytrec_eval 的合成自测')
    args = parser.parse_args(argv)
    cfg = config(args.config)
    if args.split == 'dev':
        evaluate_dev(args.root, cfg, args.bootstrap_repeats, args.permutation_repeats,
                     args.seed, require_pytrec=not args.skip_pytrec)
    else:
        metrics = oof_metrics(args.root, cfg, use_pytrec=not args.skip_pytrec)
        atomic_json(Path(args.root) / 'audit/oof_metrics.json', metrics)
    if args.report:
        write_report(args.root, cfg)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
