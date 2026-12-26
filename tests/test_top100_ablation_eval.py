"""合成数据测试：RETECO 2a 最佳方案消融独立 Train OOF 评测核心。

运行（仓库根目录）：
    uv run --offline --with pytest python -m pytest tests/test_top100_ablation_eval.py -q

全部使用临时目录、合成预测/TREC/qrels 与合成本地 benchmark 文件，不访问服务器、不联网。
不读取或构造 Dev 预测/qrels；旧来源重放测试使用本机旧模块与最小合成旧目录。
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as J  # noqa: E402
from evaluation import top100_ablation as A  # noqa: E402
from evaluation import top100_eval as OLD_E  # noqa: E402


# --------------------------------------------------------------------------- 合成主环境

DOMAINS = ['bio', 'chem']
CONV_SPECS = [('c0', 3), ('c1', 2), ('c2', 2), ('c3', 2), ('c4', 1)]
# 每域 10 轮、5 对话；两域共 20 轮、10 对话；同名 topic 跨域重复
ROW_IDS = [
    'A111', 'A000', 'A101', 'A110', 'A011', 'N-random', 'M-block',
    'H-delta-none', 'H-delta-last', 'K-lock10', 'K-mask10', 'A100',
]
ROTATION = {
    'A101': 1, 'A110': 2, 'A011': 3, 'N-random': 4, 'M-block': 5,
    'H-delta-none': 6, 'H-delta-last': 7, 'A100': 8, 'K-mask10': 1,
}


def _doc(domain: str, idx: int) -> str:
    if idx is None:
        return f'{domain}_outside'
    return f'{domain}_d{int(idx):03d}'


def _official_topics(domain: str) -> list[str]:
    out = []
    for conv, n_turns in CONV_SPECS:
        for t in range(1, n_turns + 1):
            out.append(f'{conv}_turn_{t}')
    return out


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def _write_benchmark(data_root: Path, domain: str) -> None:
    conversations = []
    for conv, n_turns in CONV_SPECS:
        turns = []
        for t in range(1, n_turns + 1):
            turns.append({
                'turn_id': t,
                'query': f'{domain} {conv} query {t}',
                'conversation_history': '' if t == 1 else f'previous answer {domain} {conv} {t - 1}',
            })
        conversations.append({'id': conv, 'turns': turns})
    _write_json(data_root / domain / 'benchmark_train.json', conversations)


def _write_documents(data_root: Path, domain: str) -> None:
    path = data_root / domain / 'documents.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({'doc_id': _doc(domain, i), 'content': f'text {domain} {i}'},
                        ensure_ascii=False) for i in range(150)]
    lines.append(json.dumps({'doc_id': _doc(domain, None), 'content': 'outside corpus doc'},
                            ensure_ascii=False))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _positives(domain: str, topic: str) -> list[str]:
    conv, turn_s = topic.split('_turn_')
    t = int(turn_s)
    base = {
        ('c0', 1): [5], ('c0', 2): [2], ('c0', 3): [8],
        ('c1', 1): [7, 25], ('c1', 2): [20],
        ('c2', 1): [] if domain == 'bio' else [120], ('c2', 2): [0],
        ('c3', 1): [12], ('c3', 2): [15, 60],
        ('c4', 1): [90],
    }.get((conv, t), [])
    docs = [_doc(domain, i) for i in base]
    if (conv, t) == ('c1', 1):
        docs.append(_doc(domain, 120))  # 候选池内、基线前百外正例
    if (conv, t) == ('c3', 2):
        docs.append(_doc(domain, None))  # 语料内、150 候选池外正例
    return docs


def _write_qrels(data_root: Path, domain: str) -> None:
    lines = []
    for topic in _official_topics(domain):
        for doc in _positives(domain, topic):
            lines.append(f'{topic} 0 {doc} 1')
    (data_root / domain / 'qrels_train.txt').write_text('\n'.join(lines) + ('\n' if lines else ''),
                                                        encoding='utf-8')


def _write_candidates(root: Path, domain: str) -> None:
    path = root / 'shared' / 'train' / domain / 'candidates.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    topics = _official_topics(domain)
    rng = np.random.default_rng(123)
    topic_order = rng.permutation(len(topics))
    for ti in topic_order.tolist():
        topic = topics[int(ti)]
        conv, turn_s = topic.split('_turn_')
        rank_order = rng.permutation(150)
        for rank_pos in rank_order.tolist():
            rows.append(json.dumps({
                'topic': topic, 'merged_rank': rank_pos + 1, 'doc_id': _doc(domain, rank_pos),
                'split': 'train', 'domain': domain, 'conversation': conv,
                'turn': int(turn_s),
            }, ensure_ascii=False))
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')


def _make_cfg(tmp_path: Path, with_anchors: bool = False) -> dict:
    cfg = {
        'schema': 'top100-ablation-config-v1',
        'name': '合成消融评测测试',
        'data_root': str(tmp_path / 'data'),
        'domains': list(DOMAINS),
        'candidate': {'pool_size': 150},
        'folds': {'n': 5, 'seed': 42, 'group_key': ['domain', 'conversation']},
        'design': {
            'split': 'train_oof', 'domains': len(DOMAINS), 'conversations': 10,
            'turns': 20, 'folds': [0, 1, 2, 3, 4], 'pool_size': 150, 'depth': 100,
        },
        'ablation': {
            'folds': [0, 1, 2, 3, 4], 'turns': 20, 'conversations': 10,
            'domains_count': len(DOMAINS), 'anchor_tolerance': 1e-6,
            'reference_anchors': {
                rid: {'ndcg10': 0.0, 'mrr100': 0.0, 'hit1': 0.0, 'recall100': 0.0,
                      'reference_type': 'synthetic'}
                for rid in ('A111', 'A000', 'A101', 'A110', 'A011')
            } if with_anchors else None,
        },
        'defaults': {'views': ['U', 'C', 'A', 'Q'], 'clipT': 2, 'clipE': 2},
        'ranking': [
            {'id': 'A111', 'pool': 'fixed100', 'priority': 'P0'},
            {'id': 'A000', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'A000'},
            {'id': 'A101', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'A101'},
            {'id': 'A110', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'A110'},
            {'id': 'A011', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'A011'},
            {'id': 'N-random', 'pool': 'fixed100', 'priority': 'P1',
             'effect_left': 'A111', 'effect_right': 'N-random'},
            {'id': 'M-block', 'pool': 'fixed100', 'priority': 'P1',
             'effect_left': 'A111', 'effect_right': 'M-block'},
            {'id': 'H-delta-none', 'pool': 'fixed100', 'priority': 'P1',
             'effect_left': 'A111', 'effect_right': 'H-delta-none'},
            {'id': 'H-delta-last', 'pool': 'fixed100', 'priority': 'P1',
             'effect_left': 'A111', 'effect_right': 'H-delta-last'},
            {'id': 'K-lock10', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'K-lock10'},
            {'id': 'K-mask10', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A111', 'effect_right': 'K-mask10'},
            {'id': 'A100', 'pool': 'fixed100', 'priority': 'P0',
             'effect_left': 'A100', 'effect_right': 'A000'},
        ],
        'statistics': {
            'metric': 'domain_macro_ndcg10',
            'family_members_by_row': {
                'legacy_removals': ['A101', 'A110', 'A011'],
                'planned_mechanisms': ['N-random', 'M-block', 'H-delta-none', 'H-delta-last'],
                'exploratory': ['A000', 'K-lock10', 'K-mask10', 'A100'],
            },
        },
    }
    if not with_anchors:
        cfg['ablation'].pop('reference_anchors', None)
    cfg_path = tmp_path / 'top100_ablation.json'
    _write_json(cfg_path, cfg)
    cfg['_config_path'] = str(cfg_path)
    return cfg


def _a111_order(topic: str) -> list[int]:
    conv, turn_s = topic.split('_turn_')
    t = int(turn_s)
    order = list(range(100))

    def move(pos: int, to_index: int) -> None:
        order.remove(pos)
        order.insert(max(0, min(99, int(to_index))), pos)

    if (conv, t) == ('c0', 1):
        move(5, 0)
    elif (conv, t) == ('c0', 2):
        move(2, 30)
    elif (conv, t) == ('c0', 3):
        move(8, 35)
    elif (conv, t) == ('c1', 1):
        move(25, 0)
        move(7, 0)
    elif (conv, t) == ('c1', 2):
        move(20, 0)
    elif (conv, t) == ('c2', 1):
        # bio 无正例、chem 唯一正例在候选池第 121 篇（基线前百之外）：保持原序
        pass
    elif (conv, t) == ('c2', 2):
        move(0, 20)
    elif (conv, t) == ('c3', 1):
        move(12, 0)
    elif (conv, t) == ('c3', 2):
        move(60, 0)
        move(15, 0)
    elif (conv, t) == ('c4', 1):
        move(90, 50)
    return order


def _row_orders(row_id: str, domain: str) -> tuple[list[list[int]], int]:
    topics = _official_topics(domain)
    n = len(topics)
    if row_id == 'A000':
        orders = [list(range(100)) for _ in topics]
        return orders, 100
    if row_id == 'A111':
        return [_a111_order(t) for t in topics], 100
    if row_id == 'K-lock10':
        orders = [[9, 8, 7, 6, 5, 4, 3, 2, 1, 0] + list(range(10, 100)) for _ in topics]
        return orders, 10
    shift = ROTATION[row_id]
    return [np.roll(np.arange(100), shift).tolist() for _ in topics], 100


def _write_oof_row(root: Path, cfg: dict, row_id: str, domain: str, orders: list[list[int]],
                   movable: int, *, write_meta: bool = True) -> Path:
    rows = J.queries(domain, 'train', cfg)
    topics = [str(r['topic']) for r in rows]
    n = len(rows)
    base_index = np.tile(np.arange(100, dtype=np.int64), (n, 1))
    cand_docs = [_doc(domain, i) for i in range(150)]
    doc_ids = np.asarray([[cand_docs[i] for i in base_index[j].tolist()] for j in range(n)], dtype='U')
    base_score = np.tile((150.0 - np.arange(100, dtype=np.float32)), (n, 1))
    order_local = np.asarray(orders, dtype=np.int64)
    if order_local.shape != (n, 100):
        raise AssertionError('测试 order 形状错误')
    final_score = np.zeros((n, 100), dtype=np.float64)
    if movable == 100:
        for i in range(n):
            final_score[i, order_local[i]] = 100.0 - np.arange(100, dtype=np.float64)
    else:
        k = int(movable)
        for i in range(n):
            # 仅前 k 个基线位置参与 J 排序；测试固定为逆序，尾部原序
            assert order_local[i, :k].tolist() == list(range(k - 1, -1, -1))
            assert order_local[i, k:].tolist() == list(range(k, 100))
            final_score[i, :k] = np.arange(k, dtype=np.float64)
            final_score[i, k:] = 0.0
    order_pool = np.take_along_axis(base_index, order_local, axis=1)
    fold_map = J.fold_assignment(J.load_folds(root), domain)
    fold = np.asarray([fold_map[str(r['conversation'])] for r in rows], dtype=np.int64)
    depth = np.asarray([int(r.get('depth', 0)) for r in rows], dtype=np.int64)
    conversation = np.asarray([str(r['conversation']) for r in rows], dtype='U')
    turn = np.asarray([int(r['turn']) for r in rows], dtype=np.int64)
    out_dir = root / 'oof' / row_id
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{domain}.npz'
    np.savez(
        npz_path,
        topics=np.asarray(topics, dtype='U'),
        conversation=conversation,
        turn=turn,
        fold=fold,
        base_index=base_index,
        doc_ids=doc_ids.astype('U'),
        base_score=base_score.astype(np.float32),
        final_score=final_score.astype(np.float64),
        order_local=order_local,
        order_pool=order_pool,
        movable_depth=np.int64(movable),
        base_order_local=np.tile(np.arange(100, dtype=np.int64), (n, 1)),
    )
    trec_lines = []
    for i, topic in enumerate(topics):
        final_docs = [str(doc_ids[i, int(k)]) for k in order_local[i].tolist()]
        for rank, doc in enumerate(final_docs, 1):
            trec_lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {row_id}')
    (out_dir / f'{domain}.trec').write_text('\n'.join(trec_lines) + '\n', encoding='utf-8')
    if write_meta:
        _write_json(out_dir / f'{domain}.meta.json', {
            'schema': 'top100-oof-domain-v1', 'split': 'train', 'domain': domain,
            'method_id': row_id, 'row_id': row_id, 'turns': n, 'pool_size': 150,
            'top100_records': n * 100, 'pool': 'fixed100',
        })
    return npz_path


def build_env(tmp_path: Path, rows: list[str] | None = None) -> SimpleNamespace:
    tmp_path = Path(tmp_path)
    data_root = tmp_path / 'data'
    root = tmp_path / 'run'
    root.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        _write_benchmark(data_root, domain)
        _write_documents(data_root, domain)
        _write_qrels(data_root, domain)
        _write_candidates(root, domain)
    cfg = _make_cfg(tmp_path)
    folds = J.build_folds(cfg)
    J.save_folds(root, folds)
    for domain in DOMAINS:
        for row_id in (rows if rows is not None else ROW_IDS):
            orders, movable = _row_orders(row_id, domain)
            _write_oof_row(root, cfg, row_id, domain, orders, movable)
    return SimpleNamespace(tmp_path=tmp_path, data_root=data_root, root=root,
                           cfg=cfg, cfg_path=Path(cfg['_config_path']), folds=folds)


def _write_seal(root: Path, cfg: dict, batch: str, methods: list[str],
                git_sha: str = 'deadbeef' * 5) -> Path:
    domains = A._cfg_domains(cfg)
    files = {}
    total_turns = 0
    by_method = {}
    turns_per_method = None
    for m in methods:
        files[m] = {}
        m_turns = 0
        for d in domains:
            turns = len(J.queries(d, 'train', cfg))
            m_turns += turns
            for ext in ('npz', 'trec'):
                name = f'{d}.{ext}'
                p = root / 'oof' / m / name
                rel = f'oof/{m}/{name}'
                files[m][name] = {
                    'path': rel, 'bytes': p.stat().st_size, 'sha256': J.sha256_file(p),
                }
        if turns_per_method is None:
            turns_per_method = m_turns
        by_method[m] = {'turns': m_turns, 'trec_records': m_turns * 100}
        total_turns += m_turns
    assert turns_per_method is not None
    seal = {
        'schema': A.SEAL_SCHEMA,
        'batch': batch,
        'created_utc': '2026-12-25T00:00:00Z',
        'git_sha': git_sha,
        'config_raw_sha256': A.TA.config_raw_sha(cfg=dict(cfg)),
        'config_canonical_sha256': A.TA.config_canonical_sha(dict(cfg)),
        'methods': methods,
        'files': files,
        'counts': {
            'methods': len(methods),
            'turns': total_turns,
            'turns_per_method': turns_per_method,
            'trec_records': total_turns * 100,
            'trec_records_per_method': turns_per_method * 100,
            'by_method': by_method,
            'total_trec_records': total_turns * 100,
        },
    }
    path = root / 'seals' / f'{batch}.json'
    A.atomic_json(path, seal)
    return path

# --------------------------------------------------------------------------- 测试

def _per_method_for_old_bootstrap(root: Path, row_id: str) -> dict:
    pt = A._load_per_turn_audit(root, row_id)
    per_turn = {}
    for i in range(len(pt['topics'])):
        topic = str(pt['topics'][i])
        dom = str(pt['domain'][i])
        per_turn[f'{dom}|{topic}'] = {
            'domain': dom, 'topic': topic,
            'conversation': str(pt['conversation'][i]),
            'turn': int(pt['turn'][i]), 'fold': int(pt['fold'][i]),
            'ndcg10': float(pt['ndcg10'][i]),
            'mrr100': float(pt['mrr100'][i]),
            'top1_hit': float(pt['top1_hit'][i]),
            'recall100': float(pt['recall100'][i]),
        }
    return {'per_turn': per_turn}


def test_pure_metrics_upper_bound_ties_and_k_lock(tmp_path):
    # 纯 Python 手算：相关文档在第 1、3 名，R=3
    ranked = ['d0', 'x', 'd2'] + [f'z{i}' for i in range(97)]
    rel = {'d0', 'd2', 'outside'}
    got = A._pure_turn_metrics(ranked, rel, 3)
    expected_ndcg = (1.0 + 1.0 / math.log2(4)) / (
        1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4))
    assert abs(got['ndcg10'] - expected_ndcg) < 1e-15
    assert abs(got['mrr100'] - 1.0) < 1e-15
    assert abs(got['recall100'] - (2.0 / 3.0)) < 1e-15
    assert got['top1_hit'] == 1.0 and got['H10'] == 2 and got['H100'] == 2
    # R=0 退化轮全部记零
    zero = A._pure_turn_metrics(ranked, set(), 0)
    assert zero['ndcg10'] == zero['mrr100'] == zero['top1_hit'] == zero['recall100'] == 0.0
    assert zero['H10'] == zero['H100'] == 0

    env = build_env(tmp_path, rows=['A000', 'A111', 'K-lock10', 'K-mask10'])
    sum0, pt0, tw0 = A.evaluate_row(env.root, env.cfg, 'A000', use_pytrec=False)
    sum1, pt1, tw1 = A.evaluate_row(env.root, env.cfg, 'A111', use_pytrec=False)
    assert sum0['turns'] == 20 and sum0['conversations'] == 10
    assert 0.0 < sum0['metrics']['hit1'] < 1.0
    assert abs(sum0['metrics']['hit1'] - sum0['metrics']['top1_hit']) < 1e-15
    assert sum0['metrics']['hit1'] == pytest.approx(float(pt0['top1_hit'].mean()))
    assert sum0['fixed_pool_check']['passed'] is True
    assert sum1['fixed_pool_check']['passed'] is True
    # 跨域同名 topic 不应被误判为重复
    assert len(set(pt0['topics'].tolist())) < len(pt0['topics'])
    assert len({(str(d), str(t)) for d, t in zip(pt0['domain'], pt0['topics'])}) == 20
    # 上限恒等式与 R=0
    assert np.any(pt0['R'] == 0)
    for pt in (pt0, pt1):
        for i in range(len(pt['topics'])):
            R = int(pt['R'][i])
            if R == 0:
                assert pt['ndcg10'][i] == pt['u10'][i] == pt['u100'][i] == pt['u150'][i] == 0.0
                assert pt['candidate_missing'][i] == 0.0
            else:
                assert -1e-12 <= pt['ndcg10'][i] <= pt['u10'][i] + 1e-12
                assert pt['u10'][i] <= pt['u100'][i] + 1e-12
                assert pt['u100'][i] <= pt['u150'][i] + 1e-12
                assert pt['u150'][i] <= 1.0 + 1e-12
                assert abs((pt['u10'][i] - pt['ndcg10'][i]) - pt['within10_gap'][i]) < 1e-12
                assert abs((pt['u100'][i] - pt['u10'][i]) - pt['deep100_gap'][i]) < 1e-12
                assert abs((pt['u150'][i] - pt['u100'][i]) - pt['cutoff_gap'][i]) < 1e-12
                assert abs(pt['candidate_missing'][i] - (1.0 - pt['u150'][i])) < 1e-12
    # 固定池逐轮 Recall@100 / u100 / u150 / candidate_missing 与 A000 相同
    for key in ('recall100', 'u100', 'u150', 'candidate_missing'):
        assert np.allclose(pt1[key], pt0[key], rtol=0, atol=1e-12)
    # K-lock10 Top10 集合不变；K-mask10 可以改变 Top10 集合
    for rid in ('K-lock10', 'K-mask10'):
        s, pt, tw = A.evaluate_row(env.root, env.cfg, rid, use_pytrec=False)
    assert s['fixed_pool_check']['passed'] is True
    _, ptlk, twlk = A.evaluate_row(env.root, env.cfg, 'K-lock10', use_pytrec=False)
    _, ptmk, twmk = A.evaluate_row(env.root, env.cfg, 'K-mask10', use_pytrec=False)
    assert all(sorted(a) == sorted(b) for a, b in zip(tw0['top10_docs'].tolist(),
                                                     twlk['top10_docs'].tolist()))
    assert any(sorted(a) != sorted(b) for a, b in zip(tw0['top10_docs'].tolist(),
                                                      twmk['top10_docs'].tolist()))

    # 同分退化行合法：final_score 全相等 -> stable 排序为恒等排列
    npz_path = env.root / 'oof' / 'A000' / 'bio.npz'
    orig = npz_path.read_bytes()
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    arrays['final_score'] = np.zeros_like(arrays['final_score'])
    arrays['order_local'] = np.tile(np.arange(100, dtype=np.int64), (len(arrays['topics']), 1))
    arrays['order_pool'] = np.take_along_axis(arrays['base_index'], arrays['order_local'], axis=1)
    np.savez(npz_path, **arrays)
    loaded = A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    assert loaded['order_local'][0, 0] == 0
    # 同分但打破次序错误 -> 拒绝
    arrays['order_local'] = arrays['order_local'].copy()
    arrays['order_local'][0, 0], arrays['order_local'][0, 1] = 1, 0
    arrays['order_pool'] = np.take_along_axis(arrays['base_index'], arrays['order_local'], axis=1)
    np.savez(npz_path, **arrays)
    with pytest.raises(ValueError):
        A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    npz_path.write_bytes(orig)

    # 重复文档拒绝
    with np.load(npz_path, allow_pickle=False) as z:
        bad = {k: np.asarray(z[k]) for k in z.files}
    bad['doc_ids'] = bad['doc_ids'].copy()
    bad['doc_ids'][0, 1] = bad['doc_ids'][0, 0]
    np.savez(npz_path, **bad)
    with pytest.raises(ValueError):
        A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    npz_path.write_bytes(orig)

    # TREC 乱序拒绝
    trec_path = env.root / 'oof' / 'A000' / 'bio.trec'
    orig_trec = trec_path.read_text(encoding='utf-8')
    lines = orig_trec.splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    trec_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with pytest.raises(ValueError):
        A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    trec_path.write_text(orig_trec, encoding='utf-8')


def test_fold_leakage_missing_fold_and_alignment(tmp_path):
    env = build_env(tmp_path, rows=['A000'])
    npz_path = env.root / 'oof' / 'A000' / 'bio.npz'
    orig = npz_path.read_bytes()
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    # 同一对话内两轮分到不同折 -> 折泄漏
    bad = dict(arrays)
    bad['fold'] = bad['fold'].copy()
    bad['fold'][0] = (int(bad['fold'][0]) + 1) % 5
    bad['fold'][1] = (int(bad['fold'][1]) + 1) % 5
    # 只改一轮，保证同一 conversation 不一致
    bad['fold'] = arrays['fold'].copy()
    first_conv = str(arrays['conversation'][0])
    idxs = [i for i, c in enumerate(arrays['conversation'].tolist()) if str(c) == first_conv]
    bad['fold'][idxs[0]] = (int(arrays['fold'][idxs[0]]) + 1) % 5
    np.savez(npz_path, **bad)
    with pytest.raises(ValueError):
        A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    npz_path.write_bytes(orig)

    # 去掉 folds.json 后，将 fold4 改为 fold0/1 等，制造缺失 fold；evaluate_row 应拒绝
    folds_path = env.root / 'folds' / 'folds.json'
    folds_backup = folds_path.read_bytes()
    folds_path.unlink()
    for domain in DOMAINS:
        p = env.root / 'oof' / 'A000' / f'{domain}.npz'
        with np.load(p, allow_pickle=False) as z:
            arr = {k: np.asarray(z[k]) for k in z.files}
        arr['fold'] = arr['fold'].copy()
        # 按对话整体折叠到 0..3，保留对话内一致但缺 fold4
        conv_fold = {}
        for i, c in enumerate(arr['conversation'].tolist()):
            cs = str(c)
            if cs not in conv_fold:
                conv_fold[cs] = int(arr['fold'][i]) % 4
            arr['fold'][i] = conv_fold[cs]
        np.savez(p, **arr)
    with pytest.raises(ValueError):
        A.evaluate_row(env.root, env.cfg, 'A000', use_pytrec=False)
    folds_path.write_bytes(folds_backup)


def test_seal_batch_load_completed_and_tamper(tmp_path):
    env = build_env(tmp_path, rows=['A111', 'A000'])
    seal_path = _write_seal(env.root, env.cfg, 'anchors', ['A111', 'A000'],
                            git_sha='historical-sha-not-head')
    audit = A.verify_ablation_seal(env.root, env.cfg, 'anchors', require=True)
    assert audit['verified'] is True
    assert audit['git_sha'] == 'historical-sha-not-head'
    assert audit['git_sha_provenance_only'] is True
    assert audit['current_head_compared'] is False
    assert audit['verified_files'] == 8  # 2 methods × 2 domains × 2 files

    # git_sha 不绑定当前 HEAD：改封存来源 SHA 仍应通过
    seal = J.read_json(seal_path)
    seal['git_sha'] = '0123456789abcdef' * 2
    J.atomic_json(seal_path, seal)
    assert A.verify_ablation_seal(env.root, env.cfg, 'anchors')['git_sha'] == '0123456789abcdef' * 2

    # 篡改预测文件 -> 拒绝
    npz = env.root / 'oof' / 'A111' / 'bio.npz'
    orig_npz = npz.read_bytes()
    npz.write_bytes(orig_npz + b'x')
    with pytest.raises(ValueError):
        A.verify_ablation_seal(env.root, env.cfg, 'anchors')
    npz.write_bytes(orig_npz)

    # 篡改计数 -> 拒绝
    seal = J.read_json(seal_path)
    seal['counts']['turns'] = int(seal['counts']['turns']) + 1
    J.atomic_json(seal_path, seal)
    with pytest.raises(ValueError):
        A.verify_ablation_seal(env.root, env.cfg, 'anchors')
    # 恢复并测试越界路径
    seal = J.read_json(seal_path)
    seal['counts']['turns'] -= 1
    seal['files']['A111']['bio.npz']['path'] = '../outside.npz'
    J.atomic_json(seal_path, seal)
    with pytest.raises(ValueError):
        A.verify_ablation_seal(env.root, env.cfg, 'anchors')
    # 恢复并测试错误配置哈希
    seal['files']['A111']['bio.npz']['path'] = 'oof/A111/bio.npz'
    seal['config_raw_sha256'] = '0' * 64
    J.atomic_json(seal_path, seal)
    with pytest.raises(ValueError):
        A.verify_ablation_seal(env.root, env.cfg, 'anchors')
    # 恢复正确 seal
    seal['config_raw_sha256'] = A.TA.config_raw_sha(cfg=dict(env.cfg))
    J.atomic_json(seal_path, seal)
    assert A.verify_ablation_seal(env.root, env.cfg, 'anchors')['verified'] is True

    # 批次评测与 load_completed
    batch = A.evaluate_batch(env.root, env.cfg, 'anchors', use_pytrec=False)
    assert set(batch['summary']) == {'A111', 'A000'}
    assert batch['seal_verified'] is True
    assert (env.root / 'audit' / 'batch_anchors_eval.json').is_file()
    for rid in ('A111', 'A000'):
        assert (env.root / 'audit' / 'rows' / f'{rid}.json').is_file()
        assert (env.root / 'audit' / 'per_turn' / f'{rid}.npz').is_file()
        assert (env.root / 'audit' / 'turns' / f'{rid}.npz').is_file()
    completed = A.load_completed(env.root, env.cfg)
    assert set(completed) == {'A111', 'A000'}
    assert completed['A000']['sealed_batches'] == ['anchors']
    assert not (env.root / 'predictions').exists()


def test_pair_statistics_bootstrap_holm_placeholders(tmp_path):
    env = build_env(tmp_path, rows=['A000', 'A111', 'N-random', 'M-block'])
    summaries = {}
    for rid in ('A000', 'A111', 'N-random', 'M-block'):
        s, _pt, _tw = A.evaluate_row(env.root, env.cfg, rid, use_pytrec=False)
        summaries[rid] = s
    # 只用其中四行，其他行视为未完成占位
    result = A.pair_statistics(env.root, env.cfg, summaries, use_pytrec=False)
    assert result['n_contrasts'] == 11
    assert result['family_sizes'] == {
        'legacy_removals': 3, 'planned_mechanisms': 4, 'exploratory': 4}
    rows_by_key = {f'{r["effect_left"]}__vs__{r["effect_right"]}': r
                   for r in result['contrasts']}
    # legacy 全未完成：p=1 占位，仍计入 Holm 大小 3
    for rid in ('A101', 'A110', 'A011'):
        r = rows_by_key[f'A111__vs__{rid}']
        assert r['status'] == 'incomplete' and r['placeholder'] is True
        assert r['effect'] is None and r['ci_low'] is None and r['ci_high'] is None
        assert r['p_raw'] == 1.0 and r['p_holm'] == 1.0
    # planned 前两对完整（order 0 seed42、order1 seed43），后两对占位仍计入 m=4
    r_n = rows_by_key['A111__vs__N-random']
    r_m = rows_by_key['A111__vs__M-block']
    assert r_n['status'] == 'complete' and r_m['status'] == 'complete'
    assert r_n['seed_used'] == 42 and r_m['seed_used'] == 43
    planned = result['families']['planned_mechanisms']
    assert len(planned) == 4
    # 手工复核 Holm step-down（含 p=1 占位）
    m = len(planned)
    order_idx = sorted(range(m), key=lambda i: (planned[i]['p_raw'], i))
    running = 0.0
    expected_holm = {}
    for rank, idx in enumerate(order_idx):
        running = max(running, min(1.0, planned[idx]['p_raw'] * (m - rank)))
        expected_holm[planned[idx]['order']] = running
    for r in planned:
        assert abs(r['p_holm'] - expected_holm[r['order']]) < 1e-15
        if r['placeholder']:
            assert r['p_holm'] == 1.0
    assert rows_by_key['A111__vs__N-random']['p_holm'] <= rows_by_key['A111__vs__M-block']['p_holm'] or \
        rows_by_key['A111__vs__N-random']['p_raw'] > rows_by_key['A111__vs__M-block']['p_raw']
    # exploratory A000 完整
    r_a000 = rows_by_key['A111__vs__A000']
    assert r_a000['status'] == 'complete' and r_a000['effect'] > 0
    assert abs(r_a000['effect'] - (summaries['A111']['metrics']['ndcg10'] -
                                   summaries['A000']['metrics']['ndcg10'])) < 1e-12
    assert r_a000['ci_low'] < r_a000['effect'] < r_a000['ci_high']
    assert r_a000['wins_domain'] == 2  # A111 两域均高于 A000
    assert 0 <= r_a000['wins_fold'] <= 5

    # 与旧 top100_eval.paired_bootstrap 的抽样序列/区间逐项一致
    per_method = {
        'A000': _per_method_for_old_bootstrap(env.root, 'A000'),
        'A111': _per_method_for_old_bootstrap(env.root, 'A111'),
    }
    old_boot = OLD_E.paired_bootstrap(
        per_method, pairs=[('A000', 'A111')], split='train', cfg=env.cfg,
        repeats=10000, seed=42)
    old_pair = old_boot['pairs']['A000__vs__A111']
    assert abs(r_a000['effect'] - old_pair['point']) < 1e-12
    assert abs(r_a000['ci_low'] - old_pair['ci95'][0]) < 1e-12
    assert abs(r_a000['ci_high'] - old_pair['ci95'][1]) < 1e-12
    old_perm = OLD_E.paired_permutation_holm(
        per_method, pairs=[('A000', 'A111')], split='train', cfg=env.cfg,
        repeats=10000, seed=42, all_pairs=[('A000', 'A111')],
        completed_methods=['A000', 'A111'])
    assert abs(r_a000['p_raw'] - old_perm['pairs']['A000__vs__A111']['p_value']) < 1e-15

    # 确定性：重复调用返回相同统计
    result2 = A.pair_statistics(env.root, env.cfg, summaries, use_pytrec=False)
    r2 = {f'{r["effect_left"]}__vs__{r["effect_right"]}': r
          for r in result2['contrasts']}
    for key in rows_by_key:
        a, b = rows_by_key[key], r2[key]
        assert a['p_raw'] == b['p_raw'] and a['p_holm'] == b['p_holm']
        assert a['effect'] == b['effect'] and a['ci_low'] == b['ci_low']
        assert a['ci_high'] == b['ci_high']
    assert set(result['absolute_metrics']) >= set(ROW_IDS)


def test_transitions_cases_and_anchors(tmp_path):
    env = build_env(tmp_path, rows=['A000', 'A111', 'A101', 'A110', 'A011'])
    summaries = {}
    for rid in ('A000', 'A111', 'A101', 'A110', 'A011'):
        s, _pt, _tw = A.evaluate_row(env.root, env.cfg, rid, use_pytrec=False)
        summaries[rid] = s

    tr = A.transitions_and_slices(env.root, env.cfg, 'A111', 'A000')
    assert tr['turns_compared'] == 20
    assert tr['entered_top10_total'] > 0 and tr['left_top10_total'] > 0
    assert tr['entered_top10']['11-30'] > 0 and tr['entered_top10']['31-100'] > 0
    assert tr['top1']['corrected'] > 0 and tr['top1']['misranked'] > 0
    assert tr['missing_domains'] == []
    assert set(tr['slices']) == {'turn_position', 'positive_count', 'baseline_best_rank'}
    assert set(tr['slices']['turn_position']) == {'first_turn', 'second_turn', 'third_plus_turn'}
    assert tr['slices']['turn_position']['third_plus_turn']['turns'] > 0
    assert tr['slices']['positive_count']['single_positive']['turns'] > 0
    assert tr['slices']['positive_count']['multi_positive']['turns'] > 0
    assert tr['slices']['positive_count']['unlabeled']['turns'] > 0
    assert tr['slices']['baseline_best_rank']['1']['turns'] > 0
    assert tr['slices']['baseline_best_rank']['outside']['turns'] > 0
    assert set(tr['per_fold']) >= {'0', '1', '2', '3', '4'}
    assert set(tr['per_domain']) == set(DOMAINS)
    assert (env.root / 'audit' / 'transitions' / 'A111.json').is_file()

    cases = A.extract_cases(env.root, env.cfg, 'A111', 'A000')
    assert cases['counts']['max_improvement'] <= 4
    assert cases['counts']['max_decrease'] <= 4
    assert cases['counts']['near_positive_median'] <= 4
    assert cases['counts']['near_negative_median'] <= 4
    assert cases['counts']['random_followup_failures'] <= 20
    assert cases['counts']['max_improvement'] >= 1
    assert cases['counts']['max_decrease'] >= 1
    assert cases['counts']['random_followup_failures'] >= 1
    for cat, items in cases['categories'].items():
        if cat != 'random_followup_failures':
            convs = [(c['domain'], c['conversation']) for c in items]
            assert len(convs) == len(set(convs)), f'{cat} 未优先使用不同对话'
        for c in items:
            assert {'domain', 'conversation', 'turn', 'topic', 'delta',
                    'left_ndcg10', 'right_ndcg10', 'relevant_doc_ranks',
                    'top1_change', 'summary_zh'} <= set(c)
            assert c['category'] == cat
            if cat == 'random_followup_failures':
                assert c['depth'] >= 1 and c['delta'] < 0
    all_delta = A._load_per_turn_audit(env.root, 'A111')['ndcg10'] - \
        A._load_per_turn_audit(env.root, 'A000')['ndcg10']
    assert max(c['delta'] for c in cases['categories']['max_improvement']) == \
        pytest.approx(float(all_delta.max()))
    assert min(c['delta'] for c in cases['categories']['max_decrease']) == \
        pytest.approx(float(all_delta.min()))
    cases2 = A.extract_cases(env.root, env.cfg, 'A111', 'A000')
    assert [c['topic'] for c in cases2['categories']['random_followup_failures']] == \
        [c['topic'] for c in cases['categories']['random_followup_failures']]
    assert (env.root / 'audit' / 'cases' / 'A111__vs__A000.json').is_file()

    # 锚点核对：按当前合成结果设定参考值 -> 通过；扰动 -> 失败
    cfg2 = copy.deepcopy(env.cfg)
    cfg2['ablation']['reference_anchors'] = {
        rid: {
            'ndcg10': summaries[rid]['metrics']['ndcg10'],
            'mrr100': summaries[rid]['metrics']['mrr100'],
            'hit1': summaries[rid]['metrics']['hit1'],
            'recall100': summaries[rid]['metrics']['recall100'],
            'reference_type': 'synthetic',
        } for rid in ('A111', 'A000', 'A101', 'A110', 'A011')
    }
    va = A.verify_anchors(env.root, cfg2, summaries, {})
    assert va['passed'] is True and va['checked_values'] == 15
    assert va['max_abs_error'] < 1e-15
    # 兼容编排层三参数调用（第三参为 completed 摘要映射）
    va3 = A.verify_anchors(env.root, cfg2, summaries)
    assert va3['passed'] is True and va3['checked_values'] == 15
    perturbed = copy.deepcopy(summaries)
    perturbed['A111']['metrics']['ndcg10'] += 1e-3
    va_bad = A.verify_anchors(env.root, cfg2, perturbed, {})
    assert va_bad['passed'] is False
    assert va_bad['max_abs_error'] >= 1e-3
    va_missing = A.verify_anchors(env.root, cfg2, {'A000': summaries['A000']}, {})
    assert va_missing['passed'] is False

# --------------------------------------------------------------------------- 旧来源最小合成环境

def _write_legacy_trec(path: Path, topics: list[str], final_docs: dict[str, list[str]]) -> None:
    lines = []
    for topic in topics:
        for rank, doc in enumerate(final_docs[topic], 1):
            lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} legacy')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_legacy_env(tmp_path: Path) -> SimpleNamespace:
    import sys as _sys
    tmp_path = Path(tmp_path)
    domain = 'bio'
    data_root = tmp_path / 'data'
    S = tmp_path / 'S'
    R = tmp_path / 'R'
    run_root = tmp_path / 'run'
    # 两对话各两轮，共 4 轮；2 折
    conv_specs = [('lc0', 2), ('lc1', 2)]
    conversations = []
    for conv, n_turns in conv_specs:
        turns = []
        for t in range(1, n_turns + 1):
            turns.append({
                'turn_id': t, 'query': f'{domain} {conv} q{t}',
                'conversation_history': '' if t == 1 else f'prior {conv} {t - 1}',
            })
        conversations.append({'id': conv, 'turns': turns})
    _write_json(data_root / domain / 'benchmark_train.json', conversations)
    topics = [f'{c}_turn_{t}' for c, nt in conv_specs for t in range(1, nt + 1)]
    docs150 = [[_doc(domain, i) for i in range(150)] for _ in topics]
    docs_path = data_root / domain / 'documents.jsonl'
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({'doc_id': _doc(domain, i), 'content': f'legacy text {i}'},
                        ensure_ascii=False) for i in range(150)]
    lines.append(json.dumps({'doc_id': f'{domain}_outside', 'content': 'legacy outside'},
                            ensure_ascii=False))
    docs_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    qrels_lines = []
    pos_map = {
        'lc0_turn_1': [_doc(domain, 0)],
        'lc0_turn_2': [_doc(domain, 1)],
        'lc1_turn_1': [_doc(domain, 2)],
        'lc1_turn_2': [_doc(domain, 3), f'{domain}_outside'],
    }
    for topic, pos in pos_map.items():
        for doc in pos:
            qrels_lines.append(f'{topic} 0 {doc} 1')
    (data_root / domain / 'qrels_train.txt').write_text(
        '\n'.join(qrels_lines) + '\n', encoding='utf-8')

    cfg_path = tmp_path / 'legacy_cfg.json'
    cfg = {
        'schema': 'top100-ablation-config-v1',
        'data_root': str(data_root),
        'domains': [domain],
        'candidate': {'pool_size': 150},
        'folds': {'n': 2, 'seed': 42, 'group_key': ['domain', 'conversation']},
        'design': {'split': 'train_oof', 'domains': 1, 'conversations': 2, 'turns': 4,
                   'folds': [0, 1], 'pool_size': 150, 'depth': 100},
        'views': {'depth': 30},
        'ablation': {'folds': [0, 1], 'turns': 4, 'conversations': 2, 'anchor_tolerance': 1e-6},
    }
    _write_json(cfg_path, cfg)
    cfg['_config_path'] = str(cfg_path)

    rows = J.queries(domain, 'train', cfg)
    topics = [str(r['topic']) for r in rows]
    n = len(rows)
    qhash = J.query_keys_hash(rows)
    chash = J.candidate_order_hash(topics, docs150)
    base = S / 'shared' / 'train' / domain
    base.mkdir(parents=True, exist_ok=True)
    _write_json(base / 'queries.json', rows)
    cand_rows = []
    rng = np.random.default_rng(7)
    for i, topic in enumerate(topics):
        for j, doc_id in enumerate(docs150[i]):
            cc = 1
            sha = J.fingerprint([topic, doc_id])
            cand_rows.append({
                'schema': 'joint-candidates-v1', 'split': 'train', 'domain': domain,
                'conversation': rows[i]['conversation'], 'turn': rows[i]['turn'],
                'topic': topic, 'doc_id': doc_id, 'merged_rank': j + 1,
                'bge_rank': j + 1, 'bge_best_chunk': 0, 'bge_chunk_count': cc,
                'bge_text_sha': sha,
            })
    with (base / 'candidates.jsonl').open('w', encoding='utf-8') as f:
        for item in cand_rows:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    _write_json(base / 'candidates.meta.json', {
        'schema': 'joint-candidates-meta-v1', 'split': 'train', 'domain': domain,
        'query_hash': qhash, 'candidate_hash': chash, 'pool_size': 150,
    })
    raw_diff = rng.normal(0.0, 2.0, size=(n, 150)).astype(np.float32)
    best_chunk = np.zeros((n, 150), dtype=np.int32)
    current_best = np.zeros((n, 150), dtype=np.int32)
    chunk_count = np.ones((n, 150), dtype=np.int32)
    text_sha_rows = [[J.fingerprint([topics[i], docs150[i][j]]) for j in range(150)]
                     for i in range(n)]
    text_sha = np.asarray(text_sha_rows, dtype=str)
    np.savez(base / 'features_lighton.npz', raw_diff=raw_diff, best_chunk=best_chunk)
    _write_json(base / 'features_lighton.meta.json', {
        'schema': 'joint-lighton-features-v1', 'query_hash': qhash, 'candidate_hash': chash,
    })
    np.savez(base / 'bge_candidate_scores.npz',
             full_best_chunk=best_chunk, current_best_chunk=current_best,
             chunk_count=chunk_count, text_sha=text_sha,
             topics=np.asarray(topics, dtype=str))
    _write_json(base / 'bge_candidate_scores.meta.json', {
        'schema': 'joint-bge-candidate-scores-v1', 'query_hash': qhash,
        'candidate_hash': chash,
    })
    folds = J.build_folds(cfg)
    S.joinpath('folds').mkdir(parents=True, exist_ok=True)
    J.atomic_json(S / 'folds' / 'folds.json', folds)
    fold_map = J.fold_assignment(folds, domain)
    fold_arr = np.asarray([fold_map[str(r['conversation'])] for r in rows], dtype=np.int64)
    scores = ((150.0 - np.arange(150, dtype=np.float32))[None, :] +
              rng.normal(0.0, 0.2, size=(n, 150)).astype(np.float32)).astype(np.float32)
    S.joinpath('oof', 'joint_rerank').mkdir(parents=True, exist_ok=True)
    np.savez(S / 'oof' / 'joint_rerank' / f'{domain}.npz',
             scores=scores, topics=np.asarray(topics, dtype=str), fold=fold_arr)

    from common import top100 as legacy_T
    from pipeline import top100_ranking as legacy_P
    from policy import top100_fusion as legacy_F

    b = legacy_T.load_baseline(S, 'train', domain, cfg)
    b_topics = [str(t) for t in np.asarray(b['topics']).tolist()]
    b_idx = np.asarray(b['base_index'], dtype=np.int64)
    # R 输入
    R.joinpath('adapter_t', 'train').mkdir(parents=True, exist_ok=True)
    t_raw = rng.normal(0.0, 2.0, size=(n, 100)).astype(np.float32)
    np.savez(R / 'adapter_t' / 'train' / f'{domain}.npz',
             topics=np.asarray(b_topics, dtype=str), raw_score=t_raw,
             base_index=b_idx)
    views = {}
    for view in ('query_only', 'current_chunk', 'author_prompt', 'qwen_check'):
        p = R / 'views' / 'train' / view / f'{domain}.npz'
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = rng.normal(0.0, 2.0, size=(n, 30)).astype(np.float32)
        np.savez(p, topics=np.asarray(b_topics, dtype=str), raw_score=raw,
                 base_index=b_idx[:, :30])
        views[view] = raw
    g = rng.normal(0.0, 2.0, size=(n, 100)).astype(np.float32)
    fused = np.zeros((n, 150), dtype=np.float32)
    for i in range(n):
        fused[i, b_idx[i].tolist()] = g[i]
    gp = R / 'cache' / 'loss_fused' / 'discount_pair' / f'{domain}.npz'
    gp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(gp, topics=np.asarray(b_topics, dtype=str), b_new_100=g, fused_150=fused)
    # 旧方法封存
    composed = legacy_F.compose_methods(
        b_idx, np.asarray(b['base_score'], dtype=np.float32),
        np.asarray(b['p'], dtype=np.float32), views=views, adapter_t=t_raw,
        b_discount=g)
    old_methods = ('joint_evidence', 'direct_fusion', 'hard_negative',
                   'discount_pair', 'evidence_mean')
    seeded_files = {}
    total_trec = 0
    for m in old_methods:
        out = R / 'oof' / m
        out.mkdir(parents=True, exist_ok=True)
        npz_path = out / f'{domain}.npz'
        np.savez(
            npz_path,
            topics=np.asarray(b_topics, dtype=str),
            base_index=np.asarray(b['base_index'], dtype=np.int64),
            doc_ids=np.asarray(b['doc_ids'], dtype=str),
            fold=np.asarray(b['fold'], dtype=np.int64),
            order_local=np.asarray(composed[m]['order_local'], dtype=np.int64),
            final_score=np.asarray(composed[m]['final_score'], dtype=np.float32),
        )
        final_docs = {
            topic: [str(np.asarray(b['doc_ids'])[i, int(k)])
                    for k in np.asarray(composed[m]['order_local'][i]).tolist()]
            for i, topic in enumerate(b_topics)
        }
        trec_path = out / f'{domain}.trec'
        _write_legacy_trec(trec_path, b_topics, final_docs)
        total_trec += n * 100
        seeded_files[m] = {}
        for name, p in ((f'{domain}.npz', npz_path), (f'{domain}.trec', trec_path)):
            seeded_files[m][name] = {
                'path': f'oof/{m}/{name}', 'bytes': p.stat().st_size,
                'sha256': J.sha256_file(p),
            }
    old_seal = {
        'schema': 'top100-sealed-predictions-v1', 'split': 'train',
        'methods': list(old_methods), 'files': seeded_files,
        'counts': {'total_trec_records': total_trec},
        'created_utc': '2026-12-25T00:00:00Z', 'git_sha': 'oldsha-not-head',
        'config_sha': J.sha256_file(cfg_path),
    }
    J.atomic_json(R / 'oof' / 'sealed.json', old_seal)

    # 合成参考锚点（按五个锚点条件计算宏指标）
    qrels = J.filtered_judgments(domain, 'train', b_topics, cfg)
    variant_orders = {
        'A111': composed['joint_evidence'],
        'A000': composed['direct_fusion'],
        'A101': legacy_F.compose_methods(
            b_idx, np.asarray(b['base_score'], dtype=np.float32),
            np.asarray(b['p'], dtype=np.float32), views=views,
            adapter_t=np.asarray(b['p'], dtype=np.float32), b_discount=g)['joint_evidence'],
        'A110': legacy_F.compose_methods(
            b_idx, np.asarray(b['base_score'], dtype=np.float32),
            np.asarray(b['p'], dtype=np.float32),
            views={k: np.asarray(b['p'], dtype=np.float32)[:, :30] for k in views},
            adapter_t=t_raw, b_discount=g)['joint_evidence'],
        'A011': legacy_F.compose_methods(
            b_idx, np.asarray(b['base_score'], dtype=np.float32),
            np.asarray(b['p'], dtype=np.float32), views=views,
            adapter_t=t_raw,
            b_discount=np.asarray(b['base_score'], dtype=np.float32))['joint_evidence'],
    }
    anchors = {}
    for aid, comp in variant_orders.items():
        metrics = {k: [] for k in ('ndcg10', 'mrr100', 'hit1', 'recall100')}
        for i, topic in enumerate(b_topics):
            rel = {str(d) for d, v in (qrels.get(topic) or {}).items() if int(v) > 0}
            R_count = len(rel)
            order = np.asarray(comp['order_local'][i], dtype=np.int64)
            final_docs = [str(np.asarray(b['doc_ids'])[i, int(k)]) for k in order.tolist()]
            pure = A._pure_turn_metrics(final_docs, rel, R_count)
            metrics['ndcg10'].append(pure['ndcg10'])
            metrics['mrr100'].append(pure['mrr100'])
            metrics['hit1'].append(pure['top1_hit'])
            metrics['recall100'].append(pure['recall100'])
        anchors[aid] = {k: float(np.mean(v)) for k, v in metrics.items()}
        anchors[aid]['reference_type'] = 'synthetic_legacy_replay'
    cfg['ablation']['reference_anchors'] = anchors
    _write_json(cfg_path, {k: v for k, v in cfg.items() if not str(k).startswith('_')})
    return SimpleNamespace(tmp_path=tmp_path, data_root=data_root, S=S, R=R,
                           root=run_root, cfg=cfg, cfg_path=cfg_path,
                           anchors=anchors)


def test_replay_legacy_anchor_audit(tmp_path):
    env = build_legacy_env(tmp_path)
    result = A.replay_legacy_anchor_audit(env.S, env.R, env.cfg, env.root)
    assert result['schema'] == A.REPLAY_SCHEMA
    assert result['passed'] is True
    assert result['frozen_reconstruction']['order_local_exact'] == 5
    assert result['frozen_reconstruction']['final_score_exact'] == 5
    assert result['frozen_reconstruction']['base_fields_exact'] == 5
    assert result['frozen_reconstruction']['expected_method_domains'] == 5
    for m in ('joint_evidence', 'direct_fusion', 'hard_negative', 'discount_pair', 'evidence_mean'):
        assert result['legacy_counts'][m]['turns'] == 4
        assert result['legacy_counts'][m]['trec_records'] == 400
    assert result['reference_comparison']['passed'] is True
    assert result['reference_comparison']['checked_values'] == 20  # 5×4 指标（含 recall100）
    assert result['pure_cross_check']['checked_values'] == 5 * 4 * 3
    assert result['pure_cross_check']['max_abs_diff'] < 1e-12
    assert result['hit1_independent_check']['passed'] is True
    # 当前环境缺 pytrec_eval：不得伪造已验证
    if A._try_import_pytrec() is None:
        assert result['independent_check']['pytrec_eval_available'] is False
        assert result['independent_check']['verified'] is False
        assert result['independent_check']['checked_values'] == 0
        assert result['fully_verified'] is False
    else:
        assert result['independent_check']['checked_values'] == 5 * 4 * 3
        assert result['independent_check']['passed'] is True
        assert result['fully_verified'] is True
    assert (env.root / 'checks' / 'replay.json').is_file()
    # 源哈希不变时恢复缓存
    result2 = A.replay_legacy_anchor_audit(env.S, env.R, env.cfg, env.root)
    assert result2.get('cache_hit') is True
    assert result2['source_signature'] == result['source_signature']


def _write_rebuild_row(env: SimpleNamespace, row_id: str = 'P-test') -> None:
    cfg = env.cfg
    cfg['ranking'].append({'id': row_id, 'pool': 'rebuild150to100', 'priority': 'P3'})
    domains = A._cfg_domains(cfg)
    root = env.root
    for domain in domains:
        rows = J.queries(domain, 'train', cfg)
        topics = [str(r['topic']) for r in rows]
        n = len(rows)
        pool_docs = [_doc(domain, i) for i in range(1, 150)] + [_doc(domain, 0)]
        cand_dir = root / 'shared' / 'rebuild' / row_id / domain
        cand_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for topic in topics:
            for j, doc in enumerate(pool_docs):
                lines.append(json.dumps({'topic': topic, 'merged_rank': j + 1,
                                         'doc_id': doc}, ensure_ascii=False))
        (cand_dir / 'candidates.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        base_index = np.tile(np.arange(100, dtype=np.int64), (n, 1))
        doc_ids = np.asarray([[pool_docs[i] for i in base_index[j].tolist()]
                              for j in range(n)], dtype='U')
        base_score = np.tile(150.0 - np.arange(100, dtype=np.float32), (n, 1))
        order_local = base_index.copy()
        final_score = base_score.astype(np.float64)
        order_pool = base_index.copy()
        fold_map = J.fold_assignment(J.load_folds(root), domain)
        fold = np.asarray([fold_map[str(r['conversation'])] for r in rows], dtype=np.int64)
        out = root / 'oof' / row_id
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / f'{domain}.npz',
            topics=np.asarray(topics, dtype='U'),
            conversation=np.asarray([str(r['conversation']) for r in rows], dtype='U'),
            turn=np.asarray([int(r['turn']) for r in rows], dtype=np.int64),
            fold=fold,
            base_index=base_index,
            doc_ids=doc_ids,
            base_score=base_score.astype(np.float32),
            final_score=final_score,
            order_local=order_local,
            order_pool=order_pool,
            movable_depth=np.int64(100),
            base_order_local=base_index.copy(),
        )
        trec_lines = []
        for i, topic in enumerate(topics):
            for rank, k in enumerate(order_local[i].tolist(), 1):
                trec_lines.append(f'{topic} Q0 {doc_ids[i, k]} {rank} {101 - rank} {row_id}')
        (out / f'{domain}.trec').write_text('\n'.join(trec_lines) + '\n', encoding='utf-8')
        _write_json(out / f'{domain}.meta.json', {
            'schema': 'top100-oof-domain-v1', 'split': 'train', 'domain': domain,
            'method_id': row_id, 'row_id': row_id, 'turns': n, 'pool_size': 150,
            'top100_records': n * 100, 'pool': 'rebuild150to100',
        })


def test_rebuild150to100_uses_own_pool(tmp_path):
    env = build_env(tmp_path, rows=['A000'])
    _write_rebuild_row(env, 'P-test')
    loaded = A.load_oof_row(env.root, env.cfg, 'P-test', 'bio')
    assert loaded['pool'] == 'rebuild150to100'
    assert loaded['pool_verified'] is True
    assert 'rebuild/P-test' in str(loaded['pool_source'])
    # 重建池 base_index/doc_ids 与 A000 不同，不应触发固定池比对
    a000 = A.load_oof_row(env.root, env.cfg, 'A000', 'bio')
    assert not np.array_equal(loaded['doc_ids'], a000['doc_ids'])
    s, pt, _tw = A.evaluate_row(env.root, env.cfg, 'P-test', use_pytrec=False)
    assert s['complete'] is True
    assert s['pool'] == 'rebuild150to100'
    assert s['fixed_pool_check']['applicable'] is False
    assert s['fixed_pool_check']['passed'] is None
    assert all(check['pool_verified'] for check in s['domain_checks'].values())
    # 池内正例仍被计入 150 篇上限
    assert np.all(np.asarray(pt['u100']) <= np.asarray(pt['u150']) + 1e-12)


def test_real_config_pair_statistics_has_81_placeholders(tmp_path):
    real_cfg = J.config(ROOT / 'configs/top100_ablation.json')
    real_cfg['_config_path'] = str(ROOT / 'configs/top100_ablation.json')
    res = A.pair_statistics(tmp_path, real_cfg, {}, use_pytrec=False)
    assert res['n_contrasts'] == 81
    assert res['family_sizes'] == {
        'legacy_removals': 3, 'planned_mechanisms': 4, 'exploratory': 74}
    assert all(r['placeholder'] is True and r['p_raw'] == 1.0 and r['p_holm'] == 1.0
               for r in res['contrasts'])
    assert [r['order'] for r in res['families']['legacy_removals']] == [0, 1, 2]
    assert [r['order'] for r in res['families']['planned_mechanisms']] == [0, 1, 2, 3]
    assert len(res['families']['exploratory']) == 74
