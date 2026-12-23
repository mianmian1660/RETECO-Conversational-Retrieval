"""百篇候选重排十组实验独立评测模块的合成数据测试。

运行（仓库根目录）：
    python3 -m pytest tests/test_top100_eval.py

全部用合成 root / qrels / 预测 NPZ 与合成本地 benchmark 文件，不访问服务器、不联网，
不依赖 pytrec_eval（可用时模块自动交叉复算）。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import stat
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
from evaluation import top100_eval as E  # noqa: E402


# --------------------------------------------------------------------------- 合成环境

CONTROL = E.CONTROL_ID
SELECTED = 'discount_pair'
DOMAINS = ['big', 'small']

DEV_SPECS = {
    'big': [('b1', 3), ('b2', 3)],
    'small': [('s1', 1)],
}
TRAIN_SPECS = {
    'big': [('tb1', 3), ('tb2', 2)],
    'small': [('ts1', 1)],
}
# 每轮正例取原候选列下标（0..149）；outside 文档在语料中但不在 150 候选池内。
DEV_POSITIVES = {
    'b1_turn_1': [14],
    'b1_turn_2': [1, 20],
    'b1_turn_3': [2, 30],
    'b2_turn_1': [5],
    'b2_turn_2': [3, 12],
    'b2_turn_3': [0],
    's1_turn_1': [25],
}
TRAIN_POSITIVES = {
    'tb1_turn_1': [4],
    'tb1_turn_2': [8, 17],
    'tb1_turn_3': [2],
    'tb2_turn_1': [1],
    'tb2_turn_2': [3, 22],
    'ts1_turn_1': [6],
}


def _cand(domain: str, idx: int) -> str:
    return f'{domain}_d{idx:03d}'


def _official_topics(domain: str, conv: str, n_turns: int) -> list[str]:
    return [f'{conv}_turn_{t}' for t in range(1, n_turns + 1)]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def _write_benchmark(data_root: Path, domain: str, split: str, specs) -> None:
    conversations = []
    for conv, n_turns in specs:
        turns = []
        for t in range(1, n_turns + 1):
            turns.append({
                'turn_id': t,
                'query': f'{domain} {conv} query {t}',
                'conversation_history': '' if t == 1 else f'previous answer for {domain} {conv}',
            })
        conversations.append({'id': conv, 'turns': turns})
    _write_json(data_root / domain / f'benchmark_{split}.json', conversations)


def _write_documents(data_root: Path, domain: str) -> None:
    path = data_root / domain / 'documents.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(150):
        doc = _cand(domain, i)
        lines.append(json.dumps({'doc_id': doc, 'content': f'text {doc}'}, ensure_ascii=False))
    lines.append(json.dumps({'doc_id': f'{domain}_outside_1', 'content': 'outside corpus doc'},
                            ensure_ascii=False))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _write_qrels(data_root: Path, domain: str, split: str, specs, positives) -> None:
    lines = []
    for conv, n_turns in specs:
        for t in range(1, n_turns + 1):
            topic = f'{conv}_turn_{t}'
            for idx in positives.get(topic, []):
                lines.append(f'{topic} 0 {_cand(domain, idx)} 1')
            if split == 'dev' and topic == 'b1_turn_3' and domain == 'big':
                lines.append(f'{topic} 0 {domain}_outside_1 1')
    (data_root / domain / f'qrels_{split}.txt').write_text('\n'.join(lines) + '\n',
                                                          encoding='utf-8')


def _write_candidates(root: Path, domain: str, split: str, specs) -> None:
    path = root / 'shared' / split / domain / 'candidates.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for conv, n_turns in specs:
        for t in range(1, n_turns + 1):
            topic = f'{conv}_turn_{t}'
            for idx in range(150):
                lines.append(json.dumps({
                    'split': split, 'domain': domain, 'conversation': conv, 'turn': t,
                    'topic': topic, 'merged_rank': idx + 1, 'doc_id': _cand(domain, idx),
                }, ensure_ascii=False))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _base_scores(n_rows: int, pool_size: int = 150) -> np.ndarray:
    # 严格降序：baseline top100 即原候选列 0..99，便于核对逐轮指标与位置
    row = np.arange(pool_size, 0, -1, dtype=np.float64)
    scores = np.tile(row, (n_rows, 1))
    return scores


def _write_old_source(source_root: Path, cfg: dict) -> None:
    for split, specs in (('train', TRAIN_SPECS), ('dev', DEV_SPECS)):
        base = 'oof' if split == 'train' else 'predictions'
        for domain in DOMAINS:
            topics = []
            for conv, n_turns in specs[domain]:
                topics.extend(_official_topics(domain, conv, n_turns))
            scores = _base_scores(len(topics)).astype(np.float32)
            # 故意写错误/反向 order 与 TREC 作为诱饵：基线恢复不得使用
            decoy_order = np.argsort(scores, axis=1, kind='stable')
            out = source_root / base / 'joint_rerank'
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f'{domain}.npz', scores=scores, order=decoy_order,
                     topics=np.asarray(topics, dtype='U'))
            trec = out / f'{domain}.trec'
            lines = []
            for i, topic in enumerate(topics):
                for rank, idx in enumerate(np.argsort(-scores[i])[:100].tolist(), 1):
                    lines.append(f'{topic} Q0 {_cand(domain, int(idx))} {rank} {101 - rank} decoy')
            trec.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _desired_dev_order(domain: str, topic: str) -> list[int]:
    if domain == 'big':
        if topic == 'b1_turn_1':
            return [14] + [i for i in range(100) if i != 14]
        if topic == 'b1_turn_3':
            return [30, 2] + [i for i in range(100) if i not in (30, 2)]
        if topic == 'b2_turn_2':
            return [12, 3] + [i for i in range(100) if i not in (12, 3)]
        if topic == 'b2_turn_3':
            return list(range(1, 16)) + [0] + list(range(16, 100))
    if domain == 'small' and topic == 's1_turn_1':
        return [25] + [i for i in range(100) if i != 25]
    return list(range(100))


def _final_score_from_order(order_rows: np.ndarray, active: int = 100) -> np.ndarray:
    out = np.zeros(order_rows.shape, dtype=np.float64)
    for i, row in enumerate(order_rows):
        for k, pos in enumerate(row[:active].tolist()):
            out[i, pos] = 1000.0 - float(k)
        if active < out.shape[1]:
            out[i, active:] = np.linspace(1.0, 0.0, out.shape[1] - active)
    return out


def _write_trec(path: Path, topics: list[str], docs_by_topic: dict[str, list[str]],
                tag: str) -> None:
    lines = []
    for topic in topics:
        for rank, doc in enumerate(docs_by_topic[topic], 1):
            lines.append(f'{topic} Q0 {doc} {rank} {101 - rank} {tag}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_prediction(root: Path, cfg: dict, split: str, method: str, domain: str,
                     order_for_topic=None, base_index_for_topic=None,
                     movable_depth: int = 100, write_trec: bool = True,
                     write_meta: bool = True) -> Path:
    rows = E._official_rows(domain, split, cfg)
    topics = [r['topic'] for r in rows]
    n = len(rows)
    base_index = np.tile(np.arange(100, dtype=np.int64), (n, 1))
    if base_index_for_topic:
        for i, topic in enumerate(topics):
            base_index[i] = np.asarray(base_index_for_topic[topic], dtype=np.int64)
    scores_full = _base_scores(n)
    base_score = np.take_along_axis(scores_full, base_index, axis=1)
    order = np.tile(np.arange(100, dtype=np.int64), (n, 1))
    if order_for_topic:
        for i, topic in enumerate(topics):
            order[i] = np.asarray(order_for_topic(topic), dtype=np.int64)
    final_score = _final_score_from_order(order, active=movable_depth)
    order_pool = np.take_along_axis(base_index, order, axis=1)
    # doc_ids 按基线位置存储：从原候选列取文档
    cand_ids = [_cand(domain, j) for j in range(150)]
    doc_ids = np.empty((n, 100), dtype=object)
    for i in range(n):
        doc_ids[i] = [cand_ids[int(j)] for j in base_index[i].tolist()]
    doc_ids = doc_ids.astype(str)
    if split == 'dev':
        fold = np.full(n, -1, dtype=np.int64)
    else:
        fold = np.asarray([i % int(cfg['folds']['n']) for i in range(n)], dtype=np.int64)
    md = np.full(n, movable_depth, dtype=np.int64)
    out_dir = root / ('predictions' if split == 'dev' else 'oof') / method
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f'{domain}.npz'
    np.savez(
        npz_path,
        topics=np.asarray(topics, dtype='U'),
        conversation=np.asarray([str(r['conversation']) for r in rows], dtype='U'),
        turn=np.asarray([int(r['turn']) for r in rows], dtype=np.int64),
        fold=fold,
        base_index=base_index.astype(np.int64),
        doc_ids=doc_ids,
        base_score=base_score.astype(np.float64),
        final_score=final_score.astype(np.float64),
        order_local=order.astype(np.int64),
        order_pool=order_pool.astype(np.int64),
        movable_depth=md if movable_depth != 100 else np.int64(100),
    )
    final_docs = {}
    for i, topic in enumerate(topics):
        final_docs[topic] = [_cand(domain, int(base_index[i, int(k)])) for k in order[i].tolist()]
    if write_trec:
        _write_trec(out_dir / f'{domain}.trec', topics, final_docs, method)
    if write_meta:
        _write_json(out_dir / f'{domain}.meta.json', {
            'schema': 'top100-predictions-meta-v1',
            'split': split, 'domain': domain, 'method_id': method,
            'turns': n, 'pool_size': 150, 'top100_records': n * 100,
        })
    return npz_path


def build_env(tmp_path: Path, with_predictions: bool = True) -> SimpleNamespace:
    tmp_path = Path(tmp_path)
    data_root = tmp_path / 'data'
    root = tmp_path / 'run'
    source_root = tmp_path / 'source'
    for domain in DOMAINS:
        _write_documents(data_root, domain)
        _write_benchmark(data_root, domain, 'train', TRAIN_SPECS[domain])
        _write_benchmark(data_root, domain, 'dev', DEV_SPECS[domain])
        _write_qrels(data_root, domain, 'train', TRAIN_SPECS[domain], TRAIN_POSITIVES)
        _write_qrels(data_root, domain, 'dev', DEV_SPECS[domain], DEV_POSITIVES)
        _write_candidates(root, domain, 'train', TRAIN_SPECS[domain])
        _write_candidates(root, domain, 'dev', DEV_SPECS[domain])
    cfg = {
        'schema': 'top100-ranking-v1',
        'name': '合成测试',
        'data_root': str(data_root),
        'domains': list(DOMAINS),
        'expected': {
            'train_turns': 6, 'train_conversations': 3,
            'dev_turns': 7, 'dev_conversations': 3,
        },
        'candidate': {'pool_size': 150},
        'folds': {'n': 5, 'seed': 42, 'group_key': ['domain', 'conversation']},
        'methods': [
            {'id': m, 'name': E.METHOD_NAMES_ZH[m]} for m in E.METHOD_IDS
        ],
        'selection': {
            'min_macro_diff': 0.003, 'min_positive_folds': 3,
            'tie_tolerance': 0.001, 'alpha': 0.05,
        },
    }
    cfg_path = tmp_path / 'top100_ranking.json'
    _write_json(cfg_path, cfg)
    cfg['_config_path'] = str(cfg_path)
    _write_old_source(source_root, cfg)
    if with_predictions:
        for split in ('dev',):
            for domain in DOMAINS:
                write_prediction(root, cfg, split, CONTROL, domain)
                write_prediction(root, cfg, split, SELECTED, domain,
                                 order_for_topic=lambda t, d=domain: _desired_dev_order(d, t))
        # 合成冻结清单，便于校验 frozen_sha256
        _write_json(root / 'freeze/frozen.json', {
            'schema': 'top100-frozen-v1', 'selected': SELECTED,
            'config_sha': E.config_sha_for(cfg),
        })
    return SimpleNamespace(tmp_path=tmp_path, data_root=data_root, root=root,
                           source_root=source_root, cfg=cfg, cfg_path=cfg_path)


def _seal_dev(env: SimpleNamespace, methods=(CONTROL, SELECTED)) -> dict:
    return E.seal_predictions(env.root, env.cfg, list(methods), DOMAINS, split='dev')


# --------------------------------------------------------------------------- 测试 1：基线恢复与局部映射

def test_baseline_direct_order_shuffled_ties_ignores_old_order(tmp_path):
    source = tmp_path / 'source'
    path = source / 'oof/joint_rerank/bio.npz'
    path.parent.mkdir(parents=True)
    rng = np.random.default_rng(7)
    rows = []
    for i in range(3):
        s = rng.permutation(150).astype(np.float64)
        # 人为制造同分：第 5、9 列同分且足够高，进入前百；stable 应保留列 5 在前
        s[5] = s[9] = 200.0
        rows.append(s)
    scores = np.stack(rows)
    topics = np.asarray(['t0', 't1', 't2'], dtype='U')
    decoy_order = np.argsort(scores, axis=1, kind='stable')  # 升序诱饵，与正确相反
    np.savez(path, scores=scores.astype(np.float32), order=decoy_order.astype(np.int64),
             topics=topics)
    expected = np.argsort(-scores.astype(np.float32).astype(np.float64), axis=1, kind='stable')[:, :100]
    got = E.baseline_direct_order(source, 'train', 'bio', pool_size=150)
    assert got['topics'] == ['t0', 't1', 't2']
    np.testing.assert_array_equal(got['base_index'], expected)
    np.testing.assert_allclose(
        got['base_score'],
        np.take_along_axis(scores.astype(np.float32).astype(np.float64), expected, axis=1))
    # 旧 order 完全不同且未被使用
    assert not np.array_equal(got['base_index'], decoy_order[:, :100])
    # 同分稳定顺序：前百内 5 必须排在 9 前
    for row in got['base_index']:
        assert list(row).index(5) < list(row).index(9)
    # 局部下标映射与原候选列文档一致
    cfg = {'folds': {'n': 5}, 'candidate': {'pool_size': 150}}
    root = tmp_path / 'run'
    topic = 't0'
    base_index = got['base_index'][0:1]
    order_local = np.asarray([[7] + [i for i in range(100) if i != 7]], dtype=np.int64)
    order_pool = np.take_along_axis(base_index, order_local, axis=1)
    cand_ids = [f'bio_d{i:03d}' for i in range(150)]
    doc_ids = np.asarray([[cand_ids[int(j)] for j in base_index[0].tolist()]], dtype='U')
    base_score = got['base_score'][0:1]
    final_score = _final_score_from_order(order_local)
    out = root / 'oof/m/bio.npz'
    out.parent.mkdir(parents=True)
    np.savez(out, topics=np.asarray([topic], dtype='U'),
             conversation=np.asarray(['c0'], dtype='U'), turn=np.asarray([1]),
             fold=np.asarray([0]), base_index=base_index, doc_ids=doc_ids,
             base_score=base_score, final_score=final_score,
             order_local=order_local, order_pool=order_pool,
             movable_depth=np.int64(100))
    # 候选表用于原候选列再验证
    _write_candidates(root, 'bio', 'train', [])
    cand_path = root / 'shared/train/bio/candidates.jsonl'
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text('\n'.join(
        json.dumps({'topic': 't0', 'merged_rank': i + 1, 'doc_id': cand_ids[i],
                    'split': 'train', 'domain': 'bio', 'conversation': 'c0', 'turn': 1})
        for i in range(150)) + '\n', encoding='utf-8')
    loaded = E.load_prediction_npz(root, 'train', 'm', 'bio')
    # 最终顺序：原候选列 order_pool 对应文档 == doc_ids[order_local]
    final_docs = [cand_ids[int(order_pool[0, k])] for k in range(100)]
    assert final_docs == [str(x) for x in doc_ids[0, order_local[0]].tolist()]
    assert final_docs[0] == doc_ids[0, 7]
    assert loaded['order_pool'][0, 0] == order_pool[0, 0]


# --------------------------------------------------------------------------- 测试 2：NPZ / 头部边界校验

def _mini_arrays(order_rows: np.ndarray, movable=100, fold=0, n=None):
    order_rows = np.array(order_rows, dtype=np.int64, copy=True)
    n = n or order_rows.shape[0]
    base_index = np.tile(np.arange(100, dtype=np.int64), (n, 1))
    doc_ids = np.asarray([[f'doc{i:03d}' for i in range(100)] for _ in range(n)], dtype='U')
    base_score = np.tile(150.0 - np.arange(100, dtype=np.float64), (n, 1))
    final_score = _final_score_from_order(order_rows, active=movable)
    order_pool = np.take_along_axis(base_index, order_rows, axis=1)
    return {
        'topics': np.asarray([f't{i}' for i in range(n)], dtype='U'),
        'conversation': np.asarray([f'c{i}' for i in range(n)], dtype='U'),
        'turn': np.arange(1, n + 1, dtype=np.int64),
        'fold': np.full(n, fold, dtype=np.int64),
        'base_index': base_index,
        'doc_ids': doc_ids,
        'base_score': base_score,
        'final_score': final_score,
        'order_local': order_rows,
        'order_pool': order_pool,
        'movable_depth': np.int64(movable) if movable != 100 else np.full(n, movable, dtype=np.int64),
    }


def _write_mini(root: Path, split: str, arrays: dict, write_trec: bool = True) -> Path:
    base_dir = 'predictions' if split == 'dev' else 'oof'
    path = root / base_dir / 'm' / 'bio.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    if write_trec:
        final_docs = {}
        for i, topic in enumerate(arrays['topics'].tolist()):
            final_docs[topic] = [f'doc{int(arrays["order_pool"][i, k]):03d}' for k in range(100)]
        _write_trec(path.parent / 'bio.trec', list(arrays['topics']), final_docs, 'm')
    return path


def test_load_prediction_validation_and_head_boundary(tmp_path):
    train_root = tmp_path / 'train_root'
    ident = np.arange(100, dtype=np.int64)[None, :]
    head_order = np.asarray([list(range(29, -1, -1)) + list(range(30, 100))], dtype=np.int64)
    arr = _mini_arrays(head_order, movable=30)
    _write_mini(train_root, 'train', arr)
    loaded = E.load_prediction_npz(train_root, 'train', 'm', 'bio')
    assert isinstance(loaded['movable_depth'], np.ndarray)
    assert loaded['order_local'][0, 30:].tolist() == list(range(30, 100))

    # 全百篇允许跨 30 边界
    full_rev = np.asarray([list(range(99, -1, -1))], dtype=np.int64)
    root_full = tmp_path / 'full'
    _write_mini(root_full, 'train', _mini_arrays(full_rev, movable=100))
    loaded_full = E.load_prediction_npz(root_full, 'train', 'm', 'bio')
    assert loaded_full['order_local'][0, 0] == 99
    assert loaded_full['order_local'][0, 99] == 0

    # 头部组后 70 位改变 -> 拒绝
    root_bad_tail = tmp_path / 'bad_tail'
    arr_bad = _mini_arrays(head_order, movable=30)
    arr_bad['order_local'] = arr_bad['order_local'].copy()
    arr_bad['order_local'][0, 30], arr_bad['order_local'][0, 31] = (
        arr_bad['order_local'][0, 31], arr_bad['order_local'][0, 30])
    _write_mini(root_bad_tail, 'train', arr_bad)
    with pytest.raises(ValueError):
        E.load_prediction_npz(root_bad_tail, 'train', 'm', 'bio')

    # 各类损坏
    def corrupt(root_name, mutate):
        r = tmp_path / root_name
        a = _mini_arrays(ident, movable=100)
        mutate(a)
        _write_mini(r, 'train', a)
        return r

    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_perm', lambda a: a.__setitem__(
            'order_local', np.tile(np.r_[np.arange(99), 0].astype(np.int64), (1, 1)))), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_pool', lambda a: a.__setitem__(
            'order_pool', a['order_pool'].copy() + 0 if False else np.zeros_like(a['order_pool']))),
            'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_docs', lambda a: a.__setitem__(
            'doc_ids', np.asarray([['doc000'] * 100], dtype='U'))), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_missing', lambda a: a.pop('doc_ids')), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_nan', lambda a: a['final_score'].__setitem__(
            (0, 0), np.nan)), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_order_score', lambda a: a['order_local'].__setitem__(
            [0, 0, 0], 5)), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_md', lambda a: a.__setitem__(
            'movable_depth', np.full(1, 40, dtype=np.int64))), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_fold_train', lambda a: a.__setitem__(
            'fold', np.asarray([-1], dtype=np.int64))), 'train', 'm', 'bio')
    with pytest.raises(ValueError):
        E.load_prediction_npz(corrupt('bad_fold_train_hi', lambda a: a.__setitem__(
            'fold', np.asarray([5], dtype=np.int64))), 'train', 'm', 'bio')

    # 重复查询键
    def dup_keys(a):
        a['topics'] = np.asarray(['t0', 't0'], dtype='U')
        a['conversation'] = np.asarray(['c0', 'c0'], dtype='U')
        a['turn'] = np.asarray([1, 1], dtype=np.int64)
        for k in ('fold', 'base_index', 'doc_ids', 'base_score', 'final_score',
                  'order_local', 'order_pool', 'movable_depth'):
            a[k] = np.concatenate([a[k], a[k]], axis=0) if getattr(a[k], 'ndim', 0) > 0 else a[k]
    r = tmp_path / 'bad_dup'
    a = _mini_arrays(ident, movable=100)
    dup = _mini_arrays(ident, movable=100)
    dup_arr = {
        'topics': np.asarray(['t0', 't0'], dtype='U'),
        'conversation': np.asarray(['c0', 'c0'], dtype='U'),
        'turn': np.asarray([1, 1], dtype=np.int64),
        'fold': np.asarray([0, 0], dtype=np.int64),
        'base_index': np.repeat(ident, 2, axis=0),
        'doc_ids': np.repeat(dup['doc_ids'], 2, axis=0),
        'base_score': np.repeat(dup['base_score'], 2, axis=0),
        'final_score': np.repeat(dup['final_score'], 2, axis=0),
        'order_local': np.repeat(ident, 2, axis=0),
        'order_pool': np.repeat(ident, 2, axis=0),
        'movable_depth': np.int64(100),
    }
    _write_mini(r, 'train', dup_arr)
    with pytest.raises(ValueError):
        E.load_prediction_npz(r, 'train', 'm', 'bio')

    # meta 的 split/domain/method 一致性
    r_meta = tmp_path / 'bad_meta'
    _write_mini(r_meta, 'train', _mini_arrays(ident, movable=100))
    _write_json(r_meta / 'oof/m/bio.meta.json', {'split': 'dev', 'domain': 'bio', 'method_id': 'm'})
    with pytest.raises(ValueError):
        E.load_prediction_npz(r_meta, 'train', 'm', 'bio')

    # Dev fold 必须 -1，且 TREC 严格校验
    dev_root = tmp_path / 'dev_root'
    _write_mini(dev_root, 'dev', _mini_arrays(ident, movable=100, fold=-1))
    E.load_prediction_npz(dev_root, 'dev', 'm', 'bio')
    dev_bad_fold = tmp_path / 'dev_bad_fold'
    _write_mini(dev_bad_fold, 'dev', _mini_arrays(ident, movable=100, fold=0))
    with pytest.raises(ValueError):
        E.load_prediction_npz(dev_bad_fold, 'dev', 'm', 'bio')

    for name, trec_mut in (
        ('trec_score', lambda lines: lines[:1] + ['t0 Q0 doc001 2 99.5 m'] + lines[2:]),
        ('trec_rank', lambda lines: lines[:1] + ['t0 Q0 doc001 3 98 m'] + lines[2:]),
        ('trec_rows', lambda lines: lines[:-1]),
        ('trec_doc', lambda lines: ['t0 Q0 doc999 1 100 m'] + lines[1:]),
        ('trec_dup_doc', lambda lines: lines[:1] + ['t0 Q0 doc000 2 99 m'] + lines[2:]),
    ):
        r = tmp_path / name
        _write_mini(r, 'dev', _mini_arrays(ident, movable=100, fold=-1))
        p = r / 'predictions/m/bio.trec'
        lines = p.read_text(encoding='utf-8').splitlines()
        p.write_text('\n'.join(trec_mut(lines)) + '\n', encoding='utf-8')
        with pytest.raises(ValueError):
            E.load_prediction_npz(r, 'dev', 'm', 'bio')


# --------------------------------------------------------------------------- 测试 3：封存与拒绝

def _unlock(path: Path) -> None:
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


def test_seal_verify_rejections_and_unsealed_dev(tmp_path):
    env = build_env(tmp_path)
    # 未封存时请求 Dev 评测：必须先报错且不产生标签开放记录
    with pytest.raises(RuntimeError):
        E.evaluate_dev(env.root, env.cfg, [CONTROL, SELECTED], source_root=env.source_root,
                       bootstrap_repeats=10, permutation_repeats=10, seed=42, write=True)
    assert not (env.root / 'audit/label_opening.json').exists()
    assert E.verify_seal(env.root, env.cfg, [CONTROL, SELECTED], DOMAINS, require=False) is None

    seal = _seal_dev(env)
    assert seal['schema'] == E.SEAL_SCHEMA
    assert set(seal['methods']) == {CONTROL, SELECTED}
    assert len(seal['files'][CONTROL]) == 2 * len(DOMAINS)
    seal_path = env.root / 'predictions/sealed.json'
    assert stat.S_IMODE(seal_path.stat().st_mode) == 0o444
    verified = E.verify_seal(env.root, env.cfg, [CONTROL, SELECTED])
    assert verified is not None
    assert E.verify_seal(env.root, env.cfg, None) is not None  # methods=None 从 seal 反推
    # 已存在时 seal_predictions 转 verify_seal
    again = E.seal_predictions(env.root, env.cfg, [CONTROL, SELECTED], DOMAINS)
    assert again['schema'] == E.SEAL_SCHEMA
    # 预期域必须与冻结配置一致
    with pytest.raises(ValueError):
        E.verify_seal(env.root, env.cfg, [CONTROL, SELECTED], domains=['big'])

    def clone(name):
        dst = tmp_path / name
        shutil.copytree(env.root, dst)
        return dst

    # 缺失文件
    r = clone('missing_file')
    (r / 'predictions/direct_fusion/small.npz').unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # 缺域（清单中少了 small 的两个文件）
    r = clone('missing_domain')
    sp = r / 'predictions/sealed.json'
    _unlock(sp)
    data = json.loads(sp.read_text(encoding='utf-8'))
    data['files'][CONTROL].pop('small.npz')
    data['files'][CONTROL].pop('small.trec')
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # 多域文件
    r = clone('extra_domain')
    sp = r / 'predictions/sealed.json'
    _unlock(sp)
    data = json.loads(sp.read_text(encoding='utf-8'))
    any_rec = next(iter(data['files'][CONTROL].values()))
    data['files'][CONTROL]['extra.npz'] = dict(any_rec)
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # 空清单
    r = clone('empty_files')
    sp = r / 'predictions/sealed.json'
    _unlock(sp)
    data = json.loads(sp.read_text(encoding='utf-8'))
    data['files'][CONTROL] = {}
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # 哈希 / 大小不符
    r = clone('bad_hash')
    p = r / 'predictions/direct_fusion/big.npz'
    p.write_bytes(p.read_bytes() + b'x')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    r = clone('bad_size')
    sp = r / 'predictions/sealed.json'
    _unlock(sp)
    data = json.loads(sp.read_text(encoding='utf-8'))
    data['files'][CONTROL]['big.npz']['bytes'] += 1
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # frozen_sha256 / config_sha 校验
    r = clone('bad_frozen')
    _write_json(r / 'freeze/frozen.json', {'schema': 'changed'})
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    r = clone('bad_cfgsha')
    sp = r / 'predictions/sealed.json'
    _unlock(sp)
    data = json.loads(sp.read_text(encoding='utf-8'))
    data['config_sha'] = '0' * 64
    sp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        E.verify_seal(r, env.cfg, [CONTROL, SELECTED])

    # 未封存请求 Dev 标签
    r = clone('unsealed')
    _unlock(r / 'predictions/sealed.json')
    (r / 'predictions/sealed.json').unlink()
    with pytest.raises(RuntimeError):
        E.evaluate_dev(r, env.cfg, [CONTROL, SELECTED], source_root=env.source_root,
                       bootstrap_repeats=10, permutation_repeats=10, seed=42, write=False)


# --------------------------------------------------------------------------- 测试 4：Dev 独立评测

def test_evaluate_dev_sealed_success_and_independent_recompute(tmp_path):
    env = build_env(tmp_path)
    _seal_dev(env)
    res = E.evaluate_dev(
        env.root, env.cfg, [CONTROL, SELECTED], source_root=env.source_root,
        bootstrap_repeats=300, permutation_repeats=300, seed=42, write=True)
    assert res['methods_order'] == [CONTROL, SELECTED]
    assert res['expected']['dev_turns'] == 7
    assert res['expected']['dev_conversations'] == 3
    assert res['expected']['domains'] == 2
    assert res['recall100_consistency']['passed'] is True
    assert res['recall100_assertion']['passed'] is True
    assert res['independent_check']['passed'] is True
    assert res['independent_check']['tolerance'] == E.TOLERANCE
    assert res['label_opened_utc']
    # 独立评测与 per-turn 文件
    for name in ('dev_eval.json', 'independent_eval.json', 'dev_per_turn.json',
                 'per_turn_metrics.json', 'label_opening.json'):
        assert (env.root / 'audit' / name).is_file()
    lo = json.loads((env.root / 'audit/label_opening.json').read_text(encoding='utf-8'))
    assert lo['label_opened_utc'] == res['label_opened_utc']
    assert lo['sealed_sha256'] == E.sha256_file(env.root / 'predictions/sealed.json')
    assert (env.root / 'predictions/sealed.json').stat().st_size > 0

    # 逐轮手算与固定前百校验
    pt = json.loads((env.root / 'audit/dev_per_turn.json').read_text(encoding='utf-8'))
    key = 'big|b1_turn_1'
    ct, ns = pt[CONTROL][key], pt[SELECTED][key]
    assert ct['R'] == 1 and ct['H10'] == 0 and ct['H100'] == 1 and ct['H150'] == 1
    assert ct['ndcg10'] == pytest.approx(0.0)
    assert ct['mrr100'] == pytest.approx(1.0 / 15.0)
    assert ct['recall100'] == pytest.approx(1.0)
    assert ns['H10'] == 1 and ns['H100'] == 1 and ns['H150'] == 1
    assert ns['ndcg10'] == pytest.approx(1.0)
    assert ns['mrr100'] == pytest.approx(1.0)
    assert ns['recall100'] == pytest.approx(1.0)
    assert ns['u10'] == pytest.approx(1.0)
    assert ns['within10_gap'] == pytest.approx(0.0)
    assert ns['positive_final_ranks'] == {f'big_d014': 1}
    assert ns['entered_top10_from']['11-30'] == 1
    # R=3 且含池外正例：H150=2, candidate_missing>0
    k3 = 'big|b1_turn_3'
    assert pt[CONTROL][k3]['R'] == 3
    assert pt[CONTROL][k3]['H150'] == 2
    assert pt[CONTROL][k3]['H100'] == 2
    assert pt[CONTROL][k3]['candidate_missing'] > 0.2
    assert pt[CONTROL][k3]['cutoff_gap'] == pytest.approx(0.0)
    # 每个方法逐轮 Recall@100 完全一致
    for topic_key, ce in pt[CONTROL].items():
        assert pt[SELECTED][topic_key]['recall100'] == pytest.approx(ce['recall100'], abs=1e-9)

    # 域内轮平均再 11/多域等权宏平均：不是直接跨轮池化
    for m in (CONTROL, SELECTED):
        rec = res['methods'][m]
        for metric in ('ndcg10', 'mrr100', 'recall100'):
            macro = float(np.mean([rec['per_domain'][d][metric] for d in DOMAINS]))
            assert rec['metrics'][metric] == pytest.approx(macro, abs=1e-12)
        pooled = float(np.mean([e['ndcg10'] for e in pt[m].values()]))
        assert abs(rec['metrics']['ndcg10'] - pooled) > 1e-6  # big=6 轮、small=1 轮，宏平均不等池化

    comp = res['comparison']
    gd = comp['gain_decomposition']
    assert comp['top1']['corrected'] == 4
    assert comp['top1']['misranked'] == 1
    assert gd['entered_top10_total'] == 4
    assert gd['entered_top10_from'] == {'11-30': 3, '31-100': 1, 'other': 0}
    assert gd['left_top10_total'] == 1
    assert gd['left_top10_to'] == {'11-30': 1, '31-100': 0, 'other': 0}
    assert abs(gd['identity_residual']) < 1e-9
    assert gd['delta_ndcg10'] == pytest.approx(
        gd['delta_u10'] + gd['within10_gap_reduction'], abs=1e-9)
    # 分域：small 改善，big 同时含改善与退化的轮次但整体可降
    assert comp['per_domain']['small']['status'] == 'improved'
    assert comp['per_domain']['big']['status'] in ('improved', 'degraded', 'unchanged')
    for d in DOMAINS:
        row = comp['per_domain'][d]
        assert abs(row['identity_residual']) < 1e-9

    boot = res['bootstrap']['pairs'][f'{CONTROL}__vs__{SELECTED}']
    assert boot['point'] == pytest.approx(comp['delta']['ndcg10'], abs=1e-12)
    assert boot['ci95'][0] <= boot['ci95'][1]
    perm = res['permutation_holm']['pairs'][f'{CONTROL}__vs__{SELECTED}']
    assert perm['placeholder'] is False
    assert 0.0 < perm['p_value'] <= 1.0
    assert perm['holm_adjusted_p'] == pytest.approx(perm['p_value'])
    assert res['permutation_holm']['n_pairs'] == 1
    assert perm['observed_diff'] == pytest.approx(comp['delta']['ndcg10'], abs=1e-9)

    # 方法集限制与选择记录一致性
    with pytest.raises(ValueError):
        E.evaluate_dev(env.root, env.cfg, [CONTROL, SELECTED, 'first_hit'],
                       source_root=env.source_root, bootstrap_repeats=10,
                       permutation_repeats=10, seed=42, write=False)
    with pytest.raises(ValueError):
        E.evaluate_dev(env.root, env.cfg, [SELECTED], source_root=env.source_root,
                       bootstrap_repeats=10, permutation_repeats=10, seed=42, write=False)
    _write_json(env.root / 'oof/selection.json', {
        'schema': E.SELECTION_SCHEMA, 'selected': 'first_hit', 'stop': False,
        'evaluate_dev': True,
    })
    with pytest.raises(ValueError):
        E.evaluate_dev(env.root, env.cfg, [CONTROL, SELECTED], source_root=env.source_root,
                       bootstrap_repeats=10, permutation_repeats=10, seed=42, write=False)


# --------------------------------------------------------------------------- 测试 5：对话级重采样与置换

def _record_from_values(entries, domains, metric='ndcg10'):
    """entries: list of (domain, conversation, topic, value)。"""
    per_turn = {}
    by_domain = {d: [] for d in domains}
    for idx, (domain, conv, topic, value) in enumerate(entries):
        entry = {
            'domain': domain, 'conversation': conv, 'topic': topic, 'turn': idx + 1,
            'is_first_turn': idx == 0, 'mrr100': 0.0, 'recip_rank': 0.0,
            'top1_hit': 0.0, 'recall100': 0.0,
            'u10': 0.0, 'u100': 0.0, 'u150': 0.0,
            'within10_gap': 0.0, 'deep100_gap': 0.0, 'cutoff_gap': 0.0,
            'candidate_missing': 0.0, 'top1_rel': False,
            'positive_base_ranks': {}, 'positive_final_ranks': {},
            'entered_top10_from': {'11-30': 0, '31-100': 0, 'other': 0},
            'left_top10_to': {'11-30': 0, '31-100': 0, 'other': 0},
        }
        entry[metric] = float(value)
        entry['ndcg10'] = float(value)
        per_turn[E._turn_key(domain, topic)] = entry
        by_domain[domain].append(entry)
    per_domain = {}
    for d in domains:
        items = by_domain[d]
        row = {'turns': len(items)}
        for k in E.MACRO_KEYS:
            row[k] = float(np.mean([float(e.get(k, 0.0)) for e in items])) if items else 0.0
        per_domain[d] = row
    metrics = {k: float(np.mean([per_domain[d][k] for d in domains])) for k in E.MACRO_KEYS}
    metrics['turns'] = len(entries)
    return {
        'metrics': metrics, 'macro': dict(metrics), 'per_domain': per_domain,
        'groups': {}, 'per_turn': per_turn,
    }


def _manual_conversation_bootstrap(per_method, methods, metric, cfg, repeats, seed):
    domains = cfg['domains']
    layouts = {}
    base = methods[0]
    for domain in domains:
        base_entries = [e for e in per_method[base]['per_turn'].values() if e['domain'] == domain]
        convs = sorted({e['conversation'] for e in base_entries})
        cidx = {c: i for i, c in enumerate(convs)}
        counts = np.zeros(len(convs), dtype=np.float64)
        for e in base_entries:
            counts[cidx[e['conversation']]] += 1.0
        sums = {m: np.zeros(len(convs), dtype=np.float64) for m in methods}
        for m in methods:
            for e in per_method[m]['per_turn'].values():
                if e['domain'] == domain:
                    sums[m][cidx[e['conversation']]] += float(e[metric])
        layouts[domain] = (counts, sums)
    rng = np.random.default_rng(seed)
    draws = {m: np.zeros(repeats, dtype=np.float64) for m in methods}
    for domain in domains:
        counts, sums = layouts[domain]
        n = len(counts)
        cd = rng.multinomial(n, np.ones(n) / n, size=repeats).astype(np.float64)
        denom = cd @ counts
        for m in methods:
            draws[m] += ((cd @ sums[m]) / denom) / len(domains)
    return draws


def _manual_permutation(per_method, old, new, metric, cfg, repeats, seed):
    domains = cfg['domains']
    rng = np.random.default_rng(seed)
    perm = np.zeros(repeats, dtype=np.float64)
    obs_parts = []
    for domain in domains:
        old_entries = {k: e for k, e in per_method[old]['per_turn'].items() if e['domain'] == domain}
        new_entries = {k: e for k, e in per_method[new]['per_turn'].items() if e['domain'] == domain}
        convs = sorted({e['conversation'] for e in old_entries.values()})
        cidx = {c: i for i, c in enumerate(convs)}
        arr = np.zeros(len(convs), dtype=np.float64)
        for k, oe in old_entries.items():
            ne = new_entries[k]
            arr[cidx[oe['conversation']]] += float(ne[metric]) - float(oe[metric])
        turns = len(old_entries)
        obs_parts.append(float(arr.sum()) / turns)
        signs = rng.integers(0, 2, size=(repeats, len(arr)), dtype=np.int8) * 2 - 1
        perm += (signs.astype(np.float64) @ arr) / turns
    perm /= len(domains)
    obs = float(np.mean(obs_parts))
    p = (1.0 + int(np.sum(np.abs(perm) >= abs(obs) - 1e-12))) / (repeats + 1.0)
    return obs, p


def test_bootstrap_and_permutation_use_whole_conversations(tmp_path):
    cfg = {
        'domains': ['large', 'small'], 'folds': {'n': 5},
        'methods': [{'id': m, 'name': m} for m in E.METHOD_IDS],
    }
    # 大小悬殊域 + 不同长度对话；large: convA 3 轮, convB 1 轮；small: convC 2 轮
    ctrl_entries = [
        ('large', 'A', 'la1', 0.2), ('large', 'A', 'la2', 0.4), ('large', 'A', 'la3', 0.6),
        ('large', 'B', 'lb1', 0.0),
        ('small', 'C', 'sc1', 0.5), ('small', 'C', 'sc2', 0.1),
    ]
    new_entries = [
        ('large', 'A', 'la1', 0.4), ('large', 'A', 'la2', 0.4), ('large', 'A', 'la3', 0.4),
        ('large', 'B', 'lb1', 0.2),
        ('small', 'C', 'sc1', 0.5), ('small', 'C', 'sc2', 0.3),
    ]
    control = _record_from_values(ctrl_entries, ['large', 'small'])
    new = _record_from_values(new_entries, ['large', 'small'])
    # 手动确认宏平均(按域等权)与池化不同
    assert control['metrics']['ndcg10'] == pytest.approx(0.3)
    assert new['metrics']['ndcg10'] == pytest.approx(0.375)
    pooled_delta = float(np.mean([e[3] for e in new_entries])
                         - np.mean([e[3] for e in ctrl_entries]))
    assert abs(pooled_delta - 0.075) > 1e-6

    per_method = {CONTROL: control, 'new': new}
    repeats, seed = 500, 42
    boot = E.paired_bootstrap(per_method, [(CONTROL, 'new')], 'train', cfg,
                              repeats=repeats, seed=seed)
    pair = boot['pairs'][f'{CONTROL}__vs__new']
    assert pair['point'] == pytest.approx(0.075, abs=1e-12)
    draws = _manual_conversation_bootstrap(per_method, [CONTROL, 'new'], 'ndcg10',
                                           cfg, repeats, seed)
    diff = draws['new'] - draws[CONTROL]
    assert pair['ci95'][0] == pytest.approx(float(np.percentile(diff, 2.5)), abs=1e-12)
    assert pair['ci95'][1] == pytest.approx(float(np.percentile(diff, 97.5)), abs=1e-12)
    # 同一对话内每轮一起重采样：如果错误按轮重采样，下面的确定性手动复算不会一致
    assert boot['methods']['new']['ci95'][0] == pytest.approx(
        float(np.percentile(draws['new'], 2.5)), abs=1e-12)

    perm = E.paired_permutation_holm(per_method, [(CONTROL, 'new')], 'train', cfg,
                                     repeats=repeats, seed=seed)
    prow = perm['pairs'][f'{CONTROL}__vs__new']
    exp_obs, exp_p = _manual_permutation(per_method, CONTROL, 'new', 'ndcg10',
                                         cfg, repeats, seed)
    assert prow['observed_diff'] == pytest.approx(exp_obs, abs=1e-12)
    assert prow['observed_diff'] == pytest.approx(0.075, abs=1e-12)
    assert prow['p_value'] == pytest.approx(exp_p, abs=1e-15)
    assert prow['seed_used'] == seed

    # 对话内正负抵消：整段对话翻转 -> 观测差为 0、p=1（若按轮翻转不会恒为 0）
    cfg2 = {'domains': ['d1'], 'folds': {'n': 5},
            'methods': [{'id': m, 'name': m} for m in E.METHOD_IDS]}
    z = _record_from_values([('d1', 'c', 't1', 0.0), ('d1', 'c', 't2', 0.0)], ['d1'])
    cancel = _record_from_values([('d1', 'c', 't1', 0.5), ('d1', 'c', 't2', -0.5)], ['d1'])
    cancel['metrics']['ndcg10'] = 0.0  # 对话内和为 0；域均值与点估计保持一致
    cancel['per_domain']['d1']['ndcg10'] = 0.0
    cancel['metrics']['mrr100'] = cancel['per_domain']['d1']['mrr100'] = 0.0
    # 为使宏平均与逐轮布局一致，按实现约定用逐轮均值 0（上面两条和为零）
    res = E.paired_permutation_holm({CONTROL: z, 'new': cancel}, [(CONTROL, 'new')],
                                    'train', cfg2, repeats=100, seed=42)
    row = res['pairs'][f'{CONTROL}__vs__new']
    assert row['observed_diff'] == pytest.approx(0.0)
    assert row['p_value'] == pytest.approx(1.0)


# --------------------------------------------------------------------------- 测试 6：选择规则与 p=1 占位

def _sel_cfg(**overrides):
    cfg = {
        'domains': ['d1'],
        'folds': {'n': 5},
        'methods': [{'id': m, 'name': E.METHOD_NAMES_ZH[m]} for m in E.METHOD_IDS],
        'selection': {
            'min_macro_diff': 0.003, 'min_positive_folds': 3,
            'tie_tolerance': 0.001, 'alpha': 0.05,
        },
    }
    cfg.update(overrides)
    return cfg


def _rec(oof, folds=None, complete=True, **extra):
    rec = {
        'complete': complete,
        'oof_ndcg': oof,
        'oof_mrr': 0.5,
        'oof_top1': 0.4,
        'per_fold_ndcg': [oof] * 5 if folds is None else folds,
        'folds_completed': 5 if complete else None,
    }
    rec.update(extra)
    return rec


def test_select_method_thresholds_and_fold_gate():
    cfg = _sel_cfg()
    records = {
        CONTROL: _rec(0.70, [0.70] * 5),
        'discount_pair': _rec(0.7035, [0.704, 0.704, 0.703, 0.703, 0.703]),
        'first_hit': _rec(0.7029, [0.7029] * 5),
        'query_only': _rec(0.7030, [0.703] * 5),
        'current_chunk': _rec(0.71, [0.71, 0.71, 0.70, 0.695, 0.695]),
        'author_prompt': _rec(0.99, [0.99] * 5, complete=False,
                              failure_reason='timeout', status='failed'),
    }
    res = E.select_method(records, cfg)
    assert res['schema'] == E.SELECTION_SCHEMA
    assert set(res['eligible']) == {'discount_pair', 'query_only'}
    assert res['qualifying'] == res['eligible']
    assert res['selected'] == 'discount_pair'
    assert res['selected_method'] == 'discount_pair'
    assert res['stop'] is False and res['evaluate_dev'] is True
    assert res['gate']['results']['first_hit']['gate_pass'] is False
    assert 'macro_diff' in res['gate']['results']['first_hit']['ineligible_reason']
    assert res['gate']['results']['current_chunk']['gate_pass'] is False
    assert res['gate']['results']['current_chunk']['positive_folds'] == 2
    assert 'positive_folds' in res['gate']['results']['current_chunk']['ineligible_reason']
    # 未完成方法不补估计值、不参选
    bad = res['methods']['author_prompt']
    assert bad['complete'] is False and bad['oof_ndcg'] is None
    assert bad['gate_pass'] is False
    assert res['methods']['first_hit']['positive_folds'] == 5
    # 与阈值恰好相等（0.003）应通过
    assert res['gate']['results']['query_only']['gate_pass'] is True
    # 近似并列：discount_pair 0.7035 vs query_only 0.7030 差 0.0005；前向次数 discount_pair=0 更少
    assert res['tie_break']['criterion'] == 'forward_pairs'
    near_ids = [r['method_id'] for r in res['near_tie']]
    assert near_ids == ['discount_pair', 'query_only']
    assert res['tie_analysis']['criterion'] == 'forward_pairs'


def test_select_method_tie_break_forward_seconds_and_table_order():
    cfg = _sel_cfg()
    # 最高 OOF 的 discount_pair 前向更多；差距 <=0.001 的 query_only 更便宜 -> 入选
    base = {
        CONTROL: _rec(0.70, [0.70] * 5),
        'discount_pair': _rec(0.7100, [0.7100] * 5, forward_pairs=253560, inference_seconds=100),
        'query_only': _rec(0.7095, [0.7095] * 5, forward_pairs=63390, inference_seconds=200),
        'evidence_mean': _rec(0.7089, [0.7089] * 5, forward_pairs=1000, inference_seconds=10),
    }
    res = E.select_method(base, cfg)
    assert res['selected'] == 'query_only'
    assert res['best_oof']['method_id'] == 'discount_pair'
    assert res['tie_break']['criterion'] == 'forward_pairs'
    assert [r['method_id'] for r in res['near_tie']] == ['discount_pair', 'query_only']
    # 差距 0.0011 > 0.001 的 evidence_mean 即使更便宜也不进入近似并列
    assert base['discount_pair']['per_fold_ndcg'][0] - base['evidence_mean']['per_fold_ndcg'][0] > 0.001

    # 前向次数相同 -> 比实测推理耗时
    rec2 = {
        CONTROL: _rec(0.70, [0.70] * 5),
        'discount_pair': _rec(0.7100, [0.7100] * 5, forward_pairs=1000, inference_seconds=100),
        'query_only': _rec(0.7095, [0.7095] * 5, forward_pairs=1000, inference_seconds=50),
    }
    res2 = E.select_method(rec2, cfg)
    assert res2['selected'] == 'query_only'
    assert res2['tie_break']['criterion'] == 'inference_seconds'

    # 前向次数与耗时均相同 -> 表格顺序
    rec3 = {
        CONTROL: _rec(0.70, [0.70] * 5),
        'discount_pair': _rec(0.7100, [0.7100] * 5, forward_pairs=1000, inference_seconds=100),
        'query_only': _rec(0.7095, [0.7095] * 5, forward_pairs=1000, inference_seconds=100),
    }
    res3 = E.select_method(rec3, cfg)
    assert res3['selected'] == 'discount_pair'
    assert res3['tie_break']['criterion'] == 'table_order'

    # 兼容编排层输入：cost 嵌套、metrics.macro、folds_completed
    rec4 = {
        'methods': {
            CONTROL: {'complete': True, 'metrics': {'macro': {'ndcg10': 0.70}},
                      'per_fold': [0.70] * 5, 'folds_completed': 5},
            'discount_pair': {
                'complete': True, 'metrics': {'macro': {'ndcg10': 0.708}},
                'per_fold': [{'ndcg10': 0.708}] * 5,
                'cost': {'forward_pairs': 123, 'inference_seconds': 5},
                'folds_completed': 5,
            },
        }
    }
    res4 = E.select_method(rec4, cfg, control_id=CONTROL, methods=E.METHOD_IDS)
    assert res4['selected'] == 'discount_pair'
    assert res4['methods']['discount_pair']['forward_pairs'] == 123
    assert res4['methods']['discount_pair']['completed_folds'] == 5
    assert res4['methods']['discount_pair']['inference_seconds'] == 5


def test_select_method_no_eligible_stops_and_does_not_evaluate_dev():
    cfg = _sel_cfg()
    records = {CONTROL: _rec(0.70, [0.70] * 5)}
    for i, m in enumerate(E.METHOD_IDS):
        records[m] = _rec(0.701 + 0.0001 * i, [0.701 + 0.0001 * i] * 5)
    res = E.select_method(records, cfg)
    assert res['selected'] is None
    assert res['selected_method'] is None
    assert res['stop'] is True
    assert res['evaluate_dev'] is False
    assert res['eligible'] == []
    assert 'may' not in ''.join(res['notes']).lower()
    assert any('不评 Dev' in n for n in res['notes'])

    # 对照缺失 -> 全部不参选并报错
    res_no_ctrl = E.select_method({'discount_pair': _rec(0.8)}, cfg)
    assert res_no_ctrl['selected'] is None
    assert res_no_ctrl['error']
    assert res_no_ctrl['stop'] is True


def test_paired_permutation_holm_placeholder_p_one_and_all_pairs():
    cfg = _sel_cfg(domains=['d1', 'd2'])
    ctrl = _record_from_values([
        ('d1', 'c1', 't1', 0.5), ('d1', 'c1', 't2', 0.5), ('d2', 'c2', 't3', 0.5),
    ], ['d1', 'd2'])
    good = _record_from_values([
        ('d1', 'c1', 't1', 0.6), ('d1', 'c1', 't2', 0.5), ('d2', 'c2', 't3', 0.5),
    ], ['d1', 'd2'])
    other = _record_from_values([
        ('d1', 'c1', 't1', 0.7), ('d1', 'c1', 't2', 0.5), ('d2', 'c2', 't3', 0.4),
    ], ['d1', 'd2'])
    assert ctrl['metrics']['ndcg10'] == pytest.approx(0.5)
    assert good['metrics']['ndcg10'] == pytest.approx(0.525)
    res = E.paired_permutation_holm({CONTROL: ctrl, 'discount_pair': good},
                                    None, 'train', cfg, repeats=200, seed=42)
    assert res['n_pairs'] == 10
    assert res['seed_fixed'] == 42
    pairs = res['pairs']
    assert set(pairs) == {f'{CONTROL}__vs__{m}' for m in E.METHOD_IDS}
    gp = pairs[f'{CONTROL}__vs__discount_pair']
    assert gp['placeholder'] is False
    assert gp['observed_diff'] == pytest.approx(0.025)
    assert gp['seed_used'] == 42
    for m in E.METHOD_IDS:
        key = f'{CONTROL}__vs__{m}'
        if m != 'discount_pair':
            assert pairs[key]['placeholder'] is True
            assert pairs[key]['p_value'] == 1.0
            assert pairs[key]['holm_adjusted_p'] == 1.0
            assert pairs[key]['significant_0.05'] is False
    # 手动核对 Holm 校正（m=10）
    pvals = [(k, v['p_value']) for k, v in pairs.items()]
    order = sorted(pvals, key=lambda kv: (kv[1], list(pairs).index(kv[0])))
    running = 0.0
    for rank, (k, p) in enumerate(order):
        adj = min(1.0, p * (len(order) - rank))
        running = max(running, adj)
        assert pairs[k]['holm_adjusted_p'] == pytest.approx(running)
        assert pairs[k]['significant_0.05'] == (running < 0.05)

    # all_pairs + completed_methods 兜底
    res2 = E.paired_permutation_holm(
        {CONTROL: ctrl, 'discount_pair': good, 'first_hit': other},
        [(CONTROL, 'discount_pair'), (CONTROL, 'first_hit')],
        'train', cfg, repeats=100, seed=42,
        all_pairs=[(CONTROL, m) for m in E.METHOD_IDS],
        completed_methods={CONTROL, 'discount_pair'},
    )
    assert res2['n_pairs'] == 10
    assert res2['pairs'][f'{CONTROL}__vs__discount_pair']['placeholder'] is False
    assert res2['pairs'][f'{CONTROL}__vs__first_hit']['placeholder'] is True
    assert res2['pairs'][f'{CONTROL}__vs__first_hit']['reason'] == 'not_in_completed_methods'
    assert res2['pairs'][f'{CONTROL}__vs__first_hit']['p_value'] == 1.0


# --------------------------------------------------------------------------- 测试 7：Recall 一致性与增益分解

def test_recall100_consistency_assertion():
    ctrl = {'per_turn': {'d|t': {'recall100': 0.5}}}
    good = {'per_turn': {'d|t': {'recall100': 0.5}}}
    bad = {'per_turn': {'d|t': {'recall100': 0.4}}}
    assert E.assert_recall100_consistent({CONTROL: ctrl, 'good': good}) == 1
    with pytest.raises(AssertionError):
        E.assert_recall100_consistent({CONTROL: ctrl, 'bad': bad})
    with pytest.raises(AssertionError):
        E.assert_recall100_consistent({'bad': bad})  # 缺少对照


def _custom_record(entries, domains):
    per_turn = {}
    by_domain = {d: [] for d in domains}
    for e in entries:
        per_turn[E._turn_key(e['domain'], e['topic'])] = e
        by_domain[e['domain']].append(e)
    per_domain = {}
    for d in domains:
        items = by_domain[d]
        row = {'turns': len(items), 'zero_score_turns': 0, 'perfect_score_turns': 0}
        for k in E.MACRO_KEYS:
            row[k] = float(np.mean([float(e[k]) for e in items])) if items else 0.0
        per_domain[d] = row
    metrics = {k: float(np.mean([per_domain[d][k] for d in domains])) for k in E.MACRO_KEYS}
    metrics['turns'] = len(entries)
    metrics['zero_score_turns'] = 0
    metrics['perfect_score_turns'] = 0
    return {'metrics': metrics, 'macro': dict(metrics), 'per_domain': per_domain,
            'groups': {}, 'per_turn': per_turn}


def test_gain_decomposition_delta_u10_plus_gap_equals_total():
    def _ideal(r):
        return sum(1.0 / math.log2(i + 1) for i in range(1, min(r, 10) + 1))

    # t1: R=3；旧正例名次 3/15/35 -> 新 3/1/2（11-30 与 31-100 各升入一个）
    # t2: R=1；旧正例名次 1 -> 新名次 12（掉出前十且误降第一）
    d3, d2, d1 = _ideal(3), _ideal(2), _ideal(1)
    c1_ndcg = (1.0 / math.log2(3 + 1)) / d3
    c1_u10 = d1 / d3
    c1_gap = c1_u10 - c1_ndcg
    c2_ndcg, c2_u10, c2_gap = 1.0, 1.0, 0.0
    n1_ndcg, n1_u10, n1_gap = 1.0, 1.0, 0.0
    n2_ndcg, n2_u10, n2_gap = 0.0, 0.0, 0.0

    def _entry(topic, R, ndcg, u10, gap, top1, ranks):
        return {
            'domain': 'd', 'conversation': 'c', 'turn': 1, 'topic': topic,
            'is_first_turn': topic == 't1', 'R': R, 'H10': 0, 'H100': 0, 'H150': 0,
            'ndcg10': ndcg, 'mrr100': 0.0, 'recip_rank': 0.0, 'top1_hit': 1.0 if top1 else 0.0,
            'recall100': 0.0, 'u10': u10, 'u100': u10, 'u150': u10,
            'within10_gap': gap, 'deep100_gap': 0.0, 'cutoff_gap': 0.0,
            'candidate_missing': 0.0, 'top1_rel': top1,
            'positive_base_ranks': {}, 'positive_final_ranks': ranks,
            'entered_top10_from': {'11-30': 0, '31-100': 0, 'other': 0},
            'left_top10_to': {'11-30': 0, '31-100': 0, 'other': 0},
        }

    old = _custom_record([
        _entry('t1', 3, c1_ndcg, c1_u10, c1_gap, False, {'a': 3, 'b': 15, 'c': 35}),
        _entry('t2', 1, c2_ndcg, c2_u10, c2_gap, True, {'q': 1}),
    ], ['d'])
    new = _custom_record([
        _entry('t1', 3, n1_ndcg, n1_u10, n1_gap, True, {'a': 3, 'b': 1, 'c': 2}),
        _entry('t2', 1, n2_ndcg, n2_u10, n2_gap, False, {'q': 12}),
    ], ['d'])
    comp = E.compare_pair({CONTROL: old, 'new': new}, CONTROL, 'new', 'dev',
                          {'domains': ['d']})
    gd = comp['gain_decomposition']
    assert gd['delta_ndcg10'] == pytest.approx(comp['delta']['ndcg10'])
    assert gd['delta_u10'] == pytest.approx(0.5 * ((n1_u10 - c1_u10) + (n2_u10 - c2_u10)))
    assert gd['within10_gap_reduction'] == pytest.approx(0.5 * ((c1_gap - n1_gap) + (c2_gap - n2_gap)))
    assert gd['delta_ndcg10'] == pytest.approx(
        gd['delta_u10'] + gd['within10_gap_reduction'], abs=1e-12)
    assert gd['delta_ndcg10'] == pytest.approx(
        gd['delta_u10'] - gd['delta_within10_gap'], abs=1e-12)
    assert abs(gd['identity_residual']) < 1e-12
    assert gd['entered_top10_from'] == {'11-30': 1, '31-100': 1, 'other': 0}
    assert gd['left_top10_to'] == {'11-30': 1, '31-100': 0, 'other': 0}
    assert comp['top1']['corrected'] == 1
    assert comp['top1']['misranked'] == 1
    assert comp['per_domain']['d']['identity_residual'] == pytest.approx(0.0, abs=1e-12)
    assert comp['per_domain_status']['d'] in ('improved', 'degraded')
    assert comp['per_domain']['d']['delta_u10'] == pytest.approx(
        gd['delta_u10'], abs=1e-12)


# --------------------------------------------------------------------------- 测试 8：报告与成本

def test_costs_shared_not_double_counted():
    ledger = [
        {'stage': 'retrieval', 'status': 'ok', 'seconds': 100},  # 共享
        {'stage': 'oof', 'status': 'ok', 'method_id': 'discount_pair', 'seconds': 10,
         'forward_pairs': 100, 'peak_memory_mb': 8000, 'cache_hits': 3, 'cache_misses': 1},
        {'stage': 'oof', 'status': 'failed', 'method_id': 'first_hit', 'seconds': 2},
    ]
    cost = {
        'methods': {
            'discount_pair': {
                'inference_seconds': 12, 'forward_pairs': 1100,
                'peak_memory_mb': 8000, 'cache_hits': 3, 'cache_misses': 1,
                'attempts': 2, 'failures': 1,
            },
        },
        'shared': {'wall_seconds': 120},
    }
    cs = E.summarize_costs(ledger, cost)
    assert cs['ledger']['events'] == 3
    assert cs['ledger']['by_stage']['retrieval']['seconds'] == 100
    assert cs['ledger']['by_stage']['oof']['events'] == 2
    assert cs['ledger']['by_stage']['oof']['failures'] == 1
    assert cs['ledger']['shared']['seconds'] == 100
    assert cs['ledger']['by_method']['discount_pair']['seconds'] == 10
    eff = cs['effective_by_method']['discount_pair']
    assert eff['inference_seconds'] == 12
    assert eff['forward_pairs'] == 1100
    assert eff['forward_pairs_source'] == 'provided'
    assert eff['peak_memory_mb'] == 8000
    assert eff['attempts'] == 2 and eff['failures'] == 1
    assert eff['failure_rate'] == pytest.approx(0.5)
    assert eff['cache_hit_rate'] == pytest.approx(0.75)
    # 共享成本只在 shared 段，不摊入方法耗时
    assert cs['shared']['effective']['wall_seconds'] == 120
    assert eff['wall_seconds'] == 10  # 来自 ledger 的该方法的独立事件，不含共享 100/120
    fh = cs['effective_by_method']['first_hit']
    assert fh['attempts'] == 1 and fh['failure_rate'] == pytest.approx(1.0)
    assert fh['inference_seconds'] == 2
    assert 'shared' not in cs['effective_by_method']


def test_report_train_only_and_with_dev(tmp_path):
    env = build_env(tmp_path)
    # folds.json 供审计项 fold_disjoint 验证
    folds = J.build_folds(env.cfg)
    J.save_folds(env.root, folds)
    records = {
        CONTROL: {'complete': True, 'oof_ndcg': 0.70, 'per_fold_ndcg': [0.70] * 5,
                  'folds_completed': 5, 'samples': 6},
        SELECTED: {'complete': True, 'oof_ndcg': 0.71, 'per_fold_ndcg': [0.71] * 5,
                   'folds_completed': 5, 'samples': 6,
                   'forward_pairs': 1000, 'inference_seconds': 12},
        'first_hit': {'complete': False, 'status': 'failed',
                      'failure_reason': 'OOM at fold2', 'completed_folds': 2},
        'query_only': {'complete': False, 'status': 'incomplete',
                       'failure_reason': 'timeout', 'completed_folds': 3},
    }
    selection = E.select_method(records, env.cfg)
    assert selection['selected'] == SELECTED
    (env.root / 'jobs').mkdir(parents=True, exist_ok=True)
    ledger_rows = [
        {'stage': 'retrieval', 'status': 'ok', 'seconds': 100},
        {'stage': 'oof', 'status': 'ok', 'method_id': SELECTED, 'seconds': 10,
         'forward_pairs': 100, 'peak_memory_mb': 8000, 'cache_hits': 3, 'cache_misses': 1},
        {'stage': 'oof', 'status': 'failed', 'method_id': 'first_hit', 'seconds': 2},
    ]
    (env.root / 'jobs/ledger.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in ledger_rows) + '\n',
        encoding='utf-8')
    cost = {
        'methods': {SELECTED: {'inference_seconds': 12, 'forward_pairs': 1100,
                               'peak_memory_mb': 8000, 'cache_hits': 3, 'cache_misses': 1,
                               'attempts': 2, 'failures': 1}},
        'shared': {'wall_seconds': 120},
    }
    audit_input = {
        'a_internal_prior': {'status': 'verified', 'detail': 'A 内先验审计通过（合成）'},
        'prediction_read_whitelist': {'status': 'verified', 'detail': ['benchmark_dev.json', 'candidates.jsonl']},
    }
    report = E.write_report(
        env.root, env.cfg, oof_records=records, selection=selection, cost=cost,
        failures=[{'method_id': 'author_prompt', 'stage': 'views',
                   'reason': 'synthetic view failure', 'impact': 'skip view group'}],
        audit=audit_input)
    assert (env.root / 'reports/report.json').is_file()
    md_path = env.root / 'reports/report.md'
    assert md_path.is_file()
    md = md_path.read_text(encoding='utf-8')

    hs = report['historical_source']
    assert hs['entries']['with_swap']['train_oof'] == 0.704352
    assert hs['entries']['with_swap']['dev'] == 0.682972
    assert hs['entries']['no_swap']['train_oof'] == 0.71436724
    assert hs['entries']['no_swap']['dev'] == 0.694134
    assert hs['swap_cancellation_gain']['train_oof'] == pytest.approx(0.01001524)
    assert hs['swap_cancellation_gain']['dev'] == pytest.approx(0.011162)
    assert '取消交换增益' in md and '0.704352' in md and '0.714367' in md

    table = report['oof_table']
    assert table[0]['method_id'] == CONTROL
    hist = [r for r in table if r['block'] == '历史冻结']
    assert len(hist) == 2
    assert len([r for r in table if r['block'] == '十组新增']) == 10
    rows = {r['method_id']: r for r in report['methods']}
    assert rows[SELECTED]['status'] == '完整'
    assert rows[SELECTED]['oof_ndcg10'] == pytest.approx(0.71)
    assert rows[SELECTED]['delta_vs_control_points'] == pytest.approx(1.0)
    assert rows[SELECTED]['fold_directions'] == ['+'] * 5
    assert rows[SELECTED]['cost']['forward_pairs'] == 1100
    assert rows[SELECTED]['cost']['inference_seconds'] == 12
    assert rows[SELECTED]['cost']['peak_memory_mb'] == 8000
    assert rows[SELECTED]['cost']['cache_hit_rate'] == pytest.approx(0.75)
    assert rows[SELECTED]['cost']['failure_rate'] == pytest.approx(0.5)
    # 失败/未完成不补估计，Holm p 以 1 占位
    assert rows['first_hit']['status'].startswith('失败')
    assert rows['first_hit']['oof_ndcg10'] is None
    assert rows['first_hit']['delta_vs_control_points'] is None
    assert rows['first_hit']['completed_folds'] == 2
    assert rows['first_hit']['holm_p']['placeholder'] is True
    assert rows['first_hit']['holm_p']['holm_adjusted_p'] == 1.0
    assert rows['query_only']['status'].startswith('未完成')
    assert rows['query_only']['oof_ndcg10'] is None
    assert rows['hard_negative']['status'].startswith('未完成')
    assert rows['hard_negative']['oof_ndcg10'] is None
    assert report['selection']['selected'] == SELECTED
    assert report['dev']['evaluated'] is False
    assert 'Dev' in report['dev']['reason']
    assert '不作选择依据' in report['descriptive_comparisons']['note']
    # 成本：共享未重复计入方法
    eff = report['costs']['effective_by_method'][SELECTED]
    assert eff['inference_seconds'] == 12
    assert report['costs']['shared']['effective']['wall_seconds'] == 120
    # 审计：已验证项 / 未验证项单列
    aud = report['leakage_audit']
    items = {i['item']: i for i in aud['items']}
    assert items['fold_disjoint']['status'] == 'verified'
    assert items['a_internal_prior']['status'] == 'verified'
    assert items['seal_verification']['status'] == 'unverified'
    assert items['independent_recompute']['status'] == 'unverified'
    assert aud['unverified_items']
    unv_names = {u['item'] for u in aud['unverified_items']}
    assert 'seal_verification' in unv_names
    assert all(not items[n]['status'] == 'verified' for n in unv_names)
    assert any(f['reason'] == 'OOM at fold2' or f['reason'] == 'synthetic view failure'
               for f in report['failures'])
    assert '未验证项' in md
    assert 'tests/test_top100_eval.py' in ' '.join(report['reproduction_commands'])
    assert any('hard_negative' in r for r in report['remaining'])

    # 封存并做 Dev 评测后，报告只列 direct_fusion 与 selected
    _seal_dev(env, (CONTROL, SELECTED))
    _write_json(env.root / 'oof/selection.json', selection)
    dev = E.evaluate_dev(env.root, env.cfg, [CONTROL, SELECTED],
                         source_root=env.source_root, bootstrap_repeats=100,
                         permutation_repeats=100, seed=42, write=True)
    report2 = E.write_report(env.root, env.cfg, oof_records=records,
                             selection=selection, cost=cost, audit=audit_input)
    assert report2['dev']['evaluated'] is True
    assert [r['method_id'] for r in report2['dev']['rows']] == [CONTROL, SELECTED]
    assert report2['dev']['rows'][1]['ndcg10'] == pytest.approx(
        dev['methods'][SELECTED]['metrics']['ndcg10'])
    assert report2['dev']['gain_decomposition']['delta_ndcg10'] == pytest.approx(
        dev['comparison']['delta']['ndcg10'])
    assert report2['dev']['recall100_assertion']['passed'] is True
    assert report2['dev']['bootstrap_ci95'] == dev['bootstrap']['pairs'][
        f'{CONTROL}__vs__{SELECTED}']['ci95']
    assert report2['dev']['per_domain'].keys() == set(DOMAINS)
    items2 = {i['item']: i for i in report2['leakage_audit']['items']}
    assert items2['seal_verification']['status'] == 'verified'
    assert items2['hash_checks']['status'] == 'verified'
    assert items2['label_opening']['status'] == 'verified'
    assert items2['independent_recompute']['status'] == 'verified'
    md2 = (env.root / 'reports/report.md').read_text(encoding='utf-8')
    assert '公开 Dev 主比较' in md2
    assert 'Recall@100' in md2


# --------------------------------------------------------------------------- 测试 9：CLI 独立进程入口

def test_cli_dev_seal_evaluate_report(tmp_path):
    env = build_env(tmp_path)
    argv_base = ['--root', str(env.root), '--config', str(env.cfg_path)]
    # 1) seal（空格分隔方法名）
    assert E.main(argv_base + ['--source-root', str(env.source_root), '--split', 'dev',
                               '--stage', 'seal', '--methods', CONTROL, SELECTED]) == 0
    assert (env.root / 'predictions/sealed.json').is_file()
    # 2) selection（仅写最小选择记录用于一致性校验）
    _write_json(env.root / 'oof/selection.json', {
        'schema': E.SELECTION_SCHEMA, 'selected': SELECTED, 'stop': False,
        'evaluate_dev': True, 'eligible': [SELECTED],
    })
    # 3) evaluate：默认 --stage evaluate，--methods 空格分隔
    rc = E.main(argv_base + ['--source-root', str(env.source_root), '--split', 'dev',
                             '--methods', CONTROL, SELECTED,
                             '--bootstrap-repeats', '50', '--permutation-repeats', '50',
                             '--seed', '42', '--skip-pytrec'])
    assert rc == 0
    assert (env.root / 'audit/independent_eval.json').is_file()
    assert (env.root / 'audit/label_opening.json').is_file()
    ind = json.loads((env.root / 'audit/independent_eval.json').read_text(encoding='utf-8'))
    assert ind['methods_order'] == [CONTROL, SELECTED]
    assert ind['selected'] == SELECTED
    assert ind['recall100_consistency']['passed'] is True
    assert ind['label_opened_utc']
    # 4) report（train-only/with-dev 自动读取）
    assert E.main(argv_base + ['--stage', 'report']) == 0
    rep = json.loads((env.root / 'reports/report.json').read_text(encoding='utf-8'))
    assert rep['dev']['evaluated'] is True
    assert [r['method_id'] for r in rep['dev']['rows']] == [CONTROL, SELECTED]
    assert env.cfg_path.is_file()

    # 逗号分隔方法名也可解析
    parsed = E._parse_methods_arg(['direct_fusion,discount_pair'])
    assert parsed == [CONTROL, SELECTED]


def test_cli_train_evaluate_and_select_contract(tmp_path):
    env = build_env(tmp_path)
    for domain in DOMAINS:
        write_prediction(env.root, env.cfg, 'train', CONTROL, domain)
        write_prediction(env.root, env.cfg, 'train', SELECTED, domain)
    argv_base = ['--root', str(env.root), '--config', str(env.cfg_path),
                 '--source-root', str(env.source_root)]
    rc = E.main(argv_base + ['--split', 'train', '--stage', 'evaluate',
                             '--methods', CONTROL, SELECTED,
                             '--bootstrap-repeats', '30', '--permutation-repeats', '30',
                             '--seed', '42', '--skip-pytrec'])
    assert rc == 0
    assert (env.root / 'audit/oof_eval.json').is_file()
    assert (env.root / 'audit/oof_stats.json').is_file()
    stats = json.loads((env.root / 'audit/oof_stats.json').read_text(encoding='utf-8'))
    assert stats['permutation_holm']['n_pairs'] == 10
    assert stats['permutation_holm']['pairs'][f'{CONTROL}__vs__{SELECTED}']['placeholder'] is False
    assert stats['bootstrap']['pairs'][f'{CONTROL}__vs__{SELECTED}']['point'] == pytest.approx(0.0)
    rc = E.main(argv_base + ['--split', 'train', '--stage', 'select'])
    assert rc == 0
    assert (env.root / 'oof/selection.json').is_file()
    sel = json.loads((env.root / 'oof/selection.json').read_text(encoding='utf-8'))
    assert sel['schema'] == E.SELECTION_SCHEMA
    assert sel['selected'] is None and sel['stop'] is True  # 无改动 = 无门槛增益
    assert sel['control']['complete'] is True
    assert sel['methods'][SELECTED]['complete'] is True
    assert sel['methods'][SELECTED]['completed_folds'] == 5
    # 无入选时不评 Dev：选 Dev 评测应说明停止而非打开标签
    rc = E.main(argv_base + ['--split', 'dev', '--stage', 'evaluate'])
    assert rc == 0
    assert not (env.root / 'audit/label_opening.json').exists()
