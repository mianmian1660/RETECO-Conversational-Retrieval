"""RETECO 2a 最佳方案消融：流水线与独立评测合成验收测试。

全部使用临时目录内的极小合成数据（不访问服务器、真实语料/模型/权重或 Dev）；
覆盖配置矩阵可达性、退化/并列与 K-lock/K-mask 区分、write_oof_domain 与封存校验、
stage_predict -> stage_seal -> evaluate_batch 端到端逐轮手算与固定池不变量、
篡改拒绝、配对统计方向/Holm、报告表与 CSV、历史变体、负例 RNG、排序器审计、
零分补位与 R-base 哈希纯函数。

已知 src 缺陷在独立交付报告中列出；本文件不把缺陷固化为期望行为。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT / 'src'), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _ablation_fixtures as FX  # noqa: E402
from common import joint as J  # noqa: E402
from common import top100_ablation as C  # noqa: E402
from evaluation import top100_ablation as EV  # noqa: E402
from evaluation import top100_ablation_report as RP  # noqa: E402
from methods import top100_ablation_adapter as AA  # noqa: E402
from methods import top100_ablation_history as AH  # noqa: E402
from methods import top100_ablation_ranker as AR  # noqa: E402
from methods import top100_adapter as OLD_TA  # noqa: E402
from pipeline import top100_ablation as P  # noqa: E402
from policy import joint_features as JF  # noqa: E402
from policy import joint_history as JH  # noqa: E402
from policy import top100_ablation as F  # noqa: E402
from retrieval import top100_ablation_retrieval as RT  # noqa: E402


# --------------------------------------------------------------------------- 共用辅助

def _env(tmp_path: Path, domains=('biology',), n_folds: int = 2):
    return FX.build_pipeline_fixture(tmp_path / 'fx', domains=domains,
                                     n_folds=n_folds)


def _prepare_caches(env, *, history=('none', 'last', 'full'),
                    adapter_rows=(), ranker_rows=()):
    P._ensure_dirs(env.root)
    for d in env.domains:
        for kind in ('plain', 'lora'):
            for variant in history:
                FX.write_history_cache(env.root, d, env.baseline[d], kind, variant)
        for rid in adapter_rows:
            FX.add_row_score_cache(env.root, d, env.baseline[d], rid, 'adapter')
        for rid in ranker_rows:
            FX.add_row_score_cache(env.root, d, env.baseline[d], rid, 'ranker')


def _run_anchors(env):
    """在已有 fixture 上运行 A 组五行预测、封存与独立批次评测。"""
    ids = ['A111', 'A000', 'A101', 'A110', 'A011']
    P._ensure_dirs(env.root)
    pred = P.stage_predict(env.root, env.cfg, ids=ids, resume=True)
    assert all(pred['rows'][rid]['status'] == 'complete' for rid in ids)
    seal = P.stage_seal(env.root, env.cfg, batch='anchors', ids=ids)
    assert seal['verified'] and seal['methods'] == ids
    batch = EV.evaluate_batch(env.root, env.cfg, 'anchors', use_pytrec=False)
    return pred, seal, batch


def _load_audits(root: Path, row_id: str):
    pt = EV._load_per_turn_audit(root, row_id)
    tw = EV._load_turns_audit(root, row_id)
    return pt, tw


def _discount_sum(n: int) -> float:
    return float(sum(1.0 / math.log2(i + 1) for i in range(1, min(10, int(n)) + 1)))


# --------------------------------------------------------------------------- 1. 配置/策略矩阵

def test_config_matrix_and_policy_params_all_82_accessible():
    cfg = C.load_config()
    audit = C.validate_config(cfg)
    assert audit['ranking_rows'] == 82 and audit['coverage_rows'] == 5
    assert audit['priority_counts'] == {'P0': 56, 'P1': 9, 'P2': 15, 'P3': 2}
    assert audit['compute_counts'] == {
        'cached': 56, 'history_forward': 6, 'adapter_refit': 12,
        'ranker_refit': 6, 'full_pipeline': 2,
    }
    assert audit['families']['legacy_removals'] == ['A101', 'A110', 'A011']
    assert audit['families']['planned_mechanisms'] == [
        'N-random', 'M-block', 'H-delta-none', 'H-delta-last']
    assert len(audit['families']['exploratory']) == 74
    assert [r['id'] for r in C.select_rows(cfg, batch='anchors')] == [
        'A111', 'A000', 'A101', 'A110', 'A011']
    assert len(C.batch_members(cfg, 'P0')) == 56
    assert len(C.select_rows(cfg, batch='coverage')) == 5

    rows = C.all_rows(cfg)
    ids = [str(r['id']) for r in rows]
    assert len(rows) == 87 and len(set(ids)) == 87
    for rid in ids:
        assert C.row_by_id(cfg, rid)['id'] == rid

    # 全部 82 排序行可解析参数并被统一融合函数消费（合成数组，不读写数据）
    rng = np.random.default_rng(3)
    n = 2
    arr = {
        'x': np.tile(np.linspace(5.0, -5.0, 100, dtype=np.float32), (n, 1)),
        'g': rng.normal(0.0, 2.0, size=(n, 100)).astype(np.float32),
        'p': rng.normal(0.0, 2.0, size=(n, 100)).astype(np.float32),
        't': rng.normal(0.0, 2.0, size=(n, 100)).astype(np.float32),
        'views': {k: rng.normal(0.0, 2.0, size=(n, 30)).astype(np.float32)
                  for k in ('U', 'C', 'A', 'Q')},
    }
    for row in C.ranking_rows(cfg):
        params = C.resolve_params(cfg, row)
        out = F.compose_condition(None, None, arr, params=params)
        assert out['order_local'].shape == (n, 100)
        assert out['final_score'].shape == (n, 100)
        assert np.isfinite(out['final_score']).all()
        for i in range(n):
            assert sorted(out['order_local'][i].tolist()) == list(range(100))
    # 关键行参数语义
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'A101'))['wT'] == 0.0
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'V-U'))['views'] == ['U']
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'K-lock10'))['movable_prefix'] == 10
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'W-freeT'))['clipT'] is None
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'G-tree'))['lgbm_weight'] == 1.0
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'H-plain-full'))['rank_only'] == 'plain'
    assert C.row_by_id(cfg, 'P-dense')['pool'] == C.REBUILD_POOL


# --------------------------------------------------------------------------- 2. 退化/并列/跨第十名

def test_compose_degenerate_ties_and_k_lock_cross_tenth():
    K = 100
    x = (100.0 - np.arange(K, dtype=np.float32))[None, :]
    g = x.copy()
    p = x.copy()
    t = x.copy().astype(np.float32)
    t[0, :10] = 0.0  # 第 1 篇到第 10 篇 T 被压到 -2，后段零修正
    views = {k: p[:, :30].copy() for k in ('U', 'C', 'A', 'Q')}
    arr = {'x': x, 'g': g, 'p': p, 't': t, 'views': views}
    base = dict(C.load_config()['defaults'])
    base.update({'wD': 0.0, 'wT': 0.2, 'wE': 0.0})
    full = F.compose_condition(None, None, arr, params=base)
    mask10 = F.compose_condition(None, None, arr,
                                 params={**base, 'adapter_support': 10})
    lock10 = F.compose_condition(None, None, arr,
                                 params={**base, 'movable_prefix': 10})
    # 全量重排中后段文档进入前 10；K-mask10 仍允许（T 尾部置零但 B 足以跨榜）
    assert set(full['order_local'][0, :10].tolist()) != set(range(10))
    assert set(mask10['order_local'][0, :10].tolist()) != set(range(10))
    assert set(mask10['order_local'][0, :10].tolist()) != set(
        lock10['order_local'][0, :10].tolist())
    # K-lock10 只在原前 10 内部重排，Top10 集合与尾部均不变
    assert set(lock10['order_local'][0, :10].tolist()) == set(range(10))
    assert np.array_equal(lock10['order_local'][0, 10:], np.arange(10, 100))
    assert lock10['movable_depth'] == 10
    # K-mask10 的 T 后段为 0 但排序活动区域为全百篇
    assert np.all(mask10['components']['T'][:, 10:] == 0)
    assert mask10['movable_depth'] == 100
    assert not np.array_equal(mask10['order_local'][0, 10:],
                              np.arange(10, 100))

    # 退化：常量行对应修正为零并计数
    sc = np.tile(x, (3, 1))
    sc[0] = 3.0
    gc = np.tile(g, (3, 1))
    gc[1] = 2.0
    tc = np.tile(t, (3, 1))
    tc[1] = 7.0
    vc = {k: np.tile(v, (3, 1)) for k, v in views.items()}
    vc['U'][1] = 4.0
    deg = F.compose_condition(
        None, None,
        {'x': sc, 'g': gc, 'p': np.tile(p, (3, 1)),
         't': tc, 'views': vc}, params=base)
    assert deg['counts']['baseline_degenerate_rows'] == 1
    assert deg['counts']['discount_degenerate_rows'] == 1
    assert deg['counts']['adapter_degenerate_rows'] == 1
    assert deg['counts']['view_degenerate']['U'] == 1
    assert np.all(deg['components']['disc_correction'][1] == 0.0)
    assert np.all(deg['components']['T'][1] == 0.0)
    assert np.array_equal(deg['order_local'][0], np.arange(100))

    # 全并列：稳定按基线原序
    z = np.zeros((1, 100), dtype=np.float32)
    tie = F.compose_condition(
        None, None,
        {'x': z, 'g': z, 'p': z, 't': z,
         'views': {k: np.zeros((1, 30), dtype=np.float32) for k in views}},
        params=base)
    assert tie['counts']['baseline_degenerate_rows'] == 1
    assert np.array_equal(tie['order_local'][0], np.arange(100))

    # NaN/Inf 直接失败
    for field in ('x', 'g', 'p', 't'):
        bad = arr[field].copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            F.compose_condition(None, None, {**arr, field: bad}, params=base)
    bad_views = {k: v.copy() for k, v in views.items()}
    bad_views['U'][0, 0] = np.inf
    with pytest.raises(ValueError):
        F.compose_condition(None, None, {**arr, 'views': bad_views}, params=base)


# --------------------------------------------------------------------------- 3. write_oof_domain / TREC

def test_write_trec_and_write_oof_domain_format_and_validation(tmp_path):
    env = _env(tmp_path)
    fixed = C.load_fixed_inputs(env.cfg, 'biology')
    base = fixed['baseline']
    arrays = {
        'x': fixed['x'], 'g': fixed['g'], 'p': fixed['p'],
        't': fixed['t'], 'views': fixed['views'],
    }
    row = C.row_by_id(env.cfg, 'A111')
    sig = C.row_signature(env.cfg, row)
    composed = F.compose_condition(env.cfg, row, arrays)

    # 直接测试 _write_trec 的格式与拒绝条件
    tr_root = tmp_path / 'trec_direct'
    docs1 = [f't1_d{i:03d}' for i in range(100)]
    docs2 = [f't2_d{i:03d}' for i in range(100)]
    p_tr = tr_root / 'x.trec'
    P._write_trec(p_tr, 'A111', ['t1', 't2'], [docs1, docs2])
    lines = p_tr.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 200
    assert lines[0] == f't1 Q0 {docs1[0]} 1 100 A111'
    assert lines[99] == f't1 Q0 {docs1[99]} 100 1 A111'
    assert lines[100] == f't2 Q0 {docs2[0]} 1 100 A111'
    with pytest.raises(ValueError):
        P._write_trec(tr_root / 'bad1.trec', 'A111', ['t1'], [docs1[:-1]])
    with pytest.raises(ValueError):
        P._write_trec(tr_root / 'bad2.trec', 'A111', ['t1'],
                      [docs1[:-1] + [docs1[0]]])

    out_root = tmp_path / 'written'
    meta = P.write_oof_domain(
        out_root, env.cfg, row, 'biology', base, composed,
        row_signature=sig, source_meta={'unit': 'synthetic'})
    out_dir = out_root / 'oof' / 'A111'
    for name in ('biology.npz', 'biology.trec', 'biology.meta.json'):
        assert (out_dir / name).is_file()
    with np.load(out_dir / 'biology.npz', allow_pickle=False) as z:
        for key in ('topics', 'conversation', 'turn', 'fold', 'base_index',
                    'doc_ids', 'base_score', 'final_score', 'order_local',
                    'order_pool', 'movable_depth', 'base_order_local'):
            assert key in z.files
        topics = [str(t) for t in z['topics'].tolist()]
        assert topics == [str(t) for t in base['topics'].tolist()]
        assert z['doc_ids'].dtype.kind == 'U'
        assert z['final_score'].dtype == np.float32
        assert np.array_equal(z['order_local'], composed['order_local'])
        assert np.array_equal(z['order_pool'],
                              np.take_along_axis(z['base_index'],
                                                 z['order_local'], axis=1))
        assert np.all(z['movable_depth'] == 100)
        assert np.array_equal(z['base_order_local'],
                              np.tile(np.arange(100), (len(topics), 1)))
    trec_lines = (out_dir / 'biology.trec').read_text(encoding='utf-8').splitlines()
    assert len(trec_lines) == len(base['topics']) * 100
    for line in trec_lines[:100]:
        parts = line.split()
        assert len(parts) == 6 and parts[1] == 'Q0' and parts[5] == 'A111'
        assert float(parts[4]) == 101 - int(parts[3])
    assert meta['schema'] == P.SCHEMA_OOF_DOMAIN
    assert meta['row_id'] == 'A111' and meta['domain'] == 'biology'
    assert meta['turn_count'] == len(base['topics'])
    assert meta['top100_records'] == len(base['topics']) * 100
    assert meta['row_signature'] == sig
    assert meta['npz_sha256'] == J.sha256_file(out_dir / 'biology.npz')
    assert meta['trec_sha256'] == J.sha256_file(out_dir / 'biology.trec')
    assert meta['config_raw_sha256'] == C.config_raw_sha(cfg=env.cfg)
    assert meta['config_canonical_sha256'] == C.config_canonical_sha(env.cfg)
    loaded = EV.load_oof_row(out_root, env.cfg, 'A111', 'biology')
    assert loaded['topics'] == [str(t) for t in base['topics'].tolist()]

    # K-lock10 写出 movable_depth=10 且尾部原序
    row_lock = C.row_by_id(env.cfg, 'K-lock10')
    comp_lock = F.compose_condition(env.cfg, row_lock, arrays)
    assert comp_lock['movable_depth'] == 10
    lock_root = tmp_path / 'lock_written'
    meta_lock = P.write_oof_domain(
        lock_root, env.cfg, row_lock, 'biology', base, comp_lock,
        row_signature=C.row_signature(env.cfg, row_lock))
    assert meta_lock['movable_depth'] == 10
    with np.load(lock_root / 'oof' / 'K-lock10' / 'biology.npz',
                 allow_pickle=False) as z:
        assert np.all(z['movable_depth'] == 10)
        assert np.array_equal(z['order_local'][:, 10:],
                              np.tile(np.arange(10, 100), (len(base['topics']), 1)))

    # 非法输入拒绝
    bad_root = tmp_path / 'bad_written'
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, composed,
                           row_signature=sig,
                           topics_order=list(reversed(base['topics'].tolist())))
    bad = copy.deepcopy(composed)
    bad['order_local'] = bad['order_local'].copy()
    bad['order_local'][0, 0], bad['order_local'][0, 1] = \
        bad['order_local'][0, 1], bad['order_local'][0, 0]
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, bad,
                           row_signature=sig)

    # 单调分数与活动前缀锁定校验
    n = len(base['topics'])
    final_desc = np.tile((100.0 - np.arange(100, dtype=np.float64)), (n, 1))
    order_id = np.tile(np.arange(100, dtype=np.int64), (n, 1))
    good = {'order_local': order_id, 'final_score': final_desc.astype(np.float32),
            'movable_depth': 100, 'order_mode': 'full', 'counts': {}, 'params': {}}
    bad_order = copy.deepcopy(good)
    bad_order['order_local'] = order_id.copy()
    bad_order['order_local'][0, 0], bad_order['order_local'][0, 1] = 1, 0
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, bad_order,
                           row_signature=sig)
    bad_prefix = copy.deepcopy(good)
    bad_prefix['movable_depth'] = 10
    bad_prefix['order_local'] = order_id.copy()
    bad_prefix['order_local'][0, 50] = 51
    bad_prefix['order_local'][0, 51] = 50
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, bad_prefix,
                           row_signature=sig)
    bad_nan = copy.deepcopy(good)
    bad_nan['final_score'] = good['final_score'].copy()
    bad_nan['final_score'][0, 0] = np.nan
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, bad_nan,
                           row_signature=sig)
    bad_shape = copy.deepcopy(good)
    bad_shape['final_score'] = good['final_score'][:, :99]
    with pytest.raises(ValueError):
        P.write_oof_domain(bad_root, env.cfg, row, 'biology', base, bad_shape,
                           row_signature=sig)


# --------------------------------------------------------------------------- 4. 签名与续跑

def test_row_signature_resume_and_meta_validity(tmp_path, monkeypatch):
    env = _env(tmp_path)
    P._ensure_dirs(env.root)
    row = C.row_by_id(env.cfg, 'A111')
    sig = C.row_signature(env.cfg, row)
    assert sig == C.row_signature(env.cfg, row)
    assert sig != C.row_signature(env.cfg, C.row_by_id(env.cfg, 'A000'))
    frozen = env.S / 'freeze' / 'frozen.json'
    orig_frozen = frozen.read_bytes()
    try:
        frozen.write_bytes(orig_frozen + b' ')
        assert C.row_signature(env.cfg, row) != sig
    finally:
        frozen.write_bytes(orig_frozen)

    # 实际 predict 一次并核验 meta / 续跑
    out = P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
    assert out['rows']['A111']['status'] == 'complete'
    assert out['rows']['A111']['row_signature'] == sig
    npz = env.root / 'oof' / 'A111' / 'biology.npz'
    trec = env.root / 'oof' / 'A111' / 'biology.trec'
    meta_path = env.root / 'oof' / 'A111' / 'biology.meta.json'
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=True) is True
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', '0' * 64,
                          require_current_code=True) is False
    # 当前代码 SHA 改变时要求当前代码的续跑失效
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=False) is True
    monkeypatch.setattr(P, 'git_sha', lambda: 'other-code-sha')
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=True) is False
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=False) is True
    monkeypatch.setattr(P, 'git_sha', C.code_sha)

    # 文件字节篡改 -> 拒绝
    orig_npz = npz.read_bytes()
    npz.write_bytes(orig_npz + b'x')
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=True) is False
    npz.write_bytes(orig_npz)
    orig_trec = trec.read_bytes()
    trec.write_bytes(orig_trec + b'\n')
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=True) is False
    trec.write_bytes(orig_trec)
    meta = J.read_json(meta_path)
    bad_meta = dict(meta)
    bad_meta['schema'] = 'wrong-schema'
    J.atomic_json(meta_path, bad_meta)
    assert P._row_meta_ok(env.root, env.cfg, row, 'biology', sig,
                          require_current_code=True) is False
    J.atomic_json(meta_path, meta)

    # resume 跳过 / 篡改后重算 / 来源指纹变化后重算
    calls = {'n': 0}
    orig_write = P.write_oof_domain

    def spy(*args, **kwargs):
        calls['n'] += 1
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(P, 'write_oof_domain', spy)
    P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
    assert calls['n'] == 0  # 完整且签名相符：跳过
    npz.write_bytes(orig_npz + b'x')
    P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
    assert calls['n'] == 1
    assert npz.read_bytes() == orig_npz
    calls['n'] = 0
    try:
        frozen.write_bytes(orig_frozen + b' ')
        P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
        assert calls['n'] == 1
    finally:
        frozen.write_bytes(orig_frozen)
    calls['n'] = 0
    P.stage_predict(env.root, env.cfg, ids=['A111'], resume=False)
    assert calls['n'] == 1


# --------------------------------------------------------------------------- 5. 端到端流水线与逐轮手算

def _manual_turn_metrics(domain: str, topic: str, doc_top10: list[str],
                         rel_ranks: dict[str, int], R: int,
                         pool_docs: list[str], positives: set[str]):
    """独立手算逐轮指标与上限；不调用待验收模块的指标函数。"""
    rel = set(rel_ranks)
    f = lambda n: sum(1.0 / math.log2(i + 1) for i in range(1, min(10, int(n)) + 1)) \
        if n > 0 else 0.0
    H10 = sum(1 for d in doc_top10 if d in rel)
    H100 = len(rel_ranks)
    H150 = len(positives & set(pool_docs))
    assert R == len(positives)
    if R <= 0:
        return {'R': 0, 'ndcg10': 0.0, 'mrr100': 0.0, 'hit1': 0.0,
                'recall100': 0.0, 'u10': 0.0, 'u100': 0.0, 'u150': 0.0,
                'within10_gap': 0.0, 'deep100_gap': 0.0, 'cutoff_gap': 0.0,
                'candidate_missing': 0.0, 'H10': 0, 'H100': 0, 'H150': 0,
                'top1_rel': False}
    ideal = f(R)
    dcg = sum(1.0 / math.log2(pos + 1)
              for pos, d in enumerate(doc_top10, 1) if d in rel)
    ndcg = dcg / ideal
    rank_list = [int(v) for v in rel_ranks.values()]
    mrr = (1.0 / min(rank_list)) if rank_list else 0.0
    hit1 = 1.0 if doc_top10 and doc_top10[0] in rel else 0.0
    recall = H100 / R
    u10 = f(H10) / ideal
    u100 = f(H100) / ideal
    u150 = f(H150) / ideal
    return {
        'R': R, 'ndcg10': ndcg, 'mrr100': mrr, 'hit1': hit1,
        'recall100': recall, 'u10': u10, 'u100': u100, 'u150': u150,
        'within10_gap': u10 - ndcg, 'deep100_gap': u100 - u10,
        'cutoff_gap': u150 - u100, 'candidate_missing': 1.0 - u150,
        'H10': H10, 'H100': H100, 'H150': H150,
        'top1_rel': bool(doc_top10 and doc_top10[0] in rel),
    }


def _hand_check_row(env, root: Path, row_id: str):
    pt, tw = _load_audits(root, row_id)
    domains = list(env.cfg['domains'])
    baselines = {d: C.load_train_baseline(env.cfg, d) for d in domains}
    checked = 0
    for i in range(len(pt['topics'])):
        domain = str(pt['domain'][i])
        topic = str(pt['topics'][i])
        base = baselines[domain]
        base_topics = [str(t) for t in base['topics'].tolist()]
        qi = base_topics.index(topic)
        pool_docs = [str(d) for d in base['docs150'][qi].tolist()]
        doc_top10 = [str(d) for d in tw['top10_docs'][i].tolist()]
        rel_ranks = json.loads(str(tw['rel_ranks_json'][i]))
        R = int(pt['R'][i])
        got = _manual_turn_metrics(
            domain, topic, doc_top10, rel_ranks, R, pool_docs,
            set(env.positives[domain][topic]))
        assert R == got['R']
        for key in ('ndcg10', 'mrr100', 'recall100', 'u10', 'u100', 'u150',
                    'within10_gap', 'deep100_gap', 'cutoff_gap',
                    'candidate_missing'):
            assert float(pt[key][i]) == pytest.approx(got[key], abs=1e-12), (row_id, topic, key)
        assert float(pt['top1_hit'][i]) == pytest.approx(got['hit1'], abs=1e-12)
        assert bool(pt['top1_rel'][i]) is got['top1_rel']
        for key in ('H10', 'H100', 'H150'):
            assert int(pt[key][i]) == got[key]
        if R == 0:
            for key in ('ndcg10', 'mrr100', 'recall100', 'u10', 'u100', 'u150',
                        'within10_gap', 'deep100_gap', 'cutoff_gap',
                        'candidate_missing'):
                assert float(pt[key][i]) == 0.0
        else:
            assert 0.0 <= float(pt['ndcg10'][i]) <= float(pt['u10'][i]) + 1e-12
            assert float(pt['u10'][i]) <= float(pt['u100'][i]) + 1e-12
            assert float(pt['u100'][i]) <= float(pt['u150'][i]) + 1e-12
            assert float(pt['u150'][i]) <= 1.0 + 1e-12
        checked += 1
    return pt, tw, checked


def test_pipeline_predict_seal_evaluate_metrics_and_fixed_pool_bounds(tmp_path):
    env = _env(tmp_path, domains=('biology', 'drones'), n_folds=2)
    ids = ['A111', 'A000', 'A101', 'A110', 'A011', 'K-lock10', 'K-mask10',
           'G-set', 'G-hit', 'H-plain-full', 'H-lora-full', 'H-delta-none',
           'N-random', 'M-block', 'P-dense']
    _prepare_caches(env, history=('full', 'none', 'last'),
                    adapter_rows=('N-random',), ranker_rows=('M-block',))
    pred = P.stage_predict(env.root, env.cfg, ids=ids, resume=True)
    for rid in ids:
        if rid == 'P-dense':
            assert pred['rows'][rid]['status'] == 'failed'
            assert len(pred['rows'][rid]['domains_failed']) == 2
            assert all('full_pipeline' in str(msg) or 'P module' in str(msg)
                       for msg in pred['rows'][rid]['domains_failed'].values())
            assert not (env.root / 'oof' / 'P-dense' / 'biology.npz').exists()
        else:
            assert pred['rows'][rid]['status'] == 'complete', rid
            assert pred['rows'][rid]['domains_ok'] == env.domains

    # 含未完成条件的批次仅封存已完成行并记录 excluded
    custom = P.stage_seal(env.root, env.cfg, ids=['A111', 'M-gate'])
    assert custom['methods'] == ['A111']
    assert [e['id'] for e in custom['excluded']] == ['M-gate']
    with pytest.raises(RuntimeError):
        P.stage_seal(env.root, env.cfg, ids=['A111', 'M-gate'])

    anchor_ids = ['A111', 'A000', 'A101', 'A110', 'A011']
    seal = P.stage_seal(env.root, env.cfg, batch='anchors', ids=anchor_ids)
    assert seal['verified'] is True and seal['methods'] == anchor_ids
    assert seal['excluded'] == []
    again = P.stage_seal(env.root, env.cfg, batch='anchors', ids=['A111'])
    assert again['status'] == 'already_sealed'
    seal_audit = EV.verify_ablation_seal(env.root, env.cfg, 'anchors')
    assert seal_audit['verified'] and seal_audit['git_sha_provenance_only'] is True
    assert seal_audit['current_head_compared'] is False
    assert seal_audit['methods'] == anchor_ids

    batch = EV.evaluate_batch(env.root, env.cfg, 'anchors', use_pytrec=False)
    assert batch['seal_verified'] is True
    assert set(batch['summary']) == set(anchor_ids)
    for rid in anchor_ids:
        s = batch['summary'][rid]
        assert s['complete'] is True and s['status'] == 'complete'
        assert s['turns'] == 12 and s['conversations'] == 8
        assert set(s['per_domain']) == set(env.domains)
        assert (env.root / 'audit' / 'per_turn' / f'{rid}.npz').is_file()
        assert (env.root / 'audit' / 'turns' / f'{rid}.npz').is_file()
        assert (env.root / 'audit' / 'rows' / f'{rid}.json').is_file()
        if rid != 'A000':
            assert s['fixed_pool_check']['passed'] is True
        else:
            assert s['fixed_pool_check']['skipped_self'] is True

    pt_a111, tw_a111, checked = _hand_check_row(env, env.root, 'A111')
    assert checked == 12
    pt_a000, tw_a000, checked0 = _hand_check_row(env, env.root, 'A000')
    assert checked0 == 12

    # 跨域同名 topic 合法；主键 (domain, topic) 与 (domain, conv, turn) 唯一
    topics = [str(t) for t in pt_a111['topics'].tolist()]
    doms = [str(d) for d in pt_a111['domain'].tolist()]
    convs = [str(c) for c in pt_a111['conversation'].tolist()]
    turns = [int(x) for x in pt_a111['turn'].tolist()]
    assert len(set(topics)) < len(topics)
    assert len({(d, t) for d, t in zip(doms, topics)}) == 12
    assert len({(d, c, t) for d, c, t in zip(doms, convs, turns)}) == 12
    assert set(env.domains) == set(doms)

    # R=0 退化轮全部为零且保留在分母；池外正例 R>0 上限 <1
    R_arr = np.asarray(pt_a111['R'])
    assert (R_arr == 0).any()
    for i in np.flatnonzero(R_arr == 0):
        for key in ('ndcg10', 'mrr100', 'top1_hit', 'recall100',
                    'u10', 'u100', 'u150', 'within10_gap', 'deep100_gap',
                    'cutoff_gap', 'candidate_missing'):
            assert float(pt_a111[key][i]) == 0.0
    outside = [i for i, topic in enumerate(topics)
               if topic == 'c1_turn_2']
    assert len(outside) == 2  # 两域同名 topic
    for i in outside:
        assert int(pt_a111['R'][i]) == 1
        assert int(pt_a111['H100'][i]) == 0 and int(pt_a111['H150'][i]) == 0
        assert float(pt_a111['u10'][i]) == 0.0
        assert float(pt_a111['u150'][i]) == 0.0
        assert float(pt_a111['candidate_missing'][i]) == 1.0
    # 池内但基线前百外正例：Recall@100=0，上限 U150=1
    in_pool_only = [i for i, topic in enumerate(topics)
                    if topic == 'c1_turn_1']
    for i in in_pool_only:
        assert int(pt_a111['H100'][i]) == 0 and int(pt_a111['H150'][i]) == 1
        assert float(pt_a111['u100'][i]) == 0.0
        assert float(pt_a111['u150'][i]) == pytest.approx(1.0, abs=1e-12)

    # 固定池不变量：A111 与 A000 候选/Recall/U 上限逐轮完全一致
    for key in ('recall100', 'u100', 'u150', 'candidate_missing'):
        assert np.allclose(pt_a111[key], pt_a000[key], rtol=0.0, atol=1e-12), key
    for domain in env.domains:
        a = EV.load_oof_row(env.root, env.cfg, 'A111', domain)
        b = EV.load_oof_row(env.root, env.cfg, 'A000', domain)
        assert np.array_equal(a['base_index'], b['base_index'])
        assert np.array_equal(a['doc_ids'], b['doc_ids'])

    # K-lock10 Top10 集合与 A000 完全一致，K-mask10 与之不同
    diff_lock = diff_mask = 0
    for domain in env.domains:
        a = EV.load_oof_row(env.root, env.cfg, 'A000', domain)
        lk = EV.load_oof_row(env.root, env.cfg, 'K-lock10', domain)
        mk = EV.load_oof_row(env.root, env.cfg, 'K-mask10', domain)
        assert np.all(lk['movable_depth'] == 10)
        assert np.array_equal(lk['order_local'][:, 10:],
                              np.tile(np.arange(10, 100), (len(lk['topics']), 1)))
        assert np.all(mk['movable_depth'] == 100)
        for i in range(len(a['topics'])):
            s_a = set(a['final_docs'][a['topics'][i]][:10])
            s_l = set(lk['final_docs'][lk['topics'][i]][:10])
            s_m = set(mk['final_docs'][mk['topics'][i]][:10])
            diff_lock += int(s_l != s_a)
            diff_mask += int(s_m != s_a)
            assert s_l == s_a
            assert s_m != s_l
    assert diff_lock == 0 and diff_mask == 12

    # 封存篡改检测（文件字节、计数、路径、配置哈希）与来源 SHA 仅记录
    seal_path = env.root / 'seals' / 'anchors.json'
    orig_seal = seal_path.read_bytes()
    npz = env.root / 'oof' / 'A111' / 'biology.npz'
    orig_npz = npz.read_bytes()
    npz.write_bytes(orig_npz + b'x')
    with pytest.raises(ValueError):
        EV.verify_ablation_seal(env.root, env.cfg, 'anchors')
    npz.write_bytes(orig_npz)
    seal_obj = J.read_json(seal_path)
    seal_obj['git_sha'] = 'not-current-head-sha'
    J.atomic_json(seal_path, seal_obj)
    assert EV.verify_ablation_seal(env.root, env.cfg, 'anchors')['git_sha'] == \
        'not-current-head-sha'
    seal_obj = J.read_json(seal_path)
    seal_obj['counts']['total_trec_records'] = int(
        seal_obj['counts']['total_trec_records']) + 1
    J.atomic_json(seal_path, seal_obj)
    with pytest.raises(ValueError):
        EV.verify_ablation_seal(env.root, env.cfg, 'anchors')
    seal_obj = J.read_json(seal_path)
    seal_obj['counts']['total_trec_records'] -= 1
    seal_obj['files']['A111']['biology.npz']['path'] = '../outside.npz'
    J.atomic_json(seal_path, seal_obj)
    with pytest.raises(ValueError):
        EV.verify_ablation_seal(env.root, env.cfg, 'anchors')
    seal_obj['files']['A111']['biology.npz']['path'] = 'oof/A111/biology.npz'
    seal_obj['config_raw_sha256'] = '0' * 64
    J.atomic_json(seal_path, seal_obj)
    with pytest.raises(ValueError):
        EV.verify_ablation_seal(env.root, env.cfg, 'anchors')
    os.chmod(seal_path, 0o644)
    seal_path.write_bytes(orig_seal)
    assert EV.verify_ablation_seal(env.root, env.cfg, 'anchors')['verified'] is True

    # 缺折 -> _check_row_complete_for_seal 拒绝
    row = C.row_by_id(env.cfg, 'A111')
    ok, detail = P._check_row_complete_for_seal(env.root, env.cfg, row,
                                                env.domains, 12)
    assert ok is True and detail['turns'] == 12
    # 删除 fold1 的所有轮次将导致 fold 覆盖不完整
    done_ok = True
    backups = {}
    for domain in env.domains:
        p = env.root / 'oof' / 'A111' / f'{domain}.npz'
        backups[p] = p.read_bytes()
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        arrays['fold'] = np.zeros_like(arrays['fold'])
        np.savez(p, **arrays)
        J.atomic_json(env.root / 'oof' / 'A111' / f'{domain}.meta.json', {
            **J.read_json(env.root / 'oof' / 'A111' / f'{domain}.meta.json'),
            'npz_sha256': J.sha256_file(p),
        })
        done_ok = False
    ok2, detail2 = P._check_row_complete_for_seal(env.root, env.cfg, row,
                                                  env.domains, 12)
    assert ok2 is False and 'fold_coverage' in detail2['reason']
    for p, data in backups.items():
        p.write_bytes(data)
        meta_p = p.with_name(p.name.replace('.npz', '.meta.json'))
        meta = J.read_json(meta_p)
        meta['npz_sha256'] = J.sha256_file(p)
        J.atomic_json(meta_p, meta)


# --------------------------------------------------------------------------- 6. 篡改/泄漏/并列次序拒绝

def _copy_row_files(src_root: Path, dst_root: Path, row_id: str, domain: str):
    src = src_root / 'oof' / row_id
    dst = dst_root / 'oof' / row_id
    dst.mkdir(parents=True, exist_ok=True)
    for name in (f'{domain}.npz', f'{domain}.trec', f'{domain}.meta.json'):
        shutil.copyfile(src / name, dst / name)


def test_eval_rejects_duplicate_docs_bad_trec_fold_leak_and_tie_order(tmp_path):
    env = _env(tmp_path)
    P._ensure_dirs(env.root)
    P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
    domain = 'biology'
    src = env.root / 'oof' / 'A111'
    orig_npz = (src / f'{domain}.npz').read_bytes()
    orig_trec = (src / f'{domain}.trec').read_bytes()

    # 合法副本可读取
    r_ok = tmp_path / 'ok'
    _copy_row_files(env.root, r_ok, 'A111', domain)
    assert EV.load_oof_row(r_ok, env.cfg, 'A111', domain)['row_id'] == 'A111'

    # 重复文档拒绝
    r_dup = tmp_path / 'dup'
    _copy_row_files(env.root, r_dup, 'A111', domain)
    with np.load(env.root / 'oof' / 'A111' / f'{domain}.npz', allow_pickle=False) as z:
        arr = {k: np.asarray(z[k]) for k in z.files}
    dup = {k: v.copy() for k, v in arr.items()}
    dup['doc_ids'] = dup['doc_ids'].astype(str)
    dup['doc_ids'][0, 1] = dup['doc_ids'][0, 0]
    np.savez(r_dup / 'oof' / 'A111' / f'{domain}.npz', **dup)
    with pytest.raises(ValueError):
        EV.load_oof_row(r_dup, env.cfg, 'A111', domain)

    # 乱序 TREC 拒绝
    r_tr = tmp_path / 'trec'
    _copy_row_files(env.root, r_tr, 'A111', domain)
    lines = orig_trec.decode('utf-8').splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    (r_tr / 'oof' / 'A111' / f'{domain}.trec').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8')
    with pytest.raises(ValueError):
        EV.load_oof_row(r_tr, env.cfg, 'A111', domain)

    # 同一对话跨折泄漏拒绝
    r_fold = tmp_path / 'fold'
    _copy_row_files(env.root, r_fold, 'A111', domain)
    leak = {k: v.copy() for k, v in arr.items()}
    leak['fold'] = leak['fold'].astype(np.int64)
    convs = [str(c) for c in leak['conversation'].tolist()]
    first = convs[0]
    idxs = [i for i, c in enumerate(convs) if c == first]
    assert len(idxs) >= 2
    leak['fold'][idxs[0]] = (int(leak['fold'][idxs[0]]) + 1) % 2
    np.savez(r_fold / 'oof' / 'A111' / f'{domain}.npz', **leak)
    with pytest.raises(ValueError):
        EV.load_oof_row(r_fold, env.cfg, 'A111', domain)

    # 并列（全同分）：稳定按基线原序接受，且逐轮指标可按该显式次序手算核对
    base = C.load_train_baseline(env.cfg, domain)
    n = len(base['topics'])
    base_zero = copy.deepcopy(base)
    base_zero['base_score'] = np.zeros((n, 100), dtype=np.float32)
    zx = np.zeros((n, 100), dtype=np.float32)
    zv = {k: np.zeros((n, 30), dtype=np.float32) for k in ('U', 'C', 'A', 'Q')}
    row_a000 = C.row_by_id(env.cfg, 'A000')
    comp_tie = F.compose_condition(
        env.cfg, row_a000, {'x': zx, 'g': zx, 'p': zx, 't': zx, 'views': zv})
    assert comp_tie['counts']['baseline_degenerate_rows'] == n
    tie_root = tmp_path / 'tie'
    P.write_oof_domain(tie_root, env.cfg, row_a000, domain, base_zero, comp_tie,
                       row_signature=C.row_signature(env.cfg, row_a000))
    loaded = EV.load_oof_row(tie_root, env.cfg, 'A000', domain)
    assert np.array_equal(loaded['order_local'],
                          np.tile(np.arange(100), (n, 1)))
    tie_summary, _pt_tie, tw_tie = EV.evaluate_row(
        tie_root, env.cfg, 'A000', use_pytrec=False)
    assert tie_summary['complete'] is True and tie_summary['turns'] == n
    # 全并列时前十文档 = 基线原序前十；逐轮手算指标与审计一致
    assert [str(d) for d in tw_tie['top10_docs'][0].tolist()] == \
        [str(d) for d in base['doc_ids'][0, :10].tolist()]
    pt_check, tw_check, checked_tie = _hand_check_row(env, tie_root, 'A000')
    assert checked_tie == n
    # NPZ 的 order_local/order_pool 与 TREC 必须一致：只改 NPZ 不重写 TREC 拒绝
    tie_npz = tie_root / 'oof' / 'A000' / f'{domain}.npz'
    with np.load(tie_npz, allow_pickle=False) as z:
        tarr = {k: np.asarray(z[k]) for k in z.files}
    tbad = {k: v.copy() for k, v in tarr.items()}
    tbad['order_local'] = tbad['order_local'].astype(np.int64)
    tbad['order_local'][0, 0], tbad['order_local'][0, 1] = 1, 0
    tbad['order_pool'] = np.take_along_axis(
        tbad['base_index'].astype(np.int64), tbad['order_local'], axis=1)
    np.savez(tie_npz, **tbad)
    with pytest.raises(ValueError):
        EV.load_oof_row(tie_root, env.cfg, 'A000', domain)

    # 原始文件未被本测试破坏
    assert (src / f'{domain}.npz').read_bytes() == orig_npz
    assert (src / f'{domain}.trec').read_bytes() == orig_trec


# --------------------------------------------------------------------------- 7. 配对统计方向/区间/置换/Holm

def _manual_pair_stats(root: Path, left: str, right: str,
                       domains: list[str], seed: int = 42):
    pt_l, _ = _load_audits(root, left)
    pt_r, _ = _load_audits(root, right)
    map_l = {(str(pt_l['domain'][i]), str(pt_l['conversation'][i]),
              int(pt_l['turn'][i])): i for i in range(len(pt_l['topics']))}
    map_r = {(str(pt_r['domain'][i]), str(pt_r['conversation'][i]),
              int(pt_r['turn'][i])): i for i in range(len(pt_r['topics']))}
    assert set(map_l) == set(map_r)
    obs_parts = []
    layouts = {}
    for domain in domains:
        keys = sorted(k for k in map_l if k[0] == domain)
        convs = sorted({k[1] for k in keys})
        cidx = {c: i for i, c in enumerate(convs)}
        counts = np.zeros(len(convs), dtype=np.float64)
        delta = np.zeros(len(convs), dtype=np.float64)
        sums_l = np.zeros(len(convs), dtype=np.float64)
        sums_r = np.zeros(len(convs), dtype=np.float64)
        for key in keys:
            il, ir = map_l[key], map_r[key]
            c = cidx[key[1]]
            counts[c] += 1.0
            lv = float(pt_l['ndcg10'][il])
            rv = float(pt_r['ndcg10'][ir])
            delta[c] += lv - rv
            sums_l[c] += lv
            sums_r[c] += rv
        obs_parts.append(float(delta.sum()) / float(counts.sum()))
        layouts[domain] = (convs, counts, delta, sums_l, sums_r)
    obs = float(np.mean(obs_parts))
    rng = np.random.default_rng(42)
    draws_l = np.zeros(10000, dtype=np.float64)
    draws_r = np.zeros(10000, dtype=np.float64)
    for domain in domains:
        _convs, counts, _delta, sums_l, sums_r = layouts[domain]
        n_conv = len(counts)
        cdraw = rng.multinomial(n_conv, np.ones(n_conv) / n_conv,
                                size=10000).astype(np.float64)
        denom = cdraw @ counts
        draws_l += (cdraw @ sums_l) / denom / float(len(domains))
        draws_r += (cdraw @ sums_r) / denom / float(len(domains))
    diff_draws = draws_l - draws_r
    ci_low = float(np.percentile(diff_draws, 2.5))
    ci_high = float(np.percentile(diff_draws, 97.5))
    rng_p = np.random.default_rng(int(seed))
    perm = np.zeros(10000, dtype=np.float64)
    for domain in domains:
        _convs, counts, delta, _sl, _sr = layouts[domain]
        signs = rng_p.integers(0, 2, size=(10000, len(counts)),
                               dtype=np.int8) * 2 - 1
        perm += (signs.astype(np.float64) @ delta) / float(counts.sum())
    perm /= float(len(domains))
    extreme = int(np.sum(np.abs(perm) >= abs(obs) - 1e-12))
    p_raw = (1.0 + extreme) / 10001.0
    return {'effect': obs, 'ci_low': ci_low, 'ci_high': ci_high,
            'p_raw': p_raw, 'extreme': extreme}


def test_pair_statistics_direction_bootstrap_permutation_holm_placeholders(tmp_path):
    env = _env(tmp_path, domains=('biology', 'drones'), n_folds=2)
    ids = ['A111', 'A000', 'A101', 'A110', 'A011']
    P._ensure_dirs(env.root)
    P.stage_predict(env.root, env.cfg, ids=ids, resume=True)
    P.stage_seal(env.root, env.cfg, batch='anchors', ids=ids)
    EV.evaluate_batch(env.root, env.cfg, 'anchors', use_pytrec=False)
    completed = EV.load_completed(env.root, env.cfg)
    assert sorted(completed) == sorted(ids)
    result = EV.pair_statistics(env.root, env.cfg, completed, use_pytrec=False)
    assert result['n_contrasts'] == 81
    assert result['family_sizes'] == {
        'legacy_removals': 3, 'planned_mechanisms': 4, 'exploratory': 74}
    assert result['direction'] == 'effect_left - effect_right'
    assert len(result['families']['exploratory']) == 74
    rows_by_key = {f'{r["effect_left"]}__vs__{r["effect_right"]}': r
                   for r in result['contrasts']}

    # 方向固定：effect 始终为左侧指标减右侧；A000 行为 A111 - A000
    summary_effect = (completed['A111']['metrics']['ndcg10'] -
                      completed['A000']['metrics']['ndcg10'])
    r_a000 = rows_by_key['A111__vs__A000']
    assert r_a000['status'] == 'complete'
    assert r_a000['observed_diff'] == pytest.approx(summary_effect, abs=1e-12)
    assert r_a000['summary_effect'] == pytest.approx(summary_effect, abs=1e-12)
    assert r_a000['effect'] == pytest.approx(summary_effect, abs=1e-12)
    assert r_a000['seed_used'] == 42
    manual = _manual_pair_stats(env.root, 'A111', 'A000',
                               list(env.cfg['domains']), seed=42)
    assert r_a000['effect'] == pytest.approx(manual['effect'], abs=1e-12)
    assert r_a000['ci_low'] == pytest.approx(manual['ci_low'], abs=1e-12)
    assert r_a000['ci_high'] == pytest.approx(manual['ci_high'], abs=1e-12)
    assert r_a000['p_raw'] == pytest.approx(manual['p_raw'], abs=1e-15)
    assert r_a000['extreme_count'] == manual['extreme']
    assert r_a000['ci_low'] <= r_a000['effect'] <= r_a000['ci_high'] or \
        r_a000['ci_low'] <= r_a000['ci_high']

    # 三项 legacy removal 均完成；planned 中的 N-random 未跑 -> p=1 占位
    for rid in ('A101', 'A110', 'A011'):
        row = rows_by_key[f'A111__vs__{rid}']
        assert row['status'] == 'complete' and row['placeholder'] is False
        assert row['effect'] == pytest.approx(
            completed['A111']['metrics']['ndcg10'] -
            completed[rid]['metrics']['ndcg10'], abs=1e-12)
        expected_seed = 42 + ('A101', 'A110', 'A011').index(rid)
        assert row['seed_used'] == expected_seed
    for key, seed in (('A111__vs__N-random', 42), ('A111__vs__M-block', 43),
                      ('A111__vs__H-delta-none', 44),
                      ('A111__vs__H-delta-last', 45)):
        row = rows_by_key[key]
        assert row['status'] == 'incomplete' and row['placeholder'] is True
        assert row['effect'] is None and row['ci_low'] is None
        assert row['ci_high'] is None
        assert row['p_raw'] == 1.0 and row['p_holm'] == 1.0
        assert row['wins_fold'] is None and row['wins_domain'] is None
        assert row['seed_used'] == seed
    assert len(result['families']['planned_mechanisms']) == 4

    # 族内 Holm step-down 手工复核（未完成 p=1 仍占位；并列按族内顺序）
    for family, fam_rows in result['families'].items():
        m = len(fam_rows)
        order = sorted(range(m), key=lambda i: (float(fam_rows[i]['p_raw']), i))
        running = 0.0
        for rank, i in enumerate(order):
            raw = float(fam_rows[i]['p_raw'])
            running = max(running, min(1.0, raw * (m - rank)))
            assert fam_rows[i]['p_holm'] == pytest.approx(running, abs=1e-15), (
                family, fam_rows[i]['effect_left'], fam_rows[i]['effect_right'])
            if fam_rows[i]['status'] == 'complete':
                assert fam_rows[i]['significant'] == bool(running < 0.05)
            else:
                assert fam_rows[i]['p_holm'] == 1.0
                assert fam_rows[i]['significant'] is False
    # 确定性：重复调用结果一致
    result2 = EV.pair_statistics(env.root, env.cfg, completed, use_pytrec=False)
    rows2 = {f'{r["effect_left"]}__vs__{r["effect_right"]}': r
             for r in result2['contrasts']}
    for key in ('A111__vs__A000', 'A111__vs__A101', 'A111__vs__N-random'):
        for field in ('effect', 'ci_low', 'ci_high', 'p_raw', 'p_holm',
                      'status', 'seed_used'):
            assert rows2[key][field] == rows_by_key[key][field]


# --------------------------------------------------------------------------- 8. 报告表/CSV

def test_report_tables_csv_and_direction_normalization(tmp_path):
    env = _env(tmp_path)
    tmp_root = tmp_path / 'empty_run'
    tmp_root.mkdir()
    completed = {
        'A111': {
            'id': 'A111', 'status': 'complete',
            'metrics': {'ndcg10': 0.9, 'mrr100': 0.8, 'hit1': 0.7,
                        'recall100': 0.6},
            'turns': 4,
            'per_domain': {'biology': {'ndcg10': 0.9, 'mrr100': 0.8,
                                      'hit1': 0.7, 'recall100': 0.6, 'turns': 4}},
            'per_fold': [{'fold': f, 'metrics': {'ndcg10': 0.9}, 'turns': 2,
                          'domains': ['biology']} for f in range(2)],
        },
        'A000': {
            'id': 'A000', 'status': 'complete',
            'metrics': {'ndcg10': 0.8, 'mrr100': 0.7, 'hit1': 0.6,
                        'recall100': 0.5},
            'turns': 4,
            'per_domain': {'biology': {'ndcg10': 0.8, 'mrr100': 0.7,
                                      'hit1': 0.6, 'recall100': 0.5, 'turns': 4}},
            'per_fold': [{'fold': f, 'metrics': {'ndcg10': 0.8}, 'turns': 2,
                          'domains': ['biology']} for f in range(2)],
        },
    }
    # 别名归一：ndcg@10 与 top1_hit；等价/审计状态
    alias_completed = {
        'alias_eq': {'status': 'equivalent_no_change',
                     'metrics': {'ndcg@10': 0.5, 'mrr@100': 0.4,
                                 'top1_hit': 0.3, 'recall@100': 0.2},
                     'turns': 7},
        'alias_audit': {'status': 'passed_audit',
                        'metrics': {'ndcg10': 0.55}},
    }
    norm = RP.normalize_completed(env.cfg, {**completed, **alias_completed})
    assert norm['A111']['metrics']['ndcg10'] == 0.9
    assert norm['A111']['turns'] == 4
    assert norm['alias_eq']['status'] == 'equivalent_no_change'
    assert norm['alias_eq']['metrics']['ndcg10'] == 0.5
    assert norm['alias_eq']['metrics']['hit1'] == 0.3
    assert norm['alias_eq']['turns'] == 7
    assert norm['alias_audit']['status'] == 'passed_audit'
    assert norm['alias_audit']['metrics']['ndcg10'] == 0.55

    raw_contrasts = [
        {'id': 'A000', 'effect_left': 'A000', 'effect_right': 'A111',
         'effect': 0.1, 'ci_low': -0.05, 'ci_high': 0.15, 'p_raw': 0.2,
         'p_holm': 0.25, 'status': 'complete', 'left_ndcg10': 0.8,
         'right_ndcg10': 0.9},
        {'id': 'A101', 'effect_left': 'A111', 'effect_right': 'A101',
         'status': 'complete'},
        {'id': 'N-random', 'effect_left': 'A111', 'effect_right': 'N-random',
         'effect': 0.02, 'ci_low': 0.01, 'ci_high': 0.03, 'p_raw': 0.001,
         'p_holm': 0.004, 'status': 'complete'},
    ]
    contrasts = RP.build_contrasts_table(env.cfg, norm, raw_contrasts)
    assert len(contrasts) == 81
    by_id = {r['id']: r for r in contrasts}
    assert [r['id'] for r in contrasts if r['family'] == 'legacy_removals'] == [
        'A101', 'A110', 'A011']
    # 反向输入自动转成配置方向（A111 - A000），并翻转区间
    a000 = by_id['A000']
    assert (a000['effect_left'], a000['effect_right']) == ('A111', 'A000')
    assert a000['effect'] == pytest.approx(-0.1, abs=1e-15)
    assert a000['ci_low'] == pytest.approx(-0.15, abs=1e-15)
    assert a000['ci_high'] == pytest.approx(0.05, abs=1e-15)
    assert 'raw_direction_reversed_normalized_to_config' in a000['note']
    assert a000['left_ndcg10'] == pytest.approx(0.9)
    assert a000['right_ndcg10'] == pytest.approx(0.8)
    assert a000['wins_fold'] == 2 and a000['wins_domain'] == 1
    # 未提供 raw 且右侧未测 -> 未完成，Holm 占位 1
    a101 = by_id['A101']
    assert a101['status'] == 'not_completed'
    assert a101['effect'] is None and a101['p_holm'] == 1.0
    assert 'placeholder_holm_p1_not_completed' in a101['note']
    assert by_id['A110']['status'] == 'not_completed'
    assert by_id['A011']['status'] == 'not_completed'
    # raw 声明 complete 但右侧无测量：仍按原始 effect 保留，胜场记 NA
    assert by_id['N-random']['effect'] == pytest.approx(0.02)
    assert by_id['N-random']['right_ndcg10'] is None
    assert by_id['N-random']['wins_fold'] is None

    # 状态表（87 条）、合并完成记录
    statuses_raw = RP.status_table(tmp_root, env.cfg)
    assert len(statuses_raw) == 87
    assert len({r['id'] for r in statuses_raw}) == 87
    assert all(r['status'] == 'unrun' for r in statuses_raw)
    merged = RP.merge_status_rows(env.cfg, statuses_raw, norm)
    assert merged['A111']['status'] == 'complete'
    assert merged['A000']['status'] == 'complete'
    assert merged['A101']['status'] == 'unrun'
    ids = [r['id'] for r in statuses_raw]
    assert ids.count('A111') == 1 and set(ids) == {
        str(r['id']) for r in C.all_rows(env.cfg)}

    # 主表：82 行；差值定义 delta_to_full=A111-本行，gain_vs_direct=本行-A000
    main_rows = RP.build_main_table(
        env.cfg, norm, list(merged.values()), contrasts, [],
        {'git_sha': 'deadbeef', 'config_sha': 'cfgsha'})
    assert len(main_rows) == 82
    main_by = {r['id']: r for r in main_rows}
    assert set(main_rows[0]) >= set(RP.MAIN_COLUMNS) - {'reason'}
    a111 = main_by['A111']
    a000m = main_by['A000']
    assert a111['ndcg10'] == pytest.approx(0.9)
    assert a111['delta_to_full'] == pytest.approx(0.0)
    assert a111['gain_vs_direct'] == pytest.approx(0.1)
    assert a000m['ndcg10'] == pytest.approx(0.8)
    assert a000m['delta_to_full'] == pytest.approx(0.1)
    assert a000m['gain_vs_direct'] == pytest.approx(0.0)
    assert a000m['effect'] == pytest.approx(-0.1)
    assert a000m['effect_left'] == 'A111' and a000m['effect_right'] == 'A000'
    assert a000m['folds'] == '2/2'
    assert a000m['git_sha'] == 'deadbeef' and a000m['config_sha'] == 'cfgsha'
    assert main_by['A101']['ndcg10'] is None
    assert 'not_completed' in main_by['A101']['reason']

    # 域/折表
    domain_rows = RP.build_domain_table(env.cfg, norm, contrasts)
    assert {r['id'] for r in domain_rows} == {'A111', 'A000'}
    assert all(r['domain'] == 'biology' for r in domain_rows)
    fold_rows = RP.build_fold_table(env.cfg, norm)
    assert len(fold_rows) == 4
    assert {r['fold'] for r in fold_rows} == {0, 1}

    # CSV 写出：表头、NA、数值精度、布尔与 JSON
    out = tmp_path / 'reports_out'
    out.mkdir()
    csv_path = RP._write_csv(
        out / 'tiny.csv', ['a', 'b', 'c', 'd', 'e', 'f'],
        [{'a': None, 'b': float('nan'), 'c': 0.123456789012345,
          'd': True, 'e': [1, 'x'], 'f': {'k': 1}}])
    text = csv_path.read_text(encoding='utf-8')
    assert text.splitlines()[0] == 'a,b,c,d,e,f'
    row = text.splitlines()[1].split(',')
    assert row[0] == 'NA' and row[1] == 'NA'
    assert float(row[2]) == pytest.approx(0.123456789012345)
    assert row[3] == 'true'
    main_csv = RP._write_csv(out / 'main.csv', RP.MAIN_COLUMNS, main_rows)
    lines = main_csv.read_text(encoding='utf-8').splitlines()
    assert lines[0] == ','.join(RP.MAIN_COLUMNS)
    assert len(lines) == 83
    header = RP.MAIN_COLUMNS
    a000_idx = header.index('id')
    ndcg_idx = header.index('ndcg10')
    # 定位 A000 行并核对其数值可追溯
    found = None
    import csv
    with main_csv.open(encoding='utf-8', newline='') as fh:
        for rec in csv.DictReader(fh):
            if rec['id'] == 'A000':
                found = rec
                break
    assert found is not None
    assert float(found['ndcg10']) == pytest.approx(0.8)
    assert float(found['delta_to_full']) == pytest.approx(0.1)
    assert float(found['gain_vs_direct']) == pytest.approx(0.0)
    assert float(found['effect']) == pytest.approx(-0.1)

    # 完整报告入口：传入微小 completed + contrasts，不绘图，仍产出全部 CSV/JSON/MD
    out_dir_root = tmp_path / 'full_report_run'
    out_dir_root.mkdir()
    result = RP.write_all_reports(
        out_dir_root, env.cfg, completed=completed, contrasts=raw_contrasts,
        make_figures=False)
    reports = out_dir_root / 'reports'
    for name in ('status.csv', 'main.csv', 'main.json', 'contrasts.csv',
                 'domain.csv', 'fold.csv', 'slice.csv', 'interactions.csv',
                 'costs.csv', 'coverage.csv', 'summary.json', 'report.md'):
        assert (reports / name).is_file(), name
    assert len((reports / 'status.csv').read_text(encoding='utf-8').splitlines()) == 88
    assert len((reports / 'main.csv').read_text(encoding='utf-8').splitlines()) == 83
    assert len((reports / 'contrasts.csv').read_text(encoding='utf-8').splitlines()) == 82
    summary = J.read_json(reports / 'summary.json')
    assert summary['schema'] == RP.SCHEMA_SUMMARY
    assert summary['counts']['ranking_rows'] == 82
    assert summary['counts']['coverage_rows'] == 5
    assert summary['counts']['completed_ranking'] == 2
    assert all(f['status'] == 'skipped' for f in result['figures'])


# --------------------------------------------------------------------------- 9. 历史变体与负例 RNG

def test_history_variant_invariants_and_negative_policy_rng_determinism():
    # H：空/首轮、单段历史 last==full、多段只取最后完整问答、不可靠回退 full
    assert AH.extract_last_full_turn('') == {
        'history': '', 'reliable': True, 'reason': None, 'raw_span': '', 'pairs': 0}
    single = 'User: prior question\nAssistant: prior answer\n'
    ext_single = AH.extract_last_full_turn(single)
    assert ext_single['reliable'] and ext_single['history'] == single
    assert ext_single['history'].encode('utf-8') == single.encode('utf-8')
    multi = ('Q: q1\nA: a1\n'
             'Question: q2 line1\nline2\n'
             'Answer: a2 line1\nline3\n')
    ext_multi = AH.extract_last_full_turn(multi)
    assert ext_multi['reliable'] and ext_multi['pairs'] == 2
    assert ext_multi['history'] == 'Question: q2 line1\nline2\nAnswer: a2 line1\nline3\n'
    assert 'q1' not in ext_multi['history'] and 'a1' not in ext_multi['history']
    bad = AH.extract_last_full_turn('no markers here')
    assert bad['reliable'] is False and bad['history'] is None
    assert bad['raw_span'] is None and bad['reason']
    # first turn 与 none/last 一致（空历史）；单段 last 与 full 同字节
    for variant in ('full', 'none', 'last'):
        rv = AH._resolve_variant_for_row('', variant)
        assert rv['effective_history'] == ''
        assert rv['reliable'] is True and rv['fallback_applied'] is False
    rv_last = AH._resolve_variant_for_row(single, 'last')
    rv_full = AH._resolve_variant_for_row(single, 'full')
    assert rv_last['effective_history'] == rv_full['effective_history'] == single
    rv_none = AH._resolve_variant_for_row(single, 'none')
    assert rv_none['effective_history'] == ''
    rv_bad = AH._resolve_variant_for_row('broken history', 'last')
    assert rv_bad['reliable'] is False and rv_bad['fallback_applied'] is True
    assert rv_bad['effective_history'] == 'broken history'
    assert rv_bad['effective_history'] == rv_bad['full_normalized']
    # 去重键覆盖模型/模板/提示/上限/token/片段
    ids_sha = AH._token_ids_sha([1, 2, 3])
    key = AH._prompt_dedupe_key('m1', 'native', 'p1', 4096, ids_sha, 't1')
    variants = [
        AH._prompt_dedupe_key('m2', 'native', 'p1', 4096, ids_sha, 't1'),
        AH._prompt_dedupe_key('m1', 'author', 'p1', 4096, ids_sha, 't1'),
        AH._prompt_dedupe_key('m1', 'native', 'p2', 4096, ids_sha, 't1'),
        AH._prompt_dedupe_key('m1', 'native', 'p1', 2048, ids_sha, 't1'),
        AH._prompt_dedupe_key('m1', 'native', 'p1', 4096,
                              AH._token_ids_sha([1, 2, 4]), 't1'),
        AH._prompt_dedupe_key('m1', 'native', 'p1', 4096, ids_sha, 't2'),
    ]
    assert all(v != key for v in variants) and len(set(variants)) == len(variants)

    # 负例 RNG：SHA-256(compact JSON UTF-8) 前 8 字节大端；各组件均影响种子
    key_list = AA.sampling_key('random', 43, 2, 'biology', 'conv-1', 3, 'topic-x', 0)
    assert key_list == ['random', 43, 2, 'biology', 'conv-1', 3, 'topic-x', 0]
    payload = json.dumps(key_list, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    expected = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
    assert AA.sampling_seed_u64(key_list) == expected
    rng = AA.sampling_rng('random', 43, 2, 'biology', 'conv-1', 3, 'topic-x', 0)
    assert rng.permutation(30).tolist() == \
        np.random.default_rng(expected).permutation(30).tolist()
    base = AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't1', 0)
    base_seed = AA.sampling_seed_u64(base)
    component_variants = [
        AA.sampling_key('band', 42, 0, 'biology', 'c1', 1, 't1', 0),
        AA.sampling_key('random', 43, 0, 'biology', 'c1', 1, 't1', 0),
        AA.sampling_key('random', 42, 1, 'biology', 'c1', 1, 't1', 0),
        AA.sampling_key('random', 42, 0, 'drones', 'c1', 1, 't1', 0),
        AA.sampling_key('random', 42, 0, 'biology', 'c2', 1, 't1', 0),
        AA.sampling_key('random', 42, 0, 'biology', 'c1', 2, 't1', 0),
        AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't2', 0),
        AA.sampling_key('random', 42, 0, 'biology', 'c1', 1, 't1', 1),
    ]
    for variant in component_variants:
        assert AA.sampling_seed_u64(variant) != base_seed
    # 策略实际采样：同输入同种子确定性、不同种子不同；组内无重复、仅合格负例
    ids = [f'd{j}' for j in range(15)]
    raw = np.linspace(15.0, 1.0, 15)
    y = np.zeros(15, dtype=np.uint8)
    y[2] = 1
    y[11] = 1
    bge = np.full(15, np.nan, dtype=np.float64)
    bge[4] = 4.0
    bge[6] = 2.0
    chunks = np.zeros(15, dtype=np.int64)
    texts = {d: f'unique text {d}' for d in ids}
    qrels = {ids[2]: 1, ids[11]: 1, ids[0]: 0, ids[1]: 0}
    row = {'split': 'train', 'domain': 'biology', 'conversation': 'c1',
           'turn': 1, 'topic': 't1', 'query': 'q?', 'history': 'h'}

    def call(policy, sample_seed=42):
        return AA.select_turn_groups_policy(
            row, ids, y, 2, 2, raw, chunks, bge, texts, qrels=qrels,
            policy=policy, sample_seed=sample_seed, fold=0,
            domain='biology', conversation='c1', turn=1, topic='t1')

    r42 = call('random', 42)
    r42b = call('random', 42)
    r43 = call('random', 43)
    assert r42['groups'] == r42b['groups']
    assert r42['stats']['triples'] != r43['stats']['triples']
    eligible = set(range(15)) - {2, 11}
    assert r42['stats']['shared_groups'] is True
    assert r42['stats']['rng_used'] is True
    for g in r42['groups']:
        idxs = [int(n['candidate_index']) for n in g['negatives']]
        assert len(idxs) == 3 and len(set(idxs)) == 3
        assert set(idxs) <= eligible
        assert sum(float(n['weight']) for n in g['negatives']) == pytest.approx(1.0)
        for n in g['negatives']:
            assert n['weight'] == pytest.approx(
                n['raw_weight'] / sum(x['raw_weight'] for x in g['negatives']))
    # hard 分支与旧实现逐项一致（同输入不变式）
    hard = call('hard', 42)
    old = OLD_TA.select_turn_groups(row, ids, y, 2, 2, raw, chunks, bge,
                                    doc_texts=texts, qrels=qrels)
    assert hard['groups'] == old['groups']
    assert hard['stats']['policy'] == 'hard'


# --------------------------------------------------------------------------- 10. 排序器列/掩码审计

def _ranker_bundle(n: int = 3, k: int = 150, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    columns = list(JF.columns_for_method('ndcg_gain', JF.BASE_FEATURE_COLUMNS))
    features = rng.normal(size=(n, k, len(columns))).astype(np.float32)
    mask = np.ones(features.shape, dtype=bool)
    features[0, 5, 0] = np.nan
    mask[0, 5, 0] = False
    gate_cols = list(JH.HISTORY_GATE_COLUMNS)
    gate = rng.normal(size=(n, len(gate_cols))).astype(np.float32)
    gate_mask = np.ones(gate.shape, dtype=bool)
    gate_mask[1, 1] = False
    gate[1, 1] = np.nan
    context_cols = list(JF.ANCHOR_GATE_COLUMNS)
    context = rng.normal(size=(n, len(context_cols))).astype(np.float32)
    context_mask = np.ones(context.shape, dtype=bool)
    context_mask[2, 0] = False
    context[2, 0] = np.nan
    anchors = rng.normal(size=(n, k, 4)).astype(np.float32)
    anchor_mask = np.ones((n, k, 4), dtype=bool)
    anchor_mask[1, :, 3] = False
    anchor_mask[0, 7, :] = False
    anchors[~anchor_mask] = np.nan
    return {
        'features': features, 'mask': mask, 'columns': columns,
        'context': context, 'context_mask': context_mask,
        'context_columns': context_cols,
        'history_gate': gate, 'history_gate_mask': gate_mask,
        'history_gate_columns': gate_cols,
        'memory_columns': list(JH.MEMORY_COLUMNS),
        'anchors': anchors, 'anchor_sources': anchors,
        'anchor_mask': anchor_mask,
        'topics': [f'conv{i}_turn_1' for i in range(n)],
        'domains': ['biology'] * n,
        'query_hash': 'synthetic-query-hash',
        'candidate_hash': 'synthetic-candidate-hash',
        'feature_hash': 'synthetic-source-feature-hash',
    }


def test_ranker_column_mask_drop_audits():
    bundle = _ranker_bundle()
    full_cols = list(bundle['columns'])
    assert len(full_cols) == 84
    original_snapshot = {
        'columns': list(bundle['columns']),
        'features_shape': bundle['features'].shape,
        'gate_shape': bundle['history_gate'].shape,
    }

    block = AR.apply_ranker_ablation(bundle, 'block')
    assert len(block['columns']) == 66
    assert block['features'].shape == block['mask'].shape == (3, 150, 66)
    assert set(block['audit']['removed_columns']) == set(JH.HISTORY_COLUMNS)
    assert block['audit']['removed_column_count'] == 18
    assert block['history_gate'].shape == (3, 0)
    assert block['audit']['history_gate_input_dim_before'] == 10
    assert block['audit']['history_gate_input_dim_after'] == 0
    assert block['audit']['memory_indices_after'] == []
    assert block['tree_changed'] is True and block['audit']['residual_check']['ok']

    memory = AR.apply_ranker_ablation(bundle, 'memory')
    dropped = set(JH.MEMORY_COLUMNS) | {'hist_prev_top5_overlap_bge_lighton'}
    assert set(memory['audit']['removed_columns']) == dropped
    assert len(memory['columns']) == 76
    assert set(memory['columns']) & dropped == set()
    remain_hist = [c for c in memory['columns'] if c in set(JH.HISTORY_COLUMNS)]
    assert len(remain_hist) == 10
    assert memory['history_gate'].shape == (3, 0)
    assert memory['audit']['history_gate_input_dim_after'] == 0
    assert memory['tree_changed'] is True

    answer = AR.apply_ranker_ablation(bundle, 'answer')
    assert set(answer['audit']['removed_columns']) == set(AR.HISTORY_ANSWER_COLUMNS)
    assert len(answer['columns']) == 77
    assert 'hist_ans_present' not in answer['history_gate_columns']
    assert answer['history_gate'].shape == (3, 4)
    assert answer['audit']['history_gate_input_dim_before'] == 10
    assert answer['audit']['history_gate_input_dim_after'] == 8
    assert answer['audit']['removed_gate_columns'] == ['hist_ans_present']
    assert answer['tree_changed'] is True

    prior = AR.apply_ranker_ablation(bundle, 'prior')
    assert prior['audit']['removed_columns'] == ['prior_cond_logit_delta']
    assert len(prior['columns']) == 83
    assert prior['audit']['memory_indices_after'] == [
        i - 1 for i in prior['audit']['memory_indices_before']]
    assert prior['audit']['history_gate_input_dim_after'] == 10
    assert prior['tree_changed'] is True

    gate = AR.apply_ranker_ablation(bundle, 'gate')
    assert gate['columns'] == full_cols
    assert gate['gate_mode'] == 'const_one'
    assert gate['history_gate_columns'] == JH.HISTORY_GATE_COLUMNS
    assert np.array_equal(gate['features'], bundle['features'], equal_nan=True)
    assert np.array_equal(gate['mask'], bundle['mask'])
    assert gate['tree_changed'] is False

    anchor = AR.apply_ranker_ablation(bundle, 'anchor')
    assert anchor['columns'] == full_cols
    assert anchor['anchor_mode'] == 'equal_weight'
    assert np.array_equal(anchor['features'], bundle['features'], equal_nan=True)
    assert anchor['tree_changed'] is False

    # 原 bundle 未被修改
    assert bundle['columns'] == original_snapshot['columns']
    assert bundle['features'].shape == original_snapshot['features_shape']
    assert bundle['history_gate'].shape == original_snapshot['gate_shape']

    with pytest.raises(ValueError):
        AR.apply_ranker_ablation(bundle, 'unknown-mode')
    # 删除列却残留掩码通道名称 -> 必须拒绝
    forged = copy.deepcopy(bundle)
    residual_name = f'{JH.HISTORY_COLUMNS[0]}__valid'
    forged['columns'] = list(forged['columns']) + [residual_name]
    forged['features'] = np.concatenate(
        [forged['features'],
         np.zeros((3, 150, 1), dtype=np.float32)], axis=2)
    forged['mask'] = np.concatenate(
        [forged['mask'], np.ones((3, 150, 1), dtype=bool)], axis=2)
    with pytest.raises(RuntimeError):
        AR.apply_ranker_ablation(forged, 'block')


# --------------------------------------------------------------------------- 11. 覆盖零分补位 / RRF / R-base 哈希

def test_coverage_zero_padding_rrf_and_rbase_hash_logic(tmp_path):
    ids = [f'doc{i:03d}' for i in range(160)]
    scores = np.zeros(160, dtype=np.float64)
    scores[5] = 3.0
    scores[20] = 2.0
    scores[130] = 2.0
    scores[50] = 1.0
    res = RT.bm25_top150_padded(scores, ids, docs=None, limit=150)
    assert res['positive_total'] == 4
    assert res['unpadded_indices'].tolist() == [5, 20, 130, 50]
    assert res['unpadded_len'] == 4
    assert res['padded_count'] == 146
    assert res['padded_count'] == 150 - res['unpadded_len']
    assert len(res['doc_indices']) == len(res['docs']) == 150
    assert len(set(res['doc_indices'].tolist())) == 150
    expected_pad = [i for i in range(160) if i not in {5, 20, 130, 50}][:146]
    assert res['padded_indices'].tolist() == expected_pad
    assert all(scores[i] == 0.0 for i in res['padded_indices'])
    assert res['docs'] == res['unpadded_docs'] + res['padded_docs']
    assert res['padded_docs'] == [ids[i] for i in res['padded_indices'].tolist()]
    # 全零分：全部按语料原序补位
    zero_res = RT.bm25_top150_padded(np.zeros(160), ids, limit=150)
    assert zero_res['unpadded_len'] == 0 and zero_res['padded_count'] == 150
    assert zero_res['docs'] == ids[:150]
    # 给定已选正分 docs 时仍只补零分文档，且保持正分顺序
    part = RT.bm25_top150_padded(scores, ids, docs=['doc005', 'doc020'], limit=150)
    assert part['unpadded_docs'] == ['doc005', 'doc020']
    assert part['padded_count'] == 148
    assert all(scores[int(d[3:])] == 0.0 for d in part['padded_docs'])
    # 错误：负分、重复候选、语料外文档、语料不足、重复语料 ID
    neg = scores.copy()
    neg[0] = -0.1
    with pytest.raises(ValueError):
        RT.bm25_top150_padded(neg, ids)
    with pytest.raises(ValueError):
        RT.bm25_top150_padded(scores, ids, docs=['doc005', 'doc005'])
    with pytest.raises(ValueError):
        RT.bm25_top150_padded(scores, ids, docs=['missing'])
    with pytest.raises(ValueError):
        RT.bm25_top150_padded(np.zeros(100), ids[:100], limit=150)
    dup_ids = list(ids)
    dup_ids[1] = dup_ids[0]
    with pytest.raises(ValueError):
        RT.bm25_top150_padded(scores, dup_ids)

    # 加权 RRF 纯函数：Σ w/(60+rank)，同分按语料下标升序
    views = {
        'b1': (np.asarray([2, 0]), np.asarray([0.5, 0.4])),
        'df': (np.asarray([0, 1]), np.asarray([0.6, 0.3])),
    }
    weights = {'b1': 1.0, 'df': 1.5}
    rrf = RT.rrf_top150(views, weights, rrf_k=60.0, depth=150)
    manual = {
        2: 1.0 / 61.0,
        0: 1.0 / 62.0 + 1.5 / 61.0,
        1: 1.5 / 62.0,
    }
    expected_order = sorted(manual, key=lambda d: (-manual[d], d))
    assert rrf['doc_indices'].tolist() == expected_order
    for idx, score in zip(rrf['doc_indices'].tolist(), rrf['scores'].tolist()):
        assert score == pytest.approx(manual[idx], abs=1e-15)
    # 对称视图产生同分：较小语料下标优先
    tie_rrf = RT.rrf_top150(
        {'a': (np.asarray([1]), np.asarray([1.0])),
         'b': (np.asarray([0]), np.asarray([1.0]))},
        {'a': 1.0, 'b': 1.0}, rrf_k=60.0, depth=150)
    assert tie_rrf['doc_indices'].tolist() == [0, 1]
    assert tie_rrf['scores'][0] == pytest.approx(tie_rrf['scores'][1])
    with pytest.raises(ValueError):
        RT.rrf_top150({'a': (np.asarray([1, 1]), np.asarray([1.0, 1.0]))},
                      {'a': 1.0})
    with pytest.raises(KeyError):
        RT.rrf_top150({'a': (np.asarray([1]), np.asarray([1.0]))},
                      {'b': 1.0})

    # R-base 重放哈希纯函数：与 canonical fingerprint 手算一致且对顺序敏感
    qrows = [
        {'split': 'train', 'domain': 'biology', 'conversation': 'c1', 'turn': 2},
        {'split': 'train', 'domain': 'biology', 'conversation': 'c0', 'turn': 1},
    ]
    manual_q = J.fingerprint([
        ['train', 'biology', 'c1', 2], ['train', 'biology', 'c0', 1]])
    assert J.query_keys_hash(qrows) == manual_q
    assert J.query_keys_hash(list(reversed(qrows))) != manual_q
    changed = copy.deepcopy(qrows)
    changed[0]['turn'] = 3
    assert J.query_keys_hash(changed) != manual_q
    topics = ['t1', 't2']
    docs = [['a', 'b'], ['c', 'd']]
    manual_c = J.fingerprint([['t1', ['a', 'b']], ['t2', ['c', 'd']]])
    assert J.candidate_order_hash(topics, docs) == manual_c
    assert J.candidate_order_hash(topics, [['b', 'a'], ['c', 'd']]) != manual_c
    assert J.candidate_order_hash(['t2', 't1'], docs) != manual_c
    assert J.candidate_order_hash(['t1', 't2'],
                                  (('a', 'b'), ('c', 'd'))) == manual_c
    # 来源候选表 candidate_hash 与按 topic/doc 矩阵重算一致（R-base 重放核对口径）
    env = _env(tmp_path)
    base = C.load_train_baseline(env.cfg, 'biology')
    meta = J.read_json(env.S / 'shared' / 'train' / 'biology' /
                       'candidates.meta.json')
    top = [str(t) for t in base['topics'].tolist()]
    assert J.candidate_order_hash(top, base['docs150'].tolist()) == \
        meta['candidate_hash']
    qrows_src = J.queries('biology', 'train', env.cfg)
    assert J.query_keys_hash(qrows_src) == meta['query_hash']


# --------------------------------------------------------------------------- 12. 新 CLI dry-run 与行完整性

def test_pipeline_cli_dry_run_and_complete_checks(tmp_path, capsys):
    env = _env(tmp_path)
    fresh_root = tmp_path / 'dry_root'
    rc = P.main(['--config', str(env.cfg_path), '--root', str(fresh_root),
                 '--stage', 'preflight', '--dry-run'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out['stage'] == 'preflight' and out['dry_run'] is True
    assert out['rows'] == {'ranking': 82, 'coverage': 5}
    assert not (fresh_root / 'manifest.json').exists()

    rc = P.main(['--config', str(env.cfg_path), '--root', str(fresh_root),
                 '--stage', 'predict', '--ids', 'A111', '--dry-run'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out['stage'] == 'predict' and out['dry_run'] is True
    assert [r['id'] for r in out['rows']] == ['A111']
    assert not (fresh_root / 'oof' / 'A111' / 'biology.npz').exists()

    # dry-run 不写文件；实际预测后行完整性检查与缺折拒绝
    P.stage_predict(env.root, env.cfg, ids=['A111'], resume=True)
    row = C.row_by_id(env.cfg, 'A111')
    expected_turns = len(J.queries('biology', 'train', env.cfg))
    ok, detail = P._check_row_complete_for_seal(env.root, env.cfg, row,
                                                env.domains, expected_turns)
    assert ok is True and detail['turns'] == expected_turns
    meta_path = env.root / 'oof' / 'A111' / 'row_meta.json'
    meta = J.read_json(meta_path)
    orig = meta_path.read_bytes()
    meta['status'] = 'partial'
    J.atomic_json(meta_path, meta)
    ok, detail = P._check_row_complete_for_seal(env.root, env.cfg, row,
                                                env.domains, expected_turns)
    assert ok is False and 'row_status=partial' in detail['reason']
    meta_path.write_bytes(orig)
