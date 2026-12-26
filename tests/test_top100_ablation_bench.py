"""最佳方案消融成本计时协议测试。

全部使用合成 Train 查询行、合成缓存数组与依赖注入 runner；不加载任何模型，
不读取服务器数据、Dev 标签或真实运行目录。
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common import top100_ablation as C  # noqa: E402
from evaluation import top100_ablation_bench as B  # noqa: E402

BENCH_IDS = ['A111', 'A101', 'A110', 'K-local10', 'K-local20', 'K-local30',
             'K-local50', 'K-view10', 'K-view20']
EXPECTED_PAIRS = {
    'A111': 220, 'A101': 120, 'A110': 100,
    'K-local10': 130, 'K-local20': 140, 'K-local30': 150, 'K-local50': 170,
    'K-view10': 140, 'K-view20': 180,
}


def _cfg(domains=None, **bench):
    cfg = copy.deepcopy(C.load_config())
    if domains is not None:
        cfg['domains'] = list(domains)
    cfg.setdefault('benchmark', {}).update(bench)
    return cfg


def _queries(domains, n_conv=3, turns=2, prefix=''):
    out = {}
    for domain in domains:
        rows = []
        for c in range(n_conv):
            conv = f'{prefix}{domain}_c{c}'
            for t in range(turns):
                rows.append({
                    'split': 'train', 'domain': domain,
                    'conversation': conv, 'turn': t,
                    'depth': t, 'topic': f'{conv}_turn_{t}',
                    'query': f'query {c}/{t}', 'history': f'hist {c}/{t}',
                    # 标注意外字段必须被丢弃
                    'answer': 'LEAK', 'gold_doc_ids': ['LEAK'],
                })
        out[domain] = rows
    return out


def _cached_for(domains, queries, seed=7):
    rng = np.random.default_rng(seed)
    cached = {}
    for domain in domains:
        rows = queries[domain]
        n = len(rows)
        topics = [r['topic'] for r in rows]
        base_index = np.stack([rng.permutation(150)[:100] for _ in range(n)]).astype(np.int64)
        x = np.sort(rng.normal(size=(n, 100)), axis=1)[:, ::-1].astype(np.float32)
        p = rng.normal(size=(n, 100)).astype(np.float32)
        t = rng.normal(size=(n, 100)).astype(np.float32)
        g = rng.normal(size=(n, 100)).astype(np.float32)
        views = {k: rng.normal(size=(n, 30)).astype(np.float32)
                 for k in ('U', 'C', 'A', 'Q')}
        baseline = {
            'topics': np.asarray(topics, dtype=str),
            'conversation': np.asarray([r['conversation'] for r in rows], dtype=str),
            'turn': np.asarray([r['turn'] for r in rows], dtype=np.int64),
            'fold': np.asarray([int(r['conversation'].rsplit('c', 1)[1]) % 5
                                for r in rows], dtype=np.int64),
            'base_index': base_index,
            'doc_ids': np.asarray([[f'{domain}_doc{doc}' for doc in range(100)]
                                   for _ in range(n)], dtype=str),
            'base_score': x,
        }
        cached[domain] = {
            'domain': domain, 'baseline': baseline, 'x': x, 'p': p, 't': t,
            'g': g, 'views': views,
        }
    return cached


class _StepClock:
    def __init__(self, step=0.25):
        self.step = float(step)
        self.now = 0.0

    def __call__(self):
        self.now += self.step
        return self.now


class _FakeRunner(B.BenchRunner):
    """合成执行器：按固定样本轮数返回计时/前向/缓存账本，可选覆盖预测。"""

    def __init__(self, cached, *, return_predictions=True, fail_ids=(),
                 prediction_offset=0.0, override_forward=None, throughput=True):
        self.cached = cached
        self.return_predictions = return_predictions
        self.fail_ids = set(fail_ids)
        self.prediction_offset = float(prediction_offset)
        self.override_forward = override_forward
        self.throughput = throughput
        self.calls = []
        self.warmup_calls = []
        self.prepare_calls = []
        self.fixed_batch_calls = 0

    def prepare(self, condition_id, mode, *, sample, cfg, root, device):
        self.prepare_calls.append((condition_id, mode))

    def _predictions(self, condition_id, cfg, sample):
        row = C.row_by_id(cfg, condition_id)
        spec = B.k_verification_spec(cfg, row)
        out = {}
        for domain, domain_rows in (sample.get('rows_by_domain') or {}).items():
            topics = [str(r['topic']) for r in domain_rows]
            c = self.cached[domain]
            idx = [list(map(str, c['baseline']['topics'])).index(t) for t in topics]
            pd = {'topics': topics}
            if spec['adapter_depth'] is not None:
                k = int(spec['adapter_depth'])
                arr = c['t'][idx, :k].astype(np.float64) + self.prediction_offset
                pd['adapter_t'] = arr
            if spec['view_depth'] is not None:
                k = int(spec['view_depth'])
                pd['views'] = {
                    v: c['views'][v][idx, :k].astype(np.float64) + self.prediction_offset
                    for v in spec['views']
                }
            out[domain] = pd
        return out

    def run_round(self, condition_id, mode, *, phase, repeat, sample, cfg,
                  root, device):
        self.calls.append((condition_id, mode, phase, repeat))
        if phase == 'warmup':
            self.warmup_calls.append((condition_id, mode, repeat))
        if condition_id in self.fail_ids:
            raise RuntimeError(f'fake failure for {condition_id}')
        row = C.row_by_id(cfg, condition_id)
        work = B.condition_work_spec(cfg, row)
        turns = int(sample['turns_total'])
        expected_pairs = work['pairs_per_turn'] * turns
        if mode == 'cache_hit':
            fwd = 0
            hits = expected_pairs
            calls = 0
            tokens = 0
        else:
            fwd = expected_pairs
            hits = 0
            calls = max(1, turns)
            tokens = expected_pairs * 11
        if self.override_forward is not None:
            fwd = int(self.override_forward(mode, expected_pairs))
        out = {
            'latencies_seconds': [0.02 + 0.01 * i for i in range(turns)],
            'calls': calls,
            'forward_pairs': fwd,
            'cache_hits': hits,
            'prompt_tokens': tokens,
            'peak_memory_mb': 512.0 if mode != 'cache_hit' else 64.0,
            'model_load_s': 0.75 if mode == 'cold_start' else None,
            'train_seconds': 0.0,
        }
        if self.return_predictions and mode in ('cold_start', 'warm_nocache'):
            out['predictions'] = self._predictions(condition_id, cfg, sample)
        return out

    def measure_fixed_batch(self, condition_id, *, sample, cfg, root, device,
                            batch_size=8):
        self.fixed_batch_calls += 1
        if not self.throughput:
            return {'status': 'not_run', 'reason': 'fake_no_throughput'}
        return {
            'status': 'measured', 'component': 'fake_adapter',
            'batch_size': batch_size, 'batches': 3, 'pairs': batch_size * 3,
            'seconds': 0.3, 'pairs_per_second': 80.0, 'tokens': 240,
            'prompts_total': 32, 'notes': 'synthetic',
        }


# --------------------------------------------------------------------------- 配置与工作量


def test_benchmark_conditions_work_specs_and_k_specs():
    cfg = C.load_config()
    assert cfg['benchmark']['conditions'] == BENCH_IDS
    assert cfg['benchmark']['conversation_per_domain_max'] == 10
    assert cfg['benchmark']['sample_seed'] == 42
    assert cfg['benchmark']['warmup_rounds'] == 10
    assert cfg['benchmark']['repeats'] == 3
    for rid, pairs in EXPECTED_PAIRS.items():
        row = C.row_by_id(cfg, rid)
        work = B.condition_work_spec(cfg, row)
        assert work['pairs_per_turn'] == pairs, rid
        assert B.expected_pairs_for_turns(work, 7) == pairs * 7
        assert work['scope'] == B.SCOPE
        assert 'x' in work['shared_cached_not_counted']
    # 适配器/视角激活判断
    assert B.condition_work_spec(cfg, C.row_by_id(cfg, 'A101'))['adapter']['active'] is False
    assert B.condition_work_spec(cfg, C.row_by_id(cfg, 'A110'))['views']['active'] is False
    assert B.condition_work_spec(cfg, C.row_by_id(cfg, 'A111'))['adapter']['depth_read'] == 100
    assert B.condition_work_spec(cfg, C.row_by_id(cfg, 'K-local30'))['adapter']['depth_read'] == 30
    assert B.condition_work_spec(cfg, C.row_by_id(cfg, 'K-view20'))['views']['depth_read'] == 20


def test_k_verification_specs():
    cfg = C.load_config()
    assert B.k_verification_spec(cfg, C.row_by_id(cfg, 'A111')) == {
        'required': False, 'kind': None, 'adapter_depth': None,
        'view_depth': None, 'views': []}
    local = B.k_verification_spec(cfg, C.row_by_id(cfg, 'K-local10'))
    assert local == {'required': True, 'kind': 'adapter_local',
                     'adapter_depth': 10, 'view_depth': None, 'views': []}
    view = B.k_verification_spec(cfg, C.row_by_id(cfg, 'K-view20'))
    assert view['required'] and view['kind'] == 'views_local'
    assert view['view_depth'] == 20 and view['views'] == ['U', 'C', 'A', 'Q']
    assert view['adapter_depth'] is None


def test_signatures_are_deterministic_and_parameter_sensitive():
    cfg = C.load_config()
    rid = 'K-local10'
    row = C.row_by_id(cfg, rid)
    base = B.condition_signature(cfg, row, 'sample-hash', device='cuda',
                                 code_sha='a' * 40)
    assert base == B.condition_signature(cfg, row, 'sample-hash', device='cuda',
                                         code_sha='a' * 40)
    assert base != B.condition_signature(cfg, row, 'sample-hash', device='cpu',
                                         code_sha='a' * 40)
    assert base != B.condition_signature(cfg, row, 'sample-hash', device='cuda',
                                         code_sha='b' * 40)
    assert base != B.condition_signature(cfg, row, 'other-sample', device='cuda',
                                         code_sha='a' * 40)
    # 修改 override 参数后签名改变
    cfg2 = copy.deepcopy(cfg)
    C.row_by_id(cfg2, rid)['override']['adapter_norm'] = 11
    C.row_by_id(cfg2, rid)['override']['adapter_support'] = 11
    changed = B.condition_signature(cfg2, C.row_by_id(cfg2, rid), 'sample-hash',
                                    device='cuda', code_sha='a' * 40)
    assert changed != base
    all_sig = B.benchmark_signature(cfg, 'sample-hash', BENCH_IDS,
                                    device='cuda', code_sha='a' * 40)
    assert all_sig == B.benchmark_signature(cfg, 'sample-hash', BENCH_IDS,
                                            device='cuda', code_sha='a' * 40)
    assert all_sig != B.benchmark_signature(cfg, 'sample-hash', BENCH_IDS[:1],
                                            device='cuda', code_sha='a' * 40)


# --------------------------------------------------------------------------- 抽样


def test_sample_selection_complete_conversations_hash_and_no_labels():
    cfg = _cfg(['d1', 'd2'])
    queries = _queries(['d1', 'd2'], n_conv=5, turns=3)
    sample = B.select_benchmark_sample(cfg, queries, max_conversations=2)
    assert sample['schema'] == B.SCHEMA_SAMPLE
    assert sample['split'] == 'train'
    assert sample['seed'] == 42
    assert sample['max_conversations_per_domain'] == {
        'config': 10, 'requested_override': 2, 'effective': 2}
    assert sample['domains'] == ['d1', 'd2']
    assert sample['domains_count'] == 2
    assert sample['conversations_total'] == 4
    assert sample['turns_total'] == 12
    for domain in ('d1', 'd2'):
        convs = sample['conversations_by_domain'][domain]
        assert len(convs) == 2
        rows = sample['rows_by_domain'][domain]
        assert {r['conversation'] for r in rows} == set(convs)
        # 完整对话：每段被选中的对话包含全部 3 轮
        assert sample['turns_by_domain'][domain] == 6
        for conv in convs:
            assert sorted(r['turn'] for r in rows if r['conversation'] == conv) == [0, 1, 2]
        # 白名单字段清理：不得保留 answer/gold_doc_ids
        for r in rows:
            assert set(r) <= set(B._WHITELIST_FIELDS)
            assert 'LEAK' not in json.dumps(r, ensure_ascii=False)
    # 样本键哈希按设计键字段
    keys_payload = [[k['split'], k['domain'], k['conversation'], k['turn']]
                    for k in sample['keys']]
    expect_hash = __import__('common.joint', fromlist=['joint']).fingerprint({
        'schema': B.SCHEMA_SAMPLE,
        'key_fields': ['split', 'domain', 'conversation', 'turn'],
        'keys': keys_payload,
    })
    assert sample['sample_hash'] == sample['sample_keys_hash'] == expect_hash
    # 行序打乱不改变样本与哈希
    shuffled = {d: list(reversed(rows)) for d, rows in queries.items()}
    sample2 = B.select_benchmark_sample(cfg, shuffled, max_conversations=2)
    assert sample2['sample_hash'] == sample['sample_hash']
    assert sample2['conversations_by_domain'] == sample['conversations_by_domain']
    # 换种子改变子集
    other = B.select_benchmark_sample(cfg, queries, max_conversations=2, seed=43)
    assert other['sample_hash'] != sample['sample_hash']
    # 配置上限约束：超大覆盖被截到 10，但只有 5 段可用
    capped = B.select_benchmark_sample(cfg, queries, max_conversations=999)
    assert capped['max_conversations_per_domain']['effective'] == 10
    assert capped['conversations_total'] == 10
    # manifest 去掉逐轮原文
    manifest = B.sample_manifest(sample)
    assert 'rows_by_domain' not in manifest
    assert manifest['sample_hash'] == sample['sample_hash']
    assert manifest['turns_by_domain'] == sample['turns_by_domain']
    json.dumps(manifest, ensure_ascii=False)


def test_sample_selection_query_loader_and_validation():
    cfg = _cfg(['dx'])
    loaded = {'dx': [{'split': 'train', 'domain': 'dx', 'conversation': 'c0',
                      'turn': 0, 'topic': 'c0_turn_0', 'query': 'q',
                      'history': ''}]}
    calls = []

    def loader(domain):
        calls.append(domain)
        return loaded[domain]

    sample = B.select_benchmark_sample(cfg, query_loader=loader)
    assert calls == ['dx']
    assert sample['turns_total'] == 1
    bad = copy.deepcopy(loaded)
    bad['dx'][0]['split'] = 'dev'
    with pytest.raises(ValueError):
        B.select_benchmark_sample(cfg, bad)
    bad = copy.deepcopy(loaded)
    bad['dx'][0]['domain'] = 'other'
    with pytest.raises(ValueError):
        B.select_benchmark_sample(cfg, bad)
    dup = _queries(['dx'], n_conv=1, turns=2)
    dup['dx'][1]['topic'] = dup['dx'][0]['topic']
    with pytest.raises(ValueError):
        B.select_benchmark_sample(cfg, dup)
    with pytest.raises(ValueError):
        B.select_benchmark_sample(cfg, loaded, max_conversations=0)


# --------------------------------------------------------------------------- 调度与统计


def test_schedule_interleaved_latin_square_deterministic():
    first = B.build_mode_schedule('sig', 3)
    assert first == B.build_mode_schedule('sig', 3)
    assert len(first) == 3
    seen_positions = {m: [] for m in B.MODES}
    for r, block in enumerate(first):
        assert block['repeat'] == r
        order = block['order']
        assert sorted(order) == sorted(B.MODES)
        assert len(set(order)) == len(order)
        for pos, mode in enumerate(order):
            seen_positions[mode].append(pos)
    # 三轮中每个模式各占每个位置一次
    for mode in B.MODES:
        assert sorted(seen_positions[mode]) == [0, 1, 2]
    # 不同签名/种子至少产生一个不同次序（不要求某个特定排列）
    others = [tuple(sum((list(b['order']) for b in B.build_mode_schedule(s, 3)), []))
              for s in ('a', 'b', 'c', 'd', 'e')]
    assert len(set(others)) >= 1
    assert any(list(seq) != sum((list(b['order']) for b in first), [])
               for seq in others)
    with pytest.raises(ValueError):
        B.build_mode_schedule('sig', 0)
    with pytest.raises(ValueError):
        B.build_mode_schedule('sig', 2, ['a', 'a'])


def test_percentile_and_latency_summary_match_numpy():
    data = [0.5, 0.1, 0.2, 1.3, 0.9, 0.4]
    for q in (0, 10, 25, 50, 75, 95, 100):
        assert B.percentile(data, q) == pytest.approx(
            float(np.percentile(data, q)), rel=0, abs=1e-15)
    assert B.percentile([3.0], 95) == 3.0
    summary = B.summarize_latencies(data)
    assert summary['count'] == len(data)
    assert summary['sum_s'] == pytest.approx(sum(data))
    assert summary['mean_s'] == pytest.approx(np.mean(data))
    assert summary['p50_s'] == pytest.approx(float(np.percentile(data, 50)))
    assert summary['p95_s'] == pytest.approx(float(np.percentile(data, 95)))
    for bad in ([], [-0.1], [float('nan')], [float('inf')]):
        with pytest.raises(ValueError):
            B.summarize_latencies(bad)
    with pytest.raises(ValueError):
        B.percentile([], 50)
    with pytest.raises(ValueError):
        B.percentile([1.0], 101)


def test_cache_accounting_modes_and_errors():
    ok_warm = B.check_cache_accounting('warm_nocache', 120, 120, 0)
    assert ok_warm['ok'] and not ok_warm['errors']
    ok_cold = B.check_cache_accounting('cold_start', 120, 120, 0)
    assert ok_cold['ok']
    ok_hit = B.check_cache_accounting('cache_hit', 120, 0, 120)
    assert ok_hit['ok']
    bad_warm = B.check_cache_accounting('warm_nocache', 120, 119, 0)
    assert not bad_warm['ok'] and any('forward_pairs_mismatch' in e
                                      for e in bad_warm['errors'])
    bad_hit_forward = B.check_cache_accounting('cache_hit', 120, 1, 120)
    assert not bad_hit_forward['ok']
    bad_hit_missing = B.check_cache_accounting('cache_hit', 120, 0, None)
    assert not bad_hit_missing['ok'] and 'missing_cache_hits' in bad_hit_missing['errors']
    bad_missing_fwd = B.check_cache_accounting('cold_start', 120, None, None)
    assert not bad_missing_fwd['ok'] and 'missing_forward_pairs' in bad_missing_fwd['errors']
    bad_hits = B.check_cache_accounting('warm_nocache', 120, 120, 3)
    assert not bad_hits['ok']
    with pytest.raises(ValueError):
        B.check_cache_accounting('bogus', 1, 0, 0)


def test_normalize_aggregate_and_derive_cost_fields():
    expected_pairs = 12
    def raw(mode, forward):
        return {
            'latencies_seconds': [0.1, 0.2, 0.3, 0.4],
            'calls': 2, 'forward_pairs': forward,
            'cache_hits': expected_pairs if mode == 'cache_hit' else 0,
            'tokens': 0 if mode == 'cache_hit' else 444,
            'peak_memory_mb': 300.0 if mode != 'cache_hit' else 50.0,
            'model_load_s': 0.5 if mode == 'cold_start' else None,
            'train_seconds': 0.0,
        }
    modes = {
        'cold_start': expected_pairs,
        'warm_nocache': expected_pairs,
        'cache_hit': 0,
    }
    aggs = {}
    for mode, fwd in modes.items():
        recs = []
        for r in range(3):
            norm = B.normalize_round_output(
                raw(mode, fwd), condition_id='A111', mode=mode, repeat=r,
                wall_s=1.0 + 0.1 * r)
            assert norm['latency_summary']['p95_s'] == pytest.approx(0.385)
            recs.append(norm)
        agg = B.aggregate_mode_repeats(
            mode, recs, expected_repeats=3, expected_pairs=expected_pairs)
        assert agg['accounting_ok'] and agg['consistency_ok']
        assert agg['counts']['forward_pairs_count']['value'] == fwd
        assert agg['counts']['gpu_peak_mib_max'] == (
            300.0 if mode != 'cache_hit' else 50.0)
        assert agg['latency_p50_s']['median_of_repeats'] == pytest.approx(0.25)
        assert agg['latency_p50_s']['pooled'] == pytest.approx(0.25)
        assert agg['latency_p95_s']['median_of_repeats'] == pytest.approx(0.385)
        assert agg['latency_p95_s']['pooled'] == pytest.approx(0.4)
        aggs[mode] = agg
    cost = B.derive_cost_fields(
        aggs, status='measured', verification_status='not_applicable')
    assert cost['train_seconds'] == 0.0
    assert cost['inference_seconds'] == pytest.approx(1.1)  # warm wall median
    assert cost['gpu_hours'] == pytest.approx(1.1 / 3600.0)
    assert cost['scored_pairs'] == expected_pairs
    assert cost['peak_memory_mb'] == 300.0
    assert cost['light_calls'] == 2
    assert cost['cache_hits'] == 0
    assert set(cost) == set(B.COST_FIELD_NAMES)
    # 非 measured 或未通过核验一律 NA
    for status in ('failed', 'not_run', 'measured_unverified', 'verification_failed'):
        na = B.derive_cost_fields(aggs, status=status,
                                  verification_status='failed')
        assert all(v is None for v in na.values())
    na2 = B.derive_cost_fields(aggs, status='measured',
                               verification_status='not_run')
    assert all(v is None for v in na2.values())
    # 重复计数不一致使 aggregate 不一致并留下审计错误
    bad_recs = []
    for r in range(3):
        rr = raw('warm_nocache', expected_pairs if r != 1 else expected_pairs - 1)
        bad_recs.append(B.normalize_round_output(
            rr, condition_id='A111', mode='warm_nocache', repeat=r,
            wall_s=1.0))
    bad = B.aggregate_mode_repeats(
        'warm_nocache', bad_recs, expected_repeats=3,
        expected_pairs=expected_pairs)
    assert not bad['consistency_ok']
    assert not bad['accounting_ok']
    assert any('inconsistent' in e for e in bad['errors'])
    # normalize 缺字段报错
    with pytest.raises(ValueError):
        B.normalize_round_output({}, condition_id='A111', mode='cold_start',
                                 repeat=0, wall_s=1.0)


# --------------------------------------------------------------------------- K 核验


def _verify_fixture(domains=('d1',)):
    cfg = _cfg(list(domains))
    queries = _queries(list(domains), n_conv=2, turns=2)
    cached = _cached_for(list(domains), queries)
    # 用每个域全部行当样本，便于直接构造预测
    sample = {
        'schema': B.SCHEMA_SAMPLE,
        'topics_by_domain': {d: [r['topic'] for r in queries[d]] for d in domains},
        'keys': [{'split': 'train', 'domain': d, 'conversation': r['conversation'],
                  'turn': r['turn'], 'topic': r['topic']}
                 for d in domains for r in queries[d]],
    }
    sample['sample_hash'] = 'verify-hash'
    return cfg, sample, cached


def test_verify_k_condition_local_and_view_pass_and_not_run():
    cfg, sample, cached = _verify_fixture()
    # K-local10
    row = C.row_by_id(cfg, 'K-local10')
    preds = {}
    for d in sample['topics_by_domain']:
        c = cached[d]
        preds[d] = {'topics': sample['topics_by_domain'][d],
                    'adapter_t': c['t'][:, :10].astype(np.float64).copy()}
    res = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                               cached_by_domain=cached,
                               predictions_by_domain=preds)
    assert res['status'] == 'passed'
    assert res['required'] and res['kind'] == 'adapter_local'
    assert res['turns_checked'] == 4
    assert res['max_raw_abs_diff'] == 0.0
    assert res['max_fusion_abs_diff'] == 0.0
    assert res['order_matches'] is True
    # K-view20 uses all four views at depth 20
    row = C.row_by_id(cfg, 'K-view20')
    preds_v = {}
    for d in sample['topics_by_domain']:
        c = cached[d]
        preds_v[d] = {'topics': sample['topics_by_domain'][d],
                      'views': {v: c['views'][v][:, :20].astype(np.float64).copy()
                                for v in ('U', 'C', 'A', 'Q')}}
    res_v = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                 cached_by_domain=cached,
                                 predictions_by_domain=preds_v)
    assert res_v['status'] == 'passed'
    assert res_v['kind'] == 'views_local'
    assert res_v['max_raw_abs_diff'] == 0.0
    # 缺预测 -> not_run（绝不伪造）
    missing = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                   cached_by_domain=cached,
                                   predictions_by_domain=None)
    assert missing['status'] == 'not_run'
    assert 'no_predictions_from_runner' in missing['reason']
    # 非 K 条件不适用
    a111 = B.verify_k_condition(cfg=cfg, row=C.row_by_id(cfg, 'A111'),
                                sample=sample, cached_by_domain=cached,
                                predictions_by_domain=None)
    assert a111['status'] == 'not_applicable' and not a111['required']


def test_verify_k_condition_detects_raw_fusion_order_and_oof_errors():
    cfg, sample, cached = _verify_fixture()
    row = C.row_by_id(cfg, 'K-local10')
    preds = {}
    for d in sample['topics_by_domain']:
        c = cached[d]
        preds[d] = {'topics': sample['topics_by_domain'][d],
                    'adapter_t': c['t'][:, :10].astype(np.float64).copy()}
    # 原始分偏移
    bad_raw = copy.deepcopy(preds)
    for d in bad_raw:
        bad_raw[d]['adapter_t'][0, 0] += 0.05
    res = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                               cached_by_domain=cached,
                               predictions_by_domain=bad_raw)
    assert res['status'] == 'failed'
    assert res['max_raw_abs_diff'] == pytest.approx(0.05)
    assert any('adapter_raw_diff' in e for e in res['errors'])
    # 预测形状不足
    short = copy.deepcopy(preds)
    for d in short:
        short[d]['adapter_t'] = short[d]['adapter_t'][:, :5]
    res_short = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                     cached_by_domain=cached,
                                     predictions_by_domain=short)
    assert res_short['status'] == 'failed'
    assert any('prediction_shape' in e for e in res_short['errors'])
    # topic 顺序错误
    bad_topics = copy.deepcopy(preds)
    for d in bad_topics:
        bad_topics[d]['topics'] = list(reversed(bad_topics[d]['topics']))
    res_topics = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                      cached_by_domain=cached,
                                      predictions_by_domain=bad_topics)
    assert res_topics['status'] == 'failed'
    # 融合完整一致时 OOF 也可比对；篡改 OOF 分数/次序应失败
    cached_oof = {}
    for d in sample['topics_by_domain']:
        comp = B.F.compose_condition(cfg, row, cached[d])
        cached_oof[d] = {
            'topics': list(sample['topics_by_domain'][d]),
            'final_score': np.asarray(comp['final_score'], dtype=np.float64),
            'order_local': np.asarray(comp['order_local'], dtype=np.int64),
        }
    ok_oof = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                  cached_by_domain=cached,
                                  predictions_by_domain=preds,
                                  cached_oof_by_domain=cached_oof)
    assert ok_oof['status'] == 'passed'
    assert ok_oof['p0_oof_compared_domains'] == list(sample['topics_by_domain'])
    bad_oof = copy.deepcopy(cached_oof)
    d0 = next(iter(bad_oof))
    bad_oof[d0]['final_score'][0, 0] += 1.0
    fail_oof = B.verify_k_condition(cfg=cfg, row=row, sample=sample,
                                    cached_by_domain=cached,
                                    predictions_by_domain=preds,
                                    cached_oof_by_domain=bad_oof)
    assert fail_oof['status'] == 'failed'
    assert any('oof_fusion_score_diff' in e for e in fail_oof['errors'])


# --------------------------------------------------------------------------- 端到端（依赖注入）


def _e2e_fixture(tmp_path, *, return_predictions=True, fail_ids=(),
                 prediction_offset=0.0, override_forward=None, throughput=True):
    cfg = _cfg(['d1', 'd2'])
    queries = _queries(['d1', 'd2'], n_conv=4, turns=2)
    cached = _cached_for(['d1', 'd2'], queries, seed=11)
    runner = _FakeRunner(cached, return_predictions=return_predictions,
                         fail_ids=fail_ids, prediction_offset=prediction_offset,
                         override_forward=override_forward, throughput=throughput)
    syncs = []
    clock = _StepClock(0.25)
    root = Path(tmp_path)
    return {
        'cfg': cfg, 'queries': queries, 'cached': cached, 'runner': runner,
        'syncs': syncs, 'clock': clock, 'root': root,
        'sync_fn': lambda: syncs.append('sync'),
    }


def _run_fixture(fx, conditions, *, resume=False, code_sha='a' * 40,
                 max_conversations=1):
    return B.run_benchmark(
        fx['root'], fx['cfg'], conditions=conditions, device='cpu',
        resume=resume, max_conversations=max_conversations,
        runner=fx['runner'], query_loader=lambda d: fx['queries'][d],
        fixed_inputs_loader=lambda c, d: fx['cached'][d],
        sync_fn=fx['sync_fn'], clock=fx['clock'], code_sha=code_sha)


def test_run_benchmark_dry_run_plans_without_writing(tmp_path):
    fx = _e2e_fixture(tmp_path / 'root')
    out = B.run_benchmark(
        fx['root'], fx['cfg'], conditions=['A111', 'K-local10'], device='cpu',
        dry_run=True, max_conversations=2,
        query_loader=lambda d: fx['queries'][d],
        sync_fn=fx['sync_fn'], clock=fx['clock'], code_sha='a' * 40)
    assert out['stage'] == 'bench' and out['dry_run'] is True
    assert out['schema'] == B.SCHEMA_BENCH
    assert [c['id'] for c in out['conditions']] == ['A111', 'K-local10']
    for cond in out['conditions']:
        assert cond['status'] == 'planned'
        assert len(cond['planned_schedule']) == 3
        assert cond['pairs_per_pass'] == EXPECTED_PAIRS[cond['id']] * 8  # 2 域 x 2 对话 x 2 轮
    assert out['protocol']['sample_manifest']['turns_total'] == 8
    assert not fx['root'].exists()
    # 抽样失败在 dry-run 中只记录原因，不崩溃、不写文件
    def bad_loader(domain):
        raise FileNotFoundError('no data')
    out2 = B.run_benchmark(
        fx['root'], fx['cfg'], conditions=['A111'], dry_run=True,
        query_loader=bad_loader)
    assert out2['protocol']['sample_manifest'] is None
    assert 'FileNotFoundError' in out2['protocol']['sample_error']
    assert not fx['root'].exists()


def test_run_benchmark_measured_k_resume_and_report_contract(tmp_path):
    fx = _e2e_fixture(tmp_path / 'root')
    out = _run_fixture(fx, ['A111', 'K-local10', 'K-view10'])
    assert out['schema'] == B.SCHEMA_BENCH
    assert out['sample']['turns'] == 4  # 2 域 x 1 对话 x 2 轮
    assert out['sample']['conversations'] == 2
    for rid in ('A111', 'K-local10', 'K-view10'):
        assert out['conditions'][rid]['status'] == 'measured', rid
        assert out['conditions'][rid]['verification_status'] == (
            'not_applicable' if rid == 'A111' else 'passed')
        assert out['conditions'][rid]['inference_seconds'] == pytest.approx(0.25)
        assert out['conditions'][rid]['scored_pairs'] == EXPECTED_PAIRS[rid] * 4
        assert out['conditions'][rid]['peak_memory_mb'] == 512.0
    # 其余默认基准条件显式 not_run
    for rid in BENCH_IDS:
        if rid in ('A111', 'K-local10', 'K-view10'):
            continue
        assert out['conditions'][rid]['status'] == 'not_run'
        assert out['conditions'][rid]['reason'] == 'not_requested'
        assert out['conditions'][rid]['inference_seconds'] is None
    assert len(out['not_run_ids']) == 6
    # 文件与 schema
    bench = json.loads((fx['root'] / 'bench' / 'bench.json').read_text(encoding='utf-8'))
    costs = json.loads((fx['root'] / 'reports' / 'costs_raw.json').read_text(encoding='utf-8'))
    assert bench['schema'] == B.SCHEMA_BENCH
    assert costs['schema'] == B.SCHEMA_COSTS_RAW
    assert len(bench['conditions']) == len(BENCH_IDS)
    assert len(costs['rows']) == len(BENCH_IDS)
    assert bench['protocol']['sample_manifest']['sample_hash'] == out['sample_hash']
    assert bench['protocol']['scope'] == B.SCOPE
    assert bench['protocol']['warmup_rounds'] == 10
    assert bench['protocol']['repeats'] == 3
    by_id = {c['id']: c for c in bench['conditions']}
    k_cond = by_id['K-local10']
    assert k_cond['verification']['status'] == 'passed'
    assert k_cond['verification']['turns_checked'] == 4
    assert k_cond['timing']['fixed_batch_throughput']['status'] == 'measured'
    assert k_cond['timing']['fixed_batch_throughput']['batch_size'] == 8
    assert k_cond['timing']['scope'] == B.SCOPE
    assert k_cond['timing']['excluded_stages'] == list(B.EXCLUDED_STAGES)
    # 每模式 3 次重复、每轮模式各出现一次
    for mode in B.MODES:
        agg = k_cond['timing']['modes'][mode]
        assert agg['repeat_count'] == 3
        assert [r['repeat'] for r in agg['repeats']] == [0, 1, 2]
        assert agg['accounting_ok'] and agg['consistency_ok']
        assert agg['counts']['total_requests'] == 12
    # 热身 10 轮 x 2 种暖模式
    warm_modes = {}
    for rid, mode, rep in fx['runner'].warmup_calls:
        warm_modes.setdefault((rid, mode), []).append(rep)
    for rid in ('A111', 'K-local10', 'K-view10'):
        for mode in ('warm_nocache', 'cache_hit'):
            assert warm_modes[(rid, mode)] == list(range(10))
    assert len(fx['syncs']) > 0
    # K 条件读取合成缓存；A111 不需要缓存核验
    assert fx['runner'].fixed_batch_calls == 3
    # costs_raw 公式成本字段与 NA
    row_by_id = {r['id']: r for r in costs['rows']}
    assert row_by_id['A111']['status'] == 'measured'
    assert row_by_id['A111']['inference_seconds'] == pytest.approx(0.25)
    assert row_by_id['A111']['scored_pairs'] == EXPECTED_PAIRS['A111'] * 4
    assert row_by_id['A111']['cache_hits'] == 0
    assert row_by_id['A101']['status'] == 'not_run'
    assert all(row_by_id['A101'][f] is None for f in B.COST_FIELD_NAMES)
    # 现有报告模块可直接解析 costs_raw 与 bench
    from evaluation import top100_ablation_report as RP
    warnings = []
    row_costs, row_bench = RP._load_row_cost_overrides(fx['root'], warnings)
    assert not warnings
    assert set(row_costs) == {'A111', 'K-local10', 'K-view10'}
    assert row_costs['A111']['scored_pairs'] == pytest.approx(
        EXPECTED_PAIRS['A111'] * 4)
    assert row_costs['K-view10']['peak_memory'] == pytest.approx(512.0)
    assert set(row_bench) == {'A111', 'K-local10', 'K-view10'}
    assert 'A101' not in row_costs and 'A101' not in row_bench

    # resume 只复用签名一致的已测条件
    before = len(fx['runner'].calls)
    out2 = _run_fixture(fx, ['A111', 'K-local10', 'K-view10'], resume=True)
    assert len(fx['runner'].calls) == before
    assert out2['conditions']['A111']['status'] == 'measured'
    assert out2['conditions']['A111']['inference_seconds'] == pytest.approx(0.25)
    # 改变代码签名 -> 不复用，重新运行
    out3 = _run_fixture(fx, ['A111'], resume=True, code_sha='b' * 40)
    assert len(fx['runner'].calls) > before
    assert out3['conditions']['A111']['status'] == 'measured'
    # 改变签名后，未请求的旧条件不再视为可复用而标为 not_run
    assert out3['conditions']['K-local10']['status'] == 'not_run'
    assert out3['conditions']['K-local10']['reason'] == 'not_requested'


def test_run_benchmark_failure_unverified_mismatch_and_malformed_file(tmp_path):
    # 失败条件：NA + 原因，其他条件继续
    fx = _e2e_fixture(tmp_path / 'root1', fail_ids=('A110',))
    out = _run_fixture(fx, ['A111', 'A110'])
    assert out['conditions']['A111']['status'] == 'measured'
    assert out['conditions']['A110']['status'] == 'failed'
    assert 'fake failure' in out['conditions']['A110']['reason']
    costs = json.loads((fx['root'] / 'reports' / 'costs_raw.json').read_text())
    rows = {r['id']: r for r in costs['rows']}
    assert rows['A110']['status'] == 'failed'
    assert all(rows['A110'][f] is None for f in B.COST_FIELD_NAMES)

    # K 条件无真实预测 -> measured_unverified，成本 NA
    fx2 = _e2e_fixture(tmp_path / 'root2', return_predictions=False)
    out2 = _run_fixture(fx2, ['K-local10'])
    assert out2['conditions']['K-local10']['status'] == 'measured_unverified'
    assert out2['conditions']['K-local10']['verification_status'] == 'not_run'
    assert out2['conditions']['K-local10']['inference_seconds'] is None
    costs2 = json.loads((fx2['root'] / 'reports' / 'costs_raw.json').read_text())
    row2 = {r['id']: r for r in costs2['rows']}['K-local10']
    assert row2['status'] == 'measured_unverified'
    assert all(row2[f] is None for f in B.COST_FIELD_NAMES)

    # 截短预测不一致 -> verification_failed，成本 NA
    fx3 = _e2e_fixture(tmp_path / 'root3', prediction_offset=0.05)
    out3 = _run_fixture(fx3, ['K-local30'])
    assert out3['conditions']['K-local30']['status'] == 'verification_failed'
    assert out3['conditions']['K-local30']['verification_status'] == 'failed'
    costs3 = json.loads((fx3['root'] / 'reports' / 'costs_raw.json').read_text())
    row3 = {r['id']: r for r in costs3['rows']}['K-local30']
    assert all(row3[f] is None for f in B.COST_FIELD_NAMES)

    # 前向账本不符 -> failed，成本 NA
    fx4 = _e2e_fixture(
        tmp_path / 'root4',
        override_forward=lambda mode, expected: 0 if mode == 'warm_nocache' else expected)
    out4 = _run_fixture(fx4, ['A111'])
    assert out4['conditions']['A111']['status'] == 'failed'
    assert 'accounting' in out4['conditions']['A111']['reason'] or \
        out4['conditions']['A111']['reason']

    # 已有不同 schema 的 bench.json 拒绝覆盖
    fx5 = _e2e_fixture(tmp_path / 'root5')
    (fx5['root'] / 'bench').mkdir(parents=True, exist_ok=True)
    (fx5['root'] / 'bench' / 'bench.json').write_text(
        json.dumps({'schema': 'something-else'}), encoding='utf-8')
    with pytest.raises(ValueError):
        _run_fixture(fx5, ['A111'])


def test_run_benchmark_k_compares_cached_p0_oof_when_present(tmp_path):
    fx = _e2e_fixture(tmp_path / 'root')
    cfg = fx['cfg']
    rid = 'K-local10'
    row = C.row_by_id(cfg, rid)
    # 写出与缓存融合一致的旧 P0 预测，供核验比对
    for domain in ('d1', 'd2'):
        cached = fx['cached'][domain]
        composed = B.F.compose_condition(cfg, row, cached)
        path = fx['root'] / 'oof' / rid / f'{domain}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            topics=np.asarray(cached['baseline']['topics'], dtype=str),
            order_local=np.asarray(composed['order_local'], dtype=np.int64),
            final_score=np.asarray(composed['final_score'], dtype=np.float32),
        )
    out = _run_fixture(fx, [rid])
    assert out['conditions'][rid]['status'] == 'measured'
    bench = json.loads((fx['root'] / 'bench' / 'bench.json').read_text(encoding='utf-8'))
    k_cond = {c['id']: c for c in bench['conditions']}[rid]
    assert k_cond['verification']['status'] == 'passed'
    assert k_cond['verification']['p0_oof_compared_domains'] == ['d1', 'd2']
    assert k_cond['verification']['max_fusion_abs_diff'] <= B.DEFAULT_FUSION_ATOL


def test_run_benchmark_rejects_non_benchmark_conditions(tmp_path):
    fx = _e2e_fixture(tmp_path / 'root')
    with pytest.raises(KeyError):
        _run_fixture(fx, ['NOT-A-CONDITION'])
    # P-dense 需完整换池重跑，不属于固定池 cached 计时
    with pytest.raises(ValueError):
        _run_fixture(fx, ['P-dense'])


def test_cli_dry_run(tmp_path, capsys):
    root = tmp_path / 'cli-root'
    rc = B.cli_main(['--root', str(root), '--config', str(C.DEFAULT_CONFIG),
                     '--conditions', 'A111,K-local10', '--device', 'cpu',
                     '--dry-run', '--max-conversations', '1'])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['stage'] == 'bench' and payload['dry_run'] is True
    assert [c['id'] for c in payload['conditions']] == ['A111', 'K-local10']
    assert not root.exists()


def test_module_has_no_dev_or_online_paths():
    source = Path(B.__file__).read_text(encoding='utf-8')
    for forbidden in ('benchmark_dev', 'qrels_dev', 'labels/dev', 'dashscope',
                      'bailian', 'commercial_api', 'openai'):
        assert forbidden not in source
