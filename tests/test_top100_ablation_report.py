"""RETECO 2a 最佳方案消融报告模块的合成测试。

运行（仓库根目录）：
    python3 -m pytest tests/test_top100_ablation_report.py
或离线隔离环境：
    uv run --offline --with pytest --with numpy --with matplotlib python -m pytest tests/test_top100_ablation_report.py

全部在 tmp_path 下构造合成运行根/完成摘要/对照/覆盖/成本/审计，不访问服务器、不联网，
不读取 Dev 标签或预测；绘图在 matplotlib 可用时验证，缺失时跳过。
"""
from __future__ import annotations

import builtins
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import top100_ablation as C  # noqa: E402
from evaluation import top100_ablation_report as R  # noqa: E402

CFG = C.load_config()
DOMAINS = [str(d) for d in CFG['domains']]
ANCHOR_IDS = ('A111', 'A000', 'A101', 'A110', 'A011')
VIEWS = tuple(R.VIEW_KEYS)


# --------------------------------------------------------------------------- 合成数据

def _anchor_metrics(rid: str) -> dict[str, float]:
    ref = CFG['ablation']['reference_anchors'][rid]
    return {
        'ndcg10': float(ref['ndcg10']),
        'mrr100': float(ref['mrr100']),
        'hit1': float(ref['hit1']),
        'recall100': float(ref['recall100']),
    }


def mk_summary(ndcg: float, *, slices: bool = False, turns: int = 2113,
               mrr: float | None = None, hit1: float | None = None,
               recall: float = 0.979627) -> dict:
    """构造与独立评测核心 summary 兼容的合成记录（per_fold 用字符串键 dict）。"""
    mrr = float(ndcg * 1.005 if mrr is None else mrr)
    hit1 = float(ndcg * 0.85 if hit1 is None else hit1)
    per_domain = {}
    for i, d in enumerate(DOMAINS):
        per_domain[d] = {
            'turns': 192,
            'ndcg10': float(ndcg + 0.0001 * i),
            'mrr100': float(mrr + 0.0001 * i),
            'top1_hit': float(hit1),
            'hit1': float(hit1),
            'recall100': float(recall),
            'conversations': 45,
        }
    per_fold = {}
    for f in range(5):
        per_fold[str(f)] = {
            'turns': 420 + f,
            'domains': list(DOMAINS),
            'metrics': {
                'ndcg10': float(ndcg - 0.001 * f),
                'mrr100': float(mrr),
                'top1_hit': float(hit1),
                'hit1': float(hit1),
                'recall100': float(recall),
            },
        }
    out = {
        'status': 'complete',
        'metrics': {
            'ndcg10': float(ndcg), 'mrr100': float(mrr), 'hit1': float(hit1),
            'top1_hit': float(hit1), 'recall100': float(recall),
            'turns': int(turns),
        },
        'turns': int(turns),
        'per_domain': per_domain,
        'per_fold': per_fold,
    }
    if slices:
        out['slices'] = {
            sl: {
                'turns': 200,
                'ndcg10': float(ndcg - 0.00005 * j),
                'domains': list(DOMAINS),
                'mrr100': float(mrr),
                'hit1': float(hit1),
                'recall100': float(recall),
            }
            for j, sl in enumerate(R.SLICES)
        }
    return out


def _view_key(views) -> tuple[str, ...]:
    return tuple(k for k in VIEWS if k in set(views))


def _view_values() -> dict[tuple[str, ...], float]:
    vals = {
        (): _anchor_metrics('A110')['ndcg10'],
        VIEWS: _anchor_metrics('A111')['ndcg10'],
        ('U',): 0.7160, ('C',): 0.7170, ('A',): 0.7155, ('Q',): 0.7162,
        ('U', 'C'): 0.7210, ('U', 'A'): 0.7190, ('U', 'Q'): 0.7200,
        ('C', 'A'): 0.7220, ('C', 'Q'): 0.7215, ('A', 'Q'): 0.7205,
        ('U', 'C', 'A'): 0.7300, ('U', 'C', 'Q'): 0.7290,
        ('U', 'A', 'Q'): 0.7280, ('C', 'A', 'Q'): 0.7310,
    }
    return vals


def build_completed(slices_rows: tuple[str, ...] = (
        'A111', 'A000', 'A101', 'N-random', 'M-block', 'H-lora-full', 'H-lora-last')) -> dict:
    comp: dict[str, dict] = {}
    for rid in ANCHOR_IDS:
        m = _anchor_metrics(rid)
        comp[rid] = mk_summary(m['ndcg10'], mrr=m['mrr100'], hit1=m['hit1'],
                               recall=m['recall100'], slices=rid in slices_rows)
    for rid, val in (('A100', 0.7210), ('A010', 0.7180), ('A001', 0.7165)):
        comp[rid] = mk_summary(val)
    vals = {
        'N-random': 0.7250, 'N-band': 0.7310, 'N-tail': 0.7280,
        'N-noL': 0.7330, 'N-noB': 0.7340, 'N-noM': 0.7350, 'N-light': 0.7320,
        # N-bge 故意不完成
        'M-block': 0.7350, 'M-gate': 0.7390, 'M-memory': 0.7360,
        'M-answer': 0.7370, 'M-anchor': 0.7380,  # M-prior 故意不完成
        'H-plain-full': 0.7200, 'H-lora-full': 0.7350,
        'H-plain-none': 0.7100, 'H-lora-none': 0.7220,
        'H-plain-last': 0.7150, 'H-lora-last': 0.7300,
        'H-delta-none': 0.7360, 'H-delta-last': 0.7390,
        'K-mask10': 0.7385, 'K-mask20': 0.7380,  # K-mask30 故意不完成
        'K-local10': 0.7375, 'K-local20': 0.7370, 'K-local30': 0.7365,
        'K-local50': 0.7360,
        'K-lock10': 0.7385, 'K-lock20': 0.7380, 'K-lock30': 0.7375,
        'K-view10': 0.7370, 'K-view20': 0.7365,
        'W-Dlow': 0.7380, 'W-Dhigh': 0.7385,
        'W-Tlow': 0.7375, 'W-Thigh': 0.7382,
        'W-Elow': 0.7378, 'W-Ehigh': 0.7381,
        'W-freeT': 0.7370, 'W-absT': 0.7365,
        'W-freeE': 0.7372, 'W-absE': 0.7368,
        'G-set': 0.7380, 'G-tree': 0.7370, 'G-hit': 0.7390,
        'G-seed42': 0.7385, 'G-seed43': 0.7382,  # G-seed44 故意不完成
        'S-hard43': 0.7350, 'S-random43': 0.7280,
        'S-hard44': 0.7340, 'S-random44': 0.7270,
    }
    for rid, val in vals.items():
        comp[rid] = mk_summary(val, slices=rid in slices_rows)
    # V / VN 全部完成
    vvals = _view_values()
    for r in C.ranking_rows(CFG):
        rid = str(r['id'])
        grp = str(r.get('group'))
        if grp == 'V':
            p = C.resolve_params(CFG, r)
            kept = _view_key(p['views'])
            comp[rid] = mk_summary(vvals.get(kept, 0.72))
        elif grp == 'VN':
            p = C.resolve_params(CFG, r)
            kept = _view_key(p['views'])
            comp[rid] = mk_summary(vvals.get(kept, 0.72) - 0.001)
    return comp


def build_contrasts(comp: dict) -> dict:
    nd = {rid: float(s['metrics']['ndcg10']) for rid, s in comp.items()}
    p_raw_map = {
        'A101': 0.001, 'A110': 0.10, 'A011': 0.03, 'A000': 0.001,
        'N-random': 0.002, 'M-block': 0.40, 'H-delta-none': 0.20,
        'H-delta-last': 0.60,
    }
    rows = []
    for rid, p_raw in p_raw_map.items():
        r = C.row_by_id(CFG, rid)
        left, right = str(r['effect_left']), str(r['effect_right'])
        if left not in nd or right not in nd:
            continue
        effect = nd[left] - nd[right]
        rows.append({
            'effect_left': left, 'effect_right': right,
            'effect': effect, 'ci_low': effect - 0.004, 'ci_high': effect + 0.004,
            'p_raw': p_raw, 'family': r.get('family'), 'status': 'complete',
        })
    return {'schema': 'synthetic-pair-stats', 'contrasts': rows, 'note': 'synthetic'}


def build_coverage() -> dict:
    return {
        'conditions': {
            'R-base': {
                'id': 'R-base', 'status': 'complete', 'turns': 2113,
                'positives_in_pool': 3200, 'no_positive_turns': 8,
                'recall150': 0.976, 'reachable_ndcg10_upper': 0.800,
                'unique_positives': 3200, 'gained_positives': 0, 'lost_positives': 0,
                'zero_padding_count': 0, 'zero_padding_disclosed': False,
                'supplement_relevant_docs': 120, 'supplement_to_A000_top100': 80,
                'supplement_to_A111_top10': 12, 'supplement_to_A111_top1': 3,
                'domains_reported': 11,
                'domains': {d: {'turns': 192} for d in DOMAINS},
            },
            'R-dense': {
                'id': 'R-dense', 'status': 'complete', 'turns': 2113,
                'positives_in_pool': 3100, 'no_positive_turns': 10,
                'recall150': 0.970, 'reachable_ndcg10_upper': 0.790,
                'unique_positives': 3100, 'gained_positives': 100, 'lost_positives': 200,
                'zero_padding_count': 0, 'zero_padding_disclosed': False,
                'domains_reported': 11,
            },
            'R-current': {
                'id': 'R-current', 'status': 'complete', 'turns': 2113,
                'positives_in_pool': 3000, 'no_positive_turns': 14,
                'recall150': 0.965, 'reachable_ndcg10_upper': 0.780,
                'unique_positives': 3000, 'gained_positives': 50, 'lost_positives': 250,
                'zero_padding_count': 0, 'zero_padding_disclosed': False,
                'domains_reported': 11,
            },
            'R-lex': {
                'id': 'R-lex', 'status': 'complete', 'turns': 2113,
                'positives_in_pool': 2800, 'no_positive_turns': 20,
                'recall150': 0.940, 'recall150_unpadded': 0.930,
                'reachable_ndcg10_upper': 0.760,
                'unique_positives': 2800, 'gained_positives': 50, 'lost_positives': 400,
                'zero_padding_count': 250, 'zero_padding_disclosed': True,
                'domains_reported': 11,
            },
            'R-rrf': {
                'id': 'R-rrf', 'status': 'complete', 'turns': 2113,
                'positives_in_pool': 3050, 'no_positive_turns': 12,
                'recall150': 0.960, 'reachable_ndcg10_upper': 0.785,
                'unique_positives': 3050, 'gained_positives': 70, 'lost_positives': 210,
                'zero_padding_count': 0, 'zero_padding_disclosed': False,
                'domains_reported': 11,
            },
        }
    }


def write_synthetic_root(tmp_path: Path, *, full: bool = True,
                         coverage_payload: dict | None = None) -> Path:
    root = tmp_path / 'run'
    (root / 'reports').mkdir(parents=True, exist_ok=True)
    (root / 'oof' / 'A111').mkdir(parents=True, exist_ok=True)
    for i, dom in enumerate(DOMAINS[:2]):
        (root / 'oof' / 'A111' / f'{dom}.meta.json').write_text(json.dumps({
            'schema': 'top100-ablation-oof-domain-v1',
            'row_id': 'A111', 'domain': dom,
            'costs': {
                'train_seconds': 10.0 + 10 * i,
                'inference_seconds': 5.0 + 2 * i,
                'scored_pairs': 100 + 100 * i,
                'peak_memory_mb': 500 if i == 0 else 420,
                'light_calls': 3 + i,
                'cache_hits': 1 + i,
            },
        }), encoding='utf-8')
    if full:
        (root / 'reports' / 'costs_raw.json').write_text(json.dumps({
            'N-random': {
                'train_seconds': 11.0, 'inference_seconds': 22.0, 'gpu_hours': 0.5,
                'scored_pairs': 211300, 'peak_memory_mb': 4000,
                'light_calls': 10, 'cache_hits': 5,
            }
        }), encoding='utf-8')
    (root / 'jobs').mkdir(parents=True, exist_ok=True)
    (root / 'jobs' / 'ledger.jsonl').write_text(
        '\n'.join(json.dumps(ev) for ev in (
            {'stage': 'fit-score', 'row_id': 'M-block', 'fold': 0, 'status': 'ok', 'seconds': 12.5},
            {'stage': 'fit-score', 'row_id': 'M-block', 'fold': 1, 'status': 'ok', 'seconds': 7.5},
            {'stage': 'fit-score', 'row_id': 'M-prior', 'fold': 0, 'status': 'failed',
             'error': 'OOM synthetic'},
            {'stage': 'predict', 'row_id': 'A100', 'status': 'complete',
             'domains_ok': len(DOMAINS), 'turns': 2113},
        )) + '\n', encoding='utf-8')
    (root / 'seals').mkdir(parents=True, exist_ok=True)
    (root / 'seals' / 'anchors.json').write_text(json.dumps({
        'schema': 'top100-ablation-sealed-predictions-v1', 'batch': 'anchors',
        'methods': ['A111'], 'files': {'A111': {}},
    }), encoding='utf-8')
    (root / 'tasks').mkdir(parents=True, exist_ok=True)
    (root / 'tasks' / 'predict__A111.json').write_text(json.dumps({
        'row_id': 'A111', 'status': 'complete', 'domains_ok': DOMAINS, 'turns': 2113}), encoding='utf-8')
    (root / 'tasks' / 'predict__A110.json').write_text(json.dumps({
        'row_id': 'A110', 'status': 'complete', 'domains_ok': DOMAINS, 'turns': 2113}), encoding='utf-8')
    (root / 'tasks' / 'predict__K-mask10.json').write_text(json.dumps({
        'row_id': 'K-mask10', 'status': 'complete', 'domains_ok': DOMAINS, 'turns': 2113,
        'equivalent_no_change': True}), encoding='utf-8')
    (root / 'tasks' / 'predict__N-bge.json').write_text(json.dumps({
        'row_id': 'N-bge', 'status': 'running'}), encoding='utf-8')
    (root / 'tasks' / 'fit__M-prior__fold0.json').write_text(json.dumps({
        'row_id': 'M-prior', 'status': 'failed', 'fold': 0, 'error': 'OOM synthetic'}), encoding='utf-8')
    (root / 'tasks' / 'predict__K-mask30.json').write_text(json.dumps({
        'row_id': 'K-mask30', 'status': 'partial', 'domains_ok': [DOMAINS[0]],
        'turns': 192}), encoding='utf-8')
    (root / 'audit' / 'rows').mkdir(parents=True, exist_ok=True)
    (root / 'audit' / 'rows' / 'A110.json').write_text(json.dumps({
        'row_id': 'A110', 'status': 'complete', 'complete': True,
        'independent_check': {'passed': True},
        'fixed_pool_check': {'applicable': True, 'passed': True},
    }), encoding='utf-8')
    if full:
        cov = coverage_payload if coverage_payload is not None else build_coverage()
        (root / 'reports' / 'coverage_raw.json').write_text(json.dumps(cov), encoding='utf-8')
        cdir = root / 'audit' / 'cases'
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / 'A111__vs__A101.json').write_text(json.dumps({
            'schema': 'top100-ablation-cases-v1',
            'left_id': 'A111', 'right_id': 'A101', 'seed': 42,
            'all_selected': [
                {'domain': DOMAINS[0], 'conversation': 'conv1', 'turn': 2,
                 'delta': 0.31, 'left_ndcg10': 0.81, 'right_ndcg10': 0.50,
                 'category': 'max_improvement',
                 'summary_zh': '域 biology 对话 conv1 第 2 轮：左优 0.31；首位纠正。',
                 'query': 'RAW QUERY SHOULD NOT APPEAR'},
                {'domain': DOMAINS[1], 'conversation': 'conv2', 'turn': 3,
                 'delta': -0.12, 'left_ndcg10': 0.20, 'right_ndcg10': 0.32,
                 'category': 'random_followup_failures',
                 'summary_zh': '域 drones 追问失败，差 -0.12。'},
            ],
            'categories': {
                'max_improvement': [{'domain': DOMAINS[0], 'conversation': 'conv1',
                                     'turn': 2, 'delta': 0.31, 'category': 'max_improvement',
                                     'summary_zh': '重复条目应被 all_selected 优先级忽略'}],
            },
        }), encoding='utf-8')
    return root


# --------------------------------------------------------------------------- 状态表

def test_status_table_all_87_and_statuses(tmp_path):
    root = write_synthetic_root(tmp_path)
    rows = R.status_table(root, CFG)
    assert len(rows) == 87
    by_id = {str(r['id']): r for r in rows}
    assert len(by_id) == 87
    required = ['id', 'status', 'priority', 'compute', 'group', 'pool', 'folds',
                'turns', 'domains', 'sealed_batch', 'row_path']
    for col in required:
        assert all(col in r for r in rows)
    assert by_id['A111']['status'] == 'complete'
    assert by_id['A110']['status'] == 'passed_audit'
    assert by_id['K-mask10']['status'] == 'equivalent_no_change'
    assert by_id['N-bge']['status'] == 'running'
    assert by_id['M-prior']['status'] == 'failed'
    assert by_id['K-mask30']['status'] == 'partial'
    assert by_id['P-dense']['status'] == 'unrun'
    assert by_id['R-base']['status'] == 'complete'
    assert by_id['A111']['sealed_batch'] == 'anchors'
    assert by_id['A100']['status'] == 'complete'  # 仅由 ledger 的 row-level predict complete 推导
    assert all(r['status'] in R.STATUS_VALUES for r in rows)
    assert set(by_id) >= {str(r['id']) for r in C.coverage_rows(CFG)}
    assert by_id['A111']['folds'] == '0/5' or by_id['A111']['folds'] == '5/5'


def test_status_table_seals_and_no_unrun_zero(tmp_path):
    root = tmp_path / 'empty'
    root.mkdir()
    rows = R.status_table(root, CFG)
    assert len(rows) == 87
    assert all(r['status'] == 'unrun' for r in rows)
    assert all(r['turns'] is None for r in rows)


# --------------------------------------------------------------------------- 主表 / 对照

def test_main_table_columns_values_and_na(tmp_path):
    root = write_synthetic_root(tmp_path)
    comp = build_completed()
    contrasts = build_contrasts(comp)
    out = R.write_all_reports(root, CFG, completed=comp, contrasts=contrasts,
                              coverage=build_coverage(), make_figures=False)
    main_csv = Path(out['paths']['main'])
    with main_csv.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        rows = list(reader)
    assert cols[:len(R.MAIN_COLUMNS)] == R.MAIN_COLUMNS
    assert len(rows) == 82
    by_id = {r['id']: r for r in rows}
    assert float(by_id['A111']['ndcg10']) == pytest.approx(_anchor_metrics('A111')['ndcg10'], abs=1e-12)
    assert float(by_id['A111']['delta_to_full']) == 0.0
    assert float(by_id['A111']['gain_vs_direct']) == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A000')['ndcg10'], abs=1e-12)
    assert float(by_id['A101']['delta_to_full']) == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A101')['ndcg10'], abs=1e-12)
    assert float(by_id['A101']['gain_vs_direct']) == pytest.approx(
        _anchor_metrics('A101')['ndcg10'] - _anchor_metrics('A000')['ndcg10'], abs=1e-12)
    # 对照效应与区间来自传入统计并保持全精度
    assert float(by_id['A101']['effect']) == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A101')['ndcg10'], abs=1e-12)
    assert by_id['A101']['status'] == 'complete'
    assert float(by_id['A101']['wins_fold']) == 5.0  # 合成 per_fold 每折 A111 > A101
    assert by_id['A110']['status'] == 'passed_audit'  # audit/rows/A110 + independent_check.passed
    # M-prior failed、P-dense 未运行：NA 且带原因
    assert by_id['M-prior']['status'] == 'failed'
    assert by_id['P-dense']['status'] == 'unrun'
    assert by_id['P-dense']['ndcg10'] == 'NA'
    assert 'not_completed' in by_id['P-dense']['reason']
    assert by_id['P-dense']['effect'] == 'NA'
    assert by_id['A111']['effect'] == 'NA'  # 参照行无对照
    assert 'reference_row_no_contrast' in by_id['A111']['reason']
    assert by_id['K-mask10']['status'] == 'equivalent_no_change'
    # main.json 是列表且与 CSV 行数一致
    main_json = json.loads(Path(out['paths']['main_json']).read_text(encoding='utf-8'))
    assert isinstance(main_json, list) and len(main_json) == 82
    # 返回结构 JSON 可序列化（流水线会写入 evaluate_last.json）
    json.dumps(out, ensure_ascii=False)


def test_contrasts_fixed_family_order_holm_and_placeholders(tmp_path):
    root = write_synthetic_root(tmp_path, full=False)
    comp = {
        'A111': mk_summary(_anchor_metrics('A111')['ndcg10']),
        'A101': mk_summary(_anchor_metrics('A101')['ndcg10']),
    }
    # 仅提供 legacy 中 A101 的 p 值；A110/A011 未测作为 p=1 占位
    contrasts = {'contrasts': [{
        'effect_left': 'A111', 'effect_right': 'A101',
        'effect': _anchor_metrics('A101')['ndcg10'] * 0 + 0.02,
        'ci_low': 0.015, 'ci_high': 0.025, 'p_raw': 0.001,
        'family': 'legacy_removals', 'status': 'complete',
    }]}
    rows = R.build_contrasts_table(CFG, R.normalize_completed(CFG, comp), contrasts)
    assert len(rows) == 81
    families = [r['family'] for r in rows]
    assert families[:3] == ['legacy_removals'] * 3
    assert families[3:7] == ['planned_mechanisms'] * 4
    assert families[7:] == ['exploratory'] * 74
    by_id = {r['id']: r for r in rows}
    assert by_id['A101']['status'] == 'complete'
    assert by_id['A101']['p_raw'] == pytest.approx(0.001)
    assert by_id['A101']['p_holm'] == pytest.approx(0.003, abs=1e-12)  # 3 * 0.001, 占位计 n=3
    assert by_id['A110']['status'] == 'not_completed'
    assert by_id['A110']['p_raw'] is None
    assert by_id['A110']['p_holm'] == 1.0  # 未完成 Holm 占位
    assert by_id['A110']['effect'] is None
    assert by_id['A110']['wins_fold'] is None
    assert 'placeholder' in (by_id['A110']['note'] or '') or 'not_completed' in (by_id['A110']['note'] or '')
    # 未完成项不伪造效应；A111 参照不在 81 对中
    assert 'A111' not in by_id
    assert by_id['N-random']['status'] == 'not_completed'
    # 主表里未完成对照不能显示成已测
    statuses = {str(r['id']): r for r in R.status_table(root, CFG)}
    main = R.build_main_table(CFG, R.normalize_completed(CFG, comp), statuses, rows, [], {})
    mby = {r['id']: r for r in main}
    assert mby['A101']['effect'] is not None
    assert mby['A110']['effect'] is None
    assert mby['A110']['p_holm'] is None


def test_main_effect_fallback_from_completed_metrics(tmp_path):
    comp = build_completed()
    norm = R.normalize_completed(CFG, comp)
    rows = R.build_contrasts_table(CFG, norm, None)
    by_id = {r['id']: r for r in rows}
    assert by_id['A101']['status'] == 'complete'  # 无 stats 时由左右实测指标给描述效应
    assert by_id['A101']['effect'] == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A101')['ndcg10'], abs=1e-12)
    assert by_id['A101']['p_raw'] is None
    assert by_id['A101']['p_holm'] == 1.0
    # N-random 也已完成；效应一致
    assert by_id['N-random']['status'] == 'complete'
    assert by_id['N-random']['effect'] == pytest.approx(0.7405351590179499 - 0.7250, abs=1e-12)


def test_actual_eval_pair_and_coverage_payload_shapes(tmp_path):
    """对齐独立评测核心 pair_statistics 与覆盖模块 coverage.json 的真实字段形状。"""
    comp = {
        'A111': mk_summary(_anchor_metrics('A111')['ndcg10']),
        'A101': mk_summary(_anchor_metrics('A101')['ndcg10']),
    }
    fam = CFG['statistics']['family_members_by_row']
    contrast_rows = []
    for family in R.FAMILY_ORDER:
        for order, rid in enumerate(fam[family]):
            rec = C.row_by_id(CFG, rid)
            left, right = str(rec['effect_left']), str(rec['effect_right'])
            complete = left in comp and right in comp
            contrast_rows.append({
                # 真实 pair_statistics 不给 id，只给左右方向；同时给出 p=1 占位
                'effect_left': left, 'effect_right': right,
                'effect': 0.01 if complete else None,
                'ci_low': 0.005 if complete else None, 'ci_high': 0.015 if complete else None,
                'p_raw': 0.001 if complete else 1.0,
                'p_holm': 0.003 if complete else 1.0,
                'family': family, 'order': order,
                'status': 'complete' if complete else 'incomplete',
                'wins_fold': 5 if complete else None,
                'wins_domain': 11 if complete else None,
            })
    payload = {'schema': 'pair-stats', 'contrasts': contrast_rows, 'pairs': {}, 'families': {}}
    rows = R.build_contrasts_table(CFG, R.normalize_completed(CFG, comp), payload)
    assert len(rows) == 81
    by = {r['id']: r for r in rows}
    assert by['A101']['status'] == 'complete'
    assert by['A101']['effect'] == pytest.approx(0.01)
    assert by['A101']['p_holm'] == pytest.approx(0.003)
    assert by['A110']['status'] == 'not_completed'
    assert by['A110']['p_raw'] is None
    assert by['A110']['p_holm'] == 1.0
    # 覆盖模块真实形状：conditions 映射 + top-level 指标 + 嵌套 domains
    raw_cov = {'conditions': {'R-base': {
        'id': 'R-base', 'status': 'complete', 'turns': 2113, 'domains_reported': 11,
        'positives_in_pool': 3000, 'no_positive_turns': 9, 'recall150': 0.976,
        'reachable_ndcg10_upper': 0.8, 'unique_positives': 3100,
        'lost_positives': 0, 'gained_positives': 0,
        'zero_padding_count': 0, 'zero_padding_disclosed': False,
        'supplement_relevant_docs': 120, 'supplement_to_A000_top100': 80,
        'supplement_to_A111_top10': 12, 'supplement_to_A111_top1': 3,
        'domains': {d: {'turns': 192, 'recall150': 0.976} for d in DOMAINS},
    }}}
    root = tmp_path / 'covroot'
    (root / 'coverage').mkdir(parents=True)
    (root / 'coverage' / 'coverage.json').write_text(json.dumps(raw_cov), encoding='utf-8')
    cov_rows = R.build_coverage_table(root, CFG, None)
    rb = {r['id']: r for r in cov_rows}['R-base']
    assert rb['status'] == 'complete'
    assert rb['unique_positives'] == 0  # gained vs base
    assert rb['pool_unique_positives'] == 3100
    assert rb['domains_reported'] == 11
    assert rb['supplement_to_A111_top10'] == 12
    assert rb['recall150'] == pytest.approx(0.976)
    assert all(r['status'] == 'missing' for r in cov_rows if r['id'] != 'R-base')


# --------------------------------------------------------------------------- 锚点

def test_anchor_verification_ok_and_mismatch():
    norm = R.normalize_completed(CFG, build_completed())
    res = R.verify_anchors_report(CFG, norm)
    assert res['all_verified'] is True
    assert res['verified_count'] == 5
    assert res['missing'] == []
    assert res['anchors']['A111']['status'] == 'verified'
    assert res['anchors']['A101']['abs_diff_ndcg10'] == pytest.approx(0.0, abs=1e-15)
    # 扰动一个锚点
    bad = build_completed()
    bad['A111']['metrics']['ndcg10'] += 0.01
    res2 = R.verify_anchors_report(CFG, R.normalize_completed(CFG, bad))
    assert res2['all_verified'] is False
    assert 'A111' in res2['mismatched']
    assert res2['anchors']['A111']['status'] == 'mismatch'
    # 缺锚点
    am = _anchor_metrics('A111')
    partial = R.normalize_completed(CFG, {'A111': mk_summary(
        am['ndcg10'], mrr=am['mrr100'], hit1=am['hit1'], recall=am['recall100'])})
    res3 = R.verify_anchors_report(CFG, partial)
    assert res3['all_verified'] is None
    assert res3['anchors']['A000']['status'] == 'not_completed'


# --------------------------------------------------------------------------- 域/折/切片

def test_domain_fold_slice_tables(tmp_path):
    root = write_synthetic_root(tmp_path)
    norm = R.normalize_completed(CFG, build_completed())
    drows = R.build_domain_table(CFG, norm)
    assert drows
    a111 = [r for r in drows if r['id'] == 'A111']
    assert len(a111) == 11
    assert all(r['domain'] in DOMAINS for r in a111)
    by_d = {r['domain']: r for r in a111}
    assert by_d[DOMAINS[0]]['delta_to_full'] == pytest.approx(0.0, abs=1e-12)
    assert by_d[DOMAINS[0]]['gain_vs_direct'] == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A000')['ndcg10'], abs=1e-4)
    a101 = [r for r in drows if r['id'] == 'A101']
    assert a101 and all(r['contrast_effect'] is not None for r in a101)
    assert all(r['wins'] in (0, 1) for r in a101)
    frows = R.build_fold_table(CFG, norm)
    a111f = [r for r in frows if r['id'] == 'A111']
    assert len(a111f) == 5
    assert all(r['status'] == 'complete' for r in a111f)
    assert all(r['domains_available'] == 11 for r in a111f)
    assert frows and any(r['id'] == 'K-mask10' for r in frows)
    # 切片：来自 summary，delta_to_ref=A111-A000 同切片
    srows = R.build_slice_table(root, CFG, norm)
    keys = {(r['id'], r['slice']) for r in srows}
    assert ('A111', 'first_turn') in keys and ('A000', 'first_turn') in keys
    assert len([r for r in srows if r['id'] == 'A111']) == len(R.SLICES)
    a111_ft = next(r for r in srows if r['id'] == 'A111' and r['slice'] == 'first_turn')
    a000_ft = next(r for r in srows if r['id'] == 'A000' and r['slice'] == 'first_turn')
    assert a111_ft['delta_to_ref'] == pytest.approx(
        a111_ft['ndcg10'] - a000_ft['ndcg10'], abs=1e-12)
    assert a111_ft['domains_present'] is True
    # 未完成行不会出现在切片表（没有切片数据）
    assert not any(r['id'] == 'P-dense' for r in srows)


def test_slice_loader_from_npz_audits(tmp_path):
    root = tmp_path / 'run_npz'
    (root / 'audit' / 'per_turn').mkdir(parents=True)
    (root / 'audit' / 'turns').mkdir(parents=True)
    pt_fields = ['topics', 'domain', 'conversation', 'turn', 'fold', 'depth',
                 'is_first_turn', 'R', 'ndcg10', 'mrr100', 'top1_hit', 'recall100',
                 'u10', 'u100', 'u150', 'within10_gap', 'deep100_gap', 'cutoff_gap',
                 'candidate_missing', 'top1_rel', 'H10', 'H100', 'H150']
    # 3 turns for A000/A111: first turn single pos rank1; second turn multi pos; third R=0
    topics = np.array(['t1', 't2', 't3'])
    domains = np.array([DOMAINS[0], DOMAINS[0], DOMAINS[1]])
    conv = np.array(['c1', 'c1', 'c2'])
    turns = np.array([1, 2, 3], dtype=np.int64)
    fold = np.array([0, 0, 1], dtype=np.int64)
    depth = np.array([0, 1, 2], dtype=np.int64)
    first = depth == 0
    Rv = np.array([1, 2, 0], dtype=np.int64)
    ndcg0 = np.array([0.5, 0.4, 0.0])
    ndcg1 = np.array([1.0, 0.8, 0.0])
    top1 = np.array([True, False, False])

    def write_pt(rid: str, ndcg):
        np.savez(root / 'audit' / 'per_turn' / f'{rid}.npz',
                 topics=topics, domain=domains, conversation=conv, turn=turns,
                 fold=fold, depth=depth, is_first_turn=first, R=Rv, ndcg10=ndcg,
                 mrr100=ndcg, top1_hit=top1, recall100=ndcg, u10=ndcg, u100=ndcg,
                 u150=ndcg, within10_gap=np.zeros(3), deep100_gap=np.zeros(3),
                 cutoff_gap=np.zeros(3), candidate_missing=np.zeros(3), top1_rel=top1,
                 H10=np.ones(3, dtype=np.int64), H100=np.ones(3, dtype=np.int64),
                 H150=np.ones(3, dtype=np.int64))

    def write_turns(rid: str, base_ranks):
        top10 = np.array([[f'd{i}_{j}' for j in range(10)] for i in range(3)])
        np.savez(root / 'audit' / 'turns' / f'{rid}.npz', topics=topics,
                 top10_docs=top10,
                 rel_ranks_json=np.array([json.dumps({})] * 3),
                 base_ranks_json=np.array([json.dumps(x) for x in base_ranks]))

    write_pt('A000', ndcg0)
    write_turns('A000', [{'d': 1}, {'d': 2, 'e': 5}, {}])
    write_pt('A111', ndcg1)
    write_turns('A111', [{'d': 1}, {'d': 2, 'e': 5}, {}])
    slices, sources = R.load_all_slices(root, CFG, {})
    assert 'A111' in slices
    s = slices['A111']
    assert s['first_turn']['ndcg10'] == pytest.approx(1.0)
    assert s['second_turn']['ndcg10'] == pytest.approx(0.8)
    assert s['third_plus']['ndcg10'] == pytest.approx(0.0)
    assert s['single_positive']['ndcg10'] == pytest.approx(1.0)
    assert s['multi_positive']['ndcg10'] == pytest.approx(0.8)
    assert s['unlabeled_R0']['turns'] == 1
    assert s['best_pos_rank_1']['ndcg10'] == pytest.approx(1.0)
    assert s['best_pos_rank_2_10']['ndcg10'] == pytest.approx(0.8)
    assert 'A000' in slices
    srows = R.build_slice_table(root, CFG, {}, slices)
    a111_ft = next(r for r in srows if r['id'] == 'A111' and r['slice'] == 'first_turn')
    a000_ft = next(r for r in srows if r['id'] == 'A000' and r['slice'] == 'first_turn')
    assert a111_ft['delta_to_ref'] == pytest.approx(0.5)
    assert a000_ft['delta_to_ref'] == 0.0
    assert a111_ft['domains_present'] is False  # 只覆盖 2/11 域


# --------------------------------------------------------------------------- 覆盖 / 案例 / 成本

def test_coverage_table_actual_shape_and_missing(tmp_path):
    root = write_synthetic_root(tmp_path)
    rows = R.build_coverage_table(root, CFG, build_coverage())
    assert len(rows) == 5
    by_id = {r['id']: r for r in rows}
    rb = by_id['R-base']
    assert rb['status'] == 'complete'
    assert rb['supplement_relevant_docs'] == 120
    assert rb['supplement_to_A000_top100'] == 80
    assert rb['supplement_to_A111_top10'] == 12
    assert rb['supplement_to_A111_top1'] == 3
    assert rb['unique_positives'] == 0  # vs base 的独占正例（gained）
    assert rb['pool_unique_positives'] == 3200
    assert rb['zero_padding_disclosed'] is False
    rlex = by_id['R-lex']
    assert rlex['zero_padding_count'] == 250
    assert rlex['zero_padding_disclosed'] is True
    assert rlex['recall150_delta_to_compare'] == pytest.approx(0.94 - 0.976, abs=1e-12)
    assert rlex['unique_positives'] == 50 and rlex['lost_positives'] == 400
    # 缺失文件：全部 missing，不崩、不伪造
    empty_root = tmp_path / 'nocov'
    empty_root.mkdir()
    missing = R.build_coverage_table(empty_root, CFG, None)
    assert len(missing) == 5
    assert all(r['status'] == 'missing' for r in missing)
    assert all(r['note'] is None for r in missing)
    # 只有部分条件
    partial = R.build_coverage_table(empty_root, CFG, {'conditions': {'R-base': build_coverage()['conditions']['R-base']}})
    pmap = {r['id']: r for r in partial}
    assert pmap['R-base']['status'] == 'complete'
    assert pmap['R-dense']['status'] == 'missing'


def test_cases_loader_eval_shape_no_raw_text(tmp_path):
    root = write_synthetic_root(tmp_path)
    cases = R.load_cases(root, CFG)
    assert cases['present'] is True
    assert cases['count'] == 2  # all_selected 优先，不重复 categories
    items = cases['items']
    assert len(items) == 2
    contrasts = {c['contrast'] for c in items}
    assert 'A111-A101' in contrasts
    kinds = {c['kind'] for c in items}
    assert 'max_improvement' in kinds and 'random_followup_failures' in kinds
    assert all(c['case_id'] for c in items)
    assert any('biology' in (c['note'] or '') for c in items)
    # 原始 query 字段不进入报告案例
    assert all('RAW QUERY' not in json.dumps(c, ensure_ascii=False) for c in items)
    # 缺案例时明确记录
    empty = R.load_cases(tmp_path / 'none', CFG)
    assert empty['present'] is False and empty['count'] == 0


def test_costs_from_meta_ledger_and_pending_budget(tmp_path):
    root = write_synthetic_root(tmp_path)
    comp = build_completed()
    contrasts = build_contrasts(comp)
    out = R.write_all_reports(root, CFG, completed=comp, contrasts=contrasts,
                              coverage=build_coverage(), make_figures=False)
    crow = {r['id']: r for r in csv.DictReader(open(out['paths']['costs'], encoding='utf-8'))}
    assert len(crow) == 87
    a111 = crow['A111']
    assert float(a111['train_seconds']) == pytest.approx(30.0)
    assert float(a111['inference_seconds']) == pytest.approx(12.0)
    assert float(a111['scored_pairs']) == pytest.approx(300.0)
    assert float(a111['peak_memory']) == pytest.approx(500.0)
    assert float(a111['light_calls']) == pytest.approx(7.0)
    assert float(a111['cache_hits']) == pytest.approx(3.0)
    assert float(a111['gpu_hours']) == pytest.approx(42.0 / 3600.0, abs=1e-12)
    assert 'derived_seconds' in a111['source']
    nrand = crow['N-random']
    assert float(nrand['gpu_hours']) == pytest.approx(0.5)
    assert float(nrand['scored_pairs']) == 211300.0
    assert nrand['missing'] == ''
    mblock = crow['M-block']
    assert float(mblock['fit_seconds']) == pytest.approx(20.0)
    assert 'ledger' in mblock['source']
    assert 'train_seconds' in mblock['missing']  # fit 总时未拆分 train/inference
    # P0 未测行：NA + 计划预算（不是结果）
    k30 = crow['K-local30']
    assert k30['train_seconds'] == 'NA'
    assert '63390' in k30['planned_budget'].replace(',', '') or '63,390' in k30['planned_budget']
    assert k30['planned_scored_pairs'] == '0.0' or float(k30['planned_scored_pairs']) == 0.0
    # N/S 计划预算：13.51 GPU 小时/条件，211,300 对
    ntail = crow['N-tail']
    assert float(ntail['planned_scored_pairs']) == 211300.0
    assert float(ntail['planned_gpu_hours']) == pytest.approx(13.51)
    assert ntail['train_seconds'] == 'NA'
    # 覆盖行成本
    rb = crow['R-base']
    assert rb['compute'] == 'coverage_only'
    assert rb['train_seconds'] == 'NA'


def test_no_dev_path_reads(tmp_path, monkeypatch):
    root = write_synthetic_root(tmp_path)
    # 放置损坏的 dev 文件；若被读取会抛异常
    (root / 'dev').mkdir(exist_ok=True)
    (root / 'dev' / 'dev_eval.json').write_text('{broken dev json', encoding='utf-8')
    (root / 'audit' / 'dev_eval.json').write_text('{broken dev json', encoding='utf-8')
    real_read_text = Path.read_text

    def guarded_read_text(self, *args, **kwargs):
        if any(part.lower() == 'dev' for part in self.parts) or self.name.lower().startswith('dev_'):
            raise AssertionError(f'不应读取 Dev 路径: {self}')
        return real_read_text(self, *args, **kwargs)

    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        p = Path(file) if isinstance(file, (str, Path)) else None
        if p is not None and (any(part.lower() == 'dev' for part in p.parts)
                              or p.name.lower().startswith('dev_')):
            raise AssertionError(f'不应打开 Dev 路径: {p}')
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', guarded_read_text)
    monkeypatch.setattr(builtins, 'open', guarded_open)
    out = R.write_all_reports(root, CFG, completed=build_completed(),
                              contrasts=build_contrasts(build_completed()),
                              coverage=build_coverage(), make_figures=False)
    text = Path(out['paths']['report']).read_text(encoding='utf-8')
    assert '0.716658' in text
    assert 'RAW QUERY' not in text
    assert '未完成' in text or 'NA' in text


# --------------------------------------------------------------------------- 交互 / Shapley

def test_interactions_shapley_and_views():
    comp = build_completed()
    norm = R.normalize_completed(CFG, comp)
    crows = R.build_contrasts_table(CFG, norm, build_contrasts(comp))
    rows = R.build_interactions_table(CFG, norm, crows)
    combos = [r for r in rows if r['kind'] == 'combination']
    assert len(combos) == 8
    assert {r['key'] for r in combos} == {
        '000', '001', '010', '011', '100', '101', '110', '111'}
    resh = next(r for r in combos if r['row_id'] == 'A111')
    assert resh['ndcg10'] == pytest.approx(_anchor_metrics('A111')['ndcg10'])
    assert resh['d'] == 1 and resh['a'] == 1 and resh['e'] == 1
    marg = [r for r in rows if r['kind'] == 'marginal']
    assert {r['key'] for r in marg} == {'D', 'T', 'E'}
    assert all(r['status'] == 'complete' and r['value'] is not None for r in marg)
    assert all(isinstance(r['reversed'], bool) for r in marg)
    shap = [r for r in rows if r['kind'] == 'shapley']
    assert len(shap) == 3 and all(r['status'] == 'complete' for r in shap)
    summary = next(r for r in rows if r['kind'] == 'shapley_summary')
    assert summary['identity_ok'] is True
    assert abs(summary['identity_residual']) <= 1e-10
    assert summary['sum'] == pytest.approx(summary['total'], abs=1e-10)
    assert summary['total'] == pytest.approx(
        _anchor_metrics('A111')['ndcg10'] - _anchor_metrics('A000')['ndcg10'], abs=1e-12)
    # 边际均值等于 4 个状态均值
    for m in marg:
        vals = [r['value'] for r in rows
                if r['kind'] == 'marginal_state' and r['key'] == m['key']]
        assert len(vals) == 4
        assert m['mean_gain'] == pytest.approx(float(np.mean(vals)), abs=1e-12)
        assert m['reversed'] == any(v < 0 for v in vals)
    # V/VN
    vsub = [r for r in rows if r['kind'] == 'view_subset']
    assert len(vsub) == 14
    assert all(r['status'] == 'complete' for r in vsub)
    vnsub = [r for r in rows if r['kind'] == 'vn_subset']
    assert len(vnsub) == 4
    assert all(r['value_2'] is not None for r in vnsub)
    vnv = [r for r in rows if r['kind'] == 'vn_vs_v']
    assert len(vnv) == 4
    vm = [r for r in rows if r['kind'] == 'view_marginal']
    assert {r['key'] for r in vm} == {'U', 'C', 'A', 'Q'}
    assert all(r['status'] == 'complete' for r in vm)
    states = [r for r in rows if r['kind'] == 'view_marginal_state']
    assert len(states) == 32
    # U 在空集上编码空串；去 Q 的 VN 与同集合 V 有差值
    assert any(r['key'] == 'Q' and r['context'] == 'other=empty' for r in states)
    assert all(r['reversed'] is not None for r in vm)


def test_interactions_incomplete_a_combinations_no_crash():
    comp = {
        'A111': mk_summary(_anchor_metrics('A111')['ndcg10']),
        'A000': mk_summary(_anchor_metrics('A000')['ndcg10']),
    }
    rows = R.build_interactions_table(CFG, R.normalize_completed(CFG, comp), [])
    combos = [r for r in rows if r['kind'] == 'combination']
    assert len(combos) == 8
    shap = [r for r in rows if r['kind'] == 'shapley']
    assert len(shap) == 3 and all(r['status'] == 'not_completed' for r in shap)
    assert all('missing_A_combinations' in (r['reason'] or '') for r in shap)
    summary = next(r for r in rows if r['kind'] == 'shapley_summary')
    assert summary['status'] == 'not_completed'
    # 没有 V 数据时不应出现 view_marginal_state
    assert not any(r['kind'] == 'view_marginal_state' for r in rows)


# --------------------------------------------------------------------------- 图表

def _have_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _have_matplotlib(), reason='matplotlib 不可用')
def test_skip_cost_figure_without_comparable_history_times(tmp_path):
    root = write_synthetic_root(tmp_path)
    completed = build_completed()
    out = R.write_all_reports(root, CFG, completed=completed,
                              contrasts=build_contrasts(completed),
                              coverage=build_coverage(), make_figures=True)
    plot = next(f for f in out['figures'] if f['name'] == 'fig_quality_vs_cost')
    assert plot['status'] == 'skipped'
    assert 'no comparable' in plot['reason']


@pytest.mark.skipif(not _have_matplotlib(), reason='matplotlib 不可用')
def test_figures_generated_full_and_sparse(tmp_path):
    root = write_synthetic_root(tmp_path)
    # The timing plot needs two comparable runs from one model family.
    log = root / 'reports/costs_raw.json'
    measured = json.loads(log.read_text())
    measured.update({'H-lora-none': {'inference_seconds': 10.0},
                     'H-lora-last': {'inference_seconds': 12.0}})
    log.write_text(json.dumps(measured))
    out = R.write_all_reports(root, CFG, completed=build_completed(),
                              contrasts=build_contrasts(build_completed()),
                              coverage=build_coverage(), make_figures=True)
    figs = {f['name']: f for f in out['figures']}
    for name in R.REQUIRED_FIGURES:
        assert name in figs
        assert figs[name]['status'] == 'generated', f"{name}: {figs[name].get('reason')}"
        pdf = Path(figs[name]['pdf'])
        png = Path(figs[name]['png'])
        assert pdf.is_file() and pdf.stat().st_size > 1000
        assert png.is_file() and png.stat().st_size > 1000
        assert pdf.read_bytes()[:4] == b'%PDF'
        assert png.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    assert figs['fig_s_seed_repeats']['status'] == 'generated'
    # 稀疏数据：只有 A111，不崩，未绘图在 summary 记录原因
    sparse_root = tmp_path / 'sparse'
    sparse_root.mkdir()
    sparse = {'A111': mk_summary(_anchor_metrics('A111')['ndcg10'])}
    out2 = R.write_all_reports(sparse_root, CFG, completed=sparse, contrasts=None,
                               coverage=None, make_figures=True)
    figs2 = {f['name']: f for f in out2['figures']}
    for name in R.REQUIRED_FIGURES:
        assert figs2[name]['status'] == 'skipped'
        assert figs2[name]['reason']
    assert Path(out2['paths']['report']).is_file()
    assert out2['summary']['tables']['figures_dir']['exists'] is True


def test_matplotlib_missing_raises_clear_error(tmp_path, monkeypatch):
    root = write_synthetic_root(tmp_path, full=False)

    def boom():
        raise RuntimeError('生成报告图需要 matplotlib（Agg 后端）；请安装 matplotlib 后重试')

    monkeypatch.setattr(R, '_import_pyplot', boom)
    with pytest.raises(RuntimeError, match='matplotlib'):
        R.write_all_reports(root, CFG, completed={'A111': mk_summary(0.74)},
                            contrasts=None, coverage=None, make_figures=True)
    # 表格已在绘图前写出，可恢复查看
    assert (root / 'reports' / 'main.csv').is_file()


# --------------------------------------------------------------------------- CLI / 输出前缀

def test_cli_out_prefix_and_coverage_raw(tmp_path, capsys):
    root = write_synthetic_root(tmp_path)
    outdir = tmp_path / 'custom_out'
    rc = R.cli_main([
        '--root', str(root), '--config', str(ROOT / 'configs/top100_ablation.json'),
        '--coverage-raw', str(root / 'reports' / 'coverage_raw.json'),
        '--out-prefix', str(outdir), '--no-figures',
    ])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['schema'] == R.SCHEMA_SUMMARY
    assert Path(printed['paths']['main']).is_file()
    assert Path(printed['paths']['report']).is_file()
    assert Path(printed['paths']['summary']).is_file()
    assert printed['reports_dir'] == str(outdir.resolve())
    summary = json.loads((outdir / 'summary.json').read_text(encoding='utf-8'))
    assert summary['schema'] == 'top100-ablation-report-v1'
    assert summary['fixed_winner']['source_id'] == 'joint_evidence'
    assert summary['fixed_winner']['public_dev_ndcg10_reference'] == pytest.approx(0.716658)
    assert summary['fixed_winner']['no_new_dev'] is True
    assert 'OOF' in ' '.join(summary['limitations'])
    assert summary['counts']['total_rows'] == 87
    assert summary['counts']['ranking_rows'] == 82
    assert summary['counts']['coverage_rows'] == 5
    # 计划预算未写成实测成本
    assert summary['tables']['main_csv']['columns'] == R.MAIN_COLUMNS


def test_cli_missing_coverage_path_graceful(tmp_path, capsys):
    root = write_synthetic_root(tmp_path, full=False)
    outdir = tmp_path / 'out'
    rc = R.cli_main([
        '--root', str(root), '--config', str(ROOT / 'configs/top100_ablation.json'),
        '--coverage-raw', str(tmp_path / 'missing_coverage.json'),
        '--out-prefix', str(outdir), '--no-figures',
    ])
    assert rc == 0
    summary = json.loads((outdir / 'summary.json').read_text(encoding='utf-8'))
    assert any('coverage_raw' in w for w in summary['loader_warnings'])
    cov_rows = list(csv.DictReader(open(outdir / 'coverage.csv', encoding='utf-8')))
    assert all(r['status'] == 'missing' for r in cov_rows)
