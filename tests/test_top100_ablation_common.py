"""配置、矩阵校验与行选择合成测试。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common import top100_ablation as C  # noqa: E402


def test_config_counts_and_families():
    cfg = C.load_config()
    audit = C.validate_config(cfg)
    assert audit['ranking_rows'] == 82
    assert audit['coverage_rows'] == 5
    assert audit['priority_counts'] == {'P0': 56, 'P1': 9, 'P2': 15, 'P3': 2}
    assert audit['compute_counts'] == {'cached': 56, 'history_forward': 6,
                                      'adapter_refit': 12, 'ranker_refit': 6,
                                      'full_pipeline': 2}
    assert audit['families']['legacy_removals'] == ['A101', 'A110', 'A011']
    assert audit['families']['planned_mechanisms'] == ['N-random', 'M-block',
                                                       'H-delta-none', 'H-delta-last']
    assert len(audit['families']['exploratory']) == 74


def test_override_shallow_and_array_replace():
    cfg = C.load_config()
    row = C.row_by_id(cfg, 'A101')
    p = C.resolve_params(cfg, row)
    assert (p['wD'], p['wT'], p['wE']) == (0.5, 0.0, 0.15)
    # views 数组整体替换，不合并
    row_v = C.row_by_id(cfg, 'V-U')
    pv = C.resolve_params(cfg, row_v)
    assert pv['views'] == ['U'] and pv['view_denominator'] == 4
    # 未修改的 defaults 保持不变
    assert cfg['defaults']['views'] == ['U', 'C', 'A', 'Q']
    # W-freeT null 表示禁用截断
    assert C.resolve_params(cfg, C.row_by_id(cfg, 'W-freeT'))['clipT'] is None


def test_validate_rejects_unknown_override():
    cfg = copy.deepcopy(C.load_config())
    bad = copy.deepcopy(cfg)
    row = bad['ranking'][0]
    row['override'] = dict(row.get('override') or {})
    row['override']['wD'] = 0.5
    row['override']['unknown_key'] = 1
    with pytest.raises(ValueError):
        C.resolve_params(bad, row)


def test_validate_rejects_bad_counts():
    cfg = copy.deepcopy(C.load_config())
    cfg['ranking'].pop()
    with pytest.raises(ValueError):
        C.validate_config(cfg)


def test_select_rows_and_batches():
    cfg = C.load_config()
    anchors = [r['id'] for r in C.select_rows(cfg, batch='anchors')]
    assert anchors == ['A111', 'A000', 'A101', 'A110', 'A011']
    p0 = C.select_rows(cfg, priority='P0')
    assert len(p0) == 56
    sub = C.select_rows(cfg, ids=['A111', 'N-random'])
    assert [r['id'] for r in sub] == ['A111', 'N-random']
    with pytest.raises(KeyError):
        C.select_rows(cfg, ids=['NOPE'])


def test_reference_anchor_values():
    cfg = C.load_config()
    anchors = cfg['ablation']['reference_anchors']
    assert abs(anchors['A111']['ndcg10'] - 0.7405351590179499) < 1e-15
    assert abs(anchors['A000']['ndcg10'] - 0.7143672411421328) < 1e-15
    assert abs(anchors['A101']['ndcg10'] - 0.7169563439046706) < 1e-15
    assert abs(anchors['A110']['ndcg10'] - 0.7387689528301532) < 1e-15
    assert abs(anchors['A011']['ndcg10'] - 0.7382829725313443) < 1e-15
