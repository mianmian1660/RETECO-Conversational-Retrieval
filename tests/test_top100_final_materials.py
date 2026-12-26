"""Checks on the aggregate tables published with the final ranking study."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation import final_materials as materials
from policy.top100_ablation import interaction_table, shapley_decomposition


def test_published_scores_and_decomposition():
    methods, domains, stats = materials.check_dev()
    assert stats['selected'] == 'joint_evidence'
    assert float(methods['joint_evidence']['ndcg10']) == pytest.approx(.716658, abs=5e-7)
    rows, history, _, sh = materials.check_train(domains)
    assert float(rows['A111']['ndcg10']) == pytest.approx(.740535, abs=5e-7)
    follow = history['follow_up']
    assert follow['A111'] - follow['A000'] == pytest.approx(.028022, abs=5e-7)
    values = {k[1:]: float(v['ndcg10']) for k, v in rows.items() if k.startswith('A')}
    assert sh == pytest.approx(shapley_decomposition(values)['shapley'], abs=1e-12)
    pairs = interaction_table(values)['interactions']
    interactions = [v for v in materials.read('train_interactions') if v['kind'] == 'interaction']
    assert len(interactions) == 6
    for v in interactions:
        expected = pairs[v['key']][v['context'][-1]]
        assert float(v['value']) == pytest.approx(expected, abs=1e-12)


def test_detect_mixed_dev_and_oof(monkeypatch):
    read = materials.read

    def corrupt(name):
        rows = read(name)
        if name == 'dev_main':
            rows[1]['ndcg10'] = '0.740535'
        return rows

    monkeypatch.setattr(materials, 'read', corrupt)
    with pytest.raises(ValueError, match='macro ndcg10'):
        materials.check_dev()
