"""Contract section 6: conversation bootstrap, sign permutation and Holm."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import test_round3_support  # noqa: F401 - puts ``src`` on sys.path
from test_round3_support import dump

from evaluation import round3_bootstrap as boot


def test_holm_uses_the_actual_number_of_tests():
    records = [{'permutation_p': 0.01}, {'permutation_p': 0.02},
               {'permutation_p': 0.50}]
    assert boot.holm(records) == 3
    by_p = sorted(records, key=lambda r: r['permutation_p'])
    assert [r['holm_p'] for r in by_p] == pytest.approx([0.03, 0.04, 0.50])
    # Step-down monotonicity: an adjusted p never falls below the previous one.
    assert all(a['holm_p'] <= b['holm_p'] for a, b in zip(by_p, by_p[1:]))

    two = [{'permutation_p': 0.03}, {'permutation_p': 0.02}]
    assert boot.holm(two) == 2
    # 0.02*2 = 0.04, and the next step never drops below 0.04.
    assert [r['holm_p'] for r in two] == pytest.approx([0.04, 0.04])


def test_sign_permutation_is_seeded_and_bounded():
    groups = {'biology': {'c1': 2.0, 'c2': 0.0},
              'law': {'c1': -1.0, 'c2': 1.0}}
    counts = {'biology': {'c1': 3, 'c2': 2}, 'law': {'c1': 2, 'c2': 2}}
    first = boot.sign_permutation(groups, counts, 0.1, 0, 500, seed=42)
    second = boot.sign_permutation(groups, counts, 0.1, 0, 500, seed=42)
    assert first == second
    assert 0.0 < first <= 1.0
    # A wild observed effect is never significant under sign flipping.
    assert boot.sign_permutation(groups, counts, 1e9, 0, 200, seed=7) == \
        pytest.approx(1.0 / 201.0)


def test_compute_uses_shared_draws_and_turn_counts():
    groups = {'biology': {'c1': 2.0, 'c2': 0.0}, 'law': {'c1': 1.0}}
    counts = {'biology': {'c1': 2, 'c2': 1}, 'law': {'c1': 4}}
    indices = np.asarray([[0, 1], [1, 0]])
    draws = {'biology': (['c1', 'c2'], indices), 'law': (['c1'], np.zeros((2, 1), int))}
    observed, replicates = boot.compute(groups, counts, draws, 2)
    assert observed == pytest.approx(((2.0 + 0.0) / 3 + 1.0 / 4) / 2)
    # Replicate 0 draws both biology conversations and law c1.
    first = (2.0 + 0.0) / 3 / 2 + (1.0 / 4) / 2
    second = (0.0 + 2.0) / 3 / 2 + (1.0 / 4) / 2
    assert replicates.tolist() == pytest.approx([first, second])


def test_conversation_table_rejects_topic_set_mismatch():
    details = {'L': {'biology': {'t1': {'conversation': 'c', 'ndcg': 1.0}}},
               'R': {'biology': {'t2': {'conversation': 'c', 'ndcg': 0.0}}}}
    with pytest.raises(ValueError, match='topics differ'):
        boot.conversation_table(details, {'L': 'L', 'R': 'R'}, 'L', 'R')


def _details():
    details = {}
    base = {'9B_L': 0.2, '9B_LDO': 0.5, '4B_LDO': 0.4,
            '0.8B_L': 0.1, '0.8B_LDO': 0.25}
    for role, value in base.items():
        label = boot.DEFAULT_RUNS[role]
        details[label] = {}
        for domain_index, domain in enumerate(('biology', 'law')):
            topics = {}
            for conversation in ('c1', 'c2'):
                for turn in (0, 1):
                    topic = f'{conversation}_turn_{turn}'
                    topics[topic] = {
                        'conversation': conversation,
                        'ndcg': value + 0.05 * domain_index + 0.01 * turn}
            details[label][domain] = topics
    return details


def test_comparison_table_pairs_turns_by_topic():
    details = _details()
    runs = dict(boot.DEFAULT_RUNS)
    table = boot.conversation_table(details, runs, '9B_LDO', '9B_L')
    assert set(table) == {'biology', 'law'}
    assert set(table['biology']) == {'c1', 'c2'}
    # Two turns per conversation, each delta is LDO - L.
    assert table['biology']['c1'] == pytest.approx([0.3, 0.3])
    assert boot.signed_tables(details, runs, ('9B_LDO', '9B_L'))['biology']['c1'] == \
        pytest.approx(0.6)


def test_run_reports_three_comparisons_and_actual_holm_count(tmp_path):
    details = _details()
    perquery = dump(tmp_path / 'metrics/valid_perquery.json', details)
    args = SimpleNamespace(root=tmp_path, perquery=str(perquery), split='valid',
                           run=None, seed=42, resamples=200, h_perquery=None)
    result = boot.run(args)
    assert set(result['comparisons']) == set(boot.COMPARISONS)
    assert result['holm_tests'] == 3
    for record in result['comparisons'].values():
        assert 0.0 < record['permutation_p'] <= 1.0
        assert record['holm_p'] >= record['permutation_p']
        assert len(record['ci95']) == 2 and record['ci95'][0] <= record['ci95'][1]
    saved = json.loads((tmp_path / 'metrics/bootstrap.json').read_text())
    assert saved['holm_tests'] == 3

    # Same seed -> identical bootstrap and permutation results.
    again = boot.run(args)
    assert again['comparisons'] == result['comparisons']


def test_h_rows_skip_missing_runs_and_never_invent_intervals(tmp_path):
    path = dump(tmp_path / 'h.json', {'9B_L': {'biology': {
        'c1_turn_0': {'conversation': 'c1', 'ndcg': 0.1}}}})
    result = boot.h_conversations(path, boot.DEFAULT_RUNS)
    assert result['rows'] == []
    assert len(result['skipped']) == 3
    assert 'no interval or p-value' in result['note']
