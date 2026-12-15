"""Contract section 6: binary nDCG@10, complete-qrels denominator, missing topics."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from test_round3_support import dump, write_trec

from evaluation import round3_metrics as metrics


def run_docs(docs):
    return [(doc, float(100 - index)) for index, doc in enumerate(docs)]


def test_binary_ndcg_recall_mrr_known_example():
    labels = {'a': 1, 'b': 1}
    perfect = metrics.binary_metrics(run_docs(['a', 'b'] + [f'x{i}' for i in range(98)]), labels)
    assert perfect['ndcg'] == pytest.approx(1.0)
    assert perfect['recall'] == pytest.approx(1.0)
    assert perfect['mrr'] == pytest.approx(1.0)
    assert perfect['hit1'] == 1.0
    assert perfect['zero'] is False

    # One of two positives at rank 3: DCG = 1/log2(4), ideal = 1 + 1/log2(3).
    partial = metrics.binary_metrics(
        run_docs(['x', 'y', 'a'] + [f'z{i}' for i in range(97)]), labels)
    assert partial['ndcg'] == pytest.approx(0.5 / (1.0 + 1.0 / math.log2(3)))
    assert partial['recall'] == pytest.approx(0.5)
    assert partial['mrr'] == pytest.approx(1.0 / 3.0)
    assert partial['hit1'] == 0.0

    # A positive outside the ranked list stays in the Recall denominator and in
    # the ideal DCG denominator (complete-qrels rule).
    outside = metrics.binary_metrics(run_docs([f'x{i}' for i in range(100)]),
                                     {'a': 1, 'outside': 1})
    assert outside['recall'] == pytest.approx(0.0)
    assert outside['ndcg'] == pytest.approx(0.0)
    assert outside['positives'] == 2

    # Rank 11 is outside nDCG@10 but inside Recall@100.
    deep = metrics.binary_metrics(run_docs([f'x{i}' for i in range(10)] + ['a'] +
                                          [f'y{i}' for i in range(89)]), {'a': 1})
    assert deep['ndcg'] == pytest.approx(0.0)
    assert deep['recall'] == pytest.approx(1.0)
    assert deep['mrr'] == pytest.approx(1.0 / 11.0)

    empty = metrics.binary_metrics([], {})
    assert empty == {'ndcg': 0.0, 'recall': 0.0, 'mrr': 0.0, 'hit1': 0.0,
                     'zero': True, 'positives': 0}


def test_domain_aggregate_and_group_aggregate_equal_domain_weights():
    perquery = {
        'biology': {'b1': {'ndcg': 1.0, 'recall': 1.0, 'mrr': 1.0, 'hit1': 1.0,
                           'zero': False, 'depth': 0, 'conversation': 'c1',
                           'long_positive': True},
                    'b2': {'ndcg': 0.0, 'recall': 0.5, 'mrr': 0.5, 'hit1': 0.0,
                           'zero': True, 'depth': 1, 'conversation': 'c1',
                           'long_positive': True}},
        'law': {'l1': {'ndcg': 0.5, 'recall': 1.0, 'mrr': 1.0, 'hit1': 1.0,
                       'zero': False, 'depth': 1, 'conversation': 'c2',
                       'long_positive': False}},
    }
    assert metrics.domain_aggregate(perquery['biology'])['ndcg'] == pytest.approx(0.5)
    groups = metrics.group_aggregate(perquery)
    # Domains are averaged equally, then BRIGHT6 = biology only, other5 = law.
    assert groups['BRIGHT6']['macro_ndcg'] == pytest.approx(0.5)
    assert groups['other5']['macro_ndcg'] == pytest.approx(0.5)
    assert groups['first']['macro_ndcg'] == pytest.approx(1.0)
    assert groups['followup']['macro_ndcg'] == pytest.approx(0.25)
    assert groups['long_positive']['count'] == 2


def fixture(tmp_path, domains=('biology', 'law')):
    corpus = {domain: [f'd{i:03d}' for i in range(101)] for domain in domains}
    topics = []
    qrels = {}
    for domain in domains:
        topic = f'{domain}_turn_0'
        topics.append({'domain': domain, 'topic': topic, 'conversation': f'{domain}-c',
                       'depth': 0, 'query': 'q', 'history': ''})
        qrels[domain] = {topic: {'d000': 1}}
    return {'domains': list(domains), 'topics': topics, 'qrels': qrels,
            'corpus': corpus,
            'lengths': {domain: {f'd{i:03d}': 200 for i in range(101)}
                        for domain in domains}}


def perfect_run(fixture_data, prefix=True):
    run = {}
    for topic_record in fixture_data['topics']:
        qid = (f"{topic_record['domain']}:{topic_record['topic']}"
               if prefix else topic_record['topic'])
        run[qid] = [(f'd{i:03d}', float(100 - i)) for i in range(100)]
    return run


def evaluate_args(tmp_path, fixture_path, variants):
    return SimpleNamespace(root=tmp_path, split='valid', fixture=str(fixture_path),
                           variants=variants)


def per_domain_runs(tmp_path, data, name='runs', mutate=None, prefix=True):
    """One TREC per domain; the variant pattern carries ``{domain}``."""
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    for domain in data['domains']:
        run = {}
        for topic_record in data['topics']:
            if topic_record['domain'] != domain:
                continue
            qid = (f"{domain}:{topic_record['topic']}" if prefix
                   else topic_record['topic'])
            pairs = [(f'd{i:03d}', float(100 - i)) for i in range(100)]
            if mutate:
                pairs = mutate(domain, topic_record['topic'], pairs)
            if pairs is not None:
                run[qid] = pairs
        write_trec(folder / f'{domain}.trec', run)
    return f'run={folder}/{{domain}}.trec'


def test_fixture_evaluation_complete_qrels_and_macro(tmp_path):
    data = fixture(tmp_path)
    fixture_path = dump(tmp_path / 'fixture.json', data)
    metrics.evaluate(evaluate_args(tmp_path, fixture_path,
                                   [per_domain_runs(tmp_path, data)]))

    payload = json.loads((tmp_path / 'metrics/valid.json').read_text())
    assert payload['denominator'] == {'topics': 2, 'domains': 2, 'positives': 2,
                                      'rule': 'all official questions; corpus-filtered complete qrels'}
    record = payload['runs']['run']
    assert record['status'] == 'complete' and record['complete'] is True
    assert record['macro']['ndcg'] == pytest.approx(1.0)
    assert record['domains']['biology']['topics'] == 1


def test_missing_topic_is_reported_not_silently_dropped(tmp_path):
    data = fixture(tmp_path)
    fixture_path = dump(tmp_path / 'fixture.json', data)
    pattern = per_domain_runs(
        tmp_path, data,
        mutate=lambda domain, topic, pairs: None if domain == 'law' else pairs)
    metrics.evaluate(evaluate_args(tmp_path, fixture_path, [pattern]))
    payload = json.loads((tmp_path / 'metrics/valid.json').read_text())
    record = payload['runs']['run']
    assert record['complete'] is False
    assert record['status'] == 'incomplete'
    assert 'law:law_turn_0' in record['missing']
    # Present topics are still evaluated; the denominator is unchanged.
    assert payload['denominator']['topics'] == 2

    # A run covering the missing topic must satisfy the exact coverage rule.
    with pytest.raises(ValueError):
        metrics.validate_domain({'unexpected': run_docs([f'd{i:03d}' for i in range(100)])},
                                {'biology_turn_0'}, set(data['corpus']['biology']),
                                'run')


def test_invalid_run_lengths_and_domains_are_rejected(tmp_path):
    data = fixture(tmp_path)
    fixture_path = dump(tmp_path / 'fixture.json', data)

    short = per_domain_runs(
        tmp_path, data, name='short',
        mutate=lambda domain, topic, pairs: pairs[:99]
        if domain == 'biology' else pairs)
    with pytest.raises(ValueError):
        metrics.evaluate(evaluate_args(tmp_path, fixture_path, [short]))

    duplicate = per_domain_runs(
        tmp_path, data, name='dup',
        mutate=lambda domain, topic, pairs: pairs[:99] + [('d000', 1.0)]
        if domain == 'biology' else pairs)
    with pytest.raises(ValueError):
        metrics.evaluate(evaluate_args(tmp_path, fixture_path, [duplicate]))


def test_bare_unique_topics_in_single_file(tmp_path):
    """A single TREC may use bare qids when each topic belongs to one domain."""
    data = fixture(tmp_path)
    fixture_path = dump(tmp_path / 'fixture.json', data)
    run_path = write_trec(tmp_path / 'bare.trec', perfect_run(data, prefix=False))
    metrics.evaluate(evaluate_args(tmp_path, fixture_path, [str(run_path)]))
    payload = json.loads((tmp_path / 'metrics/valid.json').read_text())
    assert payload['runs']['bare']['status'] == 'complete'
    assert payload['runs']['bare']['macro']['ndcg'] == pytest.approx(1.0)


def test_missing_run_is_explicit_not_an_error(tmp_path):
    data = fixture(tmp_path)
    fixture_path = dump(tmp_path / 'fixture.json', data)
    metrics.evaluate(evaluate_args(tmp_path, fixture_path, ['absent.trec']))
    payload = json.loads((tmp_path / 'metrics/valid.json').read_text())
    record = payload['runs']['absent']
    assert record['status'] == 'not_run' and record['complete'] is False
    assert len(record['missing']) == 2


def test_ambiguous_bare_topic_across_domains_is_rejected(tmp_path):
    data = fixture(tmp_path)
    shared = 'shared_turn_0'
    data['topics'][1]['topic'] = shared
    data['topics'][0]['topic'] = shared
    data['qrels'] = {'biology': {shared: {'d000': 1}},
                     'law': {shared: {'d000': 1}}}
    path = write_trec(tmp_path / 'flat.trec',
                      {shared: run_docs([f'd{i:03d}' for i in range(100)])})
    expected = {d: {r['topic'] for r in data['topics'] if r['domain'] == d}
                for d in data['domains']}
    with pytest.raises(ValueError, match='ambiguous'):
        metrics.load_ranked(str(path), data['domains'], expected)


def test_read_ranked_rejects_out_of_order_or_duplicate_ranks(tmp_path):
    path = tmp_path / 'bad.trec'
    path.write_text('q Q0 d1 2 5 x\nq Q0 d2 1 4 x\n')
    with pytest.raises(AssertionError):
        metrics.read_ranked(path)


def test_group_aggregate_omits_domains_with_no_turns():
    perquery = {
        'biology': {'b1': {'ndcg': 1.0, 'recall': 1.0, 'mrr': 1.0, 'hit1': 1.0,
                           'zero': False, 'depth': 0, 'long_positive': True}},
        'law': {},
    }
    groups = metrics.group_aggregate(perquery)
    assert list(groups['first']['domains']) == ['biology']
    assert groups['other5']['available'] is False
    assert groups['other5']['macro_ndcg'] is None
    assert groups['BRIGHT6']['macro_ndcg'] == pytest.approx(1.0)


def test_missing_prediction_keeps_full_denominator_and_counts_zero(tmp_path):
    data = fixture(tmp_path)
    perquery, zero = metrics.evaluate_run(
        {}, data['qrels']['biology'], data['topics'][:1], {}, set(data['corpus']['biology']),
        'missing')
    value = perquery['biology_turn_0']
    assert value['prediction'] is False
    assert value['ndcg'] == 0.0 and value['recall'] == 0.0 and value['mrr'] == 0.0
    assert zero == 1


def test_independent_recomputation_matches_primary(tmp_path):
    pytest.importorskip('pytrec_eval')
    from evaluation import round3_independent as independent

    ranked = {'q': [(f'd{i:03d}', float(100 - i)) for i in range(100)]}
    qrels = {'q': {'d003': 1, 'd020': 1}}
    scores = independent.pytrec_scores(ranked, qrels)
    primary = metrics.binary_metrics(ranked['q'], qrels['q'])
    assert scores['q']['ndcg_cut_10'] == pytest.approx(primary['ndcg'], abs=1e-12)
    assert scores['q']['recall_100'] == pytest.approx(primary['recall'], abs=1e-12)
    assert scores['q']['recip_rank'] == pytest.approx(primary['mrr'], abs=1e-12)
