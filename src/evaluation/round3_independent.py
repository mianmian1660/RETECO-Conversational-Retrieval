"""Independent round-three audit with pytrec_eval.

Reads the exported TREC rank order (never the fusion scores), recomputes
``ndcg_cut_10``, ``recall_100`` and ``recip_rank`` turn by turn, and requires a
maximum absolute error below 1e-10 against the primary evaluation.  Topic
coverage, document uniqueness and file hashes are checked here as well.

The A group is recomputed from the read-only round-two roots:
  full-history BM25, DIVER first chunk, N01, and N01 re-ranked by the fit
  eight-cell length/domain prior ``O/(rD^2)``.

Usage (repository root):
  .venv/bin/python src/evaluation/round3_independent.py --root T --split valid
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
from functools import lru_cache
import numpy as np
import pytrec_eval
from common.base import REPO, dump, sha
from evaluation.round3_metrics import (BRIGHT, domains, length_bucket, load_ranked,
                                       official_labels, official_rows, validate_domain)

S_ROOT = REPO / 'runs/method-sweep-20261202'
R_ROOT = REPO / 'runs/round2-five-20261202'
EXPECTED = {
    'bm25_full_history': (0.49843, 1e-5),
    'diver_first_chunk': (0.51967, 1e-5),
    'n01': (0.5916384, 1e-6),
    'n01_prior': (0.6288900, 1e-6),
}
METRICS = {'ndcg': 'ndcg_cut_10', 'recall': 'recall_100', 'mrr': 'recip_rank'}


def read_ranked(path):
    run = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        q, _, doc, rank, score, _ = line.split()
        assert int(rank) == len(run.setdefault(q, [])) + 1, (path, q, rank)
        run[q].append((doc, float(score)))
    return run


def validate(ranked, expected_topics, name):
    for topic, pairs in ranked.items():
        if len(pairs) != 100:
            raise ValueError(f'{name}: {topic} has {len(pairs)} documents, expected 100')
        if len({d for d, _ in pairs}) != 100:
            raise ValueError(f'{name}: {topic} contains duplicate documents')
    extra = set(ranked) - set(expected_topics)
    if extra:
        raise ValueError(f'{name}: unexpected topics {sorted(extra)[:5]}')


def pytrec_scores(ranked, qrels):
    """Score from the saved order; pytrec_eval receives descending rank scores."""
    present = {q: {d: float(101 - i) for i, (d, _) in enumerate(pairs, 1)}
               for q, pairs in ranked.items()}
    return pytrec_eval.RelevanceEvaluator(qrels, set(METRICS.values())).evaluate(present)


def aggregates(scores, rows, key):
    return float(np.mean([scores[r['topic']][key] for r in rows]))


@lru_cache(maxsize=None)
def cached_rows(domain, split):
    return tuple(official_rows(domain, split))


@lru_cache(maxsize=None)
def cached_labels(domain, split):
    return official_labels(domain, split)


def compare(label_run, expected_perquery, split, max_error=1e-10):
    ds = list(expected_perquery)
    expected_by_domain = {d: {r['topic'] for r in cached_rows(d, split)} for d in ds}
    loaded = load_ranked(label_run['path'], ds, expected_by_domain)

    # File-hash audit: one hash for a single exported TREC, one per domain otherwise.
    if isinstance(label_run.get('sha256'), dict):
        for domain, (_, path) in loaded.items():
            assert sha(path) == label_run['sha256'][domain], \
                f'{label_run["label"]}/{domain}: file hash changed'
    else:
        path = next(iter(loaded.values()))[1]
        assert sha(path) == label_run['sha256'], f'{label_run["label"]}: file hash changed'

    errors = []
    checked = 0
    for domain, queries_ in expected_perquery.items():
        rows = cached_rows(domain, split)
        assert {r['topic'] for r in rows} == expected_by_domain[domain]
        ranked, _ = loaded.get(domain, ({}, None))
        validate_domain(ranked, expected_by_domain[domain], _corpus_ids(domain),
                        f'{label_run["label"]}/{domain}')
        qrels = cached_labels(domain, split)
        scores = pytrec_scores(ranked, qrels) if ranked else {}
        for topic, value in queries_.items():
            if not value.get('prediction', True):
                continue
            checked += 1
            for name, key in METRICS.items():
                expected = scores[topic][key] if topic in scores else 0.0
                errors.append(abs(float(value[name]) - float(expected)))
    largest = max(errors, default=0.0)
    assert largest < max_error, (label_run['label'], largest)
    return {'topics_checked': checked, 'max_abs_error': largest, 'threshold': max_error,
            'sha256': label_run['sha256'], 'passed': True}


@lru_cache(maxsize=None)
def _corpus_ids(domain):
    from common.base import corpus
    return frozenset(corpus(domain)[0])


def fit_lengths():
    lengths = {}
    for domain in domains():
        folder = S_ROOT / domain / 'encodings/diver'
        ids = json.loads((folder / 'ids.json').read_text(encoding='utf-8'))
        complete = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        table = {}
        for shard in complete['shards']:
            table.update(zip(ids[shard['begin']:shard['end']], shard['source_tokens']))
        lengths[domain] = table
    return lengths


def prior_cells():
    """Count P/U over every fit question's DIVER first-chunk top 30."""
    lengths = fit_lengths()
    counts = {}
    for domain in domains():
        group = 0 if domain in BRIGHT else 1
        run = read_ranked(R_ROOT / domain / 'fit/baseline.trec')
        # official_labels(valid) is restricted to held-out valid topics; fit needs train topics.
        from common.base import partition, queries
        rows = queries(domain, 'train')
        fit = set(partition(rows, 42, 0.2)['train'])
        fit_rows = [r for r in rows if r['topic'] in fit]
        labels = {t: v for t, v in _train_labels(domain).items() if t in fit}
        for row in fit_rows:
            for doc, _ in run[row['topic']][:30]:
                cell = (group, length_bucket(lengths[domain][doc]))
                entry = counts.setdefault(cell, {'P': 0, 'U': 0})
                entry['P' if labels.get(row['topic'], {}).get(doc, 0) > 0 else 'U'] += 1
    prior = {f'{g}:{b}': {'P': v['P'], 'U': v['U'], 'O': (v['P'] + 1) / (v['U'] + 1)}
             for (g, b), v in sorted(counts.items())}
    assert sum(v['P'] + v['U'] for v in counts.values()) == 50550, 'fit pair count changed'
    return prior, lengths


def _train_labels(domain):
    from common.base import DATA, corpus
    ids = set(corpus(domain)[0])
    labels = {}
    for line in (DATA / domain / 'qrels_train.txt').read_text(encoding='utf-8').splitlines():
        topic, _, doc, rel = line.split()
        labels.setdefault(topic, {})[doc] = int(rel)
    return {t: {d: rel for d, rel in v.items() if d in ids} for t, v in labels.items()}


def a_group():
    prior, lengths = prior_cells()
    root = S_ROOT
    outer = R_ROOT
    records = {}
    values = {}

    def evaluate_named(name, path_map, split='valid'):
        by_domain = {}
        for domain in domains():
            rows = official_rows(domain, split)
            ranked = read_ranked(path_map(domain, name))
            validate(ranked, {r['topic'] for r in rows}, f'A/{name}/{domain}')
            scores = pytrec_scores(ranked, official_labels(domain, split))
            by_domain[domain] = {
                metric: aggregates(scores, rows, key) for metric, key in METRICS.items()}
        macro = {metric: float(np.mean([v[metric] for v in by_domain.values()]))
                 for metric in METRICS}
        records[name] = {'domains': by_domain, 'macro': macro,
                         'sha256': {d: sha(path_map(d, name)) for d in domains()}}
        values[name] = macro['ndcg']
        return by_domain

    evaluate_named('bm25_full_history', lambda d, n: S_ROOT / d / 'valid' / 'b1.trec')
    evaluate_named('diver_first_chunk', lambda d, n: R_ROOT / d / 'valid' / 'baseline.trec')
    evaluate_named('n01', lambda d, n: R_ROOT / d / 'valid' / 'n01.trec')

    # N01 top 30 re-ranked by O/rD^2, tail 31-100 keeps N01 order.
    by_domain = {}
    for domain in domains():
        group = 0 if domain in BRIGHT else 1
        rows = official_rows(domain, 'valid')
        base_run = read_ranked(R_ROOT / domain / 'valid/n01.trec')
        reranked = {}
        for row in rows:
            topic = row['topic']
            top = base_run[topic][:30]
            scores = [prior[f'{group}:{length_bucket(lengths[domain][doc])}']['O'] / ((rank + 1) ** 2)
                      for rank, (doc, _) in enumerate(top)]
            order = np.argsort(-np.asarray(scores), kind='stable')
            reranked[topic] = [top[i] for i in order] + base_run[topic][30:]
        validate(reranked, {r['topic'] for r in rows}, f'A/n01_prior/{domain}')
        scores = pytrec_scores(reranked, official_labels(domain, 'valid'))
        by_domain[domain] = {metric: aggregates(scores, rows, key) for metric, key in METRICS.items()}
    values['n01_prior'] = float(np.mean([v['ndcg'] for v in by_domain.values()]))
    records['n01_prior'] = {'domains': by_domain,
                            'macro': {metric: float(np.mean([v[metric] for v in by_domain.values()]))
                                      for metric in METRICS},
                            'rerank': 'N01 top30 by O/rD^2, stable tie by original rank; tail 31-100 preserved'}
    checks = {}
    for name, (expected, tolerance) in EXPECTED.items():
        observed = values[name]
        error = abs(observed - expected)
        checks[name] = {'expected': expected, 'observed': observed, 'abs_error': error,
                        'tolerance': tolerance, 'passed': error < tolerance}
    return {'prior_cells': prior, 'runs': records, 'checks': checks,
            'expected_source': 'docs/round3_contract.md section 6 and manual section 7'}


def a_only_output(args):
    return bool(getattr(args, 'a_only', False))


def audit(args):
    root = Path(args.root)
    split = args.split
    metrics_path = root / 'metrics' / f'{split}.json'
    perquery_path = root / 'metrics' / f'{split}_perquery.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8')) if not args.a_only else None
    perquery = json.loads(perquery_path.read_text(encoding='utf-8')) if not args.a_only else None
    main = {}
    if not args.a_only:
        for label, record in metrics['runs'].items():
            if record['status'] == 'not_run':
                main[label] = {'status': 'not_run', 'passed': False}
                continue
            main[label] = compare(record, perquery[label], split)
            main[label]['status'] = record['status']
    a = a_group()
    passed = all(v['passed'] for v in main.values() if v.get('status') != 'not_run') and \
        all(v['passed'] for v in a['checks'].values())
    payload = {'schema': 'round3-independent-v1', 'split': split, 'complete': passed,
               'evaluator': 'pytrec_eval on saved TREC rank order',
               'main': main, 'a_group': a,
               'main_metrics_sha256': sha(metrics_path) if metrics_path.exists() else None,
               'main_perquery_sha256': sha(perquery_path) if perquery_path.exists() else None}
    name = f'independent-a-{split}.json' if a_only_output(args) else f'independent-{split}.json'
    dump(root / 'metrics' / name, payload)
    print(json.dumps({'complete': passed,
                      'main_errors': {k: v.get('max_abs_error') for k, v in main.items()},
                      'a_group': {k: {'observed': v['observed'], 'expected': v['expected'],
                                      'error': v['abs_error'], 'passed': v['passed']}
                                  for k, v in a['checks'].items()}}, indent=2), flush=True)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=REPO / 'runs/round3')
    p.add_argument('--split', choices=['valid', 'dev'], required=True)
    p.add_argument('--a-only', action='store_true',
                   help='recompute only the A group; no T metrics needed')
    args = p.parse_args()
    audit(args)


if __name__ == '__main__':
    main()
