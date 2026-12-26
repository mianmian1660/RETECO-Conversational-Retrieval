"""Validate the team's aggregate tables, optionally rendering charts without any runs or labels."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / 'final/tables'


def read(name):
    with (TABLES / f'{name}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def indexed(name, key):
    rows = read(name)
    result = {r[key]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError(f'Duplicate {key} in {name}')
    return result


def check(ok, context):
    if not ok:
        raise ValueError(context)


def equal(x, y, context):
    check(math.isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0),
          f'{context}: {x} vs {y}')


def check_dev():
    methods = indexed('dev_main', 'method_id')
    domains = indexed('dev_domain', 'domain')
    stats = json.loads((TABLES / 'dev_stats.json').read_text(encoding='utf-8'))
    check(set(methods) == {'direct_fusion', 'joint_evidence'} and len(domains) == 11, 'Dev scope')
    check(all(int(r['turns']) == 858 for r in methods.values()), 'Dev turns')
    slices = indexed('dev_slice', 'slice')
    check(sum(int(slices[k]['turns']) for k in ('first_turn', 'follow_up')) == 858, 'Dev slices')
    for metric in ('ndcg10', 'recall100', 'mrr100', 'top1_hit'):
        for prefix, key in [('old', 'direct_fusion'), ('new', 'joint_evidence')]:
            equal(mean(float(d[f'{prefix}_{metric}']) for d in domains.values()),
                  methods[key][metric], f'{key} macro {metric}')
        for k, d in [*domains.items(), *slices.items()]:
            equal(float(d[f'new_{metric}']) - float(d[f'old_{metric}']),
                  d[f'delta_{metric}'], f'{k} {metric}')
        equal(mean(float(d[f'delta_{metric}']) for d in domains.values()),
              stats['delta'][metric], f'Dev delta {metric}')
    for key, expected in [('entered_top10_total', 35), ('left_top10_total', 9),
                          ('top1_corrected', stats['top1']['corrected']),
                          ('top1_misranked', stats['top1']['misranked'])]:
        equal(sum(int(v[key]) for v in domains.values()), expected, key)
    equal(stats['delta']['recall100'], 0, 'Dev recall delta')
    return methods, domains, stats


def check_train(domains):
    rows = indexed('train_main', 'id')
    complete = {k: r for k, r in rows.items() if r['status'] == 'passed_audit'}
    check(len(rows) == 82 and len(complete) == 69, 'Train scope')
    check([sum(r['priority'] == p for r in complete.values()) for p in ('P0', 'P1', 'P2')]
          == [56, 9, 4], 'Completed conditions')
    grouped = {k: [] for k in complete}
    for row in read('train_domain'):
        grouped[row['id']].append(row)
    folds = {k: [] for k in complete}
    for row in read('train_fold'):
        folds[row['id']].append(row)
    for k, r in complete.items():
        ds = grouped[k]
        check(len(ds) == 11 and {d['domain'] for d in ds} == set(domains), f'{k} domains')
        check(len(folds[k]) == 5 and len({f['fold'] for f in folds[k]}) == 5, f'{k} folds')
        for subset in (ds, folds[k]):
            equal(sum(int(d['turns']) for d in subset), 2113, k)
        for metric in ('ndcg10', 'mrr100', 'hit1', 'recall100'):
            equal(mean(float(d[metric]) for d in ds), r[metric], f'{k} {metric}')
        equal(r['recall100'], complete['A111']['recall100'], f'{k} recall')
        equal(float(complete['A111']['ndcg10']) - float(r['ndcg10']), r['delta_to_full'], k)

    contrasts = indexed('train_contrasts', 'id')
    check(set(contrasts) == set(rows) - {'A111'}, 'Comparison IDs')
    for key, r in contrasts.items():
        if key not in complete:
            check(r['status'] == 'not_completed' and float(r['p_holm']) == 1, key)
            continue
        left, right = (float(complete[r[f'effect_{side}']]['ndcg10']) for side in ('left', 'right'))
        equal(left - right, r['effect'], key)
        for field in ('effect', 'ci_low', 'ci_high', 'p_holm'):
            equal(r[field], complete[key][field], f'{key} {field}')
    history = json.loads((TABLES / 'train_history.json').read_text(encoding='utf-8'))
    check(set(history['follow_up']) == set(complete), 'Follow-up coverage')
    check(len(history['H']) == 4, 'History variants')
    for k, v in history['H'].items():
        equal(v['computed'] + v['reused'] + v['dedupe_hits'], 211300, k)
    coverage = indexed('train_coverage', 'id')
    check(len(coverage) == 5 and all(r['status'] == 'complete' for r in coverage.values()), 'Coverage')
    slices = {(r['id'], r['slice']): r for r in read('train_slice')}
    for k in complete:
        for label, n in [('first_turn', 496), ('second_turn', 496), ('third_plus', 1121)]:
            equal(slices[k, label]['turns'], n, f'{k} {label}')
    sh = {r['key']: float(r['value']) for r in read('train_interactions') if r['kind'] == 'shapley'}
    equal(sum(sh.values()), complete['A000']['delta_to_full'], 'Shapley sum')
    return complete, history, slices, sh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', type=Path, help='Write PNG and PDF figures to this directory')
    args = parser.parse_args()
    dev = check_dev()
    train = check_train(dev[1])
    print('Verified aggregate scores: 11 Dev domains, 69 Train conditions, 68 contrasts, 5 retrieval diagnostics.')
    if args.figures:
        from evaluation.top100_ablation_figures import render
        render(args.figures, *train, dev=dev)
        print(f'Figures written to {args.figures}')


if __name__ == '__main__':
    main()
