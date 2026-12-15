"""Round-three paired uncertainty for the three registered comparisons.

Unit of resampling: whole conversation, stratified by domain.  One shared index
draw is used inside every domain for all comparisons and all bootstrap
replicates; a domain mean is recomputed from the turns actually drawn.  The
macro statistic is the equal-domain mean.

Whole-conversation paired sign permutation gives a p-value per comparison;
Holm correction uses the actual number of tests (never a hard-coded constant).
Intervals that cross zero are reported as ``证据不足``; no equivalence claim.

H has only six conversations and is listed per conversation without any
pseudo-independent interval or p-value.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from common.base import REPO, dump

DEFAULT_RUNS = {
    '9B_L': 'qwen3.5-9b/L',
    '9B_LDO': 'qwen3.5-9b/LDO',
    '4B_LDO': 'qwen3.5-4b/LDO',
    '0.8B_L': 'qwen3.5-0.8b/L',
    '0.8B_LDO': 'qwen3.5-0.8b/LDO',
}
COMPARISONS = {
    '9B_LDO_minus_9B_L': ('9B_LDO', '9B_L'),
    '4B_LDO_minus_9B_L': ('4B_LDO', '9B_L'),
    'G9B_minus_G0.8B': (('9B_LDO', '9B_L'), ('0.8B_LDO', '0.8B_L')),
}
LABELS = {'9B_LDO_minus_9B_L': '9B LDO - 9B L',
          '4B_LDO_minus_9B_L': '4B LDO - 9B L',
          'G9B_minus_G0.8B': 'G(9B) - G(0.8B), G = LDO - L'}


def conversation_table(details, runs, left, right):
    """Per-domain {conversation: [delta sums]} using paired turns."""
    result = {}
    domains = set(details[runs[left]]) & set(details[runs[right]])
    for domain in sorted(domains):
        lhs, rhs = details[runs[left]][domain], details[runs[right]][domain]
        if set(lhs) != set(rhs):
            raise ValueError(f'{domain}: comparison topics differ between {left} and {right}')
        table = {}
        for topic, value in lhs.items():
            conv = value['conversation']
            delta = value['ndcg'] - rhs[topic]['ndcg']
            table.setdefault(conv, []).append(delta)
        result[domain] = table
    return result


def signed_tables(details, runs, comparison):
    left, right = comparison
    groups = {}
    for domain, table in conversation_table(details, runs, left, right).items():
        groups[domain] = {c: float(np.sum(v)) for c, v in table.items()}
    return groups


def g_table(details, runs, model):
    return conversation_table(details, runs, f'{model}_LDO', f'{model}_L')


def build_comparison(details, runs, name):
    spec = COMPARISONS[name]
    groups = {}
    if name == 'G9B_minus_G0.8B':
        a = g_table(details, runs, '9B')
        b = g_table(details, runs, '0.8B')
        for domain in sorted(set(a) & set(b)):
            if set(a[domain]) != set(b[domain]):
                raise ValueError(f'{domain}: G conversation sets differ')
            groups[domain] = {c: float(np.sum(a[domain][c]) - np.sum(b[domain][c]))
                              for c in a[domain]}
    else:
        groups = signed_tables(details, runs, spec)
    return groups


def compute(groups, counts, draws, replicate_count):
    """Macro delta and bootstrap replicates from shared indices."""
    per_replicate = np.zeros(replicate_count)
    observed = []
    for domain in sorted(groups):
        conversations, indices = draws[domain]
        sums = np.asarray([groups[domain][c] for c in conversations], float)
        turns = np.asarray([counts[domain][c] for c in conversations], float)
        per_replicate += sums[indices].sum(1) / turns[indices].sum(1) / len(groups)
        observed.append(sums.sum() / turns.sum())
    return float(np.mean(observed)), per_replicate


def sign_permutation(groups, counts, observed, tests, replicate_count, seed=42):
    """Whole-conversation paired sign flips, domain-stratified."""
    rng = np.random.default_rng(seed + tests)
    per_replicate = np.zeros(replicate_count)
    for domain in sorted(groups):
        conversations = sorted(groups[domain])
        sums = np.asarray([groups[domain][c] for c in conversations], float)
        turns = np.asarray([counts[domain][c] for c in conversations], float)
        signs = rng.choice([-1.0, 1.0], size=(replicate_count, len(sums)))
        per_replicate += (signs * sums).sum(1) / turns.sum() / len(groups)
    return float((1 + np.sum(np.abs(per_replicate) >= abs(observed))) / (replicate_count + 1))


def holm(records):
    """Holm step-down over the actual number of registered tests."""
    tests = len(records)
    running = 0.0
    for rank, record in enumerate(sorted(records, key=lambda r: r['permutation_p'])):
        running = max(running, min(1.0, record['permutation_p'] * (tests - rank)))
        record['holm_p'] = running
    return tests


def h_conversations(path, runs):
    """Six-conversation drones diagnostic, listed without pseudo-replication."""
    details = json.loads(Path(path).read_text(encoding='utf-8'))
    rows, skipped = [], []
    for name in COMPARISONS:
        spec = COMPARISONS[name]
        roles = {r for pair in (spec if isinstance(spec[0], tuple) else (spec,)) for r in pair}
        if any(runs[r] not in details for r in roles):
            skipped.append({'comparison': name, 'reason': 'run missing from H export'})
            continue
        if name == 'G9B_minus_G0.8B':
            table = build_comparison(details, runs, name)
            for domain, conversations in table.items():
                for conversation, value in sorted(conversations.items()):
                    rows.append({'comparison': name, 'domain': domain,
                                 'conversation': conversation,
                                 'mean_turn_delta': float(value), 'turns': None})
        else:
            left, right = spec
            for domain, conversations in conversation_table(details, runs, left, right).items():
                for conversation, values in sorted(conversations.items()):
                    rows.append({'comparison': name, 'domain': domain,
                                 'conversation': conversation,
                                 'mean_turn_delta': float(np.mean(values)), 'turns': len(values)})
    return {'rows': rows, 'skipped': skipped,
            'conversations': len({r['conversation'] for r in rows}),
            'note': 'H has six conversations; rows are descriptive only, no interval or p-value'}


def run(args):
    root = Path(args.root)
    path = Path(args.perquery) if args.perquery else root / 'metrics' / f'{args.split}_perquery.json'
    details = json.loads(path.read_text(encoding='utf-8'))
    runs = dict(DEFAULT_RUNS)
    for item in args.run or []:
        name, value = item.split('=', 1)
        runs[name] = value
    missing = sorted({r for spec in COMPARISONS.values()
                      for pair in (spec if isinstance(spec[0], tuple) else (spec,))
                      for r in pair} - set(runs))
    if missing:
        raise KeyError(f'missing run mapping: {missing}')

    result = {'schema': 'round3-bootstrap-v1', 'seed': args.seed,
              'resamples': args.resamples, 'split': args.split,
              'unit': 'whole conversation, stratified by domain',
              'shared_indices': True,
              'source_perquery': str(path), 'runs': {k: runs[k] for k in sorted(runs)},
              'comparisons': {}}

    # Build conversation sums plus turn counts per comparison.
    prepared = {}
    for name in COMPARISONS:
        spec = COMPARISONS[name]
        if name == 'G9B_minus_G0.8B':
            a = g_table(details, runs, '9B')
            b = g_table(details, runs, '0.8B')
            groups, counts = {}, {}
            for domain in sorted(set(a) & set(b)):
                if set(a[domain]) != set(b[domain]):
                    raise ValueError(f'{domain}: G conversation sets differ')
                groups[domain] = {c: float(np.sum(a[domain][c]) - np.sum(b[domain][c]))
                                  for c in a[domain]}
                counts[domain] = {c: len(a[domain][c]) for c in a[domain]}
        else:
            left, right = spec
            table = conversation_table(details, runs, left, right)
            groups = {d: {c: float(np.sum(v)) for c, v in t.items()} for d, t in table.items()}
            counts = {d: {c: len(v) for c, v in t.items()} for d, t in table.items()}
        prepared[name] = (groups, counts)

    # Shared draws across comparisons (per domain).
    all_domains = {d for groups, _ in prepared.values() for d in groups}
    rng = np.random.default_rng(args.seed)
    draws = {}
    for domain in sorted(all_domains):
        sizes = {len(v[0][domain]) for v in prepared.values() if domain in v[0]}
        if len(sizes) != 1:
            raise ValueError(f'{domain}: comparisons have different conversation counts')
        n = sizes.pop()
        draws[domain] = rng.integers(0, n, size=(args.resamples, n))

    for name, (groups, counts) in prepared.items():
        domain_draws = {}
        for domain in groups:
            conversations = sorted(groups[domain])
            domain_draws[domain] = (conversations, draws[domain])
        delta, replicate = compute(groups, counts, domain_draws, args.resamples)
        ci = np.quantile(replicate, [0.025, 0.975]).tolist()
        if ci[0] <= 0 <= ci[1]:
            verdict = '证据不足（区间跨零，不宣称等效）'
        elif delta > 0:
            verdict = '正向增益'
        else:
            verdict = '负向增益'
        result['comparisons'][name] = {
            'label': LABELS[name], 'delta': delta, 'ci95': ci,
            'verdict': verdict,
            'conversations': int(sum(len(v) for v in groups.values())),
            'domains': len(groups),
        }

    for name, record in result['comparisons'].items():
        groups, counts = prepared[name]
        record['permutation_p'] = sign_permutation(groups, counts, record['delta'], 0,
                                                   args.resamples, args.seed)
    tests = holm(list(result['comparisons'].values()))
    result['holm_tests'] = tests

    if args.h_perquery:
        result['h'] = h_conversations(args.h_perquery, runs)
    dump(root / 'metrics' / 'bootstrap.json', result)
    print(json.dumps({k: {'delta': v['delta'], 'ci95': v['ci95'],
                          'permutation_p': v['permutation_p'], 'holm_p': v['holm_p'],
                          'verdict': v['verdict']}
                      for k, v in result['comparisons'].items()}, indent=2, ensure_ascii=False),
          flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=REPO / 'runs/round3')
    p.add_argument('--split', choices=['valid', 'dev'], default='valid')
    p.add_argument('--perquery', help='override perquery JSON path')
    p.add_argument('--run', action='append',
                   help='role=label mapping; defaults assume qwen3.5-*/L and */LDO')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--h-perquery', help='drones six-conversation perquery JSON')
    args = p.parse_args()
    run(args)


if __name__ == '__main__':
    main()
