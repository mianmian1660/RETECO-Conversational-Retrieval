"""Round-three fit prior: eight cells over DIVER first-block top-30 candidates.

The only inputs are the fit retrieval run (R/<domain>/fit/baseline.trec, first-block
DIVER), the untruncated DIVER token counts kept with the round-two indexes, and the
official train qrels.  No valid/dev label is read here.

Cell definition (contract section 5):
  * length: untruncated DIVER token count in <=128 / 129-256 / 257-512 / >512;
  * group:  BRIGHT six domains vs. the remaining five domains;
  * P = number of judged-relevant candidate pairs, U = the other pairs;
  * O = (P+1)/(U+1).

Outputs T/manifests/prior.json with the eight ratios, raw counts, two transfer
controls (domain grouping cancelled, leave-one-domain-out) and source hashes.

Usage:
    python src/policy/round3_prior.py --root runs/round3-...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.base import (DATA, config, dump, fingerprint, judgments, partition,
                         queries, sha)

SCHEMA = 'round3-prior-v1'
BRIGHT = ('biology', 'earth_science', 'economics', 'psychology', 'robotics',
          'sustainable_living')
OTHER = ('drones', 'hardware', 'law', 'medicalsciences', 'politics')
CELLS = ('<=128', '129-256', '257-512', '>512')
DEPTH = 30
PAIRS = 50550

# Manual section 2, table of U / P.  Used only as a hard reproduction check.
EXPECTED = {
    'bright': {'<=128': (19095, 191), '129-256': (5706, 356),
               '257-512': (4208, 498), '>512': (3099, 657)},
    'other': {'<=128': (1869, 142), '129-256': (3322, 593),
              '257-512': (9193, 378), '>512': (1199, 44)},
}


def cell_of(tokens):
    if tokens <= 128:
        return '<=128'
    if tokens <= 256:
        return '129-256'
    if tokens <= 512:
        return '257-512'
    return '>512'


def group_of(domain):
    if domain in BRIGHT:
        return 'bright'
    assert domain in OTHER, f'unknown domain {domain!r}'
    return 'other'


def ratio(p, u):
    # Add-one smoothed relevance odds; this is the frozen O.
    return (p + 1.0) / (u + 1.0)


def summarize(raw):
    """raw: {cell: [total, P]} -> {cell: {P, U, O}}."""
    out = {}
    for cell in CELLS:
        total, positive = raw[cell]
        unrelated = total - positive
        out[cell] = {'P': int(positive), 'U': int(unrelated),
                     'total': int(total), 'O': ratio(positive, unrelated)}
    return out


def fit_run(domain, fit_topics, root):
    """Top-30 DIVER first-block candidates in retrieval order, per fit topic."""
    path = Path(root) / domain / 'fit/baseline.trec'
    run = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        topic, _, doc, rank, _, _ = line.split()
        rank = int(rank)
        if topic in fit_topics and rank <= DEPTH:
            run.setdefault(topic, []).append((rank, doc))
    for topic, pairs in run.items():
        pairs.sort()
        assert [r for r, _ in pairs] == list(range(1, DEPTH + 1)), (domain, topic)
    assert set(run) == fit_topics, (domain, len(run), len(fit_topics))
    return {topic: [doc for _, doc in pairs] for topic, pairs in run.items()}


def token_counts(domain, sweep_root, index_root):
    """Untruncated DIVER token count per parent doc, aligned by corpus order.

    ``ids.json`` lives in the sweep root (S), ``complete.json`` in the round-two
    root (R); both are aligned to the same corpus order.
    """
    ids = json.loads((Path(sweep_root) / domain / 'encodings/diver/ids.json')
                     .read_text(encoding='utf-8'))
    counts = json.loads((Path(index_root) / 'indexes' / domain / 'complete.json')
                        .read_text(encoding='utf-8'))['token_counts']
    assert len(ids) == len(counts), (domain, len(ids), len(counts))
    assert len(ids) == len(set(ids)), f'duplicate doc ids in {domain}'
    return dict(zip(ids, counts))


def collect(domains, fit_root, sweep_root, index_root, seed):
    raw = {'bright': {c: [0, 0] for c in CELLS},
           'other': {c: [0, 0] for c in CELLS}}
    per_domain = {}
    source_sha = {}
    pairs = 0
    for domain in domains:
        rows = queries(domain, 'train')
        split_ids = partition(rows, seed, config()['validation_fraction'])
        fit_topics = set(split_ids['train'])
        run = fit_run(domain, fit_topics, fit_root)
        counts = token_counts(domain, sweep_root, index_root)
        labels = judgments(domain, 'train')
        relevant = {topic: {doc for doc, rel in docs.items() if rel > 0}
                    for topic, docs in labels.items()}
        group = group_of(domain)
        domain_raw = {c: [0, 0] for c in CELLS}
        for topic in sorted(run):
            docs = run[topic]
            assert len(docs) == DEPTH
            for doc in docs:
                if doc not in counts:
                    raise KeyError(f'{domain}/{topic}: {doc} missing token count')
                cell = cell_of(counts[doc])
                positive = doc in relevant.get(topic, set())
                raw[group][cell][0] += 1
                raw[group][cell][1] += int(positive)
                domain_raw[cell][0] += 1
                domain_raw[cell][1] += int(positive)
                pairs += 1
        per_domain[domain] = {'group': group, 'topics': len(run),
                              'cells': summarize(domain_raw)}
        source_sha[domain] = {
            'fit_run': _file_sha(Path(fit_root) / domain / 'fit/baseline.trec'),
            'diver_ids': _file_sha(Path(sweep_root) / domain / 'encodings/diver/ids.json'),
            'complete': _file_sha(Path(index_root) / 'indexes' / domain / 'complete.json'),
            'qrels_train': _file_sha(DATA / domain / 'qrels_train.txt'),
        }
    return raw, per_domain, source_sha, pairs


def config_path():
    repo = Path(__file__).resolve().parents[2]
    round3 = repo / 'configs/round3.json'
    return round3 if round3.exists() else repo / 'configs/method_sweep.json'


def _file_sha(path):
    """Hash a source file when it exists; tolerate synthetic test fixtures."""
    path = Path(path)
    return sha(path) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='round-three run root T (prior written to T/manifests)')
    parser.add_argument('--fit-root', type=Path,
                        default=Path('runs/round2-five-20261202'),
                        help='read-only round-two run root holding fit/baseline.trec')
    parser.add_argument('--old-root', type=Path,
                        default=Path('runs/method-sweep-20261202'),
                        help='read-only sweep root holding DIVER ids.json')
    parser.add_argument('--index-root', type=Path,
                        default=Path('runs/round2-five-20261202'),
                        help='read-only round-two root holding indexes/complete.json')
    parser.add_argument('--domains', nargs='+', default=config()['domains'])
    parser.add_argument('--seed', type=int, default=config()['seed'])
    args = parser.parse_args()

    raw, per_domain, source_sha, pairs = collect(
        args.domains, args.fit_root, args.old_root, args.index_root, args.seed)

    if pairs != PAIRS:
        raise AssertionError(f'candidate pairs {pairs} != {PAIRS}')

    cells = {group: summarize(raw[group]) for group in ('bright', 'other')}
    for group in cells:
        for cell in CELLS:
            got = (cells[group][cell]['U'], cells[group][cell]['P'])
            want = EXPECTED[group][cell]
            if got != want:
                domain_detail = {d: v['cells'][cell]
                                 for d, v in per_domain.items() if v['group'] == group}
                raise AssertionError(
                    f'{group}/{cell} U/P {got} != manual {want}; '
                    f'check candidate order, untruncated token counts and the '
                    f'complete evaluation denominator. Domain cells: {domain_detail}')

    # Domain-group cancellation: four merged length cells.
    merged = {c: [raw['bright'][c][i] + raw['other'][c][i] for i in (0, 1)]
              for c in CELLS}
    cancel = summarize(merged)

    # Leave-one-domain-out: subtract the target domain, keep the group split.
    leave = {}
    for target in args.domains:
        group = group_of(target)
        contribution = {c: [per_domain[target]['cells'][c]['total'],
                            per_domain[target]['cells'][c]['P']] for c in CELLS}
        held = {g: {c: [raw[g][c][0] - (contribution[c][0] if g == group else 0),
                        raw[g][c][1] - (contribution[c][1] if g == group else 0)]
                    for c in CELLS} for g in ('bright', 'other')}
        leave[target] = {'group': group,
                         'cells': {g: summarize(held[g]) for g in ('bright', 'other')}}

    payload = {
        'schema': SCHEMA,
        'pairs': pairs,
        'depth': DEPTH,
        'seed': args.seed,
        'cells': cells,
        'controls': {
            'cancel_domain_group': cancel,
            'leave_one_domain_out': leave,
        },
        'counts': per_domain,
        'groups': {'bright': list(BRIGHT), 'other': list(OTHER)},
        'definitions': {
            'length': 'untruncated DIVER token count',
            'P': 'judged-relevant candidate pairs',
            'U': 'remaining candidate pairs (unjudged is not confirmed irrelevant)',
            'O': '(P+1)/(U+1)',
            'fit_candidates': 'fit baseline.trec first-block DIVER top 30 per topic',
        },
        'source_sha': source_sha,
        'config_sha': sha(config_path()),
    }
    payload['fingerprint'] = fingerprint(
        {'cells': cells, 'groups': payload['groups'], 'pairs': pairs})
    out = Path(args.root) / 'manifests/prior.json'
    dump(out, payload)
    print(json.dumps({'prior': str(out), 'pairs': pairs,
                      'fingerprint': payload['fingerprint'],
                      'O': {g: {c: round(cells[g][c]['O'], 6) for c in CELLS}
                            for g in cells}}, indent=2))


if __name__ == '__main__':
    main()
