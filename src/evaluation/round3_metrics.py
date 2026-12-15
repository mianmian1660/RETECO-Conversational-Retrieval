"""Round-three primary evaluation.

Labels are constructed only here, after prediction.  The denominator is every
official question of the split and every corpus-internal qrel; candidates
outside the ranked list stay in the ideal denominator.  Binary nDCG@10 is
averaged per turn inside a domain, then domains are weighted equally.

Split rules:
  valid -> official train conversations, held out by common.base.partition
  dev   -> official dev conversations

A run must export exactly 100 unique, same-domain parent documents per turn.
Missing predictions are reported explicitly as an incomplete run (diagnostic
zeros); they are never silently filled.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import numpy as np
from common.base import REPO, corpus, dump, partition, queries, sha

BRIGHT = {'biology', 'earth_science', 'economics', 'psychology', 'robotics', 'sustainable_living'}
GROUP_NAMES = ('BRIGHT6', 'other5', 'first', 'followup', 'long_positive', 'short_positive')
LENGTH_BUCKETS = (128, 256, 512)


def settings():
    """Round-three overrides on top of the shared split/domain defaults."""
    base = json.loads((REPO / 'configs/method_sweep.json').read_text(encoding='utf-8'))
    path = REPO / 'configs/round3.json'
    if path.exists():
        base.update(json.loads(path.read_text(encoding='utf-8')))
    return base


def domains():
    return list(settings()['domains'])


def official_rows(domain, split):
    """Every official question in the split, including first turns."""
    assert split in ('valid', 'dev')
    rows = queries(domain, 'dev' if split == 'dev' else 'train')
    if split == 'valid':
        held = set(partition(rows, settings()['seed'], settings()['validation_fraction'])['valid'])
        rows = [r for r in rows if r['topic'] in held]
    return rows


def official_labels(domain, split):
    """Corpus-filtered complete qrels for every official topic.

    ``filtered_judgments`` omits topics without an in-corpus judgement; that is
    the wrong denominator for this evaluation, so the qrels file is read
    directly here and every official topic is retained (possibly with {}).
    """
    from common.base import DATA
    source = 'train' if split == 'valid' else split
    ids = set(corpus(domain)[0])
    labels = {}
    for line in (DATA / domain / f'qrels_{source}.txt').read_text(encoding='utf-8').splitlines():
        topic, _, doc, rel = line.split()
        labels.setdefault(topic, {})[doc] = int(rel)
    topics = [r['topic'] for r in official_rows(domain, split)]
    return {t: {d: rel for d, rel in labels.get(t, {}).items() if d in ids} for t in topics}


def fixture_labels(fixture, domain, split):
    topics = [r['topic'] for r in fixture['topics'] if r['domain'] == domain]
    labels = fixture['qrels'].get(domain, {})
    ids = set(fixture['corpus'].get(domain, []))
    return {t: {d: int(rel) for d, rel in labels.get(t, {}).items() if d in ids} for t in topics}


def fixture_rows(fixture, domain):
    return [dict(r) for r in fixture['topics'] if r['domain'] == domain]


def binary_metrics(ranked, labels, depth=100):
    """Binary nDCG@10, Recall@100, MRR@100, Hit@1 for one turn."""
    positive = {d for d, rel in labels.items() if rel > 0}
    ideal = [1.0 / math.log2(i + 2) for i in range(min(10, len(positive)))]
    denom = sum(ideal)
    dcg = sum(1.0 / math.log2(i + 2) for i, (doc, _) in enumerate(ranked[:10]) if doc in positive)
    found = [i + 1 for i, (doc, _) in enumerate(ranked[:depth]) if doc in positive]
    return {
        'ndcg': dcg / denom if denom else 0.0,
        'recall': len(found) / len(positive) if positive else 0.0,
        'mrr': 1.0 / found[0] if found else 0.0,
        'hit1': 1.0 if ranked and ranked[0][0] in positive else 0.0,
        'zero': bool(dcg == 0.0),
        'positives': len(positive),
    }


def load_lengths(root, fixture):
    """Positive-length split: untruncated DIVER token count, evaluation only."""
    if fixture is not None:
        raw = fixture.get('lengths') or {}
        return {d: {str(k): int(v) for k, v in m.items()} for d, m in raw.items()}
    result = {}
    old = REPO / 'runs/method-sweep-20261202'
    for domain in domains():
        folder = old / domain / 'encodings/diver'
        ids_path, complete_path = folder / 'ids.json', folder / 'complete.json'
        if not (ids_path.exists() and complete_path.exists()):
            result[domain] = {}
            continue
        ids = json.loads(ids_path.read_text(encoding='utf-8'))
        complete = json.loads(complete_path.read_text(encoding='utf-8'))
        length = {}
        for shard in complete['shards']:
            length.update(zip(ids[shard['begin']:shard['end']], shard['source_tokens']))
        result[domain] = length
    return result


def length_bucket(tokens):
    if tokens is None:
        return None
    if tokens <= LENGTH_BUCKETS[0]:
        return 0
    if tokens <= LENGTH_BUCKETS[1]:
        return 1
    if tokens <= LENGTH_BUCKETS[2]:
        return 2
    return 3


def split_uses_domains(split_dir):
    """True when runs are exported per domain (topic ids repeat across domains)."""
    split_dir = Path(split_dir)
    return split_dir.is_dir() and any(path.is_dir() for path in split_dir.iterdir())


def discover_variants(root, split):
    """Default run set, supporting both export layouts.

    ``<root>/runs/<model>/<split>/<variant>.trec`` and the per-domain
    ``<root>/runs/<model>/<split>/<domain>/<variant>.trec``.  The latter is
    returned as an explicit ``{domain}`` pattern so same-named topics in
    different domains are never merged.
    """
    base = Path(root) / 'runs'
    if not base.exists():
        return []
    specs = []
    for model in sorted(base.iterdir()):
        if not model.is_dir():
            continue
        split_dir = model / split
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.glob('*.trec')):
            specs.append(f'{model.name}/{path.stem}={path}')
        for domain_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for path in sorted(domain_dir.glob('*.trec')):
                specs.append(f'{model.name}/{path.stem}='
                             f'{split_dir}/{{domain}}/{path.stem}.trec')
    # A variant exported for several domains appears once.
    unique = {}
    for spec in specs:
        label, pattern = spec.split('=', 1)
        unique.setdefault(label, pattern)
    return [f'{label}={pattern}' for label, pattern in sorted(unique.items())]


def resolve_run(spec, root, split):
    """Resolve ``label=path``, ``model/variant`` or a bare run name.

    ``model/variant`` expands to ``.../<split>/{domain}/<variant>.trec`` when
    that split directory contains per-domain subdirectories.
    """
    text = str(spec)
    if '=' in text:
        label, raw = text.split('=', 1)
        path = Path(raw)
        return label, path if path.is_absolute() else REPO / path
    raw = Path(text)
    if raw.suffix == '.trec' or raw.exists():
        return raw.stem, raw if raw.is_absolute() else REPO / raw
    if '/' in text:
        model, variant = text.split('/', 1)
        split_dir = Path(root) / 'runs' / model / split
        if split_uses_domains(split_dir):
            return text, split_dir / '{domain}' / f'{variant}.trec'
        return text, split_dir / f'{variant}.trec'
    split_dir = Path(root) / 'runs' / text / split
    if split_uses_domains(split_dir):
        return text, split_dir / '{domain}' / f'{text}.trec'
    return text, split_dir / f'{text}.trec'


def read_ranked(path):
    """Read one TREC file; qids are kept exactly as exported."""
    ranked = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        q, _, doc, rank, score, _ = line.split()
        assert int(rank) == len(ranked.setdefault(q, [])) + 1, (path, q, rank)
        ranked[q].append((doc, float(score)))
    return ranked


def topic_owners(expected_by_domain):
    """Map a bare topic to the domains that use it (ids repeat across domains)."""
    owners = {}
    for domain, topics in expected_by_domain.items():
        for topic in topics:
            owners.setdefault(topic, set()).add(domain)
    return owners


def split_qid(qid, domains):
    """Accept a ``domain:topic`` qid; bare topics are resolved by ownership."""
    if ':' in qid:
        head, tail = qid.split(':', 1)
        if head in domains:
            return head, tail
    return None, qid


def load_ranked(pattern, domains, expected_by_domain):
    """Load per-domain or single-file TREC.

    ``{domain}`` in the path expands to one file per domain (round-two layout).
    A single file must use globally unique qids, either ``domain:topic`` or a
    bare topic that occurs in exactly one domain.  Returns {domain: (run,path)}.
    """
    text = str(pattern)
    if '{domain}' in text:
        loaded = {}
        for domain in domains:
            path = Path(text.replace('{domain}', domain))
            if not path.exists():
                continue
            raw = read_ranked(path)
            ranked = {}
            for qid, pairs in raw.items():
                head, topic = split_qid(qid, {domain})
                if head is not None and head != domain:
                    raise ValueError(f'{path}: qid {qid} belongs to {head}, not {domain}')
                if topic not in expected_by_domain[domain]:
                    raise ValueError(f'{path}: unexpected topic {topic}')
                ranked[topic] = pairs
            loaded[domain] = (ranked, path)
        return loaded
    path = Path(text)
    if not path.exists():
        return {}
    raw = read_ranked(path)
    owners = topic_owners(expected_by_domain)
    grouped = {domain: {} for domain in domains}
    for qid, pairs in raw.items():
        head, topic = split_qid(qid, set(domains))
        if head is None:
            candidates = owners.get(topic, set())
            if not candidates:
                raise ValueError(f'{path}: unexpected topic {topic}')
            if len(candidates) > 1:
                raise ValueError(f'{path}: topic {topic} is ambiguous across '
                                 f'{sorted(candidates)}; prefix qids with "domain:" '
                                 f'or pass a per-domain path containing {{domain}}')
            head = next(iter(candidates))
        elif head not in grouped:
            raise ValueError(f'{path}: unknown domain prefix {head}')
        grouped[head][topic] = pairs
    return {domain: (ranked, path) for domain, ranked in grouped.items() if ranked}


def validate_domain(ranked, expected_topics, corpus_ids, name):
    """Validate coverage, 100 unique documents and same-domain membership."""
    extra = set(ranked) - set(expected_topics)
    if extra:
        raise ValueError(f'{name}: unexpected topics {sorted(extra)[:5]}')
    for topic, pairs in ranked.items():
        if len(pairs) != 100:
            raise ValueError(f'{name}: {topic} has {len(pairs)} documents, expected 100')
        docs = [d for d, _ in pairs]
        if len(set(docs)) != 100:
            raise ValueError(f'{name}: {topic} contains duplicate documents')
        outside = [d for d in docs if d not in corpus_ids]
        if outside:
            raise ValueError(f'{name}: {topic} contains out-of-domain documents {outside[:3]}')


def evaluate_run(ranked, labels, rows, lengths, corpus_ids, name):
    perquery = {}
    zero = 0
    for row in rows:
        topic = row['topic']
        present = topic in ranked
        if present:
            ranked_topic = ranked[topic]
        else:
            ranked_topic = []
        value = binary_metrics(ranked_topic, labels.get(topic, {}))
        docs = [d for d, _ in ranked_topic]
        tokens = [lengths.get(d) for d in docs]
        value.update({
            'conversation': str(row['conversation']),
            'depth': int(row['depth']),
            'has_history': bool(row.get('history')),
            'prediction': present,
            'long_positive': (any(lengths.get(d, 0) > LENGTH_BUCKETS[2]
                                  for d, rel in labels.get(topic, {}).items() if rel > 0)
                              if lengths else None),
        })
        zero += value['zero']
        perquery[topic] = value
    return perquery, zero


def domain_aggregate(perquery):
    keys = ('ndcg', 'recall', 'mrr', 'hit1', 'zero')
    return {k: float(np.mean([v[k] for v in perquery.values()])) for k in keys}


def group_aggregate(perquery_by_domain):
    """Equal-domain macro over subgroup turns; domains without turns omitted."""
    groups = {}
    for group in GROUP_NAMES:
        by_domain = {}
        for domain, queries_ in perquery_by_domain.items():
            if group == 'BRIGHT6' and domain not in BRIGHT:
                continue
            if group == 'other5' and domain in BRIGHT:
                continue
            selected = [v for v in queries_.values() if
                        (group == 'first' and v['depth'] == 0) or
                        (group == 'followup' and v['depth'] > 0) or
                        (group in ('BRIGHT6', 'other5')) or
                        (group == 'long_positive' and v.get('long_positive') is True) or
                        (group == 'short_positive' and v.get('long_positive') is False)]
            if selected:
                by_domain[domain] = {
                    'count': len(selected),
                    'ndcg': float(np.mean([v['ndcg'] for v in selected])),
                    'recall': float(np.mean([v['recall'] for v in selected])),
                    'mrr': float(np.mean([v['mrr'] for v in selected])),
                    'hit1': float(np.mean([v['hit1'] for v in selected])),
                    'zero_turns': int(sum(v['zero'] for v in selected)),
                }
        groups[group] = {
            'available': bool(by_domain),
            'count': int(sum(v['count'] for v in by_domain.values())),
            'macro_ndcg': float(np.mean([v['ndcg'] for v in by_domain.values()])) if by_domain else None,
            'domains': by_domain,
        }
    return groups


def evaluate(args):
    root = Path(args.root)
    split = args.split
    fixture = json.loads(Path(args.fixture).read_text(encoding='utf-8')) if args.fixture else None
    ds = domains() if fixture is None else list(fixture['domains'])
    if split == 'dev' and args.fixture:
        pass
    lengths = load_lengths(root, fixture)

    labels_by_domain, rows_by_domain, corpus_by_domain = {}, {}, {}
    total_topics = total_positives = 0
    for domain in ds:
        rows = fixture_rows(fixture, domain) if fixture else official_rows(domain, split)
        labels = fixture_labels(fixture, domain, split) if fixture else official_labels(domain, split)
        rows_by_domain[domain] = rows
        labels_by_domain[domain] = labels
        corpus_by_domain[domain] = set(fixture['corpus'][domain]) if fixture else set(corpus(domain)[0])
        total_topics += len(rows)
        total_positives += sum(1 for v in labels.values() for rel in v.values() if rel > 0)

    expected_by_domain = {d: {r['topic'] for r in rows_by_domain[d]} for d in ds}

    variants = args.variants or discover_variants(root, split)
    if not variants:
        raise ValueError(f'no TREC runs found under {root}/runs/*/{split}/ and --variants empty')

    results, details = {}, {}
    for spec in variants:
        label, pattern = resolve_run(spec, root, split)
        record = {'label': label, 'path': str(pattern), 'split': split,
                  'schema': 'round3-metrics-v1'}
        details[label] = {}
        loaded = load_ranked(pattern, ds, expected_by_domain)
        if not loaded:
            missing = [f'{d}:{r["topic"]}' for d in ds for r in rows_by_domain[d]]
            record.update(status='not_run', complete=False, missing=missing, macro=None,
                          topics=0, zero_ndcg=None)
            results[label] = record
            continue
        per_domain = {}
        missing = []
        for domain in ds:
            ranked, path = loaded.get(domain, ({}, None))
            if path is None:
                missing.extend(f'{domain}:{t}' for t in sorted(expected_by_domain[domain]))
            else:
                missing.extend(f'{domain}:{t}' for t in sorted(expected_by_domain[domain] - set(ranked)))
                validate_domain(ranked, expected_by_domain[domain], corpus_by_domain[domain],
                                f'{label}/{domain}')
            perquery, zero = evaluate_run(ranked, labels_by_domain[domain],
                                          rows_by_domain[domain], lengths[domain],
                                          corpus_by_domain[domain], label)
            per_domain[domain] = domain_aggregate(perquery)
            per_domain[domain]['topics'] = len(perquery)
            per_domain[domain]['positives'] = int(sum(v['positives'] for v in perquery.values()))
            per_domain[domain]['zero_turns'] = zero
            details[label][domain] = perquery
        if '{domain}' in str(pattern):
            record['files'] = {d: str(p) for d, (_, p) in loaded.items()}
            record['sha256'] = {d: sha(p) for d, (_, p) in loaded.items()}
        else:
            single = next(iter(loaded.values()))[1]
            record['files'] = str(single)
            record['sha256'] = sha(single)
        macro = {k: float(np.mean([v[k] for v in per_domain.values()]))
                 for k in ('ndcg', 'recall', 'mrr', 'hit1', 'zero')}
        record.update(
            status='complete' if not missing else 'incomplete',
            complete=not missing, missing=missing,
            topics=int(sum(v['topics'] for v in per_domain.values())),
            positives=int(sum(v['positives'] for v in per_domain.values())),
            zero_ndcg=int(sum(v['zero_turns'] for v in per_domain.values())),
            macro=macro, domains=per_domain,
            groups=group_aggregate(details[label]),
        )
        results[label] = record

    payload = {
        'schema': 'round3-metrics-v1',
        'split': split,
        'qrels': 'qrels_train' if split == 'valid' else 'qrels_dev',
        'denominator': {'topics': total_topics, 'domains': len(ds), 'positives': total_positives,
                        'rule': 'all official questions; corpus-filtered complete qrels'},
        'length_source': 'fixture' if args.fixture else 'runs/method-sweep-20261202/encodings/diver',
        'runs': results,
    }
    dump(root / 'metrics' / f'{split}.json', payload)
    dump(root / 'metrics' / f'{split}_perquery.json', details)
    print(json.dumps({k: {'status': v['status'], 'macro': v['macro']}
                      for k, v in results.items()}, indent=2, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--split', choices=['valid', 'dev'], required=True)
    e.add_argument('--variants', nargs='+', default=None,
                   help='label=path, model/variant, bare name, or path with {domain}; '
                        'default discovers <root>/runs/*/<split>/*.trec')
    e.add_argument('--root', type=Path, default=REPO / 'runs/round3')
    e.add_argument('--fixture', help='synthetic local input for validation only')
    e.set_defaults(func=evaluate)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
