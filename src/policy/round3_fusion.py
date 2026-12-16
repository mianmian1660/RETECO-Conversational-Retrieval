"""Round-three fusion and ranking (contract section 5).

Pure ranking core plus a thin CLI.  ``rank_candidates`` reads only evidence,
model scores and the frozen fit prior; it performs no I/O so it can be tested
directly.

Variants
--------
L   1/rL^2                 model order only
LD  1/(rL*rD)              model order plus N01 rank
LO  O/rL^2                length/domain prior on the model order
LDO O/(rL*rD)             prior plus N01 rank
D   1/rD^2                 N01 order only (no model)
DO  O/rD^2                prior reweighting of N01 (no model)
raw min-max(DIVER) + min-max(model), 1:1, constants map to 0

Within the first 30 the variant score orders candidates descending; ties are
broken by a domain-level seed-42 document permutation that never touches labels.
The N01 tail 31-100 keeps its original order.  Every topic emits 100 unique
parent documents, so the top-100 set (and Recall@100) is unchanged.

Usage:
    python src/policy/round3_fusion.py --root T --model qwen3.5-4b --split valid
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.base import dump, filtered_judgments, fingerprint, queries, write_run

VARIANTS = ('L', 'LD', 'LO', 'LDO', 'D', 'DO', 'raw')
MODEL_VARIANTS = frozenset(('L', 'LD', 'LO', 'LDO', 'raw'))
CELLS = ('<=128', '129-256', '257-512', '>512')
FULL_TOKEN_KEYS = ('tokens', 'untruncated_tokens', 'doc_tokens',
                   'full_tokens', 'token_count')


def length_cell(tokens):
    tokens = int(tokens)
    if tokens <= 128:
        return '<=128'
    if tokens <= 256:
        return '129-256'
    if tokens <= 512:
        return '257-512'
    return '>512'


def minmax(values):
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _doc_tokens(candidate):
    for key in FULL_TOKEN_KEYS:
        if key in candidate:
            return int(candidate[key])
    if 'first_tokens' in candidate:
        # The caller must only rely on this when it is known to be untruncated.
        return int(candidate['first_tokens'])
    raise KeyError(f"candidate {candidate.get('doc_id')} has no token count")


def _prior_cell(prior, domain, cell):
    group = None
    for name, members in prior['groups'].items():
        if domain in members:
            group = name
            break
    if group is None:
        raise KeyError(f'domain {domain!r} not covered by prior groups')
    return prior['cells'][group][cell]['O']


def _tie_key(tiebreak):
    if tiebreak is None:
        return lambda doc: doc
    return lambda doc: (tiebreak.get(doc, math.inf), doc)


def rank_candidates(scores, evidence, prior, variant, tiebreak=None,
                    diver_key='first_score'):
    """Rank one domain's topics.

    scores:   {topic: {doc_id: model_score}} or None for D/DO.
    evidence: contract evidence object (needs ``domain`` and ``topics``).
    prior:    parsed prior.json.
    variant:  one of VARIANTS.
    tiebreak: {doc_id: int} domain-level seed-42 permutation; doc_id fallback.
    diver_key: DIVER numeric field used by raw (first_score, or best_score).

    Returns {topic: [(doc_id, variant_score), ...]} with exactly 100 pairs.
    """
    if variant not in VARIANTS:
        raise ValueError(f'unknown variant {variant!r}')
    domain = evidence['domain']
    key = _tie_key(tiebreak)
    result = {}
    for topic, payload in evidence['topics'].items():
        candidates = payload['candidates']
        if len(candidates) != 30:
            raise ValueError(f'{domain}/{topic}: expected 30 candidates, got {len(candidates)}')
        docs = [c['doc_id'] for c in candidates]
        if len(set(docs)) != 30:
            raise ValueError(f'{domain}/{topic}: duplicate candidate doc ids')
        ranks_d = {c['doc_id']: int(c['n01_rank']) for c in candidates}
        if sorted(ranks_d.values()) != list(range(1, 31)):
            raise ValueError(f'{domain}/{topic}: n01_rank is not a permutation of 1..30')

        model_scores = None
        ranks_l = None
        if variant in MODEL_VARIANTS:
            if scores is None or topic not in scores:
                raise KeyError(f'{domain}/{topic}: missing model scores for {variant}')
            model_scores = scores[topic]
            missing = [doc for doc in docs if doc not in model_scores]
            if missing:
                raise KeyError(f'{domain}/{topic}: model score missing for {missing[:3]}')
            order = sorted(docs, key=lambda doc: (-float(model_scores[doc]), key(doc)))
            ranks_l = {doc: rank for rank, doc in enumerate(order, 1)}

        if variant == 'raw':
            # 同一轮只能使用同一种 DIVER 证据分；best 协议缺 best_score 时
            # 不得回退 first_score 混入同一列。
            values_diver = [c.get(diver_key) for c in candidates]
            if all(v is None for v in values_diver):
                diver = [0.0] * len(candidates)
            elif any(v is None for v in values_diver):
                raise KeyError(
                    f'{domain}/{topic}: {diver_key} present for only some candidates')
            else:
                diver = minmax([float(v) for v in values_diver])
            model = minmax([float(model_scores[doc]) for doc in docs])
            values = [a + b for a, b in zip(diver, model)]
        else:
            values = []
            for c in candidates:
                doc = c['doc_id']
                cell = length_cell(_doc_tokens(c))
                prior_o = _prior_cell(prior, domain, cell)
                d = ranks_d[doc]
                if variant == 'L':
                    value = 1.0 / ranks_l[doc] ** 2
                elif variant == 'LD':
                    value = 1.0 / (ranks_l[doc] * d)
                elif variant == 'LO':
                    value = prior_o / ranks_l[doc] ** 2
                elif variant == 'LDO':
                    value = prior_o / (ranks_l[doc] * d)
                elif variant == 'D':
                    value = 1.0 / d ** 2
                elif variant == 'DO':
                    value = prior_o / d ** 2
                else:  # pragma: no cover - VARIANTS is checked above
                    raise AssertionError(variant)
                values.append(value)

        scored = {c['doc_id']: float(v) for c, v in zip(candidates, values)}
        front = sorted(docs, key=lambda doc: (-scored[doc], key(doc)))

        tail = [str(doc) for doc, _ in payload['tail']]
        if len(tail) != 70 or len(set(tail)) != 70:
            raise ValueError(f'{domain}/{topic}: tail must hold 70 unique doc ids')
        ordered = front + tail
        if len(set(ordered)) != 100:
            raise ValueError(f'{domain}/{topic}: duplicate docs across front and tail')
        if set(front) != set(docs):
            raise AssertionError(f'{domain}/{topic}: first-30 set changed')
        result[topic] = [(doc, scored.get(doc, 0.0)) for doc in ordered]
        if len(result[topic]) != 100:
            raise AssertionError(f'{domain}/{topic}: run length is not 100')
    return result


# --------------------------------------------------------------------------- I/O

def load_prior(path):
    prior = json.loads(Path(path).read_text(encoding='utf-8'))
    if prior.get('schema') != 'round3-prior-v1':
        raise ValueError(f'{path}: unexpected prior schema {prior.get("schema")!r}')
    return prior


def domain_tiebreak(evidence):
    """Domain-level seed-42 permutation of the documents this split exposes.

    The permutation is built from sorted doc ids only, so it is independent of
    labels, retrieval scores and the model under test.
    """
    docs = set()
    for payload in evidence['topics'].values():
        docs.update(c['doc_id'] for c in payload['candidates'])
        docs.update(str(doc) for doc, _ in payload['tail'])
    docs = sorted(docs)
    order = np.arange(len(docs))
    np.random.default_rng(42).shuffle(order)
    return {doc: int(position) for doc, position in zip(docs, order)}


def attach_tokens(evidence, sweep_root, index_root):
    """Attach untruncated DIVER token counts to every candidate in place.

    Priority: an explicit full-count field on the candidate, then the read-only
    sweep encodings (``ids.json`` in S aligned with ``complete.json`` in R),
    then a ``first_tokens`` value that is demonstrably untruncated.
    """
    need = [c for payload in evidence['topics'].values()
            for c in payload['candidates']
            if not any(k in c for k in FULL_TOKEN_KEYS)]
    if not need:
        return evidence
    domain = evidence['domain']
    counts = None
    ids = Path(sweep_root) / domain / 'encodings/diver/ids.json'
    complete = Path(index_root) / 'indexes' / domain / 'complete.json'
    if complete.exists() and ids.exists():
        doc_ids = json.loads(ids.read_text(encoding='utf-8'))
        values = json.loads(complete.read_text(encoding='utf-8'))['token_counts']
        if len(doc_ids) != len(values):
            raise AssertionError(f'{domain}: ids/token_counts length mismatch')
        counts = dict(zip(doc_ids, values))
    for candidate in need:
        doc = candidate['doc_id']
        if counts is not None and doc in counts:
            candidate['tokens'] = int(counts[doc])
        elif 'first_tokens' in candidate:
            tokens = int(candidate['first_tokens'])
            if tokens == 512:
                raise ValueError(
                    f'{domain}/{doc}: first_tokens==512 is ambiguous without '
                    'an untruncated token count; provide the sweep index')
            candidate['tokens'] = tokens
        else:
            raise KeyError(f'{domain}/{doc}: no untruncated token count available')
    return evidence


def load_scores(root, model, protocol, domain, split, template='native'):
    suffix = '' if template == 'native' else f'.{template}'
    path = Path(root) / model / protocol / domain / f'{split}{suffix}.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    schema = payload.get('schema')
    topics = {}
    failed = []
    if schema == 'round3-lw-v1':
        # LW returns a joint permutation, not probabilities. Use its rank as
        # a strictly decreasing score; raw fusion is skipped for LW.
        for topic, record in payload['topics'].items():
            ranking = record.get('final_ranking') or []
            if len(ranking) != 30 or len(set(ranking)) != 30:
                failed.append(topic)
                continue
            topics[topic] = {doc: float(len(ranking) - index)
                             for index, doc in enumerate(ranking)}
        if failed:
            raise ValueError(f'{path}: invalid LW rankings on {failed[:3]}')
        return topics
    if schema != 'round3-scores-v1':
        raise ValueError(f'{path}: unexpected score schema {schema!r}')
    for topic, record in payload['topics'].items():
        if not record.get('parse_ok', True):
            failed.append(topic)
            continue
        topics[topic] = {doc: float(value) for doc, value in record['scores'].items()}
    if failed:
        raise ValueError(f'{path}: parse failures on {len(failed)} topics {failed[:3]}')
    return topics


def metrics(pairs, labels):
    positive = {doc: rel for doc, rel in labels.items() if rel > 0}
    ideal = sorted(positive.values(), reverse=True)[:10]
    denom = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    dcg = sum(positive.get(doc, 0) / math.log2(i + 2)
              for i, (doc, _) in enumerate(pairs[:10]))
    found = [i + 1 for i, (doc, _) in enumerate(pairs) if doc in positive]
    return {'ndcg': dcg / denom if denom else 0.0,
            'recall': len(found) / len(positive) if positive else 0.0,
            'mrr': 1.0 / found[0] if found else 0.0}


def evaluate(per_domain_run, domains, split):
    # valid and fit both draw labels from the official train qrels.
    label_split = 'train' if split in ('fit', 'valid') else split
    by_domain = {}
    for domain in domains:
        run = per_domain_run[domain]
        rows = queries(domain, label_split)
        if split in ('fit', 'valid'):
            from common.base import partition
            key = 'train' if split == 'fit' else 'valid'
            split_ids = set(partition(rows, 42, 0.2)[key])
            rows = [r for r in rows if r['topic'] in split_ids]
        missing = {r['topic'] for r in rows} - set(run)
        if missing:
            raise AssertionError(f'{domain}: run misses {len(missing)} topics')
        topics = {r['topic'] for r in rows if r['topic'] in run}
        labels = filtered_judgments(
            domain, 'valid' if split in ('fit', 'valid') else split, topics)
        if not labels:
            raise ValueError(f'{domain}: no judged topics for evaluation')
        per_query = {}
        for topic in labels:
            per_query[topic] = metrics(run[topic], labels[topic])
        by_domain[domain] = {name: float(np.mean([v[name] for v in per_query.values()]))
                             for name in ('ndcg', 'recall', 'mrr')}
    macro = {name: float(np.mean([v[name] for v in by_domain.values()]))
             for name in ('ndcg', 'recall', 'mrr')}
    return by_domain, macro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', required=True, help='round-three model key')
    parser.add_argument('--split', default='valid')
    parser.add_argument('--protocol', default='first',
                        help='score protocol, e.g. first / best / top100')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--prior', type=Path, default=None,
                        help='default: T/manifests/prior.json')
    parser.add_argument('--evidence-root', type=Path, default=None,
                        help='default: T/evidence')
    parser.add_argument('--scores-root', type=Path, default=None,
                        help='default: T/scores')
    parser.add_argument('--old-root', type=Path,
                        default=Path('runs/method-sweep-20261202'),
                        help='read-only sweep root holding DIVER ids.json')
    parser.add_argument('--index-root', type=Path,
                        default=Path('runs/round2-five-20261202'),
                        help='read-only round-two root holding indexes/complete.json')
    parser.add_argument('--output-root', type=Path, default=None,
                        help='default: T/runs')
    parser.add_argument('--label', default=None,
                        help='output model directory name; default: --model')
    parser.add_argument('--template', choices=['native', 'author'], default='native',
                        help='score template suffix for PW models')
    parser.add_argument('--evaluate', action='store_true',
                        help='also report macro nDCG@10 / Recall@100 / MRR')
    args = parser.parse_args()

    root = Path(args.root)
    prior = load_prior(args.prior or root / 'manifests/prior.json')
    domains = args.domains or prior['groups']['bright'] + prior['groups']['other']
    evidence_root = args.evidence_root or root / 'evidence'
    scores_root = args.scores_root or root / 'scores'
    output_root = args.output_root or root / 'runs'
    label = args.label or args.model
    variants = list(dict.fromkeys(args.variants))
    for variant in variants:
        if variant not in VARIANTS:
            parser.error(f'unknown variant {variant!r}')
    if 'raw' in variants and 'lw' in args.model:
        print('skip raw: LW returns joint ranks only; no probabilities are invented',
              file=sys.stderr)
        variants.remove('raw')
    if not variants:
        parser.error('no variants left to run')
    diver_key = 'best_score' if args.protocol in ('best', 'top100') else 'first_score'

    runs = {variant: {} for variant in variants}
    expected = {}
    for domain in domains:
        evidence_path = evidence_root / domain / f'{args.split}.json'
        evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        if evidence.get('schema') != 'round3-evidence-v1':
            raise ValueError(f'{evidence_path}: unexpected evidence schema')
        if evidence.get('domain') != domain:
            raise ValueError(f'{evidence_path}: domain mismatch')
        attach_tokens(evidence, args.old_root, args.index_root)
        if 'raw' in variants:
            has_diver = any(c.get(diver_key) is not None
                            for payload in evidence['topics'].values()
                            for c in payload['candidates'])
            if not has_diver:
                raise ValueError(
                    f'{evidence_path}: raw variant needs numeric DIVER scores '
                    '(first_score); rerun evidence with scoring enabled')
        tiebreak = domain_tiebreak(evidence)
        scores = {}
        if any(v in MODEL_VARIANTS for v in variants):
            scores = load_scores(scores_root, args.model, args.protocol, domain, args.split,
                                 args.template)
        expected[domain] = len(evidence['topics'])
        for variant in variants:
            ranked = rank_candidates(scores if variant in MODEL_VARIANTS else None,
                                     evidence, prior, variant, tiebreak=tiebreak,
                                     diver_key=diver_key)
            if len(ranked) != expected[domain]:
                raise AssertionError(f'{variant}/{domain}: topic count changed')
            runs[variant][domain] = ranked

    for variant in variants:
        by_domain = runs[variant]
        # Topic ids are only unique inside a domain (e.g. "35_turn_1" repeats),
        # so a single flat TREC would be ambiguous.  Always write per domain;
        # also write the aggregate only when the qids happen to be disjoint.
        for domain, ranked in by_domain.items():
            out = output_root / label / args.split / domain / f'{variant}.trec'
            write_run(out, ranked)
        flat = {}
        for ranked in by_domain.values():
            flat.update(ranked)
        unique = sum(len(ranked) for ranked in by_domain.values()) == len(flat)
        if unique:
            out = output_root / label / args.split / f'{variant}.trec'
            write_run(out, flat)
        topics = sum(len(ranked) for ranked in by_domain.values())
        print(f'{variant}\ttopics={topics}\tper_domain={len(by_domain)}\t'
              f'aggregate={"yes" if unique else "no (qid collision)"}\t'
              f'fingerprint={fingerprint([(d, q, [x for x, _ in v]) for d, r in sorted(by_domain.items()) for q, v in sorted(r.items())])}')
        if args.evaluate:
            domain_metrics, macro = evaluate(by_domain, domains, args.split)
            report = {'macro': macro,
                      'domains': {d: v['ndcg'] for d, v in domain_metrics.items()}}
            out = output_root / label / args.split / f'{variant}.metrics.json'
            dump(out, report)
            print(json.dumps({'variant': variant, **report}, indent=2))


if __name__ == '__main__':
    main()
