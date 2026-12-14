"""汇总真实计时、截断、回退、候选合集召回与种子/消融比较。

在线组合成本只相加已实际测量的逐query组件，标注为组件时间之和，
不能当作并发服务端到端墙钟。缺组件不推测、不用缓存读耗时填补。
"""

import sys
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import DEFAULT_ROOT, config, dump, sha
from evaluation.audit import BASELINES, METRICS, domain_data, average


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def describe(values):
    a = np.asarray(list(values), dtype=np.float64)
    if not len(a):
        return None
    assert np.isfinite(a).all() and (a >= 0).all()
    total = float(a.sum())
    return {'queries': len(a), 'mean_seconds': float(a.mean()), 'p50_seconds': float(np.quantile(a, .5)),
            'p95_seconds': float(np.quantile(a, .95)), 'sum_seconds': total,
            'queries_per_sum_component_second': len(a) / total if total else None}


def timing(root, domain, split, name):
    source_split = 'train' if split == 'valid' else split
    special = name in ('b1', 'matching_features')
    paths = [root / domain / split / f'{name}.timing.json',
             root / 'classical' / domain / f'{split}.{name}.timing.json',
             root / 'classical/timing' / f'{split}.{name}.{domain}.json',
             root / 'classical/timing' / f'{split}.{name}.json']
    if special:
        paths.append(root / 'classical/timing' / f'{source_split}.features.{domain}.json')
    if name == '07_rm3':
        settings = read(root / 'classical/rm3.frozen.json')
        if settings:
            from  common.base import fingerprint
            paths.append(root / 'classical/timing' / f"{split}.07_rm3.{domain}.{fingerprint(settings['settings'])[:8]}.json")
    for path in paths:
        value = read(path)
        if value is not None:
            perquery = value.get('seconds_by_query', {})
            if 'query_seconds' in value:
                key = 'candidate_seconds' if name == 'b1' and 'features.' in path.name else 'seconds'
                perquery = {r['topic']: r[key] for r in value['query_seconds'] if r.get('domain') == domain}
            return {'path': str(path), 'sha256': sha(path), 'seconds_by_query': perquery, 'metadata': value}
    return None


def generation(root, domain, split, name):
    path = root / domain / split / 'rewrites' / f'{name}.json'
    value = read(path)
    if value is None:
        return None
    rows = value.get('rows', {})
    key = 'seconds' if name == '08_quretec' else 'seconds_per_query_amortized'
    times = {q: r[key] for q, r in rows.items() if key in r}
    return {'path': str(path), 'sha256': sha(path), 'seconds_by_query': times,
            'metadata': {k: v for k, v in value.items() if k != 'rows'},
            'row_statistics': {q: {k: v for k, v in r.items() if k in
                ('fallback', 'keyword_fallback', 'semantic_fallback', 'valid_count', 'query_truncated',
                 'history_truncated', 'input_tokens', 'output_tokens', 'output_at_limit', 'batch_size',
                 'output_truncated', 'output_ended_with_eos',
                 'history_words', 'retained_history_words')} for q, r in rows.items()},
            'time_unit': 'per-query actual' if name == '08_quretec' else 'actual batch time divided by actual batch size'}


def components(method):
    if method in ('b0', 'b1', '04_w2v', '12_splade', '13_diver'):
        return [(method, 'timing')]
    if method == 'b2':
        return [('b2', 'timing')]
    if method.startswith(('01_nb', '02_lr', '03_mlp')):
        return [('matching_features', 'timing'), (method, 'timing')]
    if method.startswith('05_dan'):
        return [('b1', 'timing'), (method, 'timing')]
    if method == '07_rm3':
        return [('b1', 'timing'), (method, 'timing')]
    if method.startswith('06_bigru'):
        return [(method, 'timing')]
    if method in ('08_quretec', '09_minimal', '10_multiquery'):
        # M10 lexical timing includes each generated route+RRF; B1 route cost separate.
        return [(method, 'generation'), (method, 'timing')] + ([('b1', 'timing')] if method == '10_multiquery' else [])
    if method.startswith('11_dualview'):
        lexical, dense, gen = {'11_dualview': ('keywords', 'semantic', '11_dualview'),
                               '11_dualview_swapped': ('semantic', 'keywords', '11_dualview'),
                               '11_dualview_minimal': ('minimal', 'minimal', '09_minimal')}[method]
        return [(gen, 'generation'), ('11_lexical_' + lexical, 'timing'), ('11_dense_' + dense, 'timing'), (method, 'timing')]
    if method == '14_hybrid':
        return [('b1', 'timing'), ('13_diver', 'timing'), ('14_hybrid', 'timing')]
    if method == '15_qwenrerank':
        return components('14_hybrid') + [('15_qwenrerank', 'timing')]
    return [(method, 'timing')]


def flatten_stats(value, counts):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, bool) and ('truncated' in key or 'fallback' in key or key == 'output_at_limit'):
                counts[key]['positive'] += int(item)
                counts[key]['count'] += 1
            elif key in ('peak_allocated_bytes', 'peak_reserved_bytes', 'gpu_peak_bytes') and isinstance(item, (int, float)):
                counts[key]['max'] = max(counts[key].get('max', 0), item)
            elif isinstance(item, (dict, list)):
                flatten_stats(item, counts)
    elif isinstance(value, list):
        for item in value:
            flatten_stats(item, counts)


def summarize_online(args, methods):
    report = {}
    for method in methods:
        domains = {}
        global_times = []
        global_counts = defaultdict(lambda: defaultdict(int))
        for domain in args.domains:
            _, rows, _, _ = domain_data(domain, args.split)
            topics = {r['topic'] for r in rows}
            records, missing, combined = [], [], {q: 0. for q in topics}
            for name, kind in components(method):
                item = (generation if kind == 'generation' else timing)(args.root, domain, args.split, name)
                if item is None:
                    missing.append({'component': name, 'kind': kind, 'reason': 'no actual timing artifact'})
                    continue
                records.append(item)
                item['seconds_by_query'] = {q: t for q, t in item['seconds_by_query'].items() if q in topics}
                if set(item['seconds_by_query']) != topics:
                    missing.append({'component': name, 'kind': kind, 'reason': 'perquery timing incomplete',
                                    'recorded': len(item['seconds_by_query']), 'expected': len(topics)})
                    continue
                for q in topics:
                    combined[q] += item['seconds_by_query'][q]
                flatten_stats(item, global_counts)
            # A zero W2V query falls back to original BM25. Its cached lookup
            # time cannot stand in for the original measured BM25 computation.
            if method == '04_w2v' and records:
                fallback_topics = {r['topic'] for item in records for r in item['metadata'].get('query_seconds', [])
                                   if r.get('domain') == domain and r.get('fallback') and r['topic'] in topics}
                if fallback_topics:
                    baseline_cost = timing(args.root, domain, args.split, 'b1')
                    if baseline_cost is None or not fallback_topics <= set(baseline_cost['seconds_by_query']):
                        missing.append({'component': 'b1 zero-vector fallback', 'reason': 'no original BM25 timing'})
                    else:
                        records.append({**baseline_cost, 'applied_only_to_fallback_topics': sorted(fallback_topics)})
                        for q in fallback_topics:
                            combined[q] += baseline_cost['seconds_by_query'][q]
            domains[domain] = {'components': records, 'missing': missing,
                               'complete_online_cost': not missing,
                               'online': describe(combined.values()) if not missing else None}
            if not missing:
                global_times.extend(combined.values())
        report[method] = {'domains': domains, 'all_domains_complete': all(v['complete_online_cost'] for v in domains.values()),
                          'online': describe(global_times) if all(v['complete_online_cost'] for v in domains.values()) else None,
                          'observed_component_stats': dict(global_counts),
                          'interpretation': 'sum of independently measured constituent service times; excludes model/index load and cache file reads'}
    return report


def one_time(args):
    paths = set((args.root / 'status').glob('*.json'))
    paths.update((args.root / 'jobs').glob('*.json'))
    paths.update((args.root / 'classical').rglob('*.history.json'))
    paths.update((args.root / 'classical').rglob('*.done.json'))
    paths.update(args.root.glob('*/encodings/*/complete.json'))
    result = []
    for path in sorted(paths):
        value = read(path)
        if value is None:
            continue
        result.append({'path': str(path), 'sha256': sha(path), 'metadata': value})
    return result


def union_coverage(args):
    result = {}
    for domain in args.domains:
        _, _, gold, _ = domain_data(domain, args.split)
        for path in (args.root / domain / args.split).glob('*.sources.json'):
            sources = read(path)
            method = path.name.removesuffix('.sources.json')
            if not isinstance(sources, dict):
                continue
            if 'candidate_union' in sources:
                union = sources['candidate_union']
            elif method == '10_multiquery':
                union = {q:sorted({d for d,_ in value['baseline']} |
                                  {d for route in value['rewrites'] for d,_ in route})
                         for q,value in sources.items()}
            else:
                continue
            assert set(union) == set(gold), (path, '候选合集话题不完整')
            values = {}
            for q, docs in union.items():
                positive = {d for d, rel in gold[q].items() if rel > 0}
                values[q] = len(set(docs) & positive) / len(positive) if positive else 0.
            result.setdefault(method, {})[domain] = {'candidate_union_recall': float(np.mean(list(values.values()))),
                  'perquery': values, 'path': str(path), 'mean_union_size': float(np.mean([len(v) for v in union.values()]))}
    return {m: {'domains': d, 'macro_union_recall': float(np.mean([v['candidate_union_recall'] for v in d.values()])) if set(d) == set(args.domains) else None,
                'label': 'candidate union coverage, NOT final Recall@100'} for m, d in result.items()}


def seed_and_ablations(args):
    perquery = {}
    for label in (args.split, args.split + '_ablations'):
        incoming = read(args.root / f'metrics/{label}_perquery.json') or {}
        for name, domains in incoming.items():
            perquery.setdefault(name, {}).update(domains)
    seeds = {}
    for main in ('03_mlp', '05_dan', '06_bigru'):
        names = [main, main + '_s43', main + '_s44']
        values = {}
        for name in names:
            domains = perquery.get(name, {})
            if set(domains) == set(args.domains):
                values[name] = {m: float(np.mean([average(q)[m] for q in domains.values()])) for m in METRICS}
        seeds[main] = {'seeds': values, 'complete_all_three': len(values) == 3,
                       'mean': {m: float(np.mean([v[m] for v in values.values()])) for m in METRICS} if len(values) == 3 else None,
                       'population_std': {m: float(np.std([v[m] for v in values.values()])) for m in METRICS} if len(values) == 3 else None}
    comparisons = [('b1', 'b0'), ('06_bigru', '06_bigru_no_current'), ('06_bigru', '06_bigru_rule'),
                   ('06_bigru', '06_bigru_no_current_matched'),
                   ('07_rm3', '07_rm3_no_feedback'), ('07_rm3_no_feedback', 'b1'),
                   ('05_dan', '05_dan_no_interaction'), ('11_dualview', '11_dualview_swapped'),
                   ('05_dan', '05_dan_no_interaction_matched'),
                   ('11_dualview', '11_dualview_minimal'), ('13_diver', 'b1'), ('14_hybrid', '13_diver'), ('15_qwenrerank', '14_hybrid')]
    deltas = {}
    for a, b in comparisons:
        if set(perquery.get(a, {})) != set(args.domains) or set(perquery.get(b, {})) != set(args.domains):
            deltas[a + '-minus-' + b] = {'complete': False}
            continue
        domains = {}
        for d in args.domains:
            assert set(perquery[a][d]) == set(perquery[b][d])
            domains[d] = {m: float(np.mean([perquery[a][d][q][m] - perquery[b][d][q][m] for q in perquery[a][d]])) for m in METRICS}
        deltas[a + '-minus-' + b] = {'complete': True, 'domains': domains,
                                    'macro_delta': {m: float(np.mean([v[m] for v in domains.values()])) for m in METRICS}}
    return {'stability': seeds, 'paired_ablations': deltas}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--split', choices=('valid', 'dev'), default='dev')
    p.add_argument('--domains', nargs='+', default=config()['domains'])
    p.add_argument('--methods', nargs='+')
    args = p.parse_args()
    metrics = read(args.root / f'metrics/{args.split}.json') or {}
    extras = read(args.root / f'metrics/{args.split}_ablations.json') or {}
    metrics['expected_methods'] = list(dict.fromkeys(metrics.get('expected_methods', []) + extras.get('expected_methods', [])))
    methods = args.methods or [*BASELINES, *config()['methods'], *[m for m in metrics.get('expected_methods', []) if m not in BASELINES and m not in config()['methods']]]
    output = {'split': args.split, 'online': summarize_online(args, methods), 'one_time': one_time(args),
              'candidate_union': union_coverage(args), **seed_and_ablations(args),
              'limits': ['Missing latency stays null; no cached file-read timing substituted.',
                         'Component sums are measured serial-service estimates, not observed concurrent end-to-end latency.',
                         'Generation batch costs are explicitly amortized; do not call them single-request latency.']}
    folder = args.root / 'reports'
    dump(folder / f'{args.split}_costs.json', output)
    rows = ['| 方法 | 全域组件完整 | 均值秒 | P50秒 | P95秒 | query/组件秒 |', '| --- | --- | --- | --- | --- | --- |']
    for m, r in output['online'].items():
        value = r['online'] or {}
        rows.append('| ' + ' | '.join([m, str(r['all_domains_complete']), *[f'{value[k]:.6f}' if value.get(k) is not None else '未记录' for k in ('mean_seconds','p50_seconds','p95_seconds','queries_per_sum_component_second')]]) + ' |')
    (folder / f'{args.split}_costs.md').write_text('# 实测组件成本\n\n' + '\n'.join(rows) + '\n\n' + '\n'.join(output['limits']) + '\n')
    print(folder / f'{args.split}_costs.json')


if __name__ == '__main__':
    main()
