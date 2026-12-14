"""仅汇总已有推理产物：OOV、截断、选词/解析回退与分数塌缩诊断。
不加载模型、不推理、不读取qrels；缺少记录写null，不能将同分或未选词称为运行失败。
"""

import sys
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import DEFAULT_ROOT, config, dump, sha


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def distribution(values):
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {'count': len(values), 'mean': float(a.mean()), 'p50': float(np.quantile(a, .5)),
            'p95': float(np.quantile(a, .95)), 'sum': float(a.sum())}


def rates(rows, keys):
    result = {}
    for key in keys:
        observed = [r[key] for r in rows.values() if key in r]
        result[key] = {'count': sum(bool(v) for v in observed), 'denominator': len(observed),
                       'rate': sum(bool(v) for v in observed) / len(observed)} if observed else None
    return result


def source(path, value):
    return {'path': str(path), 'sha256': sha(path), 'statistics': value} if path.exists() else None


def selection(rows, input_rows, key):
    values = [len(r[key]) for r in rows.values() if key in r]
    no_history = {q for q, r in input_rows.items() if not r.get('history', '').strip()}
    unselected = {q for q, r in rows.items() if key in r and not r[key]}
    known = set(rows) & set(input_rows)
    return {'queries': len(rows), 'selected_word_counts': distribution(values),
            'no_selection': len(unselected), 'no_selection_rate': len(unselected) / len(rows) if rows else None,
            'input_history_available_for_queries': len(known),
            'no_history_queries': len(no_history & set(rows)) if input_rows else None,
            'no_history_no_selection': len(no_history & unselected) if input_rows else None,
            'has_history_no_selection': len((known - no_history) & unselected) if input_rows else None,
            'interpretation': 'no_selection means retain original current query, not parse failure or runtime failure'}


def input_rows(root, domain, split):
    path = root / 'classical' / domain / f'{"train" if split == "valid" else split}.rows.json'
    rows = read(path)
    if rows is None:
        return {}
    if split == 'valid':
        part = read(root / 'classical' / domain / 'partition.json')
        if part:
            topics = set(part['valid'])
            rows = [r for r in rows if r['topic'] in topics]
    return {r['topic']: r for r in rows}


def diagnostics(args):
    result = {'split': args.split, 'domains': {}, 'notes': [
        'All values aggregate existing artifacts; missing records remain null.',
        'Word budgets use project regex tokens; pretrained encoder budgets use subword tokens.',
        'No-selection is distinct from generation parse failure; tied scores are diagnostics, not runtime failure.',
        'For valid classical preparation truncation refers to all official train rows unless explicitly marked otherwise.']}
    for domain in args.domains:
        root = args.root / 'classical' / domain
        rows = input_rows(args.root, domain, args.split)
        entry = {'w2v': {}, 'classical_truncation': None, 'history_selection': {},
                 'quretec': None, 'generation': {}, 'indexes': {}, 'scores': {}}
        for label, path in [('query', root / f'w2v.{args.split}.stats.json'),
                            ('documents', root / 'w2v.documents.stats.json')]:
            entry['w2v'][label] = source(path, read(path))
        donepath = root / f'{"train" if args.split == "valid" else args.split}.done.json'
        done = read(donepath)
        if done:
            entry['classical_truncation'] = source(donepath, {'counts': done.get('truncation'),
                'queries': done.get('queries'), 'scope': 'all official train' if args.split == 'valid' else 'all official dev',
                'budgets_regex_words': {'document': 256, 'query': 96, 'history': 384}})
        methods = ('06_bigru', '06_bigru_s43', '06_bigru_s44', '06_bigru_no_current', '06_bigru_no_current_matched')
        for method in methods:
            path = root / f'{args.split}.{method}.rewrites.json'
            values = read(path)
            if values is None and args.split == 'valid' and method in ('06_bigru', '06_bigru_no_current'):
                frozen = read(args.root / 'classical/frozen.json') or {}
                settings = frozen.get('methods', {}).get(method)
                if settings:
                    variant = 'main' if method == '06_bigru' else '_no_current'
                    path = root / 'bigru_validation' / f"{variant}.e{settings['epochs']}.t{settings['threshold']}.json"
                    values = read(path)
            entry['history_selection'][method] = source(path, selection(values, rows, 'selected')) if values is not None else None
        rewrite_root = args.root / domain / args.split / 'rewrites'
        path = rewrite_root / '08_quretec.json'
        payload = read(path)
        if payload:
            values = payload.get('rows', {})
            stats = selection(values, rows, 'selected_words')
            if not rows and values and all('history_words' in r for r in values.values()):
                no_history = {q for q, r in values.items() if r['history_words'] == 0}
                unselected = {q for q, r in values.items() if not r.get('selected_words')}
                stats.update(no_history_queries=len(no_history), no_history_no_selection=len(no_history & unselected),
                             has_history_no_selection=len(unselected - no_history),
                             history_presence_source='recorded history_words in QuReTeC output')
            loading = payload.get('loading_info')
            stats.update(classifier_head_missing_keys=[k for k in loading.get('missing_keys', []) if 'classifier' in k] if loading is not None else None,
                         mismatched_keys=loading.get('mismatched_keys') if loading is not None else None,
                         complete=payload.get('complete'), loading_info=loading,
                         truncation=rates(values, ('query_truncated', 'history_truncated')),
                         labels=dict(Counter(str(w['label']) for r in values.values() for w in r.get('word_labels', []))))
            entry['quretec'] = source(path, stats)
        for method in ('09_minimal', '10_multiquery', '11_dualview'):
            path = rewrite_root / f'{method}.json'
            payload = read(path)
            if payload is None:
                entry['generation'][method] = None
                continue
            values = payload.get('rows', {})
            stats = {'complete': payload.get('complete'), 'queries': len(values),
                     'rates': rates(values, ('fallback', 'keyword_fallback', 'semantic_fallback',
                                             'query_truncated', 'history_truncated', 'output_truncated', 'output_ended_with_eos')),
                     'valid_query_count_distribution': dict(Counter(str(r['valid_count']) for r in values.values() if 'valid_count' in r)) or None,
                     'input_tokens': distribution([r['input_tokens'] for r in values.values() if 'input_tokens' in r]),
                     'output_tokens': distribution([r['output_tokens'] for r in values.values() if 'output_tokens' in r]),
                     'interpretation': 'fallback here is invalid/absent parsed generation field; M11 records each view separately'}
            entry['generation'][method] = source(path, stats)
        for encoder in ('diver', 'splade'):
            path = args.root / domain / 'encodings' / encoder / 'complete.json'
            value = read(path)
            stats = None
            if value:
                records = value.get('shards', [])
                counts = [r.get('truncated') for r in records]
                n = value.get('count')
                truncated = sum(counts) if counts and all(v is not None for v in counts) else None
                stats = {'documents': n, 'truncated': truncated,
                         'truncation_rate': truncated / n if truncated is not None and n else None,
                         'document_budget_subwords': config()['encoding']['document_tokens' if encoder == 'diver' else 'splade_tokens'],
                         'shards': len(records)}
            entry['indexes'][encoder] = source(path, stats)
        for method in ('b0', 'b1', 'b2', *config()['methods']):
            path = args.root / domain / args.split / f'{method}.scores.json'
            value = read(path)
            if value is None:
                entry['scores'][method] = None
                continue
            finite, nonfinite, ties, any_ties, stds = 0, 0, 0, 0, []
            for pairs in value.values():
                scores = [float(s) for _, s in pairs]
                valid = [s for s in scores if math.isfinite(s)]
                finite += len(valid)
                nonfinite += len(scores) - len(valid)
                if len(valid) != len(scores) or not valid:
                    continue
                ties += int(len(set(valid)) == 1)
                any_ties += int(len(set(valid)) < len(valid))
                stds.append(float(np.std(valid)))
            entry['scores'][method] = source(path, {'queries': len(value), 'finite_scores': finite,
                'nonfinite_scores': nonfinite, 'all_scores_tied_queries': ties,
                'all_scores_tied_query_fraction': ties / len(value) if value else None,
                'any_ties_queries': any_ties, 'any_ties_query_fraction': any_ties / len(value) if value else None, 'within_query_score_std': distribution(stds),
                'interpretation': 'raw model scores; constant scores can yield deterministic valid runs but signal ranking collapse'})
        result['domains'][domain] = entry
    result['index_totals'] = {}
    for encoder in ('diver', 'splade'):
        observed = [e['indexes'][encoder]['statistics'] for e in result['domains'].values() if e['indexes'][encoder]]
        complete = len(observed) == len(args.domains) and set(args.domains) == set(config()['domains'])
        result['index_totals'][encoder] = {'all_11_domains_present': complete,
            'documents': sum(r['documents'] for r in observed) if complete else None,
            'truncated': sum(r['truncated'] for r in observed) if complete and all(r['truncated'] is not None for r in observed) else None}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--split', choices=('valid', 'dev'), default='dev')
    p.add_argument('--domains', nargs='+', default=config()['domains'])
    args = p.parse_args()
    result = diagnostics(args)
    folder = args.root / 'reports'
    dump(folder / f'{args.split}_diagnostics.json', result)
    lines = [f'# {args.split} 实际产物诊断', '', *result['notes'], '',
             '| 域 | QuReTeC未选词 | M09解析回退 | M10解析回退 | M11视图回退 |', '| --- | --- | --- | --- | --- |']
    for domain, e in result['domains'].items():
        q = e['quretec']['statistics']['no_selection'] if e['quretec'] else None
        gens = [e['generation'][m]['statistics']['rates']['fallback'] if e['generation'][m] else None
                for m in ('09_minimal', '10_multiquery', '11_dualview')]
        lines.append('| ' + ' | '.join([domain, str(q) if q is not None else '未记录',
            *[f"{v['count']}/{v['denominator']}" if v else '未记录' for v in gens]]) + ' |')
    lines += ['', '完整的OOV、预算截断、选词数量分布、分类头加载和原始分数同分诊断见同名JSON。']
    (folder / f'{args.split}_diagnostics.md').write_text('\n'.join(lines) + '\n')
    print(folder / f'{args.split}_diagnostics.json')


if __name__ == '__main__':
    main()
