"""Round-three final report: valid, dev and H tables plus intervals and costs.

Each table row states candidate source, evidence scope, model, thinking switch,
fusion term, denominator, completion status, effect and cost.  Costs are read
from the score shards (peak GPU memory, GPU hours, throughput, P50/P95,
truncation and parse-failure ratios).  The H table contains only the drones
full-corpus diagnostic and is never merged into the 11-domain macro.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import re
import numpy as np
from common.base import REPO, dump

SPLITS = ('valid', 'dev')
VARIANT_LABEL = {
    'L': 'model rank 1/rL^2',
    'LD': 'model + N01 rank 1/(rL*rD)',
    'LO': 'length/domain prior O/rL^2',
    'LDO': 'prior + N01 rank O/(rL*rD)',
    'D': 'N01 rank 1/rD^2 (no model)',
    'DO': 'prior + N01 rank O/rD^2 (no model)',
    'raw': 'min-max raw score sum',
}


def find_metrics(root, split):
    path = Path(root) / 'metrics' / f'{split}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def split_label(label):
    if '/' in label:
        model, variant = label.split('/', 1)
        return model, variant
    return label, label


def infer_row(label, record, split, meta):
    model, variant = split_label(label)
    extra = meta.get(label, {})
    fusion = extra.get('fusion', variant)
    candidate = extra.get('candidate_source')
    if candidate is None:
        candidate = 'N01 top30 + N01 tail 31-100' if variant not in ('D', 'DO', 'raw') \
            else ('N01 top100 order only' if variant in ('D', 'DO') else '30-document union')
    evidence = extra.get('evidence_scope', 'first chunk')
    if 'best' in label:
        evidence = 'best chunk'
    if 'top100' in label:
        evidence = 'N01 top100 first chunk'
    thinking = extra.get('thinking')
    if thinking is None:
        thinking = 'on' if 'thinking' in label else 'off'
    macro = record.get('macro') or {}
    denominator = record.get('denominator') or {}
    return {
        'label': label, 'split': split,
        'candidate_source': candidate, 'evidence_scope': evidence,
        'model': extra.get('model', model), 'thinking': thinking,
        'fusion': fusion,
        'denominator': (f"{record.get('topics', 0)} turns / "
                        f"{len(record.get('domains', {}))} domains / "
                        f"{record.get('positives', 0)} in-corpus positives"),
        'status': record.get('status'), 'complete': record.get('complete'),
        'ndcg10': macro.get('ndcg'), 'recall100': macro.get('recall'),
        'mrr100': macro.get('mrr'), 'hit1': macro.get('hit1'),
        'zero_ndcg_turns': record.get('zero_ndcg'),
        'missing_topics': len(record.get('missing', [])),
        'sha256': record.get('sha256'),
    }


def score_costs(root):
    """Aggregate round3-scores-v1 shards by model/protocol/split/thinking."""
    table = {}
    base = Path(root) / 'scores'
    if not base.exists():
        return []
    for path in sorted(base.glob('*/*/*/*.json')):
        if path.name.endswith('.tmp'):
            continue
        # 分片文件与合并文件描述同一批打分；合并文件存在时只用合并值，
        # 否则 pairs/GPU 小时会被重复累计。
        if path.name.startswith('shard-'):
            merged = path.with_name(re.sub(r'^shard-\d+-of-\d+\.', '', path.name))
            if merged.exists():
                continue
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if payload.get('schema') != 'round3-scores-v1':
            continue
        split = payload.get('split')
        if split not in SPLITS:
            continue
        key = (payload.get('model'), payload.get('protocol'), split,
               bool(payload.get('thinking')))
        entry = table.setdefault(key, {
            'model': key[0], 'evidence_scope': key[1], 'split': split,
            'thinking': 'on' if key[3] else 'off', 'pairs': 0, 'failed': 0,
            'peak_gpu_gb': 0.0, 'gpu_hours': 0.0, 'seconds': 0.0,
            '_weighted_tps': 0.0, 'topics': 0, 'truncated': 0,
            'parse_failed': 0, '_latencies': [], 'shards': 0,
            'thinking_tokens': 0,
        })
        stats = payload.get('stats', {})
        entry['pairs'] += int(stats.get('pairs', 0))
        entry['failed'] += int(stats.get('failed', 0))
        entry['peak_gpu_gb'] = max(entry['peak_gpu_gb'], float(stats.get('peak_gpu_gb', 0.0)))
        entry['gpu_hours'] += float(stats.get('gpu_hours', 0.0))
        seconds = float(stats.get('seconds', 0.0))
        entry['seconds'] += seconds
        entry['_weighted_tps'] += float(stats.get('tokens_per_second', 0.0)) * seconds
        entry['shards'] += 1
        for topic in payload.get('topics', {}).values():
            entry['topics'] += 1
            entry['truncated'] += bool(topic.get('truncated'))
            entry['parse_failed'] += not topic.get('parse_ok', True)
            entry['thinking_tokens'] += int(topic.get('thinking_tokens', 0))
            if 'seconds' in topic:
                entry['_latencies'].append(float(topic['seconds']))
    costs = []
    for entry in table.values():
        latencies = entry.pop('_latencies')
        weighted = entry.pop('_weighted_tps')
        entry['tokens_per_second'] = weighted / entry['seconds'] if entry['seconds'] else None
        entry['p50_seconds'] = float(np.median(latencies)) if latencies else None
        entry['p95_seconds'] = float(np.quantile(latencies, 0.95)) if latencies else None
        entry['truncation_rate'] = entry['truncated'] / entry['topics'] if entry['topics'] else None
        entry['parse_failure_rate'] = entry['parse_failed'] / entry['topics'] if entry['topics'] else None
        costs.append(entry)
    return sorted(costs, key=lambda x: (x['split'], x['model'] or '', x['evidence_scope'] or ''))


def failures(tables, costs):
    items = []
    for split, payload in tables.items():
        if not payload:
            items.append({'kind': 'missing_table', 'split': split,
                          'detail': 'metrics file absent'})
            continue
        for label, record in payload['runs'].items():
            if record.get('status') != 'complete':
                items.append({'kind': record.get('status', 'incomplete'), 'split': split,
                              'run': label, 'missing_topics': len(record.get('missing', [])),
                              'detail': record.get('missing', [])[:10]})
    for cost in costs:
        if cost['parse_failed']:
            items.append({'kind': 'parse_failure', 'split': cost['split'],
                          'model': cost['model'], 'evidence_scope': cost['evidence_scope'],
                          'count': cost['parse_failed'], 'rate': cost['parse_failure_rate']})
        if cost['truncated']:
            items.append({'kind': 'truncated', 'split': cost['split'],
                          'model': cost['model'], 'evidence_scope': cost['evidence_scope'],
                          'count': cost['truncated'], 'rate': cost['truncation_rate']})
    return items


def per_domain(tables):
    result = {}
    for split, payload in tables.items():
        if not payload:
            continue
        result[split] = {
            label: {domain: {'ndcg10': v['ndcg'], 'recall100': v['recall'],
                             'mrr100': v['mrr'], 'topics': v['topics'],
                             'zero_ndcg_turns': v['zero_turns']}
                    for domain, v in record.get('domains', {}).items()}
            for label, record in payload['runs'].items() if record.get('domains')
        }
    return result


def markdown(result):
    lines = ['# Round three evaluation report', '',
             f"Status: **{result['status']}**", '']
    for split in SPLITS:
        rows = result['tables'].get(split) or []
        lines += [f'## {split} ({result["denominators"].get(split, "no denominator")})', '',
                  '| run | source | evidence | model | thinking | fusion | status | nDCG@10 | R@100 | MRR@100 | Hit@1 | zero |',
                  '| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for row in rows:
            def fmt(value):
                return '—' if value is None else f'{value:.6f}'
            values = {k: row[k] for k in ('label', 'candidate_source', 'evidence_scope',
                                          'model', 'thinking', 'fusion', 'status',
                                          'zero_ndcg_turns')}
            values.update(ndcg10=fmt(row['ndcg10']), recall100=fmt(row['recall100']),
                          mrr100=fmt(row['mrr100']), hit1=fmt(row['hit1']))
            lines.append('| {label} | {candidate_source} | {evidence_scope} | {model} | '
                         '{thinking} | {fusion} | {status} | {ndcg10} | {recall100} | '
                         '{mrr100} | {hit1} | {zero_ndcg_turns} |'.format(**values))
        lines.append('')
    lines += ['## Main comparisons', '',
              '| comparison | delta | 95% CI | permutation p | Holm p | verdict |',
              '| --- | ---: | --- | ---: | ---: | --- |']
    for name, record in (result.get('main_comparisons') or {}).items():
        lines.append(f"| {record['label']} | {record['delta']:.6f} | "
                     f"[{record['ci95'][0]:.6f}, {record['ci95'][1]:.6f}] | "
                     f"{record['permutation_p']:.4f} | {record['holm_p']:.4f} | {record['verdict']} |")
    lines += ['', 'Holm correction uses the actual number of registered tests: '
              f"{result.get('holm_tests', 0)}.", '']
    lines += ['## Costs', '',
              '| split | model | evidence | thinking | peak GB | GPU h | tok/s | P50 s | P95 s | trunc | parse fail |',
              '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cost in result['costs']:
        def num(value, digits=4):
            return '—' if value is None else f'{value:.{digits}f}'
        lines.append(f"| {cost['split']} | {cost['model']} | {cost['evidence_scope']} | "
                     f"{cost['thinking']} | {num(cost['peak_gpu_gb'], 2)} | "
                     f"{num(cost['gpu_hours'], 4)} | {num(cost['tokens_per_second'], 2)} | "
                     f"{num(cost['p50_seconds'], 4)} | {num(cost['p95_seconds'], 4)} | "
                     f"{num(cost['truncation_rate'])} | {num(cost['parse_failure_rate'])} |")
    lines += ['', '## Failures', '']
    if result['failures']:
        for item in result['failures']:
            lines.append(f"- `{item['kind']}` {json.dumps(item, ensure_ascii=False)}")
    else:
        lines.append('- none recorded')
    lines += ['', '## H diagnostic', '',
              'H contains six drones conversations; rows are descriptive and are not '
              'treated as independent samples.', '']
    h = result.get('tables', {}).get('h')
    if h:
        for row in h:
            lines.append(f"- {row}")
    else:
        lines.append('- H metrics absent')
    lines += ['', '## Limitations', ''] + [f'- {x}' for x in result['limitations']] + ['']
    return '\n'.join(lines)


def select(args):
    """Choose the valid winner: complete, highest macro nDCG@10, then cost, then id.

    The ordering is fixed before dev.  Ties compare total GPU hours, peak GPU
    memory and finally the label (stable experiment identifier).
    """
    root = Path(args.root)
    split = args.split or 'valid'
    if split != 'valid':
        raise ValueError('selection must use valid metrics only; dev may not choose a winner')
    payload = find_metrics(root, split)
    if payload is None:
        raise FileNotFoundError(f'{root}/metrics/{split}.json missing')
    cost_index = {}
    for cost in score_costs(root):
        key = cost['model']
        entry = cost_index.setdefault(key, {'gpu_hours': 0.0, 'peak_gpu_gb': 0.0})
        entry['gpu_hours'] += cost['gpu_hours']
        entry['peak_gpu_gb'] = max(entry['peak_gpu_gb'], cost['peak_gpu_gb'])
    ranking = []
    for label, record in payload['runs'].items():
        if record.get('status') != 'complete' or not record.get('macro'):
            continue
        model, _ = split_label(label)
        # 带后缀的 label（-best/-author/-thinking/bm25_30）仍归属其基础模型成本；
        # 取最长前缀匹配，避免同分时把真实成本误记为 inf。
        keys = [key for key in cost_index if model == key or model.startswith(key + '-')]
        key = max(keys, key=len) if keys else None
        cost = cost_index.get(key, {'gpu_hours': float('inf'), 'peak_gpu_gb': float('inf')})
        ranking.append({'label': label, 'ndcg10': record['macro']['ndcg'],
                        'gpu_hours': cost['gpu_hours'], 'peak_gpu_gb': cost['peak_gpu_gb'],
                        'zero_ndcg_turns': record.get('zero_ndcg')})
    ranking.sort(key=lambda r: (-r['ndcg10'], r['gpu_hours'], r['peak_gpu_gb'], r['label']))
    record = {
        'schema': 'round3-selection-v1', 'split': args.split or 'valid',
        'rule': 'complete runs only; macro nDCG@10 desc, then GPU hours, peak GPU memory, label',
        'selected': ranking[0]['label'] if ranking else None,
        'ranking': ranking, 'excluded_incomplete': sorted(
            label for label, r in payload['runs'].items() if r.get('status') != 'complete'),
    }
    dump(root / 'manifests' / 'selection.json', record)
    print(f"SELECT {record['selected']} of {len(ranking)} complete runs", flush=True)
    return record


def build(args):
    root = Path(args.root)
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8')) if args.meta else {}
    payloads = {split: find_metrics(root, split) for split in SPLITS}
    if args.h:
        payloads['h'] = json.loads(Path(args.h).read_text(encoding='utf-8'))
    tables = {}
    for split in SPLITS:
        payload = payloads[split]
        tables[split] = None if payload is None else [
            infer_row(label, dict(record, denominator=payload.get('denominator', {})),
                      split, meta)
            for label, record in payload['runs'].items()]
    if payloads.get('h'):
        tables['h'] = [infer_row(label, record, 'h', meta)
                       for label, record in payloads['h'].get('runs', {}).items()]
    bootstrap_path = Path(args.bootstrap) if args.bootstrap else root / 'metrics/bootstrap.json'
    bootstrap = json.loads(bootstrap_path.read_text(encoding='utf-8')) if bootstrap_path.exists() else {}
    costs = score_costs(root)
    denominators = {}
    for split in SPLITS:
        payload = payloads[split]
        if payload:
            d = payload['denominator']
            denominators[split] = (f"{d['topics']} official turns / {d['domains']} domains / "
                                   f"{d['positives']} in-corpus positives")
    complete = all(payloads[s] is not None for s in SPLITS)
    result = {
        'schema': 'round3-final-v1',
        'status': 'complete' if complete else 'incomplete',
        'root': str(root),
        'tables': {k: v for k, v in tables.items() if v is not None},
        'denominators': denominators,
        'row_fields': ['candidate_source', 'evidence_scope', 'model', 'thinking', 'fusion',
                       'denominator', 'status', 'ndcg10', 'recall100', 'mrr100', 'hit1',
                       'zero_ndcg_turns'],
        'main_comparisons': bootstrap.get('comparisons'),
        'holm_tests': bootstrap.get('holm_tests'),
        'bootstrap_seed': bootstrap.get('seed'),
        'bootstrap_resamples': bootstrap.get('resamples'),
        'per_domain': per_domain(payloads),
        'costs': costs,
        'failures': failures(payloads, costs),
        'h': bootstrap.get('h'),
        'limitations': [
            'valid is an internal split of official train; dev is the official dev set',
            'Unjudged documents are not proven negatives; ideal denominator uses full in-corpus qrels',
            'H has six conversations and is descriptive only, never an independent sample',
            'Subgroup splits (first/follow-up, domain group, positive length) are evaluation-only',
            'All seeds disclosed; no best-seed or dev-based selection',
        ],
    }
    dump(root / 'reports' / 'final.json', result)
    (root / 'reports').mkdir(parents=True, exist_ok=True)
    temp = root / 'reports' / 'final.md.tmp'
    temp.write_text(markdown(result), encoding='utf-8')
    temp.replace(root / 'reports' / 'final.md')
    print(f"REPORT {result['status']} rows={sum(len(v) for v in result['tables'].values())} "
          f"costs={len(costs)} failures={len(result['failures'])}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage')
    for stage in ('select', 'build'):
        s = sub.add_parser(stage)
        s.add_argument('--root', type=Path, default=REPO / 'runs/round3')
        s.add_argument('--split', choices=['valid', 'dev'], default='valid')
        s.add_argument('--meta', help='optional label metadata JSON')
        s.add_argument('--bootstrap', help='override bootstrap JSON path')
        s.add_argument('--h', help='optional H metrics JSON')
    argv = sys.argv[1:]
    if not argv or argv[0].startswith('-'):
        argv = ['build'] + argv  # backwards-compatible default
    args = p.parse_args(argv)
    (select if args.stage == 'select' else build)(args)


if __name__ == '__main__':
    main()
