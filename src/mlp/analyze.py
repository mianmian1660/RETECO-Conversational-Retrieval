#!/usr/bin/env python3
"""Depth-stratified (T1..T5+), per-domain, and gate-weight analysis for src/mlp/.

Reads audit.py's per-query metric file (`metrics/<label>_perquery.json`) together
with `<root>/mlp_data/<domain>/<split>.rows.json`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict
import json
import numpy as np

import common.base as C


def turn_bucket(depth: int) -> str:
    return f'T{depth + 1}' if depth < 4 else 'T5+'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--perquery', type=Path, required=True, help='Path to metrics/<label>_perquery.json')
    p.add_argument('--split', choices=['valid', 'dev'], default='valid')
    p.add_argument('--methods', nargs='+')
    p.add_argument('--out', type=Path)
    args = p.parse_args()

    perquery = json.loads(args.perquery.read_text(encoding='utf-8'))
    methods = args.methods or list(perquery.keys())

    # Load depth lookup per domain
    depth_map = {}
    for domain in sorted({d for m in methods for d in perquery.get(m, {})}):
        rows_split = 'train' if args.split == 'valid' else 'dev'
        rows_path = args.root / 'mlp_data' / domain / f'{rows_split}.rows.json'
        if rows_path.exists():
            for r in json.loads(rows_path.read_text(encoding='utf-8')):
                depth_map[(domain, r['topic'])] = int(r['depth'])

    buckets = ['T1', 'T2', 'T3', 'T4', 'T5+']
    depth_table = {}
    for method in methods:
        by_bucket = defaultdict(list)
        for domain, qmap in perquery.get(method, {}).items():
            for topic, metrics in qmap.items():
                d = depth_map.get((domain, topic))
                if d is not None:
                    by_bucket[turn_bucket(d)].append(metrics['ndcg_cut_10'])
        depth_table[method] = {
            b: {'count': len(by_bucket[b]), 'ndcg_cut_10': float(np.mean(by_bucket[b])) if by_bucket[b] else None}
            for b in buckets
        }

    print('=== nDCG@10 by Turn Depth ===')
    header = f"{'Method':24s} " + ' '.join(f'{b:>10s}' for b in buckets)
    print(header)
    for m in methods:
        cells = []
        for b in buckets:
            val = depth_table[m][b]['ndcg_cut_10']
            cells.append(f'{val:10.5f}' if val is not None else f'{"N/A":>10s}')
        print(f'{m:24s} ' + ' '.join(cells))

    if args.out:
        C.dump(args.out, {'split': args.split, 'by_depth': depth_table})


if __name__ == '__main__':
    main()
