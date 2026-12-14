"""冻结后全量重算 B0/B1，核验排名并记录真实预热后查询时间。"""

import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import (LexicalIndex, dump, full_query, metadata, parser, read_run,
                          require_frozen, run_path, selected_queries, write_run)


def main():
    p = parser(__doc__)
    p.add_argument('--split', choices=['valid', 'dev'], default='dev')
    a = p.parse_args()
    require_frozen(a.root, a.split)
    for domain in a.domains:
        started = time.time()
        tick = time.perf_counter()
        index = LexicalIndex(a.root, domain)
        index_load = time.perf_counter() - tick
        rows = selected_queries(domain, a.split)
        tick = time.perf_counter()
        index.search(rows[:1])
        warmup = time.perf_counter() - tick
        for method in ('b0', 'b1'):
            expected = read_run(run_path(a.root, domain, a.split, method))
            costs, rebuilt = {}, {}
            for row in rows:
                tick = time.perf_counter()
                query = row['query'] if method == 'b0' else full_query(row)
                actual = index.search([row], [query])[row['topic']]
                costs[row['topic']] = time.perf_counter() - tick
                assert [d for d, _ in actual] == [d for d, _ in expected[row['topic']]], (domain, method, row['topic'], '重建排名不一致')
                rebuilt[row['topic']] = actual
            write_run(a.root/'reproduce/baselines'/domain/f'{method}.trec', rebuilt)
            dump(run_path(a.root, domain, a.split, method).with_suffix('.timing.json'),
                 {'seconds_by_query':costs, 'index_load_seconds':index_load,
                  'warmup_seconds':warmup, 'fresh_full_query_execution':True,
                  'scope':'official full-corpus BM25 query tokenization, scoring and deterministic ranking'})
        metadata(a.root, 'baseline-rebuild-'+domain+'-'+a.split, started, queries=len(rows),
                 methods=['b0','b1'], ranking_rebuilt_and_verified=True)


if __name__ == '__main__':
    main()
