"""RM3适配校准：保留其原查询TF概率权重，只移除反馈，使用同一官方文档矩阵。"""

import sys
from pathlib import Path
from collections import Counter
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C


def main():
    p = C.parser(__doc__)
    p.add_argument('--split',choices=['valid','dev'],default='valid')
    a = p.parse_args()
    C.require_frozen(a.root,a.split)
    for domain in a.domains:
        started=time.time()
        index=C.LexicalIndex(a.root,domain)
        run,times={},{}
        for row in C.selected_queries(domain,a.split):
            tick=time.perf_counter()
            terms=Counter(index.analyzer.analyze(C.full_query(row)))
            total=sum(terms.values())
            weights={t:count/max(total,1) for t,count in terms.items()}
            run[row['topic']]=index.weighted_search(weights)
            times[row['topic']]=time.perf_counter()-tick
        path=C.run_path(a.root,domain,a.split,'07_rm3_no_feedback')
        C.write_run(path,run)
        C.dump(path.with_suffix('.timing.json'),{'seconds_by_query':times,
                'scope':'analyzed original TF probability, no feedback, official BM25 document matrix'})
        C.metadata(a.root,'rm3-calibration-'+domain+'-'+a.split,started,queries=len(run))


if __name__=='__main__':
    main()
