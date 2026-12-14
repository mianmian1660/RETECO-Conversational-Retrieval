"""Python 3.12 / 官方 BM25 对 GPU 输出做词法检索及 RRF 融合。"""

import sys
import json
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import (LexicalIndex, dump, fingerprint, full_query, metadata, parser,
                          read_run, require_frozen, rrf, run_path, selected_queries, write_run)
from methods.neural import ensure_signature, implementation


def cached_rewrites(root, domain, split, method, rows):
    path = Path(root) / domain / split / 'rewrites' / (method + '.json')
    value = json.loads(path.read_text())
    assert value['complete'], f'生成尚未完整完成: {path}'
    assert set(value['rows']) == {r['topic'] for r in rows}
    return value['rows']


def lexical(args):
    for domain in args.domains:
        rows = selected_queries(domain, args.split)
        index = LexicalIndex(args.root, domain)
        base = read_run(run_path(args.root, domain, args.split, 'b1'))
        assert set(base) == {r['topic'] for r in rows}
        for method in args.methods:
            if method not in ('08_quretec','09_minimal','10_multiquery','11_dualview'):
                continue
            start = time.time()
            rewrites = cached_rewrites(args.root,domain,args.split,method,rows)
            if method == '11_dualview':
                minimal = cached_rewrites(args.root,domain,args.split,'09_minimal',rows)
                jobs = {f'11_lexical_{view}':[(r, minimal[r['topic']]['queries'][0] if view=='minimal'
                                             else rewrites[r['topic']][view]) for r in rows]
                        for view in ('keywords','semantic','minimal')}
            else:
                jobs = {method: [(r, rewrites[r['topic']]['queries']) for r in rows]}
            for output_name, job in jobs.items():
                target = run_path(args.root,domain,args.split,output_name)
                ensure_signature(target.with_suffix('.signature.json'),
                                 {'queries':fingerprint(job), 'baseline':fingerprint(base),
                                  'schema':'rewrite-lexical-v1', 'rrf_k':60,
                                  'implementation':implementation(lexical,LexicalIndex.search,LexicalIndex.scores)})
                if target.exists() and target.with_suffix('.timing.json').exists():
                    assert set(read_run(target)) == set(base)
                    continue
                run, timings, sources = {}, {}, {}
                for row, expression in job:
                    topic = row['topic']
                    tick = time.perf_counter()
                    if method == '10_multiquery':
                        pieces = [index.search([row],[q]) for q in expression]
                        candidate_runs = [{topic:base[topic]}] + pieces
                        run[topic] = rrf(candidate_runs)[topic]
                        sources[topic] = {'baseline':base[topic], 'rewrites':[r[topic] for r in pieces]}
                    else:
                        query = expression[0] if isinstance(expression,list) else expression
                        run[topic] = index.search([row],[query])[topic]
                    timings[topic] = time.perf_counter() - tick
                write_run(target,run)
                dump(target.with_suffix('.timing.json'), {'seconds_by_query':timings,
                     'includes':'BM25 lookup and sorting; M10 includes per-query BM25 and RRF',
                     'generation_time':'separate GPU rewrites JSON; cache reuse is not timed as generation'})
                if sources:
                    dump(target.with_suffix('.sources.json'),sources)
                metadata(args.root,f'{output_name}-lexical-{domain}-{args.split}',start,queries=len(rows))


def fuse(args):
    for domain in args.domains:
        rows = selected_queries(domain,args.split)
        def read(name):
            value = read_run(run_path(args.root,domain,args.split,name))
            assert set(value)=={r['topic'] for r in rows}
            return value
        jobs = {}
        if '14_hybrid' in args.methods:
            jobs['14_hybrid'] = ['b1','13_diver']
        if '11_dualview' in args.methods:
            jobs.update({'11_dualview':['11_lexical_keywords','11_dense_semantic'],
                         '11_dualview_swapped':['11_lexical_semantic','11_dense_keywords'],
                         '11_dualview_minimal':['11_lexical_minimal','11_dense_minimal']})
        for name, components in jobs.items():
            start = time.time()
            candidate_runs = [read(n) for n in components]
            target = run_path(args.root,domain,args.split,name)
            ensure_signature(target.with_suffix('.signature.json'),
                             {'schema':'rewrite-rrf-v1','sources':components,
                              'input_sha':[fingerprint(r) for r in candidate_runs], 'k':60,
                              'implementation':implementation(fuse,rrf)})
            combined, query_seconds = {}, {}
            for topic in candidate_runs[0]:
                tick = time.perf_counter()
                combined[topic] = rrf([{topic:r[topic]} for r in candidate_runs],k=60)[topic]
                query_seconds[topic] = time.perf_counter()-tick
            seconds = sum(query_seconds.values())
            write_run(target,combined)
            # 候选合集与最终前100分别保留，不能混用 Recall 分母。
            union = {q:sorted({d for r in candidate_runs for d,_ in r[q]}) for q in combined}
            dump(target.with_suffix('.sources.json'), {'components':components,
                 'component_rankings':candidate_runs,'candidate_union':union})
            dump(target.with_suffix('.timing.json'), {'fusion_seconds':seconds,'seconds_by_query':query_seconds,'queries':len(rows),
                 'includes':'RRF only; constituent search/encode times stored separately'})
            metadata(args.root,f'{name}-fuse-{domain}-{args.split}',start,queries=len(rows))


def main():
    p = parser(__doc__)
    p.add_argument('--stage',required=True,choices=['lexical','fuse'])
    p.add_argument('--split',default='valid',choices=['train','valid','dev'])
    p.add_argument('--methods',nargs='+',default=['08_quretec','09_minimal','10_multiquery','11_dualview','14_hybrid'])
    args = p.parse_args()
    require_frozen(args.root,args.split)
    (lexical if args.stage=='lexical' else fuse)(args)


if __name__ == '__main__':
    main()
