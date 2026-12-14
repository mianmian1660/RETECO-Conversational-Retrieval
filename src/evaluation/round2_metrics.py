"""Independent round-two utility labels and evaluation. Never imported by prediction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import numpy as np
from common.base import config, dump, filtered_judgments, fingerprint, read_run, sha
from common.round2 import CONFIG, root, rows_for


def metrics(pairs, labels):
    positive={d:r for d,r in labels.items() if r>0}
    ideal=sorted(positive.values(),reverse=True)[:10]
    denom=sum(r/math.log2(i+2) for i,r in enumerate(ideal))
    dcg=sum(positive.get(d,0)/math.log2(i+2) for i,(d,_) in enumerate(pairs[:10]))
    found=[i+1 for i,(d,_) in enumerate(pairs) if d in positive]
    return {'ndcg':dcg/denom if denom else 0., 'recall':len(found)/len(positive) if positive else 0.,
            'mrr':1/found[0] if found else 0.}


def labels(a):
    assert a.split in ('fit','train'), 'Labels may only be constructed from training partitions'
    output=[]
    sources={}
    for domain in config()['domains']:
        folder=root()/'candidates'/domain/a.split
        pool=json.loads((folder/'pool.json').read_text())
        rows=rows_for(domain,a.split)
        truth=filtered_judgments(domain,'train',{r['topic'] for r in rows})
        runs=[read_run(root()/domain/a.split/f'pool{i}_append.trec') for i in range(8)]
        sources[domain]={'pool_sha':sha(folder/'pool.json'),
            'runs':[sha(root()/domain/a.split/f'pool{i}_append.trec') for i in range(8)]}
        for row in rows:
            if row['topic'] not in truth:
                raise ValueError(f'Missing labels {domain}/{row["topic"]}')
            candidates=pool['rows'][row['topic']]['candidates']
            for c in candidates:
                c['utility']=metrics(runs[c['index']][row['topic']],truth[row['topic']])['ndcg']
                assert fingerprint(c['completion'])==c['completion_sha']
            best=min(candidates,key=lambda c:(-c['utility'], c['action']['action']!='keep_history',len(c['completion']),c['index']))
            pairs=[{'chosen':i,'rejected':j,'gap':x['utility']-y['utility']}
                   for i,x in enumerate(candidates) for j,y in enumerate(candidates)
                   if x['utility']-y['utility']>=.02]
            output.append({'domain':domain,'topic':row['topic'],'conversation':row['conversation'],
                'query':row['query'],'history':row['history'],'candidates':candidates,'best':best['index'],'pairs':pairs})
    dump(root()/'preferences'/(a.split+'.json'),{'config_sha':sha(CONFIG),'sources':sources,'rows':output,
         'pair_count':sum(len(r['pairs']) for r in output),'keep_targets':sum(r['best']==0 for r in output)})
    print('LABELS',a.split,len(output),'pairs',sum(len(r['pairs']) for r in output),flush=True)


def evaluate(a):
    results={}
    details={}
    for method in a.methods:
        by_domain={}
        for domain in config()['domains']:
            rows=rows_for(domain,a.split)
            path=root()/domain/a.split/(method+'.trec')
            run=read_run(path)
            assert set(run)=={r['topic'] for r in rows}
            truth=filtered_judgments(domain,'dev' if a.split=='dev' else 'train',set(run))
            perquery={}
            for row in rows:
                pairs=run[row['topic']]
                assert len(pairs)==100 and len({d for d,_ in pairs})==100
                perquery[row['topic']]={**metrics(pairs,truth[row['topic']]),'conversation':row['conversation'],'has_history':bool(row['history'])}
            by_domain[domain]={key:float(np.mean([v[key] for v in perquery.values()])) for key in ('ndcg','recall','mrr')}
            details.setdefault(method,{})[domain]=perquery
        results[method]={'domains':by_domain,'macro':{key:float(np.mean([v[key] for v in by_domain.values()])) for key in ('ndcg','recall','mrr')}}
    dump(root()/'metrics'/(a.split+'.json'),results)
    dump(root()/'metrics'/(a.split+'_perquery.json'),details)
    print(json.dumps({k:v['macro'] for k,v in results.items()},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['labels','evaluate'])
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    p.add_argument('--methods',nargs='+',default=['baseline','n01','n02_append','n03_append'])
    a=p.parse_args()
    (labels if a.stage=='labels' else evaluate)(a)


if __name__=='__main__':
    main()
