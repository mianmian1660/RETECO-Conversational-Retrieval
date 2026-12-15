"""Replay fixed First/MaxP/calibrated rankings on complete saved feature matrices."""
import argparse,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reteco_agg.core import read,dump,digest,scores_for,rank,metric,write_run
from reteco_agg.data import queries,qrels

def main():
    p=argparse.ArgumentParser(description='CPU replay only; never encodes a model or submits a job.')
    p.add_argument('--base-run',type=Path,required=True);p.add_argument('--feature-root',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists(),'Use a new output directory; never append duplicate predictions'
    pre=read(a.base_run/'preflight.json');config=read(Path(__file__).resolve().parents[1]/'configs/calibrated_frozen.json')
    assert read(a.data/'asset_receipt.json')['spec']==config['dataset']
    a.output.mkdir(parents=True)
    all_results={};all_per={};expected={'valid':428,'dev':858}
    for split in ('valid','dev'):
        results={m['id']:{'domains':{},'queries':0} for m in config['methods']};per={m['id']:{} for m in config['methods']}
        for d in config['domains']:
            docs=read(a.base_run/'indexes'/d/'documents.json');ids=docs['ids']
            rows=queries(a.data/d/('benchmark_train.json' if split=='valid' else 'benchmark_dev.json'),d)
            gold,_=qrels(a.data/d/('qrels_train.txt' if split=='valid' else 'qrels_dev.txt'),ids,rows)
            if split=='valid':
                keep=set(pre['splits'][d]['valid']);rows=[r for r in rows if r['topic'] in keep]
            meta=read(a.base_run/'features'/d/split/'complete.json');assert set(meta['queries'])=={r['topic'] for r in rows}
            runs={m['id']:{} for m in config['methods']}
            for m in config['methods']:per[m['id']][d]={}
            for row in rows:
                rec=meta['queries'][row['topic']];path=a.feature_root/d/split/rec['path'];assert digest(path)==rec['sha256']
                with np.load(path) as f:features=f['features']
                assert features.shape==(len(ids),6)
                for m in config['methods']:
                    pairs=rank(scores_for(features,m),ids);runs[m['id']][row['topic']]=pairs
                    per[m['id']][d][row['topic']]=metric(pairs,gold[row['topic']])
            for m in config['methods']:
                name=m['id'];vals=per[name][d]
                results[name]['domains'][d]={k:float(np.mean([r[k] for r in vals.values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')}
                results[name]['queries']+=len(rows)
                write_run(a.output/split/'runs'/d/(name+'.trec'),runs[name])
                import pytrec_eval
                scores=pytrec_eval.RelevanceEvaluator({r['topic']:gold[r['topic']] for r in rows},{'ndcg_cut.10','recall.100','recip_rank'}).evaluate({q:{doc:float(100-i) for i,(doc,_) in enumerate(pairs)} for q,pairs in runs[name].items()})
                for q,v in scores.items():
                    for x,y in (('ndcg_cut_10','ndcg_cut_10'),('recall_100','recall_100'),('recip_rank','mrr_100')):assert abs(v[x]-vals[q][y])<1e-10
            print(split,d,len(rows),flush=True)
        for name,r in results.items():
            assert r['queries']==expected[split]
            r['macro']={k:float(np.mean([v[k] for v in r['domains'].values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')}
        dump(a.output/split/'summary.json',{'results':results,'official_scorer_verified':True,'fixed_alpha':.005})
        dump(a.output/split/'per_query.json',per);all_results[split]=results
    dump(a.output/'COMPLETE.json',{'status':'complete','mode':'fixed-coefficient CPU replay','results':all_results,'base_complete_sha':digest(a.base_run/'COMPLETE.json'),'config_sha':digest(Path(__file__).resolve().parents[1]/'configs/calibrated_frozen.json')})

if __name__=='__main__':main()
