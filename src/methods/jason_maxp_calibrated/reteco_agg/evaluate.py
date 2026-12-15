from collections import defaultdict
from pathlib import Path
import math
import numpy as np
from .core import read,digest,dump,scores_for,rank,metric,write_run,cluster_interval

def evaluate(config,rows_by_domain,data,index_root,feature_root,out,split,methods,official=True):
    from .data import qrels
    out=Path(out); results={}; by_method={m['id']:{} for m in methods}; cases=[]; audits={}
    for domain,rows in rows_by_domain.items():
        docs=read(Path(index_root)/domain/'documents.json');ids=docs['ids'];lookup={d:i for i,d in enumerate(ids)}
        gold, dropped=qrels(Path(data)/domain/f"qrels_{'train' if split=='valid' else 'dev'}.txt",ids,
            __import__('reteco_agg.data',fromlist=['queries']).queries(Path(data)/domain/f"benchmark_{'train' if split=='valid' else 'dev'}.json",domain))
        manifest=read(Path(feature_root)/domain/split/'complete.json')
        if set(manifest['queries'])!={r['topic'] for r in rows}: raise ValueError('Incomplete feature topics')
        runs={m['id']:{} for m in methods}
        for row in rows:
            record=manifest['queries'][row['topic']];path=Path(feature_root)/domain/split/record['path']
            if digest(path)!=record['sha256']: raise ValueError('Feature hash mismatch')
            with np.load(path) as a: features=a['features']
            if features.shape!=(len(ids),6): raise ValueError('Bad feature dimensions')
            for method in methods:
                name=method['id'];pairs=rank(scores_for(features,method),ids)
                runs[name][row['topic']]=pairs
                values=metric(pairs,gold[row['topic']])
                by_method[name].setdefault(domain,{})[row['topic']]={**values,'conversation':row['conversation'],'depth':row['depth'],
                    'has_long_positive':any(docs['chunks_per_doc'][lookup[d]]>1 for d,r in gold[row['topic']].items() if r>0)}
        for name,run in runs.items():
            write_run(out/'runs'/domain/f'{name}.trec',run)
            if official:
                import pytrec_eval
                evaluator=pytrec_eval.RelevanceEvaluator({r['topic']:gold[r['topic']] for r in rows},{'ndcg_cut.10','recall.100','recip_rank'})
                # Rank-coded scores preserve corpus-stable ties exactly as the upstream export protocol.
                computed=evaluator.evaluate({q:{d:float(len(pairs)-i) for i,(d,_) in enumerate(pairs)} for q,pairs in run.items()})
                errors=[]
                for q,vals in computed.items():
                    for our,key in [('ndcg_cut_10','ndcg_cut_10'),('recall_100','recall_100'),('mrr_100','recip_rank')]:
                        errors.append(abs(vals[key]-by_method[name][domain][q][our]))
                if len(computed)!=len(rows) or max(errors,default=0)>1e-10: raise ValueError('Independent pytrec_eval audit failed')
                audits[domain+'/'+name]={'queries':len(computed),'max_error':max(errors,default=0)}
        # Fixed rule selects both wins and losses for explanation; not used to choose parameters.
        for name in runs:
            if name=='maxp': continue
            ordered=sorted(rows,key=lambda r:by_method[name][domain][r['topic']]['ndcg_cut_10']-by_method['maxp'][domain][r['topic']]['ndcg_cut_10'])
            for label,row in [('largest_loss',ordered[0]),('largest_gain',ordered[-1])]:
                q=row['topic'];cases.append({'domain':domain,'method':name,'selection':label,'topic':q,
                    'query':row['query'],'history':row['history'],'gold':gold[q],
                    'method_top10':runs[name][q][:10],'maxp_top10':runs['maxp'][q][:10],
                    'delta':by_method[name][domain][q]['ndcg_cut_10']-by_method['maxp'][domain][q]['ndcg_cut_10']})
    for name,domains in by_method.items():
        means={d:{k:float(np.mean([v[k] for v in vals.values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')} for d,vals in domains.items()}
        macro={k:float(np.mean([v[k] for v in means.values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')}
        paired={}; groups={}
        for domain,vals in domains.items():
            paired[domain]=defaultdict(list)
            for q,val in vals.items():
                paired[domain][val['conversation']].append(val['ndcg_cut_10']-by_method['maxp'][domain][q]['ndcg_cut_10'])
                for group in [('first_turn' if val['depth']==0 else 'later_turn'),('long_positive' if val['has_long_positive'] else 'short_positives')]:
                    groups.setdefault(group,{}).setdefault(domain,[]).append(val['ndcg_cut_10'])
        results[name]={'macro':macro,'domains':means,'queries':sum(len(v) for v in domains.values()),
            'delta_vs_maxp':macro['ndcg_cut_10']-float(np.mean([np.mean([v['ndcg_cut_10'] for v in vals.values()]) for vals in by_method['maxp'].values()])),
            'paired_interval_vs_maxp':cluster_interval(paired,config['bootstrap_repeats'],config['seed']),
            'groups':{g:{'queries':sum(map(len,d.values())),'domains':len(d),'macro_ndcg':float(np.mean([np.mean(x) for x in d.values()]))} for g,d in groups.items()}}
    payload={'split':split,'status':'complete','official_scorer_verified':official,'results':results,
        'audit':audits,'scope':'Exploratory public dev. No hidden test. Group domain composition differs. No multiplicity-adjusted claims.'}
    dump(out/'summary.json',payload);dump(out/'per_query.json',by_method);dump(out/'cases.json',cases)
    lines=['# Aggregation experiment', '',payload['scope'],'','| Method | macro nDCG@10 | Recall@100 | MRR@100 | delta vs MaxP |','|---|---:|---:|---:|---:|']
    for name,r in results.items():
        v=r['macro'];lines.append(f"| {name} | {v['ndcg_cut_10']:.6f} | {v['recall_100']:.6f} | {v['mrr_100']:.6f} | {r['delta_vs_maxp']:+.6f} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return payload

def select_method(config,summary):
    # Select against MaxP itself. A negative result must not force a worse new method.
    methods=[m for m in config['methods'] if m['id']!='first']
    best=next(m for m in methods if m['id']=='maxp')
    value=summary['results'][best['id']]['macro']['ndcg_cut_10']
    for m in methods:
        candidate=summary['results'][m['id']]['macro']['ndcg_cut_10']
        if candidate>value+1e-12: best,value=m,candidate
    families={}
    for kind in ('top2','headmax','countpen','lse','rankfusion'):
        candidates=[m for m in methods if m['kind']==kind]
        if candidates:
            chosen=max(candidates,key=lambda m:summary['results'][m['id']]['macro']['ndcg_cut_10'])
            families[kind]=chosen
    return {'selected':best,'families':families,'validation_macro_ndcg':value,'rule':config['selection']}
