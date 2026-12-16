"""Read-only post-evaluation comparisons; never chooses or modifies retrieval parameters."""
from pathlib import Path
import numpy as np
from common.retrieval25 import read,dump,cluster_interval
from retrieval.retrieval25_data import qrels
from policy.retrieval_prior import DOMAINS

def analyze(root,config,data):
    root=Path(root);rosters=read(root/'data/queries.json');ids=list(config['models']);methods=config['methods']
    per={m:read(root/'models'/m/'evaluation/dev/per_query.json') for m in ids}
    contrasts=[('diver_4_1020','diver_4'),('bge_0928','diver_4_1020'),('diver_17','diver_06'),('diver_4','diver_17')]
    cross={}
    for after,before in contrasts:
        cross[after+'_vs_'+before]={}
        for method in methods:
            by={};domain_deltas={}
            for d in DOMAINS:
                clusters={};deltas=[]
                for q in rosters[d]['dev']:
                    delta=per[after][method][d][q['topic']]['ndcg_cut_10']-per[before][method][d][q['topic']]['ndcg_cut_10']
                    clusters.setdefault(q['conversation'],[]).append(delta);deltas.append(delta)
                by[d]=clusters;domain_deltas[d]=float(np.mean(deltas))
            cross[after+'_vs_'+before][method]={'delta_ndcg':float(np.mean(list(domain_deltas.values()))),
                'domains':domain_deltas,'unadjusted_95ci':cluster_interval(by,config['bootstrap_repeats'],config['seed'])}
    dump(root/'cross_model_comparisons.json',cross)
    membership={'long_positive':{},'all_positives_short':{},'zero_positive':{},'first_turn':{},'follow_up':{}}
    for d in DOMAINS:
        base=read(root/'models/diver_4/indexes'/d/'documents.json');lengths=dict(zip(base['ids'],base['token_lengths']))
        gold,_=qrels(Path(data)/d/'qrels_dev.txt',base['ids'],rosters[d]['dev'])
        for group in membership:membership[group][d]=[]
        for q in rosters[d]['dev']:
            positives=[doc for doc,rel in gold[q['topic']].items() if rel>0]
            group='zero_positive' if not positives else 'long_positive' if any(lengths[x]>512 for x in positives) else 'all_positives_short'
            membership[group][d].append(q['topic']);membership['first_turn' if q['depth']==0 else 'follow_up'][d].append(q['topic'])
    result={}
    for group,by in membership.items():
        result[group]={'queries':sum(map(len,by.values())),'domains_present':sum(bool(v) for v in by.values()),'models':{}}
        for model in ids:
            result[group]['models'][model]={}
            for method in methods:
                domains={d:{k:float(np.mean([per[model][method][d][q][k] for q in qs])) for k in ('ndcg_cut_10','recall_100','mrr_100')} for d,qs in by.items() if qs}
                macro={k:float(np.mean([v[k] for v in domains.values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')} if domains else None
                result[group]['models'][model][method]={'domain_scores':domains,'macro_present_domain_mean':macro}
    dump(root/'diagnostics.json',{'scope':'Post-evaluation exploratory subsets. Long-positive grouping uses originalDIVER4B tokenizer lengths; subgroup means exclude empty domains and are not all11-domain main scores or causal length estimates.',
        'membership':membership,'results':result})
    truncation={}
    for model in ids:
        truncation[model]={}
        for split in ('fit','valid','dev'):
            values=[v['tokens'] for d in DOMAINS for v in read(root/'models'/model/'search'/d/split/'complete.json')['stats']]
            truncation[model][split]={'queries':len(values),'query_truncated':sum(v['query_truncated'] for v in values),
                'history_truncated':sum(v['history_truncated'] for v in values),'query_truncation_rate':sum(v['query_truncated'] for v in values)/len(values),
                'history_truncation_rate':sum(v['history_truncated'] for v in values)/len(values)}
    dump(root/'input_truncation.json',truncation)
