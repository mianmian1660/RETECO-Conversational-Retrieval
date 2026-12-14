"""Audit full runs, grouped metrics, conversation paired uncertainty and costs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from common.base import REPO,config,corpus,dump,filtered_judgments,read_run,sha,tokenize,full_query
from common.round2 import settings,root,rows_for
from evaluation.round2_metrics import metrics

BRIGHT={'biology','earth_science','economics','psychology','robotics','sustainable_living'}


def paired_stats(details,method,baseline='baseline'):
    rng=np.random.default_rng(42)
    domains=[]
    for domain in config()['domains']:
        conversations={}
        for topic,value in details[method][domain].items():
            bucket=conversations.setdefault(value['conversation'],[])
            bucket.append(value['ndcg']-details[baseline][domain][topic]['ndcg'])
        arrays=list(conversations.values())
        domains.append((np.array([sum(a) for a in arrays]),np.array([len(a) for a in arrays])))
    original=float(np.mean([s.sum()/n.sum() for s,n in domains]))
    bootstrap=np.zeros(2000)
    permuted=np.zeros(2000)
    for sums,counts in domains:
        indices=rng.integers(0,len(sums),size=(2000,len(sums)))
        bootstrap+=sums[indices].sum(1)/counts[indices].sum(1)/len(domains)
        signs=rng.choice([-1.,1.],size=(2000,len(sums)))
        permuted+=(signs*sums).sum(1)/counts.sum()/len(domains)
    return {'delta':original,'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
            'permutation_p':float((1+(np.abs(permuted)>=abs(original)).sum())/2001),
            'unit':'whole conversation, stratified by domain','resamples':2000}



def training_plots(training):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=[]
    folder=root()/'reports/figures'
    folder.mkdir(parents=True,exist_ok=True)
    for family in ('n04_sft','n04_dpo','n05'):
        fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained')
        for name,value in sorted(training.items()):
            label=Path(name).parent.name
            if not label.startswith(family+'_'): continue
            epochs=value['epochs']
            ax.plot([e['epoch'] for e in epochs],[e['loss'] for e in epochs],marker='o',
                    linestyle='--' if '_fit_' in label else '-',label=label.removeprefix(family+'_'))
        ax.set(xlabel='Epoch',ylabel='Mean training loss',title=family+' (loss is diagnostic; selection uses retrieval)')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        for extension in ('png','svg'):
            target=folder/(family+'.'+extension)
            fig.savefig(target,dpi=160)
            paths.append(str(target.relative_to(root())))
        plt.close(fig)
    return paths

def build():
    frozen=json.loads((root()/'manifests/frozen.json').read_text())
    values=json.loads((root()/'metrics/dev.json').read_text())
    details=json.loads((root()/'metrics/dev_perquery.json').read_text())
    old=REPO/settings()['old_root']
    lengths={}
    for domain in config()['domains']:
        folder=old/domain/'encodings/diver'
        ids=json.loads((folder/'ids.json').read_text())
        complete=json.loads((folder/'complete.json').read_text())
        length={}
        for shard in complete['shards']:
            length.update(zip(ids[shard['begin']:shard['end']],shard['source_tokens']))
        lengths[domain]=length
        truth=filtered_judgments(domain,'dev')
        rows=rows_for(domain,'dev')
        # Old strong baselines remain independent, read-only comparisons.
        for name,file in [('B1','b1'),('old_DIVER','13_diver'),('old_hybrid','14_hybrid')]:
            run=read_run(old/domain/'dev'/(file+'.trec'))
            perquery={r['topic']:{**metrics(run[r['topic']],truth[r['topic']]),
                'conversation':r['conversation'],'has_history':bool(r['history'])} for r in rows}
            details.setdefault(name,{})[domain]=perquery
        for method in details:
            for topic,v in details[method][domain].items():
                v['long_positive']=any(length[d]>512 for d,rel in truth[topic].items() if rel>0)
    for name in ('B1','old_DIVER','old_hybrid'):
        by_domain={d:{key:float(np.mean([v[key] for v in details[name][d].values()])) for key in ('ndcg','recall','mrr')}
                   for d in config()['domains']}
        values[name]={'domains':by_domain,'macro':{key:float(np.mean([v[key] for v in by_domain.values()])) for key in ('ndcg','recall','mrr')}}
    groups={}
    for method,domains in details.items():
        groups[method]={}
        for group in ('BRIGHT6','new5','first','followup','long_positive','short_positive'):
            by_domain={}
            for domain,queries in domains.items():
                if group=='BRIGHT6' and domain not in BRIGHT: continue
                if group=='new5' and domain in BRIGHT: continue
                selected=[v for v in queries.values() if
                    (group not in ('first','followup','long_positive','short_positive') or
                     (group=='first' and not v['has_history']) or (group=='followup' and v['has_history']) or
                     (group=='long_positive' and v['long_positive']) or (group=='short_positive' and not v['long_positive']))]
                if selected:
                    by_domain[domain]={'count':len(selected),'ndcg':float(np.mean([v['ndcg'] for v in selected]))}
            groups[method][group]={'domains':by_domain,'count':sum(v['count'] for v in by_domain.values()),
                                  'macro_ndcg':float(np.mean([v['ndcg'] for v in by_domain.values()]))}
    main={'N01':'n01','N02':'n02_append','N03':'n03_append','N04':'n04_dpo_seed42_append','N05':'n05_seed42_append'}
    statistics={name:paired_stats(details,method,'old_DIVER') for name,method in main.items()}
    running=0.
    for rank,(name,record) in enumerate(sorted(statistics.items(),key=lambda kv:kv[1]['permutation_p'])):
        running=max(running,min(1.,record['permutation_p']*(5-rank)))
        record['holm_p']=running
    costs={}
    for method in values:
        timings=[]
        for domain in config()['domains']:
            path=root()/domain/'dev'/(method+'.timing.json')
            if path.exists(): timings.extend(json.loads(path.read_text())['seconds_by_query'].values())
        if timings: costs[method]={'retrieval_seconds':sum(timings),'retrieval_p50':float(np.median(timings)),
                                  'retrieval_p95':float(np.quantile(timings,.95)),'queries':len(timings)}
    generation={}
    generation_by_domain={}
    selected_sources={}
    for domain in config()['domains']:
        for path in (root()/'candidates'/domain/'dev').glob('*.json'):
            if path.stem.startswith('pool') or '.signature' in path.stem or path.stem=='n03_ranked': continue
            payload=json.loads(path.read_text())
            if 'rows' not in payload: continue
            local=generation_by_domain.setdefault(path.stem,{}).setdefault(domain,{'queries':0,'fallback':0,'keep':0})
            entry=generation.setdefault(path.stem,{'queries':0,'fallback':0,'seconds':0.,'keep':0})
            for record in payload['rows'].values():
                if path.stem.startswith('n05_seed'):
                    dist=selected_sources.setdefault(path.stem,{})
                    dist[record['source']]=dist.get(record['source'],0)+1
                local['queries']+=1
                local['fallback']+=bool(record.get('fallback'))
                local['keep']+=record.get('action',{}).get('action')=='keep_history'
                entry['queries']+=1
                entry['fallback']+=bool(record.get('fallback'))
                entry['keep']+=record.get('action',{}).get('action')=='keep_history'
                entry['seconds']+=record.get('timing',{}).get('seconds',record.get('seconds',0.))+record.get('timing',{}).get('preprocessing_seconds',0.)+record.get('preprocessing_seconds',0.)+record.get('evidence_preprocessing_seconds',0.)+record.get('postprocessing_seconds',0.)
    training={str(p.relative_to(root())):json.loads(p.read_text()) for p in (root()/'models').glob('*/history.json')}
    examples={}
    for name,method in main.items():
        entries=[{'domain':d,'topic':q,'delta':v['ndcg']-details['baseline'][d][q]['ndcg']}
                 for d,rows in details[method].items() for q,v in rows.items()]
        ordered=sorted(entries,key=lambda x:(x['delta'],x['domain'],x['topic']))
        examples[name]={'largest_regressions':ordered[:3],'largest_improvements':ordered[-3:],
            'unchanged':sorted([x for x in entries if abs(x['delta'])<1e-12],key=lambda x:(x['domain'],x['topic']))[:3]}
    # Evaluation-only case evidence: ranks, actual action and post-hoc selection regret.
    for name, groups_of_examples in examples.items():
        method=main[name]
        for cases in groups_of_examples.values():
            for case in cases:
                domain,topic=case['domain'],case['topic']
                row=next(r for r in rows_for(domain,'dev') if r['topic']==topic)
                truth=filtered_judgments(domain,'dev',{topic})[topic]
                gold={d for d,rel in truth.items() if rel>0}
                before=read_run(root()/domain/'dev'/'baseline.trec')[topic]
                after=read_run(root()/domain/'dev'/(method+'.trec'))[topic]
                before_ranks={d:i+1 for i,(d,_) in enumerate(before)}
                after_ranks={d:i+1 for i,(d,_) in enumerate(after)}
                case.update(query=row['query'], history_characters=len(row['history']),
                    relevant_document_ranks={d:{'baseline':before_ranks.get(d), 'method':after_ranks.get(d),
                        'source_tokens':lengths[domain][d]} for d in sorted(gold)})
                if name!='N01':
                    source=method.removesuffix('_append')
                    record=json.loads((root()/'candidates'/domain/'dev'/(source+'.json')).read_text())['rows'][topic]
                    case.update(action=record['action'], fallback=record.get('fallback'),
                        added_query_terms=sorted(set(tokenize(record['action']['query']))-set(tokenize(full_query(row)))))
                if name=='N03':
                    extracted=json.loads((root()/'candidates'/domain/'dev'/'n03_ranked.json').read_text())['rows'][topic]['clues']
                    case['feedback_document_ids']=[c['doc_id'] for c in extracted]
                    case['feedback_documents_with_positive_judgment']=sorted({c['doc_id'] for c in extracted}&gold)
                if name=='N05':
                    pool=json.loads((root()/'candidates'/domain/'dev'/'pool.json').read_text())['rows'][topic]['candidates']
                    utilities=[metrics(read_run(root()/domain/'dev'/f'pool{i}_append.trec')[topic],truth)['ndcg'] for i in range(len(pool))]
                    case['selection_diagnostic']={'selected':record['selected'],'selected_source':record['source'],
                        'utilities':utilities,'posthoc_oracle_index':int(np.argmax(utilities)),
                        'regret':max(utilities)-utilities[record['selected']],
                        'warning':'Gold-based oracle is evaluation-only, never a deployed selector'}
    rewrite_subset={}
    for source in ('n02','n03','n04_sft_seed42','n04_dpo_seed42'):
        domains={}
        for domain in config()['domains']:
            generated=json.loads((root()/'candidates'/domain/'dev'/(source+'.json')).read_text())['rows']
            topics=[q for q,v in generated.items() if v['action']['action']=='rewrite']
            if topics:
                domains[domain]={'count':len(topics), **{mode:float(np.mean([details[source+'_'+mode][domain][q]['ndcg'] for q in topics]))
                                for mode in ('append','only')}}
        rewrite_subset[source]={'count':sum(v['count'] for v in domains.values()),'domains':domains,
            'macro':{mode:float(np.mean([v[mode] for v in domains.values()])) if domains else None for mode in ('append','only')}}
    feedback={}
    for domain in config()['domains']:
        clues=json.loads((root()/'candidates'/domain/'dev'/'n03_ranked.json').read_text())['rows']
        initial=read_run(root()/domain/'dev'/'baseline.trec')
        documents=dict(zip(*corpus(domain)))
        for topic,record in clues.items():
            allowed={d for d,_ in initial[topic][:settings()['feedback']['documents']]}
            for clue in record['clues']:
                assert clue['doc_id'] in allowed
                assert documents[clue['doc_id']][clue['begin']:clue['end']]==clue['quote']
        feedback[domain]={'queries':len(clues),'with_verified_clues':sum(bool(v['clues']) for v in clues.values()),
            'parser_recovered':sum(v['parser_recovered'] for v in clues.values()),
            'verified_spans':sum(len(v['clues']) for v in clues.values()),'rank_seconds':sum(v['seconds'] for v in clues.values()),'source_validation_passed':True}
    index={d:json.loads((root()/'indexes'/d/'complete.json').read_text()) for d in config()['domains']}
    main_cost={}
    for name,method in main.items():
        compute=costs[method]['retrieval_seconds']
        sources={'N01':[],'N02':['n02'],'N03':['n03','n03_extract'],
                 'N04':['n04_dpo_seed42'],'N05':['m09','m11','n02','n02_sample101','n02_sample202','n03','retpo','n03_extract','n05_seed42']}[name]
        compute+=sum(generation[s]['seconds'] for s in sources)
        if name in ('N03','N05'):
            compute+=costs['baseline']['retrieval_seconds']+sum(v['rank_seconds'] for v in feedback.values())
        jobs={'N01':['n01-index'],'N02':[],'N03':[],
              'N04':['sft-refit-42','dpo-refit-42'],'N05':['selector-refit-42']}[name]
        once=sum(json.loads((root()/'jobs'/(j+'.json')).read_text())['seconds'] for j in jobs)
        source={'N02':'n02','N03':'n03','N04':'n04_dpo_seed42','N05':'n05_seed42'}.get(name)
        main_cost[name]={'warm_compute_seconds_per_query':compute/858,'incremental_index_or_seed42_refit_seconds':once,
                        'fallback_rate':generation[source]['fallback']/858 if source else 0.}
    result={'status':'complete','exploratory':True,'frozen':frozen,
        'baseline_compatibility_valid':json.loads((root()/'manifests/baseline-compatibility-valid.json').read_text()),'metrics':values,'groups':groups,'statistics':statistics,
        'costs':costs,'main_cost':main_cost,'generation':generation,'generation_by_domain':generation_by_domain,'selected_sources':selected_sources,'training':training,'plots':training_plots(training),'examples':examples,'feedback_validation':feedback,'rewrite_subset':rewrite_subset,
        'cuda_backend_equivalence':json.loads((root()/'manifests/cuda-backend-equivalence.json').read_text()),
        'job_costs':{p.stem:{k:v for k,v in json.loads(p.read_text()).items() if k in ('status','seconds','gpu','gpu_identity','command','returncode','code_sha')}
            for p in (root()/'jobs').glob('*.json')},
        'index_summary':{d:{k:v[k] for k in ('documents','extra_chunks','total_chunks','first_exact','coverage','seconds')} for d,v in index.items()},
        'metric_protocol':'linear relevance gain, corpus-filtered full qrels; 11-domain equal macro',
        'manual_sample_sha':sha(root()/'reports/manual_sample.json'),
        'limitations':['Semantic new-entity constraints are heuristic; exact verification covers anchors and quoted evidence, not all query semantics',
            'Dev used in first-round diagnosis; exploratory comparison','Unjudged documents are not proven negatives',
            'Source and document-length subgroups are confounded with domains','MaxP gives long documents more scoring opportunities; gains do not isolate this bias from recovered content','All seeds disclosed; no best-seed selection'],
        'independent_audit':json.loads((root()/'metrics/independent.json').read_text()),
        'seed_summary':{prefix:{key:{'mean':float(np.mean([values[f'{prefix}_seed{s}_append']['macro'][key] for s in (42,43,44)])),
            'std':float(np.std([values[f'{prefix}_seed{s}_append']['macro'][key] for s in (42,43,44)]))} for key in ('ndcg','recall','mrr')}
            for prefix in ('n04_sft','n04_dpo','n05')},
        'source_metrics_sha':sha(root()/'metrics/dev.json')}
    dump(root()/'reports/final.json',result)
    print(json.dumps({k:values[v]['macro'] for k,v in main.items()},indent=2))


if __name__=='__main__':
    build()
