"""Versioned data preparation, explicit candidate exports, independent TREC scoring."""
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
from common.retrieval25 import read,dump,digest,fingerprint,metric,write_run
from retrieval.retrieval25_data import queries,corpus,split_rows,qrels
from policy import retrieval_prior as prior

def prepare(data,config,output):
    data=Path(data);output=Path(output);receipt=read(data/'asset_receipt.json')
    if receipt['spec']!=config['dataset']:raise ValueError('Wrong data revision')
    partitions={s:[] for s in ('fit','valid','dev')};allrows={};counts={s:0 for s in partitions};convs={s:set() for s in partitions}
    documents=0;files={}
    for domain in prior.DOMAINS:
        folder=data/domain
        for name in ('documents.jsonl','benchmark_train.json','qrels_train.txt','benchmark_dev.json','qrels_dev.txt'):
            expected=receipt['files'].get(domain+'/'+name)
            if not expected or digest(folder/name)!=expected:raise ValueError('Wrong data file '+domain+'/'+name)
            files[domain+'/'+name]=expected
        train=queries(folder/'benchmark_train.json',domain);dev=queries(folder/'benchmark_dev.json',domain)
        split=split_rows(train,config['seed'],config['validation_fraction'])
        allrows[domain]={'fit':[r for r in train if r['topic'] in set(split['fit'])],
                         'valid':[r for r in train if r['topic'] in set(split['valid'])],'dev':dev}
        for name,rows in allrows[domain].items():
            counts[name]+=len(rows)
            for row in rows:
                partitions[name].append({k:row[k] for k in ('domain','topic','conversation')});convs[name].add((domain,row['conversation']))
        documents+=sum(1 for _ in corpus(folder/'documents.jsonl'))
    for a,b in (('fit','valid'),('fit','dev'),('valid','dev')):
        if convs[a]&convs[b]:raise ValueError('Conversation leakage')
    actual={'documents':documents,**{s+'_turns':counts[s] for s in counts},**{s+'_conversations':len(convs[s]) for s in convs}}
    if actual!=config['expected']:raise ValueError('Unexpected full dataset denominators: '+str(actual))
    value={'schema':'retrieval25-data-v1','dataset':config['dataset'],'partitions':partitions,'totals':actual,
        'files':files,'partition_fingerprint':fingerprint(partitions),
        'teammate_private_manifest_sha256_expected':config['expected_split_sha256'],
        'private_manifest_file_verified':False,
        'scope':'Deterministic documented per-domain NumPy1.26 seed42 conversation partition; private zgy manifest original unavailable in this school environment. Dev qrels bytes hashed only; not parsed.'}
    output.mkdir(parents=True,exist_ok=True)
    if (output/'data.json').exists() and read(output/'data.json')!=value:raise ValueError('Data/split changed; new run required')
    dump(output/'data.json',value);dump(output/'partitions.json',partitions)
    # Query/history only; does not copy answer, rationale, relevance or future turns.
    dump(output/'queries.json',allrows)
    return value,allrows

def jsonl(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for row in values:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def exported(modelroot,config,split,source,data,prepared,prior_file=None):
    """All 11 domains for one model and one source; no labels in application exports."""
    modelroot=Path(modelroot);folder=modelroot/'exports'/split/source;folder.mkdir(parents=True,exist_ok=True)
    candidates=[];labels=[];tie_maps={}
    for domain in prior.DOMAINS:
        docs=read(modelroot/'indexes'/domain/'documents.json');lengths=dict(zip(docs['ids'],docs['token_lengths']))
        complete=read(modelroot/'search'/domain/split/'complete.json');runs={}
        for q,rec in complete['queries'].items():
            path=modelroot/'search'/domain/split/rec['file']
            if digest(path)!=rec['sha256']:raise ValueError('Search checkpoint changed')
            value=read(path);runs[q]=value['rankings'][source]
        tie={}
        if split!='fit':
            union=sorted({d for rows in runs.values() for d,_ in rows});shuffled=np.arange(len(union));np.random.default_rng(42).shuffle(shuffled)
            tie={d:int(k) for d,k in zip(union,shuffled)};tie_maps[domain]=tie
        for q,ranked in runs.items():
            for rank,(doc,score) in enumerate(ranked,1):
                r={'domain':domain,'topic':q,'doc_id':doc,'rank':rank,'doc_tokens':lengths[doc]}
                if tie:r['tie_key']=tie[doc]
                candidates.append(r)
        if split=='fit':
            rows=read(Path(prepared)/'queries.json')[domain]['fit'];gold,_=qrels(Path(data)/domain/'qrels_train.txt',docs['ids'],rows)
            labels.extend({'domain':domain,'topic':q,'doc_id':doc,'rel':gold[q][doc]} for q in sorted(gold) for doc in sorted(gold[q]))
    file=folder/'candidates.jsonl';jsonl(file,candidates)
    meta={'schema':'retrieval-prior-input-v1','split':split,'source':source,'model':config['model'],
        'model_fingerprint':config['model_fingerprint'],'length_definition':prior.LENGTH,
        'domain_groups':{d:int(d not in prior.LONG_GROUP) for d in prior.DOMAINS},
        'partitions':read(Path(prepared)/'partitions.json'),'candidate_sha256':digest(file)}
    if split=='fit':
        label_file=folder/'labels.jsonl';jsonl(label_file,labels);meta['labels_sha256']=digest(label_file)
        expected=config['expected']['fit_turns']*30
        if len(candidates)!=expected:raise ValueError('Fit pairs incomplete')
    else:
        if not prior_file:raise ValueError('Frozen prior required')
        dump(folder/'tie_keys.json',tie_maps);meta['tie_keys_sha256']=digest(folder/'tie_keys.json');meta['prior_sha256']=digest(prior_file)
    dump(folder/'manifest.json',meta)
    return folder

def emit_base(modelroot,split,source,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for domain in prior.DOMAINS:
        folder=Path(modelroot)/'search'/domain/split;complete=read(folder/'complete.json');runs={}
        for q,r in complete['queries'].items():
            path=folder/r['file']
            if digest(path)!=r['sha256']:raise ValueError('Changed query checkpoint')
            runs[q]=read(path)['rankings'][source]
        write_run(output/(domain+'.trec'),runs)
    dump(output/'complete.json',{'split':split,'method':source,'files':{p.name:digest(p) for p in output.glob('*.trec')}})

def read_trec(path,ids,topics):
    rows=defaultdict(list)
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        q,q0,doc,k,score,tag=line.split();k=int(k);score=float(score)
        if q not in topics or doc not in ids or q0!='Q0' or k!=len(rows[q])+1 or score!=101-k:raise ValueError('Invalid TREC protocol')
        rows[q].append((doc,score))
    if set(rows)!=topics or any(len(v)!=100 or len({d for d,_ in v})!=100 for v in rows.values()):raise ValueError('Incomplete top100')
    return dict(rows)

def evaluate(modelroot,split,data,prepared,config,output):
    import pytrec_eval
    output=Path(output);output.mkdir(parents=True,exist_ok=True);allrows=read(Path(prepared)/'queries.json')
    result={m:{'domains':{},'queries':0} for m in config['methods']};per={m:{} for m in config['methods']};positives=0;zero=0
    for domain in prior.DOMAINS:
        rows=allrows[domain][split];topics={r['topic'] for r in rows};docs=read(Path(modelroot)/'indexes'/domain/'documents.json')['ids']
        gold,_=qrels(Path(data)/domain/('qrels_dev.txt' if split=='dev' else 'qrels_train.txt'),docs,rows)
        positives+=sum(sum(v>0 for v in g.values()) for g in gold.values());zero+=sum(not any(v>0 for v in g.values()) for g in gold.values())
        for method in config['methods']:
            path=Path(modelroot)/'predictions'/split/method/(domain+'.trec');ranked=read_trec(path,set(docs),topics)
            ours={q:metric(v,gold[q]) for q,v in ranked.items()}
            eligible={q:g for q,g in gold.items() if any(v>0 for v in g.values())}
            independent=pytrec_eval.RelevanceEvaluator(eligible,{'ndcg_cut_10','recall_100','recip_rank'}).evaluate({q:dict(v) for q,v in ranked.items() if q in eligible})
            error=0.
            for q,v in ours.items():
                ref=independent.get(q,{'ndcg_cut_10':0.,'recall_100':0.,'recip_rank':0.})
                for a,b in (('ndcg_cut_10','ndcg_cut_10'),('recall_100','recall_100'),('mrr_100','recip_rank')):error=max(error,abs(v[a]-ref[b]))
            if error>1e-10:raise ValueError('Independent per-query scoring mismatch')
            per[method][domain]=ours;result[method]['queries']+=len(ours)
            result[method]['domains'][domain]={k:float(np.mean([r[k] for r in ours.values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')}
            dump(output/'audit'/domain/(method+'.json'),{'status':'passed','queries':len(ours),'max_abs_error':error,'trec_sha256':digest(path)})
        for base,changed in (('maxp','maxp_prior'),('calibrated','calibrated_prior')):
            for q in topics:
                if per[base][domain][q]['recall_100']!=per[changed][domain][q]['recall_100']:raise ValueError('Per-query prior Recall changed')
    for name,r in result.items():
        if r['queries']!=config['expected'][split+'_turns']:raise ValueError('Incomplete scoring denominator')
        r['macro']={k:float(np.mean([d[k] for d in r['domains'].values()])) for k in ('ndcg_cut_10','recall_100','mrr_100')}
    if positives!=config['expected_positive_pairs'][split]:raise ValueError('Unexpected corpus-positive qrel pairs '+str(positives))
    dump(output/'per_query.json',per);dump(output/'summary.json',{'status':'passed','split':split,'results':result,'positive_pairs':positives,'zero_positive_queries':zero,'independent_pytrec_verified':True,'per_query_recall_invariants':True})
    return result
