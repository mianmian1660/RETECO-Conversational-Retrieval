"""Five retrievers x five scoring methods, global validation gate before Dev.

No submission, model download, or hardware selection occurs implicitly.
"""
import argparse
import csv
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.retrieval25 import read,dump,digest,fingerprint,signature,source_hash,RunLock,cluster_interval
from retrieval.retrieval25_io import prepare,exported,emit_base,evaluate
from retrieval.retrieval25_data import corpus,queries
from policy import retrieval_prior as prior

PACKAGE=Path(__file__).resolve().parents[2]
IDS=('diver_4','diver_4_1020','diver_06','diver_17','bge_0928')
NAMES={'diver_4':'DIVER 4B original','diver_4_1020':'DIVER 4B-1020','diver_06':'DIVER 0.6B','diver_17':'DIVER 1.7B','bge_0928':'BGE-Reasoner-Embed-0928'}
METHODS={'first':'First chunk','maxp':'Full-document MaxP','calibrated':'Full-document MaxP + chunk-count calibration',
         'maxp_prior':'Full-document MaxP + length-domain prior','calibrated_prior':'Full-document MaxP + chunk-count calibration + length-domain prior'}
LEDGER=None
LEDGER_VALUE=None

def config(path):
    c=read(path)
    if set(c['models'])!=set(IDS) or set(c['methods'])!=set(METHODS) or c['calibration_alpha']!=.005:raise ValueError('Incomplete or changed25-condition protocol')
    if c['chunk_tokens']!=512 or c['chunk_overlap']!=128 or c['query_tokens']!=2048:raise ValueError('Changed frozen input budgets')
    for spec in c['models'].values():
        if len(spec['revision'])!=40 or not all(x in '0123456789abcdef' for x in spec['revision']):raise ValueError('Model revision is not immutable')
    return c

def plan(c,a):
    out=[]
    for model in IDS:
        for method in c['methods']:
            out.append({'model':NAMES[model],'repo':c['models'][model]['repo'],'revision':c['models'][model]['revision'],
                'scoring':METHODS[method],'weights':str(Path(a.assets)/'models'/model),
                'index':str(Path(a.run)/'models'/model/'indexes'),
                'valid':str(Path(a.run)/'models'/model/'evaluation/valid'),
                'dev':str(Path(a.run)/'models'/model/'evaluation/dev'),
                'depends_on':['complete exact index','fit first-top30','same-model frozen prior','all25validation verified before Dev'],
                'resource':'One Slurm-allocated A100; no fixed physical GPU ID'})
    return {'status':'planned; no downloads/inference','conditions':out,'expected_results':50,'expected_domain_results':550,
        'expected_trec_rows':3215000,'disk_estimate':'About51GB original weight files plus model-specific vectors/shards/results; inspect actual free space, reserve at least100GB.',
        'prior_runtime':'Python standard library CPU only','dev_gate':'all5models x5methods validated independently and hashes frozen'}

def env(a,gpu=False):
    required={'torch':'2.6.0','transformers':'4.51.3','tokenizers':'0.21.1','numpy':'1.26.4',
              'scipy':'1.13.1','huggingface-hub':'0.30.2','safetensors':'0.5.3','pytrec-eval-terrier':'0.5.11'}
    versions={n:importlib.metadata.version(n) for n in required}
    for n,wanted in required.items():
        if versions[n].split('+')[0]!=wanted:raise ValueError('Dependency mismatch '+n+'='+versions[n])
    value={'packages':versions,'python':platform.python_version(),'platform':platform.platform(),
        'imports':{},'gpu':None,'scope':'Actual environment identity, not quality evidence'}
    import torch,transformers
    value['imports']={'torch':torch.__file__,'transformers':transformers.__file__}
    if gpu:
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU inference must run in an allocated Slurm job')
        if torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise RuntimeError('Expected one allocated A100')
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported; no silent dtype/quantization changes')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        value['gpu']={'name':torch.cuda.get_device_name(0),'bytes':torch.cuda.get_device_properties(0).total_memory,
            'slurm_job':os.environ['SLURM_JOB_ID'],'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),
            'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()}
    return value

def model_config(c,a,model):
    result=dict(c);result['model']=c['models'][model]
    folder=Path(a.assets)/'models'/model;receipt=read(folder/'asset_receipt.json')
    if receipt['spec']!=result['model']:raise ValueError('Wrong model version '+model)
    import hashlib
    catalogue=read(PACKAGE/'docs/retrieval25_model_metadata.json')['models'][model]
    if catalogue['repo']!=result['model']['repo'] or catalogue['revision']!=result['model']['revision']:raise ValueError('Pinned model catalogue mismatch')
    entries=[e for e in catalogue['files'] if '/' not in e['rfilename'] and e['rfilename'].endswith(('.json','.safetensors','.txt','.model','.tiktoken'))]
    if set(receipt['files'])!={e['rfilename'] for e in entries}:raise ValueError('Incomplete pinned model inventory')
    for entry in entries:
        path=folder/entry['rfilename']
        if path.stat().st_size!=entry['size']:raise ValueError('Model file size mismatch')
        if entry.get('lfs'):
            if receipt['files'][entry['rfilename']]!=entry['lfs']['sha256']:raise ValueError('Receipt does not match pinned remote weight')
        else:
            if hashlib.sha1(f'blob {path.stat().st_size}\0'.encode()+path.read_bytes()).hexdigest()!=entry['blobId']:raise ValueError('Tokenizer/config Git blob mismatch')
    for name,wanted in receipt['files'].items():
        if digest(folder/name)!=wanted:raise ValueError('Model artifact hash mismatch '+model+'/'+name)
    result['model_fingerprint']=fingerprint({'model':result['model'],'asset_receipt_sha256':digest(folder/'asset_receipt.json'),
        'encoding_spec':c['encoding_spec'],'document_batch':c['document_batch']})
    return result

def context(c,a):
    root=Path(a.run);root.mkdir(parents=True,exist_ok=True);code=source_hash(PACKAGE)
    signature(root,{'config':c,'source_sha256':code,'data_receipt_sha256':digest(Path(a.data)/'asset_receipt.json'),
        'code_commit':a.code_commit})
    dump(root/'code.json',{'source_sha256':code,'git_commit':a.code_commit,'package':str(PACKAGE)})
    if not (root/'data/data.json').exists():prepare(a.data,c,root/'data')
    else:
        frozen=read(root/'data/data.json')
        for name,wanted in frozen['files'].items():
            if digest(Path(a.data)/name)!=wanted:raise ValueError('Data changed since preflight')
    return root,code

def hardware_cohort(root,runtime):
    gpu={k:runtime['gpu'][k] for k in ('name','driver')}
    gpu['bytes']=runtime['gpu'].get('bytes',0)
    value={'packages':runtime['packages'],'python':runtime['python'],'gpu':gpu}
    signature(Path(root)/'hardware',value)
    return value

def smoke(model,c,data,output,code):
    from retrieval.retrieval25_index import build_index
    from retrieval.retrieval25_search import SearchIndex
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    sample=list(itertools.islice(corpus(Path(data)/'drones/documents.jsonl'),16));ids={d for d,_ in sample};long=[]
    for doc,text in corpus(Path(data)/'drones/documents.jsonl'):
        if doc not in ids and len(model.tokenizer.encode(text,add_special_tokens=False))>512:
            long.append((doc,text))
            if len(long)==4:break
    sample+=long
    file=output/'documents.jsonl';file.write_text(''.join(json.dumps({'doc_id':d,'content':t})+'\n' for d,t in sample),encoding='utf-8')
    build_index(model,c,file,output/'index',code)
    row=max(queries(Path(data)/'drones/benchmark_train.json','drones'),key=lambda r:len(r['query'])+len(r['history']))
    vector,stats=model.encode_query(row);matrix=SearchIndex(output/'index',model.torch);scores=matrix.scores(vector);matrix.numeric(vector,scores,output)
    if int(vector.shape[0])!=int(model.model.config.hidden_size):raise ValueError('Actual embedding dimension differs from pinned model configuration')
    seqs=[model.tokenizer.encode(t,truncation=True,max_length=512) for _,t in sample[:2]]
    batch=model.encode(seqs);single=np.concatenate([model.encode([s]) for s in seqs]);cos=float(np.min(np.sum(batch*single,axis=1)))
    if cos<.999:raise ValueError('Actual batch/single encoding mismatch')
    # Independent official-style pooling of the actual network forward output.
    torch=model.torch;reference=[]
    for seq in seqs:
        batch_in=model.tokenizer.pad({'input_ids':[seq]},padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            v=model.model(**batch_in).last_hidden_state[:,-1].float()
            reference.append(torch.nn.functional.normalize(v,p=2,dim=1).cpu().numpy())
    error=float(np.max(np.abs(np.concatenate(reference)-single)))
    if error>2e-6:raise ValueError('Official-style last-valid-token pooling mismatch')
    dump(output/'passed.json',{'status':'passed','real_train_docs':len(sample),'long_docs':len(long),
        'source_sha256':code,'model_fingerprint':c['model_fingerprint'],
        'tokenizer_protocol':model.tokenizer_protocol,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'model_load_seconds':model.load_seconds,
        'embedding_dim':int(vector.shape[0]),'batch_single_min_cosine':cos,'pooling_max_abs_error':error,
        'query':row['topic'],'tokens':stats,'scope':'Real model tiny-corpus GPU smoke, not full quality or cross-dataset evidence'})
    matrix.close();del matrix;torch.cuda.empty_cache()

def predictions(c,root,modelroot,split,a):
    prior_file=modelroot/'prior.json';qroot=root/'data'
    for method in ('first','maxp','calibrated'):emit_base(modelroot,split,method,modelroot/'predictions'/split/method)
    for source in ('maxp','calibrated'):
        files=exported(modelroot,c,split,source,a.data,qroot,prior_file)
        out=modelroot/'predictions'/split/(source+'_prior')
        if (out/'complete.json').exists():
            rec=read(out/'complete.json')
            if rec['candidate_sha256']!=digest(files/'candidates.jsonl') or rec['prior_sha256']!=digest(prior_file):raise ValueError('Prior output resume mismatch')
            for name,wanted in rec['files'].items():
                if digest(out/name)!=wanted:raise ValueError('Prior TREC corrupted')
        else:prior.apply(prior_file,files/'candidates.jsonl',files/'manifest.json',out,source)
    seal={str(p.relative_to(modelroot)):digest(p) for p in sorted((modelroot/'predictions'/split).rglob('*.trec'))}
    if len(seal)!=55:raise ValueError('Incomplete model split predictions')
    dump(modelroot/'predictions'/split/'SEALED.json',{'split':split,'files':seal,'note':'Predictions sealed before this split labels are parsed for evaluation.'})

def smoke_model(c,a):
    from retrieval.retrieval25_encoder import Diver
    root,code=context(c,a);mc=model_config(c,a,a.model);runtime=env(a,True);hardware_cohort(root,runtime)
    folder=root/'models'/a.model
    with RunLock(folder):
        if (folder/'smoke/passed.json').exists():
            check=read(folder/'smoke/passed.json')
            if check.get('status')!='passed' or check.get('source_sha256')!=code or check.get('model_fingerprint')!=mc['model_fingerprint']:
                raise ValueError('Smoke evidence does not match actual code/model')
            return
        model=Diver(Path(a.assets)/'models'/a.model,mc)
        smoke(model,mc,a.data,folder/'smoke',code)

def valid_model(c,a):
    from retrieval.retrieval25_encoder import Diver
    from retrieval.retrieval25_index import build_index
    from retrieval.retrieval25_search import search
    root,code=context(c,a);name=a.model;modelroot=root/'models'/name
    with RunLock(modelroot):
        mc=model_config(c,a,name);runtime=env(a,True)
        hardware_cohort(root,runtime)
        stable={k:runtime[k] for k in ('packages','python','platform','imports')}
        stable['gpu']={k:runtime['gpu'][k] for k in ('name','driver')}
        stable['gpu']['bytes']=runtime['gpu'].get('bytes',0)
        signature(modelroot/'environment',stable)
        dump(modelroot/'allocations'/(os.environ['SLURM_JOB_ID']+'.json'),runtime)
        if (modelroot/'VALID_COMPLETE.json').exists():
            done=read(modelroot/'VALID_COMPLETE.json')
            if done['source_sha256']!=code or done['code_commit']!=a.code_commit or done['model_fingerprint']!=mc['model_fingerprint']:raise ValueError('Completed validation version mismatch')
            if done['prior_sha256']!=digest(modelroot/'prior.json') or done['summary_sha256']!=digest(modelroot/'evaluation/valid/summary.json'):raise ValueError('Completed validation artifacts changed')
            for d in prior.DOMAINS:
                for method in c['methods']:
                    audit=read(modelroot/'evaluation/valid/audit'/d/(method+'.json'))
                    if digest(modelroot/'predictions/valid'/method/(d+'.trec'))!=audit['trec_sha256']:raise ValueError('Completed prediction changed')
            return
        dump(modelroot/'model_config.json',mc)
        check=read(modelroot/'smoke/passed.json')
        if check.get('status')!='passed' or check.get('source_sha256')!=code or check.get('model_fingerprint')!=mc['model_fingerprint']:raise ValueError('Smoke evidence does not match actual code/model')
        model=Diver(Path(a.assets)/'models'/name,mc);model.torch.cuda.reset_peak_memory_stats()
        allrows=read(root/'data/queries.json')
        for domain in (a.domains or prior.DOMAINS):
            build_index(model,mc,Path(a.data)/domain/'documents.jsonl',modelroot/'indexes'/domain,code)
            for split in ('fit','valid'):search(model,mc,allrows[domain][split],modelroot/'indexes'/domain,modelroot/'search'/domain/split,code,split)
        missing=[d for d in prior.DOMAINS if not (modelroot/'search'/d/'valid/complete.json').exists()]
        if missing:
            dump(modelroot/'PARTIAL.json',{'missing_domains':missing,'dev_allowed':False});return
        fit_export=exported(modelroot,mc,'fit','first',a.data,root/'data')
        path=modelroot/'prior.json'
        if path.exists():
            rec=read(path)
            if rec['model_fingerprint']!=mc['model_fingerprint'] or rec['inputs']['candidates_sha256']!=digest(fit_export/'candidates.jsonl') or rec['inputs']['labels_sha256']!=digest(fit_export/'labels.jsonl'):raise ValueError('Prior changed on resume')
        else:prior.fit(fit_export/'candidates.jsonl',fit_export/'labels.jsonl',fit_export/'manifest.json',path)
        predictions(mc,root,modelroot,'valid',a)
        evaluate(modelroot,'valid',a.data,root/'data',mc,modelroot/'evaluation/valid')
        dump(modelroot/'VALID_COMPLETE.json',{'model':name,'model_fingerprint':mc['model_fingerprint'],
            'environment_sha256':digest(modelroot/'environment/signature.json'),
            'prior_sha256':digest(path),'summary_sha256':digest(modelroot/'evaluation/valid/summary.json'),
            'gpu_peak_allocated_bytes':model.torch.cuda.max_memory_allocated(),'source_sha256':code,
            'code_commit':a.code_commit,'index_files':{d:digest(modelroot/'indexes'/d/'complete.json') for d in prior.DOMAINS}})

def freeze(c,a):
    root,code=context(c,a);models={}
    for name in IDS:
        folder=root/'models'/name;done=read(folder/'VALID_COMPLETE.json')
        from retrieval.retrieval25_index import verify_index
        if done['source_sha256']!=code or done['code_commit']!=a.code_commit:raise ValueError('Validation code mismatch')
        if done['prior_sha256']!=digest(folder/'prior.json') or done['summary_sha256']!=digest(folder/'evaluation/valid/summary.json'):raise ValueError('Validation artifacts changed')
        if done['environment_sha256']!=digest(folder/'environment/signature.json'):raise ValueError('Validation environment changed')
        report=read(folder/'evaluation/valid/summary.json')
        if report['status']!='passed' or set(report['results'])!=set(METHODS):raise ValueError('Incomplete validation conditions')
        for d,sha in done['index_files'].items():
            if digest(folder/'indexes'/d/'complete.json')!=sha:raise ValueError('Index metadata changed')
            verify_index(folder/'indexes'/d)
            numeric=read(folder/'search'/d/'valid/numeric.json')
            if max(numeric['max_abs_errors'].values())>2e-6:raise ValueError('Numeric audit failed')
            for method in c['methods']:
                audit=read(folder/'evaluation/valid/audit'/d/(method+'.json'))
                trec=folder/'predictions/valid'/method/(d+'.trec')
                if audit['status']!='passed' or digest(trec)!=audit['trec_sha256']:raise ValueError('Validation prediction/audit changed')
        models[name]={'validation_complete_sha256':digest(folder/'VALID_COMPLETE.json'),'prior_sha256':digest(folder/'prior.json'),
            'environment_sha256':digest(folder/'environment/signature.json'),
            'index_complete_sha256':done['index_files'],'model_config_sha256':digest(folder/'model_config.json'),
            'validation_summary_sha256':digest(folder/'evaluation/valid/summary.json')}
    value={'schema':'retrieval25-global-freeze-v1','source_sha256':code,'code_commit':a.code_commit,'config':c,
        'data_sha256':digest(root/'data/data.json'),'hardware_sha256':digest(root/'hardware/signature.json'),'models':models,'conditions':[(n,m) for n in IDS for m in c['methods']],
        'valid_conditions':25,'valid_domain_conditions':275,'status':'frozen before Dev prediction'}
    path=root/'GLOBAL_FROZEN.json'
    if path.exists() and read(path)!=value:raise ValueError('Global freeze changed')
    dump(path,value)

def verify_freeze(c,a):
    root,code=context(c,a);frozen=read(root/'GLOBAL_FROZEN.json')
    if frozen['source_sha256']!=code or frozen['config']!=c or frozen['code_commit']!=a.code_commit:raise ValueError('Global protocol/code changed')
    if frozen['data_sha256']!=digest(root/'data/data.json'):raise ValueError('Data seal changed')
    if frozen['hardware_sha256']!=digest(root/'hardware/signature.json'):raise ValueError('Frozen hardware cohort changed')
    for n,rec in frozen['models'].items():
        folder=root/'models'/n
        for key,name in [('prior_sha256','prior.json'),('validation_complete_sha256','VALID_COMPLETE.json'),('model_config_sha256','model_config.json'),('environment_sha256','environment/signature.json')]:
            if digest(folder/name)!=rec[key]:raise ValueError('Frozen model artifacts changed')
    return root,code

def dev_model(c,a):
    from retrieval.retrieval25_encoder import Diver
    from retrieval.retrieval25_search import search
    root,code=verify_freeze(c,a);name=a.model;folder=root/'models'/name
    with RunLock(folder):
        mc=model_config(c,a,name)
        if mc!=read(folder/'model_config.json'):raise ValueError('Actual model/config changed since freeze')
        actual=env(a,True);hardware_cohort(root,actual);previous=read(folder/'environment/signature.json')['spec']
        if {k:actual[k] for k in ('packages','python','platform','imports')}!={k:previous[k] for k in ('packages','python','platform','imports')}:raise ValueError('Environment changed')
        if {k:actual['gpu'][k] for k in ('name','driver')}!={k:previous['gpu'][k] for k in ('name','driver')}:raise ValueError('Hardware changed')
        if (folder/'DEV_COMPLETE.json').exists():
            done=read(folder/'DEV_COMPLETE.json')
            if done['global_freeze_sha256']!=digest(root/'GLOBAL_FROZEN.json') or done['summary_sha256']!=digest(folder/'evaluation/dev/summary.json'):raise ValueError('Completed Dev seal changed')
            for d in prior.DOMAINS:
                for method in c['methods']:
                    audit=read(folder/'evaluation/dev/audit'/d/(method+'.json'))
                    if digest(folder/'predictions/dev'/method/(d+'.trec'))!=audit['trec_sha256']:raise ValueError('Completed Dev predictions changed')
            return
        model=Diver(Path(a.assets)/'models'/name,mc);model.torch.cuda.reset_peak_memory_stats();rows=read(root/'data/queries.json')
        for d in (a.domains or prior.DOMAINS):
            if digest(folder/'indexes'/d/'complete.json')!=read(root/'GLOBAL_FROZEN.json')['models'][name]['index_complete_sha256'][d]:raise ValueError('Index freeze mismatch')
            from retrieval.retrieval25_index import verify_index
            verify_index(folder/'indexes'/d)
            search(model,mc,rows[d]['dev'],folder/'indexes'/d,folder/'search'/d/'dev',code,'dev')
        if any(not (folder/'search'/d/'dev/complete.json').exists() for d in prior.DOMAINS):return
        predictions(mc,root,folder,'dev',a)
        # Only now open Dev qrels: all five conditions for this model have been sealed.
        evaluate(folder,'dev',a.data,root/'data',mc,folder/'evaluation/dev')
        dump(folder/'DEV_COMPLETE.json',{'status':'complete','global_freeze_sha256':digest(root/'GLOBAL_FROZEN.json'),
            'summary_sha256':digest(folder/'evaluation/dev/summary.json'),'gpu_peak_allocated_bytes':model.torch.cuda.max_memory_allocated()})

def summarize(c,a):
    root,_=verify_freeze(c,a);table=[];audits=0
    for n in IDS:
        folder=root/'models'/n;read(folder/'DEV_COMPLETE.json');valid=read(folder/'evaluation/valid/summary.json');dev=read(folder/'evaluation/dev/summary.json')
        docs=[read(folder/'indexes'/d/'complete.json') for d in prior.DOMAINS]
        indexbytes=sum(p.stat().st_size for p in (folder/'indexes').rglob('*') if p.is_file())
        timings=[s['seconds'] for d in prior.DOMAINS for s in read(folder/'search'/d/'dev/complete.json')['stats'][1:]]
        for method in c['methods']:
            row={'model':NAMES[n],'method':METHODS[method],'model_id':n,'method_id':method,
                'valid_turns':valid['results'][method]['queries'],'dev_turns':dev['results'][method]['queries'],'domains':11,'independent_audit':'passed',
                'index_bytes':indexbytes,'index_build_seconds':sum(x['seconds_this_invocation'] for x in docs),
                'warm_query_median_seconds':float(np.median(timings)),'warm_query_p95_seconds':float(np.quantile(timings,.95)),
                'warm_queries_per_second':len(timings)/sum(timings),'prior_fit_seconds':read(folder/'prior.json')['seconds'],
                'gpu_peak_bytes':max(read(folder/'VALID_COMPLETE.json')['gpu_peak_allocated_bytes'],read(folder/'DEV_COMPLETE.json')['gpu_peak_allocated_bytes']),
                'costs_shared_within_model':True,
                'valid_prior_apply_seconds':read(folder/'predictions/valid'/method/'complete.json')['seconds'] if method.endswith('_prior') else 0.,
                'dev_prior_apply_seconds':read(folder/'predictions/dev'/method/'complete.json')['seconds'] if method.endswith('_prior') else 0.,
                'artifacts':str(folder)}
            for split,report in [('valid',valid),('dev',dev)]:
                for metric,value in report['results'][method]['macro'].items():
                    row[split+'_'+metric]=value;row[split+'_delta_vs_maxp_'+metric]=value-report['results']['maxp']['macro'][metric]
                audits+=len(report['results'][method]['domains'])
            table.append(row)
        paired={}
        comparisons=[('maxp','first'),('calibrated','maxp'),('maxp_prior','maxp'),('calibrated_prior','calibrated'),('calibrated_prior','maxp_prior')]
        per=read(folder/'evaluation/dev/per_query.json');rosters=read(root/'data/queries.json')
        for after,before in comparisons:
            by={}
            for d in prior.DOMAINS:
                clusters={}
                for q in rosters[d]['dev']:
                    diff=per[after][d][q['topic']]['ndcg_cut_10']-per[before][d][q['topic']]['ndcg_cut_10']
                    clusters.setdefault(q['conversation'],[]).append(diff)
                by[d]=clusters
            paired[after+'_vs_'+before]={'delta':dev['results'][after]['macro']['ndcg_cut_10']-dev['results'][before]['macro']['ndcg_cut_10'],
                'interval_unadjusted':cluster_interval(by,c['bootstrap_repeats'],c['seed'])}
        paired['complementarity_delta']=(dev['results']['calibrated_prior']['macro']['ndcg_cut_10']-dev['results']['calibrated']['macro']['ndcg_cut_10'])-(dev['results']['maxp_prior']['macro']['ndcg_cut_10']-dev['results']['maxp']['macro']['ndcg_cut_10'])
        dump(folder/'paired_comparisons.json',paired)
    if len(table)!=25 or audits!=550:raise ValueError('Incomplete50reports550domainconditions')
    from retrieval.retrieval25_analysis import analyze
    analyze(root,c,a.data)
    with (root/'RESULTS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    dump(root/'COMPLETE.json',{'status':'complete','conditions':25,'cross_domain_results':50,'domain_conditions':audits,
        'valid_trec_lines':25*100*c['expected']['valid_turns'],'dev_trec_lines':25*100*c['expected']['dev_turns'],'all_independent_audits_passed':True,
        'scope':'Exploratory public Dev retrieval-only experiment; model component comparison, no generative/reranking model or external upload',
        'latency_scope':'Warm query encoding + exact GPU scoring + base ranking; excludes load, index setup, serialization and separately measured prior application.'})

def main():
    global LEDGER,LEDGER_VALUE
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','preflight','model-smoke','model-valid','freeze','model-dev','summarize','all'])
    p.add_argument('--config',default=str(PACKAGE/'configs/retrieval25.json'));p.add_argument('--data',required=True);p.add_argument('--assets',required=True);p.add_argument('--run',required=True)
    p.add_argument('--model',choices=IDS);p.add_argument('--domains',nargs='+',choices=prior.DOMAINS);p.add_argument('--code-commit',required=True)
    a=p.parse_args();c=config(a.config)
    if a.command=='plan':print(json.dumps(plan(c,a),ensure_ascii=False,indent=2));return
    if len(a.code_commit)!=40:raise ValueError('Record actual published code commit')
    LEDGER=Path(a.run)/'ledger'/f'{time.time_ns()}-{os.getpid()}-{a.command}-{a.model or "all"}.json'
    LEDGER_VALUE={'stage':a.command,'model':a.model,'domains':a.domains,'code_commit':a.code_commit,
        'source_sha256':source_hash(PACKAGE),'config_sha256':digest(a.config),'started_unix':time.time(),
        'pid':os.getpid(),'slurm_job':os.getenv('SLURM_JOB_ID'),'command':sys.argv,'state':'started'}
    dump(LEDGER,LEDGER_VALUE)
    if a.command=='preflight':
        root,_=context(c,a);value=env(a,False)
        if a.model:model_config(c,a,a.model)
        dump(root/'preflight.json',value);return
    if a.command in ('model-smoke','model-valid','model-dev') and not a.model:p.error('--model is required')
    if a.command=='model-smoke':smoke_model(c,a)
    elif a.command=='model-valid':valid_model(c,a)
    elif a.command=='freeze':freeze(c,a)
    elif a.command=='model-dev':dev_model(c,a)
    elif a.command=='summarize':summarize(c,a)
    elif a.command=='all':
        failures={}
        for name in IDS:
            a.model=name
            try:valid_model(c,a)
            except Exception as e:
                failures[name]={'type':type(e).__name__,'message':str(e)};dump(Path(a.run)/'validation_failures.json',failures)
        if failures:raise RuntimeError('Independent model validation failures retained; Dev remains blocked: '+str(failures))
        freeze(c,a)
        for name in IDS:a.model=name;dev_model(c,a)
        summarize(c,a)

if __name__=='__main__':
    try:
        main()
        if LEDGER:
            LEDGER_VALUE.update(state='completed',finished_unix=time.time(),exit_code=0);dump(LEDGER,LEDGER_VALUE)
    except Exception as error:
        import traceback
        if LEDGER:
            LEDGER_VALUE.update(state='failed',finished_unix=time.time(),exit_code=1,failure_type=type(error).__name__,failure=str(error));dump(LEDGER,LEDGER_VALUE)
        traceback.print_exc();raise
