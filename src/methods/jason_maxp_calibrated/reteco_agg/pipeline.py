import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
from .core import read,dump,digest,fingerprint,source_hash,signature,RunLock,DOMAINS
from .data import queries,split_rows,corpus,qrels,data_manifest

def config_checked(path):
    c=read(path)
    if c['domains']!=DOMAINS: raise ValueError('Formal config must cover all 11 domains')
    if not c['chunk_tokens']>c['chunk_overlap']>=0 or c['document_batch']<1 or c['score_block']<1: raise ValueError('Bad resource parameters')
    ids=[m['id'] for m in c['methods']]
    if len(ids)!=len(set(ids)) or not {'maxp','first'}<=set(ids): raise ValueError('Invalid methods')
    from .core import scores_for
    for m in c['methods']: scores_for(np.array([[.1,.2,.15,.15,.15,1]],dtype=np.float32),m)
    return c

def preflight(args,c):
    data=Path(args.data);model=Path(args.model)
    receipt=read(data/'asset_receipt.json')
    if receipt['spec']!=c['dataset']: raise ValueError('Wrong data revision')
    needed=[f'{d}/{name}' for d in c['domains'] for name in ['documents.jsonl','benchmark_train.json','qrels_train.txt','benchmark_dev.json','qrels_dev.txt']]
    for name in needed:
        if name not in receipt['files'] or digest(data/name)!=receipt['files'][name]: raise ValueError(f'Data hash mismatch {name}')
    mr=read(model/'asset_receipt.json')
    if mr['spec']!=c['model']: raise ValueError('Wrong model revision')
    for name,sha in mr['files'].items():
        if digest(model/name)!=sha: raise ValueError(f'Model hash mismatch {name}')
    totals={'documents':0,'train_turns':0,'train_conversations':0};splits={};files={}
    for d in c['domains']:
        ids=[x for x,_ in corpus(data/d/'documents.jsonl')];rows=queries(data/d/'benchmark_train.json',d)
        _,dropped=qrels(data/d/'qrels_train.txt',ids,rows)
        splits[d]=split_rows(rows,c['seed'],c['validation_fraction'])
        totals['documents']+=len(ids);totals['train_turns']+=len(rows);totals['train_conversations']+=len({r['conversation'] for r in rows})
    for k,v in totals.items():
        if v!=c['expected_totals'][k]: raise ValueError(f'Unexpected full release total {k}: {v}')
    packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','torch','transformers','tokenizers','huggingface-hub','safetensors','pytrec-eval-terrier']}
    required={'numpy':'1.26.4','scipy':'1.13.1','transformers':'4.51.3','tokenizers':'0.21.1','huggingface-hub':'0.30.2','safetensors':'0.5.3','pytrec-eval-terrier':'0.5.7'}
    for name,version in required.items():
        if packages[name]!=version: raise ValueError(f'Pinned dependency mismatch: {name}={packages[name]}, expected {version}')
    if packages['torch'].split('+')[0]!='2.6.0': raise ValueError('Expected torch 2.6.0')
    report={'totals':totals,'splits':splits,'packages':packages,'python':sys.version,'platform':platform.platform(),
            'data_sha':digest(data/'asset_receipt.json'),'model_sha':digest(model/'asset_receipt.json')}
    if not args.cpu_only:
        import torch
        from .runtime import validate_gpu_policy
        validate_gpu_policy(torch, getattr(args, 'execution_profile', 'school-a100'))
        report['gpu']={'name':torch.cuda.get_device_name(0),'total_bytes':torch.cuda.get_device_properties(0).total_memory,
            'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),'slurm_job':os.getenv('SLURM_JOB_ID'),
            'execution_profile':getattr(args, 'execution_profile', 'school-a100'),
            'torch_cuda':torch.version.cuda,'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True)}
        report['gpu']['driver_version']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    return report

def smoke(model,c,data,out):
    from .index import build_index
    from .search import compute_features
    from .core import rank,scores_for
    # Actual train text, deterministic unlabeled corpus subset; NOT a benchmark score.
    import itertools,json
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    sample=list(itertools.islice(corpus(Path(data)/'drones/documents.jsonl'),16))
    existing={d for d,_ in sample};long_examples=[]
    for doc,text in corpus(Path(data)/'drones/documents.jsonl'):
        if doc not in existing and len(model.tokenizer.encode(text,add_special_tokens=False))>c['chunk_tokens']:
            long_examples.append((doc,text))
            if len(long_examples)==4:break
    sample+=long_examples
    path=out/'documents.jsonl'
    path.write_text(''.join(json.dumps({'doc_id':d,'content':t})+'\n' for d,t in sample),encoding='utf-8')
    build_index(model,c,path,out/'index','smoke-'+source_hash(Path(__file__).resolve().parents[1]))
    rows=queries(Path(data)/'drones/benchmark_train.json','drones')
    row=max(rows,key=lambda r:len(r['query'])+len(r['history']))
    vector,stats=model.encode_query(row)
    gpu=compute_features(out/'index',vector,c['score_block'],model.torch)
    cpu=compute_features(out/'index',vector,c['score_block'])
    error=float(np.max(np.abs(cpu-gpu)))
    if error>2e-6: raise ValueError('Smoke CPU/CUDA scoring mismatch')
    # Exercise padding and actual BF16 batch path before spending hours on encoding.
    chosen=(long_examples[:1]+sample[:1]) if long_examples else sample[:2]
    texts=[model.tokenizer.encode(t,truncation=True,max_length=c['chunk_tokens']) for _,t in chosen]
    together=model.encode(texts);single=np.concatenate([model.encode([s]) for s in texts])
    cos=np.sum(together*single,axis=1)
    if float(cos.min())<.999: raise ValueError('Batch/single encoder cosine below .999')
    for m in c['methods']: rank(scores_for(gpu,m),[d for d,_ in sample])
    dump(out/'passed.json',{'status':'passed','real_train_query':row['topic'],'corpus_docs':len(sample),
        'cpu_cuda_max_error':error,'batch_single_min_cosine':float(cos.min()),'tokens':stats,'long_documents_included':len(long_examples),
        'scope':'Real DIVER GPU smoke on tiny corpus; not full-corpus quality evidence'})

def run(args,c):
    from .model import Diver
    from .index import build_index
    from .search import search_rows
    from .evaluate import evaluate,select_method
    root=Path(args.output);package=Path(__file__).resolve().parents[1];code=source_hash(package)
    root.mkdir(parents=True,exist_ok=True)
    with RunLock(root):
        signature(root,{'config':c,'code_sha':code,'data':digest(Path(args.data)/'asset_receipt.json'),
                        'model':digest(Path(args.model)/'asset_receipt.json')})
        report=preflight(args,c);dump(root/'preflight.json',report)
        environment={'packages':report.get('packages'),'python':report.get('python'),'platform':report.get('platform'),
            'gpu':{k:report.get('gpu',{}).get(k) for k in ('name','torch_cuda','driver_version')}}
        signature(root/'environment',environment)
        if args.command=='preflight': return
        model=Diver(args.model,c)
        smoke(model,c,args.data,root/'smoke')
        if args.command=='smoke': return
        train={d:queries(Path(args.data)/d/'benchmark_train.json',d) for d in c['domains']}
        valid={d:[r for r in rows if r['topic'] in set(report['splits'][d]['valid'])] for d,rows in train.items()}
        for d in c['domains']:
            build_index(model,c,Path(args.data)/d/'documents.jsonl',root/'indexes'/d,code)
            search_rows(model,c,valid[d],root/'indexes'/d,root/'features'/d/'valid',code)
        summary=evaluate(c,valid,args.data,root/'indexes',root/'features',root/'validation','valid',c['methods'])
        selected=select_method(c,summary)
        frozen={'config':c,'config_sha':fingerprint(c),'code_sha':code,'selection':selected,
            'validation_summary_sha':digest(root/'validation/summary.json'),
            'data_manifest':data_manifest(args.data,c['domains'],['train']),
            'feature_signatures':{d:digest(root/'features'/d/'valid/complete.json') for d in c['domains']}}
        path=root/'frozen.json'
        if path.exists() and read(path)!=frozen: raise ValueError('Frozen selection changed; use a new run root')
        dump(path,frozen)
        dev={d:queries(Path(args.data)/d/'benchmark_dev.json',d) for d in c['domains']}
        for key,actual in [('dev_turns',sum(map(len,dev.values()))),('dev_conversations',sum(len({r['conversation'] for r in rows}) for rows in dev.values()))]:
            if actual!=c['expected_totals'][key]: raise ValueError('Unexpected dev denominator')
        names=list(dict.fromkeys(['first','maxp',selected['selected']['id']]+[m['id'] for m in selected['families'].values()]))
        methods=[next(m for m in c['methods'] if m['id']==name) for name in names]
        for d,rows in dev.items(): search_rows(model,c,rows,root/'indexes'/d,root/'features'/d/'dev',code)
        final=evaluate(c,dev,args.data,root/'indexes',root/'features',root/'dev','dev',methods)
        times={split:{d:[v['seconds'] for v in read(root/'features'/d/split/'complete.json')['stats'].values()] for d in c['domains']} for split in ('valid','dev')}
        dump(root/'timing.json',{'feature_extraction_seconds':times,'definition':'shared encoding + full-corpus features, warm; excludes model load, index setup and variant CPU evaluation'})
        dump(root/'COMPLETE.json',{'status':'complete','selected':selected,'code_sha':code,'frozen_sha':digest(path),
            'dev_report_sha':digest(root/'dev/summary.json'),'dev_turns':sum(map(len,dev.values())),
            'gpu_peak_allocated_bytes':model.torch.cuda.max_memory_allocated(),'time':time.time()})

def main():
    p=argparse.ArgumentParser(description='Controlled full-corpus DIVER aggregation. Does not submit jobs.')
    p.add_argument('command',choices=['preflight','smoke','run'])
    p.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'configs/experiment.json'))
    p.add_argument('--data',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    p.add_argument('--execution-profile',choices=['school-a100','single-gpu'],default='school-a100',
                   help='Default requires Slurm A100; single-gpu is explicit opt-in for an already authorized teammate allocation.')
    p.add_argument('--cpu-only',action='store_true',help='preflight only; never enables CPU formal inference')
    a=p.parse_args()
    if a.cpu_only and a.command!='preflight': p.error('--cpu-only is limited to preflight')
    c=config_checked(a.config)
    try: run(a,c)
    except FileExistsError:
        # A concurrent caller must not overwrite the active job's failure record.
        raise
    except Exception as e:
        dump(Path(a.output)/'last_failure.json',{'type':type(e).__name__,'message':str(e),'argv':sys.argv,'time':time.time()})
        raise
if __name__=='__main__': main()
