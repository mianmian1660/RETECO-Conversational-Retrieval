"""Explicit preparation command. Never called implicitly by a Slurm GPU job."""
import argparse
import hashlib
import os
from pathlib import Path
from .core import read,dump,digest

def verify_remote(local,entry):
    if local.stat().st_size!=entry.size: raise ValueError(f'Remote size mismatch {local}')
    lfs=getattr(entry,'lfs',None)
    if lfs:
        expected=lfs.sha256 if hasattr(lfs,'sha256') else lfs['sha256']
        if digest(local)!=expected: raise ValueError(f'Remote LFS SHA mismatch {local}')
    else:
        h=hashlib.sha1(f'blob {local.stat().st_size}\0'.encode())
        with local.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=entry.blob_id: raise ValueError(f'Remote Git blob mismatch {local}')

def prepare(root,config):
    from huggingface_hub import HfApi,hf_hub_download
    from huggingface_hub.hf_api import RepoFile
    root=Path(root).resolve();api=HfApi()
    data=root/'data/track2_recor';model=root/'models/diver'
    needed={f'track2_recor/{d}/{name}' for d in config['domains'] for name in
            ('documents.jsonl','benchmark_train.json','qrels_train.txt','benchmark_dev.json','qrels_dev.txt')}
    for spec,kind,destination in [(config['dataset'],'dataset',root/'data'),(config['model'],'model',model)]:
        files=list(api.list_repo_tree(spec['repo'],revision=spec['revision'],repo_type=kind,recursive=True))
        files=[x for x in files if isinstance(x,RepoFile)]
        if kind=='dataset': files=[x for x in files if x.path in needed]
        else:
            files=[x for x in files if x.path.endswith(('.json','.safetensors','.txt','.model','.tiktoken')) and '/' not in x.path]
            if not any(x.path.endswith('.safetensors') for x in files): raise ValueError('No safe model weights')
        if kind=='dataset' and {x.path for x in files}!=needed: raise ValueError('Missing pinned data files')
        receipt={}
        for entry in files:
            local=Path(hf_hub_download(spec['repo'],entry.path,repo_type=kind,revision=spec['revision'],local_dir=destination))
            verify_remote(local,entry)
            name=str(local.relative_to(data if kind=='dataset' else model)).replace('\\','/')
            receipt[name]=digest(local);print(f'VERIFIED {kind} {name}',flush=True)
        target=data if kind=='dataset' else model
        dump(target/'asset_receipt.json',{'spec':spec,'files':receipt,'remote_verification':'LFS SHA256 or Git blob SHA1 at fixed revision'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    root=Path(a.root).resolve();os.environ.setdefault('HF_HOME',str(root/'.cache/huggingface'))
    prepare(root,read(a.config))
if __name__=='__main__':main()
