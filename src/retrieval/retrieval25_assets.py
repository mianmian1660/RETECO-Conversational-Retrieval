"""Explicit server-only fetch of the five pinned retrievers; no generative model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.retrieval25 import read,dump,digest

def fetch_model(spec,dest):
    from huggingface_hub import HfApi,hf_hub_download
    from huggingface_hub.hf_api import RepoFile
    api=HfApi();dest=Path(dest);records={}
    for entry in api.list_repo_tree(spec['repo'],revision=spec['revision'],recursive=True):
        if not isinstance(entry,RepoFile) or '/' in entry.path:continue
        if not entry.path.endswith(('.json','.safetensors','.txt','.model','.tiktoken')):continue
        path=Path(hf_hub_download(spec['repo'],entry.path,revision=spec['revision'],local_dir=dest))
        if path.stat().st_size!=entry.size:raise ValueError('Remote size mismatch')
        if entry.lfs:
            expected=entry.lfs.sha256 if hasattr(entry.lfs,'sha256') else entry.lfs['sha256']
            if digest(path)!=expected:raise ValueError('Remote weight SHA mismatch')
        else:
            h=hashlib.sha1(f'blob {path.stat().st_size}\0'.encode());h.update(path.read_bytes())
            if h.hexdigest()!=entry.blob_id:raise ValueError('Remote metadata Git-blob mismatch')
        records[entry.path]=digest(path);print('VERIFIED',spec['repo'],entry.path,flush=True)
    if not any(n.endswith('.safetensors') for n in records):raise ValueError('No safe model weights')
    dump(dest/'asset_receipt.json',{'spec':spec,'files':records,'verification':'fixed-revision LFS SHA256/Git blob SHA1'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--root',required=True);p.add_argument('--model',required=True)
    a=p.parse_args();c=read(a.config);spec=c['models'][a.model]
    fetch_model(spec,Path(a.root)/'models'/a.model)

if __name__=='__main__':main()
