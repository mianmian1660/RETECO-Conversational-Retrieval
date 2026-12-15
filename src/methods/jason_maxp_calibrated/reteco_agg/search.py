from pathlib import Path
import time
import numpy as np
from .core import atomic_array, digest, dump, read, fingerprint, finish_features, signature

def reduce_block(first,best,second,seen,parents,orders,scores):
    """Vectorized segmented top-two, including a parent split across scoring blocks."""
    if not np.isfinite(scores).all(): raise ValueError('Nonfinite similarity')
    mask = orders==0; first[parents[mask]]=scores[mask]
    # Stable grouping then descending score within each parent.
    idx=np.lexsort((-scores,parents)); p=parents[idx]; values=scores[idx]
    begin=np.r_[0,np.flatnonzero(p[1:]!=p[:-1])+1]; sizes=np.diff(np.r_[begin,len(p)])
    unique=p[begin]; top=values[begin]
    runner=np.where(sizes>1,values[np.minimum(begin+1,len(values)-1)],-np.inf)
    pool=np.column_stack([best[unique],second[unique],top,runner]); pool.sort(axis=1)
    best[unique]=pool[:,-1];second[unique]=pool[:,-2];seen[unique]+=sizes

def compute_features(index, vector, block_size=2048, torch=None):
    index=Path(index); docs=read(index/'documents.json'); n=len(docs['ids'])
    v=np.load(index/'vectors.npy',mmap_mode='r'); parents=np.load(index/'parents.npy',mmap_mode='r'); orders=np.load(index/'orders.npy',mmap_mode='r')
    first=np.full(n,np.nan,dtype=np.float32);best=np.full(n,-np.inf,dtype=np.float32);second=best.copy();seen=np.zeros(n,dtype=np.int64)
    query=torch.from_numpy(vector.astype(np.float32)).to('cuda') if torch else None
    sums=[np.zeros(n,dtype=np.float64),np.zeros(n,dtype=np.float64)]
    for b in range(0,len(v),block_size):
        matrix=np.asarray(v[b:b+block_size],dtype=np.float32)
        if torch:
            with torch.inference_mode(): scores=torch.mv(torch.from_numpy(matrix).to('cuda'),query).cpu().numpy()
        else: scores=matrix@vector.astype(np.float32)
        for acc,temp in zip(sums,(.05,.1)):
            np.add.at(acc,parents[b:b+block_size],np.exp(scores.astype(np.float64)/temp))
        reduce_block(first,best,second,seen,parents[b:b+block_size],orders[b:b+block_size],scores)
    if not np.array_equal(seen,docs['chunks_per_doc']): raise ValueError('Incomplete full-corpus scoring')
    basic=finish_features(first,best,second,seen)
    normalized_lse=[temp*(np.log(acc)-np.log(seen)) for temp,acc in zip((.05,.1),sums)]
    result=np.column_stack([basic,*normalized_lse,np.log2(seen)]).astype(np.float32)
    if not np.isfinite(result).all(): raise ValueError('Invalid soft aggregation')
    return result

def search_rows(model,config,rows,index,out,code_sha):
    out=Path(out); fp=signature(out,{'code_sha':code_sha,'index':digest(Path(index)/'complete.json'),
        'rows':fingerprint(rows),'query_tokens':config['query_tokens'],'score_block':config['score_block'], 'backend':'cuda_fp32'})
    records={}; stats={}; numeric=None
    for i,row in enumerate(rows):
        path=out/f'query-{i:06d}.npz'; done=path.with_suffix('.json')
        if done.exists():
            rec=read(done)
            if rec['fingerprint']!=fp or rec['topic']!=row['topic'] or digest(path)!=rec['sha256']: raise ValueError('Query checkpoint mismatch')
        else:
            model.torch.cuda.synchronize();start=time.perf_counter()
            vector,token_stats=model.encode_query(row)
            features=compute_features(index,vector,config['score_block'],model.torch)
            model.torch.cuda.synchronize();seconds=time.perf_counter()-start
            atomic_array(path,features=features,vector=vector)
            rec={'fingerprint':fp,'topic':row['topic'],'sha256':digest(path),'seconds':seconds,'tokens':token_stats}
            if i==0:
                ref=compute_features(index,vector,config['score_block'],None)
                error=float(np.max(np.abs(features-ref)))
                if error>2e-6: raise ValueError(f'CPU/CUDA feature difference {error}')
                numeric={'max_abs_error':error,'atol':2e-6,'topic':row['topic']}
                # Require original and MaxP top-100 agreement, not only score tolerance.
                for col in (0,1):
                    if not np.array_equal(np.argsort(-features[:,col],kind='stable')[:100],np.argsort(-ref[:,col],kind='stable')[:100]):
                        raise ValueError('CPU/CUDA top-100 order mismatch; inspect ties before full run')
                dump(out/'numeric.json',numeric)
            dump(done,rec)
        records[row['topic']]={'path':path.name,'sha256':rec['sha256']};stats[row['topic']]=rec
        if (i+1)%16==0 or i==0 or i==len(rows)-1: print(f'SEARCH {out.parent.name}/{out.name}: {i+1}/{len(rows)}',flush=True)
    if not (out/'numeric.json').exists(): raise ValueError('Missing first-query numeric verification')
    dump(out/'complete.json',{'fingerprint':fp,'queries':records,'stats':stats,'complete':True})
