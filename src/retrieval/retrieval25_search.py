"""Exact same-domain full-corpus scoring, model-specific indices, sealed query checkpoints."""
from pathlib import Path
import time
import numpy as np
from common.retrieval25 import read,dump,digest,signature,fingerprint,rank,atomic_array

class SearchIndex:
    def close(self):
        self.matrix=None;self.first=None
        for name in ('vectors','parents','orders'):
            value=getattr(self,name,None)
            if getattr(value,'_mmap',None) is not None:value._mmap.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def __init__(self,path,torch=None):
        self.path=Path(path);self.docs=read(self.path/'documents.json');self.ids=self.docs['ids']
        self.vectors=np.load(self.path/'vectors.npy',mmap_mode='r')
        self.parents=np.load(self.path/'parents.npy',mmap_mode='r')
        self.orders=np.load(self.path/'orders.npy',mmap_mode='r')
        self.starts=np.flatnonzero(self.orders==0)
        if len(self.starts)!=len(self.ids) or not np.array_equal(self.parents[self.starts],np.arange(len(self.ids))):raise ValueError('Invalid first-block mapping')
        self.torch=torch;self.matrix=None;self.first=None
        if torch:
            # Resource choice does not change the frozen scoring dtype or corpus scope.
            free,_=torch.cuda.mem_get_info();need=int(self.vectors.size)*4
            if need<free*.45:
                self.matrix=torch.from_numpy(np.asarray(self.vectors,dtype=np.float32)).to('cuda')
                self.first=self.matrix.index_select(0,torch.from_numpy(self.starts).to('cuda'))

    def dot(self,vector,first_only=False):
        v=np.asarray(vector,dtype=np.float32)
        if v.shape!=(self.vectors.shape[1],) or not np.isfinite(v).all():raise ValueError('Wrong query vector')
        if self.matrix is not None:
            with self.torch.inference_mode():out=self.torch.mv(self.first if first_only else self.matrix,self.torch.from_numpy(v).to('cuda')).cpu().numpy()
        else:
            count=len(self.ids) if first_only else len(self.vectors);out=np.empty(count,dtype=np.float32)
            for b in range(0,count,2048):
                block=np.asarray(self.vectors[self.starts[b:b+2048]] if first_only else self.vectors[b:b+2048],dtype=np.float32)
                if self.torch:
                    with self.torch.inference_mode():out[b:b+len(block)]=self.torch.mv(self.torch.from_numpy(block).to('cuda'),self.torch.from_numpy(v).to('cuda')).cpu().numpy()
                else:out[b:b+len(block)]=block@v
        if not np.isfinite(out).all():raise ValueError('Nonfinite full-corpus score')
        return out

    def scores(self,vector):
        raw=self.dot(vector);first=raw[self.starts];best=np.maximum.reduceat(raw,self.starts)
        counts=np.asarray(self.docs['chunks_per_doc'],dtype=np.float64)
        if np.any(counts<1):raise ValueError('Invalid chunk count')
        return {'first':first,'maxp':best,'calibrated':best.astype(np.float64)+.005*np.log2(counts)}

    def numeric(self,vector,actual,out):
        cpu=SearchIndex(self.path,None);ref=cpu.scores(vector)
        errors={k:float(np.max(np.abs(actual[k]-ref[k]))) for k in actual}
        if max(errors.values())>2e-6:raise ValueError('CPU/GPU full-corpus error exceeds2e-6')
        orders={k:int(np.sum(np.argsort(-actual[k],kind='stable')[:100]!=np.argsort(-ref[k],kind='stable')[:100])) for k in actual}
        atomic_array(Path(out)/'numeric-reference.npz',vector=vector,**{'gpu_'+k:v for k,v in actual.items()},**{'cpu_'+k:v for k,v in ref.items()})
        cpu.close()
        dump(Path(out)/'numeric.json',{'atol':2e-6,'max_abs_errors':errors,'top100_position_differences':orders,
            'scope':'First validation query, complete same-domain saved FP16 vectors scored FP32 on CPU/GPU; numerical ties recorded.'})

def search(model,config,rows,index,output,code,split):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    fp=signature(output,{'model':config['model'],'code':code,'index':digest(Path(index)/'complete.json'),
        'rows':fingerprint(rows),'encoding_spec':config['encoding_spec'],'split':split,'calibration':'FP64 .005log2(raw integer count)'})
    matrix=SearchIndex(index,model.torch);records={};stats=[]
    for i,row in enumerate(rows):
        file=output/f'query-{i:06d}.json'
        if file.exists():
            seal=file.with_suffix('.receipt.json')
            if not seal.is_file() or read(seal).get('sha256')!=digest(file):raise ValueError('Unsealed/corrupt query checkpoint')
            value=read(file)
            if value['fingerprint']!=fp or value['topic']!=row['topic']:raise ValueError('Query resume mismatch')
        else:
            model.torch.cuda.synchronize();start=time.perf_counter();vector,tokens=model.encode_query(row)
            arrays={'first':matrix.dot(vector,True)} if split=='fit' else matrix.scores(vector)
            if split=='valid' and i==0:matrix.numeric(vector,arrays,output)
            top={k:rank(v,matrix.ids,30 if split=='fit' else 100) for k,v in arrays.items()}
            model.torch.cuda.synchronize()
            value={'fingerprint':fp,'topic':row['topic'],'conversation':row['conversation'],'domain':row['domain'],
                'rankings':top,'seconds':time.perf_counter()-start,'tokens':tokens,
                'model_fingerprint':config['model_fingerprint']}
            dump(file,value)
            dump(file.with_suffix('.receipt.json'),{'sha256':digest(file),'fingerprint':fp})
        records[row['topic']]={'file':file.name,'sha256':digest(file)};stats.append({'seconds':value['seconds'],'tokens':value['tokens']})
        if i%32==0 or i+1==len(rows):print('SEARCH',config['model']['repo'],row['domain'],split,i+1,len(rows),flush=True)
    if split=='valid' and not (output/'numeric.json').is_file():raise ValueError('Missing independent numeric check')
    dump(output/'complete.json',{'fingerprint':fp,'queries':records,'stats':stats,'split':split})
    matrix.close();del matrix
    model.torch.cuda.empty_cache()
