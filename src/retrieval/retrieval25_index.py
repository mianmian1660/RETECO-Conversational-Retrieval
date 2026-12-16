from pathlib import Path
import itertools
import time
import numpy as np
from common.retrieval25 import atomic_array, digest, dump, read, signature, windows, fingerprint
from retrieval.retrieval25_data import corpus
from common.retrieval25_tokens import with_special_tokens

def build_index(model, config, data_file, out, code_sha):
    out = Path(out)
    fp = signature(out, {'code_sha': code_sha, 'corpus_sha': digest(data_file), 'model': config['model'],
        'chunk_tokens': config['chunk_tokens'], 'chunk_overlap': config['chunk_overlap'],
        'batch': config['document_batch'], 'shard_size': config['documents_per_shard'], 'storage': 'float16',
        'encoding_spec':config['encoding_spec'],'model_receipt_sha':model.receipt_sha})
    if (out/'complete.json').exists():
        verify_index(out); return read(out/'complete.json')
    ids = []; shards = []; counts = []; lengths = []; n = config['documents_per_shard']
    tok = model.tokenizer; capacity = config['chunk_tokens']-tok.num_special_tokens_to_add(False)
    iterator = iter(corpus(data_file)); start = time.perf_counter()
    while True:
        docs = list(itertools.islice(iterator,n))
        if not docs: break
        begin = len(ids); ids.extend(d for d,_ in docs)
        path = out/f'shard-{begin:07d}.npz'; done = path.with_suffix('.json')
        sequences = []; parents = []; orders = []; slices = []
        for i, (_,text) in enumerate(docs,begin):
            tokens = tok.encode(text,add_special_tokens=False); spans = list(windows(len(tokens),capacity,config['chunk_overlap']))
            lengths.append(len(tokens)); counts.append(len(spans))
            for number,(b,e) in enumerate(spans):
                seq = with_special_tokens(tok,tokens[b:e])
                if not seq: raise ValueError(f'Empty document cannot be encoded; explicit handling required: {data_file} doc={docs[i-begin][0]}')
                if number == 0 and seq != tok(text,truncation=True,max_length=config['chunk_tokens'])['input_ids']:
                    raise ValueError('First chunk differs from original tokenizer truncation')
                sequences.append(seq); parents.append(i); orders.append(number); slices.append((b,e))
        token_sha = fingerprint(sequences)
        if done.exists():
            rec = read(done)
            if rec['fingerprint'] != fp or rec['token_sha'] != token_sha or rec['sha256'] != digest(path):
                raise ValueError(f'Shard resume mismatch {path}')
        else:
            tick = time.perf_counter(); parts = []; batch = config['document_batch']
            for b in range(0,len(sequences),batch): parts.append(model.encode(sequences[b:b+batch]).astype(np.float16))
            vectors = np.concatenate(parts)
            atomic_array(path,vectors=vectors,parents=np.asarray(parents,dtype=np.int64),orders=np.asarray(orders,dtype=np.int32),spans=np.asarray(slices,dtype=np.int64))
            rec = {'fingerprint':fp,'token_sha':token_sha,'sha256':digest(path),'chunks':len(sequences),
                   'begin':begin,'end':len(ids),'seconds':time.perf_counter()-tick}
            dump(done,rec)
        shards.append(rec); print(f'INDEX {Path(data_file).parent.name}: {len(ids)} documents',flush=True)
    if not ids: raise ValueError('Empty corpus')
    total = sum(s['chunks'] for s in shards)
    with np.load(out/'shard-0000000.npz') as a: dim = a['vectors'].shape[1]
    # Canonical uncompressed mmap index: streams shards; no full-domain FP32 GPU allocation.
    arrays = {name:np.lib.format.open_memmap(out/(name+'.partial.npy'),mode='w+',dtype=dtype,shape=shape)
              for name,dtype,shape in [('vectors',np.float16,(total,dim)),('parents',np.int64,(total,)),('orders',np.int32,(total,)),('spans',np.int64,(total,2))]}
    offset = 0
    for rec in shards:
        with np.load(out/f"shard-{rec['begin']:07d}.npz") as a:
            end = offset+rec['chunks']
            for name in arrays: arrays[name][offset:end] = a[name]
            offset = end
    for name,arr in arrays.items(): arr.flush()
    del arr; arrays.clear()
    for name in ('vectors','parents','orders','spans'): (out/(name+'.partial.npy')).replace(out/(name+'.npy'))
    dump(out/'documents.json',{'ids':ids,'chunks_per_doc':counts,'token_lengths':lengths})
    rec = {'fingerprint':fp,'documents':len(ids),'chunks':total,'dim':dim,'seconds_this_invocation':time.perf_counter()-start,
           'content_capacity':capacity,'overlap':config['chunk_overlap'],'span_definition':'[begin,end) in untruncated content tokens, excluding special tokens',
           'files':{p.name:digest(p) for p in [out/'vectors.npy',out/'parents.npy',out/'orders.npy',out/'spans.npy',out/'documents.json']}}
    dump(out/'complete.json',rec); verify_index(out); return rec

def verify_index(out):
    out = Path(out); rec = read(out/'complete.json')
    for name,sha in rec['files'].items():
        if digest(out/name) != sha: raise ValueError(f'Index hash mismatch {name}')
    v = np.load(out/'vectors.npy',mmap_mode='r'); p = np.load(out/'parents.npy',mmap_mode='r'); o = np.load(out/'orders.npy',mmap_mode='r')
    docs = read(out/'documents.json'); ids = docs['ids']
    if v.shape != (rec['chunks'],rec['dim']) or len(p)!=len(o) or len(p)!=len(v): raise ValueError('Index shape mismatch')
    if len(ids)!=rec['documents'] or len(ids)!=len(set(ids)): raise ValueError('Bad document IDs')
    if p.min()!=0 or p.max()!=len(ids)-1 or np.any(np.diff(p)<0): raise ValueError('Bad parent ordering')
    if not np.array_equal(np.bincount(p,minlength=len(ids)),docs['chunks_per_doc']): raise ValueError('Missing chunks')
    first = np.r_[True,p[1:]!=p[:-1]]
    if not np.array_equal(p[first],np.arange(len(ids))) or np.any(o[first]!=0): raise ValueError('Missing first chunk')
    spans=np.load(out/'spans.npy',mmap_mode='r');lengths=np.asarray(docs['token_lengths'],dtype=np.int64)
    if spans.shape!=(len(p),2) or len(lengths)!=len(ids) or np.any(lengths<0):raise ValueError('Bad stored token spans/lengths')
    start=o.astype(np.int64)*(rec['content_capacity']-rec['overlap'])
    if not np.array_equal(spans[:,0],start) or not np.array_equal(spans[:,1],np.minimum(lengths[p],start+rec['content_capacity'])):
        raise ValueError('Token slice boundaries differ from frozen chunk protocol')
    expected=np.maximum(1,1+np.ceil(np.maximum(0,lengths-rec['content_capacity'])/(rec['content_capacity']-rec['overlap'])).astype(np.int64))
    if not np.array_equal(expected,docs['chunks_per_doc']):raise ValueError('Full content coverage mismatch')
    for b in range(0,len(v),8192):
        block=v[b:b+8192].astype(np.float32)
        if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block,axis=1),1,atol=.003): raise ValueError('Bad normalized vectors')
    return rec
