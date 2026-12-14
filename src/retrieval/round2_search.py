"""Exact old-index retrieval and parent scatter-max; no qrels input."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import os
import time
import numpy as np
from common.base import REPO, config, dump, fingerprint, ranked, require_gpu, sha, write_run
from common.round2 import CONFIG, settings, root, rows_for, keep, query_tokens, render
from methods.neural import gpu_modules, load_index, ensure_signature, query_ids, DIVER_PREFIX
from retrieval.round2_chunks import encode_ids


def retrieve(a):
    require_gpu(root(), 'round2-search')
    torch, tok, model, load_seconds = gpu_modules('diver')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    for domain in a.domains or config()['domains']:
        ids, matrix, old_fp = load_index(REPO/settings()['old_root'],domain,'diver')
        chunks, parents = None, None
        index_fp = old_fp
        if a.index=='chunks':
            folder=root()/'indexes'/domain
            complete=json.loads((folder/'complete.json').read_text())
            assert complete['old_fingerprint']==old_fp and complete['coverage']==1.0
            mapping=json.loads((folder/'extra.mapping.json').read_text())
            assert sha(folder/'extra.mapping.json')==complete['mapping_sha']
            arrays=[]
            for shard in complete['shards']:
                path=folder/f'extra-{shard["begin"]:07d}.npy'
                assert sha(path)==shard['sha256']
                arrays.append(np.load(path))
            chunks=np.concatenate(arrays) if arrays else np.empty((0,matrix.shape[1]),dtype=np.float16)
            parents=np.asarray([m['parent'] for m in mapping],dtype=np.int64)
            assert chunks.shape[0]==len(parents)==complete['extra_chunks']
            index_fp=complete['fingerprint']
        setup_start=time.perf_counter()
        document_matrix=torch.from_numpy(matrix.astype(np.float32)).to('cuda') if a.backend=='cuda' else None
        extra_matrix=torch.from_numpy(chunks.astype(np.float32)).to('cuda') if a.backend=='cuda' and chunks is not None and len(chunks) else None
        parent_tensor=torch.from_numpy(parents).to('cuda') if a.backend=='cuda' and parents is not None else None
        torch.cuda.synchronize()
        matrix_setup_seconds=time.perf_counter()-setup_start
        rows=rows_for(domain,a.split)
        for method in a.methods:
            if method=='baseline':
                generated=None
            else:
                source=root()/'candidates'/domain/a.split/(method+'.json')
                payload=json.loads(source.read_text())
                assert payload['complete']
                generated=payload['rows']
            modes=['append'] if method=='baseline' else a.modes
            for mode in modes:
                name=('n01' if a.index=='chunks' else 'baseline') if method=='baseline' else method+'_'+mode+('_chunks' if a.index=='chunks' else '')
                name+=a.output_suffix
                path=root()/domain/a.split/(name+'.trec')
                spec={'config_sha':sha(CONFIG),'inputs_sha':fingerprint(rows),'method':method,'mode':mode,
                      'index_fp':index_fp,'backend':a.backend,'generation_sha':None if generated is None else sha(source),
                      'source_sha':sha(Path(__file__)),'query_source_sha':sha(REPO/'src/common/round2.py')}
                fp=ensure_signature(path.with_suffix('.signature.json'),spec)
                checkpoint=path.with_suffix('.checkpoint.json')
                state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'fingerprint':fp,'run':{},'stats':{},'times':{}}
                assert state['fingerprint']==fp
                numeric_check=None
                for row in rows:
                    if row['topic'] in state['run']:
                        continue
                    torch.cuda.synchronize()
                    tick=time.perf_counter()
                    action=keep() if generated is None else generated[row['topic']]['action']
                    token_ids,stats=query_tokens(tok,row,action,mode)
                    stats.update(input_token_ids=token_ids, actual_input=tok.decode(token_ids,skip_special_tokens=False),
                        requested_input=render(row,action,mode), input_sha=fingerprint(token_ids), action=action)
                    # Query vectors stay FP32 as in original; encode_ids stores document FP16, so do not use it here.
                    from methods.neural import padded_ids
                    batch=padded_ids(tok,[token_ids])
                    torch.cuda.synchronize()
                    with torch.inference_mode():
                        hidden=model(**batch).last_hidden_state
                        vector_tensor=torch.nn.functional.normalize(hidden[:,-1].float(),dim=-1)[0]
                        if a.backend=='cuda':
                            scores_tensor=torch.mv(document_matrix,vector_tensor)
                            if extra_matrix is not None:
                                scores_tensor.scatter_reduce_(0,parent_tensor,torch.mv(extra_matrix,vector_tensor),reduce='amax',include_self=True)
                            scores=scores_tensor.cpu().numpy()
                        else:
                            vector=vector_tensor.cpu().numpy()
                            scores=np.concatenate([matrix[b:b+8192].astype(np.float32)@vector for b in range(0,len(ids),8192)])
                            if chunks is not None:
                                extra=np.concatenate([chunks[b:b+8192].astype(np.float32)@vector for b in range(0,len(chunks),8192)]) if len(chunks) else np.array([])
                                np.maximum.at(scores,parents,extra)
                    pairs=ranked(scores,ids)
                    assert len(pairs)==100 and len({d for d,_ in pairs})==100
                    state['run'][row['topic']]=pairs
                    state['stats'][row['topic']]=stats
                    state['times'][row['topic']]=time.perf_counter()-tick
                    if a.backend=='cuda' and numeric_check is None:
                        diagnostic_start=time.perf_counter()
                        vector=vector_tensor.cpu().numpy()
                        reference=np.concatenate([matrix[b:b+8192].astype(np.float32)@vector for b in range(0,len(ids),8192)])
                        if chunks is not None and len(chunks):
                            extra=np.concatenate([chunks[b:b+8192].astype(np.float32)@vector for b in range(0,len(chunks),8192)])
                            np.maximum.at(reference,parents,extra)
                        error=float(np.max(np.abs(reference-scores)))
                        assert np.isfinite(scores).all() and error<=2e-6,(domain,method,error)
                        numeric_check={'topic':row['topic'],'max_abs_error':error,'atol':2e-6,
                            'same_ordered_top100':[d for d,_ in pairs]==[d for d,_ in ranked(reference,ids)],
                            'diagnostic_seconds':time.perf_counter()-diagnostic_start}
                        dump(path.with_suffix('.numeric.json'),numeric_check)
                    if len(state['run'])%16==0 or len(state['run'])==len(rows): dump(checkpoint,state)
                    if len(state['run'])%32==0: print(f'SEARCH {domain} {a.split} {name} {len(state["run"])}/{len(rows)}',flush=True)
                write_run(path,state['run'])
                dump(path.with_suffix('.timing.json'),{'fingerprint':fp,'seconds_by_query':state['times'],
                    'stats':state['stats'],'load_seconds':load_seconds,'gpu':os.environ['CUDA_VISIBLE_DEVICES'],
                    'backend':a.backend+' FP32 full corpus dot and parent max; BF16 model FP32 pooling',
                    'matrix_setup_seconds':matrix_setup_seconds,'numeric_check':numeric_check,
                    'complete':True})
                print(f'SEARCH COMPLETE {domain} {a.split} {name} {len(rows)}',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    p.add_argument('--domains',nargs='+')
    p.add_argument('--methods',nargs='+',default=['baseline'])
    p.add_argument('--modes',nargs='+',choices=['append','only','no_anchors'],default=['append'])
    p.add_argument('--backend',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--output-suffix',default='')
    p.add_argument('--index',choices=['old','chunks'],default='old')
    retrieve(p.parse_args())


if __name__=='__main__':
    main()
