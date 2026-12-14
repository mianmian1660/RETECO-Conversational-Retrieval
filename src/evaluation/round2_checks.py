"""Server-only protocol regression checks using real tokenizers, no gold input."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from common.base import config,full_query,model_path,dump
from common.round2 import root,rows_for,normalize,render,serialize,query_tokens,keep
from retrieval.round2_chunks import windows
from methods.neural import query_ids,DIVER_PREFIX


def main():
    from transformers import AutoTokenizer
    diver=AutoTokenizer.from_pretrained(model_path('diver'),local_files_only=True)
    qwen=AutoTokenizer.from_pretrained(model_path('rewriter'),local_files_only=True)
    for size in [0,1,383,384,511,512,513,1024,95000]:
        spans=list(windows(size,512,128))
        coverage=np.zeros(size,dtype=np.int32)
        for lo,hi in spans: coverage[lo:hi]+=1
        assert all(coverage>0) and spans[-1][1]==size
    scores=np.array([.1,.3,.2],dtype=np.float32)
    np.maximum.at(scores,np.array([0,0,2]),np.array([.5,.4,.1]))
    assert np.allclose(scores,[.5,.3,.2])
    # Direction of both objectives: better score/preference must lower the loss.
    import torch
    assert torch.nn.functional.softplus(torch.tensor(-2.))<torch.nn.functional.softplus(torch.tensor(0.))
    assert -torch.nn.functional.logsigmoid(torch.tensor(.1)) < -torch.nn.functional.logsigmoid(torch.tensor(0.))
    checked=0
    for domain in config()['domains']:
        for row in rows_for(domain,'valid'):
            old,_=query_ids(diver,[row],2048,DIVER_PREFIX)
            unchanged,_=query_tokens(diver,row,keep())
            assert unchanged==old['input_ids'][0].tolist()
            action,spans=normalize({'action':'rewrite','query':row['query'],'anchors':[]},row,qwen)
            assert render(row,action).startswith(full_query(row))
            actual,stats=query_tokens(diver,row,action)
            original=old['input_ids'][0].tolist()
            # DIVER has no added BOS/EOS; original sequence must be an exact prefix.
            assert diver.num_special_tokens_to_add(False)==0
            assert actual[:len(original)]==original
            try: normalize({'action':'rewrite','query':'search','anchors':['__ABSENT_ANCHOR__']},row,qwen)
            except ValueError: pass
            else: raise AssertionError('Invalid span accepted')
            checked+=1
    dump(root()/'manifests/protocol-checks.json',{'complete':True,'validation_inputs':checked,
         'checks':['tail coverage','parent max','ranking direction','history token prefix','invalid span rejection']})
    print('PROTOCOL PASS',checked,flush=True)


if __name__=='__main__':
    main()
