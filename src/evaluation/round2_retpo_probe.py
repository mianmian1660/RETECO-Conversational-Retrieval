"""Real generation equivalence of first-rewrite early stopping; synthetic policy check."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import time
import subprocess
from common.base import full_query,model_path,require_gpu,dump,sha
from common.round2 import root,rows_for,settings
from methods.round2_retpo import first_rewrite_stopping,adapt_output
from methods.neural import padded_ids


def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    require_gpu(root(),'retpo-first-rewrite-probe')
    folder=Path.home()/'models/reteco-sweep/retpo'/settings()['models']['retpo']['subdirectory']
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    qt=AutoTokenizer.from_pretrained(model_path('rewriter'),local_files_only=True)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    row=rows_for('biology','fit')[0]
    prompt=tok.apply_chat_template([{'role':'user','content':full_query(row)}],tokenize=False,add_generation_prompt=False)+'<|rewrite|>\n'
    ids=tok.encode(prompt);batch=padded_ids(tok,[ids])
    warm=padded_ids(tok,[tok.encode('Warm up query rewriting.')])
    with torch.inference_mode():model.generate(**warm,do_sample=False,max_new_tokens=1,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    results={}
    for mode in ('original','first_only'):
        extra={}
        if mode=='first_only':extra['stopping_criteria'],criterion=first_rewrite_stopping(tok,len(ids))
        tick=time.perf_counter()
        with torch.inference_mode():
            out=model.generate(**batch,do_sample=False,max_new_tokens=256,pad_token_id=tok.pad_token_id,**extra)
        torch.cuda.synchronize()
        text=tok.decode(out[0,len(ids):],skip_special_tokens=True).strip()
        results[mode]={'completion':adapt_output(text,row,qt)['completion'],'tokens':int(out.shape[1]-len(ids)),
            'seconds':time.perf_counter()-tick,'stopped':criterion.stopped if mode=='first_only' else False}
    assert results['original']['completion']==results['first_only']['completion']
    assert results['first_only']['stopped'] and results['first_only']['tokens']<results['original']['tokens']
    dump(root()/'manifests/retpo-first-rewrite-probe.json',{'complete':True,'results':results,'topic':row['topic'],
        'source_sha':sha(Path(__file__)),'execution_git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'policy':'always the first numbered rewrite; no retrieval judgments are read'})
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
