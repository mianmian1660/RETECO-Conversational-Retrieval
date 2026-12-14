"""Pinned author RetPO transfer; custom rewrite token preserved, RETECO history adapted."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
import re
import shutil
from common.base import config, dump, fingerprint, require_gpu, model_path, sha, full_query
from common.round2 import CONFIG, settings, root, rows_for, keep, normalize, serialize
from methods.neural import ensure_signature, padded_ids, emitted_continuation



def numbered_rewrites(raw):
    markers=list(re.finditer(r'(?:^|\n)\s*Rewrite\s+\d+\s*:\s*',raw,re.I))
    if not markers: return [raw.strip()] if raw.strip() else []
    return [raw[m.end():markers[i+1].start() if i+1<len(markers) else len(raw)].strip()
            for i,m in enumerate(markers)]


def adapt_output(raw,row,tokenizer):
    candidates=numbered_rewrites(raw)
    fallback=None
    try:
        if not candidates or not candidates[0]: raise ValueError('empty_first_rewrite')
        action,spans=normalize({'action':'rewrite','query':candidates[0],'anchors':[]},row,tokenizer)
        identifiers=re.findall(r'\b(?:\d+(?:\.\d+)*|[A-Za-z]\w*[_][\w_]+)\b',action['query'])
        if any(token not in full_query(row) for token in identifiers):
            raise ValueError('unsupported_number_or_identifier')
    except ValueError as error:
        action,spans,fallback=keep(),[],str(error)
    completion=serialize(action)
    return {'action':action,'anchor_spans':spans,'fallback':fallback,'completion':completion,
        'completion_sha':fingerprint(completion),'parsed_candidates':candidates,
        'adapter_policy':'first_numbered_rewrite_v1','selected_index':0 if fallback is None else None}


def normalize_cache(split,tokenizer):
    for domain in config()['domains']:
        target=root()/'candidates'/domain/split/'retpo.json'
        payload=json.loads(target.read_text())
        if payload.get('adapter_policy')=='first_numbered_rewrite_v1': continue
        archive=root()/'ablations/retpo-adapter-v1'/domain/split
        archive.mkdir(parents=True,exist_ok=True)
        assert not (archive/'retpo.json').exists(), 'Preserve original generation unchanged'
        shutil.copy2(target,archive/'retpo.json')
        signature=target.with_suffix('.signature.json')
        if signature.exists(): shutil.copy2(signature,archive/signature.name)
        rows={r['topic']:r for r in rows_for(domain,split)}
        assert payload['complete'] and set(payload['rows'])==set(rows)
        payload['rows']={topic:{**record,**adapt_output(record['raw'],rows[topic],tokenizer)}
                         for topic,record in payload['rows'].items()}
        payload.update(adapter_policy='first_numbered_rewrite_v1',raw_generation_sha=sha(archive/'retpo.json'),
                       adapter_source_sha=sha(Path(__file__)))
        spec={'raw_generation_sha':payload['raw_generation_sha'],'adapter_source_sha':payload['adapter_source_sha'],
              'policy':payload['adapter_policy'],'config_sha':sha(CONFIG)}
        payload['fingerprint']=fingerprint(spec)
        dump(signature,{'fingerprint':fingerprint(spec),'spec':spec})
        dump(target,payload)
        print('RETPO CACHE NORMALIZED',domain,split,
              sum(v['fallback'] is None for v in payload['rows'].values()),len(rows),flush=True)


def first_rewrite_stopping(tokenizer,prompt_tokens):
    """Stop after the next numbered marker; the causal first rewrite is unchanged."""
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    class FirstRewrite(StoppingCriteria):
        stopped=False
        def __call__(self,input_ids,scores,**kwargs):
            assert input_ids.shape[0]==1
            text=tokenizer.decode(input_ids[0,prompt_tokens:].tolist(),skip_special_tokens=True)
            self.stopped=len(list(re.finditer(r'(?:^|\n)\s*Rewrite\s+\d+\s*:\s*',text,re.I)))>=2
            return torch.full((1,),self.stopped,dtype=torch.bool,device=input_ids.device)
    criterion=FirstRewrite()
    return StoppingCriteriaList([criterion]),criterion

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    p.add_argument('--normalize-cache',action='store_true')
    a=p.parse_args()
    if a.normalize_cache:
        tokenizer=AutoTokenizer.from_pretrained(model_path('rewriter'),local_files_only=True)
        normalize_cache(a.split,tokenizer)
        return
    require_gpu(root(),'retpo')
    folder=Path.home()/'models/reteco-sweep/retpo'
    verified=json.loads((folder/'verified.json').read_text())
    assert all(verified[k]==settings()['models']['retpo'][k] for k in ('repo','revision'))
    path=folder/settings()['models']['retpo']['subdirectory']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    qwen_tok=AutoTokenizer.from_pretrained(model_path('rewriter'),local_files_only=True)
    load_start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    tok.padding_side='left'
    torch.cuda.synchronize();load_seconds=time.perf_counter()-load_start
    warm=padded_ids(tok,[tok.encode('Warm up query rewriting.')])
    warm_start=time.perf_counter()
    with torch.inference_mode():model.generate(**warm,do_sample=False,max_new_tokens=1,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize();warmup_seconds=time.perf_counter()-warm_start
    for domain in config()['domains']:
        rows=rows_for(domain,a.split)
        target=root()/'candidates'/domain/a.split/'retpo.json'
        fp=ensure_signature(target.with_suffix('.signature.json'),{'config_sha':sha(CONFIG),'inputs':fingerprint(rows),
            'source_sha':sha(Path(__file__)),'author_code':'7da20e848e6e5839a808fe95d7c2cc58d5949a3c',
            'adaptation':'RETECO q+history as user message; author chat template and rewrite suffix; greedy decoding'})
        out=json.loads(target.read_text()) if target.exists() else {'fingerprint':fp,'rows':{}}
        assert out['fingerprint']==fp
        for row in rows:
            if row['topic'] in out['rows']:
                continue
            preprocess_start=time.perf_counter()
            prompt=tok.apply_chat_template([{'role':'user','content':full_query(row)}],tokenize=False,add_generation_prompt=False)+'<|rewrite|>\n'
            ids=tok.encode(prompt)
            assert len(ids)+256<=model.config.max_position_embeddings, 'RetPO native context exceeded; never truncate history'
            batch=padded_ids(tok,[ids])
            tick=time.perf_counter()
            preprocessing_seconds=tick-preprocess_start
            stopping,criterion=first_rewrite_stopping(tok,len(ids))
            with torch.inference_mode():
                result=model.generate(**batch,do_sample=False,max_new_tokens=256,pad_token_id=tok.pad_token_id,stopping_criteria=stopping)
            torch.cuda.synchronize()
            continuation,_=emitted_continuation(result[0,len(ids):].tolist(),tok.eos_token_id,tok.pad_token_id)
            raw=tok.decode(continuation,skip_special_tokens=True).strip()
            out['rows'][row['topic']]={'raw':raw,**adapt_output(raw,row,qwen_tok),
                'seconds':time.perf_counter()-tick,'input_tokens':len(ids),'output_tokens':len(continuation),
                'stopped_after_first_rewrite':criterion.stopped,'preprocessing_seconds':preprocessing_seconds}
            dump(target,out)
            print(f'RETPO {domain} {a.split} {len(out["rows"])}/{len(rows)}',flush=True)
        out.update(complete=True,load_seconds=load_seconds,warmup_seconds=warmup_seconds)
        dump(target,out)


if __name__=='__main__':
    main()
