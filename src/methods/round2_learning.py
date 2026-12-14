"""N04 QLoRA SFT/DPO and N05 windowed pairwise utility model.

Training labels are read only by training commands; prediction reads q/H/candidates.
DPO reference is frozen SFT: precomputed before any parameter update, never base-only.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import random
import re
import time
import numpy as np
from common.base import REPO, config, dump, fingerprint, model_path, require_gpu, sha
from common.round2 import CONFIG, settings, root, rows_for, generation_messages, normalize, keep, serialize
from methods.neural import ensure_signature


def seed_all(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def supervision(split):
    assert split in ('fit','train')
    path=root()/'preferences'/(split+'.json')
    value=json.loads(path.read_text())
    assert value['config_sha']==sha(CONFIG)
    return value['rows'], sha(path)


def qlora(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    path=model_path('rewriter')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    if adapter:
        model=PeftModel.from_pretrained(model,adapter,is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
             target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
    model.config.use_cache=False
    return torch,tok,model


def completion_tokens(tok,row,completion):
    prompt=tok.apply_chat_template(generation_messages(row),tokenize=True,add_generation_prompt=True)
    output=tok.encode(completion,add_special_tokens=False)+[tok.eos_token_id]
    assert len(output)<=257 and len(prompt)+len(output)<=8192
    return prompt,output


def log_probability(torch,tok,model,row,completion):
    prompt,completion_ids=completion_tokens(tok,row,completion)
    ids=torch.tensor([prompt+completion_ids],device='cuda')
    output=model(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
    # Compute only completion distributions; do not materialize FP32 prompt vocabulary tensor.
    logits=output[:,len(prompt)-1:-1,:].float()
    target=ids[:,len(prompt):]
    return -torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),reduction='sum')


def train_generator(a):
    require_gpu(root(),a.stage)
    import torch
    seed_all(torch,a.seed)
    data,data_sha=supervision(a.split)
    is_dpo=a.stage=='dpo'
    assert not is_dpo or a.adapter, 'DPO requires the selected SFT checkpoint'
    torch,tok,model=qlora(a.adapter)
    folder=root()/'models'/f'n04_{a.stage}_{a.split}_seed{a.seed}'
    spec={'config_sha':sha(CONFIG),'data_sha':data_sha,'seed':a.seed,'epochs':a.epochs,'stage':a.stage,
        'source_sha':sha(Path(__file__)),'reference_adapter_sha':sha(a.adapter/'adapter_model.safetensors') if a.adapter else None,
        'learning_rate':5e-6 if is_dpo else 2e-4,'beta':.1,'accumulation':16}
    fp=ensure_signature(folder/'signature.json',spec)
    # Reference log probabilities cover exactly the hashed serialized candidates.
    references={}
    if is_dpo:
        ref_path=folder/'reference.json'
        if ref_path.exists():
            reference=json.loads(ref_path.read_text())
            assert reference['fingerprint']==fp
            references=reference['values']
        else:
            model.eval()
            with torch.no_grad():
                for row in data:
                    used={p[key] for p in row['pairs'] for key in ('chosen','rejected')}
                    for i in sorted(used):
                        candidate=row['candidates'][i]
                        assert fingerprint(candidate['completion'])==candidate['completion_sha']
                        key=row['domain']+'/'+row['topic']+'/'+candidate['completion_sha']
                        references[key]=float(log_probability(torch,tok,model,row,candidate['completion']))
            dump(ref_path,{'fingerprint':fp,'reference_adapter_sha':spec['reference_adapter_sha'],'values':references,
                 'frozen_before_training':True})
        assert sum(len(r['pairs']) for r in data)>0, 'No real preference pairs; improve candidates before training'
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=spec['learning_rate'])
    history=[]
    for epoch in range(1,a.epochs+1):
        target=folder/f'epoch{epoch}'
        assert not target.exists(), 'Do not overwrite checkpoints; use a new experiment root for changed settings'
        started=time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order=np.random.default_rng(a.seed+epoch).permutation(len(data))
        losses=[]; steps=0
        for index in order:
            row=data[index]
            if is_dpo:
                if not row['pairs']:
                    continue
                # Uniform query sampling: one random valid pair per query per epoch.
                pair=random.choice(row['pairs'])
                chosen,rejected=[row['candidates'][pair[k]] for k in ('chosen','rejected')]
                cp=log_probability(torch,tok,model,row,chosen['completion'])
                rp=log_probability(torch,tok,model,row,rejected['completion'])
                prefix=row['domain']+'/'+row['topic']+'/'
                ref=references[prefix+chosen['completion_sha']]-references[prefix+rejected['completion_sha']]
                loss=-torch.nn.functional.logsigmoid(.1*(cp-rp-ref))
            else:
                candidate=row['candidates'][row['best']]
                _,completion=completion_tokens(tok,row,candidate['completion'])
                loss=-log_probability(torch,tok,model,row,candidate['completion'])/len(completion)
            assert torch.isfinite(loss), 'Nonfinite training loss'
            (loss/16).backward()
            losses.append(float(loss.detach()))
            steps+=1
            if steps%16==0:
                torch.nn.utils.clip_grad_norm_(parameters,1.)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            if steps%32==0:
                print(f'N04 {a.stage} seed{a.seed} epoch{epoch} query{steps} loss={np.mean(losses[-32:]):.5f}',flush=True)
        if steps%16:
            # Scale last partial batch to the same per-example mean.
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(16/(steps%16))
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        model.save_pretrained(target)
        tok.save_pretrained(target)
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'queries':steps,'seconds':time.perf_counter()-started,
            'adapter_sha':sha(target/'adapter_model.safetensors'),'peak_allocated':torch.cuda.max_memory_allocated()})
        dump(folder/'history.json',{'fingerprint':fp,'epochs':history})


def predict_generator(a):
    require_gpu(root(),'n04-predict')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import PeftModel
    from methods.round2_generate import generate_one,parse_object
    path=model_path('rewriter')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={'':0},attn_implementation='sdpa')
    if a.adapter:
        model=PeftModel.from_pretrained(model,a.adapter)
    model.eval()
    for domain in config()['domains']:
        rows=rows_for(domain,a.split)
        target=root()/'candidates'/domain/a.split/(a.name+'.json')
        fp=ensure_signature(target.with_suffix('.signature.json'),{'config_sha':sha(CONFIG),'inputs':fingerprint(rows),
             'adapter_sha':sha(a.adapter/'adapter_model.safetensors') if a.adapter else 'zero-shot-NF4','source_sha':sha(Path(__file__))})
        out=json.loads(target.read_text()) if target.exists() else {'fingerprint':fp,'rows':{}}
        assert out['fingerprint']==fp
        for row in rows:
            if row['topic'] in out['rows']: continue
            raw,timing=generate_one(torch,tok,model,generation_messages(row))
            fallback=None
            try:
                action,spans=normalize(parse_object(raw),row,tok)
                identifiers=re.findall(r'\b(?:\d+(?:\.\d+)*|[A-Za-z]\w*[_][\w_]+)\b',action['query'])
                if any(token not in row['query']+'\n'+row['history'] for token in identifiers):
                    raise ValueError('unsupported_number_or_identifier')
            except (ValueError,TypeError) as e: action,spans,fallback=keep(),[],str(e)
            completion=serialize(action)
            out['rows'][row['topic']]={'raw':raw,'action':action,'anchor_spans':spans,'completion':completion,
                'completion_sha':fingerprint(completion),'fallback':fallback,'timing':timing}
            dump(target,out)
        out['complete']=True; dump(target,out)
        print('N04 PREDICT COMPLETE',domain,a.split,a.name,flush=True)


def selector_model():
    import torch
    from transformers import AutoModel,AutoTokenizer
    path=Path.home()/'models/reteco-sweep/selector'
    verified=json.loads((path/'verified.json').read_text())
    assert all(verified[k]==settings()['models']['selector'][k] for k in ('repo','revision'))
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=False)
    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=AutoModel.from_pretrained(path,local_files_only=True)
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.head=torch.nn.Linear(self.encoder.config.hidden_size,1)
        def forward(self,row,candidate):
            q=tok.encode(row['query']+'\n'+candidate['completion'],add_special_tokens=False)
            h=tok.encode(row['history'],add_special_tokens=False)
            q_windows=[q[i:i+256] for i in range(0,len(q),256)] or [[]]
            h_windows=[h[i:i+252] for i in range(0,len(h),252)] or [[]]
            values=[]
            for qw in q_windows:
                for hw in h_windows:
                    ids=tok.build_inputs_with_special_tokens(qw,hw)
                    assert len(ids)<=511
                    batch=torch.tensor([ids],device='cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        cls=self.encoder(input_ids=batch,attention_mask=torch.ones_like(batch)).last_hidden_state[:,0]
                        values.append(self.head(cls).float().squeeze())
            return torch.stack(values).mean()
    return torch,tok,Scorer().cuda()


def train_selector(a):
    require_gpu(root(),'n05-train')
    import torch
    seed_all(torch,a.seed)
    data,data_sha=supervision(a.split)
    torch,tok,model=selector_model()
    folder=root()/'models'/f'n05_{a.split}_seed{a.seed}'
    fp=ensure_signature(folder/'signature.json',{'config_sha':sha(CONFIG),'data_sha':data_sha,
        'source_sha':sha(Path(__file__)),'seed':a.seed,'epochs':a.epochs,'lr':2e-5,'direction':'higher_is_better',
        'tokenizer':'native_sentencepiece_slow','checkpointing':'non_reentrant'})
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
    history=[]
    for epoch in range(1,a.epochs+1):
        target=folder/f'epoch{epoch}.pt'
        assert not target.exists()
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses=[]; steps=0; tick=time.perf_counter()
        for index in np.random.default_rng(a.seed+epoch).permutation(len(data)):
            row=data[index]
            if not row['pairs']: continue
            pair=random.choice(row['pairs'])
            better=model(row,row['candidates'][pair['chosen']])
            worse=model(row,row['candidates'][pair['rejected']])
            loss=torch.nn.functional.softplus(-(better-worse))
            assert torch.isfinite(loss)
            (loss/16).backward(); losses.append(float(loss.detach())); steps+=1
            if steps%16==0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
        assert steps>0
        if steps%16:
            for parameter in model.parameters():
                if parameter.grad is not None: parameter.grad.mul_(16/(steps%16))
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        torch.save({'state_dict':model.state_dict(),'fingerprint':fp,'epoch':epoch},target)
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'queries':steps,'seconds':time.perf_counter()-tick,
             'checkpoint_sha':sha(target),'peak_allocated':torch.cuda.max_memory_allocated()})
        dump(folder/'history.json',{'fingerprint':fp,'epochs':history})
        print('N05 TRAIN',a.split,a.seed,history[-1],flush=True)


def predict_selector(a):
    require_gpu(root(),'n05-predict')
    torch,tok,model=selector_model()
    checkpoint=torch.load(a.adapter,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    for domain in config()['domains']:
        folder=root()/'candidates'/domain/a.split
        pool=json.loads((folder/'pool.json').read_text())
        target=folder/(a.name+'.json')
        fp=ensure_signature(target.with_suffix('.signature.json'),{'config_sha':sha(CONFIG),
            'checkpoint_sha':sha(a.adapter),'pool_sha':sha(folder/'pool.json'),'source_sha':sha(Path(__file__))})
        if target.exists():
            saved=json.loads(target.read_text())
            assert saved['fingerprint']==fp and saved['complete']
            continue
        output={}
        for row in rows_for(domain,a.split):
            candidates=pool['rows'][row['topic']]['candidates']
            tick=time.perf_counter()
            with torch.inference_mode(): scores=[float(model(row,c)) for c in candidates]
            assert np.isfinite(scores).all(), 'Nonfinite candidate utility scores'
            chosen=int(np.argmax(scores))
            output[row['topic']]={'action':candidates[chosen]['action'],'completion':candidates[chosen]['completion'],
                'completion_sha':candidates[chosen]['completion_sha'],'selected':chosen,'source':candidates[chosen]['source'],
                'scores':scores,'seconds':time.perf_counter()-tick}
        dump(target,{'fingerprint':fp,'complete':True,'checkpoint_sha':sha(a.adapter),'pool_sha':sha(folder/'pool.json'),'rows':output})
        print('N05 PREDICT COMPLETE',domain,a.split,a.name,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['sft','dpo','predict-generator','selector','predict-selector'])
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--name',default='n04')
    a=p.parse_args()
    {'sft':train_generator,'dpo':train_generator,'predict-generator':predict_generator,
     'selector':train_selector,'predict-selector':predict_selector}[a.stage](a)


if __name__=='__main__':
    main()
