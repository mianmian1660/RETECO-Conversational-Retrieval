"""仅用 train 内验证输入隔离 Qwen3 BF16/position 数值问题；不读取 qrels。

每域固定首 query 与历史 token 最长 query，比较同一 M14 的全部100候选：
单例 vs batch8。任何失败都保留，不按检索质量选择精度。
"""

import sys
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import (config, corpus, dump, fingerprint, metadata, model_path,
                          parser, read_run, require_gpu, run_path, selected_queries, sha)
from methods.neural import (INSTRUCTION, RERANK_PREFIX, RERANK_SUFFIX, ensure_signature,
                       implementation, padded_ids, query_ids)


def run_probe(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.time()
    require_gpu(args.root, 'rerank-bf16-position-probe')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    path = model_path('reranker')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 必须直接按 checkpoint 的 BF16 加载；不从已转 FP32 的实例再转换，避免 buffer 差异。
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                 torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    assert model.dtype == torch.bfloat16
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_start
    no, yes = tokenizer.convert_tokens_to_ids('no'), tokenizer.convert_tokens_to_ids('yes')
    assert (no,yes)==(2152,9693)
    prefix = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
    max_length = config()['encoding']['reranker_tokens']
    query_limit = min(512,max_length//3)
    supports_last = 'logits_to_keep' in inspect.signature(model.forward).parameters
    output_root = args.root/'numerical_probe/bf16-stable-position-v1'
    spec = {'model':config()['models']['reranker'], 'dtype':'bfloat16',
            'direct_checkpoint_load':True, 'tf32':False, 'cudnn_tf32':False,
            'position_ids':'attention_mask.cumsum(-1)-1; clamp_min0; padding0',
            'batch_size':args.batch_size, 'max_length':max_length,'query_limit':query_limit,
            'prefix':RERANK_PREFIX,'suffix':RERANK_SUFFIX,'instruction':INSTRUCTION,
            'atol':1e-5,'rtol':1e-4,'domains':args.domains,
            'selection':'first valid query; max tokenizer(history) tokens with topic lexical tie',
            'source_sha256':sha(Path(__file__)),
            'helpers_sha256':implementation(query_ids,padded_ids),
            'config_sha256':sha(Path(__file__).resolve().parents[2]/'configs/method_sweep.json')}
    fp = ensure_signature(output_root/'signature.json',spec)

    def score(token_ids):
        inputs = padded_ids(tokenizer,token_ids)
        positions = (inputs['attention_mask'].cumsum(-1)-1).clamp_min(0)
        inputs['position_ids'] = positions.masked_fill(inputs['attention_mask']==0,0)
        with torch.inference_mode():
            logits = model(**inputs,**({'logits_to_keep':1} if supports_last else {})).logits[:,-1,:]
            values = torch.softmax(torch.stack([logits[:,no].float(),logits[:,yes].float()],dim=1),dim=1)[:,1]
        return values.cpu().numpy()

    warm_start = time.perf_counter()
    score([tokenizer.encode('warm up retrieval model',add_special_tokens=False)])
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter()-warm_start
    records = []
    for domain in args.domains:
        rows = selected_queries(domain,'valid')
        candidates = read_run(run_path(args.root,domain,'valid','14_hybrid'))
        assert set(candidates)=={r['topic'] for r in rows}
        ids,texts = corpus(domain)
        documents = dict(zip(ids,texts))
        history_lengths = {r['topic']:len(tokenizer.encode(r['history'],add_special_tokens=False)) for r in rows}
        longest = max(rows,key=lambda r:(history_lengths[r['topic']],r['topic']))
        choices = [('first',rows[0]),('max_history',longest)]
        for label,row in choices:
            case_start = time.perf_counter()
            case_path = output_root/domain/(label+'.json')
            row_candidates = candidates[row['topic']]
            assert len(row_candidates)==100 and len({d for d,_ in row_candidates})==100
            input_sha = fingerprint({'row':row,'candidates':row_candidates})
            if case_path.exists():
                record = json.loads(case_path.read_text())
                assert record['fingerprint']==fp and record['input_sha256']==input_sha
                records.append(record)
                continue
            q_inputs,q_stats = query_ids(tokenizer,[row],query_limit)
            query = tokenizer.decode(q_inputs['input_ids'][0].tolist(),skip_special_tokens=True)
            body_head = f'<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: '
            budget = max_length-len(prefix)-len(suffix)
            prepared,doc_stats = [],[]
            for doc,_ in row_candidates:
                body_ids = tokenizer.encode(body_head+documents[doc],add_special_tokens=False)
                prepared.append(prefix+body_ids[:budget]+suffix)
                doc_stats.append({'doc':doc,'body_source_tokens':len(body_ids),
                                  'document_truncated':len(body_ids)>budget,'input_tokens':len(prepared[-1])})
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            single_start = time.perf_counter()
            single = np.asarray([score([item])[0] for item in prepared])
            torch.cuda.synchronize()
            single_seconds = time.perf_counter()-single_start
            batch_start = time.perf_counter()
            batched = np.concatenate([score(prepared[i:i+args.batch_size])
                                      for i in range(0,len(prepared),args.batch_size)])
            torch.cuda.synchronize()
            batch_seconds = time.perf_counter()-batch_start
            candidate_ids = [d for d,_ in row_candidates]
            single_order = sorted(range(100),key=lambda i:(-single[i],candidate_ids[i]))
            batch_order = sorted(range(100),key=lambda i:(-batched[i],candidate_ids[i]))
            finite = bool(np.isfinite(single).all() and np.isfinite(batched).all())
            allclose = finite and bool(np.allclose(batched,single,atol=1e-5,rtol=1e-4))
            same_order = single_order==batch_order
            record = {'fingerprint':fp,'domain':domain,'selection':label,'topic':row['topic'],
                'input_sha256':input_sha,'token_input_sha256':fingerprint(prepared),
                'history_tokens':history_lengths[row['topic']],'candidate_count':100,
                'model':config()['models']['reranker'],'dtype':'bfloat16','tf32':False,
                'single':single.tolist(),'batch':batched.tolist(),'finite':finite,
                'allclose':allclose,'same_order':same_order,'pass':allclose and same_order,
                'max_abs_diff':float(np.max(np.abs(single-batched))),
                'single_order':[candidate_ids[i] for i in single_order],
                'batch_order':[candidate_ids[i] for i in batch_order],
                'query_stats':q_stats[0],'document_stats':doc_stats,
                'single_seconds':single_seconds,'batch_seconds':batch_seconds,
                'case_seconds':time.perf_counter()-case_start,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu':os.environ['CUDA_VISIBLE_DEVICES']}
            dump(case_path,record)
            records.append(record)
            print(f'PROBE {domain} {label} allclose={allclose} same_order={same_order} maxdiff={record["max_abs_diff"]:.8g}',flush=True)
    expected = 2*len(config()['domains'])
    complete = set(args.domains)==set(config()['domains']) and len(records)==expected
    summary = {'fingerprint':fp,'spec':spec,'complete':complete,'cases':len(records),
        'passed_cases':sum(r['pass'] for r in records),'all_pass':complete and all(r['pass'] for r in records),
        'max_abs_diff':max(r['max_abs_diff'] for r in records),
        'failed_cases':[{'domain':r['domain'],'selection':r['selection'],'topic':r['topic'],
                         'allclose':r['allclose'],'same_order':r['same_order'],'max_abs_diff':r['max_abs_diff']}
                        for r in records if not r['pass']],
        'load_seconds':load_seconds,'warmup_seconds':warmup_seconds,'seconds':time.time()-started,
        'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'torch':torch.__version__,'transformers':transformers.__version__,
        'code_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    dump(output_root/'summary.json',summary)
    metadata(args.root,'rerank-bf16-position-probe',started,cases=len(records),all_pass=summary['all_pass'])
    print(json.dumps({k:summary[k] for k in ('complete','cases','passed_cases','all_pass','max_abs_diff')}),flush=True)


def main():
    p=parser(__doc__)
    p.add_argument('--batch-size',type=int,default=8)
    args=p.parse_args()
    assert args.batch_size>0
    run_probe(args)


if __name__=='__main__':
    main()
