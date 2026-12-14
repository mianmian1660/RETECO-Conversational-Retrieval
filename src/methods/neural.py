"""服务器 GPU 推理入口；与 Python 3.12 词法检索进程通过文件交接。

编码全库，不读取 qrels。每个分片以输入/模型/编码设置指纹保护；成功清单原子写入。
"""

import sys
import argparse
import json
import inspect
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import (DATA, config, corpus, dump, fingerprint, full_query, metadata,
                          model_path, parser, partition, queries, ranked, read_run,
                          require_gpu, require_frozen, selected_queries, rrf, run_path, sha, write_run)

SCHEMA = 'gpu-sweep-v1'
INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query'
DIVER_PREFIX = f'Instruct: {INSTRUCTION}\nQuery: '
RERANK_PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
RERANK_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def selected(domain, split, root):
    require_frozen(root, split)
    return selected_queries(domain, split)


def signature(stage, domain, **extra):
    return {'schema': SCHEMA, 'stage': stage, 'domain': domain,
            'corpus_sha256': sha(DATA / domain / 'documents.jsonl'), **extra}


def implementation(*functions):
    return fingerprint({f.__name__: inspect.getsource(f) for f in functions})


def encoding_spec(domain, key):
    limit = config()['encoding']['document_tokens' if key == 'diver' else 'splade_tokens']
    return signature('encode-' + key, domain, model=config()['models'][key], max_tokens=limit,
                     pooling='last_l2' if key == 'diver' else 'log_relu_max', pruning=None,
                     implementation=implementation(encode_batch, document_ids))


def ensure_signature(path, spec):
    """已有输入不一致时拒绝覆盖。未完成分片可以继续。"""
    path = Path(path)
    value = {'fingerprint': fingerprint(spec), 'spec': spec}
    if path.exists():
        assert json.loads(path.read_text()) == value, f'缓存指纹冲突，使用新实验根目录: {path}'
    else:
        dump(path, value)
    return value['fingerprint']


def atomic_npy(path, array):
    path = Path(path)
    with path.with_suffix(path.suffix + '.tmp').open('wb') as stream:
        np.save(stream, array)
    path.with_suffix(path.suffix + '.tmp').replace(path)


def gpu_modules(key):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer
    path = model_path(key)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    loader = {'diver': AutoModel, 'splade': AutoModelForMaskedLM,
              'rewriter': AutoModelForCausalLM, 'reranker': AutoModelForCausalLM}[key]
    dtype = torch.float32 if key == 'reranker' else torch.bfloat16
    if key == 'reranker':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    model = loader.from_pretrained(path, local_files_only=True, torch_dtype=dtype,
                                   attn_implementation='sdpa').to('cuda').eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right' if key == 'splade' else 'left'
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    # 预热与在线统计分开；只用固定无标注文本，不触碰评测标签。
    warm_start = time.perf_counter()
    warm = tokenizer(['warm up retrieval model'], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        if key == 'rewriter':
            model.generate(**warm, do_sample=False, max_new_tokens=1, pad_token_id=tokenizer.pad_token_id)
        else:
            model(**warm)
    torch.cuda.synchronize()
    warm_seconds = time.perf_counter()-warm_start
    model._sweep_warmup_seconds = warm_seconds
    print(f'LOADED {key} {load_seconds:.3f}s WARMUP {warm_seconds:.3f}s', flush=True)
    return torch, tokenizer, model, load_seconds


def padded_ids(tokenizer, ids, device='cuda'):
    return tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt').to(device)


def document_ids(tokenizer, texts, limit):
    all_ids = tokenizer(texts, add_special_tokens=True, padding=False, truncation=False)['input_ids']
    counts = [len(v) for v in all_ids]
    # tokenizer 负责保留 BERT 的末尾 SEP 等特殊标记。
    batch = tokenizer(texts, padding=True, truncation=True, max_length=limit, return_tensors='pt')
    return batch.to('cuda'), counts


def query_ids(tokenizer, rows, limit, prefix=''):
    """当前问题优先，剩余预算保留最近历史。记录当前问题本身截断。"""
    inputs, stats = [], []
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    separator = tokenizer.encode('\n\nConversation History:\n', add_special_tokens=False)
    for row in rows:
        q = tokenizer.encode(row['query'], add_special_tokens=False)
        h = tokenizer.encode(row['history'], add_special_tokens=False)
        available = max(1, limit - len(prefix_ids) - tokenizer.num_special_tokens_to_add(False))
        kept_q = q[:available]
        remaining = max(0, available - len(kept_q) - len(separator))
        ids = prefix_ids + kept_q + ((separator + h[-remaining:]) if h and remaining else [])
        ids = tokenizer.build_inputs_with_special_tokens(ids)
        assert len(ids) <= limit
        inputs.append(ids)
        stats.append({'query_tokens': len(q), 'history_tokens': len(h), 'input_tokens': len(ids),
                      'query_truncated': len(q) > len(kept_q), 'history_truncated': len(h) > remaining})
    return padded_ids(tokenizer, inputs), stats


def encode_batch(torch, tokenizer, model, texts, limit, key, rows=None):
    if rows is None:
        batch, counts = document_ids(tokenizer, texts, limit)
        stats = [{'source_tokens': n, 'truncated': n > limit} for n in counts]
    else:
        batch, stats = query_ids(tokenizer, rows, limit, DIVER_PREFIX if key == 'diver' else '')
    with torch.inference_mode():
        if key == 'diver':
            hidden = model(**batch).last_hidden_state
            positions = (batch['attention_mask'] * torch.arange(batch['attention_mask'].shape[1], device='cuda')).argmax(1)
            vectors = hidden[torch.arange(hidden.shape[0], device='cuda'), positions]
            result = torch.nn.functional.normalize(vectors.float(), p=2, dim=-1).cpu().numpy()
        else:
            # 原生 SPLADE: log(1+relu(logits)), mask, max over sequence; 不剪枝、不归一化。
            logits = model(**batch).logits
            result = (torch.log1p(torch.relu(logits.float())) * batch['attention_mask'].unsqueeze(-1)).amax(1).cpu().numpy()
    return result, stats


def encode_documents(args, key):
    from scipy import sparse
    torch, tokenizer, model, load_seconds = gpu_modules(key)
    limit = config()['encoding']['document_tokens' if key == 'diver' else 'splade_tokens']
    for domain in args.domains:
        start = time.time()
        ids, texts = corpus(domain)
        folder = args.root / domain / 'encodings' / key
        folder.mkdir(parents=True, exist_ok=True)
        spec = encoding_spec(domain, key)
        fp = ensure_signature(folder / 'signature.json', spec)
        dump(folder / 'ids.json', ids)
        records = []
        for shard_number, begin in enumerate(range(0, len(ids), args.shard_size)):
            if args.max_shards is not None and shard_number >= args.max_shards:
                print(f'SMOKE PARTIAL {key} {domain}; no complete.json published', flush=True)
                return
            end = min(begin + args.shard_size, len(ids))
            target = folder / f'docs-{begin:07d}.{"npy" if key == "diver" else "npz"}'
            manifest = target.with_suffix('.done.json')
            if manifest.exists():
                record = json.loads(manifest.read_text())
                assert record['fingerprint'] == fp and record['begin'] == begin and record['end'] == end
                assert target.exists() and sha(target) == record['sha256']
                records.append(record)
                continue
            shard_start = time.perf_counter()
            arrays, stats, latencies = [], [], []
            torch.cuda.reset_peak_memory_stats()
            # 只改变分片内批次组合以减少 padding；落盘前恢复原始语料顺序。
            sorted_indices = sorted(range(begin,end), key=lambda i:len(texts[i]))
            restore_order = np.argsort(sorted_indices, kind='stable')
            for offset in range(0, len(sorted_indices), args.batch_size):
                torch.cuda.synchronize()
                batch_start = time.perf_counter()
                batch_indices = sorted_indices[offset:offset+args.batch_size]
                array, stat = encode_batch(torch, tokenizer, model, [texts[i] for i in batch_indices], limit, key)
                torch.cuda.synchronize()
                latencies.append(time.perf_counter() - batch_start)
                arrays.append(array.astype(np.float16) if key == 'diver' else sparse.csr_matrix(array))
                stats.extend(stat)
            stats = [stats[i] for i in restore_order]
            if key == 'diver':
                atomic_npy(target, np.concatenate(arrays)[restore_order])
            else:
                temporary = target.with_name(target.stem + '.tmp.npz')
                sparse.save_npz(temporary, sparse.vstack(arrays, format='csr')[restore_order])
                temporary.replace(target)
            record = {'fingerprint': fp, 'begin': begin, 'end': end, 'count': end-begin,
                      'batch_size': args.batch_size, 'length_bucketed':True,
                      'sha256': sha(target), 'seconds': time.perf_counter()-shard_start,
                      'batch_seconds': latencies, 'truncated': sum(s['truncated'] for s in stats),
                      'source_tokens': [s['source_tokens'] for s in stats],
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                      'source_sha256': sha(Path(__file__)),
                      'config_sha256': sha(Path(__file__).resolve().parents[2] / 'configs/method_sweep.json'),
                      'code_sha': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
            dump(manifest, record)
            records.append(record)
            print(f'ENCODED {key} {domain} {end}/{len(ids)}', flush=True)
        assert sum(r['count'] for r in records) == len(ids)
        dump(folder / 'complete.json', {'fingerprint': fp, 'count': len(ids), 'shards': records,
                                       'load_seconds': load_seconds, 'warmup_seconds':model._sweep_warmup_seconds, 'finished_at': time.time()})
        metadata(args.root, f'encode-{key}-{domain}', start, count=len(ids), fingerprint=fp)


def load_index(root, domain, key):
    from scipy import sparse
    folder = Path(root) / domain / 'encodings' / key
    complete = json.loads((folder / 'complete.json').read_text())
    expected_fp = fingerprint(encoding_spec(domain, key))
    assert complete['fingerprint'] == expected_fp, '编码实现或配置改变，禁止复用旧索引'
    ids = json.loads((folder / 'ids.json').read_text())
    extension = 'npy' if key == 'diver' else 'npz'
    paths = [folder / f'docs-{r["begin"]:07d}.{extension}' for r in complete['shards']]
    for path, record in zip(paths, complete['shards']):
        assert path.exists() and sha(path) == record['sha256'], f'索引分片校验失败: {path}'
    if key == 'diver':
        matrix = np.concatenate([np.load(p) for p in paths])
    else:
        matrix = sparse.vstack([sparse.load_npz(p) for p in paths], format='csr')
    assert len(ids) == matrix.shape[0] == complete['count']
    return ids, matrix, complete['fingerprint']


def search_encoded(args, key):
    from scipy import sparse
    torch, tokenizer, model, load_seconds = gpu_modules(key)
    limit = config()['encoding']['query_tokens' if key == 'diver' else 'splade_tokens']
    # 文档先恢复为 FP32；禁止 TF32 或 FP16 matmul 改变点积精度。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    for domain in args.domains:
        start = time.time()
        index_load_start = time.perf_counter()
        ids, matrix, index_fp = load_index(args.root, domain, key)
        index_load_seconds = time.perf_counter()-index_load_start
        torch.cuda.reset_peak_memory_stats()
        model_allocated_bytes = torch.cuda.memory_allocated()
        matrix_setup_seconds, matrix_bytes = 0.0, 0
        document_matrix = None
        if key == 'diver':
            torch.cuda.synchronize()
            transfer_start = time.perf_counter()
            document_matrix = torch.from_numpy(matrix.astype(np.float32)).to('cuda')
            torch.cuda.synchronize()
            matrix_setup_seconds = time.perf_counter()-transfer_start
            matrix_bytes = document_matrix.numel()*document_matrix.element_size()
        numeric_check = None
        rows = selected(domain, args.split, args.root)
        views = {'base': rows}
        if key == 'diver' and args.views:
            generated = json.loads((args.root / domain / args.split / 'rewrites/11_dualview.json').read_text())['rows']
            minimal = json.loads((args.root / domain / args.split / 'rewrites/09_minimal.json').read_text())['rows']
            views.update({name: [{**r, 'query': (minimal[r['topic']]['queries'][0] if name == 'minimal' else
                                               generated[r['topic']][name]), 'history': ''} for r in rows]
                          for name in ('semantic', 'keywords', 'minimal')})
        for view, view_rows in views.items():
            name = ('13_diver' if key == 'diver' else '12_splade') if view == 'base' else '11_dense_' + view
            path = run_path(args.root, domain, args.split, name)
            spec = {'schema': SCHEMA, 'index_fingerprint': index_fp, 'query_sha': fingerprint(view_rows),
                    'max_tokens': limit, 'view': view, 'model': config()['models'][key],
                    'implementation':implementation(query_ids, encode_batch, search_encoded)}
            ensure_signature(path.with_suffix('.signature.json'), spec)
            if path.exists() and path.with_suffix('.timing.json').exists():
                assert set(read_run(path)) == {r['topic'] for r in rows}
                continue
            run, stats, times = {}, {}, {}
            for row in view_rows:
                torch.cuda.synchronize()
                clock = time.perf_counter()
                vector, stat = encode_batch(torch, tokenizer, model, None, limit, key, [row])
                if key == 'diver':
                    # 全域文档一次恢复 FP32 并驻留 GPU；所有文档参与同一精度的点积。
                    query_vector = torch.from_numpy(vector[0]).to('cuda')
                    with torch.inference_mode():
                        scores = torch.mv(document_matrix, query_vector).cpu().numpy()
                else:
                    scores = np.asarray(matrix @ sparse.csr_matrix(vector).T.toarray()).ravel()
                run[row['topic']] = ranked(scores, ids)
                torch.cuda.synchronize()
                times[row['topic']] = time.perf_counter() - clock
                stats[row['topic']] = stat[0]
                if key == 'diver' and view == 'base' and numeric_check is None:
                    # 仅一次数值验收，不计入正常在线时间；逐文档比较旧 CPU 全库参考。
                    reference_start = time.perf_counter()
                    reference = np.concatenate([matrix[i:i+8192].astype(np.float32) @ vector[0]
                                                for i in range(0, len(ids), 8192)])
                    reference_rank = ranked(reference, ids)
                    actual_rank = run[row['topic']]
                    numeric_check = {'topic':row['topic'], 'atol':2e-6, 'rtol':0.0,
                         'allclose':bool(np.allclose(scores,reference,atol=2e-6,rtol=0.0)),
                         'max_abs_diff':float(np.max(np.abs(scores-reference))),
                         'same_ordered_top100':[d for d,_ in actual_rank]==[d for d,_ in reference_rank],
                         'same_set_top100':{d for d,_ in actual_rank}=={d for d,_ in reference_rank},
                         'reference_top100':reference_rank, 'gpu_top100':actual_rank,
                         'diagnostic_seconds':time.perf_counter()-reference_start}
                    dump(args.root/domain/args.split/'13_diver.numeric.json', numeric_check)
                    assert numeric_check['allclose'], numeric_check
            write_run(path, run)
            dump(path.with_suffix('.timing.json'), {'seconds_by_query': times, 'truncation': stats,
                 'load_seconds': load_seconds, 'warmup_seconds':model._sweep_warmup_seconds,
                 'index_load_seconds':index_load_seconds, 'matrix_setup_seconds':matrix_setup_seconds,
                 'backend':'cuda_fp32_mv_tf32_disabled' if key=='diver' else 'cpu_fp32_csr_dot',
                 'matrix_bytes':matrix_bytes, 'model_allocated_bytes':model_allocated_bytes,
                 'numeric_check':numeric_check, 'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                 'online_includes':'query encode + full-corpus FP32 dot + CPU sort; matrix setup and numeric diagnostic separate'})
            metadata(args.root, f'{name}-{domain}-{args.split}', start, queries=len(rows), index_fingerprint=index_fp)
        if document_matrix is not None:
            del document_matrix


def main():
    p = parser(__doc__)
    p.add_argument('--stage', required=True, choices=['encode-diver', 'encode-splade', 'dense', 'sparse', 'quretec', 'generate', 'rerank'])
    p.add_argument('--split', choices=['train', 'valid', 'dev'], default='valid')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--shard-size', type=int, default=256)
    p.add_argument('--max-shards', type=int, help='仅编码前 N 个分片做显存验收；不发布全库完成标记')
    p.add_argument('--skip-complete', action='store_true', help='M15 严格验收并跳过已完整域，保留原始计时')
    p.add_argument('--views', action='store_true', help='DIVER 同时检索双视角和最小改写消融')
    p.add_argument('--generation-methods', nargs='+', default=['09_minimal', '10_multiquery', '11_dualview'])
    args = p.parse_args()
    assert args.batch_size > 0 and args.shard_size > 0
    require_gpu(args.root, args.stage)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if args.skip_complete:
        assert args.stage == 'rerank', '--skip-complete 当前仅支持 M15'
        args.domains = remaining_rerank_domains(args.root,args.domains,args.split)
        if not args.domains:
            print('SKIPPED all requested M15 domains: full artifact checks passed; no model loaded',flush=True)
            return
    if args.stage.startswith('encode-'):
        encode_documents(args, args.stage.removeprefix('encode-'))
    elif args.stage in ('dense', 'sparse'):
        search_encoded(args, 'diver' if args.stage == 'dense' else 'splade')
    elif args.stage == 'quretec':
        quretec(args)
    elif args.stage == 'generate':
        generate(args)
    elif args.stage == 'rerank':
        rerank(args)




PROMPTS = {
    '09_minimal': 'Rewrite the current follow-up question into ONE self-contained web search query. Resolve pronouns and omissions using only the supplied previous conversation. Preserve exact technical terms, entities, code identifiers, numbers and restrictions. Make only the additions needed for independence. Do not answer the question, invent facts, assume an answer, or add a specific entity absent from the input. Return only JSON: {"query":"..."}.',
    '10_multiquery': 'Produce THREE semantically equivalent self-contained web search queries for the current follow-up question. Resolve missing context using only the supplied previous conversation. Vary phrasing, not constraints or intended meaning. Preserve exact technical entities and code identifiers. Do not answer or invent facts, entities, or possible solutions. Return only JSON: {"queries":["...","...","..."]}.',
    '11_dualview': 'Resolve the current follow-up question from the supplied previous conversation into two equivalent search views. The keywords view contains exact entities, technical terms and constraints suited to lexical retrieval. The semantic view is one clear self-contained natural-language question suited to semantic retrieval. Preserve meaning and exact code identifiers. Do not answer, invent facts or add a particular answer candidate not supplied in the input. Return only JSON: {"keywords":"...","semantic":"..."}.'
}


def json_object(raw):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', raw):
        try:
            value, _ = decoder.raw_decode(raw[match.start():])
            if isinstance(value, dict):
                return value
        except (ValueError, TypeError):
            pass
    return {}


def clean_query(value):
    if not isinstance(value, str):
        return ''
    value = ' '.join(value.strip().split())
    return value if 0 < len(value) <= 12000 else ''


def parsed_generation(raw, method, row):
    value = json_object(raw)
    if method == '09_minimal':
        query = clean_query(value.get('query'))
        return {'queries': [query or full_query(row)], 'fallback': not bool(query)}
    if method == '10_multiquery':
        values = value.get('queries', [])
        if not isinstance(values, list):
            values = []
        results, seen = [], set()
        for item in values[:3]:
            query = clean_query(item)
            if query and query.casefold() not in seen:
                results.append(query)
                seen.add(query.casefold())
        return {'queries': results, 'fallback': not bool(results), 'valid_count': len(results)}
    keywords, semantic = clean_query(value.get('keywords')), clean_query(value.get('semantic'))
    return {'keywords': keywords or full_query(row), 'semantic': semantic or full_query(row),
            'fallback': not (keywords and semantic), 'keyword_fallback': not bool(keywords),
            'semantic_fallback': not bool(semantic)}


def generation_input(tokenizer, row, system, maximum):
    # Chat 模板开销先测量；当前问题最多占 1024 token，剩余预算留最近历史。
    def prompt(query, history):
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content':
                     f'Previous conversation:\n{history or "(none)"}\n\nCurrent question:\n{query}'}]
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    q = tokenizer.encode(row['query'], add_special_tokens=False)
    h = tokenizer.encode(row['history'], add_special_tokens=False)
    q_keep = q[:min(1024, maximum//2)]
    query = tokenizer.decode(q_keep, skip_special_tokens=True)
    overhead = len(prompt(query, ''))
    history_budget = max(0, maximum - overhead - 8)
    h_keep = h[-history_budget:] if history_budget else []
    while True:
        history = tokenizer.decode(h_keep, skip_special_tokens=True)
        ids = prompt(query, history)
        if len(ids) <= maximum:
            break
        h_keep = h_keep[min(len(h_keep), len(ids)-maximum+4):]
        assert h_keep or len(prompt(query, '')) <= maximum
    return ids, {'input_tokens': len(ids), 'query_tokens': len(q), 'history_tokens': len(h),
                 'query_truncated': len(q_keep) < len(q), 'history_truncated': len(h_keep) < len(h),
                 'rendered_prompt': tokenizer.decode(ids)}


def emitted_continuation(token_ids, eos_token_id, pad_token_id):
    """去掉生成批次补齐的 padding；真实 EOS 计入发射长度。"""
    eos = set(eos_token_id if isinstance(eos_token_id, (list, tuple, set)) else [eos_token_id])
    eos.discard(None)
    for position, token in enumerate(token_ids):
        if token in eos:
            return token_ids[:position+1], True
        if pad_token_id is not None and token == pad_token_id:
            return token_ids[:position], False
    return token_ids, False


def generate(args):
    torch, tokenizer, model, load_seconds = gpu_modules('rewriter')
    cfg = config()['generation']
    tokenizer.padding_side = 'left'
    for domain in args.domains:
        rows = selected(domain, args.split, args.root)
        for method in args.generation_methods:
            assert method in PROMPTS
            start = time.time()
            path = args.root / domain / args.split / 'rewrites' / f'{method}.json'
            spec = {'schema': SCHEMA, 'model': config()['models']['rewriter'],
                    'prompt': PROMPTS[method], 'generation': cfg, 'input_sha': fingerprint(rows),
                    'truncation': 'current-first1024-recent-history-v1',
                    'implementation':implementation(generate, generation_input, emitted_continuation, parsed_generation, json_object, clean_query)}
            fp = ensure_signature(path.with_suffix('.signature.json'), spec)
            payload = json.loads(path.read_text()) if path.exists() else {'fingerprint': fp, 'rows': {}}
            assert payload['fingerprint'] == fp
            by_id = payload['rows']
            assert set(by_id) <= {r['topic'] for r in rows}
            pending = [r for r in rows if r['topic'] not in by_id]
            for offset in range(0, len(pending), args.batch_size):
                batch_rows = pending[offset:offset+args.batch_size]
                torch.cuda.synchronize()
                preprocess_start = time.perf_counter()
                prepared = [generation_input(tokenizer, r, PROMPTS[method], cfg['max_input_tokens']) for r in batch_rows]
                batch = padded_ids(tokenizer, [p[0] for p in prepared])
                torch.cuda.synchronize()
                preprocess_seconds = time.perf_counter()-preprocess_start
                tick = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**batch, do_sample=False, max_new_tokens=cfg['max_new_tokens'],
                                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                                            use_cache=True)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                for i, (row, (_, stat)) in enumerate(zip(batch_rows, prepared)):
                    decode_tick = time.perf_counter()
                    batch_continuation = output[i, batch['input_ids'].shape[1]:].tolist()
                    output_tokens, ended_with_eos = emitted_continuation(
                        batch_continuation, tokenizer.eos_token_id, tokenizer.pad_token_id)
                    raw = tokenizer.decode(output_tokens, skip_special_tokens=True)
                    by_id[row['topic']] = {**parsed_generation(raw, method, row), 'raw': raw, **stat,
                                          'output_tokens': len(output_tokens), 'output_token_ids':output_tokens,
                                          'output_ended_with_eos':ended_with_eos,
                                          'output_truncated':len(output_tokens)>=cfg['max_new_tokens'] and not ended_with_eos,
                                          'batch_seconds': seconds,
                                          'batch_size': len(batch_rows), 'preprocessing_batch_seconds':preprocess_seconds,
                                          'seconds_per_query_amortized': (seconds+preprocess_seconds)/len(batch_rows)+(time.perf_counter()-decode_tick),
                                          'output_at_limit': len(output_tokens) >= cfg['max_new_tokens']}
                dump(path, payload)
                print(f'GENERATED {method} {domain} {args.split} {len(by_id)}/{len(rows)}', flush=True)
            assert set(by_id) == {r['topic'] for r in rows}
            failed = sum(r['fallback'] for r in by_id.values())
            payload.update(complete=failed / max(1,len(rows)) < 0.25, count=len(rows), fallback_count=failed,
                           load_seconds=load_seconds, warmup_seconds=model._sweep_warmup_seconds, gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                           peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dump(path, payload)
            assert failed / max(1,len(rows)) < 0.25, f'生成解析大面积回退: {method}/{domain} {failed}/{len(rows)}，须定位'
            metadata(args.root, f'{method}-{domain}-{args.split}', start, queries=len(rows), fallback_count=failed)


def quretec(args):
    import torch
    from transformers import BertConfig, BertForTokenClassification, BertTokenizer
    path = model_path('quretec')
    start_load = time.perf_counter()
    tokenizer = BertTokenizer.from_pretrained(path, do_lower_case=True, local_files_only=True)
    bert_config = BertConfig.from_pretrained(path, local_files_only=True)
    bert_config.num_labels = 5
    model, info = BertForTokenClassification.from_pretrained(path, config=bert_config,
                        local_files_only=True, output_loading_info=True, torch_dtype=torch.float32)
    assert not info.get('mismatched_keys'), info
    assert not any('classifier' in k or k.startswith('bert.') for k in info['missing_keys']), info
    assert model.classifier.out_features == 5
    model = model.to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start_load
    warm_start = time.perf_counter()
    with torch.inference_mode():
        model(**tokenizer('warm up retrieval model', return_tensors='pt').to('cuda'))
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter()-warm_start
    for domain in args.domains:
        start = time.time()
        rows = selected(domain, args.split, args.root)
        target = args.root / domain / args.split / 'rewrites/08_quretec.json'
        spec = {'schema': SCHEMA, 'model': config()['models']['quretec'], 'input_sha': fingerprint(rows),
                'max_length': 300, 'word_split': 'whitespace', 'retention':'current-then-recent-history',
                'rel_label':2, 'token_type_ids':'all-zero', 'alignment':'first-wordpiece',
                'implementation':implementation(quretec)}
        fp = ensure_signature(target.with_suffix('.signature.json'), spec)
        payload = json.loads(target.read_text()) if target.exists() else {'fingerprint':fp, 'rows':{}}
        assert payload['fingerprint'] == fp
        by_id = payload['rows']
        for row in rows:
            if row['topic'] in by_id:
                continue
            tick = time.perf_counter()
            q = tokenizer.encode(row['query'], add_special_tokens=False)
            q_keep = q[:297]
            budget = 297 - len(q_keep)
            original_words = row['history'].split()
            pieces = [(w, tokenizer.tokenize(w) or [tokenizer.unk_token]) for w in original_words]
            retained, consumed = [], 0
            for word, tokens in reversed(pieces):
                if consumed + len(tokens) > budget:
                    break
                retained.append((word, tokens))
                consumed += len(tokens)
            retained.reverse()
            history_ids, mapping = [], []
            for word, tokens in retained:
                mapping.append((word, 1+len(history_ids)))
                history_ids.extend(tokenizer.convert_tokens_to_ids(tokens))
            ids = [tokenizer.cls_token_id] + history_ids + [tokenizer.sep_token_id] + q_keep + [tokenizer.sep_token_id]
            batch = {'input_ids':torch.tensor([ids], device='cuda'),
                     'attention_mask':torch.ones((1,len(ids)), dtype=torch.long, device='cuda'),
                     'token_type_ids':torch.zeros((1,len(ids)), dtype=torch.long, device='cuda')}
            torch.cuda.synchronize()
            with torch.inference_mode():
                labels = model(**batch).logits[0].argmax(-1).cpu().tolist()
            keep, seen = [], set(row['query'].lower().split())
            word_labels = []
            for word, position in mapping:
                label = labels[position]
                word_labels.append({'word':word, 'first_wordpiece':position, 'label':label})
                if label == 2 and word.lower() not in seen:
                    keep.append(word)
                    seen.add(word.lower())
            torch.cuda.synchronize()
            by_id[row['topic']] = {'queries':[row['query'] + (' ' + ' '.join(keep) if keep else '')],
                        'selected_words':keep, 'word_labels':word_labels, 'fallback':not bool(keep),
                        'history_words':len(original_words), 'retained_history_words':len(retained),
                        'query_tokens':len(q), 'input_tokens':len(ids), 'query_truncated':len(q)>len(q_keep),
                        'history_truncated':len(retained)<len(original_words), 'seconds':time.perf_counter()-tick}
            dump(target, payload)
        assert set(by_id) == {r['topic'] for r in rows}
        payload.update(complete=True, count=len(rows), loading_info=info, load_seconds=load_seconds, warmup_seconds=warmup_seconds,
                       gpu=os.environ['CUDA_VISIBLE_DEVICES'], peak_allocated_bytes=torch.cuda.max_memory_allocated())
        dump(target, payload)
        metadata(args.root, f'08_quretec-{domain}-{args.split}', start, queries=len(rows))


def deduplicate_token_inputs(token_lists):
    """完整 token ID 相同的模型输入共享一次推理，避免跨 batch 尾差制造假区分。"""
    unique, scatter, groups, lookup = [], [], [], {}
    for candidate_index, token_ids in enumerate(token_lists):
        key = tuple(token_ids)
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(token_ids)
            groups.append([])
        index = lookup[key]
        scatter.append(index)
        groups[index].append(candidate_index)
    evidence = [{'unique_index':i, 'token_sha256':fingerprint(token_ids),
                 'input_tokens':len(token_ids), 'candidate_indices':groups[i]}
                for i,token_ids in enumerate(unique)]
    return unique, scatter, evidence


def rerank(args):
    import inspect
    torch, tokenizer, model, load_seconds = gpu_modules('reranker')
    tokenizer.padding_side = 'left'
    no, yes = tokenizer.convert_tokens_to_ids('no'), tokenizer.convert_tokens_to_ids('yes')
    assert (no,yes) == (2152,9693), (no,yes)
    prefix = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
    max_length = config()['encoding']['reranker_tokens']
    # 预留 query <=512 token，避免长历史排挤 document；属于本组预算适配。
    query_limit = min(512, max_length//3)
    supports_last = 'logits_to_keep' in inspect.signature(model.forward).parameters
    for domain in args.domains:
        started = time.time()
        rows = selected(domain, args.split, args.root)
        ids, texts = corpus(domain)
        documents = dict(zip(ids,texts))
        candidates = read_run(run_path(args.root, domain, args.split, '14_hybrid'))
        assert set(candidates) == {r['topic'] for r in rows}
        target = run_path(args.root, domain, args.split, '15_qwenrerank')
        fp = ensure_signature(target.with_suffix('.signature.json'), {'schema':SCHEMA,
             'model':config()['models']['reranker'], 'candidate_sha':fingerprint(candidates),
             'query_sha':fingerprint(rows), 'max_length':max_length, 'query_limit':query_limit,
             'prefix':RERANK_PREFIX, 'suffix':RERANK_SUFFIX, 'dtype':'float32', 'tf32':False, 'cudnn_tf32':False,
             'position_ids':'attention_mask.cumsum(-1)-1; clamp_min0; padding0',
             'token_equivalence_policy':'complete_input_ids_dedup_per_query_then_scatter_shared_score',
             'implementation':implementation(rerank,query_ids,deduplicate_token_inputs)})
        checkpoint = target.with_suffix('.checkpoint.json')
        progress = json.loads(checkpoint.read_text()) if checkpoint.exists() else {'fingerprint':fp,'rows':{}}
        assert progress['fingerprint'] == fp
        def pair_ids(query, document):
            body_start = f'<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: '
            # 先截 query，再将完整 body 分词，与原生模板一致。
            body_tokens = tokenizer.encode(body_start + document, add_special_tokens=False)
            budget = max_length-len(prefix)-len(suffix)
            head_length = len(tokenizer.encode(body_start, add_special_tokens=False))
            result = prefix + body_tokens[:budget] + suffix
            return result, {'document_tokens_available':max(0,budget-head_length),
                            'document_truncated':len(body_tokens)>budget, 'body_source_tokens':len(body_tokens)}
        def score(ids_batch):
            inputs = padded_ids(tokenizer, ids_batch)
            positions = (inputs['attention_mask'].cumsum(-1)-1).clamp_min(0)
            inputs['position_ids'] = positions.masked_fill(inputs['attention_mask']==0,0)
            with torch.inference_mode():
                output = model(**inputs, **({'logits_to_keep':1} if supports_last else {})).logits[:, -1, :]
                values = torch.softmax(torch.stack([output[:,no].float(),output[:,yes].float()],dim=1),dim=1)[:,1]
            return values.cpu().numpy()
        batch_consistency_checked = False
        for row in rows:
            topic = row['topic']
            if topic in progress['rows']:
                continue
            torch.cuda.synchronize()
            online_start = time.perf_counter()
            q_inputs, q_stats = query_ids(tokenizer,[row],query_limit)
            query = tokenizer.decode(q_inputs['input_ids'][0].tolist(), skip_special_tokens=True)
            prepared = [pair_ids(query,documents[d]) for d,_ in candidates[topic]]
            unique_inputs, scatter, equivalence_groups = deduplicate_token_inputs([p[0] for p in prepared])
            values, latencies, diagnostic_seconds = [], [], 0.0
            for offset in range(0,len(unique_inputs),args.batch_size):
                batch_ids = unique_inputs[offset:offset+args.batch_size]
                torch.cuda.synchronize()
                tick = time.perf_counter()
                v = score(batch_ids)
                torch.cuda.synchronize()
                latencies.append(time.perf_counter()-tick)
                values.extend(float(x) for x in v)
            unique_values = values
            values = [unique_values[i] for i in scatter]
            if not batch_consistency_checked:
                diagnostic_start = time.perf_counter()
                singles = np.asarray([score([item[0]])[0] for item in prepared])
                batched = np.asarray(values)
                candidate_ids = [d for d,_ in candidates[topic]]
                batch_order = sorted(range(len(values)), key=lambda i:(-batched[i],candidate_ids[i]))
                single_order = sorted(range(len(values)), key=lambda i:(-singles[i],candidate_ids[i]))
                batch_check = {'topic':topic, 'batch_size':args.batch_size,
                     'candidate_count':len(candidate_ids), 'unique_count':len(unique_inputs),
                     'duplicate_count':len(candidate_ids)-len(unique_inputs),
                     'equivalence_groups':equivalence_groups,
                     'batch':batched.tolist(), 'single':singles.tolist(),
                     'atol':1e-5, 'rtol':1e-4, 'dtype':'float32', 'tf32':False,
                     'max_abs_diff':float(np.max(np.abs(batched-singles))),
                     'allclose':bool(np.allclose(batched,singles,atol=1e-5,rtol=1e-4)),
                     'same_order':[candidate_ids[i] for i in batch_order]==[candidate_ids[i] for i in single_order],
                     'batch_order':[candidate_ids[i] for i in batch_order],
                     'single_order':[candidate_ids[i] for i in single_order]}
                progress['batch_consistency'] = batch_check
                dump(target.with_suffix('.numeric.json'), batch_check)
                assert batch_check['allclose'], batch_check
                assert batch_check['same_order'], batch_check
                batch_consistency_checked = True
                torch.cuda.synchronize()
                diagnostic_seconds += time.perf_counter()-diagnostic_start
            pairs = sorted(zip([d for d,_ in candidates[topic]],values), key=lambda x:(-x[1],x[0]))
            assert {d for d,_ in pairs} == {d for d,_ in candidates[topic]}
            torch.cuda.synchronize()
            online_seconds = time.perf_counter()-online_start-diagnostic_seconds
            progress['rows'][topic] = {'pairs':pairs,'batch_seconds':latencies,'online_seconds':online_seconds,'diagnostic_seconds':diagnostic_seconds,'query':q_stats[0],
                                      'document_stats':[p[1] for p in prepared],
                                      'unique_count':len(unique_inputs),'duplicate_count':len(prepared)-len(unique_inputs),
                                      'equivalence_groups':equivalence_groups}
            dump(checkpoint,progress)
            print(f'RERANKED {domain} {args.split} {len(progress["rows"])}/{len(rows)}',flush=True)
        assert set(progress['rows']) == {r['topic'] for r in rows}
        write_run(target,{q:v['pairs'] for q,v in progress['rows'].items()})
        dump(target.with_suffix('.timing.json'), {'load_seconds':load_seconds,'warmup_seconds':model._sweep_warmup_seconds,
             'seconds_by_query':{q:v['online_seconds'] for q,v in progress['rows'].items()},
             'model_compute_seconds_by_query':{q:sum(v['batch_seconds']) for q,v in progress['rows'].items()},
             'includes':'query+document tokenization, CUDA inference for 100 candidates, sorting; excludes checkpoint write',
             'truncation':{q:{'query':v['query'],'documents':v['document_stats']} for q,v in progress['rows'].items()},
             'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],
             'dtype':'float32', 'tf32':False, 'cudnn_tf32':False,
             'position_ids':'attention_mask.cumsum(-1)-1; clamp_min0; padding0',
             'batch_consistency':progress.get('batch_consistency'),
             'token_equivalence_policy':'complete_input_ids_dedup_per_query_then_scatter_shared_score',
             'unique_count_by_query':{q:v['unique_count'] for q,v in progress['rows'].items()},
             'duplicate_count_by_query':{q:v['duplicate_count'] for q,v in progress['rows'].items()}})
        metadata(args.root, f'15_qwenrerank-{domain}-{args.split}', started, queries=len(rows))


def remaining_rerank_domains(root, domains, split):
    """只复用完整且与当前输入/核心实现一致的 M15 域，保持原计时。"""
    remaining = []
    for domain in domains:
        target = run_path(root,domain,split,'15_qwenrerank')
        signature_path = target.with_suffix('.signature.json')
        checkpoint_path = target.with_suffix('.checkpoint.json')
        timing_path = target.with_suffix('.timing.json')
        if not all(p.exists() for p in (target,signature_path,checkpoint_path,timing_path)):
            remaining.append(domain)
            continue
        rows = selected(domain,split,root)
        topics = {r['topic'] for r in rows}
        candidates = read_run(run_path(root,domain,split,'14_hybrid'))
        assert set(candidates)==topics, f'M14 话题不完整: {domain}'
        max_length = config()['encoding']['reranker_tokens']
        expected = {'schema':SCHEMA,'model':config()['models']['reranker'],
             'candidate_sha':fingerprint(candidates),'query_sha':fingerprint(rows),
             'max_length':max_length,'query_limit':min(512,max_length//3),
             'prefix':RERANK_PREFIX,'suffix':RERANK_SUFFIX,'dtype':'float32','tf32':False,'cudnn_tf32':False,
             'position_ids':'attention_mask.cumsum(-1)-1; clamp_min0; padding0',
             'token_equivalence_policy':'complete_input_ids_dedup_per_query_then_scatter_shared_score',
             'implementation':implementation(rerank,query_ids,deduplicate_token_inputs)}
        stored = json.loads(signature_path.read_text())
        assert stored=={'fingerprint':fingerprint(expected),'spec':expected}, f'M15 完整域指纹不匹配: {domain}'
        checkpoint = json.loads(checkpoint_path.read_text())
        assert checkpoint['fingerprint']==stored['fingerprint'], f'M15 checkpoint 指纹错误: {domain}'
        assert set(checkpoint['rows'])==topics, f'M15 checkpoint 不完整: {domain}'
        assert target.with_suffix('.scores.json').exists(), f'M15 缺少原始分数: {domain}'
        run = read_run(target)
        assert set(run)==topics, f'M15 run 不完整: {domain}'
        assert run=={q:r['pairs'] for q,r in checkpoint['rows'].items()}, f'M15 run/checkpoint 不一致: {domain}'
        encoded = read_run(target,raw=False)
        assert set(encoded)==topics
        for topic,pairs in run.items():
            assert len(pairs)==100 and len({d for d,_ in pairs})==100
            assert all(math.isfinite(score) for _,score in pairs)
            assert [d for d,_ in encoded[topic]]==[d for d,_ in pairs], f'M15 TREC 排序不一致: {domain}/{topic}'
            assert {d for d,_ in pairs}=={d for d,_ in candidates[topic]}, f'M15 改变候选集合: {domain}/{topic}'
        timing = json.loads(timing_path.read_text())
        assert set(timing['seconds_by_query'])==topics, f'M15 timing 不完整: {domain}'
        assert timing['dtype']=='float32' and timing['tf32'] is False and timing['cudnn_tf32'] is False
        check = checkpoint['batch_consistency']
        assert check['candidate_count']==100 and check['allclose'] and check['same_order'], f'M15 数值验收未通过: {domain}'
        print(f'SKIPPED complete M15 {domain} {len(topics)} queries; verified inputs/source/ranking/timing',flush=True)
    return remaining


if __name__ == '__main__':
    main()
