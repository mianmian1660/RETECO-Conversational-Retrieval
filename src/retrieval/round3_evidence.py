"""Round-3 evidence builder: candidates, first chunk, best chunk and fit counts.

Reads only frozen S/R artifacts and the corpus.  Outputs
``T/evidence/<domain>/<split>.json`` (contract ``round3-evidence-v1``).

Per topic the first 30 N01 documents are the main candidates; N01 ranks
31-100 are copied unchanged into ``tail``.  ``n01_100`` additionally carries
the first-block evidence for the complete N01 order (G/H rows) and
``source_30`` holds the BM25-30, DIVER-30 and deduplicated union candidates.
For every main candidate we re-create the frozen first block with the DIVER
tokenizer and the ``round2_chunks`` 512/128 window rule, assert that its
token ids are exactly the old index's first chunk, and locate the
highest-scoring chunk (first or appended) with the same query vector
construction and parent scatter-max as ``round2_search.py``.

A 2e-6 absolute tolerance is checked against the recorded first-block
(``baseline``) and full-document (``n01``) scores, plus a same-environment
GPU/CPU reference.  The legacy check requires the old numerical stack: with
transformers 5 / torch 2.14 the DIVER query vector itself drifts (~1e-3), so
by default the legacy delta is recorded and printed as a warning while the
same-environment GPU/CPU 2e-6 check stays mandatory.  ``--strict-legacy``
turns the legacy 2e-6 gate back into a hard assertion (use it with the old
torch 2.6 / transformers 4.57 stack); emitted chunk text is identical either
way.

``split=fit`` uses ``R/<d>/fit/baseline.trec`` (DIVER first block) for the
prior counts; S has no fit BM25 run, so ``bm25_rank`` is null there.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import importlib.metadata
import json
import os
import time

import numpy as np

from common.base import (REPO, config, corpus, dump, fingerprint, model_path,
                         partition, queries, sha)
from common.round2 import keep, query_tokens
from methods.neural import gpu_modules, load_index, padded_ids
from retrieval.round2_chunks import windows

SCHEMA = 'round3-evidence-v1'
DEFAULT_S = 'runs/method-sweep-20261202'
DEFAULT_R = 'runs/round2-five-20261202'
ATOL = 2e-6


# --------------------------------------------------------------------------- paths
def _first(cfg, keys, default):
    for key in keys:
        value = cfg.get(key)
        if value:
            return value
    return default


def resolve(args):
    cfg_path = args.config
    cfg = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}
    sources = cfg.get('sources', cfg.get('source_roots', {}))
    S = REPO / (_first(sources, ['method_sweep', 'method_sweep_root', 'S'], None)
                or cfg.get('old_root') or cfg.get('method_sweep_root') or DEFAULT_S)
    R = REPO / (_first(sources, ['round2', 'round2_root', 'R'], None)
                or cfg.get('round2_root') or cfg.get('round2') or DEFAULT_R)
    if args.root is not None:
        root = args.root
    else:
        assert cfg.get('root'), ('configs/round3.json 缺少 root；请用 --root 指定运行根 T')
        root = REPO / cfg['root']
    selected = getattr(args, 'domain_list', None) or getattr(args, 'domain_list_plural', None)
    domains = selected or cfg.get('domains') or config()['domains']
    rule = cfg.get('chunk', {})
    chunk_tokens = int(rule.get('tokens', cfg.get('chunk_tokens', 512)))
    overlap = int(rule.get('overlap', cfg.get('chunk_overlap', 128)))
    config_path = cfg_path if cfg_path.exists() else REPO / 'configs/method_sweep.json'
    return {'cfg': cfg, 'S': S, 'R': R, 'root': root, 'domains': domains,
            'chunk_tokens': chunk_tokens, 'overlap': overlap,
            'gpus': cfg.get('gpus') or config()['gpus'],
            'config_sha': sha(config_path), 'config_path': config_path}


def split_rows(domain, split):
    """Same split rule as round2.rows_for, without the round-two dev freeze guard."""
    if split == 'dev':
        return queries(domain, 'dev')
    rows = queries(domain, 'train')
    if split in ('fit', 'valid'):
        held = set(partition(rows, config()['seed'], config()['validation_fraction'])
                   ['train' if split == 'fit' else 'valid'])
        rows = [r for r in rows if r['topic'] in held]
    return rows


def bind_gpu(paths):
    """The orchestrator leaves evidence jobs unbound; default to the first authorized card."""
    allowed = [str(gpu) for gpu in paths['gpus']]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = allowed[0]
    else:
        assert visible in allowed, f'CUDA_VISIBLE_DEVICES={visible} 不在授权卡 {allowed}'
    return os.environ['CUDA_VISIBLE_DEVICES']


def load_trec(path):
    """Preserve TREC order; reject duplicate docs or gapped ranks."""
    run = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        topic, _, doc, rank, _score, _tag = line.split()
        assert int(rank) == len(run.setdefault(topic, [])) + 1, (path, topic, rank)
        run[topic].append(doc)
    for topic, docs in run.items():
        assert len(docs) == len(set(docs)), (path, topic)
    return run


def load_scores(path):
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {topic: {doc: float(score) for doc, score in pairs} for topic, pairs in payload.items()}


def shard_topics(topics, shard, shards):
    def bucket(topic):
        return int(hashlib.sha256(topic.encode('utf-8')).hexdigest(), 16) % shards
    return [topic for topic in topics if bucket(topic) == shard]


def run_paths(paths, domain, split):
    return {'n01': paths['R'] / domain / split / 'n01.trec',
            'baseline': paths['R'] / domain / split / 'baseline.trec',
            'b1': paths['S'] / domain / split / 'b1.trec'}


def source_refs(paths, domain, split):
    out = {}
    for name, path in run_paths(paths, domain, split).items():
        out[name] = str(path.relative_to(REPO)) if path.exists() else None
    return out


# --------------------------------------------------------------------------- chunks
def ensure_special_token_api(tokenizer):
    """transformers>=5 tokenizer backends dropped build_inputs_with_special_tokens.

    The frozen DIVER tokenizer (Qwen2) adds no special tokens, so the exact
    equivalent is the identity.  Patching the instance keeps round2.py's
    query_construction untouched.
    """
    if hasattr(tokenizer, 'build_inputs_with_special_tokens'):
        return
    assert tokenizer.num_special_tokens_to_add(False) == 0, \
        'tokenizer adds special tokens but lacks build_inputs_with_special_tokens'
    tokenizer.build_inputs_with_special_tokens = lambda ids, pair_ids=None, **kw: list(ids)


def document_tokens(tokenizer, text, chunk_tokens, overlap):
    """Return content token ids, window spans, first sequence and decoded text."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    capacity = chunk_tokens - tokenizer.num_special_tokens_to_add(False)
    spans = list(windows(len(tokens), capacity, overlap))
    first_ids = tokenizer.build_inputs_with_special_tokens(tokens[spans[0][0]:spans[0][1]])
    frozen = tokenizer(text, truncation=True, max_length=chunk_tokens)['input_ids']
    assert first_ids == frozen, 'first chunk differs from the frozen DIVER index'
    return tokens, spans, first_ids


def extra_arrays(complete, folder):
    arrays = []
    for shard in complete['shards']:
        path = folder / f"extra-{shard['begin']:07d}.npy"
        assert path.exists() and sha(path) == shard['sha256'], f'extra shard changed: {path}'
        arrays.append(np.load(path))
    if not arrays:
        return np.empty((0, ), dtype=np.float16)
    return np.concatenate(arrays)


# --------------------------------------------------------------------------- scoring
def query_vector(torch, tok, model, row):
    token_ids, _stats = query_tokens(tok, row, keep(), 'append')
    batch = padded_ids(tok, [token_ids])
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        # Identical to round2_search.py (single sequence, no padding).
        return torch.nn.functional.normalize(hidden[:, -1].float(), dim=-1)[0]


def score_candidate(torch, scores_first, extra_scores, mapping_by_parent, parent,
                    tokens, spans, first_ids, tok):
    first_score = float(scores_first[parent])
    best_chunk, best_score, best_text = 0, first_score, tok.decode(first_ids, skip_special_tokens=True)
    begin, end = spans[0]
    best_begin, best_end = begin, end
    best_tokens = len(first_ids)
    for row, record in mapping_by_parent.get(parent, []):
        value = float(extra_scores[row])
        if value > best_score:
            chunk_begin, chunk_end = record['begin'], record['end']
            sequence = tok.build_inputs_with_special_tokens(tokens[chunk_begin:chunk_end])
            assert fingerprint(sequence) == record['token_sha'], 'extra chunk token mismatch'
            best_chunk, best_score = record['chunk'], value
            best_text = tok.decode(sequence, skip_special_tokens=True)
            best_begin, best_end, best_tokens = chunk_begin, chunk_end, len(sequence)
    return {'best_chunk': best_chunk, 'best_tokens': best_tokens, 'best_score': best_score,
            'first_score': first_score, 'text_equal': best_text == tok.decode(first_ids, skip_special_tokens=True),
            'best_begin': best_begin, 'best_end': best_end, 'best_text': best_text}


def evidence_fingerprint(meta):
    return fingerprint(meta)


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# --------------------------------------------------------------------------- domain
def build_domain(args):
    paths = resolve(args)
    domain, split = args.domain, args.split
    out_dir = paths['root'] / 'evidence' / domain
    out_dir.mkdir(parents=True, exist_ok=True)

    input_paths = run_paths(paths, domain, split)
    sources = {name: (sha(path) if path.exists() else None) for name, path in input_paths.items()}
    complete_path = paths['R'] / 'indexes' / domain / 'complete.json'
    mapping_path = paths['R'] / 'indexes' / domain / 'extra.mapping.json'
    versions = {name: _version(name) for name in ('torch', 'transformers', 'numpy')}
    meta = {'schema': SCHEMA, 'domain': domain, 'split': split,
            'config_sha': paths['config_sha'], 'source_sha': sources,
            'input_refs': source_refs(paths, domain, split),
            'chunk_rule': {'tokens': paths['chunk_tokens'], 'overlap': paths['overlap']},
            'versions': versions, 'strict_legacy': bool(args.strict_legacy),
            'legacy_atol': ATOL,
            'candidate_source': 'n01' if input_paths['n01'].exists() else 'baseline',
            # fit has no N01 run: n01_100 repeats the DIVER baseline order.
            'n01_100_source': 'n01' if input_paths['n01'].exists() else 'baseline'}
    fp = evidence_fingerprint(meta)

    # Resume at part/final granularity.
    final_path = out_dir / f'{split}.json'
    if args.shards == 1 and not args.force and final_path.exists():
        # Idempotent: the orchestrator runs `baselines` (all domains) and then
        # per-domain `evidence` jobs; identical fingerprints must not rebuild.
        old = json.loads(final_path.read_text(encoding='utf-8'))
        if old.get('evidence_fingerprint') == fp:
            print(f'EVIDENCE SKIP {domain} {split} (complete)', flush=True)
            return old
    if args.shards > 1:
        part_path = out_dir / f'{split}.part{args.shard:02d}-of-{args.shards:02d}.json'
        if not args.force and part_path.exists():
            old = json.loads(part_path.read_text(encoding='utf-8'))
            if old.get('evidence_fingerprint') == fp:
                print(f'EVIDENCE SKIP {domain} {split} shard {args.shard}/{args.shards}', flush=True)
                return finalize(paths, domain, split, args.shards, fp)

    if not input_paths['baseline'].exists():
        raise FileNotFoundError(input_paths['baseline'])
    baseline = load_trec(input_paths['baseline'])
    b1 = load_trec(input_paths['b1']) if input_paths['b1'].exists() else {}
    n01 = load_trec(input_paths['n01']) if input_paths['n01'].exists() else None
    baseline_scores = load_scores(input_paths['baseline'].with_suffix('.scores.json'))
    n01_scores = load_scores(input_paths['n01'].with_suffix('.scores.json')) if n01 is not None else None

    rows = split_rows(domain, split)
    topics = [r['topic'] for r in rows]
    if n01 is not None:
        assert set(n01) == set(topics), f'{domain}/{split}: n01 topics != split topics'
    assert set(baseline) == set(topics), f'{domain}/{split}: baseline topics != split topics'
    mine = shard_topics(topics, args.shard, args.shards)
    row_by_topic = {r['topic']: r for r in rows}

    ids, texts = corpus(domain)
    lookup = {doc: i for i, doc in enumerate(ids)}
    complete = json.loads(complete_path.read_text(encoding='utf-8'))
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    assert sha(mapping_path) == complete['mapping_sha'], 'extra mapping changed'
    assert len(complete['token_counts']) == len(ids), 'token_counts length mismatch'
    token_counts = complete['token_counts']

    use_gpu = split != 'fit' and not args.no_best
    if use_gpu:
        bind_gpu(paths)
        torch, tok, model, load_seconds = gpu_modules('diver')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    else:
        from transformers import AutoTokenizer
        torch = None
        tok = AutoTokenizer.from_pretrained(model_path('diver'), local_files_only=True)
        model = None
        load_seconds = 0.0
    ensure_special_token_api(tok)
    capacity = paths['chunk_tokens'] - tok.num_special_tokens_to_add(False)
    assert capacity == paths['chunk_tokens'], 'frozen DIVER tokenizer adds special tokens'

    started = time.perf_counter()
    numeric = {'baseline_checks': 0, 'baseline_max_abs_error': None,
               'baseline_top100_same_order': [], 'baseline_same_order': None,
               'n01_checks': 0, 'n01_max_abs_error': None,
               'backend_max_abs_error': None, 'backend_topic': None,
               'atol': ATOL, 'strict_legacy': bool(args.strict_legacy),
               'legacy_within_tolerance': None}
    evidence_topics = {}
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
        old_ids, old_matrix, old_fp = load_index(paths['S'], domain, 'diver')
        assert old_ids == ids, 'corpus order differs from frozen DIVER index'
        folder = paths['R'] / 'indexes' / domain
        extras = extra_arrays(complete, folder)
        assert extras.shape[0] == complete['extra_chunks'] == len(mapping)
        parents = np.asarray([m['parent'] for m in mapping], dtype=np.int64)
        mapping_by_parent = {}
        for row, record in enumerate(mapping):
            assert ids[record['parent']] == record['doc_id'], 'mapping parent/doc mismatch'
            mapping_by_parent.setdefault(record['parent'], []).append((row, record))
        document_matrix = torch.from_numpy(old_matrix.astype(np.float32)).to('cuda')
        extra_matrix = (torch.from_numpy(extras.astype(np.float32)).to('cuda')
                        if len(extras) else None)
        torch.cuda.synchronize()
    else:
        mapping_by_parent = {}
        for record in mapping:
            mapping_by_parent.setdefault(record['parent'], []).append(record)
        old_matrix = None

    token_cache = {}

    def tokens_for(index):
        if index not in token_cache:
            text = texts[index]
            token_cache[index] = document_tokens(tok, text, paths['chunk_tokens'], paths['overlap'])
        return token_cache[index]

    for topic in mine:
        row = row_by_topic[topic]
        order = n01[topic] if n01 is not None else baseline[topic]
        assert len(order) == 100 and len(set(order)) == 100, f'{domain}/{split}/{topic}: not 100 unique'
        main, tail = order[:30], [[doc, rank] for rank, doc in enumerate(order[30:], 31)]
        vector = None
        if use_gpu:
            vector = query_vector(torch, tok, model, row)
            with torch.inference_mode():
                scores_first = torch.mv(document_matrix, vector).cpu().numpy()
                extra_scores = (torch.mv(extra_matrix, vector).cpu().numpy()
                                if extra_matrix is not None else np.empty((0,), np.float32))
            if numeric['backend_max_abs_error'] is None:
                # Same-environment CPU reference, mirroring round2_search.py.
                reference = np.concatenate([
                    old_matrix[b:b + 8192].astype(np.float32) @ vector.cpu().numpy()
                    for b in range(0, len(ids), 8192)]).astype(np.float32)
                error = float(np.max(np.abs(reference - scores_first)))
                assert error <= ATOL, (domain, 'GPU/CPU backend', error)
                numeric['backend_max_abs_error'] = error
                numeric['backend_topic'] = topic
            if baseline_scores is not None:
                for doc in baseline[topic]:
                    index = lookup[doc]
                    error = abs(float(scores_first[index]) - baseline_scores[topic][doc])
                    numeric['baseline_checks'] += 1
                    numeric['baseline_max_abs_error'] = max(numeric['baseline_max_abs_error'] or 0.0, error)
                    assert not args.strict_legacy or error <= ATOL, (
                        domain, split, topic, doc, error,
                        'legacy score drift; use --strict-legacy only with the old 2.6/4.57 stack')
                reference_order = [ids[i] for i in
                                   np.argsort(-scores_first, kind='stable')[:100]]
                numeric['baseline_top100_same_order'].append(reference_order == baseline[topic])
            if n01_scores is not None:
                parent_max = scores_first.copy()
                if extra_scores.size:
                    np.maximum.at(parent_max, parents, extra_scores)
                for doc in main:
                    error = abs(float(parent_max[lookup[doc]]) - n01_scores[topic][doc])
                    numeric['n01_checks'] += 1
                    numeric['n01_max_abs_error'] = max(numeric['n01_max_abs_error'] or 0.0, error)
                    assert not args.strict_legacy or error <= ATOL, (
                        domain, split, topic, doc, error,
                        'legacy score drift; use --strict-legacy only with the old 2.6/4.57 stack')

        diver_by_rank = {doc: rank for rank, doc in enumerate(baseline[topic], 1)}
        bm25_by_rank = {doc: rank for rank, doc in enumerate(b1.get(topic, []), 1)}

        def first_parts(doc):
            index = lookup[doc]
            tokens, spans, first_ids = tokens_for(index)
            assert len(tokens) == token_counts[index], 'untruncated token count mismatch'
            return index, tokens, spans, first_ids

        def first_entry(doc):
            index, tokens, _spans, first_ids = first_parts(doc)
            return {'doc_id': doc,
                    'first_text': tok.decode(first_ids, skip_special_tokens=True),
                    'first_tokens': len(first_ids), 'full_tokens': token_counts[index]}

        candidates = []
        for rank, doc in enumerate(main, 1):
            index, tokens, spans, first_ids = first_parts(doc)
            record = {**first_entry(doc), 'n01_rank': rank,
                      'diver_rank': diver_by_rank.get(doc), 'bm25_rank': bm25_by_rank.get(doc)}
            if use_gpu:
                record.update(score_candidate(torch, scores_first, extra_scores, mapping_by_parent,
                                              index, tokens, spans, first_ids, tok))
            else:
                record.update({'best_chunk': None, 'best_tokens': None, 'best_score': None,
                               'first_score': None, 'text_equal': None,
                               'best_begin': None, 'best_end': None, 'best_text': None})
            candidates.append(record)

        # G/H support: first-block evidence for the complete N01 order (1-100).
        n01_100 = []
        for rank, doc in enumerate(order, 1):
            entry = first_entry(doc)
            n01_100.append({'doc_id': doc, 'n01_rank': rank,
                            'first_text': entry['first_text'], 'first_tokens': entry['first_tokens'],
                            'diver_rank': diver_by_rank.get(doc), 'bm25_rank': bm25_by_rank.get(doc)})

        def ranked_source(docs, source):
            out = []
            for rank, doc in enumerate(docs, 1):
                entry = first_entry(doc)
                out.append({'doc_id': doc, 'source': source, 'source_rank': rank,
                            'n01_rank': (order.index(doc) + 1 if doc in order else None),
                            'diver_rank': diver_by_rank.get(doc), 'bm25_rank': bm25_by_rank.get(doc),
                            'first_text': entry['first_text'], 'first_tokens': entry['first_tokens']})
            return out

        diver_30 = ranked_source(baseline[topic][:30], 'diver')
        bm25_30 = ranked_source(b1.get(topic, [])[:30], 'bm25')
        union_docs = list(main)
        for doc in b1.get(topic, [])[:30]:
            if doc not in union_docs:
                union_docs.append(doc)
        union_entries = ranked_source(union_docs, 'union')
        # Export-only fill to 100: union order, then remaining N01 ranks 31-100.
        fill = list(union_docs) + [doc for doc in order if doc not in union_docs]
        fill = fill[:100]
        source_30 = {
            'bm25': bm25_30, 'diver': diver_30, 'union': union_entries,
            'union_fill_100': fill,
            'diagnostic': {
                'union_size': len(union_docs), 'added_over_n01_30': len(union_docs) - len(main),
                'note': 'union adds BM25-30 documents; not the same budget as fixed N01-30',
                'fill_100_export_only': True,
            },
        }

        evidence_topics[topic] = {
            'query': row['query'], 'history': row['history'],
            'conversation': row['conversation'], 'depth': row['depth'],
            'candidates': candidates, 'tail': tail,
            'n01_100': n01_100, 'source_30': source_30,
        }

    if numeric['baseline_top100_same_order']:
        numeric['baseline_same_order'] = all(numeric['baseline_top100_same_order'])
    legacy_max = max(numeric['baseline_max_abs_error'] or 0.0,
                     numeric['n01_max_abs_error'] or 0.0)
    numeric['legacy_max_abs_error'] = legacy_max
    numeric['legacy_within_tolerance'] = legacy_max <= ATOL
    if not numeric['legacy_within_tolerance']:
        print(f'WARNING {domain} {split}: legacy score drift {legacy_max:.3e} > {ATOL:g} '
              f'(torch {versions.get("torch")}, transformers {versions.get("transformers")}); '
              f'recorded, chunk selection verified structurally', flush=True)
    union_candidates = sum(len(v['source_30']['union']) for v in evidence_topics.values())
    union_added = sum(v['source_30']['diagnostic']['added_over_n01_30']
                      for v in evidence_topics.values())
    if use_gpu:
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        del document_matrix
        if extra_matrix is not None:
            del extra_matrix
        torch.cuda.empty_cache()
    else:
        peak = 0.0
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')

    part = dict(meta)
    part.update({
        'evidence_fingerprint': fp,
        'topics': evidence_topics,
        'stats': {
            'domain': domain, 'split': split, 'queries': len(evidence_topics),
            'seconds': time.perf_counter() - started,
            'load_seconds': load_seconds, 'gpu': gpu,
            'peak_gpu_gb': round(peak, 4),
            'shard': args.shard, 'shards': args.shards,
            'numeric': numeric,
            'g_union': {'candidates': union_candidates,
                        'added_over_n01_30': union_added,
                        'extra_model_pairs': union_added,
                        'note': 'union候选增加量与需新增的逐篇打分对数；不与固定30篇同预算'},
            'versions': versions,
            'token_counts_ref': {'path': str(complete_path.relative_to(REPO)),
                                 'sha': sha(complete_path), 'count': len(token_counts),
                                 'field': 'token_counts'},
            'model': config()['models']['diver'],
        },
    })

    if args.shards == 1:
        dump(final_path, part)
        print(f'EVIDENCE COMPLETE {domain} {split} topics={len(evidence_topics)} '
              f'seconds={part["stats"]["seconds"]:.1f} peak_gb={peak:.2f}', flush=True)
        return part
    dump(part_path, part)
    print(f'EVIDENCE PART {domain} {split} {args.shard}/{args.shards} '
          f'topics={len(evidence_topics)} seconds={part["stats"]["seconds"]:.1f}', flush=True)
    return finalize(paths, domain, split, args.shards, fp)


def finalize(paths, domain, split, shards, fp):
    out_dir = paths['root'] / 'evidence' / domain
    parts = [out_dir / f'{split}.part{i:02d}-of-{shards:02d}.json' for i in range(shards)]
    if not all(p.exists() for p in parts):
        return None
    loaded = [json.loads(p.read_text(encoding='utf-8')) for p in parts]
    for payload in loaded:
        assert payload['evidence_fingerprint'] == fp, 'shard fingerprint mismatch'
        assert payload['domain'] == domain and payload['split'] == split
    topics = {}
    for payload in loaded:
        for topic, value in payload['topics'].items():
            assert topic not in topics, f'duplicate topic across shards: {topic}'
            topics[topic] = value
    expected = {r['topic'] for r in split_rows(domain, split)}
    assert set(topics) == expected, f'{domain}/{split}: assembled topics incomplete'
    final = dict(loaded[0])
    final.pop('part', None)
    final['topics'] = topics
    final['stats'] = {
        'domain': domain, 'split': split, 'queries': len(topics),
        'seconds': sum(p['stats']['seconds'] for p in loaded),
        'gpu': loaded[0]['stats']['gpu'],
        'peak_gpu_gb': max(p['stats']['peak_gpu_gb'] for p in loaded),
        'shards': [p['stats'] for p in loaded],
        'g_union': {'candidates': sum(p['stats']['g_union']['candidates'] for p in loaded),
                    'added_over_n01_30': sum(p['stats']['g_union']['added_over_n01_30'] for p in loaded),
                    'extra_model_pairs': sum(p['stats']['g_union']['extra_model_pairs'] for p in loaded),
                    'note': 'union候选增加量与需新增的逐篇打分对数；不与固定30篇同预算'},
        'numeric': {'by_shard': [p['stats']['numeric'] for p in loaded]},
        'versions': loaded[0]['stats']['versions'],
        'token_counts_ref': loaded[0]['stats']['token_counts_ref'],
        'model': loaded[0]['stats']['model'],
    }
    dump(out_dir / f'{split}.json', final)
    print(f'EVIDENCE COMPLETE {domain} {split} topics={len(topics)} '
          f'seconds={final["stats"]["seconds"]:.1f}', flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default=None,
                        help="optional 'baselines' (all domains of --split; orchestrator stage A)")
    parser.add_argument('--config', type=Path, default=REPO / 'configs/round3.json')
    parser.add_argument('--root', type=Path, help='override run root T')
    parser.add_argument('--domain', action='append', dest='domain_list',
                        help='single domain (repeatable)')
    parser.add_argument('--domains', nargs='+', dest='domain_list_plural')
    parser.add_argument('--split', choices=['fit', 'valid', 'train', 'dev'], default='valid')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true',
                        help='compatibility flag; identical outputs are skipped by default')
    parser.add_argument('--force', action='store_true', help='rebuild even if fingerprints match')
    parser.add_argument('--no-best', action='store_true',
                        help='skip GPU query/best-chunk scoring (fit counts only)')
    parser.add_argument('--strict-legacy', action='store_true',
                        help='hard-fail when recorded legacy scores differ by >2e-6 '
                             '(only reproducible with torch 2.6 / transformers 4.57)')
    args = parser.parse_args()
    assert args.command in (None, 'baselines'), args.command
    assert 0 <= args.shard < args.shards
    paths = resolve(args)
    selected = args.domain_list or args.domain_list_plural
    if args.command == 'baselines':
        assert not selected, "'baselines' builds every configured domain; do not pass --domain"
        domains = paths['domains']
    else:
        domains = selected or paths['domains']
    for domain in domains:
        args.domain = domain
        build_domain(args)


if __name__ == '__main__':
    main()
