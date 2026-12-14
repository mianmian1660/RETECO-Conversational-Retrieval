#!/usr/bin/env python3
"""M01–M07: shared-candidate learning, corpus word vectors and history selection.

CPU stages (w2v, prepare, retrieve, rm3) use the official Python 3.12 environment.
GPU stages (validate, refit, predict, w2v-retrieve) use .venv-sweep. No torch import
occurs in a CPU stage. Artifacts are server-only. See docs/十五方案课内实现.md.
"""

import sys
import argparse
from collections import Counter
import json
import inspect
import math
from pathlib import Path
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C

SEEDS = (42, 43, 44)
SELECT_STOP = C.STOP - {'no', 'not'}
METHODS = ('01_nb', '02_lr', '03_mlp', '05_dan', '06_bigru')
FEATURE_NAMES = ['current_bm25', 'history_bm25', 'full_bm25', 'current_cover',
                 'history_cover', 'current_idf_cover', 'history_idf_cover',
                 'last_history_cover', 'identifier_cover', 'cover_product',
                 'inverse_rank', 'log_rank', 'log_doc_length', 'doc_precision',
                 'current_depth', 'history_depth']


def base(root):
    p = Path(root) / 'classical'
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def signature(args, stage, extra=None):
    return C.fingerprint({'stage': stage, 'config': C.config(), 'domains': args.domains,
                          'source': C.fingerprint(inspect.getsource(globals()[stage.replace('-', '_')])), 'schema': 1, 'extra': extra})


def finished(path, sig):
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    assert value['signature'] == sig, f'Existing artifact differs: {path}; use another --root'
    return True


def complete(path, sig, **values):
    C.dump(path, {'signature': sig, **values})


def valid_rows(domain, split, root=None):
    artifact = base(root) / domain / f'{"train" if split == "valid" else split}.rows.json' if root else None
    rows = json.loads(artifact.read_text()) if artifact and artifact.exists() else C.queries(domain, 'train' if split == 'valid' else split)
    if split == 'valid':
        topics = set(C.partition(C.queries(domain, 'train'))['valid'])
        rows = [r for r in rows if r['topic'] in topics]
    return rows


def filtered_qrels(domain, split, ids=None):
    if ids is None:
        ids = set(C.corpus(domain)[0])
    qrels = C.judgments(domain, 'train' if split == 'valid' else split)
    return {q: keep for q, docs in qrels.items()
            if (keep := {d: rel for d, rel in docs.items() if d in ids})}


def ndcg(pairs, qrels):
    # trec_eval nDCG uses the integer relevance value as gain.
    gains = [qrels.get(d, 0) for d, _ in pairs[:10]]
    ideal = sorted(qrels.values(), reverse=True)[:10]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    norm = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / norm if norm else 0.0


def macro(run_by_domain, truth):
    return float(np.mean([np.mean([ndcg(run[q], truth[d][q]) for q in run])
                          for d, run in run_by_domain.items()]))


def w2v(args):
    from gensim.models import Word2Vec
    started = time.time()
    out = base(args.root)
    done = out / 'w2v.done.json'
    sig = signature(args, 'w2v', {'corpus': {d: C.sha(C.DATA / d / 'documents.jsonl') for d in args.domains}, 'tokenize': inspect.getsource(C.tokenize)})
    if finished(done, sig):
        return

    class Sentences:
        def __iter__(self):
            for domain in args.domains:
                with (C.DATA / domain / 'documents.jsonl').open() as f:
                    for line in f:
                        tokens = C.tokenize(json.loads(line)['content'])
                        # Sentence chunks bound context crossing in very long documents.
                        for start in range(0, len(tokens), 512):
                            yield tokens[start:start + 512]
    cfg = C.config()['word2vec']
    model = Word2Vec(sentences=Sentences(), vector_size=cfg['size'], window=cfg['window'],
                     min_count=cfg['min_count'], epochs=cfg['epochs'], workers=cfg['workers'],
                     seed=42, sg=0)
    model.save(str(out / 'word2vec.model'))
    vocab = {word: i + 2 for i, word in enumerate(model.wv.index_to_key)}
    vectors = np.concatenate([np.zeros((2, cfg['size']), np.float32), model.wv.vectors])
    # PAD=0, UNK=1; UNK is trainable in neural methods, zero in fixed W2V.
    np.save(out / 'embeddings.npy', vectors)
    C.dump(out / 'vocab.json', vocab)
    complete(done, sig, seconds=time.time() - started, vocabulary=len(vocab),
             corpus={d: C.sha(C.DATA / d / 'documents.jsonl') for d in args.domains},
             note='All fixed retrieval documents; no query/answer/qrels training; CBOW; multithread nondeterminism')


def encode(text, vocab, maximum, tail=False):
    tokens = C.tokenize(text)
    tokens = tokens[-maximum:] if tail else tokens[:maximum]
    result = np.zeros(maximum, np.int32)
    result[:len(tokens)] = [vocab.get(t, 1) for t in tokens]
    return result


def prepare(args):
    import joblib
    out = base(args.root)
    assert (out / 'w2v.done.json').exists(), 'Run w2v first'
    vocab = json.loads((out / 'vocab.json').read_text())
    ncfg = C.config()['neural']
    for domain in args.domains:
        domain_out = out / domain
        domain_out.mkdir(exist_ok=True)
        ids, texts = C.corpus(domain)
        lex = C.LexicalIndex(args.root, domain, ids, texts)
        tokens = [C.tokenize(t) for t in texts]
        counts = Counter(t for ts in tokens for t in set(ts))
        idf = {t: math.log((len(ids) + 1) / (n + 1)) + 1 for t, n in counts.items()}
        if not (domain_out / 'document_ids.json').exists():
            C.dump(domain_out / 'document_ids.json', ids)
            C.dump(domain_out / 'idf.json', idf)
            np.save(domain_out / 'document_tokens.npy', np.asarray([
                encode(t, vocab, 256) for t in texts], np.int32))
        lookup = {d: i for i, d in enumerate(ids)}
        for split in args.splits:
            start = time.time()
            sig = signature(args, 'prepare', {'domain': domain, 'split': split,
                                             'corpus': C.sha(C.DATA / domain / 'documents.jsonl'),
                                             'benchmark': C.sha(C.DATA / domain / f'benchmark_{split}.json'),
                                             'qrels': C.sha(C.DATA / domain / f'qrels_{split}.txt'),
                                             'partition': inspect.getsource(C.partition),
                                             'vocab': C.sha(out / 'vocab.json'), 'encode': inspect.getsource(encode), 'features': inspect.getsource(C.feature_rows), 'tokenize': inspect.getsource(C.tokenize)})
            done = domain_out / f'{split}.done.json'
            if finished(done, sig):
                continue
            if split == 'dev':
                assert (out / 'frozen.json').exists(), 'Freeze train settings before touching dev'
                C.require_frozen(args.root, 'dev')
            rows = C.queries(domain, split)
            truth = filtered_qrels(domain, split, set(ids))
            rows = [r for r in rows if r['topic'] in truth]
            candidates, feature_times, feature_values = {}, [], []
            for row in rows:
                tick = time.perf_counter()
                one = lex.search([row])
                retrieval_seconds = time.perf_counter() - tick
                candidates.update(one)
                tick = time.perf_counter()
                feature_values.append(C.feature_rows(row, one[row['topic']], tokens, idf, lex))
                feature_seconds = time.perf_counter() - tick
                feature_times.append({'domain': domain, 'topic': row['topic'], 'seconds': retrieval_seconds + feature_seconds, 'candidate_seconds': retrieval_seconds, 'feature_seconds': feature_seconds})
            C.dump(out / 'timing' / f'{split}.features.{domain}.json', {'query_seconds': feature_times, 'scope': 'B1 candidate retrieval plus matching features; corpus token statistics cached'})
            existing = C.run_path(args.root, domain, split, 'b1')
            if existing.exists():
                old = C.read_run(existing)
                assert set(old) == set(candidates), 'B1 topic coverage differs'
                assert all([d for d, _ in old[q]] == [d for d, _ in candidates[q]] for q in old), 'B1 ranking differs'
            else:
                C.write_run(existing, candidates)
            features = np.stack(feature_values)
            candidate_ids = np.asarray([[lookup[d] for d, _ in candidates[r['topic']]] for r in rows], np.int32)
            data = dict(features=features, candidates=candidate_ids,
                        query=np.asarray([encode(r['query'], vocab, ncfg['query_tokens']) for r in rows]),
                        history=np.asarray([encode(r['history'], vocab, ncfg['history_tokens'], True) for r in rows]))
            if split == 'train':
                partitions = C.partition(C.queries(domain, 'train'))
                held = set(partitions['valid'])
                data['is_valid'] = np.asarray([r['topic'] in held for r in rows], bool)
                data['labels'] = np.asarray([[truth[r['topic']].get(d, 0) > 0 for d, _ in candidates[r['topic']]] for r in rows], np.float32)
                # Weak labels are constructed exclusively from training split source.
                # Validation labels are NEVER stored or generated for sequence tagging.
                weak = []
                for r in rows:
                    hist = C.tokenize(r['history'])[-ncfg['history_tokens']:]
                    current = set(C.tokenize(r['query']))
                    selected = set()
                    if r['topic'] not in held:
                        for d, rel in truth[r['topic']].items():
                            if rel > 0:
                                selected.update(tokens[lookup[d]])
                    weak.append([float(t in selected and t not in current and t not in SELECT_STOP)
                                 for t in hist] + [-1.] * (ncfg['history_tokens'] - len(hist)))
                data['weak_labels'] = np.asarray(weak, np.float32)
                C.dump(domain_out / 'partition.json', partitions)
            C.dump(domain_out / f'{split}.rows.json', rows)
            save_npz(domain_out / f'{split}.npz', **data)
            complete(done, sig, queries=len(rows), documents=len(ids), seconds=time.time() - start,
                     feature_names=FEATURE_NAMES, truncation={'documents_256': sum(len(t)>256 for t in tokens), 'documents':len(tokens), 'history_384':sum(len(C.tokenize(r['history']))>ncfg['history_tokens'] for r in rows), 'query_96':sum(len(C.tokenize(r['query']))>ncfg['query_tokens'] for r in rows)}, candidate_policy='B1 top100; all positives present plus 20 rank-stratified negatives; no gold injection',
                     document_tokens=256, qrels=C.sha(C.DATA / domain / f'qrels_{split}.txt'))
            print('prepared', domain, split, len(rows), flush=True)
        del lex, tokens, texts


def prepare_refit(args):
    """Build gold-derived sequence labels on all train only after validation freeze."""
    out = base(args.root)
    assert (out / 'frozen.json').exists(), 'Freeze before constructing refit labels'
    limit = C.config()['neural']['history_tokens']
    for domain in args.domains:
        ids, texts = C.corpus(domain)
        lookup = {d: i for i, d in enumerate(ids)}
        truth = filtered_qrels(domain, 'train', set(ids))
        tokens = [set(C.tokenize(t)) for t in texts]
        rows = json.loads((out / domain / 'train.rows.json').read_text())
        labels = []
        for row in rows:
            hist = C.tokenize(row['history'])[-limit:]
            current = set(C.tokenize(row['query']))
            selected = set()
            for doc, rel in truth[row['topic']].items():
                if rel > 0:
                    selected.update(tokens[lookup[doc]])
            labels.append([float(t in selected and t not in current and t not in SELECT_STOP)
                           for t in hist] + [-1.] * (limit - len(hist)))
        save_npz(out / domain / 'refit_labels.npz', weak_labels=np.asarray(labels, np.float32))


def load_data(args, split, refit=False):
    out = base(args.root)
    vocab = json.loads((out / 'vocab.json').read_text())
    data = {}
    for domain in args.domains:
        p = out / domain
        arrays = dict(np.load(p / f'{split}.npz'))
        if refit:
            arrays['weak_labels'] = np.load(p / 'refit_labels.npz')['weak_labels']
        data[domain] = {'arrays': arrays, 'vocab': vocab, 'rows': json.loads((p / f'{split}.rows.json').read_text()),
                        'ids': json.loads((p / 'document_ids.json').read_text()),
                        'docs': np.load(p / 'document_tokens.npy', mmap_mode='r')}
    return data


def training_pairs(data, refit=False):
    # Same deterministic sample for NB/LR/MLP/DAN, independently per query.
    pairs, xs, ys = [], [], []
    for domain, item in data.items():
        a = item['arrays']
        for qi, row in enumerate(item['rows']):
            if not refit and a['is_valid'][qi]:
                continue
            positive = np.flatnonzero(a['labels'][qi] > 0)
            negative = np.flatnonzero(a['labels'][qi] == 0)
            # Hard negatives selected at evenly spaced ranks within top100.
            negative = negative[np.linspace(0, len(negative) - 1, min(20, len(negative)), dtype=int)] if len(negative) else negative
            selected = np.concatenate([positive, negative])
            for ci in selected:
                pairs.append((domain, qi, int(ci)))
                xs.append(a['features'][qi, ci])
                ys.append(a['labels'][qi, ci])
    return pairs, np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def make_network(kind, embeddings, no_interaction=False, no_current=False):
    import torch
    from torch import nn
    dim = embeddings.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind == 'mlp':
                self.head = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
            else:
                self.embedding = nn.Embedding.from_pretrained(torch.as_tensor(embeddings), freeze=False, padding_idx=0)
                if kind == 'dan':
                    self.head = nn.Sequential(nn.Linear(dim * (3 if no_interaction else 7), 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 1))
                else:
                    self.rnn = nn.GRU(dim, 64, batch_first=True, bidirectional=True)
                    self.head = nn.Sequential(nn.Linear(128 + dim, 64), nn.ReLU(), nn.Linear(64, 1))

        def mean(self, x):
            mask = (x != 0).unsqueeze(-1)
            return (self.embedding(x) * mask).sum(1) / mask.sum(1).clamp(min=1)

        def forward(self, q, h=None, d=None):
            if kind == 'mlp':
                return self.head(q).squeeze(-1)
            qm, hm = self.mean(q), self.mean(h)
            if kind == 'dan':
                dm = self.mean(d)
                parts = [qm, hm, dm]
                if not no_interaction:
                    parts += [qm * dm, torch.abs(qm - dm), hm * dm, torch.abs(hm - dm)]
                return self.head(torch.cat(parts, -1)).squeeze(-1)
            # Packed sequence avoids padding corrupting backward GRU states.
            lengths = (h != 0).sum(1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(self.embedding(h), lengths, batch_first=True, enforce_sorted=False)
            encoded, _ = self.rnn(packed)
            encoded, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=h.shape[1])
            condition = torch.zeros_like(qm) if no_current else qm
            return self.head(torch.cat([encoded, condition[:, None, :].expand(-1, h.shape[1], -1)], -1)).squeeze(-1)
    return Net()


def tensor_batch(data, pairs, kind, device, runtime_encode=False):
    import torch
    if kind == 'mlp':
        return (torch.as_tensor(np.stack([data[d]['arrays']['features'][q, c] for d, q, c in pairs]), device=device),)
    if runtime_encode:
        encoded = {}
        ncfg = C.config()['neural']
        for domain, qi, _ in pairs:
            if (domain, qi) in encoded:
                continue
            item = data[domain]
            row = item['rows'][qi]
            qids = encode(row['query'], item['vocab'], ncfg['query_tokens'])
            hids = encode(row['history'], item['vocab'], ncfg['history_tokens'], True)
            assert np.array_equal(qids, item['arrays']['query'][qi])
            assert np.array_equal(hids, item['arrays']['history'][qi])
            encoded[(domain, qi)] = (qids, hids)
        qs = np.stack([encoded[(d, q)][0] for d, q, _ in pairs])
        hs = np.stack([encoded[(d, q)][1] for d, q, _ in pairs])
    else:
        qs = np.stack([data[d]['arrays']['query'][q] for d, q, c in pairs])
        hs = np.stack([data[d]['arrays']['history'][q] for d, q, c in pairs])
    if kind == 'bigru':
        return tuple(torch.as_tensor(x, dtype=torch.long, device=device) for x in (qs, hs))
    docs = np.stack([data[d]['docs'][data[d]['arrays']['candidates'][q, c]] for d, q, c in pairs])
    return tuple(torch.as_tensor(x, dtype=torch.long, device=device) for x in (qs, hs, docs))


def pair_runs(model, data, validation=False, kind=None, scaler=None, costs=None):
    import torch
    result = {}
    is_neural = kind is not None
    if is_neural:
        model.eval()
    for domain, item in data.items():
        run = {}
        for qi, row in enumerate(item['rows']):
            a = item['arrays']
            if validation and not a['is_valid'][qi]:
                continue
            if is_neural:
                torch.cuda.synchronize()
            query_started = time.perf_counter()
            if is_neural:
                with torch.no_grad():
                    inputs = tensor_batch(data, [(domain, qi, ci) for ci in range(100)], kind, 'cuda', runtime_encode=costs is not None and kind == 'dan')
                    if scaler is not None:
                        inputs = ((inputs[0] - torch.as_tensor(scaler[0], device='cuda')) / torch.as_tensor(scaler[1], device='cuda'),)
                    scores = model(*inputs).cpu().numpy()
            else:
                scores = model.predict_proba(a['features'][qi])[:, 1]
            docs = [item['ids'][di] for di in a['candidates'][qi]]
            run[row['topic']] = C.ranked(scores, docs)
            if is_neural:
                torch.cuda.synchronize()
            if costs is not None:
                costs.append({'domain': domain, 'topic': row['topic'], 'seconds': time.perf_counter() - query_started})
        result[domain] = run
    return result


def truths(data, split):
    return {d: filtered_qrels(d, split, set(item['ids'])) for d, item in data.items()}


def checkpoint(path, model, kind, settings, scaler=None):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save({'state_dict': model.state_dict(), 'kind': kind, 'settings': settings, 'scaler': scaler}, temp)
    temp.replace(path)


def fit_pair_net(args, data, kind, settings, refit=False, suffix=''):
    import torch
    path = base(args.root) / 'models' / ('final' if refit else 'validation') / f'{kind}{suffix}.pt'
    sig = C.fingerprint({'settings': settings, 'kind': kind, 'source': inspect.getsource(fit_pair_net),
                         'network': inspect.getsource(make_network), 'sampling': inspect.getsource(training_pairs),
                         'inputs': {d: C.sha(base(args.root) / d / 'train.done.json') for d in args.domains},
                         'refit': refit, 'refit_labels': {d: C.sha(base(args.root) / d / 'refit_labels.npz') for d in args.domains} if refit else None})
    done = path.with_suffix('.done.json')
    if finished(done, sig):
        assert path.exists()
        return json.loads(done.read_text())['selected']
    torch.manual_seed(settings['seed'])
    np.random.seed(settings['seed'])
    embeddings = np.load(base(args.root) / 'embeddings.npy')
    model = make_network(kind, embeddings, no_interaction=settings.get('no_interaction', False)).cuda()
    pairs, x, y = training_pairs(data, refit)
    assert len(set(y.tolist())) == 2, 'Both training classes required'
    scaler = (x.mean(0), np.maximum(x.std(0), 1e-6)) if kind == 'mlp' else None
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / y.sum(), device='cuda'))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    training_started = time.perf_counter()
    best, best_epoch, trials = -1, 0, []
    path = base(args.root) / 'models' / ('final' if refit else 'validation') / f'{kind}{suffix}.pt'
    rng = np.random.default_rng(settings['seed'])
    epochs = settings['epochs']
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pairs))
        loss_sum = 0.
        for start in range(0, len(order), 256):
            indices = order[start:start + 256]
            inputs = tensor_batch(data, [pairs[i] for i in indices], kind, 'cuda')
            if scaler:
                inputs = ((inputs[0] - torch.as_tensor(scaler[0], device='cuda')) / torch.as_tensor(scaler[1], device='cuda'),)
            labels = torch.as_tensor(y[indices], device='cuda')
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*inputs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += float(loss) * len(indices)
        score = None if refit else macro(pair_runs(model, data, True, kind, scaler), truths(data, 'train'))
        trials.append({'epoch': epoch, 'loss': loss_sum / len(pairs), 'validation_macro_ndcg10': score})
        print(kind, suffix, trials[-1], flush=True)
        if refit or score > best:
            best, best_epoch = score, epoch
            checkpoint(path, model, kind, {**settings, 'epochs': epoch}, scaler)
    C.dump(path.with_suffix('.history.json'), trials)
    del model
    torch.cuda.empty_cache()
    selected = {'epochs': best_epoch, 'seed': settings['seed'], 'validation_ndcg10': best,
                'no_interaction': settings.get('no_interaction', False)}
    complete(done, sig, selected=selected, checkpoint_sha=C.sha(path), training_seconds=time.perf_counter() - training_started, gpu_peak_bytes=torch.cuda.max_memory_allocated())
    return selected


def sequence_runs(model, data, threshold=.5, no_current=False, validation=False):
    import torch
    model.eval()
    rewrites = {}
    for domain, item in data.items():
        outputs = {}
        for qi, row in enumerate(item['rows']):
            if validation and not item['arrays']['is_valid'][qi]:
                continue
            torch.cuda.synchronize()
            selection_started = time.perf_counter()
            with torch.no_grad():
                logits = model(*tensor_batch(data, [(domain, qi, 0)], 'bigru', 'cuda', runtime_encode=True))
                probs = logits.sigmoid()[0].cpu().numpy()
            hist = C.tokenize(row['history'])[-C.config()['neural']['history_tokens']:]
            current = set(C.tokenize(row['query']))
            selected = []
            # Threshold first, then cap at 32 by model confidence, preserve history order.
            eligible = [(i, token) for i, token in enumerate(hist)
                        if probs[i] >= threshold and token not in current and token not in SELECT_STOP]
            best = set(i for i, _ in sorted(eligible, key=lambda p: (-probs[p[0]], p[0]))[:32])
            for i, token in eligible:
                if i in best and token not in selected:
                    selected.append(token)
            outputs[row['topic']] = {'query': row['query'] + (' ' + ' '.join(selected) if selected else ''),
                                     'selected': selected, 'fallback': not bool(selected),
                                     'history_probabilities': probs[:len(hist)].tolist(),
                                     'selection_seconds': time.perf_counter() - selection_started}
        rewrites[domain] = outputs
    return rewrites


def fit_bigru(args, data, settings, refit=False, suffix=''):
    import torch
    path = base(args.root) / 'models' / ('final' if refit else 'validation') / f'bigru{suffix}.pt'
    sig = C.fingerprint({'settings': settings, 'source': inspect.getsource(fit_bigru),
                         'network': inspect.getsource(make_network),
                         'inputs': {d: C.sha(base(args.root) / d / 'train.done.json') for d in args.domains},
                         'refit': refit, 'refit_labels': {d: C.sha(base(args.root) / d / 'refit_labels.npz') for d in args.domains} if refit else None})
    done = path.with_suffix('.done.json')
    if finished(done, sig):
        assert (path if refit else path.with_name(path.stem + '.epoch12.pt')).exists()
        return
    torch.manual_seed(settings['seed'])
    rng = np.random.default_rng(settings['seed'])
    model = make_network('bigru', np.load(base(args.root) / 'embeddings.npy'), no_current=settings.get('no_current', False)).cuda()
    samples = [(d, qi, 0) for d, item in data.items() for qi in range(len(item['rows']))
               if refit or not item['arrays']['is_valid'][qi]]
    labels_all = np.concatenate([data[d]['arrays']['weak_labels'][qi] for d, qi, _ in samples])
    positive = max(1, (labels_all == 1).sum())
    weight = min(50., (labels_all == 0).sum() / positive)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device='cuda'), reduction='none')
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    training_started = time.perf_counter()
    losses = []
    path = base(args.root) / 'models' / ('final' if refit else 'validation') / f'bigru{suffix}.pt'
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        losses_epoch = []
        order = rng.permutation(len(samples))
        for start in range(0, len(order), 32):
            batch = [samples[i] for i in order[start:start + 32]]
            ys = torch.as_tensor(np.stack([data[d]['arrays']['weak_labels'][qi] for d, qi, _ in batch]), device='cuda')
            mask = ys >= 0
            optimizer.zero_grad(set_to_none=True)
            logits = model(*tensor_batch(data, batch, 'bigru', 'cuda'))
            loss = (criterion(logits, ys.clamp(min=0)) * mask).sum() / mask.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses_epoch.append(float(loss))
        losses.append({'epoch': epoch, 'weak_label_train_loss': float(np.mean(losses_epoch))})
        # All epochs retained: CPU lexical scorer selects epoch/threshold using heldout only.
        epoch_path = path if refit else path.with_name(path.stem + f'.epoch{epoch}.pt')
        checkpoint(epoch_path, model, 'bigru', {**settings, 'epochs': epoch})
        if not refit and epoch in (4, 8, 12):
            for threshold in (.3, .5, .7):
                rewrites = sequence_runs(model, data, threshold, validation=True)
                for domain, records in rewrites.items():
                    C.dump(base(args.root) / domain / 'bigru_validation' / f'{suffix or "main"}.e{epoch}.t{threshold}.json', records)
        print('bigru', suffix, losses[-1], flush=True)
    C.dump(path.with_suffix('.history.json'), losses)
    complete(done, sig, checkpoints='final' if refit else 'epochs1-12', settings=settings, training_seconds=time.perf_counter() - training_started, gpu_peak_bytes=torch.cuda.max_memory_allocated())
    del model
    torch.cuda.empty_cache()


def validate(args):
    import joblib
    from sklearn.naive_bayes import GaussianNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C.require_gpu(args.root, 'classical-validation')
    out = base(args.root)
    data = load_data(args, 'train')
    _, x, y = training_pairs(data)
    truth = truths(data, 'train')
    chosen, trials = {}, []
    for method, options in [('01_nb', (1e-9, 1e-7, 1e-5)), ('02_lr', (.1, 1., 10.))]:
        best = -1
        for parameter in options:
            model = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=parameter) if method == '01_nb' else LogisticRegression(C=parameter, max_iter=1000, class_weight='balanced', random_state=42))
            fit_started = time.perf_counter()
            model.fit(x, y)
            fit_seconds = time.perf_counter() - fit_started
            fit_record = {'method': method, 'parameter': parameter, 'fit_seconds': fit_seconds,
                          'training_pairs': len(y), 'positive_pairs': int(y.sum()),
                          'negative_pairs': int(len(y) - y.sum()), 'features': x.shape[1],
                          'training_source': 'internal train conversations only',
                          'config_sha': C.sha(C.REPO / 'configs/method_sweep.json'),
                          'signature': C.fingerprint({'method': method, 'parameter': parameter,
                                                      'inputs': {d: C.sha(out / d / 'train.done.json') for d in args.domains}})}
            C.dump(out / f'{method}.validation.p{parameter}.training.done.json', fit_record)
            runs = pair_runs(model, data, True)
            score = macro(runs, truth)
            trials.append({'method': method, 'parameter': parameter, 'validation_macro_ndcg10': score, 'fit_seconds': fit_seconds})
            if score > best:
                best = score
                chosen[method] = {'parameter': parameter, 'validation_ndcg10': score}
                joblib.dump(model, out / f'{method}.validation.joblib')
                for domain, run in runs.items():
                    C.write_run(C.run_path(args.root, domain, 'valid', method), run)
    for kind, method in [('mlp', '03_mlp'), ('dan', '05_dan')]:
        chosen[method] = fit_pair_net(args, data, kind, {'epochs': 12, 'seed': 42})
    # Ablation is selected on train validation independently, before dev.
    chosen['05_dan_no_interaction'] = fit_pair_net(args, data, 'dan', {'epochs': 12, 'seed': 42, 'no_interaction': True}, suffix='_no_interaction')
    C.dump(out / 'pair_selection.json', {'chosen': chosen, 'trials': trials})
    for no_current, suffix in [(False, ''), (True, '_no_current')]:
        fit_bigru(args, data, {'epochs': 12, 'seed': 42, 'no_current': no_current}, suffix=suffix)
    print('Run retrieve --split valid to select GRU epochs/threshold and freeze.', flush=True)


def freeze_gru(args):
    # CPU BM25 selection: three predeclared epochs x three thresholds, both variants.
    out = base(args.root)
    selection = json.loads((out / 'pair_selection.json').read_text())
    trials, bests = [], {}
    settings = [(v, e, t) for v in ('main', '_no_current')
                for e in (4, 8, 12) for t in (.3, .5, .7)]
    scores = {str(setting): [] for setting in settings}
    cache = out / 'gru_validation_runs'
    for domain in args.domains:
        lex = C.LexicalIndex(args.root, domain)
        rows = valid_rows(domain, 'valid', args.root)
        truth = filtered_qrels(domain, 'valid', set(lex.ids))
        for variant, epoch, threshold in settings:
            records = json.loads((out / domain / 'bigru_validation' /
                                  f'{variant}.e{epoch}.t{threshold}.json').read_text())
            run = lex.search(rows, [records[r['topic']]['query'] for r in rows])
            scores[str((variant, epoch, threshold))].append(float(np.mean([
                ndcg(run[r['topic']], truth[r['topic']]) for r in rows])))
            C.write_run(cache / domain / f'{variant}.e{epoch}.t{threshold}.trec', run)
        del lex
    for variant in ('main', '_no_current'):
        best, winner = -1, None
        for v, epoch, threshold in settings:
            if v != variant:
                continue
            score = float(np.mean(scores[str((v, epoch, threshold))]))
            trials.append({'variant': v, 'epoch': epoch, 'threshold': threshold,
                           'validation_ndcg10': score})
            if score > best:
                best = score
                winner = {'epochs': epoch, 'threshold': threshold, 'seed': 42,
                          'no_current': variant != 'main', 'validation_ndcg10': score}
        method = '06_bigru' if variant == 'main' else '06_bigru_no_current'
        bests[method] = winner
        for domain in args.domains:
            path = cache / domain / f'{variant}.e{winner["epochs"]}.t{winner["threshold"]}.trec'
            C.write_run(C.run_path(args.root, domain, 'valid', method), C.read_run(path))
    frozen = {**selection['chosen'], **bests}
    C.dump(out / 'gru_selection.json', {'trials': trials, 'chosen': bests})
    C.dump(out / 'frozen.json', {'methods': frozen, 'seeds': list(SEEDS),
                                'source_sha': C.sha(__file__), 'config': C.config(),
                                'dev_used_for_selection': False, 'created': time.time()})


def refit(args):
    import joblib
    from sklearn.naive_bayes import GaussianNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C.require_gpu(args.root, 'classical-refit')
    out = base(args.root)
    frozen = json.loads((out / 'frozen.json').read_text())['methods']
    data = load_data(args, 'train', refit=True)
    _, x, y = training_pairs(data, True)
    for method in ('01_nb', '02_lr'):
        parameter = frozen[method]['parameter']
        model = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=parameter) if method == '01_nb' else LogisticRegression(C=parameter, max_iter=1000, class_weight='balanced', random_state=42))
        fit_started = time.perf_counter()
        model.fit(x, y)
        fit_seconds = time.perf_counter() - fit_started
        C.dump(out / f'{method}.final.training.done.json',
               {'method': method, 'parameter': parameter, 'fit_seconds': fit_seconds,
                'training_pairs': len(y), 'positive_pairs': int(y.sum()),
                'negative_pairs': int(len(y) - y.sum()), 'features': x.shape[1],
                'training_source': 'all official train conversations; frozen parameter',
                'config_sha': C.sha(C.REPO / 'configs/method_sweep.json'),
                'signature': C.fingerprint({'method': method, 'parameter': parameter,
                                            'frozen': C.sha(out / 'frozen.json'),
                                            'inputs': {d: C.sha(out / d / 'train.done.json') for d in args.domains}})})
        joblib.dump(model, out / f'{method}.final.joblib')
    for seed in SEEDS:
        for kind, method in [('mlp', '03_mlp'), ('dan', '05_dan')]:
            fit_pair_net(args, data, kind, {**frozen[method], 'seed': seed}, True, suffix=f'_s{seed}')
        fit_bigru(args, data, {**frozen['06_bigru'], 'seed': seed}, True, suffix=f'_s{seed}')
    fit_pair_net(args, data, 'dan', frozen['05_dan_no_interaction'], True, suffix='_no_interaction')
    fit_bigru(args, data, frozen['06_bigru_no_current'], True, suffix='_no_current')
    # Predeclared matched-epoch ablations: inherit main method budget, no new tuning.
    matched_dan = {k:v for k,v in frozen['05_dan'].items() if k != 'validation_ndcg10'}
    matched_gru = {k:v for k,v in frozen['06_bigru'].items() if k != 'validation_ndcg10'}
    fit_pair_net(args, data, 'dan', {**matched_dan, 'no_interaction': True, 'seed': 42},
                 True, suffix='_no_interaction_matched')
    fit_bigru(args, data, {**matched_gru, 'no_current': True, 'seed': 42},
              True, suffix='_no_current_matched')
    C.dump(out / 'refit.done.json', {'frozen_sha': C.sha(out / 'frozen.json'), 'training_source': 'all official train', 'finished': time.time()})


def load_net(args, path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = make_network(state['kind'], np.load(base(args.root) / 'embeddings.npy'),
                         no_interaction=state['settings'].get('no_interaction', False),
                         no_current=state['settings'].get('no_current', False)).cuda()
    model.load_state_dict(state['state_dict'])
    return model, state


def predict(args):
    import joblib
    import torch
    C.require_gpu(args.root, f'classical-predict-{args.split}')
    out = base(args.root)
    data = load_data(args, 'train' if args.split == 'valid' else args.split)
    final = args.split != 'valid'
    for method in ('01_nb', '02_lr'):
        model = joblib.load(out / f'{method}.{"final" if final else "validation"}.joblib')
        costs = []
        runs = pair_runs(model, data, not final, costs=costs)
        C.dump(out / 'timing' / f'{args.split}.{method}.json', {'query_seconds': costs, 'scope': 'candidate feature scoring and ranking; lexical features precomputed'})
        for domain, run in runs.items():
            C.write_run(C.run_path(args.root, domain, args.split, method), run)
    variants = [('mlp', '03_mlp', f'_s{s}' if final else '', s) for s in (SEEDS if final else (42,))]
    variants += [('dan', '05_dan', f'_s{s}' if final else '', s) for s in (SEEDS if final else (42,))]
    variants += [('dan', '05_dan_no_interaction', '_no_interaction', 42)]
    if final:
        variants += [('dan', '05_dan_no_interaction_matched', '_no_interaction_matched', 42)]
    for kind, method, suffix, seed in variants:
        load_started = time.perf_counter()
        model, state = load_net(args, out / 'models' / ('final' if final else 'validation') / f'{kind}{suffix}.pt')
        name = method if seed == 42 else f'{method}_s{seed}'
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_started
        warmup_started = time.perf_counter()
        first_domain = next(iter(data))
        warm_inputs = tensor_batch(data, [(first_domain, 0, c) for c in range(100)], kind, 'cuda')
        if state['scaler'] is not None:
            warm_inputs = ((warm_inputs[0] - torch.as_tensor(state['scaler'][0], device='cuda')) / torch.as_tensor(state['scaler'][1], device='cuda'),)
        model.eval()
        with torch.no_grad():
            model(*warm_inputs)
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_started
        costs = []
        runs = pair_runs(model, data, not final, kind, state['scaler'], costs)
        C.dump(out / 'timing' / f'{args.split}.{name}.json', {'query_seconds': costs, 'load_seconds': load_seconds, 'warmup_seconds': warmup_seconds, 'gpu_peak_bytes': torch.cuda.max_memory_allocated(), 'scope': 'live query/history tokenization for DAN, tensor transfer, candidate scoring and ranking; document wordIDs offline, MLP features separately timed'})
        for domain, run in runs.items():
            C.write_run(C.run_path(args.root, domain, args.split, name), run)
        del model
        torch.cuda.empty_cache()
    if final:
        frozen = json.loads((out / 'frozen.json').read_text())['methods']
        variants = [('06_bigru', f'_s{s}', s) for s in SEEDS] + [
            ('06_bigru_no_current', '_no_current', 42),
            ('06_bigru_no_current_matched', '_no_current_matched', 42)]
        for method, suffix, seed in variants:
            load_started = time.perf_counter()
            model, _ = load_net(args, out / 'models/final' / f'bigru{suffix}.pt')
            torch.cuda.synchronize()
            load_seconds = time.perf_counter() - load_started
            warmup_started = time.perf_counter()
            first_domain = next(iter(data))
            model.eval()
            with torch.no_grad():
                model(*tensor_batch(data, [(first_domain, 0, 0)], 'bigru', 'cuda', runtime_encode=True))
            torch.cuda.synchronize()
            warmup_seconds = time.perf_counter() - warmup_started
            threshold_method = '06_bigru' if method == '06_bigru_no_current_matched' else method
            rewrites = sequence_runs(model, data, frozen[threshold_method]['threshold'])
            name = method if seed == 42 else f'{method}_s{seed}'
            C.dump(out / 'timing' / f'{args.split}.{name}.load.json',
                   {'load_seconds': load_seconds, 'warmup_seconds': warmup_seconds,
                    'gpu_peak_bytes': torch.cuda.max_memory_allocated(),
                    'scope': 'GRU model cold load and warmup, query costs saved in rewrites and combined with BM25'})
            for domain, records in rewrites.items():
                C.dump(out / domain / f'{args.split}.{name}.rewrites.json', records)
            del model
            torch.cuda.empty_cache()


def retrieve(args):
    if args.split == 'valid':
        freeze_gru(args)
        return
    out = base(args.root)
    for domain in args.domains:
        lex = C.LexicalIndex(args.root, domain)
        rows = valid_rows(domain, args.split, args.root)
        for method in ('06_bigru', '06_bigru_s43', '06_bigru_s44', '06_bigru_no_current',
                       '06_bigru_no_current_matched'):
            records = json.loads((out / domain / f'{args.split}.{method}.rewrites.json').read_text())
            run, costs = {}, []
            for row in rows:
                record = records[row['topic']]
                started = time.perf_counter()
                run.update(lex.search([row], [record['query']]))
                lexical_seconds = time.perf_counter() - started
                costs.append({'domain': domain, 'topic': row['topic'], 'seconds': lexical_seconds + record['selection_seconds'], 'lexical_seconds': lexical_seconds, 'selection_seconds': record['selection_seconds'], 'fallback': record['fallback']})
            C.dump(out / 'timing' / f'{args.split}.{method}.{domain}.json', {'query_seconds': costs, 'scope': 'selection model + full corpus BM25; cached selection latency from original inference'})
            C.write_run(C.run_path(args.root, domain, args.split, method), run)
        # Deterministic lexical-rule ablation: frequent non-stop history terms.
        rule_run, costs = {}, []
        for row in rows:
            tick = time.perf_counter()
            current = set(C.tokenize(row['query']))
            counts = Counter(t for t in C.tokenize(row['history']) if t not in SELECT_STOP and t not in current)
            terms = [t for t, _ in sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:32]]
            query = row['query'] + ' ' + ' '.join(terms)
            rule_run.update(lex.search([row], [query]))
            costs.append({'domain': domain, 'topic': row['topic'], 'seconds': time.perf_counter() - tick,
                          'fallback': not bool(terms)})
        C.write_run(C.run_path(args.root, domain, args.split, '06_bigru_rule'), rule_run)
        C.dump(out / 'timing' / f'{args.split}.06_bigru_rule.{domain}.json',
               {'query_seconds': costs, 'scope': 'rule token selection+full corpus BM25'})


def w2v_retrieve(args):
    import torch
    C.require_gpu(args.root, f'w2v-{args.split}')
    out = base(args.root)
    vectors = np.load(out / 'embeddings.npy')
    vocab = json.loads((out / 'vocab.json').read_text())
    for domain in args.domains:
        ids, texts = C.corpus(domain)
        idf = json.loads((out / domain / 'idf.json').read_text())
        path = out / domain / 'w2v.documents.npy'
        document_started = time.perf_counter()
        doc_sig = C.fingerprint({'embeddings': C.sha(out / 'embeddings.npy'), 'idf': C.sha(out / domain / 'idf.json'),
                                 'corpus': C.sha(C.DATA / domain / 'documents.jsonl'), 'vocab': C.sha(out / 'vocab.json'),
                                 'source': inspect.getsource(w2v_retrieve)})
        document_done = path.with_suffix('.done.json')
        cache_hit = finished(document_done, doc_sig)
        if not cache_hit:
            assert not path.exists(), 'Unverified existing W2V document vectors; preserve and inspect'
            means = []
            zero, total, unknown = 0, 0, 0
            for text in texts:
                tokens = [t for t in C.tokenize(text) if t not in C.STOP]
                total += len(tokens)
                unknown += sum(t not in vocab for t in tokens)
                tokens = [t for t in tokens if t in vocab]
                if tokens:
                    vec = np.average(vectors[[vocab[t] for t in tokens]], axis=0, weights=[idf.get(t, 1.) for t in tokens])
                else:
                    vec = np.zeros(vectors.shape[1], np.float32)
                    zero += 1
                means.append(vec)
            matrix = np.asarray(means, np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            np.save(path, matrix)
            C.dump(path.with_suffix('.stats.json'), {'document_zero_vectors': zero, 'document_oov_tokens': unknown, 'document_tokens': total})
            complete(document_done, doc_sig, document_encoding_seconds=time.perf_counter() - document_started, documents=len(ids), array_sha=C.sha(path))
        matrix = torch.as_tensor(np.load(path), device='cuda')
        rows = valid_rows(domain, args.split, args.root)
        # Online pass measures query tokenization/IDF mean/normalization/full-library
        # dot and deterministic ranking. Corpus vectors and model load are separate.
        b1 = C.read_run(C.run_path(args.root, domain, 'train' if args.split == 'valid' else args.split, 'b1'))
        warmup_started = time.perf_counter()
        matrix @ torch.zeros(matrix.shape[1], device='cuda')
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_started
        run, costs, zero, total, oov = {}, [], 0, 0, 0
        for row in rows:
            torch.cuda.synchronize()
            query_started = time.perf_counter()
            tokens = [t for t in C.tokenize(C.full_query(row)) if t not in C.STOP]
            total += len(tokens)
            oov += sum(t not in vocab for t in tokens)
            words = [t for t in tokens if t in vocab]
            vec = np.average(vectors[[vocab[t] for t in words]], axis=0,
                             weights=[idf.get(t, 1.) for t in words]).astype(np.float32) if words else np.zeros(vectors.shape[1], np.float32)
            fallback = not np.any(vec)
            zero += int(fallback)
            if fallback:
                run[row['topic']] = b1[row['topic']]
            else:
                vec /= max(np.linalg.norm(vec), 1e-12)
                scores = (matrix @ torch.as_tensor(vec, device='cuda')).cpu().numpy()
                run[row['topic']] = C.ranked(scores, ids)
            torch.cuda.synchronize()
            costs.append({'domain': domain, 'topic': row['topic'],
                          'seconds': time.perf_counter() - query_started, 'fallback': fallback})
        C.write_run(C.run_path(args.root, domain, args.split, '04_w2v'), run)
        C.dump(out / domain / f'w2v.{args.split}.stats.json', {'queries': len(rows), 'zero_query_b1_fallback': zero,
                                                               'query_tokens': total, 'query_oov_tokens': oov})
        C.dump(out / 'timing' / f'{args.split}.04_w2v.{domain}.json', {'query_seconds': costs,
                'scope': 'query tokenization+IDF average+normalized full corpus dot+ranking; corpus embeddings cached',
                'gpu_peak_bytes': torch.cuda.max_memory_allocated(), 'warmup_seconds': warmup_seconds})
        del matrix
        torch.cuda.empty_cache()


def rm3(args):
    """Explicit RM3-inspired feedback on official BM25; no backend substitution.

    p(w|R)=sum_d softmax(BM25(d,q))*tf(w,d)/len(d), top feedback terms;
    interpolate normalized analyzed original query TF with selected feedback model.
    Search uses the official document BM25 sparse matrix with query term weights.
    This is a group adaptation, not Pyserini's native QL/RM3 implementation.
    """
    out = base(args.root)
    if args.split != 'valid':
        selected = json.loads((out / 'rm3.frozen.json').read_text())['settings']
        options = [selected]
    else:
        options = [{'documents': d, 'terms': t, 'original_weight': .5} for d in (5, 10) for t in (10, 20)]
    best, trials = -1, []
    for settings in options:
        all_runs = {}
        for domain in args.domains:
            ids, texts = C.corpus(domain)
            lex = C.LexicalIndex(args.root, domain, ids, texts)
            doc_counts = [Counter(lex.analyzer.analyze(t)) for t in texts]
            rows = valid_rows(domain, args.split, args.root)
            initial = C.read_run(C.run_path(args.root, domain, 'train' if args.split == 'valid' else args.split, 'b1'))
            run, costs = {}, []
            for row in rows:
                query_started = time.perf_counter()
                original = Counter(lex.analyzer.analyze(C.full_query(row)))
                feedback = initial[row['topic']][:settings['documents']]
                raw = np.asarray([s for _, s in feedback], np.float64)
                posterior = np.exp(raw - raw.max())
                posterior /= posterior.sum()
                rm = Counter()
                for (doc, _), probability in zip(feedback, posterior):
                    counts = doc_counts[lex.lookup[doc]]
                    n = sum(counts.values())
                    for word, count in counts.items():
                        if word not in C.STOP:
                            rm[word] += float(probability) * count / max(n, 1)
                terms = sorted(rm, key=lambda w: (-rm[w], w))[:settings['terms']]
                norm = sum(rm[w] for w in terms)
                alpha = settings['original_weight']
                weights = {w: (1 - alpha) * rm[w] / max(norm, 1e-12) for w in terms}
                n = sum(original.values())
                for word, count in original.items():
                    weights[word] = weights.get(word, 0.) + alpha * count / max(n, 1)
                run[row['topic']] = lex.weighted_search(weights) if weights else initial[row['topic']]
                costs.append({'domain': domain, 'topic': row['topic'], 'seconds': time.perf_counter() - query_started})
            C.dump(out / 'timing' / f'{args.split}.07_rm3.{domain}.{C.fingerprint(settings)[:8]}.json', {'query_seconds': costs, 'scope': 'feedback+second BM25; initial B1 cached; corpus analysis excluded'})
            all_runs[domain] = run
            C.write_run(C.run_path(args.root, domain, args.split, '07_rm3'), run)
        if args.split == 'valid':
            score = macro(all_runs, {d: filtered_qrels(d, 'valid') for d in args.domains})
            trials.append({'settings': settings, 'macro_ndcg10': score})
            if score > best:
                best = score
                C.dump(out / 'rm3.frozen.json', {'settings': settings, 'validation_ndcg10': score,
                                               'formula': 'softmax BM25 feedback posterior; unigram document model; original TF interpolation; official BM25 document matrix'})
                for domain, run in all_runs.items():
                    C.write_run(C.run_path(args.root, domain, 'valid', '07_rm3_selected'), run)
    if args.split == 'valid':
        # Restore selected run under canonical method name.
        for domain in args.domains:
            C.write_run(C.run_path(args.root, domain, 'valid', '07_rm3'), C.read_run(C.run_path(args.root, domain, 'valid', '07_rm3_selected')))
        C.dump(out / 'rm3.trials.json', trials)


def main():
    p = C.parser(__doc__)
    p.add_argument('stage', choices=['w2v', 'prepare', 'prepare-refit', 'validate', 'refit', 'predict', 'retrieve', 'w2v-retrieve', 'rm3'])
    p.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['train'])
    p.add_argument('--split', choices=['train', 'valid', 'dev'], default='valid')
    args = p.parse_args()
    started = time.time()
    if args.split == 'dev' or 'dev' in args.splits:
        C.require_frozen(args.root, 'dev')
    globals()[args.stage.replace('-', '_')](args)
    C.metadata(args.root, 'classical-' + args.stage + '-' + args.split, started, domains=args.domains)


if __name__ == '__main__':
    main()
