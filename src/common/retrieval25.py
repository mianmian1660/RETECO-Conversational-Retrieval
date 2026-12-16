from __future__ import annotations
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from common.retrieval25_tokens import with_special_tokens

DOMAINS = ['biology', 'drones', 'earth_science', 'economics', 'hardware', 'law',
           'medicalsciences', 'politics', 'psychology', 'robotics', 'sustainable_living']
PREFIX = 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: '

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def atomic_array(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.partial')
    with tmp.open('wb') as f: np.savez(f, **arrays)
    os.replace(tmp, path)

def source_hash(root):
    root=Path(root)
    files=[p for folder in ('src','configs') for p in (root/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.json')]
    files+=list(root.glob('requirements-retrieval25.txt'))+[root/'docs/retrieval25_model_metadata.json']
    return fingerprint({p.relative_to(root).as_posix():digest(p) for p in sorted(files)})

def signature(folder, spec):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder/'signature.json'; value = {'fingerprint': fingerprint(spec), 'spec': spec}
    if path.exists() and read(path) != value:
        raise ValueError(f'Input/code/config changed; use a NEW output directory: {path}')
    if not path.exists(): dump(path, value)
    return value['fingerprint']

class RunLock:
    """Never remove another process's lock automatically, including after preemption."""
    def __init__(self, root): self.path = Path(root)/'RUNNING.lock'
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('x', encoding='utf-8') as f:
            json.dump({'pid': os.getpid(), 'slurm_job': os.getenv('SLURM_JOB_ID'), 'time': time.time()}, f)
        return self
    def __exit__(self, *args): self.path.unlink(missing_ok=True)

def windows(size, capacity=512, overlap=128):
    if size < 0 or not capacity > overlap >= 0: raise ValueError('Invalid window settings')
    begin = 0
    while True:
        end = min(size, begin+capacity); yield begin, end
        if end == size: break
        begin = end-overlap

def query_ids(tokenizer, row, limit=2048):
    """Same current-query-first/recent-history-last budgeting as pinned upstream."""
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    sep = tokenizer.encode('\n\nConversation History:\n', add_special_tokens=False)
    q = tokenizer.encode(row['query'], add_special_tokens=False)
    h = tokenizer.encode(row['history'], add_special_tokens=False)
    available = max(1, limit-len(prefix)-tokenizer.num_special_tokens_to_add(False))
    kept = q[:available]; remaining = max(0, available-len(kept)-len(sep))
    ids = with_special_tokens(tokenizer,prefix+kept+((sep+h[-remaining:]) if h and remaining else []))
    if len(ids) > limit: raise ValueError('Query budget exceeded')
    return ids, {'query_truncated': len(q)>len(kept), 'history_truncated': len(h)>remaining,
                 'input_tokens': len(ids)}

def update_features(first, best, second, seen, parents, orders, scores):
    """Scores can arrive in arbitrary block order. Singleton second = best at finalization."""
    if len(parents) != len(scores) or not np.isfinite(scores).all(): raise ValueError('Invalid scores')
    for p, order, s in zip(parents, orders, scores):
        p = int(p); s = float(s)
        if order == 0: first[p] = s
        if s >= best[p]: second[p], best[p] = best[p], s
        elif s > second[p]: second[p] = s
        seen[p] += 1

def finish_features(first, best, second, seen):
    if np.any(seen == 0) or not np.isfinite(first).all(): raise ValueError('Missing document/first block')
    second = np.where(seen == 1, best, second)
    out = np.column_stack([first, best, second]).astype(np.float32)
    if not np.isfinite(out).all(): raise ValueError('Invalid aggregation features')
    return out

def scores_for(features, method):
    if not 0 <= method.get('weight', 0) <= 1: raise ValueError('Invalid weight')
    first, best, second = features[:,:3].T
    kind = method['kind']; w = method.get('weight', 0)
    if kind == 'first': return first
    if kind == 'max': return best
    if kind == 'top2': return (1-w)*best+w*second
    if kind == 'headmax': return (1-w)*best+w*first
    if kind == 'countpen': return best-method['alpha']*features[:,5]
    if kind == 'chunkcount_calibrated':
        alpha = method['alpha']
        if not math.isfinite(alpha) or alpha < 0: raise ValueError('Invalid calibration coefficient')
        return best.astype(np.float64)+alpha*np.maximum(0.,features[:,5].astype(np.float64))
    if kind == 'lse': return features[:,3 if method['temperature']==.05 else 4]
    if kind == 'rankfusion':
        def ranks(v):
            order=np.argsort(-v,kind='stable'); ranks=np.empty(len(v));ranks[order]=np.arange(1,len(v)+1);return ranks
        return (1-w)/(60+ranks(best))+w/(60+ranks(first))
    raise ValueError(f'Unknown aggregation {kind}')

def rank(scores, ids, depth=100):
    if len(ids) != len(scores) or len(ids) != len(set(ids)): raise ValueError('Bad document mapping')
    if not np.isfinite(scores).all(): raise ValueError('Nonfinite scores')
    order = np.argsort(-scores, kind='stable')[:depth]
    return [(ids[i], float(scores[i])) for i in order]

def write_run(path, runs):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.partial')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for qid, pairs in runs.items():
            if len(pairs) != len({d for d, _ in pairs}): raise ValueError('Duplicate run documents')
            for k, (doc, score) in enumerate(pairs, 1):
                if not math.isfinite(score) or any(c.isspace() for c in doc+qid): raise ValueError('Bad TREC identifier/score')
                f.write(f'{qid} Q0 {doc} {k} {len(pairs)+1-k} agg\n')
    os.replace(tmp, path)
    dump(path.with_suffix('.scores.json'), runs)

def metric(pairs, gold):
    positives = {d for d, r in gold.items() if r > 0}
    if not positives: return {'ndcg_cut_10':0.0,'recall_100':0.0,'mrr_100':0.0}
    pairs = pairs[:100]
    hits = [i for i, (d, _) in enumerate(pairs, 1) if d in positives]
    dcg = sum(1/math.log2(i+1) for i in hits if i <= 10)
    ideal = sum(1/math.log2(i+1) for i in range(1, min(len(positives),10)+1))
    return {'ndcg_cut_10': dcg/ideal, 'recall_100': len(hits)/len(positives),
            'mrr_100': 1/hits[0] if hits else 0.0}

def cluster_interval(per_domain, repeats=2000, seed=42):
    """Map domain -> conversation -> list of paired per-turn metric differences."""
    rng = np.random.default_rng(seed); draws = np.zeros(repeats)
    for conversations in per_domain.values():
        clusters = list(conversations.values())
        if not clusters: raise ValueError('Empty bootstrap domain')
        sums = np.array([sum(x) for x in clusters]); counts = np.array([len(x) for x in clusters])
        chosen = rng.integers(0, len(clusters), size=(repeats,len(clusters)))
        draws += sums[chosen].sum(1)/counts[chosen].sum(1)/len(per_domain)
    return {'low': float(np.quantile(draws,.025)), 'high': float(np.quantile(draws,.975)),
            'repeats': repeats, 'seed': seed, 'unit': 'whole conversation within domain'}
