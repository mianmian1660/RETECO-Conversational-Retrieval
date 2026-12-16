from pathlib import Path
import math
import numpy as np
from .core import read, digest, dump

def corpus(path):
    import json
    seen = set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line); doc = str(r['doc_id']); text = r['content']
            if not doc or doc in seen or not isinstance(text, str): raise ValueError('Invalid/duplicate corpus record')
            seen.add(doc); yield doc, text

def queries(path, domain):
    rows = []
    for conv in read(path):
        for depth, turn in enumerate(conv['turns']):
            history = turn.get('conversation_history','')
            if history == 'No previous conversation.': history = ''
            rows.append({'topic': f"{conv['id']}_turn_{turn['turn_id']}", 'conversation': str(conv['id']),
                         'depth': depth, 'domain': domain, 'query': turn['query'], 'history': history})
    if len(rows) != len({r['topic'] for r in rows}): raise ValueError('Duplicate query ID')
    if any(not isinstance(r['query'],str) or not isinstance(r['history'],str) for r in rows): raise ValueError('Bad query/history')
    return rows

def split_rows(rows, seed=42, fraction=.2):
    if not 0 < fraction < 1: raise ValueError('Invalid validation fraction')
    ids = sorted({r['conversation'] for r in rows})
    if len(ids)<2: raise ValueError('Need at least two train conversations')
    np.random.default_rng(seed).shuffle(ids)
    n = min(len(ids)-1,max(1,math.ceil(len(ids)*fraction)))
    held = set(ids[:n])
    return {'fit': [r['topic'] for r in rows if r['conversation'] not in held],
            'valid': [r['topic'] for r in rows if r['conversation'] in held]}

def qrels(path, ids, rows):
    valid = set(ids); topics = {r['topic'] for r in rows}; result = {}; dropped = 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        q, _, d, rel = line.split(); rel = int(rel)
        if rel not in (0,1): raise ValueError('Protocol requires binary relevance')
        if q not in topics: raise ValueError(f'Unknown qrels topic {q}')
        if d not in valid: dropped += 1; continue
        docs = result.setdefault(q,{})
        if d in docs and docs[d] != rel: raise ValueError('Conflicting duplicate qrels')
        docs[d] = rel
    missing = topics-{q for q,g in result.items() if any(r>0 for r in g.values())}
    if missing: raise ValueError(f'Queries without corpus-positive qrels; explicit protocol review required: {sorted(missing)[:5]}')
    return result, dropped

def data_manifest(data, domains, splits):
    data = Path(data)
    return {d: {n: digest(data/d/n) for n in ['documents.jsonl']+
                [v for s in splits for v in [f'benchmark_{s}.json',f'qrels_{s}.txt']]}
            for d in domains}
