"""Round-3 H-group full-corpus chunk manifest for one domain/split.

Enumerates every corpus document and every frozen chunk (first block plus the
appended 512/128 windows recorded in ``R/indexes/<d>``), without loading a
model or reading qrels.  The output ``T/evidence/<domain>/fullcorpus.json``
contains, per valid topic, the ordered chunk list ``[doc_id, chunk, begin,
end, tokens]`` plus the shared metadata needed to reproduce the exact text
ranges.  For drones/valid the manifest is checked against 16,381 documents,
17,142 chunks, 325,698 question-by-chunk pairs and 311,239
question-by-document pairs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time

from common.base import DATA, REPO, corpus, dump, fingerprint, sha
from common.base import selected_queries
from retrieval.round2_chunks import windows

SCHEMA = 'round3-fullcorpus-v1'
DEFAULT_S = 'runs/method-sweep-20261202'
DEFAULT_R = 'runs/round2-five-20261202'


def _first(cfg, keys, default):
    for key in keys:
        value = cfg.get(key)
        if value:
            return value
    return default


def resolve(args):
    cfg = json.loads(args.config.read_text(encoding='utf-8')) if args.config.exists() else {}
    sources = cfg.get('sources', cfg.get('source_roots', {}))
    S = REPO / (_first(sources, ['method_sweep', 'method_sweep_root', 'S'], None)
                or cfg.get('old_root') or cfg.get('method_sweep_root') or DEFAULT_S)
    R = REPO / (_first(sources, ['round2', 'round2_root', 'R'], None)
                or cfg.get('round2_root') or cfg.get('round2') or DEFAULT_R)
    root = args.root if args.root is not None else (
        REPO / (cfg.get('root') or cfg.get('run_root')) if (cfg.get('root') or cfg.get('run_root')) else None)
    assert root is not None, 'configs/round3.json 缺少 root；请用 --root 指定运行根 T'
    rule = cfg.get('chunk', {})
    chunk_tokens = int(rule.get('tokens', cfg.get('chunk_tokens', 512)))
    overlap = int(rule.get('overlap', cfg.get('chunk_overlap', 128)))
    config_path = args.config if args.config.exists() else REPO / 'configs/method_sweep.json'
    return {'cfg': cfg, 'S': S, 'R': R, 'root': root, 'chunk_tokens': chunk_tokens,
            'overlap': overlap, 'config_sha': sha(config_path)}


def expected_windows(token_count, capacity, overlap):
    if token_count <= 0:
        return [(0, 0)]
    return list(windows(token_count, capacity, overlap))


def build(args):
    started = time.perf_counter()
    paths = resolve(args)
    domain, split = args.domain, args.split
    folder = paths['R'] / 'indexes' / domain
    complete_path = folder / 'complete.json'
    mapping_path = folder / 'extra.mapping.json'
    complete = json.loads(complete_path.read_text(encoding='utf-8'))
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    assert sha(mapping_path) == complete['mapping_sha'], 'extra mapping changed'

    ids, _texts = corpus(domain)
    token_counts = complete['token_counts']
    assert len(ids) == len(token_counts) == complete['documents'], 'document count mismatch'
    capacity = paths['chunk_tokens']
    overlap = paths['overlap']

    by_parent = {}
    for record in mapping:
        assert ids[record['parent']] == record['doc_id'], 'mapping parent/doc mismatch'
        by_parent.setdefault(record['parent'], []).append(record)

    documents = []
    for parent, doc_id in enumerate(ids):
        count = token_counts[parent]
        spans = expected_windows(count, capacity, overlap)
        records = by_parent.get(parent, [])
        assert len(spans) - 1 == len(records), (domain, doc_id, len(spans), len(records))
        chunks = [[0, spans[0][0], spans[0][1], spans[0][1] - spans[0][0]]]
        for record, (begin, end) in zip(records, spans[1:]):
            assert record['chunk'] == len(chunks), (domain, doc_id, record['chunk'], len(chunks))
            assert (record['begin'], record['end']) == (begin, end), (domain, doc_id, begin, end)
            chunks.append([record['chunk'], begin, end, end - begin])
        assert chunks[-1][2] == count or count == 0, (domain, doc_id, chunks[-1], count)
        assert sum(c[3] for c in chunks) >= count, 'chunk spans do not cover the document'
        documents.append({'doc_id': doc_id, 'full_tokens': count,
                          'chunks': [[c[0], c[1], c[2], c[3]] for c in chunks]})

    rows = selected_queries(domain, split)
    chunk_count = sum(len(d['chunks']) for d in documents)
    topics = {}
    for row in rows:
        topics[row['topic']] = {
            'query': row['query'], 'history': row['history'],
            'conversation': row['conversation'], 'depth': row['depth'],
            'chunks': [[d['doc_id'], c[0], c[1], c[2], c[3]]
                       for d in documents for c in d['chunks']],
        }

    counts = {'topics': len(rows), 'documents': len(documents), 'chunks': chunk_count,
              'question_chunk_pairs': len(rows) * chunk_count,
              'question_document_pairs': len(rows) * len(documents)}
    if domain == 'drones' and split == 'valid':
        assert len(rows) == 19, (len(rows), 'drones valid turns')
        assert len(documents) == 16381, len(documents)
        assert chunk_count == 17142, chunk_count
        assert counts['question_chunk_pairs'] == 325698, counts
        assert counts['question_document_pairs'] == 311239, counts

    payload = {
        'schema': SCHEMA, 'domain': domain, 'split': split,
        'config_sha': paths['config_sha'],
        'source_sha': {'corpus': sha(DATA / domain / 'documents.jsonl'),
                       'complete': sha(complete_path), 'mapping': sha(mapping_path),
                       'mapping_sha': complete['mapping_sha']},
        'chunk_rule': {'tokens': capacity, 'overlap': overlap,
                       'window': 'first [0, tokens]; then begin = previous end - overlap'},
        'topics': topics,
        'counts': counts,
        'stats': {'gpu': None, 'seconds': time.perf_counter() - started,
                  'model_scoring': False, 'scoring_model': args.model,
                  'source': 'R/indexes/<domain>/complete.json + extra.mapping.json'},
    }
    payload['manifest_fingerprint'] = fingerprint({
        'schema': SCHEMA, 'domain': domain, 'split': split,
        'config_sha': payload['config_sha'], 'source_sha': payload['source_sha'],
        'chunk_rule': payload['chunk_rule'], 'counts': counts})
    out = paths['root'] / 'evidence' / domain / 'fullcorpus.json'
    dump(out, payload)
    # The orchestrator's artifact pattern is fullcorpus/<domain>/<split>/*.json;
    # publish the same manifest there without a second serialization pass.
    mirror = paths['root'] / 'fullcorpus' / domain / split / 'fullcorpus.json'
    mirror.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mirror.exists():
            mirror.unlink()
        mirror.hardlink_to(out)
    except OSError:
        import shutil
        shutil.copyfile(out, mirror)
    print(f'FULLCORPUS COMPLETE {domain} {split} docs={len(documents)} chunks={chunk_count} '
          f'topics={len(rows)} pairs={counts["question_chunk_pairs"]}', flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=REPO / 'configs/round3.json')
    parser.add_argument('--root', type=Path, help='override run root T')
    parser.add_argument('--domain', default='drones')
    parser.add_argument('--split', default='valid')
    parser.add_argument('--model', default=None,
                        help='scoring model recorded by the orchestrator; this step is CPU-only')
    args = parser.parse_args()
    build(args)


if __name__ == '__main__':
    main()
