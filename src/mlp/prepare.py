#!/usr/bin/env python3
"""Independent BM25 candidate & feature builder for src/mlp/.

Builds per-domain .npz feature caches and BM25 baseline TREC runs (b0, b1,
b1_last1) directly from raw RETECO Track 2a data, without Word2Vec, GPU locks,
or the legacy 15-method freeze gate.

Supports two BM25 backends:
- official: vendor/starter_kit/official_baseline.py (Pyserini + gensim, exact
  RETECO baseline, requires JDK 21 + pyserini + gensim).
- starter:  vendor/starter_kit/bm25.py (pure Python Okapi BM25, zero Java deps,
  for quick local dry runs / synthetic tests).

Usage (from repo root):
    python src/mlp/prepare.py --root runs/mlp-exp --splits train dev
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import json
import math
import os
import re
import shutil
import time
import numpy as np

import common.base as C

PRONOUNS = frozenset({
    'it', 'its', 'itself', 'this', 'that', 'these', 'those',
    'they', 'them', 'their', 'theirs', 'he', 'him', 'his',
    'she', 'her', 'hers', 'such', 'same', 'former', 'latter', 'above',
})

TURN_HEADER_RE = re.compile(
    r'(?:^|\n)(?=(?:Turn\s*\d+\s*:|User\s*:|Question\s*:|Q\d*\s*:))',
    re.I,
)
USER_LINE_RE = re.compile(r'^(?:User|Question|Q\d*)\s*:\s*(.*)$', re.I)
ASSISTANT_LINE_RE = re.compile(r'^(?:Assistant|Answer|A\d*|System)\s*:', re.I)

FEATURE_NAMES = [
    # --- Concat group (indices 0..8): pure full_query + doc stats only ---
    'full_bm25_raw',
    'full_bm25_ratio',
    'full_cover',
    'full_idf_cover',
    'full_precision',
    'full_identifier_cover',
    'inverse_rank',
    'log_rank',
    'log_doc_length',
    # --- Current query group (indices 9..14) ---
    'current_bm25_raw',
    'current_bm25_ratio',
    'current_cover',
    'current_idf_cover',
    'current_precision',
    'current_identifier_cover',
    # --- History group (indices 15..20) ---
    'history_bm25_raw',
    'history_bm25_ratio',
    'history_cover',
    'history_idf_cover',
    'last_turn_bm25_raw',
    'last_turn_cover',
    # --- Cross & turn-level context group (indices 21..27) ---
    'cover_product',
    'bm25_q_minus_h',
    'history_only_signal',
    'depth_norm',
    'query_len_log',
    'has_pronoun',
    'qh_overlap',
]

FEATURE_GROUPS = {
    'concat': [
        'full_bm25_raw', 'full_bm25_ratio', 'full_cover', 'full_idf_cover',
        'full_precision', 'full_identifier_cover', 'inverse_rank', 'log_rank',
        'log_doc_length',
    ],
    'current': [
        'current_bm25_raw', 'current_bm25_ratio', 'current_cover',
        'current_idf_cover', 'current_precision', 'current_identifier_cover',
    ],
    'history': [
        'history_bm25_raw', 'history_bm25_ratio', 'history_cover',
        'history_idf_cover', 'last_turn_bm25_raw', 'last_turn_cover',
    ],
    'last_turn_only': [
        'last_turn_bm25_raw', 'last_turn_cover',
    ],
    'cross': [
        'full_bm25_raw', 'full_bm25_ratio', 'inverse_rank', 'log_rank',
        'log_doc_length', 'cover_product', 'bm25_q_minus_h', 'history_only_signal',
    ],
    'context': [
        'depth_norm', 'query_len_log', 'has_pronoun', 'qh_overlap',
    ],
}

TURN_LEVEL_FEATURES = frozenset({'depth_norm', 'query_len_log', 'has_pronoun', 'qh_overlap'})

SCORE_GAP_FEATURES = frozenset({
    'full_bm25_raw', 'current_bm25_raw', 'history_bm25_raw', 'last_turn_bm25_raw',
    'full_idf_cover', 'current_idf_cover', 'history_idf_cover',
})


def extract_last_turn(history: str) -> str:
    """Extract the most recent turn from conversation_history."""
    text = (history or '').strip()
    if not text:
        return ''
    blocks = [b.strip() for b in TURN_HEADER_RE.split(text) if b.strip()]
    if len(blocks) >= 2:
        return blocks[-1]
    paras = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    if len(paras) >= 2:
        return paras[-1]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ''


def extract_user_history(history: str) -> str:
    """Extract user utterances from history when role labels exist; else return full history."""
    text = (history or '').strip()
    if not text:
        return ''
    user_chunks = []
    collecting = False
    found_labels = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_user = USER_LINE_RE.match(stripped)
        if m_user:
            found_labels = True
            collecting = True
            if m_user.group(1).strip():
                user_chunks.append(m_user.group(1).strip())
            continue
        if ASSISTANT_LINE_RE.match(stripped):
            found_labels = True
            collecting = False
            continue
        if collecting:
            user_chunks.append(stripped)
    return '\n'.join(user_chunks) if found_labels and user_chunks else text


def query_with_last_turn(row: dict) -> str:
    last = extract_last_turn(row.get('history', ''))
    return row['query'] + (f'\n\nConversation History:\n{last}' if last else '')


def configure_java_flexible():
    """Find JDK without requiring ~/.local/jdks/java-home.txt if JAVA_HOME or PATH has java."""
    java_home = os.environ.get('JAVA_HOME')
    home_file = Path.home() / '.local/jdks/java-home.txt'
    if not java_home and home_file.exists():
        java_home = home_file.read_text(encoding='utf-8').strip()
    if not java_home:
        java_bin = shutil.which('java')
        if java_bin:
            java_home = str(Path(java_bin).resolve().parents[1])
    if not java_home:
        raise RuntimeError(
            'JDK not found. Run `bash scripts/fetch_jdk.sh` or set JAVA_HOME, '
            'or use `--backend starter` for pure-Python BM25 dry runs.'
        )
    os.environ['JAVA_HOME'] = java_home
    jvm_path = Path(java_home) / 'lib/server/libjvm.so'
    if jvm_path.exists():
        os.environ['JVM_PATH'] = str(jvm_path)


class OfficialBM25Wrapper:
    """Official RETECO BM25 (Pyserini Lucene Analyzer + gensim LuceneBM25Model)."""

    def __init__(self, cache_dir: Path, domain: str, ids: list, texts: list, corpus_sha: str):
        import joblib
        configure_java_flexible()
        starter_dir = str(C.REPO / 'vendor/starter_kit')
        if starter_dir not in sys.path:
            sys.path.insert(0, starter_dir)
        from official_baseline import OfficialBM25
        from pyserini import analysis

        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        cache = cache_dir / domain / 'lexical_official.joblib'
        if cache.exists():
            payload = joblib.load(cache)
            if payload.get('corpus_sha') == corpus_sha:
                self.ids, self.dictionary, self.model, self.index = payload['objects']
            else:
                payload = None
        else:
            payload = None

        if payload is None:
            official = OfficialBM25(texts, ids)
            self.ids, self.dictionary = ids, official.dictionary
            self.model, self.index = official.model, official.index
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix('.joblib.tmp')
            joblib.dump(
                {'corpus_sha': corpus_sha, 'objects': (self.ids, self.dictionary, self.model, self.index)},
                tmp,
            )
            tmp.replace(cache)

        self.lookup = {d: i for i, d in enumerate(self.ids)}

    def scores(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            return np.zeros(len(self.ids), dtype=np.float32)
        bow = self.dictionary.doc2bow(self.analyzer.analyze(query))
        return np.asarray(self.index[self.model[bow]], dtype=np.float32)


class StarterBM25Wrapper:
    """Pure-Python Okapi BM25 fallback (vendor/starter_kit/bm25.py) with zero Java deps."""

    def __init__(self, ids: list, texts: list):
        starter_dir = str(C.REPO / 'vendor/starter_kit')
        if starter_dir not in sys.path:
            sys.path.insert(0, starter_dir)
        from bm25 import BM25, tokenize

        self.ids = ids
        self.lookup = {d: i for i, d in enumerate(self.ids)}
        self.tokenize = tokenize
        self.bm25 = BM25(ids, texts)

    def scores(self, query: str) -> np.ndarray:
        arr = np.zeros(len(self.ids), dtype=np.float32)
        if not query or not query.strip():
            return arr
        q_terms = self.tokenize(query)
        if not q_terms:
            return arr
        for i in range(self.bm25.N):
            arr[i] = float(self.bm25._score(q_terms, i))
        return arr


def load_corpus_from(data_dir: Path, domain: str):
    ids, texts = [], []
    with (data_dir / domain / 'documents.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ids.append(str(r['doc_id']))
            texts.append(r['content'])
    assert len(ids) == len(set(ids)), f'{domain}: duplicate doc_id'
    return ids, texts


def load_queries_from(data_dir: Path, domain: str, split: str):
    conversations = json.loads((data_dir / domain / f'benchmark_{split}.json').read_text(encoding='utf-8'))
    result = []
    for conversation in conversations:
        for depth, turn in enumerate(conversation['turns']):
            history = turn.get('conversation_history', '')
            if history == 'No previous conversation.':
                history = ''
            result.append({
                'topic': f"{conversation['id']}_turn_{turn['turn_id']}",
                'conversation': str(conversation['id']),
                'depth': depth,
                'query': turn['query'],
                'history': history,
                'domain': domain,
            })
    assert len({r['topic'] for r in result}) == len(result)
    return result


def load_filtered_qrels_from(data_dir: Path, domain: str, split: str, valid_ids: set):
    qrels = {}
    path = data_dir / domain / f'qrels_{split}.txt'
    if not path.exists():
        return None
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        topic, _, doc, rel = line.split()
        if doc in valid_ids:
            qrels.setdefault(topic, {})[doc] = int(rel)
    return {q: docs for q, docs in qrels.items() if docs}


def extract_identifiers(text: str) -> set:
    found = re.findall(r'\b(?:[A-Z][A-Za-z0-9_-]{2,}|[a-z]+[_-][a-z0-9_-]+|[a-z]+\d+[a-z0-9]*)\b', text or '')
    return {t.lower() for t in found} - C.STOP


def compute_features_for_row(row, candidates, doc_tokens, idf, lexical, score_cache):
    """Compute the 28-dim structured feature matrix (depth=len(candidates), D=28) and raw BM25 vector."""
    q_text = row['query']
    h_text = row['history']
    last_text = extract_last_turn(h_text)
    full_text = C.full_query(row)

    q_all_tokens = C.tokenize(q_text)
    q_terms = set(q_all_tokens) - C.STOP
    h_terms = set(C.tokenize(h_text)) - C.STOP
    last_terms = set(C.tokenize(last_text)) - C.STOP
    full_terms = q_terms | h_terms

    q_idents = extract_identifiers(q_text)
    full_idents = extract_identifiers(full_text)

    qs = score_cache['q']
    hs = score_cache['h']
    fs = score_cache['full']
    ls = score_cache['last']

    q_max = max(float(qs.max()), 1e-6)
    h_max = max(float(hs.max()), 1e-6)
    f_max = max(float(fs.max()), 1e-6)

    def cover(words, doc_set):
        return len(words & doc_set) / max(len(words), 1)

    def idf_cover(words, doc_set):
        denom = sum(idf.get(w, 0.0) for w in words)
        if denom <= 1e-12:
            return 0.0
        return sum(idf.get(w, 0.0) for w in (words & doc_set)) / denom

    depth_norm = min(row['depth'], 8) / 8.0
    query_len_log = math.log1p(len(q_terms))
    has_pronoun = 1.0 if any(t in PRONOUNS for t in q_all_tokens) else 0.0
    qh_overlap = len(q_terms & h_terms) / max(len(q_terms), 1)

    rows_out = []
    raw_bm25 = []
    for rank, (doc_id, _) in enumerate(candidates, 1):
        idx = lexical.lookup[doc_id]
        tokens = doc_tokens[idx]
        doc_set = set(tokens)
        doc_unique = max(len(doc_set), 1)

        f_raw = float(fs[idx])
        q_raw = float(qs[idx])
        h_raw = float(hs[idx])
        l_raw = float(ls[idx])
        raw_bm25.append(f_raw)

        f_ratio = f_raw / f_max
        q_ratio = q_raw / q_max
        h_ratio = h_raw / h_max

        fc = cover(full_terms, doc_set)
        qc = cover(q_terms, doc_set)
        hc = cover(h_terms, doc_set)
        lc = cover(last_terms, doc_set)

        rows_out.append([
            # Concat group (0..8)
            f_raw,
            f_ratio,
            fc,
            idf_cover(full_terms, doc_set),
            len(full_terms & doc_set) / doc_unique,
            cover(full_idents, doc_set),
            1.0 / rank,
            math.log1p(rank),
            math.log1p(len(tokens)),
            # Current group (9..14)
            q_raw,
            q_ratio,
            qc,
            idf_cover(q_terms, doc_set),
            len(q_terms & doc_set) / doc_unique,
            cover(q_idents, doc_set),
            # History group (15..20)
            h_raw,
            h_ratio,
            hc,
            idf_cover(h_terms, doc_set),
            l_raw,
            lc,
            # Cross & Context group (21..27)
            qc * hc,
            q_ratio - h_ratio,
            (1.0 - qc) * hc,
            depth_norm,
            query_len_log,
            has_pronoun,
            qh_overlap,
        ])

    return np.asarray(rows_out, dtype=np.float32), np.asarray(raw_bm25, dtype=np.float32)


def prepare_domain(
    data_dir: Path,
    root: Path,
    domain: str,
    splits: list,
    backend: str = 'official',
    depth: int = 100,
    force: bool = False,
):
    started = time.perf_counter()
    mlp_dir = root / 'mlp_data'
    domain_out = mlp_dir / domain
    domain_out.mkdir(parents=True, exist_ok=True)

    # Check if all requested splits are already built
    if not force and all((domain_out / f'{sp}.npz').exists() for sp in splits):
        print(f'[cached] {domain} ({",".join(splits)})', flush=True)
        return

    ids, texts = load_corpus_from(data_dir, domain)
    valid_id_set = set(ids)
    corpus_sha = C.sha(data_dir / domain / 'documents.jsonl')
    actual_depth = min(depth, len(ids))

    if backend == 'official':
        lexical = OfficialBM25Wrapper(root / 'lexical_cache', domain, ids, texts, corpus_sha)
    elif backend == 'starter':
        lexical = StarterBM25Wrapper(ids, texts)
    else:
        raise ValueError(f'Unknown backend: {backend}')

    doc_tokens = [C.tokenize(t) for t in texts]
    df = Counter(t for ts in doc_tokens for t in set(ts))
    n_docs = len(ids)
    idf = {t: math.log((n_docs + 1) / (n + 1)) + 1.0 for t, n in df.items()}

    C.dump(domain_out / 'document_ids.json', ids)

    for split in splits:
        npz_path = domain_out / f'{split}.npz'
        if not force and npz_path.exists():
            print(f'[cached] {domain}/{split}', flush=True)
            continue

        split_started = time.perf_counter()
        rows = load_queries_from(data_dir, domain, split)
        truth = load_filtered_qrels_from(data_dir, domain, split, valid_id_set)
        if truth is not None:
            rows = [r for r in rows if r['topic'] in truth]

        b0_run, b1_run, b1_last1_run = {}, {}, {}
        feature_list, bm25_raw_list, cand_idx_list = [], [], []
        query_timings = []

        for row in rows:
            t0 = time.perf_counter()
            qs = lexical.scores(row['query'])
            t_b0 = time.perf_counter() - t0

            t1 = time.perf_counter()
            fs = lexical.scores(C.full_query(row))
            t_b1 = time.perf_counter() - t1

            hs = lexical.scores(row['history']) if row['history'] else np.zeros(n_docs, dtype=np.float32)
            last_text = extract_last_turn(row['history'])
            ls = lexical.scores(last_text) if last_text else np.zeros(n_docs, dtype=np.float32)
            q_last_scores = lexical.scores(query_with_last_turn(row)) if last_text else qs

            b0_ranked = C.ranked(qs, ids, depth=actual_depth)
            b1_ranked = C.ranked(fs, ids, depth=actual_depth)
            b1_last1_ranked = C.ranked(q_last_scores, ids, depth=actual_depth)

            b0_run[row['topic']] = b0_ranked
            b1_run[row['topic']] = b1_ranked
            b1_last1_run[row['topic']] = b1_last1_ranked

            t2 = time.perf_counter()
            feats, raw_b = compute_features_for_row(
                row,
                b1_ranked,
                doc_tokens,
                idf,
                lexical,
                {'q': qs, 'h': hs, 'full': fs, 'last': ls},
            )
            t_feat = time.perf_counter() - t2

            feature_list.append(feats)
            bm25_raw_list.append(raw_b)
            cand_idx_list.append([lexical.lookup[d] for d, _ in b1_ranked])
            query_timings.append({
                'domain': domain,
                'topic': row['topic'],
                'b0_seconds': t_b0,
                'b1_seconds': t_b1,
                'feature_seconds': t_feat,
                'total_prepare_seconds': t_b1 + t_feat,
            })

        # Write TREC runs compatible with src/evaluation/audit.py (requires 100 docs when corpus>=100)
        if actual_depth == 100:
            C.write_run(C.run_path(root, domain, split, 'b0'), b0_run)
            C.write_run(C.run_path(root, domain, split, 'b1'), b1_run)
            C.write_run(C.run_path(root, domain, split, 'b1_last1'), b1_last1_run)

        payload = {
            'features': np.stack(feature_list, axis=0).astype(np.float32),
            'bm25_raw': np.stack(bm25_raw_list, axis=0).astype(np.float32),
            'candidates': np.asarray(cand_idx_list, dtype=np.int32),
            'depths': np.asarray([r['depth'] for r in rows], dtype=np.int32),
        }

        if split == 'train':
            parts = C.partition(rows, seed=42, fraction=0.2)
            held = set(parts['valid'])
            is_valid = np.asarray([r['topic'] in held for r in rows], dtype=bool)
            payload['is_valid'] = is_valid
            assert truth is not None, f'Missing qrels_train.txt for {domain}'
            labels = np.asarray(
                [[truth[r['topic']].get(d, 0) for d, _ in b1_run[r['topic']]] for r in rows],
                dtype=np.float32,
            )
            payload['labels'] = labels

            # Also write valid-split BM25 runs so audit.py --split valid works directly
            if actual_depth == 100:
                valid_topics = {r['topic'] for r in rows if r['topic'] in held}
                C.write_run(C.run_path(root, domain, 'valid', 'b0'), {q: b0_run[q] for q in valid_topics})
                C.write_run(C.run_path(root, domain, 'valid', 'b1'), {q: b1_run[q] for q in valid_topics})
                C.write_run(C.run_path(root, domain, 'valid', 'b1_last1'), {q: b1_last1_run[q] for q in valid_topics})

        tmp_npz = npz_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp_npz, **payload)
        tmp_npz.replace(npz_path)

        C.dump(
            domain_out / f'{split}.rows.json',
            [{'topic': r['topic'], 'conversation': r['conversation'], 'depth': r['depth'], 'domain': domain} for r in rows],
        )
        C.dump(
            domain_out / f'{split}.timing.json',
            {'backend': backend, 'seconds': time.perf_counter() - split_started, 'queries': query_timings},
        )
        print(
            f'[built] {domain}/{split}: {len(rows)} queries, features={payload["features"].shape}, '
            f'backend={backend}, {time.perf_counter() - split_started:.1f}s',
            flush=True,
        )

    print(f'[done] {domain} total {time.perf_counter() - started:.1f}s', flush=True)


def write_schema(root: Path, backend: str, data_dir: Path, domains: list):
    C.dump(
        root / 'mlp_data/schema.json',
        {
            'schema': 'mlp-features-v1',
            'backend': backend,
            'data_dir': str(data_dir),
            'domains': domains,
            'feature_names': FEATURE_NAMES,
            'feature_groups': FEATURE_GROUPS,
            'turn_level_features': sorted(TURN_LEVEL_FEATURES),
            'score_gap_features': sorted(SCORE_GAP_FEATURES),
        },
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=C.DATA, help='Path to track2_recor directory')
    p.add_argument('--root', type=Path, default=C.REPO / 'runs/mlp-exp', help='Output experiment root')
    p.add_argument('--domains', nargs='+', default=C.config()['domains'])
    p.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['train'])
    p.add_argument('--backend', choices=['official', 'starter'], default='official')
    p.add_argument('--depth', type=int, default=100)
    p.add_argument('--force', action='store_true', help='Overwrite existing .npz caches')
    return p.parse_args()


def main():
    args = parse_args()
    write_schema(args.root, args.backend, args.data_dir, args.domains)
    for domain in args.domains:
        prepare_domain(
            data_dir=args.data_dir,
            root=args.root,
            domain=domain,
            splits=args.splits,
            backend=args.backend,
            depth=args.depth,
            force=args.force,
        )


if __name__ == '__main__':
    main()
