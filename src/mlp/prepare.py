#!/usr/bin/env python3
"""Independent BM25 candidate & v2 feature builder for src/mlp/.

Builds per-domain .npz feature caches and BM25 baseline TREC runs (b0, b1,
b1_last1) directly from raw RETECO Track 2a data, without Word2Vec, GPU locks,
or the legacy 15-method freeze gate.

v2 features (44 dims total, cleanly grouped for ablations):
- 0..27:  v1 structured features (concat / current / history / cross / context)
- 28..32: #4 Sliding-window Lexical MaxP (150-token window, 75-token stride)
- 33..38: #5 Bigram coverage & Term / Cross-branch Proximity
- 39..43: #7 Lightweight Dense Semantic Similarity (optional, e.g. bge-small-en-v1.5)

Usage (from repo root):
    python src/mlp/prepare.py --root runs/mlp-v2 --lexical-cache runs/mlp-exp/lexical_cache \
        --splits train --backend official --semantic-model BAAI/bge-small-en-v1.5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter, defaultdict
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
    # --- v1 Concat group (indices 0..8): pure full_query + doc stats only ---
    'full_bm25_raw',
    'full_bm25_ratio',
    'full_cover',
    'full_idf_cover',
    'full_precision',
    'full_identifier_cover',
    'inverse_rank',
    'log_rank',
    'log_doc_length',
    # --- v1 Current query group (indices 9..14) ---
    'current_bm25_raw',
    'current_bm25_ratio',
    'current_cover',
    'current_idf_cover',
    'current_precision',
    'current_identifier_cover',
    # --- v1 History group (indices 15..20) ---
    'history_bm25_raw',
    'history_bm25_ratio',
    'history_cover',
    'history_idf_cover',
    'last_turn_bm25_raw',
    'last_turn_cover',
    # --- v1 Cross & turn-level context group (indices 21..27) ---
    'cover_product',
    'bm25_q_minus_h',
    'history_only_signal',
    'depth_norm',
    'query_len_log',
    'has_pronoun',
    'qh_overlap',
    # --- #4 Sliding-Window Lexical MaxP (indices 28..32) ---
    'full_maxp_idf_cover',
    'full_maxp_density',
    'current_maxp_idf_cover',
    'history_maxp_idf_cover',
    'joint_maxp_cover',
    # --- #5 Bigram & Term / Cross Proximity (indices 33..38) ---
    'full_bigram_cover',
    'current_bigram_cover',
    'history_bigram_cover',
    'full_min_span_prox',
    'current_min_span_prox',
    'qh_cross_prox',
    # --- #7 Lightweight Semantic Similarity (indices 39..43) ---
    'full_sem_sim',
    'current_sem_sim',
    'history_sem_sim',
    'last_turn_sem_sim',
    'sem_q_minus_h',
]

FEATURE_GROUPS = {
    'v1_concat': [
        'full_bm25_raw', 'full_bm25_ratio', 'full_cover', 'full_idf_cover',
        'full_precision', 'full_identifier_cover', 'inverse_rank', 'log_rank',
        'log_doc_length',
    ],
    'concat': [
        'full_bm25_raw', 'full_bm25_ratio', 'full_cover', 'full_idf_cover',
        'full_precision', 'full_identifier_cover', 'inverse_rank', 'log_rank',
        'log_doc_length',
        'full_maxp_idf_cover', 'full_maxp_density',
        'full_bigram_cover', 'full_min_span_prox',
    ],
    'concat_sem': [
        'full_bm25_raw', 'full_bm25_ratio', 'full_cover', 'full_idf_cover',
        'full_precision', 'full_identifier_cover', 'inverse_rank', 'log_rank',
        'log_doc_length',
        'full_maxp_idf_cover', 'full_maxp_density',
        'full_bigram_cover', 'full_min_span_prox',
        'full_sem_sim',
    ],
    'current': [
        'current_bm25_raw', 'current_bm25_ratio', 'current_cover',
        'current_idf_cover', 'current_precision', 'current_identifier_cover',
        'current_maxp_idf_cover', 'current_bigram_cover', 'current_min_span_prox',
        'current_sem_sim',
    ],
    'history': [
        'history_bm25_raw', 'history_bm25_ratio', 'history_cover',
        'history_idf_cover', 'last_turn_bm25_raw', 'last_turn_cover',
        'history_maxp_idf_cover', 'history_bigram_cover',
        'history_sem_sim', 'last_turn_sem_sim',
    ],
    'last_turn_only': [
        'last_turn_bm25_raw', 'last_turn_cover', 'last_turn_sem_sim',
    ],
    'maxp': [
        'full_maxp_idf_cover', 'full_maxp_density', 'current_maxp_idf_cover',
        'history_maxp_idf_cover', 'joint_maxp_cover',
    ],
    'proximity': [
        'full_bigram_cover', 'current_bigram_cover', 'history_bigram_cover',
        'full_min_span_prox', 'current_min_span_prox', 'qh_cross_prox',
    ],
    'semantic': [
        'full_sem_sim', 'current_sem_sim', 'history_sem_sim',
        'last_turn_sem_sim', 'sem_q_minus_h',
    ],
    'cross': [
        'full_bm25_raw', 'full_bm25_ratio', 'inverse_rank', 'log_rank',
        'log_doc_length', 'cover_product', 'bm25_q_minus_h', 'history_only_signal',
        'full_maxp_idf_cover', 'full_maxp_density', 'joint_maxp_cover',
        'full_bigram_cover', 'full_min_span_prox', 'qh_cross_prox',
        'full_sem_sim', 'sem_q_minus_h',
    ],
    'context': [
        'depth_norm', 'query_len_log', 'has_pronoun', 'qh_overlap',
    ],
}

TURN_LEVEL_FEATURES = frozenset({'depth_norm', 'query_len_log', 'has_pronoun', 'qh_overlap'})

SCORE_GAP_FEATURES = frozenset({
    'full_bm25_raw', 'current_bm25_raw', 'history_bm25_raw', 'last_turn_bm25_raw',
    'full_idf_cover', 'current_idf_cover', 'history_idf_cover',
    'full_maxp_idf_cover', 'current_maxp_idf_cover', 'history_maxp_idf_cover',
    'full_sem_sim', 'current_sem_sim', 'history_sem_sim', 'last_turn_sem_sim',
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


def content_bigrams(tokens: list) -> set:
    """Consecutive token bigrams excluding pure stopword-stopword pairs."""
    return {
        (tokens[i], tokens[i + 1])
        for i in range(len(tokens) - 1)
        if not (tokens[i] in C.STOP and tokens[i + 1] in C.STOP)
    }


def min_distinct_term_proximity(matched_terms: set, pos_map: dict, idf: dict, max_terms: int = 8) -> float:
    """Proximity in (0, 1] based on minimum word distance between any 2 distinct matched terms."""
    if len(matched_terms) < 2:
        return 0.0
    if len(matched_terms) > max_terms:
        terms = sorted(matched_terms, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    else:
        terms = list(matched_terms)
    events = []
    for tid, w in enumerate(terms):
        for p in pos_map.get(w, ()):
            events.append((p, tid))
    if len(events) < 2:
        return 0.0
    events.sort()
    min_dist = None
    prev_p, prev_t = events[0]
    for p, t in events[1:]:
        if t != prev_t:
            d = p - prev_p
            if min_dist is None or d < min_dist:
                min_dist = d
                if min_dist <= 1:
                    break
        prev_p, prev_t = p, t
    if min_dist is None:
        return 0.0
    return 1.0 / math.log2(2.0 + min_dist)


def cross_term_proximity(q_matched: set, h_matched: set, pos_map: dict, idf: dict, max_terms: int = 8) -> float:
    """Minimum word distance in doc between a current-query term and a history term."""
    if not q_matched or not h_matched:
        return 0.0
    h_side = (h_matched - q_matched) or h_matched
    q_list = sorted(q_matched, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    h_list = sorted(h_side, key=lambda w: -idf.get(w, 0.0))[:max_terms]
    events = []
    for w in q_list:
        for p in pos_map.get(w, ()):
            events.append((p, 0))
    for w in h_list:
        for p in pos_map.get(w, ()):
            events.append((p, 1))
    if len(events) < 2:
        return 0.0
    events.sort()
    min_dist = None
    prev_p, prev_s = events[0]
    for p, s in events[1:]:
        if s != prev_s:
            d = p - prev_p
            if min_dist is None or d < min_dist:
                min_dist = d
                if min_dist <= 1:
                    break
        prev_p, prev_s = p, s
    if min_dist is None:
        return 0.0
    return 1.0 / math.log2(2.0 + min_dist)


class DocPassageCache:
    """Lazy per-document cache of passage windows, bigrams, and inverted positions."""

    def __init__(self, doc_tokens: list, window_size: int = 150, stride: int = 75):
        self.doc_tokens = doc_tokens
        self.window_size = window_size
        self.stride = stride
        self._cache = {}

    def get(self, idx: int) -> dict:
        entry = self._cache.get(idx)
        if entry is not None:
            return entry
        tokens = self.doc_tokens[idx]
        doc_set = set(tokens)
        n = len(tokens)
        if n <= self.window_size:
            windows = [(doc_set, max(n, 1))]
        else:
            windows = []
            pos = 0
            while pos < n:
                chunk = tokens[pos:pos + self.window_size]
                windows.append((set(chunk), len(chunk)))
                if pos + self.window_size >= n:
                    break
                pos += self.stride
        bigrams = content_bigrams(tokens)
        pos_map = defaultdict(list)
        for i, tok in enumerate(tokens):
            if tok not in C.STOP:
                pos_map[tok].append(i)
        entry = {
            'len': n,
            'set': doc_set,
            'windows': windows,
            'bigrams': bigrams,
            'pos': dict(pos_map),
        }
        self._cache[idx] = entry
        return entry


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
        payload = None
        if cache.exists():
            loaded = joblib.load(cache)
            if loaded.get('corpus_sha') == corpus_sha:
                payload = loaded

        if payload is not None:
            self.ids, self.dictionary, self.model, self.index = payload['objects']
        else:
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


def compute_lexical_features_for_row(row, candidates, doc_cache: DocPassageCache, idf, lexical, score_cache):
    """Compute the 39 lexical features (v1 28 + #4 MaxP 5 + #5 Bigram/Prox 6) and raw BM25 vector."""
    q_text = row['query']
    h_text = row['history']
    last_text = extract_last_turn(h_text)
    full_text = C.full_query(row)

    q_all_tokens = C.tokenize(q_text)
    h_all_tokens = C.tokenize(h_text)
    full_all_tokens = q_all_tokens + h_all_tokens

    q_terms = set(q_all_tokens) - C.STOP
    h_terms = set(h_all_tokens) - C.STOP
    last_terms = set(C.tokenize(last_text)) - C.STOP
    full_terms = q_terms | h_terms

    q_bigrams = content_bigrams(q_all_tokens)
    h_bigrams = content_bigrams(h_all_tokens)
    full_bigrams = q_bigrams | h_bigrams

    q_idents = extract_identifiers(q_text)
    full_idents = extract_identifiers(full_text)

    qs = score_cache['q']
    hs = score_cache['h']
    fs = score_cache['full']
    ls = score_cache['last']

    q_max = max(float(qs.max()), 1e-6)
    h_max = max(float(hs.max()), 1e-6)
    f_max = max(float(fs.max()), 1e-6)

    q_idf_denom = sum(idf.get(w, 0.0) for w in q_terms)
    h_idf_denom = sum(idf.get(w, 0.0) for w in h_terms)
    f_idf_denom = sum(idf.get(w, 0.0) for w in full_terms)

    def cover(words, target_set):
        return len(words & target_set) / max(len(words), 1)

    def idf_cover(words, denom, target_set):
        if denom <= 1e-12:
            return 0.0
        return sum(idf.get(w, 0.0) for w in (words & target_set)) / denom

    depth_norm = min(row['depth'], 8) / 8.0
    query_len_log = math.log1p(len(q_terms))
    has_pronoun = 1.0 if any(t in PRONOUNS for t in q_all_tokens) else 0.0
    qh_overlap = len(q_terms & h_terms) / max(len(q_terms), 1)

    rows_out = []
    raw_bm25 = []
    for rank, (doc_id, _) in enumerate(candidates, 1):
        idx = lexical.lookup[doc_id]
        entry = doc_cache.get(idx)
        doc_set = entry['set']
        doc_unique = max(len(doc_set), 1)

        f_raw = float(fs[idx])
        q_raw = float(qs[idx])
        h_raw = float(hs[idx])
        l_raw = float(ls[idx])
        raw_bm25.append(f_raw)

        f_ratio = f_raw / f_max
        q_ratio = q_raw / q_max
        h_ratio = h_raw / h_max

        q_matched = q_terms & doc_set
        h_matched = h_terms & doc_set
        f_matched = full_terms & doc_set

        fc = len(f_matched) / max(len(full_terms), 1)
        qc = len(q_matched) / max(len(q_terms), 1)
        hc = len(h_matched) / max(len(h_terms), 1)
        lc = cover(last_terms, doc_set)

        # --- #4 Sliding-window Lexical MaxP ---
        max_f_idf, max_f_dens = 0.0, 0.0
        max_q_idf, max_h_idf, max_joint = 0.0, 0.0, 0.0
        for w_set, w_len in entry['windows']:
            f_hit = f_matched & w_set
            if f_hit:
                if f_idf_denom > 1e-12:
                    v = sum(idf.get(w, 0.0) for w in f_hit) / f_idf_denom
                    if v > max_f_idf:
                        max_f_idf = v
                d_val = len(f_hit) / w_len
                if d_val > max_f_dens:
                    max_f_dens = d_val
            q_hit = q_matched & w_set
            h_hit = h_matched & w_set
            if q_hit and q_idf_denom > 1e-12:
                vq = sum(idf.get(w, 0.0) for w in q_hit) / q_idf_denom
                if vq > max_q_idf:
                    max_q_idf = vq
            if h_hit and h_idf_denom > 1e-12:
                vh = sum(idf.get(w, 0.0) for w in h_hit) / h_idf_denom
                if vh > max_h_idf:
                    max_h_idf = vh
            if q_hit and h_hit:
                vj = (len(q_hit) / max(len(q_terms), 1)) * (len(h_hit) / max(len(h_terms), 1))
                if vj > max_joint:
                    max_joint = vj

        # --- #5 Bigram & Proximity ---
        doc_bg = entry['bigrams']
        f_bg = len(full_bigrams & doc_bg) / max(len(full_bigrams), 1) if full_bigrams else 0.0
        q_bg = len(q_bigrams & doc_bg) / max(len(q_bigrams), 1) if q_bigrams else 0.0
        h_bg = len(h_bigrams & doc_bg) / max(len(h_bigrams), 1) if h_bigrams else 0.0

        pos_map = entry['pos']
        f_prox = min_distinct_term_proximity(f_matched, pos_map, idf)
        q_prox = min_distinct_term_proximity(q_matched, pos_map, idf)
        qh_prox = cross_term_proximity(q_matched, h_matched, pos_map, idf)

        rows_out.append([
            # v1 Concat (0..8)
            f_raw,
            f_ratio,
            fc,
            idf_cover(f_matched, f_idf_denom, doc_set),
            len(f_matched) / doc_unique,
            cover(full_idents, doc_set),
            1.0 / rank,
            math.log1p(rank),
            math.log1p(entry['len']),
            # v1 Current (9..14)
            q_raw,
            q_ratio,
            qc,
            idf_cover(q_matched, q_idf_denom, doc_set),
            len(q_matched) / doc_unique,
            cover(q_idents, doc_set),
            # v1 History (15..20)
            h_raw,
            h_ratio,
            hc,
            idf_cover(h_matched, h_idf_denom, doc_set),
            l_raw,
            lc,
            # v1 Cross & Context (21..27)
            qc * hc,
            q_ratio - h_ratio,
            (1.0 - qc) * hc,
            depth_norm,
            query_len_log,
            has_pronoun,
            qh_overlap,
            # #4 Lexical MaxP (28..32)
            max_f_idf,
            max_f_dens,
            max_q_idf,
            max_h_idf,
            max_joint,
            # #5 Bigram & Proximity (33..38)
            f_bg,
            q_bg,
            h_bg,
            f_prox,
            q_prox,
            qh_prox,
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
    lexical_cache: Path = None,
    semantic_encoder=None,
):
    started = time.perf_counter()
    mlp_dir = root / 'mlp_data'
    domain_out = mlp_dir / domain
    domain_out.mkdir(parents=True, exist_ok=True)

    if not force and all((domain_out / f'{sp}.npz').exists() for sp in splits):
        print(f'[cached] {domain} ({",".join(splits)})', flush=True)
        return

    ids, texts = load_corpus_from(data_dir, domain)
    valid_id_set = set(ids)
    corpus_sha = C.sha(data_dir / domain / 'documents.jsonl')
    actual_depth = min(depth, len(ids))

    cache_dir = lexical_cache or (root / 'lexical_cache')
    if backend == 'official':
        lexical = OfficialBM25Wrapper(cache_dir, domain, ids, texts, corpus_sha)
    elif backend == 'starter':
        lexical = StarterBM25Wrapper(ids, texts)
    else:
        raise ValueError(f'Unknown backend: {backend}')

    doc_tokens = [C.tokenize(t) for t in texts]
    df = Counter(t for ts in doc_tokens for t in set(ts))
    n_docs = len(ids)
    idf = {t: math.log((n_docs + 1) / (n + 1)) + 1.0 for t, n in df.items()}
    doc_cache = DocPassageCache(doc_tokens, window_size=150, stride=75)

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
        lex_feat_list, bm25_raw_list, cand_idx_list = [], [], []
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
            feats, raw_b = compute_lexical_features_for_row(
                row,
                b1_ranked,
                doc_cache,
                idf,
                lexical,
                {'q': qs, 'h': hs, 'full': fs, 'last': ls},
            )
            t_feat = time.perf_counter() - t2

            lex_feat_list.append(feats)
            bm25_raw_list.append(raw_b)
            cand_idx_list.append([lexical.lookup[d] for d, _ in b1_ranked])
            query_timings.append({
                'domain': domain,
                'topic': row['topic'],
                'b0_seconds': t_b0,
                'b1_seconds': t_b1,
                'lexical_feature_seconds': t_feat,
            })

        lex_features = np.stack(lex_feat_list, axis=0).astype(np.float32)  # (N, K, 39)

        # --- #7 Lightweight Semantic Features (N, K, 5) ---
        sem_started = time.perf_counter()
        if semantic_encoder is not None:
            from mlp.semantic import compute_semantic_features_for_split
            sem_features = compute_semantic_features_for_split(
                encoder=semantic_encoder,
                rows=rows,
                candidates_by_row=cand_idx_list,
                corpus_texts=texts,
                last_turn_fn=extract_last_turn,
                full_query_fn=C.full_query,
            )
        else:
            sem_features = np.zeros((len(rows), actual_depth, 5), dtype=np.float32)
        sem_seconds = time.perf_counter() - sem_started

        all_features = np.concatenate([lex_features, sem_features], axis=-1).astype(np.float32)
        assert all_features.shape[-1] == len(FEATURE_NAMES)

        if actual_depth == 100:
            C.write_run(C.run_path(root, domain, split, 'b0'), b0_run)
            C.write_run(C.run_path(root, domain, split, 'b1'), b1_run)
            C.write_run(C.run_path(root, domain, split, 'b1_last1'), b1_last1_run)

        payload = {
            'features': all_features,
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
            ideal_dcg10 = np.asarray(
                [
                    sum(
                        max(rel, 0) / math.log2(i + 2)
                        for i, rel in enumerate(sorted(truth[r['topic']].values(), reverse=True)[:10])
                    )
                    for r in rows
                ],
                dtype=np.float64,
            )
            payload['ideal_dcg10'] = ideal_dcg10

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
            {
                'backend': backend,
                'semantic_model': semantic_encoder.model_name if semantic_encoder else None,
                'semantic_seconds': sem_seconds,
                'seconds': time.perf_counter() - split_started,
                'queries': query_timings,
            },
        )
        print(
            f'[built] {domain}/{split}: {len(rows)} queries, features={all_features.shape}, '
            f'sem={sem_seconds:.1f}s, total={time.perf_counter() - split_started:.1f}s',
            flush=True,
        )

    print(f'[done] {domain} total {time.perf_counter() - started:.1f}s', flush=True)


def write_schema(root: Path, backend: str, data_dir: Path, domains: list, semantic_model: str = None):
    C.dump(
        root / 'mlp_data/schema.json',
        {
            'schema': 'mlp-features-v2',
            'backend': backend,
            'semantic_model': semantic_model,
            'data_dir': str(data_dir),
            'domains': domains,
            'feature_names': FEATURE_NAMES,
            'feature_groups': FEATURE_GROUPS,
            'turn_level_features': sorted(TURN_LEVEL_FEATURES),
            'score_gap_features': sorted(SCORE_GAP_FEATURES),
        },
    )


def backfill_train_ideal_dcg10(data_dir: Path, root: Path, domains: list):
    """Add exact full-qrels ideal_dcg10 to existing train.npz caches without recomputing features."""
    for domain in domains:
        domain_out = root / 'mlp_data' / domain
        npz_path = domain_out / 'train.npz'
        rows_path = domain_out / 'train.rows.json'
        ids_path = domain_out / 'document_ids.json'
        if not (npz_path.exists() and rows_path.exists() and ids_path.exists()):
            continue
        payload = dict(np.load(npz_path))
        if 'ideal_dcg10' in payload:
            print(f'[idcg-cached] {domain}/train.npz', flush=True)
            continue
        doc_ids = json.loads(ids_path.read_text(encoding='utf-8'))
        rows = json.loads(rows_path.read_text(encoding='utf-8'))
        truth = load_filtered_qrels_from(data_dir, domain, 'train', set(doc_ids))
        assert truth is not None, f'Missing qrels_train.txt for {domain}'
        ideal_dcg10 = np.asarray(
            [
                sum(
                    max(rel, 0) / math.log2(i + 2)
                    for i, rel in enumerate(sorted(truth[r['topic']].values(), reverse=True)[:10])
                )
                for r in rows
            ],
            dtype=np.float64,
        )
        payload['ideal_dcg10'] = ideal_dcg10
        tmp_npz = npz_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp_npz, **payload)
        tmp_npz.replace(npz_path)
        print(f'[idcg-backfilled] {domain}/train.npz ({len(rows)} queries)', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=C.DATA, help='Path to track2_recor directory')
    p.add_argument('--root', type=Path, default=C.REPO / 'runs/mlp-v2', help='Output experiment root')
    p.add_argument('--lexical-cache', type=Path, help='Optional shared lexical_cache dir to reuse BM25 indexes')
    p.add_argument('--domains', nargs='+', default=C.config()['domains'])
    p.add_argument('--splits', nargs='+', choices=['train', 'dev'], default=['train'])
    p.add_argument('--backend', choices=['official', 'starter'], default='official')
    p.add_argument('--semantic-model', default=None, help='Optional lightweight HF bi-encoder (e.g. BAAI/bge-small-en-v1.5)')
    p.add_argument('--semantic-device', default='auto')
    p.add_argument('--semantic-batch-size', type=int, default=128)
    p.add_argument('--depth', type=int, default=100)
    p.add_argument('--force', action='store_true', help='Overwrite existing .npz caches')
    p.add_argument('--backfill-idcg', action='store_true', help='Only backfill exact ideal_dcg10 into existing train.npz caches')
    return p.parse_args()


def main():
    args = parse_args()
    if args.backfill_idcg:
        backfill_train_ideal_dcg10(args.data_dir, args.root, args.domains)
        return
    encoder = None
    if args.semantic_model:
        from mlp.semantic import LightweightSemanticEncoder
        encoder = LightweightSemanticEncoder(
            model_name=args.semantic_model,
            device=args.semantic_device,
            batch_size=args.semantic_batch_size,
        )
    write_schema(args.root, args.backend, args.data_dir, args.domains, args.semantic_model)
    for domain in args.domains:
        prepare_domain(
            data_dir=args.data_dir,
            root=args.root,
            domain=domain,
            splits=args.splits,
            backend=args.backend,
            depth=args.depth,
            force=args.force,
            lexical_cache=args.lexical_cache,
            semantic_encoder=encoder,
        )


if __name__ == '__main__':
    main()
