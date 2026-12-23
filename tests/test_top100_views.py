"""top100_views.py 合成不变量测试（无需 GPU/真实权重）。

覆盖：模型身份校验、签名缓存命中与失效、首轮/单片/相同片段复用 p、
current_chunk 无效索引与缺文档拒绝、截断协议拒绝、回答边界校验失败、
输出字段/形状/原子写、Qwen 自身模板与身份、源数据哈希不一致拒绝、
缺失域/重复键拒绝，以及 QwenScorer 的右填充、左/右填充一致性、batch
一致性、梯度无关和 OOM 减批。
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import joint as common
from methods import joint_lighton as jl
from methods import round3_prompts as r3p
from methods import top100_views as views

LIGHTON_REPO = 'lightonai/LightOn-rerank-PW-4B'
LIGHTON_REV = '8f0e0c2d506734bf61ff67ab3c4553efebddba39'
QWEN_REPO = 'Qwen/Qwen3.5-4B'
QWEN_REV = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'


def word_tokenizer():
    class WordTokenizer:
        def encode(self, text, add_special_tokens=False):
            out = []
            for word in str(text).split():
                if word.startswith('w') and word[1:].isdigit():
                    out.append(int(word[1:]))
                else:
                    out.append(100 + sum(map(ord, word)) % 400)
            return out

        def decode(self, tokens, skip_special_tokens=True):
            return ' '.join(
                f'w{int(t)}' if int(t) < 100 else f't{int(t)}' for t in tokens)

    return WordTokenizer()


def _write_model_dir(root: Path, key: str, repo: str, revision: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / 'weights.bin').write_bytes(b'abc')
    record = {
        'schema': 'round3-model-verified-v1', 'key': key, 'repo': repo,
        'revision': revision, 'license': 'apache-2.0',
        'files': [{'file': 'weights.bin', 'bytes': 3, 'sha256': 'x'}],
    }
    (root / 'verified.json').write_text(json.dumps(record), encoding='utf-8')
    return root


class CharTokenizer:
    """可精确验证回答边界的字符级 fake tokenizer。"""

    def __init__(self, marker: str = 'LIGHTON_CHAT'):
        self.marker = marker
        self.pad_token_id = 0
        self.eos_token_id = 0
        self.pad_token = '<pad>'
        self.eos_token = '<eos>'
        self.padding_side = 'left'
        self.apply_calls = 0
        self.seen_thinking = set()
        self.templates_seen = []

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in str(text)]

    def decode(self, tokens, skip_special_tokens=True):
        return ''.join(chr(int(t)) for t in tokens)

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': self.encode(text, add_special_tokens=add_special_tokens)}

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, enable_thinking=False,
                            **kwargs):
        self.apply_calls += 1
        self.seen_thinking.add(bool(enable_thinking))
        rendered = self.marker + '|assistant(thinking=%s)|' % bool(enable_thinking)
        rendered += '|'.join(f"{m['role']}:{m['content']}" for m in messages)
        rendered += '|END_PROMPT'
        self.templates_seen.append(rendered[:200])
        if tokenize:
            return self.encode(rendered)
        return rendered


class BadBoundaryTokenizer(CharTokenizer):
    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [1] + self.encode(text)}


class FakeScorer:
    def __init__(self, view_id='', template='native', log=None, fail=None):
        self.view_id = view_id
        self.template = template
        self.max_tokens = views.MAX_INPUT_TOKENS
        self.batch_size = 8
        self.oom_events = []
        self.batch_fallback = False
        self.consistency = None
        self.consistency_checked = False
        self.calls = 0
        self.prompts_seen = []
        self.fail = fail
        self.log = log if log is not None else {}

    def consistency_check(self, prompts):
        self.consistency = {
            'checked': len(prompts), 'max_abs_diff': 0.0, 'atol': 0.25,
            'within_tolerance': True, 'same_sign': True, 'grad_free': True,
            'batch': None, 'padding': None,
        }
        self.log['consistency_calls'] = int(self.log.get('consistency_calls', 0)) + 1
        return self.consistency

    def score_prompts(self, prompts):
        if self.fail == 'boundary':
            raise ValueError('答案起点标签 token 边界无法验证')
        if self.fail == 'nan':
            return [float('nan') for _ in prompts], {}
        self.calls += len(prompts)
        self.log['score_calls'] = int(self.log.get('score_calls', 0)) + len(prompts)
        values = []
        for prompt in prompts:
            self.prompts_seen.append(prompt['text'])
            total = sum(ord(ch) for ch in prompt['text'])
            values.append(float((total % 997) - 500) / 37.0)
        return values, {
            'yes_form': 'Yes', 'no_form': 'No',
            'yes_tokens': [ord('Y'), ord('e'), ord('s')],
            'no_tokens': [ord('N'), ord('o')],
            'yes_tokens_n': 3, 'no_tokens_n': 2,
        }

    def peak_gpu_gb(self):
        return 0.0


class Fixture:
    def __init__(self, tmp_path: Path, domain: str = 'biology', split: str = 'train',
                 n_queries: int = 2, pool: int = 36,
                 histories: list[str] | None = None,
                 current_equal: bool = False,
                 excluded_index_docs: set[str] | None = None,
                 long_docs: set[str] | None = None,
                 baseline_chunk_layout: str = 'top30'):
        self.tmp = Path(tmp_path)
        self.domain = domain
        self.split = split
        self.pool = int(pool)
        self.n_queries = int(n_queries)
        self.source_root = self.tmp / 'source'
        self.root = self.tmp / 'run'
        self.data_root = self.tmp / 'data'
        self.lighton_dir = _write_model_dir(
            self.tmp / 'models/lighton-pw-4b', 'lighton-pw-4b',
            LIGHTON_REPO, LIGHTON_REV)
        self.qwen_dir = _write_model_dir(
            self.tmp / 'models/qwen3.5-4b', 'qwen3.5-4b', QWEN_REPO, QWEN_REV)
        self.histories = (list(histories) if histories is not None
                          else ['', 'Q: old question\nA: old answer'])
        if len(self.histories) != n_queries:
            raise ValueError('histories 长度与 n_queries 不一致')
        self.cfg = self._build_cfg()
        self.word_tok = word_tokenizer()
        self.prompt_tok = CharTokenizer('LIGHTON_CHAT')
        self.qwen_tok = CharTokenizer('QWEN_CHAT')
        self._build_docs(excluded_index_docs or set(), long_docs or set())
        self._build_queries_and_candidates()
        self._build_bge_scores(current_equal=current_equal)
        self._build_features()
        self.baseline = self._build_baseline(baseline_chunk_layout)

    def _build_cfg(self):
        return {
            'schema': 'top100-test-v1',
            'seed': 42,
            'domains': [self.domain],
            'data_root': str(self.data_root),
            'candidate': {'pool_size': self.pool},
            'lighton': {
                'key': 'lighton-pw-4b', 'repo': LIGHTON_REPO,
                'revision': LIGHTON_REV, 'dir': str(self.lighton_dir),
                'license': 'apache-2.0', 'precision': 'bfloat16',
                'template': 'native', 'thinking': False,
                'max_input_tokens': views.MAX_INPUT_TOKENS,
                'native_prompt_version': r3p.PROMPT_VERSION,
            },
            'qwen': {
                'key': 'qwen3.5-4b', 'dir': str(self.qwen_dir),
                'repo': QWEN_REPO, 'revision': QWEN_REV,
                'license': 'apache-2.0', 'precision': 'bf16',
                'template': 'native', 'thinking': False,
                'max_input_tokens': views.MAX_INPUT_TOKENS,
            },
        }

    def _build_docs(self, excluded: set[str], long_docs: set[str]):
        self.docs = []
        self.doc_chunks = {}
        self.doc_tokens = {}
        for idx in range(48):
            doc_id = f'doc{idx:02d}'
            count = (idx % 3) + 1
            tokens = [1 + (idx * 7 + k * 3) % 95 for k in range(count + 3)]
            content = ' '.join(f'w{t}' for t in tokens)
            if count == 1:
                spans = [(0, len(tokens))]
            elif count == 2:
                spans = [(0, 3), (2, 5)]
            else:
                spans = [(0, 3), (2, 5), (4, 6)]
            if doc_id in long_docs:
                count = 1
                content = 'z' * 5000
                tokens = [1, 2, 3, 4]
                spans = [(0, 4)]
            self.docs.append({'doc_id': doc_id, 'content': content})
            self.doc_chunks[doc_id] = spans
            self.doc_tokens[doc_id] = tokens
        self.text_by_id = {d['doc_id']: d['content'] for d in self.docs}
        domain_dir = self.data_root / self.domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        include = [d for d in self.docs if d['doc_id'] not in excluded]
        with (domain_dir / 'documents.jsonl').open('w', encoding='utf-8') as handle:
            for doc in include:
                handle.write(json.dumps(doc, ensure_ascii=False) + '\n')
        index_dir = self.source_root / 'indexes' / 'bge' / self.domain
        index_dir.mkdir(parents=True, exist_ok=True)
        ids = [d['doc_id'] for d in include]
        counts, begins, ends, tokens_counts = [], [], [], []
        parents, orders = [], []
        for doc_idx, doc_id in enumerate(ids):
            spans = self.doc_chunks[doc_id]
            counts.append(len(spans))
            tokens_counts.append(len(self.doc_tokens[doc_id]))
            for order, (begin, end) in enumerate(spans):
                begins.append(begin)
                ends.append(end)
                parents.append(doc_idx)
                orders.append(order)
        (index_dir / 'documents.json').write_text(json.dumps({
            'schema': 'joint-bge-index-v1', 'ids': ids,
            'chunk_counts': counts, 'token_counts': tokens_counts,
            'model_repo': 'bge', 'model_revision': 'v1',
        }, ensure_ascii=False), encoding='utf-8')
        np.save(index_dir / 'chunk_begin.npy', np.asarray(begins, dtype=np.int32))
        np.save(index_dir / 'chunk_end.npy', np.asarray(ends, dtype=np.int32))
        np.save(index_dir / 'parents.npy', np.asarray(parents, dtype=np.int32))
        np.save(index_dir / 'orders.npy', np.asarray(orders, dtype=np.int32))
        self.index_ids = ids

    def passage_text(self, doc_id: str, chunk: int) -> str:
        spans = self.doc_chunks[doc_id]
        begin, end = spans[int(chunk)]
        if len(spans) == 1:
            return self.text_by_id[doc_id]
        return self.word_tok.decode(self.doc_tokens[doc_id][begin:end])

    def _build_queries_and_candidates(self):
        self.queries = []
        self.rows = []
        self.doc_rows = []
        all_ids = [d['doc_id'] for d in self.docs]
        shared = self.source_root / 'shared' / self.split / self.domain
        shared.mkdir(parents=True, exist_ok=True)
        for qi in range(self.n_queries):
            query = {
                'split': self.split, 'domain': self.domain,
                'conversation': f'conv{qi}', 'turn': 1,
                'topic': f'conv{qi}_turn_1', 'depth': qi,
                'query': f'query {qi} unique w{qi}',
                'history': self.histories[qi],
            }
            self.queries.append(query)
            offset = (qi * 5) % len(all_ids)
            docs = [all_ids[(offset + j) % len(all_ids)] for j in range(self.pool)]
            self.doc_rows.append(docs)
            for j, doc_id in enumerate(docs):
                count = len(self.doc_chunks[doc_id])
                self.rows.append({
                    'schema': 'joint-candidates-v1', 'split': self.split,
                    'domain': self.domain, 'conversation': query['conversation'],
                    'turn': query['turn'], 'topic': query['topic'],
                    'doc_id': doc_id, 'merged_rank': j + 1,
                    'bge_rank': j + 1, 'bge_score': float(self.pool - j),
                    'bge_best_chunk': 0, 'bge_chunk_count': count,
                    'bge_doc_tokens': len(self.doc_tokens[doc_id]),
                    'rrf_rank': j + 1, 'rrf_score': 1.0 / (60 + j + 1),
                    'supplement_source': 'bge_top100', 'views': {},
                    'text_preview': self.text_by_id[doc_id][:40],
                })
        common.atomic_json(shared / 'queries.json', self.queries)
        common.atomic_jsonl(shared / 'candidates.jsonl', self.rows)
        common.atomic_json(shared / 'candidates.meta.json', {
            'schema': 'joint-candidates-v1', 'split': self.split,
            'domain': self.domain,
            'query_hash': common.query_keys_hash(self.queries),
            'candidate_hash': common.candidate_order_hash(
                [q['topic'] for q in self.queries], self.doc_rows),
            'counts': {'queries': len(self.queries), 'candidates': len(self.rows)},
        })
        self.shared = shared

    def _build_bge_scores(self, current_equal: bool):
        n, pool = self.n_queries, self.pool
        full = np.zeros((n, pool), dtype=np.int32)
        current = np.zeros((n, pool), dtype=np.int32)
        counts = np.zeros((n, pool), dtype=np.int32)
        doc_tokens = np.zeros((n, pool), dtype=np.int32)
        text_sha = np.zeros((n, pool), dtype='<U64')
        for qi in range(n):
            for j, doc_id in enumerate(self.doc_rows[qi]):
                count = len(self.doc_chunks[doc_id])
                counts[qi, j] = count
                doc_tokens[qi, j] = len(self.doc_tokens[doc_id])
                full_chunk = (qi + j) % count
                if current_equal or count == 1 or j % 5 != 0:
                    current_chunk = full_chunk
                else:
                    current_chunk = (full_chunk + 1) % count
                full[qi, j] = full_chunk
                current[qi, j] = current_chunk
                passage = self.passage_text(doc_id, full_chunk)
                text_sha[qi, j] = hashlib.sha256(passage.encode('utf-8')).hexdigest()
        self.bge_full = full
        self.bge_current = current
        self.bge_count = counts
        self.bge_text_sha = text_sha
        self.bge_doc_tokens = doc_tokens
        self._write_scores()

    def _write_scores(self):
        n, pool = self.n_queries, self.pool
        path = self.shared / 'bge_candidate_scores.npz'
        np.savez(
            path, full_score=np.zeros((n, pool), dtype=np.float32),
            current_score=np.zeros((n, pool), dtype=np.float32),
            full_rank=np.ones((n, pool), dtype=np.int32),
            current_rank=np.ones((n, pool), dtype=np.int32),
            full_best_chunk=self.bge_full,
            current_best_chunk=self.bge_current,
            chunk_count=self.bge_count, doc_tokens=self.bge_doc_tokens,
            text_sha=self.bge_text_sha,
            topics=np.asarray([q['topic'] for q in self.queries], dtype=str))
        self._write_bge_meta()

    def _write_bge_meta(self, definition=None):
        npz_path = self.shared / 'bge_candidate_scores.npz'
        meta = {
            'schema': 'joint-bge-candidate-scores-v1',
            'split': self.split, 'domain': self.domain,
            'topics': [q['topic'] for q in self.queries],
            'text_sha_definition': (definition if definition is not None
                                    else views.EXPECTED_TEXT_SHA_DEFINITION),
            'scores_sha256': common.sha256_file(npz_path),
            'columns': ['full_score', 'current_score', 'full_rank', 'current_rank',
                        'full_best_chunk', 'current_best_chunk', 'chunk_count',
                        'doc_tokens', 'text_sha'],
        }
        common.atomic_json(self.shared / 'bge_candidate_scores.meta.json', meta)

    def _build_features(self):
        rng = np.random.default_rng(123)
        raw = rng.normal(0.0, 2.0, size=(self.n_queries, self.pool)).astype(np.float32)
        self.raw_diff = raw
        path = self.shared / 'features_lighton.npz'
        np.savez(path, raw_diff=raw, best_chunk=self.bge_full.astype(np.int32),
                 features=np.zeros((self.n_queries, self.pool, 5), dtype=np.float32),
                 mask=np.ones((self.n_queries, self.pool, 5), dtype=bool))
        self._write_features_meta()

    def _write_features_meta(self):
        fnpz = self.shared / 'features_lighton.npz'
        meta = {
            'schema': 'joint-lighton-features-v1',
            'split': self.split, 'domain': self.domain,
            'model_key': 'lighton-pw-4b', 'model_repo': LIGHTON_REPO,
            'model_revision': LIGHTON_REV,
            'model_sha': common.sha256_file(self.lighton_dir / 'verified.json'),
            'template': 'native', 'thinking': False,
            'prompt_sha': r3p.prompt_sha('native'),
            'prompt_version': r3p.PROMPT_VERSION,
            'max_input_tokens': views.MAX_INPUT_TOKENS,
            'query_hash': common.query_keys_hash(self.queries),
            'candidate_hash': common.candidate_order_hash(
                [q['topic'] for q in self.queries], self.doc_rows),
            'truncated_pairs': 0,
            'truncation_counts': {'history': 0, 'passage': 0, 'query': 0},
            'features_sha256': common.sha256_file(fnpz),
        }
        common.atomic_json(self.shared / 'features_lighton.meta.json', meta)

    def _build_baseline(self, layout='top30'):
        base_index = []
        doc_ids = []
        perm_rows = []
        for qi in range(self.n_queries):
            perm = np.random.default_rng(7 + qi).permutation(self.pool)
            perm_rows.append(perm)
            base_index.append(perm.tolist())
            doc_ids.append([self.doc_rows[qi][int(col)] for col in perm])
        base_index = np.asarray(base_index, dtype=np.int32)
        doc_ids = np.asarray(doc_ids, dtype=str)
        top_cols = base_index[:, :30]
        rows = []
        for qi in range(self.n_queries):
            rows.append(list(top_cols[qi]))
        top_idx = np.asarray(rows, dtype=np.int64)
        full_top = self.bge_full[np.arange(self.n_queries)[:, None], top_idx]
        current_top = self.bge_current[np.arange(self.n_queries)[:, None], top_idx]
        count_top = self.bge_count[np.arange(self.n_queries)[:, None], top_idx]
        sha_top = self.bge_text_sha[np.arange(self.n_queries)[:, None], top_idx]
        baseline = {
            'topics': [q['topic'] for q in self.queries],
            'query_rows': copy.deepcopy(self.queries),
            'base_index': base_index,
            'doc_ids': doc_ids,
            'docs150': copy.deepcopy(self.doc_rows),
        }
        if layout == 'top30':
            baseline.update({
                'full_best_chunk': full_top, 'current_best_chunk': current_top,
                'bge_text_sha': sha_top, 'bge_chunk_count': count_top,
            })
        elif layout == 'wide':
            baseline.update({
                'full_best_chunk': self.bge_full.copy(),
                'current_best_chunk': self.bge_current.copy(),
                'bge_text_sha': self.bge_text_sha.copy(),
                'bge_chunk_count': self.bge_count.copy(),
            })
        elif layout == 'none':
            pass
        else:
            raise ValueError(layout)
        self.perm_rows = perm_rows
        return baseline

    def resolver_factory(self):
        def factory(reader, corpus_ids, corpus_texts):
            return jl.ChunkTextResolver(
                reader, corpus_ids, corpus_texts,
                tokenizer_getter=lambda: word_tokenizer())
        return factory

    def scorer_factory(self, log=None, fail=None):
        captured = log if log is not None else {}

        def factory(view_id, cfg, device, batch_size, max_input_tokens, template,
                    model_info):
            captured['scorer_loads'] = int(captured.get('scorer_loads', 0)) + 1
            captured['view_id'] = view_id
            captured['template'] = template
            return FakeScorer(view_id, template, captured, fail=fail)
        return factory, captured

    def run(self, view_id, baseline=None, scorer_factory=None,
            prompt_tokenizer_factory=None, **kwargs):
        tok = self.qwen_tok if view_id == 'qwen_check' else self.prompt_tok
        log = {}
        if scorer_factory is None:
            scorer_factory, log = self.scorer_factory()
        if prompt_tokenizer_factory is None:
            prompt_tokenizer_factory = lambda *a: tok
        result = views.score_domain(
            self.source_root, self.root, self.cfg, self.split, self.domain,
            view_id, baseline if baseline is not None else self.baseline,
            device='cpu',
            scorer_factory=scorer_factory,
            prompt_tokenizer_factory=prompt_tokenizer_factory,
            resolver_factory=self.resolver_factory(),
            **kwargs)
        result = dict(result)
        result['log'] = log
        return result

    def load_output(self, view_id):
        npz_path, meta_path = views._view_paths(
            self.root, self.split, view_id, self.domain)
        meta = common.read_json(meta_path)
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        return npz_path, meta_path, arrays, meta


# --------------------------------------------------------------------------- tests

def test_view_ids_and_model_identities(tmp_path):
    fx = Fixture(tmp_path)
    assert views.VIEW_IDS == ('query_only', 'current_chunk', 'author_prompt',
                              'qwen_check')
    for view_id in ('query_only', 'current_chunk', 'author_prompt'):
        info = views.model_identity_for(view_id, fx.cfg)
        expected_template = 'author' if view_id == 'author_prompt' else 'native'
        assert info['template'] == expected_template
        assert info['prompt_sha'] == r3p.prompt_sha(expected_template)
        assert info['thinking'] is False
        assert info['repo'] == LIGHTON_REPO
    qinfo = views.model_identity_for('qwen_check', fx.cfg)
    assert qinfo['repo'] == QWEN_REPO
    assert qinfo['revision'] == QWEN_REV
    assert qinfo['template'] == 'native'
    assert qinfo['model_sha'] == common.sha256_file(fx.qwen_dir / 'verified.json')
    assert qinfo['model_sha'] != views.model_identity_for('query_only', fx.cfg)['model_sha']
    # verified.json 不一致必须拒绝
    record = json.loads((fx.qwen_dir / 'verified.json').read_text())
    bad = dict(record, repo='Qwen/other')
    (fx.qwen_dir / 'verified.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        views.model_identity_for('qwen_check', fx.cfg)
    bad = dict(record, revision='deadbeef')
    (fx.qwen_dir / 'verified.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        views.model_identity_for('qwen_check', fx.cfg)
    (fx.qwen_dir / 'verified.json').unlink()
    with pytest.raises(FileNotFoundError):
        views.model_identity_for('qwen_check', fx.cfg)


def test_author_prompt_outputs_fields_shapes_and_atomic_write(tmp_path):
    fx = Fixture(tmp_path, n_queries=2)
    result = fx.run('author_prompt')
    assert result['status'] == 'written'
    assert result['counts']['pairs'] == 60
    assert result['counts']['cache_hits'] == 0
    assert result['counts']['computed'] == 60
    npz_path, meta_path, arrays, meta = fx.load_output('author_prompt')
    assert set(arrays) >= {'topics', 'doc_ids', 'base_index', 'raw_score',
                           'chunk_index', 'text_sha', 'signatures'}
    n = 2
    assert arrays['topics'].shape == (n,)
    for name in ('doc_ids', 'base_index', 'raw_score', 'chunk_index', 'text_sha',
                 'signatures', 'prompt_tokens', 'untruncated_tokens', 'trunc_flags'):
        assert arrays[name].shape == (n, 30), name
    assert arrays['raw_score'].dtype == np.float32
    assert arrays['base_index'].dtype == np.int32
    assert arrays['chunk_index'].dtype == np.int32
    assert arrays['signatures'].dtype.kind == 'U'
    assert arrays['text_sha'].dtype.kind == 'U'
    assert arrays['topics'].dtype.kind == 'U'
    assert np.isfinite(arrays['raw_score']).all()
    assert arrays['trunc_flags'].sum() == 0
    assert all(len(str(arrays['text_sha'][i, j])) == 64
               for i in range(n) for j in range(30))
    assert meta['schema'] == views.SCHEMA_META
    assert meta['view_id'] == 'author_prompt'
    assert meta['split'] == 'train' and meta['domain'] == 'biology'
    for field in ('model', 'model_repo', 'model_revision', 'model_sha',
                  'template', 'prompt_sha', 'max_input_tokens', 'baseline_hash',
                  'config_sha', 'code_sha', 'counts', 'seconds', 'gpu_snapshot',
                  'device', 'peak_memory', 'consistency', 'file_sha256',
                  'signature_hash'):
        assert field in meta, field
    assert meta['template'] == 'author'
    assert meta['prompt_sha'] == r3p.prompt_sha('author')
    assert meta['thinking'] is False
    assert meta['max_input_tokens'] == 4096
    assert meta['counts']['pairs'] == 60
    assert meta['counts']['truncated'] == 0
    assert meta['peak_gpu_gb'] == meta['peak_memory']
    assert meta['stats']['pairs'] == 60
    assert 'seconds' in meta['counts']
    assert meta['counts']['prompt_tokens'] == int(arrays['prompt_tokens'].sum())
    assert meta['file_sha256'] == common.sha256_file(npz_path)
    assert meta['signature_hash'] == views._signature_hash(
        list(arrays['topics']), arrays['signatures'])
    assert meta['label_info']['boundary_exact'] is True
    assert meta['consistency']['within_tolerance'] is True
    assert result['log']['score_calls'] == 60
    assert meta['history_mode'] == 'given'
    assert meta['chunk_source'] == 'full'
    assert meta['passage_source'] == 'full'
    # 原子写后不残留临时文件
    leftovers = [p for p in npz_path.parent.iterdir() if p.name.startswith('.')]
    assert leftovers == []
    # 签名与公共签名函数一致
    info = views.model_identity_for('author_prompt', fx.cfg)
    row = fx.queries[1]
    col = int(fx.baseline['base_index'][1, 0])
    doc_id = str(fx.baseline['doc_ids'][1, 0])
    expected_sig = views.view_pair_signature(
        info, 'author', r3p.prompt_sha('author'), 4096, row, doc_id,
        int(fx.bge_full[1, col]),
        hashlib.sha256(fx.passage_text(doc_id, int(fx.bge_full[1, col]))
                       .encode('utf-8')).hexdigest())
    assert str(arrays['signatures'][1, 0]) == expected_sig


def test_author_prompt_uses_author_messages(tmp_path):
    fx = Fixture(tmp_path, n_queries=2)
    seen = {}

    def scorer_factory(view_id, cfg, device, batch_size, max_input_tokens,
                       template, model_info):
        class Recorder(FakeScorer):
            def score_prompts(self, prompts):
                seen['texts'] = [p['text'] for p in prompts]
                return super().score_prompts(prompts)
        return Recorder(view_id, template, {})
    fx.run('author_prompt', scorer_factory=scorer_factory)
    texts = seen['texts']
    assert texts
    assert all(r3p.AUTHOR_SYSTEM in text for text in texts)
    assert all('LIGHTON_CHAT|assistant(thinking=False)|' in text for text in texts)
    assert not any(r3p.TASK in text.split('user:')[0]
                   for text in texts if 'user:' in text)


def test_query_only_empty_history_reuses_p_without_scorer(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, histories=['', ''])
    result = fx.run('query_only', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('全部复用 p 时不应加载 scorer')))
    assert result['status'] == 'written'
    assert result['counts']['computed'] == 0
    assert result['counts']['cache_hits'] == 60
    assert result['counts']['cache_sources']['p'] == 60
    npz_path, meta_path, arrays, meta = fx.load_output('query_only')
    assert meta['scorer_used'] is False
    assert meta['consistency']['checked'] == 0
    expected = fx.raw_diff[np.arange(2)[:, None], fx.baseline['base_index'][:, :30]]
    np.testing.assert_allclose(arrays['raw_score'], expected.astype(np.float32),
                               atol=1e-6)
    # resume 命中时连 prompt tokenizer/scorer 都不应加载
    result2 = fx.run(
        'query_only', resume=True,
        prompt_tokenizer_factory=lambda *a: (_ for _ in ()).throw(
            AssertionError('resume 不应加载 tokenizer')),
        scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('resume 不应加载 scorer')))
    assert result2['status'] == 'resumed'
    assert result2['counts']['computed'] == 0


def test_query_only_given_history_scores_and_resume_invalidates(tmp_path):
    fx = Fixture(tmp_path, n_queries=2,
                 histories=['', 'Q: old question\nA: old answer'])
    result = fx.run('query_only', scorer_factory=fx.scorer_factory()[0])
    # 第 1 轮历史为空 -> 30 对复用 p；第 2 轮给定历史 -> 30 对重算
    assert result['counts']['cache_sources']['p'] == 30
    assert result['counts']['computed'] == 30
    assert result['counts']['pairs'] == 60
    npz_path, meta_path, arrays, meta = fx.load_output('query_only')
    np.testing.assert_allclose(
        arrays['raw_score'][0],
        fx.raw_diff[0, fx.baseline['base_index'][0, :30]].astype(np.float32),
        atol=1e-6)
    # resume 命中
    result2 = fx.run('query_only', resume=True,
                     scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
                         AssertionError('resume 不应加载 scorer')))
    assert result2['status'] == 'resumed'
    # 破坏文件哈希后必须失效重算
    files = {"topics": arrays['topics'], "doc_ids": arrays['doc_ids'],
             "base_index": arrays['base_index'],
             "raw_score": arrays['raw_score'] + 1.0,
             "chunk_index": arrays['chunk_index'],
             "text_sha": arrays['text_sha'], "signatures": arrays['signatures'],
             "prompt_tokens": arrays['prompt_tokens'],
             "untruncated_tokens": arrays['untruncated_tokens'],
             "trunc_flags": arrays['trunc_flags']}
    np.savez(npz_path, **files)
    result3 = fx.run('query_only', resume=True)
    assert result3['status'] == 'written'
    assert result3['resume_invalidated_reason'] == 'file_sha_mismatch'
    _, _, arrays3, meta3 = fx.load_output('query_only')
    assert meta3['file_sha256'] == common.sha256_file(npz_path)
    assert meta3['counts']['pairs'] == 60
    # 删除 meta 只留 npz 也必须重算
    meta_path.unlink()
    result4 = fx.run('query_only', resume=True)
    assert result4['status'] == 'written'
    assert result4['resume_invalidated_reason'] == 'incomplete_files'


def test_current_chunk_all_same_reuses_p_whole_turn(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, current_equal=True,
                 histories=['', 'Q: old\nA: ans'])
    result = fx.run('current_chunk', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('全部片段与原片段相同应复用 p，不加载 scorer')))
    assert result['counts']['computed'] == 0
    assert result['counts']['cache_hits'] == 60
    assert result['counts']['cache_sources']['p'] == 60
    _, _, arrays, meta = fx.load_output('current_chunk')
    assert meta['chunk_source'] == 'current'
    assert meta['scorer_used'] is False
    expected_chunks = fx.bge_full[
        np.arange(2)[:, None], fx.baseline['base_index'][:, :30]]
    np.testing.assert_array_equal(arrays['chunk_index'], expected_chunks)
    np.testing.assert_allclose(
        arrays['raw_score'],
        fx.raw_diff[np.arange(2)[:, None], fx.baseline['base_index'][:, :30]],
        atol=1e-6)


def test_current_chunk_partial_recompute_and_chunk_index(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, current_equal=False,
                 histories=['', 'Q: old\nA: ans'])
    result = fx.run('current_chunk')
    top_idx = fx.baseline['base_index'][:, :30]
    full_top = fx.bge_full[np.arange(2)[:, None], top_idx]
    current_top = fx.bge_current[np.arange(2)[:, None], top_idx]
    different = int((full_top != current_top).sum())
    assert different > 0
    assert result['counts']['computed'] == different
    assert result['counts']['cache_hits'] == 60 - different
    _, _, arrays, meta = fx.load_output('current_chunk')
    np.testing.assert_array_equal(arrays['chunk_index'], current_top.astype(np.int32))
    same_mask = full_top == current_top
    expected = fx.raw_diff[np.arange(2)[:, None], top_idx]
    np.testing.assert_allclose(arrays['raw_score'][same_mask],
                               expected.astype(np.float32)[same_mask], atol=1e-6)
    assert meta['counts']['computed'] == different


def test_current_chunk_invalid_index_and_missing_doc_rejected(tmp_path):
    fx = Fixture(tmp_path, n_queries=2)
    col = int(fx.baseline['base_index'][0, 0])
    bad_current = fx.bge_current.copy()
    bad_current[0, col] = fx.bge_count[0, col] + 1
    path = fx.shared / 'bge_candidate_scores.npz'
    np.savez(path, full_score=np.zeros((2, fx.pool), dtype=np.float32),
             current_score=np.zeros((2, fx.pool), dtype=np.float32),
             full_rank=np.ones((2, fx.pool), dtype=np.int32),
             current_rank=np.ones((2, fx.pool), dtype=np.int32),
             full_best_chunk=fx.bge_full, current_best_chunk=bad_current,
             chunk_count=fx.bge_count,
             doc_tokens=np.zeros((2, fx.pool), dtype=np.int32),
             text_sha=fx.bge_text_sha,
             topics=np.asarray([q['topic'] for q in fx.queries], dtype=str))
    fx._write_bge_meta()
    with pytest.raises(jl.MissingBestChunkError):
        fx.run('current_chunk', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('非法索引应在模型调用前拒绝')))
    npz_path, meta_path = views._view_paths(
        fx.root, fx.split, 'current_chunk', fx.domain)
    assert not npz_path.exists() and not meta_path.exists()

    # 缺文档（索引与语料均不含该文档，但基线前 30 引用它）
    probe = Fixture(tmp_path / 'probe', n_queries=2)
    target = str(probe.baseline['doc_ids'][0, 0])
    fx2 = Fixture(tmp_path / 'missing_doc', n_queries=2,
                  excluded_index_docs={target})
    assert str(fx2.baseline['doc_ids'][0, 0]) == target
    with pytest.raises(jl.MissingBestChunkError):
        fx2.run('current_chunk', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('缺文档应在模型调用前拒绝')))


@pytest.mark.parametrize('kind', ['history', 'passage', 'query'])
def test_truncation_protocol_rejected(tmp_path, kind):
    long_text = 'x' * 5000
    if kind == 'history':
        fx = Fixture(tmp_path, n_queries=2,
                     histories=['', long_text], current_equal=True)
        view_id = 'current_chunk'
    elif kind == 'passage':
        fx = Fixture(tmp_path, n_queries=2, histories=['', ''],
                     long_docs={f'doc{i:02d}' for i in range(48)})
        view_id = 'query_only'
    else:
        fx = Fixture(tmp_path, n_queries=2, histories=['', ''])
        fx.queries[0]['query'] = long_text
        common.atomic_json(fx.shared / 'queries.json', fx.queries)
        fx.baseline['query_rows'] = copy.deepcopy(fx.queries)
        view_id = 'query_only'
    with pytest.raises(views.TruncationProtocolError):
        fx.run(view_id, scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('截断应在模型调用前拒绝')))
    npz_path, meta_path = views._view_paths(fx.root, fx.split, view_id, fx.domain)
    assert not npz_path.exists() and not meta_path.exists()


def test_boundary_and_nan_fail_without_outputs(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, histories=['', ''])
    with pytest.raises(ValueError):
        fx.run('query_only', prompt_tokenizer_factory=lambda *a: BadBoundaryTokenizer(),
               scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
                   AssertionError('边界失败不应调用 scorer')))
    npz_path, meta_path = views._view_paths(
        fx.root, fx.split, 'query_only', fx.domain)
    assert not npz_path.exists() and not meta_path.exists()
    # history 非空以强制进入 scorer，然后返回 NaN
    fx2 = Fixture(tmp_path / 'nan', n_queries=2,
                  histories=['h0', 'h1'])
    factory, _ = fx2.scorer_factory(fail='nan')
    with pytest.raises(RuntimeError):
        fx2.run('author_prompt', scorer_factory=factory)
    npz_path, meta_path = views._view_paths(
        fx2.root, fx2.split, 'author_prompt', fx2.domain)
    assert not npz_path.exists() and not meta_path.exists()
    factory, _ = fx2.scorer_factory(fail='boundary')
    with pytest.raises(ValueError):
        fx2.run('author_prompt', scorer_factory=factory)


def test_qwen_check_uses_own_template_and_identity(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, histories=['', 'Q: old\nA: ans'])
    seen = {}

    def qwen_factory(view_id, cfg, device, batch_size, max_input_tokens,
                     template, model_info):
        seen['view_id'] = view_id
        seen['template'] = template
        return FakeScorer(view_id, template, seen)
    result = fx.run('qwen_check', scorer_factory=qwen_factory,
                    prompt_tokenizer_factory=lambda *a: fx.qwen_tok)
    assert result['counts']['computed'] == 60
    assert result['counts']['cache_hits'] == 0
    assert seen['view_id'] == 'qwen_check'
    assert seen['template'] == 'native'
    _, _, arrays, meta = fx.load_output('qwen_check')
    assert meta['model_repo'] == QWEN_REPO
    assert meta['model_revision'] == QWEN_REV
    assert meta['model_sha'] == common.sha256_file(fx.qwen_dir / 'verified.json')
    assert meta['template'] == 'native'
    assert meta['prompt_sha'] == r3p.prompt_sha('native')
    assert meta['history_mode'] == 'given'
    qinfo = views.model_identity_for('qwen_check', fx.cfg)
    row = fx.queries[1]
    col = int(fx.baseline['base_index'][1, 0])
    doc_id = str(fx.baseline['doc_ids'][1, 0])
    expected = views.view_pair_signature(
        qinfo, 'native', r3p.prompt_sha('native'), 4096, row, doc_id,
        int(fx.bge_full[1, col]),
        hashlib.sha256(fx.passage_text(doc_id, int(fx.bge_full[1, col]))
                       .encode('utf-8')).hexdigest(),
        history=row['history'])
    assert str(arrays['signatures'][1, 0]) == expected
    # Qwen 使用自己的 chat template，而不是 LightOn 标记
    assert fx.qwen_tok.apply_calls > 0
    assert 'QWEN_CHAT|assistant(thinking=False)|' in fx.qwen_tok.templates_seen[0]
    assert fx.prompt_tok.apply_calls == 0
    assert False in fx.qwen_tok.seen_thinking


def test_duplicate_keys_bad_hashes_missing_domain_rejected(tmp_path):
    fx = Fixture(tmp_path, n_queries=2)
    # 缺域
    with pytest.raises(FileNotFoundError):
        views.score_domain(fx.source_root, fx.root, fx.cfg, 'train', 'no_such_domain',
                           'query_only', fx.baseline,
                           scorer_factory=fx.scorer_factory()[0],
                           prompt_tokenizer_factory=lambda *a: fx.prompt_tok,
                           resolver_factory=fx.resolver_factory())
    # 重复 topic
    bad = copy.deepcopy(fx.baseline)
    bad['topics'] = [bad['topics'][0], bad['topics'][0]]
    with pytest.raises(ValueError):
        fx.run('query_only', baseline=bad)
    # 重复 base_index/doc_id
    bad = copy.deepcopy(fx.baseline)
    bad['base_index'][0, 1] = bad['base_index'][0, 0]
    bad['doc_ids'][0, 1] = bad['doc_ids'][0, 0]
    with pytest.raises(ValueError):
        fx.run('query_only', baseline=bad)
    # 基线 bge_text_sha 不一致
    bad = copy.deepcopy(fx.baseline)
    bad['bge_text_sha'][0, 0] = '0' * 64
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only', baseline=bad)
    # 基线 current_best_chunk 与源不一致
    bad = copy.deepcopy(fx.baseline)
    bad['current_best_chunk'][0, 0] = (int(bad['current_best_chunk'][0, 0]) + 1) % 3
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only', baseline=bad)
    # candidates meta 哈希不一致
    meta_path = fx.shared / 'candidates.meta.json'
    meta = common.read_json(meta_path)
    meta['candidate_hash'] = '0' * 64
    common.atomic_json(meta_path, meta)
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only')
    # 恢复候选 meta，然后特征 best_chunk 不一致
    fx._build_queries_and_candidates()
    fpath = fx.shared / 'features_lighton.npz'
    with np.load(fpath, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays['best_chunk'] = arrays['best_chunk'].copy()
    arrays['best_chunk'][0, 0] = (arrays['best_chunk'][0, 0] + 1) % 3
    np.savez(fpath, **arrays)
    fx._write_features_meta()
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only')
    # 恢复特征，修改 text_sha_definition
    fx._build_features()
    fx._write_bge_meta(definition='different definition')
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only')
    # 恢复定义，篡改 scores 文件不更新 meta sha
    fx._write_bge_meta()
    bpath = fx.shared / 'bge_candidate_scores.npz'
    with np.load(bpath, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays['full_best_chunk'] = arrays['full_best_chunk'].copy()
    arrays['full_best_chunk'][0, 0] = (arrays['full_best_chunk'][0, 0] + 1) % 3
    np.savez(bpath, **arrays)
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only')
    # 恢复后破坏源 text_sha（同步 meta 与 baseline），解析文本哈希必须拒绝
    fx._build_bge_scores(current_equal=False)
    fx._build_features()
    col = int(fx.baseline['base_index'][0, 0])
    fx.bge_text_sha[0, col] = 'f' * 64
    fx._write_scores()
    fx.baseline['bge_text_sha'][0, 0] = 'f' * 64
    with pytest.raises(jl.CacheProtocolError):
        fx.run('query_only')


def test_wide_baseline_chunk_layout_supported(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, baseline_chunk_layout='wide',
                 histories=['', 'Q: old\nA: ans'])
    result = fx.run('author_prompt')
    assert result['status'] == 'written'
    assert result['counts']['computed'] == 60


def test_doc_ids_aligned_baseline_chunk_layout(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, baseline_chunk_layout='none')
    width = 32
    base_index = fx.baseline['base_index'][:, :width]
    doc_ids = fx.baseline['doc_ids'][:, :width]
    idx = np.arange(2)[:, None]
    baseline = copy.deepcopy(fx.baseline)
    baseline['base_index'] = base_index
    baseline['doc_ids'] = doc_ids
    baseline['full_best_chunk'] = fx.bge_full[idx, base_index]
    baseline['current_best_chunk'] = fx.bge_current[idx, base_index]
    baseline['bge_text_sha'] = fx.bge_text_sha[idx, base_index]
    baseline['bge_chunk_count'] = fx.bge_count[idx, base_index]
    result = fx.run('author_prompt', baseline=baseline)
    assert result['status'] == 'written'
    assert result['counts']['computed'] == 60


def test_resume_invalidates_when_baseline_changes_or_config_changes(tmp_path):
    fx = Fixture(tmp_path, n_queries=2, histories=['', 'Q: old\nA: ans'])
    first = fx.run('author_prompt')
    assert first['status'] == 'written'
    # 交换前两列（同时更新顶层 chunk 数组），基线哈希与 topic-doc 集合变化
    baseline2 = copy.deepcopy(fx.baseline)
    for key in ('base_index', 'doc_ids', 'full_best_chunk', 'current_best_chunk',
                'bge_text_sha', 'bge_chunk_count'):
        arr = baseline2[key]
        baseline2[key][:, [0, 1]] = arr[:, [1, 0]]
    second = fx.run('author_prompt', baseline=baseline2, resume=True)
    assert second['status'] == 'written'
    assert 'baseline_hash' in second['resume_invalidated_reason']
    _, _, arrays2, _ = fx.load_output('author_prompt')
    np.testing.assert_array_equal(
        arrays2['doc_ids'][:, 0], baseline2['doc_ids'][:, 0])
    # 配置变化导致 config_sha 不一致同样失效
    cfg2 = copy.deepcopy(fx.cfg)
    cfg2['seed'] = 7
    npz_path, meta_path = views._view_paths(
        fx.root, fx.split, 'author_prompt', fx.domain)
    tok = fx.prompt_tok
    log = {}
    factory, log = fx.scorer_factory()
    third = views.score_domain(
        fx.source_root, fx.root, cfg2, fx.split, fx.domain, 'author_prompt',
        baseline2, device='cpu', resume=True, scorer_factory=factory,
        prompt_tokenizer_factory=lambda *a: tok,
        resolver_factory=fx.resolver_factory())
    assert third['status'] == 'written'
    assert third['resume_invalidated_reason'].startswith('meta_mismatch:config_sha')


def test_sibling_view_signature_cache_and_custom_factory_style(tmp_path):
    # query_only 首轮空历史全部复用 p；再跑 current_chunk（同空历史同片段）
    # 也命中 p，且可使用 joint_lighton 风格的 4 参数 scorer_factory。
    fx = Fixture(tmp_path, n_queries=2, histories=['', ''], current_equal=True)
    fx.run('query_only', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('no scorer needed')))
    calls = []

    def joint_style_factory(cfg, batch_size, max_input_tokens, template):
        calls.append((batch_size, max_input_tokens, template))
        return FakeScorer('current_chunk', template, {})
    result = views.score_domain(
        fx.source_root, fx.root, fx.cfg, fx.split, fx.domain, 'current_chunk',
        fx.baseline, device='cpu', scorer_factory=joint_style_factory,
        prompt_tokenizer_factory=lambda *a: fx.prompt_tok,
        resolver_factory=fx.resolver_factory())
    assert result['counts']['computed'] == 0
    assert result['counts']['cache_hits'] == 60
    assert calls == []


def test_score_domains_mapping_and_cli_resume(tmp_path, monkeypatch):
    fx = Fixture(tmp_path, n_queries=2, histories=['', ''])
    fx.run('query_only', scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('no scorer needed')))
    results = views.score_domains(
        fx.source_root, fx.root, fx.cfg, fx.split, 'query_only',
        {fx.domain: fx.baseline}, domains=[fx.domain], resume=True,
        scorer_factory=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('resume should skip')),
        prompt_tokenizer_factory=lambda *a: (_ for _ in ()).throw(
            AssertionError('resume should skip')),
        resolver_factory=fx.resolver_factory())
    assert results[0]['status'] == 'resumed'

    # CLI：注入 common.top100，resume 命中时不需要 tokenizer/transformers
    import types
    fake_top100 = types.ModuleType('common.top100')

    def load_queries_source(source_root, cfg, split, domain):
        return [row for row in common.read_json(
            fx.shared / 'queries.json')]

    def load_baseline(source_root, cfg, split, domain, queries=None):
        return copy.deepcopy(fx.baseline)
    fake_top100.load_queries_source = load_queries_source
    fake_top100.load_baseline = load_baseline
    monkeypatch.setitem(sys.modules, 'common.top100', fake_top100)
    cfg_path = tmp_path / 'cfg.json'
    cfg_path.write_text(json.dumps(fx.cfg, ensure_ascii=False), encoding='utf-8')
    # 已用 API 写出的 config_sha 是 fingerprint(cfg)；CLI 传 config_path 会不同，
    # 因此先用同一 config_sha 口径重新写一次再验证 CLI resume。
    npz_path, meta_path = views._view_paths(
        fx.root, fx.split, 'query_only', fx.domain)
    meta = common.read_json(meta_path)
    meta['config_sha'] = common.sha256_file(cfg_path)
    common.atomic_json(meta_path, meta)
    rc = views.main([
        '--config', str(cfg_path), '--source-root', str(fx.source_root),
        '--root', str(fx.root), '--split', fx.split, '--view', 'query_only',
        '--domain', fx.domain, '--resume'])
    assert rc == 0
    assert common.read_json(meta_path)['config_sha'] == common.sha256_file(cfg_path)


# --------------------------------------------------------------- QwenScorer tests

class FakeTensor:
    def __init__(self, data, torch=None):
        self.data = np.asarray(data)
        self.torch = torch

    @property
    def shape(self):
        return self.data.shape

    @property
    def device(self):
        return 'cpu'

    def to(self, device):
        return self

    def cpu(self):
        return self

    def float(self):
        return FakeTensor(self.data.astype(np.float64), self.torch)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(item.data if isinstance(item, FakeTensor) else item
                        for item in key)
        return FakeTensor(self.data[key], self.torch)

    def __iter__(self):
        for row in self.data:
            yield FakeTensor(row, self.torch)

    def __len__(self):
        return len(self.data)

    def __sub__(self, other):
        value = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(self.data - value, self.torch)

    def sum(self, dim=None):
        data = self.data.sum(axis=dim) if dim is not None else self.data.sum()
        return FakeTensor(data, self.torch)

    def cumsum(self, dim):
        return FakeTensor(np.cumsum(self.data, axis=dim), self.torch)

    def clamp_min(self, value):
        return FakeTensor(np.clip(self.data, value, None), self.torch)

    def __eq__(self, other):
        return FakeTensor(self.data == other, self.torch)

    def masked_fill(self, mask, value):
        result = self.data.copy()
        result[mask.data.astype(bool)] = value
        return FakeTensor(result, self.torch)

    def __float__(self):
        return float(self.data)

    def __int__(self):
        return int(self.data)

    def tolist(self):
        return self.data.tolist()


class FakeCuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def max_memory_allocated():
        return 0.0

    @staticmethod
    def empty_cache():
        return None

    @staticmethod
    def reset_peak_memory_stats():
        return None


class FakeTorch:
    cuda = FakeCuda()
    float32 = 'float32'
    float64 = 'float64'
    bfloat16 = 'bfloat16'
    long = 'long'

    @staticmethod
    def tensor(data, device=None, dtype=None):
        if dtype == 'long':
            return FakeTensor(np.asarray(data, dtype=np.int64))
        return FakeTensor(np.asarray(data, dtype=np.float64))

    @staticmethod
    def arange(size, device=None):
        return FakeTensor(np.arange(size))

    @staticmethod
    def log_softmax(value, dim=-1):
        data = value.data.astype(np.float64)
        shifted = data - data.max(axis=dim, keepdims=True)
        exp = np.exp(shifted)
        return FakeTensor(np.log(exp / exp.sum(axis=dim, keepdims=True)))

    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()


class PadTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.padding_side = 'left'
        self.pad_sides = []
        self.batches = []

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(ch) for ch in str(text)]}

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in str(text)]

    def pad(self, batch, padding=True, return_tensors='pt'):
        self.pad_sides.append(self.padding_side)
        rows = batch['input_ids']
        width = max(len(row) for row in rows)
        ids = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for index, row in enumerate(rows):
            if self.padding_side == 'left':
                ids[index, width - len(row):] = row
                mask[index, width - len(row):] = 1
            else:
                ids[index, :len(row)] = row
                mask[index, :len(row)] = 1
        batch_value = (ids.copy(), mask.copy())
        self.batches.append(batch_value)
        return {'input_ids': FakeTensor(ids), 'attention_mask': FakeTensor(mask)}


class FakeModel:
    def __init__(self, vocab=256, dtype='bfloat16', oom_above_batch=None):
        self.vocab = vocab
        self.dtype = dtype
        self.oom_above_batch = oom_above_batch
        self.device = 'cpu'
        self.requires_grad = True
        self.calls = 0

    def parameters(self):
        yield self

    def requires_grad_(self, value):
        self.requires_grad = bool(value)
        return self

    def __call__(self, input_ids=None, attention_mask=None, position_ids=None):
        self.calls += 1
        ids = input_ids.data
        mask = attention_mask.data
        batch, width = ids.shape
        if self.oom_above_batch is not None and batch > self.oom_above_batch:
            raise RuntimeError('CUDA out of memory (fake)')
        logits = np.zeros((batch, width, self.vocab), dtype=np.float64)
        for row in range(batch):
            for position in np.where(mask[row] == 1)[0]:
                target = (int(ids[row, position]) + 1) % self.vocab
                logits[row, position, target] = 5.0
        return SimpleNamespace(logits=FakeTensor(logits))


def test_qwen_scorer_padding_batch_self_and_oom(tmp_path):
    tok = PadTokenizer()
    model = FakeModel()
    scorer = views.QwenScorer(FakeTorch(), tok, model, batch_size=2,
                              max_input_tokens=4096, template='native')
    assert scorer.model_requires_grad is False
    assert model.requires_grad is False
    with pytest.raises(ValueError):
        views.QwenScorer(FakeTorch(), tok, model, batch_size=2, template='author')
    prompts = [
        {'text': 'ABC', 'input_ids': [65, 66, 67]},
        {'text': 'ABCDEF', 'input_ids': [65, 66, 67, 68, 69, 70]},
    ]
    result = scorer.consistency_check(prompts)
    assert result['within_tolerance'] is True
    assert result['same_sign'] is True
    assert result['grad_free'] is True
    assert result['batch']['within_tolerance'] is True
    assert result['padding']['within_tolerance'] is True
    assert result['padding']['scoring_padding'] == 'right'
    assert {'right', 'left'} <= set(tok.pad_sides)
    # 单 token 路径右/左 padding 一致
    right = scorer._single_token_scores_side(prompts, 68, 69, 'right')
    left = scorer._single_token_scores_side(prompts, 68, 69, 'left')
    assert right == pytest.approx(left, abs=1e-12)
    # OOM 自动减批并记录
    tok2 = PadTokenizer()
    model2 = FakeModel(oom_above_batch=1)
    scorer2 = views.QwenScorer(FakeTorch(), tok2, model2, batch_size=2,
                               max_input_tokens=4096, template='native')
    values, info = scorer2.score_prompts(prompts)
    assert len(values) == 2 and all(np.isfinite(values))
    assert scorer2.oom_events
    assert scorer2.batch_size == 1
    assert info['yes_tokens_n'] >= 1
