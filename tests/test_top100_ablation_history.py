"""H 组历史变体实现：合成测试（不依赖 GPU、服务器数据或模型权重）。

覆盖：
- history 解析/提取（Q|Question|User / A|Answer|Assistant，多块、内部换行、
  空历史、不可靠原因、单轮字节相等）；
- resolve_history_variant 的 full/none/last 与回退策略字段；
- 去重键/历史回退/复用判定；
- 用注入的 fake baseline/resolver/tokenizer/scorer 驱动
  score_plain_history / score_lora_history，验证复用 p/t、去重、截断拒绝、
  五折分折前向、OOM 减批、折叠泄漏审计、断点续跑与 partial 覆盖；
- audit_history_invariants 写 checks/history_invariants.json 并通过首轮/单轮/
  回退/去重/截断/折身份不变量。
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.joint import fingerprint  # noqa: E402
from methods import top100_ablation_history as H  # noqa: E402

PROMPT_SHA = H.r3p.prompt_sha('native')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# --------------------------------------------------------------------------- 历史提取/变体

class TestExtractLastFullTurn:
    def test_empty_and_whitespace(self):
        for text in ('', '   ', '\n\t\n'):
            out = H.extract_last_full_turn(text)
            assert out == {'history': '', 'reliable': True, 'reason': None,
                           'raw_span': '', 'pairs': 0}
            res = H.resolve_history_variant(text, 'last')
            assert res['history'] == '' and res['reliable'] is True

    @pytest.mark.parametrize('qmark', ['Q', 'Question', 'User', 'q', 'question', 'user'])
    @pytest.mark.parametrize('amark', ['A', 'Answer', 'Assistant', 'a', 'answer', 'assistant'])
    def test_recognized_marker_formats(self, qmark, amark):
        text = f'{qmark}: what is the cap\n{amark}: the capital is X'
        out = H.extract_last_full_turn(text)
        assert out['reliable'] is True
        assert out['pairs'] == 1
        assert out['history'] == text
        assert out['raw_span'] == text

    def test_multiple_turns_extracts_last_span_preserving_bytes(self):
        text = ('User: first question\n'
                'Assistant: first answer\n'
                '\n'
                'Question: second line one\n'
                'second question continuation\n'
                'Answer: second answer line one\n'
                'second answer line two\n'
                '\n')
        out = H.extract_last_full_turn(text)
        assert out['reliable'] is True
        assert out['pairs'] == 2
        expected = ('Question: second line one\n'
                    'second question continuation\n'
                    'Answer: second answer line one\n'
                    'second answer line two\n')
        assert out['history'] == expected
        assert out['raw_span'] == expected
        assert 'first question' not in out['history']
        assert 'second answer line two' in out['history']

    def test_single_turn_returns_exact_original_bytes(self):
        text = '  User: hello\nAssistant: world\n'
        out = H.extract_last_full_turn(text)
        assert out['reliable'] is True
        assert out['pairs'] == 1
        assert out['history'] == text
        assert out['history'].encode('utf-8') == text.encode('utf-8')

    def test_indented_last_span_keeps_original_markers(self):
        text = 'Q: q1\nA: a1\n\n  Question: q2\n  Answer: a2\n'
        out = H.extract_last_full_turn(text)
        assert out['reliable'] is True
        assert out['history'] == '  Question: q2\n  Answer: a2\n'

    @pytest.mark.parametrize('text,reason', [
        ('just some text', 'text_before_first_role_marker'),
        ('A: lone answer', 'answer_before_question'),
        ('Q: only question', 'unterminated_question'),
        ('Q: q\nA:', 'empty_answer'),
        ('Q:\nA: a', 'empty_question'),
        ('Q: q1\nQ: q2\nA: a', 'incomplete_question_before_next_question'),
        ('Q: q\nA: a\nA: a2', 'consecutive_answer_markers'),
    ])
    def test_unreliable_parse_returns_none_and_reason(self, text, reason):
        out = H.extract_last_full_turn(text)
        assert out['reliable'] is False
        assert out['history'] is None
        assert out['raw_span'] is None
        assert out['reason'] == reason
        assert out['pairs'] == 0

    def test_non_string_treated_as_empty(self):
        assert H.extract_last_full_turn(None)['history'] == ''  # type: ignore[arg-type]


class TestResolveHistoryVariant:
    def test_full_preserves_raw(self):
        text = '  Q: q\nA: a\n\n'
        out = H.resolve_history_variant(text, 'full')
        assert out['history'] == text
        assert out['reliable'] is True
        assert out['fallback_history'] == text
        assert out['fallback_applied'] is False
        assert out['fallback_policy'] == 'full_if_unreliable'

    def test_none_is_empty(self):
        out = H.resolve_history_variant('Q: q\nA: a', 'none')
        assert out['history'] == ''
        assert out['reliable'] is True
        assert out['pairs'] == 0
        assert out['fallback_history'] == 'Q: q\nA: a'

    def test_last_matches_extract(self):
        text = 'Q: q1\nA: a1\nQ: q2\nA: a2'
        out = H.resolve_history_variant(text, 'last')
        ext = H.extract_last_full_turn(text)
        assert out['history'] == ext['history'] == 'Q: q2\nA: a2'
        assert out['reliable'] is True
        assert out['raw_span'] == ext['raw_span']
        assert out['pairs'] == 2

    def test_last_unreliable_returns_none_with_fallback_metadata(self):
        text = 'broken history'
        out = H.resolve_history_variant(text, 'last')
        assert out['history'] is None
        assert out['reliable'] is False
        assert out['reason'] == 'text_before_first_role_marker'
        assert out['fallback_history'] == text
        assert out['fallback_policy'] == 'full_if_unreliable'
        assert out['fallback_applied'] is False

    def test_unknown_variant_rejected(self):
        with pytest.raises(ValueError):
            H.resolve_history_variant('Q: q\nA: a', 'bogus')


class TestCacheKeysAndFallbackDecision:
    def test_dedupe_key_covers_all_components(self):
        sh = H._token_ids_sha([1, 2, 3])
        base = H._prompt_dedupe_key('model-a', 'native', PROMPT_SHA, 4096, sh, 'pass-a')
        assert base == H._prompt_dedupe_key(
            'model-a', 'native', PROMPT_SHA, 4096, H._token_ids_sha([1, 2, 3]), 'pass-a')
        variants = [
            H._prompt_dedupe_key('model-b', 'native', PROMPT_SHA, 4096, sh, 'pass-a'),
            H._prompt_dedupe_key('model-a', 'author', PROMPT_SHA, 4096, sh, 'pass-a'),
            H._prompt_dedupe_key('model-a', 'native', 'other-prompt', 4096, sh, 'pass-a'),
            H._prompt_dedupe_key('model-a', 'native', PROMPT_SHA, 2048, sh, 'pass-a'),
            H._prompt_dedupe_key('model-a', 'native', PROMPT_SHA, 4096,
                                 H._token_ids_sha([1, 2, 4]), 'pass-a'),
            H._prompt_dedupe_key('model-a', 'native', PROMPT_SHA, 4096, sh, 'pass-b'),
        ]
        assert all(v != base for v in variants)
        assert len(set(variants)) == len(variants)

    def test_row_variant_fallback_and_reuse_decision(self):
        single = 'Q: prior q\nA: prior a'
        multi = 'Q: q1\nA: a1\nQ: q2\nA: a2'
        broken = 'not a valid history'
        rv = H._resolve_variant_for_row(single, 'last')
        assert rv['effective_history'] == single
        assert rv['reliable'] is True and rv['fallback_applied'] is False
        assert rv['effective_history'] == rv['full_normalized']

        rv_none = H._resolve_variant_for_row(single, 'none')
        assert rv_none['effective_history'] == ''
        assert rv_none['effective_history'] != rv_none['full_normalized']

        rv_multi = H._resolve_variant_for_row(multi, 'last')
        assert rv_multi['effective_history'] == 'Q: q2\nA: a2'
        assert rv_multi['effective_history'] != rv_multi['full_normalized']

        rv_broken = H._resolve_variant_for_row(broken, 'last')
        assert rv_broken['reliable'] is False
        assert rv_broken['fallback_applied'] is True
        assert rv_broken['effective_history'] == broken
        assert rv_broken['full_normalized'] == broken


# --------------------------------------------------------------------------- 合成 fixture 与 fake 组件

class CharTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 0
        self.pad_token = '<pad>'
        self.eos_token = '<eos>'
        self.padding_side = 'left'

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in str(text)]

    def decode(self, tokens, skip_special_tokens=True):
        return ''.join(chr(int(t)) for t in tokens)

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': self.encode(text, add_special_tokens=add_special_tokens)}

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, enable_thinking=False,
                            **kwargs):
        rendered = 'CHAT|' + '|'.join(
            f"{m['role']}:{m['content']}" for m in messages)
        rendered += f'|GEN|think={bool(enable_thinking)}'
        return self.encode(rendered) if tokenize else rendered


class FakeResolver:
    def __init__(self, passages):
        self.passages = dict(passages)

    def resolve(self, doc_id, best_chunk):
        return self.passages[(str(doc_id), int(best_chunk))], 'fake_resolver'


class FakePlainScorer:
    def __init__(self, log, peak=0.75):
        self.log = log
        self.peak = float(peak)
        self.oom_events = []
        self.batch_fallback = False
        self.prompts = []

    def score_prompts(self, prompts):
        self.log.setdefault('plain_calls', 0)
        self.log['plain_calls'] += len(prompts)
        self.prompts.extend(list(prompts))
        vals = []
        for prompt in prompts:
            ids = prompt['input_ids']
            vals.append(float((sum(ids) % 10000) / 1000.0) + 0.125)
        self.log.setdefault('plain_scorers', []).append(self)
        return vals, {'yes_tokens': [1], 'no_tokens': [0]}

    def peak_gpu_gb(self):
        return self.peak


class FakeLoraEnv:
    def __init__(self, log, oom_threshold=None):
        self.log = log
        self.oom_threshold = oom_threshold
        self.loads = []
        self.calls = []

    def load_model(self, cfg, target_dir, adapter_meta, tokenizer, device):
        fold = int(adapter_meta['fold'])
        self.log.setdefault('lora_model_loads', []).append(
            {'fold': fold, 'dir': str(target_dir)})
        self.loads.append({'fold': fold, 'dir': str(target_dir)})
        return tokenizer, {'fold': fold, 'dir': str(target_dir)}

    def score(self, model, tokenizer, prompts, device):
        fold = int(model['fold'])
        self.calls.append({'fold': fold, 'n': len(prompts),
                           'texts': [p['text'] for p in prompts]})
        if self.oom_threshold is not None and len(prompts) > self.oom_threshold:
            raise RuntimeError('CUDA out of memory (synthetic)')
        vals = []
        for prompt in prompts:
            ids = prompt['input_ids']
            vals.append(float(fold * 100 + (sum(ids) % 1000) / 10.0) + 1.0)
        return np.asarray(vals, dtype=np.float32)


class SyntheticDomain:
    """4 轮合成基线：首轮空历史、单轮历史、多轮历史、不可解析历史。"""

    def __init__(self, domain='toy', long_passage=False):
        self.domain = domain
        self.row_specs = [
            # topic, conv, turn, depth, history, query, doc_tag, fold
            ('t0', 'c0', 1, 0, '', 'query zero', 'A0', 0),
            ('t1', 'c1', 1, 1, 'Q: prior question\nA: prior answer',
             'query one', 'A1', 1),
            ('t2', 'c2', 1, 2,
             'Q: old q1\nA: old a1\nQuestion: old q2\nAnswer: old a2\nmore answer',
             'query one', 'A1', 0),
            ('t3', 'c3', 1, 3, 'garbage without role markers',
             'query one', 'A1', 1),
        ]
        if long_passage:
            self.row_specs = [self.row_specs[0]]
        self.n = len(self.row_specs)
        self.doc_ids = np.asarray([
            [f'doc_{spec[6]}_{j:03d}' for j in range(100)]
            for spec in self.row_specs
        ], dtype=str)
        self.chunks = np.zeros((self.n, 100), dtype=np.int64)
        passages = {}
        self.text_shas = np.empty((self.n, 100), dtype='<U64')
        for i in range(self.n):
            for j in range(100):
                doc_id = str(self.doc_ids[i, j])
                passage = f'passage for {doc_id}'
                if long_passage and j == 0:
                    passage = 'Z' * 5000
                passages[(doc_id, 0)] = passage
                self.text_shas[i, j] = _sha(passage)
        self.passages = passages
        self.base_index = np.tile(np.arange(100, dtype=np.int64), (self.n, 1))
        self.p = (10.0 + np.arange(self.n, dtype=np.float32)[:, None] * 100.0
                  + np.arange(100, dtype=np.float32)[None, :] * 0.01).astype(np.float32)
        self.t = (self.p + 50.0).astype(np.float32)
        self.folds = np.asarray([spec[7] for spec in self.row_specs], dtype=np.int64)
        self.rows = []
        for i, spec in enumerate(self.row_specs):
            topic, conv, turn, depth, history, query, _tag, fold = spec
            self.rows.append({
                'topic': topic, 'domain': domain, 'conversation': conv,
                'turn': int(turn), 'depth': int(depth), 'query': query,
                'history': history,
                'doc_ids': self.doc_ids[i].tolist(),
                'chunks': self.chunks[i].tolist(),
                'base_index': self.base_index[i].tolist(),
                'text_shas': self.text_shas[i].tolist(),
                'fold': int(fold),
            })
        self.baseline_hash = fingerprint({
            'domain': domain, 'topics': [s[0] for s in self.row_specs],
            'p': self.p.tolist(), 't': self.t.tolist(),
        })
        self.baseline = {
            'domain': domain, 'split': 'train',
            'topics': [s[0] for s in self.row_specs],
            'rows': self.rows,
            'doc_ids': self.doc_ids,
            'base_index': self.base_index,
            'chunks': self.chunks,
            'text_shas': self.text_shas,
            'p': self.p,
            'fold': self.folds,
            'depth': np.asarray([s[3] for s in self.row_specs], dtype=np.int64),
            'baseline_hash': self.baseline_hash,
            'p_source_sha256': '',
            't_sha256': _sha(domain + '-t'),
            't': self.t,
        }


def _base_cfg(tmp_path: Path, n_folds: int = 2) -> dict:
    cfg = json.loads((REPO / 'configs' / 'top100_ablation.json').read_text(
        encoding='utf-8'))
    cfg = copy.deepcopy(cfg)
    cfg['domains'] = ['toy']
    cfg['data_root'] = str(tmp_path / 'data')
    cfg['folds'] = {'n': int(n_folds), 'seed': 42, 'group_key': ['domain', 'conversation']}
    cfg['source'] = {
        'S': {'root': str(tmp_path / 'source')},
        'R': {'root': str(tmp_path / 'R')},
    }
    (tmp_path / 'source' / 'shared' / 'train').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'source' / 'indexes' / 'bge').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'R' / 'models' / 'adapters').mkdir(parents=True, exist_ok=True)
    # 避免把真实配置路径带入 config_raw_sha；两轮测试保持一致。
    cfg.pop('_config_path', None)
    return cfg


def _fake_model_info(tmp_path: Path) -> dict:
    return {
        'key': 'lighton-pw-4b',
        'repo': 'lightonai/LightOn-rerank-PW-4B',
        'revision': 'synthetic-rev',
        'model_sha': 'synthetic-sha',
        'dir': str(tmp_path / 'model_lighton'),
        'license': 'apache-2.0',
        'precision': 'bfloat16',
        'template': 'native',
        'thinking': False,
        'prompt_sha': PROMPT_SHA,
        'prompt_version': H.r3p.PROMPT_VERSION,
        'max_input_tokens': 4096,
    }


def _fake_adapters(tmp_path: Path, n_folds: int = 2) -> dict:
    infos = {}
    for f in range(n_folds):
        infos[f] = {
            'fold': f,
            'dir': tmp_path / 'R' / 'models' / 'adapters' / f'fold{f}',
            'meta': {'fold': f, 'complete': True,
                     'adapter_file': 'adapter_model.safetensors'},
            'sha256': f'fake-adapter-sha-{f}',
            'adapter_file': 'adapter_model.safetensors',
        }
    return infos


class MockedHistoryEnv:
    """把 score/audit 依赖的 IO、模型与 tokenizer 替换为本地 fake。"""

    def __init__(self, monkeypatch, tmp_path: Path, *, domains=('toy',),
                 n_folds: int = 2, long_passage: bool = False,
                 oom_threshold: int | None = None):
        self.monkeypatch = monkeypatch
        self.tmp = Path(tmp_path)
        self.root = self.tmp / 'run'
        self.source_root = self.tmp / 'source'
        self.cfg = _base_cfg(self.tmp, n_folds=n_folds)
        self.domains = list(domains)
        self.model_info = _fake_model_info(self.tmp)
        self.adapters = _fake_adapters(self.tmp, n_folds=n_folds)
        self.data = {d: SyntheticDomain(d, long_passage=long_passage)
                     for d in self.domains}
        self.tokenizer = CharTokenizer()
        self.plain_scorer_log: dict[str, Any] = {}
        self.lora_env = FakeLoraEnv(self.plain_scorer_log, oom_threshold=oom_threshold)
        self.counts = {'tokenizer_loads': 0, 'plain_scorer_loads': 0}
        self._patch()

    def _patch(self):
        mp = self.monkeypatch
        mp.setattr(H, '_model_identity', lambda cfg: dict(self.model_info))
        mp.setattr(H, '_gpu_snapshot', lambda: {'fake': True})
        mp.setattr(H, '_load_domain_baseline',
                   lambda cfg, source_root, domain: self.data[domain].baseline)
        mp.setattr(H, '_load_domain_resolver',
                   lambda source_root, domain, cfg: FakeResolver(
                       self.data[domain].passages))
        mp.setattr(H, '_collect_adapter_infos',
                   lambda R, cfg: copy.deepcopy(self.adapters))

        def load_tokenizer(cfg):
            self.counts['tokenizer_loads'] += 1
            return self.tokenizer

        mp.setattr(H, '_load_plain_tokenizer', load_tokenizer)
        mp.setattr(H, '_load_lora_tokenizer', load_tokenizer)

        def load_scorer(cfg, device, max_tokens):
            self.counts['plain_scorer_loads'] += 1
            return FakePlainScorer(self.plain_scorer_log)

        mp.setattr(H, '_load_plain_scorer', load_scorer)
        mp.setattr(H, '_load_lora_model', self.lora_env.load_model)
        mp.setattr(H, '_score_lora_prompts', self.lora_env.score)
        mp.setattr(H, '_load_original_t', self._load_original_t)

    def _load_original_t(self, R, cfg, domain, baseline):
        d = self.data[domain]
        return {'t': d.t, 'path': str(self.tmp / 'R' / 'adapter_t' / 'train' /
                                      f'{domain}.npz'),
                'sha256': d.baseline['t_sha256']}


# --------------------------------------------------------------------------- 打分测试

class TestScorePlainHistory:
    def test_none_and_last_reuse_dedupe_and_cache(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        out = H.score_plain_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)

        assert out['kind'] == 'plain'
        none_summary = out['results']['none']['toy']
        last_summary = out['results']['last']['toy']
        assert none_summary['status'] == 'written'
        assert last_summary['status'] == 'written'
        assert none_summary['rows'] == 4 and none_summary['pairs'] == 400
        # none: row0 reuse p(100), row1 computes 100, row2/row3 dedupe 200
        none_counts = none_summary['counts']
        assert none_counts['reused'] == 100
        assert none_counts['computed'] == 100
        assert none_counts['dedupe_hits'] == 200
        assert none_counts['cache_hits'] == 300
        # last: row0/row1/row3 reuse p(300), row2 computes 100
        last_counts = last_summary['counts']
        assert last_counts['reused'] == 300
        assert last_counts['computed'] == 100
        assert last_counts['dedupe_hits'] == 0
        assert last_counts['cache_hits'] == 300
        assert env.counts['plain_scorer_loads'] == 2
        assert env.plain_scorer_log['plain_calls'] == 200  # 100 per variant

        # 检查完整数组与复用来源
        for variant in ('none', 'last'):
            npz_path, meta_path = H._history_score_paths(env.root, 'plain', variant, 'toy')
            assert npz_path.is_file() and meta_path.is_file()
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            assert meta['schema'] == H.SCHEMA_SCORE_META
            assert meta['complete'] is True
            assert meta['counts']['pairs'] == 400
            assert meta['coverage']['full_coverage'] is True
            with np.load(npz_path, allow_pickle=False) as z:
                for key in ('topics', 'raw_score', 'input_sha', 'input_row_sha',
                            'signatures', 'reuse_source', 'trunc_flags',
                            'prompt_tokens', 'untruncated_tokens', 'doc_ids',
                            'base_index', 'text_sha', 'history_sha',
                            'reliable_flags', 'fallback_flags'):
                    assert key in z.files, key
                raw = np.asarray(z['raw_score'])
                reuse = np.asarray(z['reuse_source'], dtype=str)
                hist = [str(x) for x in z['history_sha'].tolist()]
                rel = np.asarray(z['reliable_flags']).tolist()
                fb = np.asarray(z['fallback_flags']).tolist()
                assert raw.shape == (4, 100) and np.isfinite(raw).all()
                assert np.array_equal(raw[0], env.data['toy'].p[0])
                expected_reuse = (['original_p'] * 100 if variant == 'none'
                                  else ['original_p'] * 100)
                assert list(reuse[0]) == expected_reuse
                if variant == 'none':
                    assert list(reuse[1]).count('computed') == 100
                    assert list(reuse[2]).count('dedupe') == 100
                    assert list(reuse[3]).count('dedupe') == 100
                    assert all(h == _sha('') for h in hist)
                    assert rel == [1, 1, 1, 1] and fb == [0, 0, 0, 0]
                else:
                    assert list(reuse[1]).count('original_p') == 100
                    assert list(reuse[2]).count('computed') == 100
                    assert list(reuse[3]).count('original_p') == 100
                    assert hist[2] == _sha('Question: old q2\nAnswer: old a2\nmore answer')
                    assert rel == [1, 1, 1, 0]
                    assert fb == [0, 0, 0, 1]

        # 检查 none 没有把历史写进提示，last 只写最后一个完整问答块
        # 两个 scorer 依次对应 none / last（按调用顺序）
        scorers = env.plain_scorer_log.get('plain_scorers', [])
        assert len(scorers) == 2
        none_texts = [p['text'] for p in scorers[0].prompts]
        last_texts = [p['text'] for p in scorers[1].prompts]
        assert all('prior question' not in t and 'garbage without' not in t
                   for t in none_texts)
        assert any('Question: old q2' in t for t in last_texts)
        assert all('old q1' not in t for t in last_texts)

    def test_resume_reuses_valid_cache_without_forward(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        args = dict(domains=('toy',), variants=('none', 'last'),
                    device='cpu', resume=True)
        first = H.score_plain_history(env.cfg, env.source_root, env.root, **args)
        assert all(s['status'] == 'written'
                   for v in first['results'].values() for s in v.values())
        calls_after_first = env.plain_scorer_log.get('plain_calls', 0)
        loads_after_first = env.counts['plain_scorer_loads']
        tok_after_first = env.counts['tokenizer_loads']

        second = H.score_plain_history(env.cfg, env.source_root, env.root, **args)
        for variant in ('none', 'last'):
            s = second['results'][variant]['toy']
            assert s['status'] == 'resumed' and s['resumed'] is True
            assert s['pairs'] == 400
            assert s['reuse_counts']['original_p'] == first['results'][variant]['toy']['reuse_counts']['original_p']
        assert env.plain_scorer_log.get('plain_calls', 0) == calls_after_first
        assert env.counts['plain_scorer_loads'] == loads_after_first
        assert env.counts['tokenizer_loads'] == tok_after_first

    def test_resume_invalidates_when_model_identity_changes(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        args = dict(domains=('toy',), variants=('none', 'last'),
                    device='cpu', resume=True)
        H.score_plain_history(env.cfg, env.source_root, env.root, **args)
        calls_before = env.plain_scorer_log.get('plain_calls', 0)
        env.model_info = dict(env.model_info, model_sha='changed-sha')
        out = H.score_plain_history(env.cfg, env.source_root, env.root, **args)
        for variant in ('none', 'last'):
            s = out['results'][variant]['toy']
            assert s['status'] == 'written'
            assert s['resume_invalidated_reason'] == 'meta_mismatch:model_identity_sha'
        assert env.plain_scorer_log.get('plain_calls', 0) > calls_before

    def test_truncation_is_rejected_and_nothing_written(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path, long_passage=True)
        with pytest.raises(H.TruncationProtocolError) as exc_info:
            H.score_plain_history(
                env.cfg, env.source_root, env.root, domains=('toy',),
                variants=('none',), device='cpu', resume=True)
        assert exc_info.value.counts['passage'] >= 1
        assert any(e['domain'] == 'toy' for e in exc_info.value.examples)
        npz_path, meta_path = H._history_score_paths(env.root, 'plain', 'none', 'toy')
        assert not npz_path.exists() and not meta_path.exists()

    def test_partial_max_rows_marks_partial(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        out = H.score_plain_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none',), device='cpu', resume=True,
            max_rows_per_domain=2)
        s = out['results']['none']['toy']
        assert s['status'] == 'written' and s['rows'] == 2
        assert s['partial'] is True
        meta = json.loads(Path(s['meta']).read_text(encoding='utf-8'))
        assert meta['partial'] is True
        assert meta['coverage']['full_coverage'] is False
        assert meta['rows'] == 2
        with np.load(s['npz'], allow_pickle=False) as z:
            assert z['raw_score'].shape == (2, 100)
            assert [str(x) for x in z['topics'].tolist()] == ['t0', 't1']

    def test_full_variant_is_not_recomputed(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        with pytest.raises(ValueError, match='full'):
            H.score_plain_history(
                env.cfg, env.source_root, env.root, domains=('toy',),
                variants=('full',), device='cpu', resume=True)


class TestScoreLoraHistory:
    def test_fold_adapters_reuse_dedupe_and_leakage_audit(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        out = H.score_lora_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)
        assert out['kind'] == 'lora'
        none_s = out['results']['none']['toy']
        last_s = out['results']['last']['toy']
        # none: row0 fold0 reuse t(100); row2 fold0 computes 100;
        #       row1 fold1 computes 100; row3 fold1 dedupes row1 (100)
        assert none_s['counts']['reused'] == 100
        assert none_s['counts']['dedupe_hits'] == 100
        assert none_s['counts']['computed'] == 200
        # last: row2 fold0 computes 100; row0,row1,row3 reuse t(300)
        assert last_s['counts']['reused'] == 300
        assert last_s['counts']['computed'] == 100
        assert last_s['counts']['dedupe_hits'] == 0
        # 非 full 适配器，且仅加载有前向的折
        loaded_folds = sorted({x['fold'] for x in env.lora_env.loads})
        assert loaded_folds == [0, 1]
        assert all('full' not in Path(x['dir']).parts for x in env.lora_env.loads)
        for call in env.lora_env.calls:
            fold = call['fold']
            if fold == 0:
                # fold0 行是 row0/row2；row0 空历史复用，只有 row2(多轮)可前向
                assert all('old q1' not in t for t in call['texts'])
            if fold == 1:
                # fold1 行是 row1/row3；row1 单轮 last 复用；none 前向含 row1
                assert all('old q1' not in t for t in call['texts'])

        for variant in ('none', 'last'):
            npz_path, meta_path = H._history_score_paths(env.root, 'lora', variant, 'toy')
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            assert meta['full_adapter_used'] is False
            assert meta['fold_audit']['leakage_free'] is True
            assert meta['fold_audit']['full_adapter_used'] is False
            assert meta['adapter_sha256_by_fold'] == {
                '0': 'fake-adapter-sha-0', '1': 'fake-adapter-sha-1'}
            with np.load(npz_path, allow_pickle=False) as z:
                assert 'fold' in z.files
                assert np.array_equal(np.asarray(z['fold']), env.data['toy'].folds)
                assert np.array_equal(np.asarray(z['raw_score'])[0],
                                      env.data['toy'].t[0])
                reuse = np.asarray(z['reuse_source'], dtype=str)
                assert list(reuse[0]).count('original_t') == 100
                if variant == 'last':
                    assert list(reuse[1]).count('original_t') == 100
                    assert list(reuse[3]).count('original_t') == 100
                    assert list(reuse[2]).count('computed') == 100
            # 折审计：每折行数与计算归属一致
            per_fold = meta['fold_audit']['per_fold']
            assert per_fold['0']['rows'] == 2
            assert per_fold['1']['rows'] == 2
            if variant == 'last':
                assert per_fold['0']['computed'] == 100
                assert per_fold['1']['computed'] == 0
            else:
                assert per_fold['0']['computed'] == 100
                assert per_fold['1']['computed'] == 100

    def test_lora_oom_halves_batch_and_records(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path, oom_threshold=2)
        out = H.score_lora_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('last',), device='cpu', resume=True)
        s = out['results']['last']['toy']
        assert s['status'] == 'written'
        assert s['counts']['computed'] == 100
        meta = json.loads(Path(s['meta']).read_text(encoding='utf-8'))
        assert meta['runtime']['batch_fallback'] is True
        assert meta['runtime']['batch_sizes_used'] == [2]
        assert len(meta['runtime']['oom_events']) == 2
        assert [e['batch'] for e in meta['runtime']['oom_events']] == [8, 4]
        # last 变体只有 fold0 有前向，不应加载 fold1
        assert sorted({x['fold'] for x in env.lora_env.loads}) == [0]

    def test_lora_resume_skips_forward(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        args = dict(domains=('toy',), variants=('none', 'last'),
                    device='cpu', resume=True)
        H.score_lora_history(env.cfg, env.source_root, env.root, **args)
        calls = len(env.lora_env.calls)
        loads = len(env.lora_env.loads)
        second = H.score_lora_history(env.cfg, env.source_root, env.root, **args)
        for variant in ('none', 'last'):
            assert second['results'][variant]['toy']['status'] == 'resumed'
        assert len(env.lora_env.calls) == calls
        assert len(env.lora_env.loads) == loads


class TestAuditHistoryInvariants:
    def test_audit_passes_on_complete_caches_and_writes_json(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        H.score_plain_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)
        H.score_lora_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)
        audit = H.audit_history_invariants(
            env.root, env.cfg, env.source_root, ('toy',))
        assert audit['schema'] == H.SCHEMA_INVARIANTS
        summary = audit['summary']
        assert summary['issues'] == []
        assert summary['missing'] == []
        assert summary['ok'] is True
        # 首轮 none == full（p 与 t），last 也复用 full
        for kind in ('plain', 'lora'):
            for variant in ('none', 'last'):
                chk = summary['first_turn'][kind][variant]
                assert chk['checked'] is True
                assert chk['rows'] == 1
                assert chk['score_equal'] is True
                assert chk['reuse_original'] is True
        # 单轮历史 last 字节相等且复用原分
        assert summary['single_prior_turn']['bytes_equal'] is True
        assert summary['single_prior_turn']['rows'] == 1
        assert summary['single_prior_turn']['last_reused']['plain']['score_equal'] is True
        assert summary['single_prior_turn']['last_reused']['plain']['reuse_original'] is True
        assert summary['single_prior_turn']['last_reused']['lora']['score_equal'] is True
        # 回退率：4 轮中 1 轮不可解析
        assert summary['parse_failures'] == 1
        assert summary['fallback_rows'] == 1
        assert summary['fallback_rate_all_rows'] == pytest.approx(0.25)
        assert summary['fallback_rate_with_history'] == pytest.approx(1 / 3)
        assert summary['truncation']['ok'] is True
        assert summary['truncation']['pairs'] == 0
        # 去重统计：none 存在重复提示，且同输入分数一致
        assert summary['input_hash_dedupe']['duplicate_pairs'] > 0
        assert summary['input_hash_dedupe']['duplicates_consistent'] is True
        report_path = env.root / 'checks' / 'history_invariants.json'
        assert report_path.is_file()
        stored = json.loads(report_path.read_text(encoding='utf-8'))
        assert stored['summary']['ok'] is True
        assert 'toy' in stored['per_domain']
        # 各 meta 中 parse 统计与独立复算一致
        assert all(c['meta'].get('unreliable_rows') is not None
                   for c in summary['meta_parse_checks'])

    def test_audit_flags_missing_cache(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        # 只写 plain none，其余缺失
        H.score_plain_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none',), device='cpu', resume=True)
        audit = H.audit_history_invariants(
            env.root, env.cfg, env.source_root, ('toy',))
        assert audit['summary']['ok'] is False
        assert any('plain/last' in m for m in audit['summary']['missing'])
        assert any('lora/none' in m for m in audit['summary']['missing'])

    def test_audit_detects_broken_single_turn_reuse(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        H.score_plain_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)
        H.score_lora_history(
            env.cfg, env.source_root, env.root, domains=('toy',),
            variants=('none', 'last'), device='cpu', resume=True)
        # 篡改 plain/last 的单轮历史行（row1）分数与复用来源
        npz_path, _ = H._history_score_paths(env.root, 'plain', 'last', 'toy')
        with np.load(npz_path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        arrays['raw_score'][1, 0] = arrays['raw_score'][1, 0] + 123.0
        arrays['reuse_source'][1, 0] = 'computed'
        np.savez(npz_path, **arrays)
        audit = H.audit_history_invariants(
            env.root, env.cfg, env.source_root, ('toy',))
        codes = {i['code'] for i in audit['summary']['issues']}
        assert audit['summary']['ok'] is False
        assert 'single_turn_last_not_reused' in codes
        assert 'invariant_reuse_mismatch' in codes


class TestCli:
    def test_cli_main_plain_and_lora(self, monkeypatch, tmp_path):
        env = MockedHistoryEnv(monkeypatch, tmp_path)
        cfg_path = tmp_path / 'config.json'
        cfg_path.write_text(json.dumps(env.cfg), encoding='utf-8')
        # CLI 读取配置文件后 config_raw_sha 非空，需与缓存一致；先清零路径影响
        code = H.cli_main([
            '--config', str(cfg_path), '--source-root', str(env.source_root),
            '--root', str(env.root), '--kind', 'plain',
            '--variants', 'none,last', '--domains', 'toy',
            '--device', 'cpu', '--resume',
        ])
        assert code == 0
        assert (env.root / 'cache' / 'history_scores' / 'plain' / 'none' / 'toy.npz').is_file()
        assert (env.root / 'cache' / 'history_scores' / 'plain' / 'last' / 'toy.npz').is_file()
        code2 = H.cli_main([
            '--config', str(cfg_path), '--source-root', str(env.source_root),
            '--root', str(env.root), '--kind', 'lora',
            '--variants', 'none', 'last', '--domains', 'toy',
            '--device', 'cpu', '--resume',
        ])
        assert code2 == 0
        assert (env.root / 'cache' / 'history_scores' / 'lora' / 'none' / 'toy.npz').is_file()
        assert (env.root / 'cache' / 'history_scores' / 'lora' / 'last' / 'toy.npz').is_file()
