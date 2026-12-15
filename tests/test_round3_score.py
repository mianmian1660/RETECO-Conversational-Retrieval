"""Contract sections 4 and 8: score forward path, shard merge, resume, fullcorpus.

No GPU is required: a tiny numpy-backed ``torch`` stand-in implements only the
operators used by ``Scorer._forward_logits`` / ``_conditional_logprob`` so the
right-padding offset arithmetic can be checked bit-for-bit against singletons.
"""
import contextlib
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_round3_support import dump, evidence_payload

from methods import round3_score as score


# --------------------------------------------------------------------- fake torch
class FakeTensor:
    def __init__(self, data, torch=None):
        self.data = np.asarray(data)
        self.torch = torch

    @property
    def shape(self):
        return self.data.shape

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

    def sum(self, dim=None):
        return FakeTensor(self.data.sum(axis=dim) if dim is not None else self.data.sum(),
                          self.torch)

    def cumsum(self, dim):
        return FakeTensor(np.cumsum(self.data, axis=dim), self.torch)

    def __sub__(self, other):
        value = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(self.data - value, self.torch)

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

    @property
    def device(self):
        return 'cpu'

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


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.padding_side = 'left'
        self.pad_sides = []
        self.last_batch = None
        self.batches = []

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
        self.last_batch = (ids.copy(), mask.copy())
        self.batches.append(self.last_batch)
        return {'input_ids': FakeTensor(ids), 'attention_mask': FakeTensor(mask)}


class FakeModel:
    def __init__(self, vocab=16, dtype='bfloat16'):
        self.vocab = vocab
        self.dtype = dtype

    def parameters(self):
        yield SimpleNamespace(device='cpu', dtype=self.dtype)

    def __call__(self, input_ids=None, attention_mask=None, position_ids=None):
        ids = input_ids.data
        mask = attention_mask.data
        batch, width = ids.shape
        logits = np.zeros((batch, width, self.vocab), dtype=np.float64)
        for row in range(batch):
            real = np.where(mask[row] == 1)[0]
            # Every real position predicts its own successor; the last prompt
            # position therefore predicts the appended Yes/No label.
            for position in real:
                target = (int(ids[row, position]) + 1) % self.vocab
                logits[row, position, target] = 5.0
        return SimpleNamespace(logits=FakeTensor(logits))


def make_scorer(batch_size=8):
    args = SimpleNamespace(thinking=False, batch_size=batch_size, max_input_tokens=64,
                           template='native', max_thinking_tokens=16)
    scorer = score.Scorer(FakeTorch(), FakeTokenizer(), FakeModel(), args, {})
    scorer.model_meta = {}
    return scorer


# ------------------------------------------------------- right-padding forward path
def test_right_padding_is_used_and_batch_matches_singletons():
    scorer = make_scorer()
    first = [1, 2, 3, 4, 5, 6]
    second = [7, 8, 9, 10, 11, 12, 13, 14]
    yes = [15]

    batched = scorer._conditional_logprob([first + yes, second + yes], [len(first), len(second)])
    singles = [scorer._conditional_logprob([row], [start])[0]
               for row, start in ((first + yes, len(first)), (second + yes, len(second)))]
    assert batched == pytest.approx(singles, abs=1e-12)

    # The first (batched) forward pass must right-pad: real tokens first, zeros last.
    ids, mask = scorer.tokenizer.batches[0]
    assert mask[0, len(first) + 1:].sum() == 0
    assert mask[1, len(second) + 1:].sum() == 0
    assert ids[0, len(first) + 1:].tolist() == [0] * (ids.shape[1] - len(first) - 1)
    # Generation may use left padding, but every scoring forward used right padding.
    assert set(scorer.tokenizer.pad_sides) == {'right'}


def test_conditional_logprob_rejects_start_before_first_token():
    scorer = make_scorer()
    with pytest.raises(ValueError):
        scorer._conditional_logprob([[1, 2]], [0])


def test_single_token_scores_use_last_real_position_with_right_padding():
    scorer = make_scorer()
    short = [1, 2, 3, 14]   # last token 14 predicts Yes token 15
    long = [1, 2, 3, 4, 5, 14]
    prompts = [{'input_ids': short}, {'input_ids': long}]
    values = scorer._single_token_scores(prompts, 15, 13)
    singles = [scorer._single_token_scores([prompt], 15, 13)[0] for prompt in prompts]
    assert values == pytest.approx(singles, abs=1e-12)
    # Token 15 is the one-hot next token, so P(Yes) must dominate.
    assert all(value > 0 for value in values)


# --------------------------------------------------------------- consistency gate
class DtypeModel:
    def __init__(self, dtype):
        self.dtype = dtype

    def parameters(self):
        yield SimpleNamespace(dtype=self.dtype)


def consistency(dtype, delta):
    calls = []

    def fake_score(items):
        calls.append(len(items))
        value = 1.0 if score_obj.args.batch_size == 1 else 1.0 + delta
        return ([{'score': value, 'meta': {'doc_id': item['doc_id'], 'seconds': 0.0}}
                 for item in items], {})

    score_obj = SimpleNamespace(args=SimpleNamespace(thinking=False, batch_size=2),
                                score=fake_score, model=DtypeModel(dtype),
                                torch=FakeTorch)
    result = score.Scorer.consistency_check(score_obj, [{'doc_id': 'a'}, {'doc_id': 'b'}])
    assert calls == [2, 2]  # batched, then singleton rerun
    return result


def test_batch_consistency_threshold_is_dtype_aware():
    strict = consistency(FakeTorch.float32, 1e-6)
    assert strict['atol'] == 5e-4 and strict['within_tolerance'] is True
    assert strict['same_sign'] is True

    float32_fail = consistency(FakeTorch.float32, 0.1)
    assert float32_fail['atol'] == 5e-4
    assert float32_fail['within_tolerance'] is False

    bf16 = consistency(FakeTorch.bfloat16, 0.1)
    assert bf16['atol'] == 0.25 and bf16['within_tolerance'] is True

    sign_flip = consistency(FakeTorch.float32, -2.0)
    assert sign_flip['same_sign'] is False


# ------------------------------------------------------------------- shard merge
def merge_header(domain='biology'):
    return {'model': 'm', 'protocol': 'first', 'template': 'native', 'thinking': False,
            'domain': domain, 'split': 'valid', 'config_sha': 'c', 'prompt_sha': 'p',
            'evidence_sha': 'e', 'sample': False}


def shard_payload(header, topics, seconds=1.0):
    return {**header, 'topics': topics,
            'stats': {'seconds': seconds, 'prompt_tokens_total': 10,
                      'generated_tokens_total': 2, 'peak_gpu_gb': 2.0}}


def write_shard(root, index, shards, header, topics, template='native', seconds=1.0):
    path = score._shard_path(root, 'm', 'first', header['domain'], 'valid', index, shards,
                             template, header['thinking'], header['sample'])
    dump(path, shard_payload(header, topics, seconds=seconds))
    return path


def topic_record(value=1.0):
    return {'scores': {'d001': value}, 'input_sha': 'i', 'prompt_tokens': 4,
            'seconds': 0.5, 'truncated': False, 'parse_ok': True,
            'thinking_tokens': 0, 'failures': {}}


def test_merge_waits_when_a_sibling_still_lacks_topics(tmp_path):
    header = merge_header()
    write_shard(tmp_path, 0, 2, header, {'t1': topic_record()})
    write_shard(tmp_path, 1, 2, header, {})  # sibling mid-checkpoint
    merged = score._merge_shards(tmp_path, 'm', 'first', 'biology', 'valid', 2, 'native',
                                 header, {'t1', 't2'})
    assert merged is None
    assert not (tmp_path / 'scores/m/first/biology/valid.json').exists()

    # An extra (unexpected) topic is also a wait, never a destructive overwrite.
    write_shard(tmp_path, 1, 2, header, {'t2': topic_record(), 'stale': topic_record()})
    assert score._merge_shards(tmp_path, 'm', 'first', 'biology', 'valid', 2, 'native',
                               header, {'t1', 't2'}) is None

    write_shard(tmp_path, 1, 2, header, {'t2': topic_record(value=3.0)}, seconds=2.0)
    merged = score._merge_shards(tmp_path, 'm', 'first', 'biology', 'valid', 2, 'native',
                                 header, {'t1', 't2'})
    payload = json.loads(Path(merged).read_text())
    assert set(payload['topics']) == {'t1', 't2'}
    assert payload['stats']['pairs'] == 2 and payload['stats']['shards'] == 2
    assert payload['stats']['seconds'] == pytest.approx(3.0)
    assert payload['stats']['peak_gpu_gb'] == pytest.approx(2.0)


def test_merge_rejects_mismatched_shard_header(tmp_path):
    header = merge_header()
    write_shard(tmp_path, 0, 2, header, {'t1': topic_record()})
    bad = dict(header, config_sha='other')
    write_shard(tmp_path, 1, 2, bad, {'t2': topic_record()})
    with pytest.raises(ValueError, match='config_sha'):
        score._merge_shards(tmp_path, 'm', 'first', 'biology', 'valid', 2, 'native',
                            header, {'t1', 't2'})


def test_merge_refuses_duplicate_topics_across_shards(tmp_path):
    header = merge_header()
    write_shard(tmp_path, 0, 2, header, {'t1': topic_record()})
    write_shard(tmp_path, 1, 2, header, {'t1': topic_record()})
    with pytest.raises(ValueError, match='重叠'):
        score._merge_shards(tmp_path, 'm', 'first', 'biology', 'valid', 2, 'native',
                            header, {'t1'})


# ------------------------------------------------------------------ resume / domain
def test_resume_match_checks_every_run_scope_knob():
    header = merge_header()
    header.update({'max_input_tokens': 4096, 'max_thinking_tokens': 256,
                   'limit': None, 'max_items': None})
    assert score._resume_match(dict(header), header) is True
    assert score._resume_match(dict(header, max_input_tokens=2048), header) is False
    assert score._resume_match(dict(header, limit=5), header) is False
    assert score._resume_match(dict(header, max_items=3), header) is False
    assert score._resume_match(dict(header, sample=True), header) is False
    assert score._resume_match(dict(header, evidence_sha='x'), header) is False


class FakeResumeScorer:
    """Minimal scorer surface used by run_domain, with no model call."""

    def __init__(self):
        self.torch = FakeTorch()
        self.max_tokens = 64
        self.model_meta = {}
        self.batch_consistency = None
        self.batch_fallback = False
        self.oom_events = []
        self.score_calls = 0

    def consistency_check(self, items):
        return None

    def score(self, items):
        self.score_calls += 1
        records = []
        for item in items:
            records.append({'meta': {**item, 'flags': {}, 'seconds': 0.0},
                            'score': 1.0, 'parse_ok': True, 'reason': None,
                            'prompt': {'input_ids': [1, 2, 3]}, 'generated_tokens': 0})
        return records, {'mode': 'nonthinking'}


def resume_root(tmp_path):
    root = tmp_path / 'T'
    evidence = evidence_payload()
    base = evidence['topics']['conv1_turn_0']
    evidence['topics']['conv1_turn_1'] = copy.deepcopy(base)
    dump(root / 'evidence/biology/valid.json', evidence)
    return root


def resume_args(root, tmp_path):
    return SimpleNamespace(output_root=root, split='valid', protocol='first', model='m',
                           template='native', thinking=False, limit=None, max_items=None,
                           shard=0, shards=1, resume=True, batch_size=1,
                           config=tmp_path / 'missing-config.json',
                           max_thinking_tokens=16)


def test_resume_skips_only_a_complete_domain(tmp_path, monkeypatch):
    monkeypatch.setattr(score, 'gpu_snapshot', lambda: {'fake': True})
    monkeypatch.setattr(score, '_git_sha', lambda: 'sha')
    root = resume_root(tmp_path)
    args = resume_args(root, tmp_path)

    first = FakeResumeScorer()
    args.resume = False
    score.run_domain(args, {}, first, 'biology')
    final = root / 'scores/m/first/biology/valid.json'
    payload = json.loads(final.read_text())
    assert set(payload['topics']) == {'conv1_turn_0', 'conv1_turn_1'}
    assert first.score_calls == 2

    # Complete final: a resumed run performs no model calls.
    complete = FakeResumeScorer()
    args.resume = True
    score.run_domain(args, {}, complete, 'biology')
    assert complete.score_calls == 0

    # Truncate the final to one topic and drop the shard checkpoint: the
    # incomplete final must not be treated as a resumable domain.
    payload['topics'].pop('conv1_turn_1')
    dump(final, payload)
    score._shard_path(root, 'm', 'first', 'biology', 'valid', 0, 1, 'native',
                      False, False).unlink()
    partial = FakeResumeScorer()
    score.run_domain(args, {}, partial, 'biology')
    assert partial.score_calls == 2  # both topics are rescored after the shard reset
    regenerated = json.loads(final.read_text())
    assert set(regenerated['topics']) == {'conv1_turn_0', 'conv1_turn_1'}


# --------------------------------------------------------------------- fullcorpus
def test_fullcorpus_records_max_and_first_and_failure_state():
    topics = {}
    prompt = {'input_ids': [1, 2, 3, 4]}
    records = [
        {'meta': {'chunk': 0, 'seconds': 0.1}, 'score': 0.2, 'parse_ok': True,
         'reason': None, 'thinking_tokens': 0},
        {'meta': {'chunk': 1, 'seconds': 0.2}, 'score': 0.9, 'parse_ok': True,
         'reason': None, 'thinking_tokens': 0},
        {'meta': {'chunk': 2, 'seconds': 0.3}, 'score': None, 'parse_ok': False,
         'reason': 'label_boundary_unverified', 'thinking_tokens': 0},
    ]
    score._record_topic(records, topics, 'fullcorpus', 'conv1_turn_0',
                        ('d001', None), {'history_truncated': True}, prompt)
    entry = topics['conv1_turn_0']['docs']['d001']
    assert entry['max'] == pytest.approx(0.9) and entry['max_chunk'] == 1
    assert entry['first'] == pytest.approx(0.2)  # first block, not max
    assert entry['parse_ok'] is False
    assert len(entry['blocks']) == 3
    assert topics['conv1_turn_0']['truncated'] is True
    assert topics['conv1_turn_0']['parse_ok'] is False
    assert topics['conv1_turn_0']['prompt_tokens'] == 4


def test_fullcorpus_manifest_supports_three_range_shapes(tmp_path):
    payload = {
        'schema': 'round3-fullcorpus-v1',
        'topics': {
            # shape 1: per-document entries with explicit blocks
            't1': [{'doc_id': 'd1', 'blocks': [
                {'chunk': 0, 'text': 'first'},
                {'chunk': 1, 'begin': 10, 'end': 20, 'tokens': 10}]}],
            # shape 2: documents mapping, string blocks
            't2': {'documents': {'d2': ['chunk zero', {'chunk': 1, 'text': 'chunk one'}]}},
            # shape 3: compact [doc_id, chunk, begin, end, tokens] rows
            't3': {'chunks': [['d3', 0, 0, 4, 4], ['d3', 1, 2, 6, 4]]},
        },
    }
    path = dump(tmp_path / 'fullcorpus.json', payload)
    data, grouped = score.load_fullcorpus(path)

    assert grouped['t1']['d1'][0]['text'] == 'first'
    assert grouped['t1']['d1'][1]['begin'] == 10
    assert grouped['t2']['d2'][0]['text'] == 'chunk zero'
    assert grouped['t2']['d2'][1]['text'] == 'chunk one'
    assert [(b['chunk'], b['begin'], b['end'], b['tokens'])
            for b in grouped['t3']['d3']] == [(0, 0, 4, 4), (1, 2, 6, 4)]


class FakeResolver:
    def __init__(self):
        self.calls = []

    def text(self, doc_id, begin, end):
        self.calls.append((doc_id, begin, end))
        return f'{doc_id}:{begin}:{end}'


def test_fullcorpus_items_recover_missing_text_and_apply_max_items():
    source = {'t': {'d1': [{'chunk': 0, 'begin': 0, 'end': 4, 'text': ''},
                           {'chunk': 1, 'begin': 2, 'end': 6, 'text': 'given'}],
                    'd2': [{'chunk': 0, 'begin': 0, 'end': 3, 'text': ''}]}}
    resolver = FakeResolver()
    items = score._build_items('t', {'query': 'q'}, 'fullcorpus', source, resolver)
    assert [item['passage'] for item in items] == ['d1:0:4', 'given', 'd2:0:3']
    assert [item['chunk'] for item in items] == [0, 1, 0]
    assert resolver.calls == [('d1', 0, 4), ('d2', 0, 3)]

    resolver = FakeResolver()
    limited = score._build_items('t', {'query': 'q'}, 'fullcorpus', source, resolver,
                                 max_items=1)
    assert len(limited) == 1 and limited[0]['doc_id'] == 'd1'
    assert resolver.calls == [('d1', 0, 4)]

    with pytest.raises(ValueError, match='恢复器'):
        score._build_items('t', {'query': 'q'}, 'fullcorpus', source, None)


def test_author_template_file_stem_and_loader_path():
    assert score._file_stem('valid', 'native') == 'valid'
    assert score._file_stem('valid', 'author') == 'valid.author'
    assert score._file_stem('valid', 'native', thinking=True) == 'valid.thinking'
    assert score._file_stem('valid', 'author', thinking=True) == 'valid.thinking.author'
    assert score._file_stem('valid', 'native', sample=True) == 'valid.sample'
