"""Contract section 3: 512/128 chunks, exact first block, best-chunk evidence."""
import hashlib

import numpy as np
import pytest

from test_round3_support import ToyTokenizer, dump, write_trec

from common.base import fingerprint
from retrieval import round3_evidence as evidence


def test_window_rule_512_tokens_overlap_128():
    assert list(evidence.windows(100, 512, 128)) == [(0, 100)]
    assert list(evidence.windows(512, 512, 128)) == [(0, 512)]
    assert list(evidence.windows(513, 512, 128)) == [(0, 512), (384, 513)]
    spans = list(evidence.windows(1024, 512, 128))
    assert spans == [(0, 512), (384, 896), (768, 1024)]


def test_window_lengths_coverage_and_overlap():
    for size in (0, 1, 127, 128, 511, 512, 513, 1024, 5000):
        spans = list(evidence.windows(max(size, 1), 512, 128))
        assert spans[0][0] == 0
        assert spans[-1][1] == max(size, 1)
        for index, (begin, end) in enumerate(spans):
            assert end - begin <= 512
            if index:
                assert begin == spans[index - 1][1] - 128  # exactly 128 overlap
            if index == 0 or size <= 512:
                assert begin == 0


def test_first_block_is_exactly_the_tokenizer_truncation():
    tok = ToyTokenizer()
    tokens, spans, first = evidence.document_tokens(
        tok, ' '.join(str(i) for i in range(600)), 512, 128)
    assert len(tokens) == 600
    assert spans == [(0, 512), (384, 600)]
    # The frozen first chunk is the tokenizer's own 512-token truncation.
    assert first == tok(' '.join(str(i) for i in range(600)),
                        truncation=True, max_length=512)['input_ids']
    assert len(first) == 512
    assert first == list(range(512))


def test_special_tokens_count_against_the_512_budget():
    tok = ToyTokenizer(special=2)
    tokens, spans, first = evidence.document_tokens(
        tok, ' '.join(str(i) for i in range(600)), 512, 128)
    assert len(first) <= 512
    assert first[:2] == [0, 0]
    assert spans[0] == (0, 510)


def best_chunk_fixture():
    tok = ToyTokenizer()
    tokens = list(range(1200))  # three 512/128 windows
    spans = list(evidence.windows(len(tokens), 512, 128))
    first_ids = tok.build_inputs_with_special_tokens(tokens[:512])
    mapping = {}
    extra_scores = np.asarray([0.10, 0.90], dtype=np.float32)
    for chunk in (1, 2):
        begin, end = spans[chunk]
        sequence = tok.build_inputs_with_special_tokens(tokens[begin:end])
        mapping.setdefault(7, []).append(
            (chunk - 1, {'parent': 7, 'doc_id': 'd007', 'chunk': chunk,
                         'begin': begin, 'end': end,
                         'token_sha': fingerprint(sequence)}))
    scores_first = np.zeros(10, dtype=np.float32)
    scores_first[7] = 0.20
    return tok, tokens, spans, first_ids, mapping, extra_scores, scores_first


def test_best_chunk_is_the_argmax_not_the_rank_second_chunk():
    tok, tokens, spans, first_ids, mapping, extra_scores, scores_first = best_chunk_fixture()
    result = evidence.score_candidate(None, scores_first, extra_scores, mapping, 7,
                                      tokens, spans, first_ids, tok)
    assert result['best_chunk'] == 2
    assert result['best_score'] == pytest.approx(0.90)
    assert result['text_equal'] is False
    assert result['best_tokens'] == 1200 - 768  # final appended window length

    # Put the maximum on chunk 1: the answer follows the score, never a guess.
    extra_scores = np.asarray([0.90, 0.10], dtype=np.float32)
    moved = evidence.score_candidate(None, scores_first, extra_scores, mapping, 7,
                                     tokens, spans, first_ids, tok)
    assert moved['best_chunk'] == 1
    assert moved['best_score'] == pytest.approx(0.90)


def test_equal_extra_score_keeps_the_first_block():
    tok, tokens, spans, first_ids, mapping, _, scores_first = best_chunk_fixture()
    result = evidence.score_candidate(None, scores_first,
                                      np.asarray([0.20, 0.20], dtype=np.float32),
                                      mapping, 7, tokens, spans, first_ids, tok)
    assert result['best_chunk'] == 0
    assert result['best_score'] == pytest.approx(0.20)
    assert result['text_equal'] is True
    assert result['best_tokens'] == len(first_ids)


def test_best_chunk_rejects_tampered_extra_tokens():
    tok, tokens, spans, first_ids, mapping, extra_scores, scores_first = best_chunk_fixture()
    mapping[7][1][1]['token_sha'] = '0' * 64  # tamper with the winning chunk
    with pytest.raises(AssertionError):
        evidence.score_candidate(None, scores_first, extra_scores, mapping, 7,
                                 tokens, spans, first_ids, tok)


def test_load_trec_preserves_order_and_rejects_duplicates_or_gaps(tmp_path):
    good = write_trec(tmp_path / 'good.trec',
                      {'q': [(f'd{i}', float(100 - i)) for i in range(5)]})
    assert evidence.load_trec(good) == {'q': [f'd{i}' for i in range(5)]}

    duplicate = tmp_path / 'dup.trec'
    duplicate.write_text('q Q0 d1 1 5 x\nq Q0 d1 2 4 x\n')
    with pytest.raises(AssertionError):
        evidence.load_trec(duplicate)

    gap = tmp_path / 'gap.trec'
    gap.write_text('q Q0 d1 1 5 x\nq Q0 d2 3 4 x\n')
    with pytest.raises(AssertionError):
        evidence.load_trec(gap)


def test_topic_sharding_is_stable_disjoint_and_complete():
    topics = [f'topic_{i}' for i in range(200)]
    buckets = [evidence.shard_topics(topics, shard, 4) for shard in range(4)]
    assert sum(len(bucket) for bucket in buckets) == len(topics)
    assert set().union(*buckets) == set(topics)
    for shard, bucket in enumerate(buckets):
        expected = [topic for topic in topics
                    if int(hashlib.sha256(topic.encode()).hexdigest(), 16) % 4 == shard]
        assert bucket == expected
    assert evidence.shard_topics(topics, 1, 4) == evidence.shard_topics(topics, 1, 4)


def test_evidence_finalize_assembles_shards_and_rejects_duplicates(tmp_path, monkeypatch):
    base = evidence.evidence_fingerprint({'domain': 'biology', 'split': 'valid'})
    rows = [{'topic': 't1'}, {'topic': 't2'}]
    monkeypatch.setattr(evidence, 'split_rows', lambda domain, split: rows)
    folder = tmp_path / 'evidence/biology'
    folder.mkdir(parents=True)
    for index, topic in enumerate(('t1', 't2')):
        dump(folder / f'valid.part{index:02d}-of-02.json',
             {'domain': 'biology', 'split': 'valid', 'evidence_fingerprint': base,
              'topics': {topic: {'candidates': [], 'tail': []}},
              'stats': {'seconds': 1.0, 'gpu': '2', 'peak_gpu_gb': 1.0,
                        'token_counts_ref': {'path': 'x', 'sha': 'y', 'count': 1,
                                             'field': 'token_counts'},
                        'g_union': {'candidates': 0, 'added_over_n01_30': 0,
                                    'extra_model_pairs': 0},
                        'numeric': {},
                        'versions': {'torch': 'test'},
                        'model': 'diver'}})
    final = evidence.finalize({'root': tmp_path}, 'biology', 'valid', 2, base)
    assert set(final['topics']) == {'t1', 't2'}
    assert final['stats']['shards'][0]['seconds'] == 1.0

    # A duplicated topic across shards must not be silently overwritten.
    dump(folder / 'valid.part01-of-02.json',
         {'domain': 'biology', 'split': 'valid', 'evidence_fingerprint': base,
          'topics': {'t1': {'candidates': [], 'tail': []}},
          'stats': {'seconds': 1.0, 'gpu': '2', 'peak_gpu_gb': 1.0}})
    with pytest.raises(AssertionError):
        evidence.finalize({'root': tmp_path}, 'biology', 'valid', 2, base)
