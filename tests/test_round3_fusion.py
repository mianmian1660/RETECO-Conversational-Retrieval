"""Contract section 5: fusion formulas, tie rule, tail preservation, raw min-max."""
import math

import pytest

from test_round3_support import (CELLS, dump, evidence_payload, make_scores,
                                 prior_payload)

from policy import round3_fusion as fusion


def scores_descending(n=30):
    """Model score rises with n01_rank, so rL = 31 - rD."""
    return {'conv1_turn_0': {f'd{index + 1:03d}': float(index) for index in range(n)}}


def by_doc(pairs):
    return {doc: score for doc, score in pairs}


def ranked_docs(pairs):
    return [doc for doc, _ in pairs]


def test_l_ld_lo_ldo_d_do_formulas():
    tokens = [100, 200, 300, 600] * 8  # cycles through the four length cells
    evidence = evidence_payload(tokens=tokens)
    prior = prior_payload()
    scores = scores_descending()
    topic = next(iter(evidence['topics']))
    out = {variant: by_doc(fusion.rank_candidates(
        None if variant in ('D', 'DO') else scores,
        evidence, prior, variant, tiebreak=None)[topic])
        for variant in ('L', 'LD', 'LO', 'LDO', 'D', 'DO')}

    for index in range(30):
        doc = f'd{index + 1:03d}'
        r_d = index + 1
        r_l = 31 - r_d
        cell = CELLS[[100, 200, 300, 600].index(tokens[index])]
        o = prior['cells']['bright'][cell]['O']
        assert out['L'][doc] == pytest.approx(1.0 / r_l ** 2)
        assert out['LD'][doc] == pytest.approx(1.0 / (r_l * r_d))
        assert out['LO'][doc] == pytest.approx(o / r_l ** 2)
        assert out['LDO'][doc] == pytest.approx(o / (r_l * r_d))
        assert out['D'][doc] == pytest.approx(1.0 / r_d ** 2)
        assert out['DO'][doc] == pytest.approx(o / r_d ** 2)

    # D is exactly the N01 order (no model call); L is the reverse model order.
    assert ranked_docs(fusion.rank_candidates(None, evidence, prior, 'D')[topic])[:30] == \
        [f'd{i:03d}' for i in range(1, 31)]
    assert ranked_docs(fusion.rank_candidates(scores, evidence, prior, 'L')[topic])[:30] == \
        [f'd{i:03d}' for i in range(30, 0, -1)]


def test_domain_group_prior_is_used():
    evidence = evidence_payload(domain='law', tokens=[100] * 30)  # other group
    prior = prior_payload()
    topic = next(iter(evidence['topics']))
    pairs = fusion.rank_candidates(None, evidence, prior, 'D')[topic]
    assert by_doc(pairs)['d001'] == pytest.approx(1.0 / 1 ** 2)
    do = by_doc(fusion.rank_candidates(None, evidence, prior, 'DO')[topic])
    assert do['d001'] == pytest.approx(6.0)  # other/<=128


def test_tail_31_to_100_keeps_n01_order_and_100_unique():
    evidence = evidence_payload()
    prior = prior_payload()
    scores = scores_descending()
    all_sets = []
    for variant in fusion.VARIANTS:
        topic = next(iter(evidence['topics']))
        pairs = fusion.rank_candidates(scores, evidence, prior, variant)[topic]
        assert len(pairs) == 100
        assert [doc for doc, _ in pairs][30:] == [f't{r:03d}' for r in range(31, 101)]
        assert len({doc for doc, _ in pairs}) == 100
        assert set(ranked_docs(pairs)[:30]) == {f'd{i:03d}' for i in range(1, 31)}
        all_sets.append({doc for doc, _ in pairs})
    # Recall@100 set is invariant across variants (only the first 30 are reordered).
    assert all(value == all_sets[0] for value in all_sets)


def test_all_ties_use_seed42_document_permutation():
    evidence = evidence_payload()
    prior = prior_payload()
    constant = {'conv1_turn_0':
                make_scores([f'd{i:03d}' for i in range(1, 31)], 0.5)}
    first_scores = [0.5] * 30
    evidence['topics'][next(iter(evidence['topics']))]['candidates'] = [
        {**candidate, 'first_score': 0.5}
        for candidate in evidence['topics'][next(iter(evidence['topics']))]['candidates']]
    tiebreak = fusion.domain_tiebreak(evidence)
    topic = next(iter(evidence['topics']))
    pairs = fusion.rank_candidates(constant, evidence, prior, 'raw',
                                   tiebreak=tiebreak)[topic]
    front = ranked_docs(pairs)[:30]
    # Constant DIVER and constant model columns map to 0, so order is the
    # pre-declared document permutation, not retrieval rank or doc id.
    assert front == sorted(front, key=lambda doc: (tiebreak[doc], doc))
    assert front != [f'd{i:03d}' for i in range(1, 31)]


def test_tiebreak_is_label_free_and_deterministic():
    first = evidence_payload()
    second = evidence_payload()
    # Mutate everything except document identity.
    for payload in second['topics'].values():
        payload['query'] = 'a completely different query'
        payload['history'] = 'different history'
        payload['conversation'] = 'other'
        for candidate in payload['candidates']:
            candidate['first_text'] = 'different text'
            candidate['first_score'] = -999.0
            candidate['n01_rank'] = 31 - candidate['n01_rank']
    assert fusion.domain_tiebreak(first) == fusion.domain_tiebreak(second)


def test_raw_minmax_constant_column_maps_to_zero():
    evidence = evidence_payload()
    topic = next(iter(evidence['topics']))
    prior = prior_payload()
    for candidate in evidence['topics'][topic]['candidates']:
        candidate['first_score'] = 0.25  # constant DIVER column
    flat = {doc: float(index) for index, doc in
            enumerate(f'd{i:03d}' for i in range(1, 31))}
    scores = {topic: flat}
    pairs = fusion.rank_candidates(scores, evidence, prior, 'raw')[topic]
    # With the DIVER column constant, raw order is exactly the model order.
    expected = sorted(flat, key=lambda doc: (-flat[doc], doc))
    assert [doc for doc, _ in pairs][:30] == expected
    # Every front score is the min-max model value, never a constant offset.
    front = by_doc(pairs)
    assert min(front[doc] for doc in expected) == 0.0
    assert max(front[doc] for doc in expected) == 1.0


def test_minmax_helper_constant_column():
    assert fusion.minmax([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]
    assert fusion.minmax([0.0, 5.0, 10.0]) == pytest.approx([0.0, 0.5, 1.0])


def test_length_cell_boundaries():
    assert [fusion.length_cell(v) for v in (0, 128, 129, 256, 257, 512, 513)] == \
        ['<=128', '<=128', '129-256', '129-256', '257-512', '257-512', '>512']


def test_raw_is_exact_one_to_one_minmax_sum():
    evidence = evidence_payload()
    topic = next(iter(evidence['topics']))
    prior = prior_payload()
    for index, candidate in enumerate(evidence['topics'][topic]['candidates']):
        candidate['first_score'] = float(index)          # DIVER: 0..29
    scores = {topic: {f'd{i:03d}': float(2 * (i - 1)) for i in range(1, 31)}}
    pairs = by_doc(fusion.rank_candidates(scores, evidence, prior, 'raw')[topic])
    for index in range(30):
        doc = f'd{index + 1:03d}'
        # Both columns are monotone over the same 30 docs, so each min-max maps
        # to index/29 and the raw score is exactly twice that.
        assert pairs[doc] == pytest.approx(2.0 * index / 29.0)


def test_raw_uses_the_requested_diver_field():
    evidence = evidence_payload()
    topic = next(iter(evidence['topics']))
    prior = prior_payload()
    for index, candidate in enumerate(evidence['topics'][topic]['candidates']):
        candidate['first_score'] = -float(index)         # opposite order
        candidate['best_score'] = float(index)           # requested field
    constant = {topic: {f'd{i:03d}': 0.5 for i in range(1, 31)}}
    pairs = by_doc(fusion.rank_candidates(constant, evidence, prior, 'raw',
                                          diver_key='best_score')[topic])
    assert pairs['d001'] == pytest.approx(0.0)
    assert pairs['d030'] == pytest.approx(1.0)
    front = fusion.rank_candidates(constant, evidence, prior, 'raw',
                                   diver_key='best_score')[topic]
    assert [doc for doc, _ in front][:3] == ['d030', 'd029', 'd028']


def test_raw_rejects_mixed_diver_fields():
    evidence = evidence_payload()
    topic = next(iter(evidence['topics']))
    prior = prior_payload()
    for index, candidate in enumerate(evidence['topics'][topic]['candidates']):
        candidate['best_score'] = float(index)
        candidate['first_score'] = float(100 + index)
    evidence['topics'][topic]['candidates'][5]['best_score'] = None
    scores = {topic: {f'd{i:03d}': 0.5 for i in range(1, 31)}}
    with pytest.raises(KeyError):
        fusion.rank_candidates(scores, evidence, prior, 'raw',
                               diver_key='best_score')


def test_model_ties_use_the_domain_permutation_not_doc_order():
    evidence = evidence_payload()
    prior = prior_payload()
    topic = next(iter(evidence['topics']))
    scores = {topic: {f'd{i:03d}': 0.25 for i in range(1, 31)}}
    tiebreak = fusion.domain_tiebreak(evidence)
    front = [doc for doc, _ in fusion.rank_candidates(
        scores, evidence, prior, 'L', tiebreak=tiebreak)[topic]][:30]
    assert front == sorted(front, key=lambda doc: (tiebreak[doc], doc))
    assert front != [f'd{i:03d}' for i in range(1, 31)]
    # Repeated calls are byte-for-byte deterministic.
    again = [doc for doc, _ in fusion.rank_candidates(
        scores, evidence, prior, 'L', tiebreak=tiebreak)[topic]][:30]
    assert again == front


def test_attach_tokens_prefers_untruncated_index_and_rejects_ambiguous_512(tmp_path):
    evidence = evidence_payload(tokens=[300] * 30)
    topic = next(iter(evidence['topics']))
    for candidate in evidence['topics'][topic]['candidates']:
        candidate.pop('tokens', None)
        candidate.pop('full_tokens', None)
        candidate['first_tokens'] = 300
    domain = evidence['domain']
    dump(tmp_path / 'sweep' / domain / 'encodings/diver/ids.json',
         [c['doc_id'] for c in evidence['topics'][topic]['candidates']])
    dump(tmp_path / 'index/indexes' / domain / 'complete.json',
         {'token_counts': [600] * 30})
    fusion.attach_tokens(evidence, tmp_path / 'sweep', tmp_path / 'index')
    assert all(c['tokens'] == 600 for c in evidence['topics'][topic]['candidates'])

    # With no published index, first_tokens==512 is ambiguous and must fail.
    ambiguous = evidence_payload(tokens=[512] * 30)
    for candidate in ambiguous['topics'][next(iter(ambiguous['topics']))]['candidates']:
        candidate.pop('tokens', None)
        candidate.pop('full_tokens', None)
        candidate['first_tokens'] = 512
    with pytest.raises(ValueError, match='ambiguous'):
        fusion.attach_tokens(ambiguous, tmp_path / 'missing', tmp_path / 'missing')


def test_invalid_candidate_structures_are_rejected():
    evidence = evidence_payload()
    topic = next(iter(evidence['topics']))
    prior = prior_payload()
    scores = scores_descending()

    short = evidence_payload()
    short['topics'][topic]['candidates'] = short['topics'][topic]['candidates'][:29]
    with pytest.raises(ValueError):
        fusion.rank_candidates(scores, short, prior, 'L')

    duplicate = evidence_payload()
    duplicate['topics'][topic]['candidates'][1]['doc_id'] = 'd001'
    with pytest.raises(ValueError):
        fusion.rank_candidates(scores, duplicate, prior, 'L')

    bad_rank = evidence_payload()
    bad_rank['topics'][topic]['candidates'][0]['n01_rank'] = 2
    with pytest.raises(ValueError):
        fusion.rank_candidates(scores, bad_rank, prior, 'L')

    short_tail = evidence_payload()
    short_tail['topics'][topic]['tail'] = short_tail['topics'][topic]['tail'][:-1]
    with pytest.raises(ValueError):
        fusion.rank_candidates(scores, short_tail, prior, 'L')

    with pytest.raises(KeyError):
        fusion.rank_candidates({'wrong': {}}, evidence, prior, 'L')
    with pytest.raises(ValueError):
        fusion.rank_candidates(scores, evidence, prior, 'nope')
    uncovered = prior_payload()
    uncovered['groups'] = {'bright': ['hardware'], 'other': ['law']}
    with pytest.raises(KeyError):
        fusion.rank_candidates(None, evidence, uncovered, 'DO')
