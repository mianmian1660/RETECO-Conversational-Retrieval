"""Contract section 5: eight fit cells, O=(P+1)/(U+1), domain groups."""
import pytest

from test_round3_support import dump

from policy import round3_prior as prior


def test_length_cell_boundaries():
    assert [prior.cell_of(v) for v in (0, 128, 129, 256, 257, 512, 513)] == \
        ['<=128', '<=128', '129-256', '129-256', '257-512', '257-512', '>512']


def test_domain_groups_are_the_six_plus_five_split():
    for domain in prior.BRIGHT:
        assert prior.group_of(domain) == 'bright'
    for domain in prior.OTHER:
        assert prior.group_of(domain) == 'other'
    with pytest.raises(AssertionError):
        prior.group_of('not_a_domain')
    assert set(prior.BRIGHT) | set(prior.OTHER) == set(
        ['biology', 'earth_science', 'economics', 'psychology', 'robotics',
         'sustainable_living', 'drones', 'hardware', 'law', 'medicalsciences',
         'politics'])


def test_eight_cell_counts_and_ratio_formula():
    raw = {cell: [10 * (index + 1), index] for index, cell in enumerate(prior.CELLS)}
    summary = prior.summarize(raw)
    assert set(summary) == set(prior.CELLS)
    for index, cell in enumerate(prior.CELLS):
        total, positive = raw[cell]
        assert summary[cell]['P'] == positive
        assert summary[cell]['U'] == total - positive
        assert summary[cell]['O'] == pytest.approx((positive + 1.0) /
                                                   (total - positive + 1.0))
    assert prior.ratio(0, 0) == 1.0
    assert prior.ratio(2, 3) == pytest.approx(0.75)


def test_domain_group_cancellation_and_leave_one_domain_out_math():
    """Merging groups (cancel) and removing one domain both keep O=(P+1)/(U+1)."""
    raw = {'bright': {cell: [10, 2] for cell in prior.CELLS},
           'other': {cell: [5, 1] for cell in prior.CELLS}}
    merged = prior.summarize({cell: [raw['bright'][cell][0] + raw['other'][cell][0],
                                     raw['bright'][cell][1] + raw['other'][cell][1]]
                              for cell in prior.CELLS})
    for cell in prior.CELLS:
        assert merged[cell]['U'] == 12 and merged[cell]['P'] == 3
        assert merged[cell]['O'] == pytest.approx(4.0 / 13.0)

    # Leave one bright domain out: its contribution is subtracted only from
    # its own group; the other group is untouched.
    contribution = {cell: [10, 2] for cell in prior.CELLS}
    held = {group: {cell: [raw[group][cell][0] -
                           (contribution[cell][0] if group == 'bright' else 0),
                           raw[group][cell][1] -
                           (contribution[cell][1] if group == 'bright' else 0)]
                    for cell in prior.CELLS}
            for group in ('bright', 'other')}
    bright_left = prior.summarize(held['bright'])
    other_left = prior.summarize(held['other'])
    for cell in prior.CELLS:
        assert bright_left[cell]['P'] == 0 and bright_left[cell]['U'] == 0
        assert bright_left[cell]['O'] == 1.0
        assert other_left[cell]['O'] == pytest.approx((1 + 1.0) / (5 - 1 + 1.0))


def test_collect_counts_from_fit_candidates(tmp_path, monkeypatch):
    domains = ['biology', 'law']
    rows = {domain: [{'topic': f'{domain}_t', 'conversation': f'{domain}_c'}]
            for domain in domains}
    docs = {domain: [f'{domain}_d{index:02d}' for index in range(30)]
            for domain in domains}
    counts = {domain: {doc: (100, 200, 300, 600)[index % 4]
                       for index, doc in enumerate(docs[domain])}
              for domain in domains}
    labels = {domain: {f'{domain}_t': {docs[domain][0]: 1, docs[domain][1]: 1}}
              for domain in domains}

    for domain in domains:
        (tmp_path / 'data' / domain).mkdir(parents=True)
        (tmp_path / 'data' / domain / 'qrels_train.txt').write_text(
            f'{domain}_t 0 {docs[domain][0]} 1\n')
        # source_sha hashes these read-only inputs directly.
        dump(tmp_path / 'fit' / domain / 'fit/baseline.trec', {})
        dump(tmp_path / 'sweep' / domain / 'encodings/diver/ids.json',
             docs[domain])
        dump(tmp_path / 'index' / domain / 'indexes/complete.json',
             {'token_counts': [counts[domain][doc] for doc in docs[domain]]})

    monkeypatch.setattr(prior, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(prior, 'queries', lambda domain, split: rows[domain])
    monkeypatch.setattr(prior, 'partition',
                        lambda rows_, seed, fraction: {'train': [r['topic'] for r in rows_]})
    monkeypatch.setattr(prior, 'config', lambda: {'validation_fraction': 0.2})
    monkeypatch.setattr(prior, 'fit_run',
                        lambda domain, fit_topics, root: {f'{domain}_t': docs[domain]})
    monkeypatch.setattr(prior, 'token_counts',
                        lambda domain, sweep_root, index_root: counts[domain])
    monkeypatch.setattr(prior, 'judgments', lambda domain, split: labels[domain])

    raw, per_domain, source_sha, pairs = prior.collect(
        domains, tmp_path / 'fit', tmp_path / 'sweep', tmp_path / 'index', 42)

    assert pairs == 60
    # 30 docs per group, lengths cycle 100/200/300/600 => cells 8/8/7/7.
    for group in ('bright', 'other'):
        assert {cell: raw[group][cell][0] for cell in prior.CELLS} == \
            {'<=128': 8, '129-256': 8, '257-512': 7, '>512': 7}
        # Only the first two documents (cells <=128 and 129-256) are relevant.
        assert {cell: raw[group][cell][1] for cell in prior.CELLS} == \
            {'<=128': 1, '129-256': 1, '257-512': 0, '>512': 0}
    assert per_domain['biology']['group'] == 'bright'
    assert per_domain['law']['group'] == 'other'
    assert set(source_sha) == set(domains)
    assert all('fit_run' in value for value in source_sha.values())
