"""Shared synthetic builders for the round-three contract tests.

Only test-local helpers live here; production code is never imported for its
side effects at module import time.
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'
REPO = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CELLS = ('<=128', '129-256', '257-512', '>512')
BRIGHT = ('biology', 'earth_science', 'economics', 'psychology', 'robotics',
          'sustainable_living')
OTHER = ('drones', 'hardware', 'law', 'medicalsciences', 'politics')


def prior_payload(cells=None):
    """A prior.json-shaped object with distinct ratios per group/cell."""
    cells = cells or {}
    values = {
        'bright': {'<=128': 2.0, '129-256': 3.0, '257-512': 4.0, '>512': 5.0},
        'other': {'<=128': 6.0, '129-256': 7.0, '257-512': 8.0, '>512': 9.0},
    }
    values.update(cells)
    return {
        'schema': 'round3-prior-v1',
        'groups': {'bright': list(BRIGHT), 'other': list(OTHER)},
        'cells': {group: {cell: {'P': 0, 'U': 0, 'O': values[group][cell]}
                          for cell in CELLS} for group in ('bright', 'other')},
    }


def evidence_payload(domain='biology', topic='conv1_turn_0', n=30,
                     tail_start=31, first_scores=None, tokens=None):
    """Evidence object with exactly n main candidates and a 70-document tail."""
    candidates = []
    for index in range(n):
        doc = f'd{index + 1:03d}'
        count = tokens[index] if tokens else 100 + index
        record = {'doc_id': doc, 'n01_rank': index + 1, 'diver_rank': index + 1,
                  'bm25_rank': None, 'first_text': f'text {doc}',
                  'first_tokens': min(count, 512), 'full_tokens': count,
                  'tokens': count}
        if first_scores is not None:
            record['first_score'] = first_scores[index]
        candidates.append(record)
    tail = [[f't{rank:03d}', rank] for rank in range(tail_start, tail_start + 70)]
    return {'schema': 'round3-evidence-v1', 'domain': domain, 'split': 'valid',
            'topics': {topic: {'query': 'q', 'history': '', 'conversation': 'conv1',
                               'depth': 0, 'candidates': candidates, 'tail': tail}}}


def make_scores(docs, value=1.0):
    return {doc: value for doc in docs}


class ToyTokenizer:
    """Sentence-piece stand-in: one token per integer, no special tokens."""

    def __init__(self, special=0):
        self.special = special

    def encode(self, text, add_special_tokens=False):
        if isinstance(text, str):
            return [int(piece) for piece in text.split()]
        return list(text)

    def num_special_tokens_to_add(self, pair=False):
        return self.special

    def build_inputs_with_special_tokens(self, tokens):
        return [0] * self.special + list(tokens)

    def __call__(self, text, truncation=True, max_length=512):
        tokens = self.encode(text)
        ids = self.build_inputs_with_special_tokens(tokens)[:max_length]
        return {'input_ids': ids}

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(str(value) for value in ids)


def write_trec(path, run):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for topic, pairs in run.items():
        for rank, (doc, score) in enumerate(pairs, 1):
            lines.append(f'{topic} Q0 {doc} {rank} {score} test')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    return path
