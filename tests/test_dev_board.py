"""合成测试，不访问实验数据、模型或网络。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import leaderboard as board
from evaluation import score_dev


def sample():
    domains = {name: {'turns': 78, **dict.fromkeys(board.METRICS, i / 10)}
               for i, name in enumerate(board.DOMAINS)}
    return dict(protocol=board.PROTOCOL, revision=board.MANIFEST['revision'], author='alice',
                experiment='test-1', method='Example', commit='a'*40, seed=42,
                config_sha256='b'*64, run_sha256='c'*64, hardware='CPU',
                domains=domains, macro=board.macro(domains))


class TestDevBoard(unittest.TestCase):
    def test_display_names_are_scoped_to_member_and_experiment(self):
        record = dict(sample(), author='mianmian1660', experiment='n01-central-v1',
                      method='DIVER + MaxP')
        self.assertIn('全文分块', board.display_name(record))
        self.assertEqual(record['method'], 'DIVER + MaxP')
        self.assertEqual(board.display_name(dict(record, author='alice')), record['method'])
        self.assertEqual(board.display_name(dict(record, experiment='another')), record['method'])
        names = board.METHOD_NAMES['mianmian1660']
        self.assertEqual(len(names), len(set(names.values())))
        for experiment in names:
            title = board.display_name(dict(record, experiment=experiment))
            self.assertNotRegex(title, r'\b[MN]\d{2}\b')

    def test_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'benchmark_dev.json').write_text('[{"id":"x","turns":[{"turn_id":1}]}]')
            (root / 'documents.jsonl').write_text(''.join(
                json.dumps({'doc_id': str(i)}) + '\n' for i in range(1, 101)))
            (root / 'qrels_dev.txt').write_text('x_turn_1 0 2 1\nx_turn_1 0 missing 1\n')
            hashes = {p.name: score_dev.digest(p, p.suffix != '.jsonl') for p in root.iterdir()}
            docs, qrels = score_dev.references(root, hashes)
            path = root / 'result.trec'
            rows = [f'x_turn_1 Q0 {i} {i} {101-i} test\n' for i in range(1, 101)]
            path.write_text(''.join(rows))
            result = score_dev.score(path, docs, qrels)
            self.assertAlmostEqual(result['ndcg@10'], 0.63092975357)
            self.assertEqual(result['recall@100'], 1)
            self.assertEqual(result['mrr@100'], 0.5)
            for first in ['', 'x_turn_1 Q0 2 1 100 test\n', 'x_turn_1 Q0 1 1 99 test\n',
                          'x_turn_1 Q0 1 1 nan test\n', 'x_turn_1 Q0 missing 1 100 test\n']:
                path.write_text(first + ''.join(rows[1:]))
                with self.assertRaises(ValueError):
                    score_dev.score(path, docs, qrels)
            (root / 'qrels_dev.txt').write_text('')
            with self.assertRaises(ValueError):
                score_dev.references(root, hashes)

    def test_invalid(self):
        for change in [lambda r: r['domains'].pop('biology'),
                       lambda r: r['domains']['biology'].update(turns=79),
                       lambda r: r['macro'].update({'ndcg@10': 0.7}),
                       lambda r: r.update(method='[link](example)'),
                       lambda r: r.update(revision='wrong'),
                       lambda r: r['macro'].update({'mrr@100': float('nan')}),
                       lambda r: r.update(seed=True)]:
            r = sample()
            change(r)
            with self.assertRaises(ValueError):
                board.validate(r)

    def test_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = sample()
            path = root / board.validate(r)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(r))
            self.assertEqual(board.load_records(root), [r])
            path.write_text('{"a":0,"a":1}')
            with self.assertRaisesRegex(ValueError, '重复'):
                board.load_records(root)

    def test_pr(self):
        change = 'A\0leaderboard/submissions/alice/test-1.json\0'
        code = 'M\0README.md\0'
        board.check_changes(change, 'Alice')
        board.check_changes(code, 'Alice')
        for diff in [change + code, change * 2, 'M' + change[1:], 'D' + change[1:],
                     change.replace('alice', 'bob')]:
            with self.assertRaises(ValueError):
                board.check_changes(diff, 'Alice')

    def test_order(self):
        a = sample()
        b = dict(a, author='bob')
        c = sample()
        c['author'] = 'charlie'
        c['domains']['biology']['ndcg@10'] = 1.
        c['macro'] = board.macro(c['domains'])
        rows = board.render([b, a, c]).splitlines()[-3:]
        for prompt, row in zip(['1 | charlie', '2 | alice', '2 | bob'], rows):
            self.assertIn(prompt, row)
