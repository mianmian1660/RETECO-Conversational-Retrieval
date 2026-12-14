"""回归测试：旧score锚点与本轮rank协议必须分别核验，不能混淆。"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation.audit import original_score_metrics, score_run


class BaselineTieProtocolTest(unittest.TestCase):
    def test_original_score_tie_changes_relevant_alias_rank(self):
        # 两个内容相同的alias在真实数据中会有相同分数，但qrels只标其中一个ID。
        run = {'q': [('a_relevant_alias', 91.941826), ('z_unjudged_alias', 91.941826)]}
        gold = {'q': {'a_relevant_alias': 1}}
        canonical = score_run(run, gold)
        original, ordered, difference = original_score_metrics(run, gold)
        self.assertEqual(ordered['q'][0][0], 'z_unjudged_alias')
        self.assertEqual(canonical['q']['ndcg_cut_10'], 1.)
        self.assertAlmostEqual(original['q']['ndcg_cut_10'], .6309297535714575)
        self.assertEqual(canonical['q']['mrr_100'], 1.)
        self.assertEqual(original['q']['mrr_100'], .5)
        self.assertEqual(canonical['q']['recall_100'], original['q']['recall_100'])
        self.assertLess(difference, 1e-12)

    def test_no_tie_same_protocol_metrics(self):
        run = {'q': [('z_unjudged', 2.), ('a_relevant', 1.)]}
        gold = {'q': {'a_relevant': 1}}
        original, _, _ = original_score_metrics(run, gold)
        for metric, value in score_run(run, gold)['q'].items():
            self.assertAlmostEqual(original['q'][metric], value)


if __name__ == '__main__':
    unittest.main()
