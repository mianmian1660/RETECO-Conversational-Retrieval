"""在合成数据上验证 src/common/selection.py 的预算、对话级留出和 oracle 上界。

这三条是整套实验的地基，任何一条被破坏，后面所有数字都不成立：
1. 预算必须是每域 floor(n/2)，不能多也不能少；
2. 训练/验证必须按“完整对话”切分，同一对话的轮次不能跨集合；
3. oracle 是同一预算下的上界，任何真实策略都不该超过它。
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DOMAINS = ('biology', 'medicalsciences')
CONVERSATIONS = 10
TURNS_PER_CONVERSATION = 3
NO_CALL_STRATEGIES = ('current', 'history', 'rewrite', 'random')


def make_rows():
    """构造两域各 30 轮、标签正负交替的合成观测。"""
    def score(value):
        return {'ndcg_cut_10': value, 'recall_100': value}

    rows = []
    for conversation in range(CONVERSATIONS):
        for turn in range(TURNS_PER_CONVERSATION):
            positive = (conversation + turn) % 2 == 0
            rows.append({
                'topic': f'{conversation}_turn_{turn}',
                'conversation': str(conversation),
                'features': [10, 0.1, int(positive), turn, 0.5],
                'parse_ok': True,
                'current': score(0.1),
                'history': score(0.4),
                'rewrite': score(0.8 if positive else 0.2),
            })
    return rows


class PolicyTest(unittest.TestCase):
    def test_holdout_budget_and_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for domain in DOMAINS:
                (root / domain).mkdir()
                (root / domain / 'features.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in make_rows()))

            subprocess.run(
                [sys.executable, 'src/common/selection.py', '--root', str(root)],
                check=True, stdout=subprocess.DEVNULL,
            )
            result = json.loads((root / 'policy_results.json').read_text())

            for domain, payload in result['domains'].items():
                split = result['splits'][domain]
                # 训练与验证的对话不能有交集
                self.assertFalse(set(split['train']) & set(split['validation']))
                # 10 段对话按 20% 留出，向上取整得到 2 段
                self.assertEqual(len(split['validation']), 2)

                metrics = payload['metrics']
                for strategy, stat in metrics.items():
                    # 除四个“非选择型”策略外，其余都必须严格用掉一半预算
                    if strategy not in NO_CALL_STRATEGIES:
                        self.assertEqual(stat['calls'], 3)
                    if strategy != 'oracle':
                        self.assertGreaterEqual(
                            metrics['oracle']['ndcg_cut_10'], stat['ndcg_cut_10'])

            # 两域共 60 轮，标签 24 正 24 负
            self.assertEqual(sum(result['train_labels'].values()), 48)


if __name__ == '__main__':
    unittest.main()
