"""验证 src/policy/final.py 的预算取整，以及 dev 标签无法反向影响选择结果。

第二个测试是整套实验最关键的一条不变量：把 dev 上“改写是否更好”的标签
整个翻过来，选择清单必须一模一样。如果选择清单变了，说明 dev 结果
参与了决策，主结果就不能再声称是冻结后的一次性评测。

同时检查产物是否自洽：选择清单、run 文件、宏平均计数三者要互相对得上。
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DOMAINS = ['biology', 'medicalsciences']
DEV_TOPICS = 5          # 每域 5 轮，floor(5/2)=2 次调用


def make_rows(count):
    """合成特征表：奇数轮改写更好，偶数轮改写更差。"""
    return [
        {
            'topic': str(index),
            'conversation': str(index),
            'features': [index + 1, 0.1, index % 2, index, 0.5],
            'parse_ok': True,
            'current': {'ndcg_cut_10': 0.1, 'recall_100': 0.1},
            'history': {'ndcg_cut_10': 0.4, 'recall_100': 0.5},
            'rewrite': {'ndcg_cut_10': 0.8 if index % 2 else 0.2, 'recall_100': 0.6},
        }
        for index in range(count)
    ]


class FinalPolicyTest(unittest.TestCase):
    def test_no_dev_label_selection_leak_and_artifact_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, dev = root / 'train', root / 'dev'
            dev.mkdir()
            freeze = root / 'freeze.json'
            freeze.write_text(json.dumps({'route': 'selective_rewrite', 'domains': DOMAINS}))

            for domain in DOMAINS:
                (train / domain).mkdir(parents=True)
                (dev / domain).mkdir()
                (train / domain / 'features.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in make_rows(8)))
                (dev / domain / 'features.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in make_rows(DEV_TOPICS)))

                # 三套候选排序各只有一个文档，方便断言“选谁就出谁”
                official = dev / 'official/track2_recor' / domain
                official.mkdir(parents=True)
                runs = [
                    (official / 'run_2a_dev.trec', 'a'),
                    (official / 'run_2a_hist_dev.trec', 'b'),
                    (dev / domain / 'run_rewrite_dev.trec', 'c'),
                ]
                for path, doc in runs:
                    path.write_text(''.join(
                        f'{index} Q0 {doc} 1 1.0 test\n' for index in range(DEV_TOPICS)))

            command = [sys.executable, 'src/policy/final.py', '--train', str(train),
                       '--dev', str(dev), '--freeze', str(freeze)]

            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            report = json.loads((dev / 'final_results.json').read_text())

            # 两域各 floor(5/2)=2 次调用，合计 4 次、比例 0.4
            self.assertEqual(report['macro']['logistic']['calls'], 4)
            self.assertEqual(report['macro']['logistic']['global_call_ratio'], 0.4)

            original = {domain: (dev / domain / 'logistic.choices.json').read_text()
                        for domain in DOMAINS}
            for domain in DOMAINS:
                selected = json.loads(original[domain])
                self.assertEqual(sum(value == 'rewrite' for value in selected.values()), 2)

                # run 文件必须覆盖选择清单里的每个话题，且文档与选择一致
                run = (dev / domain / 'run_logistic_selected.trec').read_text().splitlines()
                self.assertEqual({line.split()[0] for line in run}, set(selected))
                for line in run:
                    topic, _, doc, *_ = line.split()
                    self.assertEqual(doc, 'c' if selected[topic] == 'rewrite' else 'b')

                # 把 dev 标签整体翻转，制造“结论完全相反”的 dev
                rows = [json.loads(line) for line in
                        (dev / domain / 'features.jsonl').read_text().splitlines()]
                for row in rows:
                    row['rewrite']['ndcg_cut_10'] = 1 - row['rewrite']['ndcg_cut_10']
                (dev / domain / 'features.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in rows))

            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)

            # 关键断言：选择清单必须逐字节不变
            self.assertEqual(
                original,
                {domain: (dev / domain / 'logistic.choices.json').read_text()
                 for domain in DOMAINS},
            )


if __name__ == '__main__':
    unittest.main()
