"""独立复核主结果：从 TREC 文件和完整 qrels 重算每个策略的指标。

这不是复用 src/policy/final.py 内部算出的数，而是另起一条路径：
读回它写出的 run_<策略>_selected.trec，用 pytrec_eval 按完整 qrels 分母重算，
再和 final_results.json 里的记录逐项比对，差值必须小于 1e-12。
这样能挡住“汇总脚本自己算错自己”的错误。

产出：<root>/metric_audit.json

用法：
    python src/evaluation/metrics.py --root runs/final/dev
"""

import sys
import argparse
import json
from pathlib import Path

import pytrec_eval
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = ('ndcg_cut_10', 'recall_100')


def load_qrels(domain):
    """读 dev qrels，返回 {话题: {文档: 相关度}}。"""
    path = Path.home() / 'datasets/reteco/track2_recor' / domain / 'qrels_dev.txt'
    qrels = {}
    for line in path.read_text().splitlines():
        topic, _, doc, relevance = line.split()
        qrels.setdefault(topic, {})[doc] = int(relevance)
    return qrels


def load_run(path):
    """读回一个 TREC run，返回 {话题: {文档: 分数}}。"""
    run = {}
    for line in path.read_text().splitlines():
        topic, _, doc, _, score, _ = line.split()
        assert doc not in run.setdefault(topic, {}), f'{path}: 话题 {topic} 内文档 {doc} 重复'
        run[topic][doc] = float(score)
    return run


def main():
    parser = argparse.ArgumentParser(description='用完整 qrels 独立复算并核对主结果指标。')
    parser.add_argument('--root', type=Path, required=True, help='src/policy/final.py 的 dev 产物目录')
    args = parser.parse_args()

    report = json.loads((args.root / 'final_results.json').read_text())
    audited = 0
    largest = 0.0

    for domain, strategies in report['domains'].items():
        qrels = load_qrels(domain)
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(METRICS))

        for name, expected in strategies.items():
            if name == 'random_mean':
                continue  # 它是另一种策略的汇总值，不对应独立 run 文件

            run = load_run(args.root / domain / f'run_{name}_selected.trec')
            assert set(run) == set(qrels), f'{domain}/{name}: 话题集合与 qrels 不一致'

            scores = evaluator.evaluate(run)
            for metric in METRICS:
                # 宏平均口径：先按完整 qrels 分母算每话题，再对话题取均值。
                actual = sum(scores.get(topic, {}).get(metric, 0.0) for topic in qrels) / len(qrels)
                delta = abs(actual - expected[metric])
                largest = max(largest, delta)
                assert delta < 1e-12, (domain, name, metric, actual, expected[metric])
            audited += 1

    result = {
        'runs_audited': audited,
        'max_absolute_metric_difference': largest,
        'full_qrels_denominator': True,
    }
    (args.root / 'metric_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
