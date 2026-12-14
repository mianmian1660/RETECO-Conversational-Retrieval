"""在全部官方 train 上拟合冻结策略，再一次性给 dev 打分。

与 src/common/selection.py 的分工：
- src/common/selection.py 在 train 内部验证上做路线选择（可以反复看）；
- 本脚本只读冻结配置，拟合完直接把 dev 打完，不接受任何调参参数，
  因此 dev 结果不会反过来影响模型。唯一输入是 --freeze 指定的配置。

产出（都落在 --dev 目录）：
    logistic.joblib / ablation.joblib       拟合好的模型
    <策略>.choices.json                     每轮选择改写还是沿用历史
    run_<策略>_selected.trec                该策略拼出的提交文件
    final_results.json                      逐域指标与宏平均

用法：
    python src/policy/final.py \
        --train runs/expanded/train --dev runs/final/dev --freeze configs/frozen_selective.json
"""

import sys
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.selection import pick

METRICS = ('ndcg_cut_10', 'recall_100')
RANDOM_SEEDS = range(10)
LOGISTIC_COLUMNS = list(range(5))
ABLATION_COLUMNS = [0, 1]
CONFIDENCE_COLUMN = 1

# 三个候选排序文件：当前追问、全历史、全部改写。
RANKING_FILES = {
    'current': ('official/track2_recor/{domain}/run_2a_dev.trec', 'current'),
    'history': ('official/track2_recor/{domain}/run_2a_hist_dev.trec', 'history'),
    'rewrite': ('{domain}/run_rewrite_dev.trec', 'history'),
}


def parse_args():
    parser = argparse.ArgumentParser(description='在官方 train 上拟合冻结策略，并给 dev 打分。')
    parser.add_argument('--train', type=Path, required=True, help='train 产物根目录')
    parser.add_argument('--dev', type=Path, required=True, help='dev 产物与输出目录')
    parser.add_argument('--freeze', type=Path, required=True, help='冻结配置')
    return parser.parse_args()


def load_rows(root, domain):
    """读一个域的调用前特征表。"""
    return [json.loads(line) for line in (root / domain / 'features.jsonl').read_text().splitlines()]


def fit_and_save(train, labels, seed, dev):
    """拟合完整 LR 与去对话特征消融，并把模型落盘供计时脚本复用。"""
    models = {}
    for name, columns in (('logistic', LOGISTIC_COLUMNS), ('ablation', ABLATION_COLUMNS)):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=seed, max_iter=1000),
        )
        model.fit([[row['features'][i] for i in columns] for row in train], labels)
        joblib.dump(model, dev / f'{name}.joblib')
        models[name] = (model, columns)
    return models


def build_choices(rows, models, budget):
    """每个策略在这批 dev 轮次上要改写哪些位置。"""
    count = len(rows)
    choices = {
        'current': set(),
        'history': set(),
        'rewrite': set(range(count)),
        'confidence': pick([-row['features'][CONFIDENCE_COLUMN] for row in rows], budget),
    }
    for seed in RANDOM_SEEDS:
        choices[f'random_{seed}'] = set(
            np.random.default_rng(seed).choice(count, budget, replace=False).tolist())
    for name, (model, columns) in models.items():
        matrix = [[row['features'][i] for i in columns] for row in rows]
        choices[name] = pick(model.predict_proba(matrix)[:, 1], budget)
    return choices


def load_rankings(dev, domain, topics):
    """读回三套候选排序；行按话题分组保存，便于原样拼装提交文件。"""
    rankings = {}
    for name, (template, _) in RANKING_FILES.items():
        path = dev / template.format(domain=domain)
        grouped = {}
        for line in path.read_text().splitlines():
            grouped.setdefault(line.split()[0], []).append(line)
        assert set(grouped) == set(topics), f'{path}: 话题集合与特征表不一致'
        rankings[name] = grouped
    return rankings


def write_selected_run(dev, domain, rows, name, selected, rankings):
    """按每轮的选择把两套排序拼成一条提交文件，并把 tag 换成策略名。"""
    path = dev / domain / f'run_{name}_selected.trec'
    with path.open('w') as handle:
        for row in rows:
            topic = row['topic']
            for line in rankings[selected[topic]][topic]:
                fields = line.split()
                fields[-1] = name
                handle.write(' '.join(fields) + '\n')


def score_domain(rows, choices, rankings, dev, domain):
    """给一个域算出所有策略的指标，并写出选择清单与提交文件。"""
    count = len(rows)
    metrics = {}

    for name, chosen in choices.items():
        # 未被选中的轮次沿用该策略的兜底排序：current 用当前追问，其余用全历史。
        fallback = RANKING_FILES[name][1] if name in RANKING_FILES else 'history'
        metrics[name] = {
            metric: float(np.mean([rows[i]['rewrite' if i in chosen else fallback][metric]
                                   for i in range(count)]))
            for metric in METRICS
        }
        metrics[name].update(
            topics=count,
            calls=len(chosen),
            call_ratio=len(chosen) / count,
            parse_failures=sum(not rows[i]['parse_ok'] for i in chosen),
        )

        selected = {row['topic']: ('rewrite' if i in chosen else fallback)
                    for i, row in enumerate(rows)}
        (dev / domain / f'{name}.choices.json').write_text(json.dumps(selected))
        write_selected_run(dev, domain, rows, name, selected, rankings)

    # 10 个随机种子加一条均值，方便表里只占一行。
    metrics['random_mean'] = {
        metric: float(np.mean([metrics[f'random_{seed}'][metric] for seed in RANDOM_SEEDS]))
        for metric in ('ndcg_cut_10', 'recall_100', 'topics', 'calls', 'call_ratio', 'parse_failures')
    }
    metrics['random_mean']['ndcg_std'] = float(
        np.std([metrics[f'random_{seed}']['ndcg_cut_10'] for seed in RANDOM_SEEDS]))
    return metrics


def main():
    args = parse_args()
    freeze = json.loads(args.freeze.read_text())
    assert freeze['route'] == 'selective_rewrite', '冻结配置的路线不是选择性改写'
    config = json.loads(Path('configs/selective.json').read_text())
    domains = freeze['domains']

    # 训练集：冻结配置里的全部域，只用特征 + 标签，不碰 dev。
    train = [row for domain in domains for row in load_rows(args.train, domain)]
    labels = [row['rewrite']['ndcg_cut_10'] > row['history']['ndcg_cut_10'] for row in train]
    assert len(set(labels)) == 2, '训练标签只有一类，逻辑回归无法拟合'

    # 拟合耗时单独记：它属于一次性成本，不该算进逐轮延迟。
    fit_start = time.perf_counter()
    models = fit_and_save(train, labels, config['seed'], args.dev)
    fit_seconds = time.perf_counter() - fit_start

    replay_start = time.perf_counter()
    report = {
        'policy_code_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'fit_seconds': fit_seconds,
        'freeze_sha256': hashlib.sha256(args.freeze.read_bytes()).hexdigest(),
        'domains': {},
        'train_topics': len(train),
        'train_positive': sum(labels),
    }

    for domain in domains:
        rows = load_rows(args.dev, domain)
        choices = build_choices(rows, models, len(rows) // 2)
        rankings = load_rankings(args.dev, domain, {row['topic'] for row in rows})
        report['domains'][domain] = score_domain(rows, choices, rankings, args.dev, domain)

    # 宏平均：指标按域等权，计数类按域求和。
    report['macro'] = {
        name: {
            metric: float(np.mean([domain_metrics[name][metric]
                                   for domain_metrics in report['domains'].values()]))
            for metric in ('ndcg_cut_10', 'recall_100', 'call_ratio')
        }
        for name in next(iter(report['domains'].values()))
    }
    for name in report['macro']:
        report['macro'][name].update({
            metric: sum(domain_metrics[name][metric]
                        for domain_metrics in report['domains'].values())
            for metric in ('topics', 'calls', 'parse_failures')
        })
    report['macro']['random_mean']['ndcg_std'] = float(
        np.std([report['macro'][f'random_{seed}']['ndcg_cut_10'] for seed in RANDOM_SEEDS]))
    for metrics in report['macro'].values():
        metrics['global_call_ratio'] = metrics['calls'] / metrics['topics']

    # 这一步只是把缓存的排序拼回文件，不含生成，单独计时以便和生成成本区分。
    report['cache_replay_seconds'] = time.perf_counter() - replay_start

    (args.dev / 'final_results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['macro'], indent=2))


if __name__ == '__main__':
    main()
