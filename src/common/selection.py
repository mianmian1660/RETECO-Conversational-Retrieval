"""在 train 的内部验证上拟合并评估同预算策略。

这是“方案冻结前”的探索入口：只看 train，按完整对话切出内部验证集，
把每条改写路线（当前追问 / 全历史 / 全部改写 / 随机 / 低置信度 / LR / 消融）
在同一预算 floor(n/2) 下比较，用来判断选择性改写这条路线是否值得扩跑到 11 域。

输入：<root>/<域>/features.jsonl，每行至少包含
    topic, conversation, features[5], current/history/rewrite 三套指标, parse_ok
    特征只由调用前的信息构成（长度、分差、指代词、对话深度、前十重合度），
    改写文本本身不进入特征。

产出：<root>/policy_results.json（同时把宏平均打到 stdout）

用法：
    python src/common/selection.py --root runs/pilot
    python src/common/selection.py --root runs/expanded/train --domains biology law
"""

import sys
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = ('ndcg_cut_10', 'recall_100')
RANDOM_SEEDS = range(10)

# 完整模型五维特征的下标；消融只保留前两维（长度、分差）。
LOGISTIC_COLUMNS = list(range(5))
ABLATION_COLUMNS = [0, 1]
# 低置信度规则的取用列：分差越小越该改写。
CONFIDENCE_COLUMN = 1


def pick(values, n):
    """按分数从高到低取前 n 个下标；同分时下标小的优先，保证结果可复现。"""
    return set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:n])


def load_domains(root, domains):
    """读各域的调用前特征表。"""
    return {
        domain: [json.loads(line) for line in (root / domain / 'features.jsonl').read_text().splitlines()]
        for domain in domains
    }


def split_by_conversation(rows_by_domain, seed, fraction):
    """按完整对话划分训练/内部验证，避免同一对话的相邻轮次跨集合泄漏。"""
    train, valid, splits = [], {}, {}
    for domain, rows in rows_by_domain.items():
        conversations = sorted({row['conversation'] for row in rows})
        rng = np.random.default_rng(seed)
        rng.shuffle(conversations)
        held_out = set(conversations[:max(1, math.ceil(len(conversations) * fraction))])

        splits[domain] = {'validation': sorted(held_out), 'train': sorted(set(conversations) - held_out)}
        train.extend(row for row in rows if row['conversation'] not in held_out)
        valid[domain] = [row for row in rows if row['conversation'] in held_out]
    return train, valid, splits


def fit_models(train, labels, seed):
    """只有两类标签都出现时才拟合，否则返回空字典（与旧行为一致）。"""
    models = {}
    if len(set(labels)) != 2:
        return models

    for name, columns in (('logistic', LOGISTIC_COLUMNS), ('ablation', ABLATION_COLUMNS)):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=seed, max_iter=1000),
        )
        matrix = [[row['features'][i] for i in columns] for row in train]
        model.fit(matrix, labels)
        models[name] = (model, columns)
    return models


def choose(model, columns, rows, budget):
    """用模型给出的正类概率取同预算的前 k 条。"""
    matrix = [[row['features'][i] for i in columns] for row in rows]
    return pick(model.predict_proba(matrix)[:, 1], budget)


def build_choices(rows, models, budget):
    """汇总每个策略在这批验证轮次上要改写的下标集合。"""
    count = len(rows)
    gain = [row['rewrite']['ndcg_cut_10'] - row['history']['ndcg_cut_10'] for row in rows]

    choices = {
        'current': set(),
        'history': set(),
        'rewrite': set(range(count)),
        'oracle': pick(gain, budget),
        'confidence': pick([-row['features'][CONFIDENCE_COLUMN] for row in rows], budget),
    }
    for seed in RANDOM_SEEDS:
        choices[f'random_{seed}'] = set(
            np.random.default_rng(seed).choice(count, budget, replace=False).tolist())
    for name, (model, columns) in models.items():
        choices[name] = choose(model, columns, rows, budget)
    return choices, gain


def score_choices(rows, choices):
    """把每个策略的选择结果折算成指标与调用统计。"""
    stats = {}
    for name, chosen in choices.items():
        # 不选改写的轮次统一回退到全历史结果（current 除外）。
        fallback = 'current' if name == 'current' else 'history'
        stats[name] = {
            metric: float(np.mean([rows[i]['rewrite' if i in chosen else fallback][metric]
                                   for i in range(len(rows))]))
            for metric in METRICS
        }
        stats[name].update(
            calls=len(chosen),
            topics=len(rows),
            parse_failures=sum(not rows[i]['parse_ok'] for i in chosen),
        )

    # 10 个随机种子各自记一条，另外给一条均值与标准差，供表中展示。
    stats['random'] = {
        metric: float(np.mean([stats[f'random_{seed}'][metric] for seed in RANDOM_SEEDS]))
        for metric in METRICS
    }
    stats['random']['ndcg_std'] = float(
        np.std([stats[f'random_{seed}']['ndcg_cut_10'] for seed in RANDOM_SEEDS]))
    return stats


def main():
    parser = argparse.ArgumentParser(description='在 train 内部验证上比较同预算策略。')
    parser.add_argument('--root', type=Path, required=True, help='train 产物根目录')
    parser.add_argument('--domains', nargs='+', help='要评估的域；缺省用配置里的试点域')
    args = parser.parse_args()

    config = json.loads(Path('configs/selective.json').read_text())
    domains = args.domains or config['pilot_domains']

    rows_by_domain = load_domains(args.root, domains)
    train, valid, splits = split_by_conversation(
        rows_by_domain, config['seed'], config['validation_fraction'])

    # 标签 = 这条改写是否比“照搬全历史”更好。
    labels = [row['rewrite']['ndcg_cut_10'] > row['history']['ndcg_cut_10'] for row in train]
    output = {
        'splits': splits,
        'train_labels': {'positive': sum(labels), 'negative': len(labels) - sum(labels)},
        'domains': {},
    }

    models = fit_models(train, labels, config['seed'])

    for domain, rows in valid.items():
        budget = len(rows) // 2
        choices, gain = build_choices(rows, models, budget)
        stats = score_choices(rows, choices)
        output['domains'][domain] = {
            'missed_relevant': {
                'rank_11_100': sum(row.get('missed_11_100', 0) for row in rows),
                'beyond_100': sum(row.get('missed_beyond_100', 0) for row in rows),
            },
            'metrics': stats,
            'gain_counts': {
                'improve': sum(g > 0 for g in gain),
                'tie': sum(g == 0 for g in gain),
                'worse': sum(g < 0 for g in gain),
            },
        }

    # 宏平均：各域等权，先域内平均再跨域平均。
    names = output['domains'][next(iter(valid))]['metrics']
    output['macro'] = {
        name: {
            metric: float(np.mean([domain_data['metrics'][name][metric]
                                   for domain_data in output['domains'].values()]))
            for metric in METRICS
        }
        for name in names
    }
    output['macro']['random']['ndcg_std'] = float(
        np.std([output['macro'][f'random_{seed}']['ndcg_cut_10'] for seed in RANDOM_SEEDS]))

    # 路线判据：理论上限相对“随机/低置信度中较好者”的优势是否达到预设门槛。
    output['oracle_gap'] = (
        output['macro']['oracle']['ndcg_cut_10']
        - max(output['macro'][name]['ndcg_cut_10'] for name in ('random', 'confidence'))
    )
    output['selective_route_supported'] = output['oracle_gap'] >= config['route_gap']

    (args.root / 'policy_results.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(output['macro'], indent=2))


if __name__ == '__main__':
    main()
