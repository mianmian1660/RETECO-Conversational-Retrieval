"""统计“选择改写”这个动作本身的对错，并给出最糟的一次误选。

回答两个报告里必须讲清楚的问题：
1. 被选中改写的轮次里，有多少变好/持平/变差？被跳过的轮次里又是怎样？
   （即选择器的召回与误伤）
2. 最严重的一次误选长什么样？给出追问、历史问题、改写文本、增益，
   以及相关文档在改写前后两套结果里的排名。

注意：这里读的是 dev 产物（benchmark_dev.json / qrels_dev.txt），
只用于错误分析，不参与任何决策。

产出：<root>/selection_error.json

用法：
    python src/evaluation/selection_errors.py --root runs/final/dev
"""

import sys
import argparse
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GROUPS = ('selected', 'skipped')
OUTCOMES = ('improve', 'tie', 'worse')


def parse_args():
    parser = argparse.ArgumentParser(description='统计选择性改写的选择错误。')
    parser.add_argument('--root', type=Path, required=True, help='dev 产物根目录')
    return parser.parse_args()


def classify(gain):
    """按增益正负把一轮结果归到三种结局。"""
    if gain > 0:
        return 'improve'
    if gain < 0:
        return 'worse'
    return 'tie'


def count_outcomes(root):
    """遍历各域，统计 selected/skipped × improve/tie/worse 的计数和最差误选。"""
    counts = {f'{group}_{outcome}': 0 for group in GROUPS for outcome in OUTCOMES}
    regressions = []

    for directory in sorted(root.iterdir()):
        features = directory / 'features.jsonl'
        if not features.exists():
            continue
        choices = json.loads((directory / 'logistic.choices.json').read_text())

        for line in features.read_text().splitlines():
            row = json.loads(line)
            gain = row['rewrite']['ndcg_cut_10'] - row['history']['ndcg_cut_10']
            chosen = choices[row['topic']] == 'rewrite'
            counts[f"{'selected' if chosen else 'skipped'}_{classify(gain)}"] += 1
            if chosen and gain < 0:
                regressions.append((gain, directory.name, row))

    return counts, regressions


def find_turn(data, topic):
    """在 dev 对话里按话题 id 找回对应的 turn。"""
    conversations = json.loads((data / 'benchmark_dev.json').read_text())
    return next(
        turn
        for conversation in conversations
        for turn in conversation['turns']
        if f"{conversation['id']}_turn_{turn['turn_id']}" == topic
    )


def find_rewrite(root, domain, topic):
    """在分片缓存里找出该话题的改写文本。"""
    return next(
        json.loads(line)['rewrite']
        for path in (root / domain).glob('rewrites.*.jsonl')
        for line in path.read_text().splitlines()
        if json.loads(line)['topic'] == topic
    )


def ranks_for_topic(root, domain, topic):
    """取该话题在“全历史”和“改写”两套结果里的排名。"""
    paths = {
        'history': root / 'official/track2_recor' / domain / 'run_2a_hist_dev.trec',
        'rewrite': root / domain / 'run_rewrite_dev.trec',
    }
    return {
        name: {
            fields[2]: int(fields[3])
            for fields in (line.split() for line in path.read_text().splitlines())
            if fields[0] == topic
        }
        for name, path in paths.items()
    }


def build_case(root, domain, row, gain):
    """把最差的一次误选整理成可读的证据。"""
    data = Path.home() / 'datasets/reteco/track2_recor' / domain
    turn = find_turn(data, row['topic'])
    ranks = ranks_for_topic(root, domain, row['topic'])
    gold = [
        fields[2]
        for fields in (line.split() for line in (data / 'qrels_dev.txt').read_text().splitlines())
        if fields[0] == row['topic'] and int(fields[3]) > 0
    ]
    return {
        'domain': domain,
        'topic': row['topic'],
        'query': turn['query'],
        'history_questions': [line for line in turn.get('conversation_history', '').splitlines()
                              if line.startswith('Q:')],
        'rewrite': find_rewrite(root, domain, row['topic']),
        'gain': gain,
        'before': row['history'],
        'after': row['rewrite'],
        'ranks': {doc: {name: values.get(doc, '>100') for name, values in ranks.items()}
                  for doc in gold},
    }


def main():
    args = parse_args()
    counts, regressions = count_outcomes(args.root)

    case = None
    if regressions:
        gain, domain, row = min(regressions, key=lambda item: item[0])
        case = build_case(args.root, domain, row, gain)

    result = {'counts': counts, 'case': case}
    (args.root / 'selection_error.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
