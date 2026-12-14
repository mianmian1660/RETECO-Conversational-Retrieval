"""从 dev 产物里挑出两个可写进报告的典型案例。

挑选规则（只看 dev 的真实结果，不做任何挑选性调参）：
- 改进案例：nDCG@10 有正增益、且追问里含指代词，取增益最大的那条；
  如果没有满足条件的，就退回增益最大的一条。
- 退化案例：增益最小（最负）的那条。

每条案例带上下文对话、改写文本、改写前后的指标，以及每个相关文档
在“全历史”和“改写”两套结果里的排名，方便报告里直接讲“为什么变好/变差”。

产出：<root>/cases.json

用法：
    python src/evaluation/cases.py --root runs/final/dev --split dev
"""

import sys
import argparse
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description='提取改进/退化典型案例，供报告引用。')
    parser.add_argument('--root', type=Path, required=True, help='dev 产物根目录')
    parser.add_argument('--split', default='dev', help='数据划分，默认 dev')
    return parser.parse_args()


def load_turns(data, split):
    """读取某域该划分的对话，索引成 {话题: turn}。"""
    conversations = json.loads((data / f'benchmark_{split}.json').read_text())
    return {
        f"{conversation['id']}_turn_{turn['turn_id']}": turn
        for conversation in conversations
        for turn in conversation['turns']
    }


def load_rewrites(directory):
    """合并该域所有分片的改写缓存，索引成 {话题: 记录}。"""
    rewrites = {}
    for path in directory.glob('rewrites.*.jsonl'):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            rewrites[record['topic']] = record
    return rewrites


def load_ranks(path):
    """读一个 TREC run，返回 {话题: {文档: 排名}}。"""
    ranks = {}
    for line in path.read_text().splitlines():
        topic, _, doc, rank, *_ = line.split()
        ranks.setdefault(topic, {})[doc] = int(rank)
    return ranks


def load_relevant(data, split):
    """读 qrels，返回 {话题: [相关文档]}。"""
    relevant = {}
    for line in (data / f'qrels_{split}.txt').read_text().splitlines():
        topic, _, doc, relevance = line.split()
        if int(relevance) > 0:
            relevant.setdefault(topic, []).append(doc)
    return relevant


def collect(root, split):
    """遍历各域产物，拼出所有候选案例。"""
    candidates = []
    for directory in root.iterdir():
        if not (directory / 'features.jsonl').exists():
            continue

        domain = directory.name
        data = Path.home() / 'datasets/reteco/track2_recor' / domain
        turns = load_turns(data, split)
        rewrites = load_rewrites(directory)
        relevant = load_relevant(data, split)
        ranks = {
            'history': load_ranks(root / 'official/track2_recor' / domain
                                  / f'run_2a_hist_{split}.trec'),
            'rewrite': load_ranks(directory / f'run_rewrite_{split}.trec'),
        }

        for line in (directory / 'features.jsonl').read_text().splitlines():
            row = json.loads(line)
            topic = row['topic']
            turn = turns[topic]
            candidates.append({
                'domain': domain,
                'topic': topic,
                'query': turn['query'],
                'history': turn.get('conversation_history', ''),
                'rewrite': rewrites[topic]['rewrite'],
                'parse_ok': row['parse_ok'],
                'pronoun': row['features'][2],
                'before': row['history'],
                'after': row['rewrite'],
                'gain': row['rewrite']['ndcg_cut_10'] - row['history']['ndcg_cut_10'],
                # 每个相关文档在两套结果里的排名，没进前 100 记为 '>100'。
                'relevant_ranks': {
                    doc: {name: ranks[name][topic].get(doc, '>100') for name in ranks}
                    for doc in relevant[topic]
                },
            })
    return candidates


def main():
    args = parse_args()
    candidates = collect(args.root, args.split)

    # 优先挑“有指代词的真实追问”，讲起来最直观。
    positive = [case for case in candidates if case['gain'] > 0 and case['pronoun']]
    selected = {
        'improvement': max(positive or candidates, key=lambda case: case['gain']),
        'regression': min(candidates, key=lambda case: case['gain']),
    }

    (args.root / 'cases.json').write_text(json.dumps(selected, indent=2, ensure_ascii=False))
    print(json.dumps(selected, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
