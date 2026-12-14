"""提交前的严格验收：先自检 TREC 文件，再跑官方格式检查器。

对 runs 目录下每个 *.trec 做两层检查：
1. 自检：话题必须覆盖 qrels 全集、文档必须在语料里、无重复文档、
   排名从 1 连续、分数非递增且有限、每话题 100 条（语料不足 100 时取全量）。
2. 官方检查：调用 vendor/starter_kit/format_checker.py，和 CodaBench 用同一套规则。

没有对应数据目录的文件（例如别的实验残留）会被跳过。

用法：
    python src/evaluation/validate_runs.py --root runs/final/dev --split dev
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description='校验 TREC run 文件的完整性与官方格式。')
    parser.add_argument('--root', type=Path, required=True, help='包含 *.trec 的产物根目录')
    parser.add_argument('--split', required=True, help='train 或 dev，用于定位 qrels')
    return parser.parse_args()


def load_domain(domain, split):
    """读一个域的语料 id 集合与 qrels 话题集合。"""
    data = Path.home() / 'datasets/reteco/track2_recor' / domain
    docs = {json.loads(line)['doc_id'] for line in (data / 'documents.jsonl').open()}
    qids = {line.split()[0] for line in (data / f'qrels_{split}.txt').read_text().splitlines()}
    return data, docs, qids


def check_run(path, docs, qids):
    """逐个话题检查排名、分数、重复与覆盖；不合格立刻抛断言。"""
    seen = {}
    last_score = {}
    for line in path.open():
        topic, _, doc, rank, score, _ = line.split()
        rank, score = int(rank), float(score)

        assert topic in qids and doc in docs and math.isfinite(score), (path, topic, doc)
        assert doc not in seen.setdefault(topic, set()), (path, topic, '重复文档')
        assert rank == len(seen[topic]) + 1, (path, topic, '排名不连续')
        assert score <= last_score.get(topic, float('inf')) + 1e-9, (path, topic, '分数顺序错误')

        seen[topic].add(doc)
        last_score[topic] = score

    assert set(seen) == qids, (path, '话题覆盖不全', len(seen), len(qids))
    assert all(len(docs_of_topic) == min(100, len(docs)) for docs_of_topic in seen.values()), \
        (path, '每话题条数不对')


def main():
    args = parse_args()
    cache = {}
    count = 0

    for path in sorted(args.root.rglob('*.trec')):
        domain = path.parent.name
        data = Path.home() / 'datasets/reteco/track2_recor' / domain
        if not data.exists():
            continue

        if domain not in cache:
            cache[domain] = load_domain(domain, args.split)
        data, docs, qids = cache[domain]

        check_run(path, docs, qids)
        subprocess.run(
            [sys.executable, 'vendor/starter_kit/format_checker.py', str(path),
             '--qrels', str(data / f'qrels_{args.split}.txt'),
             '--corpus', str(data / 'documents.jsonl'),
             '--doc-key', 'doc_id'],
            check=True,
        )
        count += 1

    print(f'已校验 {count} 个 run 文件，话题覆盖与官方格式均通过')


if __name__ == '__main__':
    main()
