"""在完全相同的 dev 轮次上，分别计时“检索 / 选择 / 生成”三个阶段。

run_timing.sh 对每个策略调用本脚本一次（--stage all），把冷启动和热阶段分开：
- 冷启动：整条命令的墙钟时间，包含建索引、加载模型和预热；
- 热阶段：真正的 BM25 检索、特征与选择、生成、改写后再检索。

为了可加总，三者拆成三个阶段：
    pre   构建特征并做选择（含 BM25 检索）
    post  重新检索改写结果（生成由 src/methods/rewrite.py 完成）
    all   = pre + 生成 + post，直接跑完整流程

约定：
- 每个策略都只用同一批前 n 个 dev 轮次，跨策略可比；
- 生成只用一张卡，由 --gpu 指定，实际通过 CUDA_VISIBLE_DEVICES 传入子进程；
- 预热（一次 BM25 查询 + 一次 8 token 生成）不计入热阶段。

产出（<out>/<策略>/ 下）：
    topics.json    被选中的话题
    pre.json       该批话题、查询与 pre 阶段耗时
    rewrites.jsonl 生成的改写（仅 --stage all 会产出）
    timing.json    热/冷两套耗时与调用计数

用法：
    python src/policy/benchmark.py --stage all --strategy logistic \
        --root runs/expanded/train --out runs/final/timing_all_domains/biology --gpu 0
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import joblib
import numpy as np

sys.path.insert(0, str(Path('vendor/starter_kit').resolve()))
from official_baseline import OfficialBM25, load_corpus, topics_2a, topics_2a_hist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.selection import pick  # noqa: E402

# 计时协议固定的生成批量；与 src/methods/rewrite.py 的默认值保持一致。
GENERATION_BATCH = 8
PRONOUN_PATTERN = re.compile(
    r'\b(it|its|they|them|their|this|that|these|those|he|she|his|her)\b', re.I)
MODEL_STRATEGIES = ('logistic', 'ablation')

WARMUP_NOTE = ('one BM25 query and one generation prompt of 8 tokens; '
               'startup excluded from warm stages')


def parse_args():
    parser = argparse.ArgumentParser(description='测量某个策略在 dev 上的分阶段实际耗时。')
    parser.add_argument('--stage', choices=['pre', 'post', 'all'], required=True, help='跑哪个阶段')
    parser.add_argument('--strategy', required=True, help='策略名，如 logistic')
    parser.add_argument('--root', type=Path, required=True, help='模型 joblib 所在目录')
    parser.add_argument('--out', type=Path, required=True, help='计时产物根目录')
    parser.add_argument('--domain', default='biology', help='RETECO 域')
    parser.add_argument('--gpu', type=int, choices=[0, 1], default=0, help='生成的物理卡号')
    parser.add_argument('--n', type=int, default=16, help='抽样话题数')
    return parser.parse_args()


def build_features(qids, queries, runs, depths):
    """构造五维调用前特征，顺序与训练时严格一致。"""
    features = []
    for index, topic in enumerate(qids):
        head = list(runs['history'][topic].values())
        margin = (head[0] - head[1]) / max(abs(head[0]), 1e-12)
        overlap = len(set(list(runs.get('current', {}).get(topic, {}))[:10])
                      & set(list(runs['history'][topic])[:10])) / 10
        pronoun = int(bool(PRONOUN_PATTERN.search(queries[index])))
        features.append([len(queries[index].split()), margin, pronoun, depths[topic], overlap])
    return features


def select_topics(strategy, qids, queries, runs, depths, model, count):
    """按策略决定这一轮要不要改写，返回被选中的下标集合。"""
    if strategy == 'rewrite':
        return set(range(count))
    if strategy in ('history', 'current'):
        return set()
    if strategy == 'random':
        return set(np.random.default_rng(0).choice(count, count // 2, replace=False).tolist())

    features = build_features(qids, queries, runs, depths)
    if strategy == 'confidence':
        # 分差越小越不可靠，越应该改写。
        scores = [-row[1] for row in features]
    elif strategy == 'logistic':
        scores = model.predict_proba(features)[:, 1]
    else:  # ablation：只用前两维
        scores = model.predict_proba([row[:2] for row in features])[:, 1]
    return pick(scores, count // 2)


def stage_pre(args, bm, queries, history_queries, qids, out, data):
    """跑检索 + 选择，写出 topics.json / pre.json，返回被选中的话题。"""
    model = joblib.load(args.root / f'{args.strategy}.joblib') \
        if args.strategy in MODEL_STRATEGIES else None

    conversations = json.loads((data / 'benchmark_dev.json').read_text())
    depths = {
        f"{conversation['id']}_turn_{turn['turn_id']}": index
        for conversation in conversations
        for index, turn in enumerate(conversation['turns'])
    }

    started = time.perf_counter()
    runs = {}
    if args.strategy in ('current', 'logistic'):
        runs['current'] = bm.search(queries, qids)
    if args.strategy not in ('current', 'rewrite'):
        runs['history'] = bm.search(history_queries, qids)

    chosen = select_topics(args.strategy, qids, queries, runs, depths, model, len(qids))
    elapsed = time.perf_counter() - started

    selected = [qids[index] for index in sorted(chosen)]
    (out / 'topics.json').write_text(json.dumps(selected))
    (out / 'pre.json').write_text(json.dumps({
        'topics': qids,
        'queries': queries,
        'history_queries': history_queries,
        'pre_seconds': elapsed,
        'pre_bm25_queries': len(qids) * len(runs),
        'history_available': 'history' in runs,
        'selected': selected,
    }))
    return selected


def stage_generate(args, out):
    """调用生成脚本，把选中话题的改写写到 rewrites.jsonl（单卡、带预热）。"""
    with (out / 'generate.log').open('w') as log:
        subprocess.run(
            [os.environ.get('GENERATION_PYTHON', '.venv-generation/bin/python'),
             'src/methods/rewrite.py',
             '--domain', args.domain, '--split', 'dev',
             '--shards', '1', '--topics', str(out / 'topics.json'),
             '--warmup', '--out', str(out / 'rewrites.jsonl')],
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(args.gpu)},
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def stage_post(args, bm, qids, history_queries, out):
    """重新检索改写结果并落 timing.json。"""
    pre = json.loads((out / 'pre.json').read_text())
    rewrite_file = out / 'rewrites.jsonl'
    rows = ([json.loads(line) for line in rewrite_file.read_text().splitlines()]
            if rewrite_file.exists() else [])
    assert {row['topic'] for row in rows} == set(pre['selected']), \
        '改写记录与选择清单不一致'

    started = time.perf_counter()
    valid = [row for row in rows if row['parse_ok']]
    if valid:
        bm.search([row['rewrite'] for row in valid], [row['topic'] for row in valid])
    bad = [row['topic'] for row in rows if not row['parse_ok']]
    if bad and not pre['history_available']:
        # 没有历史排序可兜底时，解析失败的轮次退回原始追问再检索一次。
        bm.search([history_queries[qids.index(topic)] for topic in bad], bad)
    post_seconds = time.perf_counter() - started

    # 生成时间按批平摊到每条轮次，避免批量大小影响可比性。
    generation_seconds = sum(row['batch_seconds'] / row['batch_size'] for row in rows)
    bm25_queries = (pre['pre_bm25_queries'] + len(valid)
                    + (len(bad) if not pre['history_available'] else 0))

    result = {
        'strategy': args.strategy,
        'domain': args.domain,
        'topics': len(qids),
        'calls': len(rows),
        'parse_failures': len(bad),
        'pre_seconds': pre['pre_seconds'],
        'generation_seconds': generation_seconds,
        'post_seconds': post_seconds,
        'warm_stage_seconds': pre['pre_seconds'] + generation_seconds + post_seconds,
        'bm25_queries': bm25_queries,
        'generation_batch': GENERATION_BATCH,
        'gpu': args.gpu,
        'warmup': WARMUP_NOTE,
    }
    (out / 'timing.json').write_text(json.dumps(result, indent=2))
    print(result)


def main():
    args = parse_args()
    data = Path.home() / 'datasets/reteco/track2_recor' / args.domain

    ids, texts = load_corpus(data / 'documents.jsonl', 'doc_id')
    bm = OfficialBM25(texts, ids)

    queries, qids, _ = topics_2a(data, 'dev')
    history_queries, history_qids, _ = topics_2a_hist(data, 'dev')
    assert history_qids == qids, '当前追问与全历史的话题顺序不一致'

    queries, history_queries, qids = queries[:args.n], history_queries[:args.n], qids[:args.n]

    out = args.out / args.strategy
    out.mkdir(parents=True, exist_ok=True)

    # 预热：把索引和分词器先拉起来，热阶段才不会把它算进去。
    bm.search(queries[:1], qids[:1])

    if args.stage in ('pre', 'all'):
        selected = stage_pre(args, bm, queries, history_queries, qids, out, data)
    if args.stage == 'all' and selected:
        stage_generate(args, out)
    if args.stage in ('post', 'all'):
        stage_post(args, bm, qids, history_queries, out)


if __name__ == '__main__':
    main()
