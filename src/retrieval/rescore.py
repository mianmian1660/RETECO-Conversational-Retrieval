"""把改写文本重新检索一遍，校验 Top100 完整，并构造调用前特征。

这条脚本是“改写缓存 → 特征表”的桥：
1. 读官方 baseline 已产出的 current / history 两份 run，做完整性校验；
2. 读本域所有分片的改写缓存，要求与话题集合严格一一对应；
3. 用官方 BM25 重新检索改写后的查询，取前 100 条写成 run_rewrite_*.trec；
4. 用 pytrec_eval 按完整 qrels 算三套结果的分话题指标；
5. 把每条轮次的调用前特征（长度、分差、指代词、深度、前十重合度）
   和指标一起落成 features.jsonl，供 src/common/selection.py 与 src/policy/final.py 使用。

关键点：features 里只允许出现调用前就能拿到的量，改写文本本身不进特征，
否则选择器会提前“看到”生成结果，预算实验就失去意义。

产出（都在 <root>/<域>/ 下）：
    run_rewrite_<split>.trec   改写后的检索结果
    features.jsonl             逐轮特征 + 指标
    retrieval_timing.json      改写检索耗时
    scoring-code-sha.txt       生成时代码提交号

用法：
    python src/retrieval/rescore.py --domain biology --split train --root runs/expanded/train
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vendor/starter_kit'))
from official_baseline import OfficialBM25, load_corpus, topics_2a, topics_2a_hist  # noqa: E402

import pytrec_eval  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 指代词表：用来判断这一轮是否真的依赖上文指代。
PRONOUN_PATTERN = re.compile(
    r'\b(it|its|they|them|their|this|that|these|those|he|she|his|her)\b', re.I)
METRICS = ('ndcg_cut_10', 'recall_100')
TOP_K = 100
# 前十重合度归一化到 [0,1]：交集大小除以 10。
OVERLAP_DEPTH = 10


def parse_args():
    parser = argparse.ArgumentParser(description='重新检索改写查询并构造调用前特征。')
    parser.add_argument('--split', choices=['train', 'dev'], default='train', help='数据划分')
    parser.add_argument('--domain', required=True, help='RETECO 域')
    parser.add_argument('--root', type=Path, required=True, help='实验产物根目录')
    return parser.parse_args()


def read_run(path, corpus, topics):
    """读入并校验一份 TREC run：文档在语料内、无重复、排名连续、每话题满 100。"""
    run = {}
    for line in path.read_text().splitlines():
        topic, _, doc, rank, score, _ = line.split()
        assert doc in corpus and topic in topics, f'{path}: 未知文档或话题'
        assert doc not in run.setdefault(topic, {}), f'{path}: 话题 {topic} 内文档重复'
        assert int(rank) == len(run[topic]) + 1, f'{path}: 排名不连续'
        run[topic][doc] = float(score)

    assert set(run) == topics, f'{path}: 话题覆盖不全'
    assert all(len(docs) == min(TOP_K, len(corpus)) for docs in run.values()), \
        f'{path}: 每话题条数不是 {TOP_K}'
    return run


def load_qrels(path, corpus):
    """读 qrels 并确认判过相关性文档都在语料里。"""
    qrels = {}
    for line in path.read_text().splitlines():
        topic, _, doc, relevance = line.split()
        assert doc in corpus, f'{path}: qrels 里的文档 {doc} 不在语料中'
        qrels.setdefault(topic, {})[doc] = int(relevance)
    return qrels


def load_cached_rewrites(directory):
    """合并各分片缓存，要求同一话题只出现一次。"""
    cached = {}
    for path in directory.glob('rewrites.*.jsonl'):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            assert record['topic'] not in cached, f'{path}: 话题 {record["topic"]} 重复'
            cached[record['topic']] = record
    return cached


def build_rewrite_run(bm25, qids, cached, history_run):
    """检索改写后的查询；解析失败的轮次退回全历史结果，保证话题不缺。"""
    valid = [topic for topic in qids if cached[topic]['parse_ok']]
    ranked = bm25.search([cached[topic]['rewrite'] for topic in valid], valid)
    return {
        topic: (dict(list(ranked[topic].items())[:TOP_K]) if topic in ranked else history_run[topic])
        for topic in qids
    }


def write_run(path, run):
    """按 TREC 六列格式写出，分数用 17 位有效数字以免精度损失。"""
    with path.open('w') as handle:
        for topic, docs in run.items():
            for rank, (doc, score) in enumerate(docs.items(), 1):
                handle.write(f'{topic} Q0 {doc} {rank} {score:.17g} convsearch\n')


def features_for_turn(topic, text, depth, runs, parse_ok):
    """构造一条轮次的五维调用前特征，并原样带回解析状态。"""
    history_head = list(runs['history'][topic].values())
    margin = ((history_head[0] - history_head[1]) / max(abs(history_head[0]), 1e-12)
              if len(history_head) > 1 else 0.0)
    current_top = set(list(runs['current'][topic])[:OVERLAP_DEPTH])
    history_top = set(list(runs['history'][topic])[:OVERLAP_DEPTH])
    overlap = len(current_top & history_top) / OVERLAP_DEPTH
    pronoun = int(bool(PRONOUN_PATTERN.search(text)))
    return [len(text.split()), margin, pronoun, depth, overlap], parse_ok


def build_feature_rows(conversations, qrels, runs, scores, cached):
    """逐轮拼出行记录：特征 + 三套指标 + 漏检位置统计。"""
    rows = []
    for conversation in conversations:
        for depth, turn in enumerate(conversation['turns']):
            topic = f"{conversation['id']}_turn_{turn['turn_id']}"
            if topic not in qrels:
                continue

            features, parse_ok = features_for_turn(
                topic, turn['query'], depth, runs, cached[topic]['parse_ok'])

            # 相关文档在“全历史”结果里的位置：11–100 名还是 100 名开外。
            ranks = {doc: index + 1 for index, doc in enumerate(runs['history'][topic])}
            missed = [doc for doc, relevance in qrels[topic].items()
                      if relevance > 0 and ranks.get(doc, TOP_K + 1) > TOP_K]

            rows.append({
                'topic': topic,
                'conversation': str(conversation['id']),
                'features': features,
                'parse_ok': parse_ok,
                **{name: scores[name].get(topic, {metric: 0.0 for metric in METRICS})
                   for name in runs},
                'missed_11_100': sum(doc in ranks for doc in missed),
                'missed_beyond_100': sum(doc not in ranks for doc in missed),
            })
    return rows


def main():
    args = parse_args()
    data = Path.home() / 'datasets/reteco/track2_recor' / args.domain
    out = args.root / args.domain
    out.mkdir(parents=True, exist_ok=True)

    ids, texts = load_corpus(data / 'documents.jsonl', 'doc_id')
    corpus = set(ids)

    _, qids, _ = topics_2a(data, args.split)
    _, history_qids, _ = topics_2a_hist(data, args.split)
    assert qids == history_qids, '当前追问与全历史的话题顺序不一致'
    topics = set(qids)

    qrels = load_qrels(data / f'qrels_{args.split}.txt', corpus)
    assert topics == set(qrels), '话题集合与 qrels 不一致'

    # 官方 baseline 的两份 run：当前追问、全历史。
    official = args.root / 'official/track2_recor' / args.domain
    runs = {
        name: read_run(official / f'run_{tag}_{args.split}.trec', corpus, topics)
        for name, tag in (('current', '2a'), ('history', '2a_hist'))
    }

    cached = load_cached_rewrites(out)
    assert set(cached) == topics, f'改写缓存话题数不匹配：{len(cached)} vs {len(topics)}'

    bm25 = OfficialBM25(texts, ids)
    started = time.perf_counter()
    runs['rewrite'] = build_rewrite_run(bm25, qids, cached, runs['history'])
    rewrite_run_path = out / f'run_rewrite_{args.split}.trec'
    write_run(rewrite_run_path, runs['rewrite'])
    # 写出的文件再自检一遍，避免格式问题带到后续指标里。
    read_run(rewrite_run_path, corpus, topics)

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(METRICS))
    scores = {name: evaluator.evaluate(run) for name, run in runs.items()}

    conversations = json.loads((data / f'benchmark_{args.split}.json').read_text())
    rows = build_feature_rows(conversations, qrels, runs, scores, cached)

    (out / 'scoring-code-sha.txt').write_text(
        subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True))
    (out / 'features.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (out / 'retrieval_timing.json').write_text(json.dumps({
        'rewrite_search_seconds': time.perf_counter() - started,
        'topics': sum(1 for topic in qids if cached[topic]['parse_ok']),
    }))


if __name__ == '__main__':
    main()
