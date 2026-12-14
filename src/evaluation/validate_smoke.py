"""冒烟测试：用完整的 biology 语料跑一小段完整对话，端到端确认链路可用。

为什么单独做这一步：正式实验动辄几小时，如果提示拼接、改写解析或
检索调用有问题，越晚发现越贵。这里先用 2 段对话的少量轮次跑通
“改写文本 → 检索 → 计分 → 写 TREC”整条路径，只看能不能跑通和数字是否合理。

输入：
    $HOME/datasets/reteco/track2_recor/biology/   官方语料、train 对话、train qrels
    runs/smoke/rewrites.jsonl                     由 run_pilot_rewrites.sh 先跑出来

产出：runs/smoke/run.trec、runs/smoke/results.json

用法：
    .venv/bin/python src/evaluation/validate_smoke.py
"""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path('vendor/starter_kit').resolve()))
from official_baseline import OfficialBM25, load_corpus  # noqa: E402

import pytrec_eval  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SMOKE_CONVERSATIONS = 2
TOP_K = 100
NO_HISTORY = 'No previous conversation.'


def build_query(row, turn):
    """解析成功就用改写文本；失败则退回“当前追问 + 带标记的历史”。"""
    if row['parse_ok']:
        return row['rewrite']

    history = turn.get('conversation_history', '')
    if history and history != NO_HISTORY:
        return turn['query'] + '\n\nConversation History:\n' + history
    return turn['query']


def main():
    root = Path.home() / 'datasets/reteco/track2_recor/biology'
    ids, texts = load_corpus(root / 'documents.jsonl', 'doc_id')
    model = OfficialBM25(texts, ids)

    rows = [json.loads(line) for line in Path('runs/smoke/rewrites.jsonl').read_text().splitlines()]
    conversations = json.loads((root / 'benchmark_train.json').read_text())[:SMOKE_CONVERSATIONS]
    turns = {
        f"{conversation['id']}_turn_{turn['turn_id']}": turn
        for conversation in conversations
        for turn in conversation['turns']
    }
    assert set(turns) == {row['topic'] for row in rows}, '冒烟样本与对话轮次对不上'

    queries = [build_query(row, turns[row['topic']]) for row in rows]

    started = time.perf_counter()
    runs = model.search(queries, [row['topic'] for row in rows])
    elapsed = time.perf_counter() - started

    # qrels 只保留冒烟覆盖的话题，分母才是这批轮次。
    qrels = {}
    for line in (root / 'qrels_train.txt').read_text().splitlines():
        topic, _, doc, relevance = line.split()
        if topic in turns:
            qrels.setdefault(topic, {})[doc] = int(relevance)

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut_10', 'recall_100'})
    scores = evaluator.evaluate(runs)

    with Path('runs/smoke/run.trec').open('w') as handle:
        for topic, docs in runs.items():
            for rank, (doc, score) in enumerate(list(docs.items())[:TOP_K], 1):
                handle.write(f'{topic} Q0 {doc} {rank} {score} smoke\n')

    report = {
        'topics': len(rows),
        'corpus_documents': len(ids),
        'parse_failures': sum(not row['parse_ok'] for row in rows),
        'search_seconds': elapsed,
        'generation_seconds': sum(row['batch_seconds'] / row['batch_size'] for row in rows),
        'ndcg_cut_10': sum(scores.get(topic, {}).get('ndcg_cut_10', 0) for topic in qrels) / len(qrels),
    }
    Path('runs/smoke/results.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
