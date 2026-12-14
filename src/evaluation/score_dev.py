"""在实验服务器核验数据与 TREC 排名，生成一份可单独提交的 JSON。"""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.leaderboard import DOMAINS, MANIFEST, METRICS, PROTOCOL, macro, require, validate


def digest(path, git_blob=False):
    if git_blob:
        h = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    else:
        h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def references(folder, hashes):
    for name, expected in hashes.items():
        require(digest(folder / name, len(expected) == 40) == expected,
                f'{folder.name}/{name} 与固定版本不一致，请核对数据')
    with (folder / 'documents.jsonl').open(encoding='utf-8') as stream:
        docs = {json.loads(line)['doc_id'] for line in stream}
    turns = json.loads((folder / 'benchmark_dev.json').read_text(encoding='utf-8'))
    topics = {f"{c['id']}_turn_{t['turn_id']}" for c in turns for t in c['turns']}
    qrels = {}
    for line in (folder / 'qrels_dev.txt').read_text(encoding='utf-8').splitlines():
        topic, _, doc, rel = line.split()
        if doc in docs and topic in topics:
            qrels.setdefault(topic, {})[doc] = int(rel)
    require(set(qrels) == topics, f'{folder.name} 缺少有效标签')
    return docs, qrels


def score(path, docs, qrels):
    import pytrec_eval
    run = {}
    previous = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            where = f'{path.name} 第 {number} 行'
            fields = line.split()
            require(len(fields) == 6, f'{where} 应为六列')
            topic, marker, doc, rank, raw, _ = fields
            require(marker == 'Q0' and topic in qrels and doc in docs, f'{where} 标识错误')
            hits = run.setdefault(topic, {})
            require(doc not in hits and int(rank) == len(hits) + 1 and len(hits) < 100,
                    f'{where} 文档重复或名次错误')
            value = float(raw)
            require(math.isfinite(value) and value < previous.get(topic, math.inf),
                    f'{where} 分数须有限且严格递减，可按确定名次导出 101-rank')
            hits[doc] = previous[topic] = value
    require(set(run) == set(qrels) and all(len(hits) == 100 for hits in run.values()),
            f'{path.name} 必须为每个话题提供 100 篇文档')
    keys = ('ndcg_cut_10', 'recall_100', 'recip_rank')
    rows = pytrec_eval.RelevanceEvaluator(qrels, set(keys)).evaluate(run)
    require(set(rows) == set(qrels), '复算缺少话题')
    return {'turns': len(rows), **{
        metric: math.fsum(row[key] for row in rows.values()) / len(rows)
        for metric, key in zip(METRICS, keys)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path.home() / 'datasets/reteco/track2_recor')
    p.add_argument('--runs', type=Path, required=True, help='每个域一个 <domain>.trec')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    for field in ('author', 'experiment', 'method', 'hardware', 'commit'):
        p.add_argument('--' + field, required=True)
    args = p.parse_args()
    require(version('pytrec-eval-terrier') == '0.5.11', '请安装 pytrec-eval-terrier==0.5.11')
    domains = {}
    fingerprint = hashlib.sha256()
    for domain in DOMAINS:
        path = args.runs / (domain + '.trec')
        docs, qrels = references(args.data / domain, MANIFEST['domains'][domain])
        domains[domain] = score(path, docs, qrels)
        fingerprint.update(f'{domain} {digest(path)}\n'.encode())
    record = dict(protocol=PROTOCOL, revision=MANIFEST['revision'], author=args.author.lower(),
                  experiment=args.experiment, method=args.method, seed=args.seed,
                  hardware=args.hardware, commit=args.commit, config_sha256=digest(args.config),
                  run_sha256=fingerprint.hexdigest(), domains=domains, macro=macro(domains))
    output = validate(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(output, record['macro'])


if __name__ == '__main__':
    main()
