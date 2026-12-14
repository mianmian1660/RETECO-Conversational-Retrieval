"""独立数据/排序/指标审计。只在服务器读取数据和产物，不参与模型预测。

--stage protocol: 保存全文件指纹、精确的逐域完整对话划分。
--stage baselines --split train|valid|dev: 验收并导入旧基线（不计新生成耗时）。
--stage evaluate --split valid|dev: 独立计分、候选集合不变量和对话 bootstrap。
默认要求所有18个方法完整；进行中可显式 --allow-incomplete，结果明确标未完成。
"""

import sys
import argparse
from collections import defaultdict
import json
import hashlib
import urllib.request
import math
import re
from pathlib import Path
import subprocess
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import DATA, REPO, DEFAULT_ROOT, config, dump, fingerprint, sha, run_path, write_run, require_frozen

METRICS = ('ndcg_cut_10', 'recall_100', 'mrr_100')
BASELINES = ('b0', 'b1', 'b2')
GOLD_STATS = {}


def load_docs(domain):
    ids = []
    for line in (DATA / domain / 'documents.jsonl').open():
        ids.append(str(json.loads(line)['doc_id']))
    assert len(ids) == len(set(ids)), f'{domain}: 重复文档'
    return set(ids)


def load_topics(domain, split):
    """预测输入投影白名单；金标由另一个函数读取。"""
    result = []
    for conv in json.loads((DATA / domain / f'benchmark_{split}.json').read_text()):
        for depth, turn in enumerate(conv['turns']):
            hist = turn.get('conversation_history', '')
            if hist == 'No previous conversation.':
                hist = ''
            result.append({'topic': f"{conv['id']}_turn_{turn['turn_id']}",
                           'conversation': str(conv['id']), 'depth': depth,
                           'query': turn['query'], 'history': hist, 'domain': domain})
    assert len(result) == len({r['topic'] for r in result})
    return result


def load_gold(domain, split, docs):
    gold = {}
    dropped = 0
    duplicate_identical = 0
    for line in (DATA / domain / f'qrels_{split}.txt').read_text().splitlines():
        q, _, d, r = line.split()
        if d not in docs:
            dropped += 1
            continue
        existing = gold.setdefault(q, {})
        if d in existing:
            assert existing[d] == int(r), (domain, split, q, d, '冲突判定')
            duplicate_identical += 1
        existing[d] = int(r)
    GOLD_STATS[(domain, split)] = {'identical_duplicate_judgments_deduplicated': duplicate_identical}
    return gold, dropped


def exact_split(rows, seed=42, fraction=.2):
    """与 src/common/selection.py 的 split_by_conversation 同步：字符串排序，每域重新初始化 RNG。"""
    ids = sorted({r['conversation'] for r in rows})
    shuffled = ids.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    held = set(shuffled[:max(1, math.ceil(len(ids) * fraction))])
    return {'train_conversations': sorted(set(ids) - held), 'valid_conversations': sorted(held),
            'train': [r['topic'] for r in rows if r['conversation'] not in held],
            'valid': [r['topic'] for r in rows if r['conversation'] in held]}


def domain_data(domain, split):
    docs = load_docs(domain)
    source = 'train' if split in ('train', 'valid') else 'dev'
    rows = load_topics(domain, source)
    gold, dropped = load_gold(domain, source, docs)
    rows = [r for r in rows if r['topic'] in gold]
    if split == 'valid':
        selected = set(exact_split(rows, config()['seed'], config()['validation_fraction'])['valid'])
        rows = [r for r in rows if r['topic'] in selected]
        gold = {q: g for q, g in gold.items() if q in selected}
    return docs, rows, gold, dropped


def protocol(args):
    domains, splits = {}, {}
    reference = REPO / 'runs/final/data-sha256.txt'
    old_hashes = {}
    if reference.exists():
        for line in reference.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            old_hashes[str(Path(name.strip()))] = digest
    for domain in args.domains:
        docs = load_docs(domain)
        source_records = {}
        if not args.skip_source_verification:
            assert Path.home().as_posix().startswith('/home/'), '来源核验只在服务器执行'
            url = ('https://hf-mirror.com/api/datasets/DataScience-UIBK/RETECO-SemEval2027/tree/'
                   + config()['data_revision'] + '/track2_recor/' + domain + '?recursive=false&expand=false')
            with urllib.request.urlopen(url, timeout=60) as response:
                source_records = {Path(r['path']).name: r for r in json.load(response) if r['type'] == 'file'}
        record = {'documents': len(docs), 'files': {}, 'splits': {}}
        for path in sorted((DATA / domain).glob('*')):
            if path.name not in ('documents.jsonl', 'benchmark_train.json', 'benchmark_dev.json',
                                 'qrels_train.txt', 'qrels_dev.txt'):
                continue
            digest = sha(path)
            if str(path) in old_hashes:
                assert digest == old_hashes[str(path)], f'数据变化: {path}'
            source = source_records.get(path.name)
            source_check = None
            if source:
                assert path.stat().st_size == source['size'], ('source size', path)
                if 'lfs' in source:
                    assert digest == source['lfs']['oid'], ('source SHA256', path)
                    source_check = {'algorithm': 'sha256', 'oid': source['lfs']['oid']}
                else:
                    h = hashlib.sha1(('blob ' + str(path.stat().st_size) + '\0').encode())
                    with path.open('rb') as handle:
                        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                            h.update(block)
                    assert h.hexdigest() == source['oid'], ('source Git blob SHA1', path)
                    source_check = {'algorithm': 'git-blob-sha1', 'oid': source['oid']}
            elif not args.skip_source_verification:
                raise AssertionError(('fixed revision missing file', path))
            record['files'][path.name] = {'sha256': digest, 'bytes': path.stat().st_size, 'fixed_revision_verified': source_check,
                                         'matches_legacy_manifest': digest == old_hashes.get(str(path))}
        for split in ('train', 'dev'):
            rows = load_topics(domain, split)
            gold, dropped = load_gold(domain, split, docs)
            assert set(gold).issubset({r['topic'] for r in rows}), (domain, split, '未知qrels话题')
            effective = [r for r in rows if r['topic'] in gold]
            record['splits'][split] = {'conversations': len({r['conversation'] for r in rows}),
                                      'turns': len(rows), 'effective_topics': len(gold),
                                      'corpus_out_judgments_dropped': dropped, **GOLD_STATS[(domain, split)]}
            if split == 'train':
                splits[domain] = exact_split(effective, config()['seed'], config()['validation_fraction'])
                # 独立调用旧划分函数，防止新实现偏移。
                from  common.selection import split_by_conversation
                _, _, expected = split_by_conversation({domain: effective}, config()['seed'], config()['validation_fraction'])
                assert splits[domain]['valid_conversations'] == expected[domain]['validation']
                assert splits[domain]['train_conversations'] == expected[domain]['train']
                assert not set(splits[domain]['train']) & set(splits[domain]['valid'])
                splits[domain]['sha256'] = fingerprint(splits[domain])
        domains[domain] = record
        print(domain, record['documents'], record['splits'], flush=True)
    result = {'data_revision': config()['data_revision'], 'revision_evidence':
              '固定revision HF tree API: LFS SHA256或Git blob SHA1逐文件核验；另比对旧55文件清单' if not args.skip_source_verification else '未在线核验，仅比对旧55文件清单', 'domains': domains,
              'prediction_fields': ['query', 'history'], 'alignment_only_fields': ['topic', 'domain', 'conversation', 'depth'],
              'code_sha': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
              'totals': {'documents': sum(r['documents'] for r in domains.values()),
                         **{s: {k: sum(r['splits'][s][k] for r in domains.values())
                                for k in ('conversations', 'turns', 'effective_topics', 'corpus_out_judgments_dropped')}
                            for s in ('train', 'dev')}}}
    dump(args.root / 'manifests/data.json', result)
    dump(args.root / 'manifests/splits.json', splits)
    return result


def read_checked(path, docs, expected, allow_missing=False, raw_check=True):
    """直接读 TREC；拒绝分数与rank不一致，不能只相信raw scores副本。"""
    run, previous = {}, {}
    with Path(path).open() as f:
        for line in f:
            q, iteration, d, rank, score, tag = line.split()
            score, rank = float(score), int(rank)
            assert q in expected and d in docs and math.isfinite(score), (path, q, d, '非法行')
            pairs = run.setdefault(q, [])
            assert rank == len(pairs) + 1, (path, q, 'rank不连续')
            assert d not in {doc for doc, _ in pairs}, (path, q, d, '重复')
            assert score <= previous.get(q, float('inf')), (path, q, 'rank/score不一致')
            pairs.append((d, score))
            previous[q] = score
    missing = set(expected) - set(run)
    assert allow_missing or not missing, (path, '缺预测', sorted(missing))
    assert all(len(pairs) == min(100, len(docs)) for pairs in run.values()), (path, '非完整前百')
    raw = Path(path).with_suffix('.scores.json')
    if raw_check and raw.exists():
        raw_run = json.loads(raw.read_text())
        assert set(raw_run) == set(run), (raw, 'raw话题不一致')
        for q, pairs in run.items():
            assert [d for d, _ in raw_run[q]] == [d for d, _ in pairs], (raw, q, 'raw排名不一致')
            assert all(math.isfinite(float(s)) for _, s in raw_run[q]), (raw, q, 'raw非有限')
            assert all(float(raw_run[q][i][1]) >= float(raw_run[q][i+1][1])
                       for i in range(len(raw_run[q])-1)), (raw, q, '原模型分数未按名次递减')
    return run, sorted(missing)


def score_one(pairs, gold):
    relevant = {d for d, rel in gold.items() if rel > 0}
    top = pairs[:100]
    # trec_eval nDCG使用线性相关度gain，非2^rel-1。
    dcg = sum(max(gold.get(d, 0), 0) / math.log2(i + 2) for i, (d, _) in enumerate(top[:10]))
    ideal = sum(max(rel, 0) / math.log2(i + 2) for i, rel in enumerate(sorted(gold.values(), reverse=True)[:10]))
    return {'ndcg_cut_10': dcg / ideal if ideal > 0 else 0.,
            'recall_100': len({d for d, _ in top} & relevant) / len(relevant) if relevant else 0.,
            'mrr_100': next((1. / i for i, (d, _) in enumerate(top, 1) if d in relevant), 0.)}


def score_run(run, gold):
    return {q: score_one(run.get(q, []), judgments) for q, judgments in gold.items()}


def average(perquery):
    assert perquery
    return {m: float(np.mean([r[m] for r in perquery.values()])) for m in METRICS}


def verify_trec_eval(run, gold, perquery):
    import pytrec_eval
    # 同分旧run有六位小数，标准化成严格rank分数验证保存的前100顺序。
    normalized = {q: {d: float(101 - i) for i, (d, _) in enumerate(pairs, 1)} for q, pairs in run.items()}
    scores = pytrec_eval.RelevanceEvaluator(gold, {'ndcg_cut_10', 'recall_100', 'recip_rank'}).evaluate(normalized)
    largest = 0.
    for q in gold:
        for m in METRICS:
            expected = scores.get(q, {}).get('recip_rank' if m == 'mrr_100' else m, 0.)
            largest = max(largest, abs(perquery[q][m] - expected))
    assert largest < 1e-12, ('独立指标不一致', largest)
    return largest


def baseline_source(domain, split, method):
    source_split = 'train' if split in ('train', 'valid') else 'dev'
    root = REPO / ('runs/expanded/train' if source_split == 'train' else 'runs/final/dev')
    if method == 'b2':
        return root / domain / f'run_rewrite_{source_split}.trec'
    return root / 'official/track2_recor' / domain / f"run_{'2a' if method == 'b0' else '2a_hist'}_{source_split}.trec"


def original_score_metrics(run, gold):
    """原始score直接交给trec_eval；只用于核验旧协议，不改变本轮rank协议。"""
    import pytrec_eval
    values = pytrec_eval.RelevanceEvaluator(gold, {'ndcg_cut_10', 'recall_100', 'recip_rank'}).evaluate(
        {q: dict(pairs) for q, pairs in run.items()})
    perquery = {q: {m: values.get(q, {}).get('recip_rank' if m == 'mrr_100' else m, 0.) for m in METRICS}
                for q in gold}
    # 独立复现trec_eval同分规则，证明差异来自排序而不是分母或指标公式。
    score_order = {q: sorted(pairs, key=lambda p: (p[1], p[0]), reverse=True) for q, pairs in run.items()}
    reconstructed = score_run(score_order, gold)
    largest = max(abs(perquery[q][m] - reconstructed[q][m]) for q in gold for m in METRICS)
    assert largest < 1e-12, ('原score同分排序无法独立复现', largest)
    return perquery, score_order, largest


def baselines(args):
    require_frozen(args.root, args.split)
    records, evidence = {}, {}
    for domain in args.domains:
        docs, rows, gold, _ = domain_data(domain, args.split)
        all_gold, _ = load_gold(domain, 'train' if args.split in ('train', 'valid') else 'dev', docs)
        records[domain], evidence[domain] = {}, {}
        for method in BASELINES:
            src = baseline_source(domain, args.split, method)
            full, _ = read_checked(src, docs, all_gold, raw_check=False)
            run = {q: pairs for q, pairs in full.items() if q in gold}
            perquery = score_run(run, gold)
            diff = verify_trec_eval(run, gold, perquery)
            original, score_order, tie_error = original_score_metrics(run, gold)
            changed = [q for q in gold if any(abs(perquery[q][m] - original[q][m]) > 1e-12 for m in METRICS)]
            target = run_path(args.root, domain, args.split, method)
            if target.exists():
                actual, _ = read_checked(target, docs, gold)
                assert {q: [d for d, _ in v] for q, v in actual.items()} == {q: [d for d, _ in v] for q, v in run.items()}, (target, '现有基线与旧run不一致，拒绝覆盖')
            else:
                write_run(target, run)
            records[domain][method] = {'source': str(src), 'source_sha256': sha(src), 'path': str(target),
                                       'metrics': average(perquery), 'original_score_metrics': average(original),
                                       'tie_changed_topics': changed, 'independent_max_difference': diff,
                                       'original_score_tie_reconstruction_max_difference': tie_error,
                                       'imported_cache': True, 'fresh_generation_seconds': None,
                                       'legacy_score_precision': 'original source values retained; imported ranks encoded with strictly decreasing evaluation scores'}
            evidence[domain][method] = {'source': str(src), 'source_sha256': sha(src),
                'rank_metrics_perquery': perquery, 'original_score_metrics_perquery': original,
                'changed_topics': {q: {'rank_order': [d for d, _ in run[q]],
                    'original_score_order': [d for d, _ in score_order[q]],
                    'source_scores_in_rank_order': run[q],
                    'delta_rank_minus_original_score': {m: perquery[q][m] - original[q][m] for m in METRICS}}
                    for q in changed}}
        print(domain, records[domain], flush=True)
    result = {'split': args.split, 'domains': records,
              'macro': {b: {m: float(np.mean([r[b]['metrics'][m] for r in records.values()])) for m in METRICS} for b in BASELINES},
              'original_score_macro': {b: {m: float(np.mean([r[b]['original_score_metrics'][m] for r in records.values()])) for m in METRICS} for b in BASELINES},
              'protocol': {'canonical': 'saved source rank preserved; strictly decreasing exported evaluation scores',
                           'legacy_anchor': 'original source scores evaluated by pytrec_eval, ties descending docID',
                           'discrepancy': 'rank-versus-original-score metric differences arise from tie ordering, not method improvement; identical-content document aliases can have different relevance IDs',
                           'prediction_or_setting_changed': False},
              'perquery_evidence_path': str(args.root / f'metrics/baselines_{args.split}_protocol_perquery.json')}
    dump(args.root / f'metrics/baselines_{args.split}_protocol_perquery.json', evidence)
    if args.split == 'dev' and set(args.domains) == set(config()['domains']):
        for method, expected in {'b0': (.18267, .55607), 'b1': (.43787, .82171), 'b2': (.36216, .75946)}.items():
            for metric, value in zip(METRICS[:2], expected):
                assert abs(result['original_score_macro'][method][metric] - value) < .000006, (method, metric, '原score协议旧锚点偏离')
        result['original_anchor_verified'] = True
    else:
        result['original_anchor_verified'] = None
    dump(args.root / f'metrics/baselines_{args.split}.json', result)
    return result


def cluster_bootstrap(perquery, baseline, rows_by_domain, count=2000, seed=42):
    rng = np.random.default_rng(seed)
    draws = np.zeros((count, len(METRICS)), dtype=np.float64)
    for domain, rows in rows_by_domain.items():
        clusters = defaultdict(list)
        for row in rows:
            q = row['topic']
            clusters[row['conversation']].append([perquery[domain][q][m] - baseline[domain][q][m] for m in METRICS])
        values = list(clusters.values())
        sums = np.asarray([np.sum(v, axis=0) for v in values])
        sizes = np.asarray([len(v) for v in values])
        indices = rng.integers(0, len(values), size=(count, len(values)))
        draws += sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:, None] / len(rows_by_domain)
    return {m: {'low': float(np.quantile(draws[:, i], .025)), 'high': float(np.quantile(draws[:, i], .975))}
            for i, m in enumerate(METRICS)}


def evaluate(args):
    methods = args.methods or [*BASELINES, *config()['methods']]
    result = {'split': args.split, 'expected_domains': args.domains, 'expected_methods': methods,
              'complete': True, 'domains': {}, 'macro': {}, 'missing': [], 'invariants': [],
              'bootstrap': {'unit': 'within-domain complete conversation', 'samples': args.bootstrap, 'seed': 42},
              'mrr_definition': 'reciprocal first positive rank, cutoff100', 'score_reference': 'TREC exported rank order',
              'exploratory': 'dev曾在旧实验查看，非盲测；多方法比较与选择偏差未校正'}
    all_perquery = {m: {} for m in methods}
    rows_by_domain = {}
    for domain in args.domains:
        docs, rows, gold, dropped = domain_data(domain, args.split)
        rows_by_domain[domain] = rows
        result['domains'][domain] = {}
        runs = {}
        for method in methods:
            path = run_path(args.root, domain, args.split, method)
            if not path.exists():
                result['missing'].append({'domain': domain, 'method': method, 'path': str(path)})
                result['complete'] = False
                continue
            run, missing = read_checked(path, docs, gold, allow_missing=args.allow_incomplete)
            if missing:
                result['complete'] = False
                result['missing'].append({'domain': domain, 'method': method, 'topics': missing})
            perquery = score_run(run, gold)
            diff = verify_trec_eval(run, gold, perquery)
            all_perquery[method][domain] = perquery
            runs[method] = run
            result['domains'][domain][method] = {'metrics': average(perquery), 'topics': len(gold),
                  'missing_topics': missing, 'corpus_out_judgments_dropped': dropped,
                  'run_path': str(path), 'run_sha256': sha(path), 'independent_max_difference': diff}
        pairs = [(m,'b1') for m in runs if m.startswith(('01_nb','02_lr','03_mlp','05_dan'))]
        pairs.append(('15_qwenrerank','14_hybrid'))
        for method, base in pairs:
            if method not in runs or base not in runs:
                continue
            for q in gold:
                assert {d for d, _ in runs[method].get(q, [])} == {d for d, _ in runs[base].get(q, [])}, (domain, method, base, q, '候选集合改变')
                assert all_perquery[method][domain][q]['recall_100'] == all_perquery[base][domain][q]['recall_100']
            result['invariants'].append({'domain': domain, 'method': method, 'candidate_reference': base, 'passed': True})
        print(domain, list(result['domains'][domain]), flush=True)
    for method in methods:
        if set(all_perquery[method]) != set(args.domains):
            continue
        macro = {m: float(np.mean([average(v)[m] for v in all_perquery[method].values()])) for m in METRICS}
        if 'b1' in all_perquery and set(all_perquery['b1']) == set(args.domains):
            base = {m: float(np.mean([average(v)[m] for v in all_perquery['b1'].values()])) for m in METRICS}
            macro['delta_b1'] = {m: macro[m] - base[m] for m in METRICS}
            if args.bootstrap:
                macro['delta_b1_ci95'] = cluster_bootstrap(all_perquery[method], all_perquery['b1'], rows_by_domain, args.bootstrap)
        result['macro'][method] = macro
    label = args.label or args.split
    result['scope'] = {'all_11_domains': set(args.domains) == set(config()['domains']),
                       'all_18_main_methods': set(BASELINES) | set(config()['methods']) <= set(methods)}
    result['full_experiment_complete'] = result['complete'] and all(result['scope'].values())
    dump(args.root / f'metrics/{label}.json', result)
    dump(args.root / f'metrics/{label}_perquery.json', all_perquery)
    assert args.allow_incomplete or result['complete'], ('实验未完整', result['missing'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--domains', nargs='+', default=config()['domains'])
    p.add_argument('--stage', choices=('protocol', 'baselines', 'evaluate'), required=True)
    p.add_argument('--split', choices=('train', 'valid', 'dev'), default='valid')
    p.add_argument('--methods', nargs='+')
    p.add_argument('--label', help='审计输出标签，例如dev_ablations；不会覆盖主dev审计')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--skip-source-verification', action='store_true', help='离线审计时显式关闭固定版本在线元数据核验')
    p.add_argument('--bootstrap', type=int, default=2000)
    args = p.parse_args()
    assert args.label is None or re.fullmatch(r'[A-Za-z0-9_-]+', args.label), '非法输出标签'
    result = globals()[args.stage](args)
    print(json.dumps(result.get('macro', result.get('totals', {})), indent=2))


if __name__ == '__main__':
    main()
