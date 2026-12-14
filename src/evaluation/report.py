"""从独立审计结果生成主表、分域表、成败案例与可复查产物清单。

用法: .venv/bin/python src/evaluation/report.py --root ... --split dev
报告只转录实际存在的审计产物。缺失项明确保留，不把启动或缓存当作完成。
"""

import sys
import argparse
from collections import defaultdict
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import DEFAULT_ROOT, REPO, config, dump
from evaluation.audit import BASELINES, METRICS, domain_data

NAMES = {'b0': '当前追问 + 官方BM25', 'b1': '全历史 + 官方BM25', 'b2': 'ConvSearch-R1迁移推理 + BM25'}


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def number(value):
    return '未记录' if value is None else f'{value:.5f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', '<br>') for v in row) + ' |' for row in rows]])


def inventory(root):
    records = []
    for folder in ('status', 'timing', 'manifests'):
        for path in sorted((root / folder).rglob('*.json')) if (root / folder).exists() else []:
            value = load(path)
            records.append({'path': str(path), 'content': value})
    return records


def case_rewrite(root, domain, split, method, topic):
    if method == 'b2':
        folder = REPO / ('runs/expanded/train' if split == 'valid' else 'runs/final/dev') / domain
        for path in folder.glob('rewrites.*.jsonl'):
            for line in path.read_text().splitlines():
                record = json.loads(line)
                if record['topic'] == topic:
                    return {'rewrite':record.get('rewrite'), 'parse_ok':record.get('parse_ok'), 'source':str(path)}
    if method.startswith('06_bigru'):
        path = root / 'classical' / domain / f'{split}.{method}.rewrites.json'
        values = load(path, {})
        if topic in values:
            return {k:v for k,v in values[topic].items() if k in ('query','selected','fallback')}
    path = root / domain / split / 'rewrites' / f'{method}.json'
    values = load(path, {})
    record = values.get('rows', {}).get(topic)
    if record:
        return {k:v for k,v in record.items() if k in ('queries','selected_words','keywords','semantic',
                 'fallback','keyword_fallback','semantic_fallback','raw','output_truncated')}
    return None


def cases(root, split, perquery, methods, limit):
    """固定规则：每方法最大正差、最大负差、按(domain,topic)首个无变化。"""
    selected = []
    if 'b1' not in perquery:
        return selected
    rows = {}
    for domain in config()['domains']:
        _, domain_rows, gold, _ = domain_data(domain, split)
        rows[domain] = ({r['topic']: r for r in domain_rows}, gold)
    for method in methods:
        if method == 'b1' or method not in perquery:
            continue
        differences = []
        for domain, values in perquery[method].items():
            baseline = perquery['b1'].get(domain, {})
            for q, value in values.items():
                if q in baseline:
                    differences.append((value['ndcg_cut_10'] - baseline[q]['ndcg_cut_10'], domain, q))
        positive = sorted((v for v in differences if v[0] > 1e-12), key=lambda v: (-v[0], v[1], v[2]))[:limit]
        negative = sorted((v for v in differences if v[0] < -1e-12), key=lambda v: (v[0], v[1], v[2]))[:limit]
        tied = sorted((v for v in differences if abs(v[0]) <= 1e-12), key=lambda v: (v[1], v[2]))[:limit]
        for kind, chosen in (('improve', positive), ('worse', negative), ('tie', tied)):
            for delta, domain, q in chosen:
                row = rows[domain][0][q]
                # 文档内容不回流到任何生成任务。只在事后案例保存相关文档ID与名次。
                ranks = {}
                for route in ('b1', method):
                    path = root / domain / split / f'{route}.trec'
                    ranks[route] = {}
                    for line in path.read_text().splitlines():
                        topic, _, doc, rank, _, _ = line.split()
                        if topic == q and rows[domain][1][q].get(doc, 0) > 0:
                            ranks[route][doc] = int(rank)
                selected.append({'method': method, 'kind': kind, 'delta_ndcg10': delta,
                                 'domain': domain, 'topic': q, 'query': row['query'], 'history': row['history'],
                                 'rewrite_or_selection':case_rewrite(root, domain, split, method, q),
                                 'relevant_doc_ranks_in_top100': ranks,
                                 'relevant_doc_ids': [d for d, rel in rows[domain][1][q].items() if rel > 0],
                                 'metrics': {route: perquery[route][domain][q] for route in ('b1', method)}})
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--split', choices=('valid', 'dev'), default='dev')
    p.add_argument('--output', type=Path)
    p.add_argument('--cases-per-kind', type=int, default=2)
    args = p.parse_args()
    result = load(args.root / f'metrics/{args.split}.json')
    assert result is not None, '先执行独立 evaluation/audit.py 的 evaluate'
    perquery = load(args.root / f'metrics/{args.split}_perquery.json', {})
    methods = [*BASELINES, *config()['methods']]
    methods += [m for m in result['expected_methods'] if m not in methods]
    names = {**NAMES, **config()['methods']}
    lines = [f'# RETECO十五方案 {args.split} 实际运行报告', '',
             '本报告由保存的TREC文件独立复算。主指标先在域内按有效qrels话题平均，再对11域等权平均。', '',
             f"完整18方法×11域状态：{'完整' if result.get('full_experiment_complete', False) else '未完成'}；本次审计请求范围{'完整' if result['complete'] else '未完整'}；预期域数 {len(result['expected_domains'])}。", '',
             'ConvSearch-R1为EMNLP 2025公开权重的RETECO迁移推理；M11为双视角提示与融合改编，不是DVCQR完整复现。旧dev结果已查看，本轮是探索性比较。', '',
             '## 主表', '']
    rows = []
    for method in methods:
        macro = result['macro'].get(method, {})
        delta = macro.get('delta_b1', {}).get('ndcg_cut_10')
        ci = macro.get('delta_b1_ci95', {}).get('ndcg_cut_10')
        available = [d for d, records in result['domains'].items() if method in records]
        rows.append([method, names.get(method, method), *(number(macro.get(m)) for m in METRICS), number(delta),
                     f"[{ci['low']:.5f}, {ci['high']:.5f}]" if ci else '未计算', f'{len(available)}/{len(result["expected_domains"])}'])
    lines += [table(['ID', '方法', 'nDCG@10', 'Recall@100', 'MRR@100', 'Δ nDCG vs B1', '对话bootstrap 95%区间', '完整域'], rows), '',
              '区间按域内完整对话重采样，保留同一对话轮次的依赖；多方法比较与选择的乐观偏差未校正。MRR在保存的前100截断。', '']
    for metric in METRICS:
        lines += [f'## 分域 {metric}', '']
        lines.append(table(['域', *methods], [[domain, *[number(records.get(m, {}).get('metrics', {}).get(metric)) for m in methods]] for domain, records in result['domains'].items()]))
        lines.append('')
    lines += ['## 完整性与候选天花板', '',
              f"缺失记录：{len(result['missing'])}；候选集合不变量通过项：{len(result['invariants'])}。", '',
              'M01/M02/M03/M05固定B1前100集合；M15固定M14前100集合，因此其Recall@100须逐query一致。混合多路合集的覆盖不得代替最终前100 Recall。', '',
              '## 真实成本与来源', '',
              '原始成本/状态清单见同目录 inventory.json。缺少的加载、训练、编码、在线均值/P50/P95、吞吐、峰值显存或回退率均视为未记录，不能从总墙钟时间推测。导入的旧B2缓存不计为本轮新生成时间。', '']
    inv = inventory(args.root)
    for record in inv:
        content = record['content']
        if not isinstance(content, dict):
            continue
        summary = {k: content[k] for k in ('stage', 'code_sha', 'gpu', 'seconds', 'started_at', 'finished_at', 'state', 'status', 'model_revision', 'samples', 'documents') if k in content}
        lines += [f"- `{record['path']}`：{json.dumps(summary, ensure_ascii=False)}"]
    costs = load(args.root / f'reports/{args.split}_costs.json')
    if costs:
        lines += ['', '## 实测在线组件成本', '',
                  '以下为实际测得组件时间之和，包含可复用组件的原始计算成本，排除缓存读取；并非并发服务的端到端墙钟。生成按实际batch摊销。', '']
        lines.append(table(['方法', '均值秒', 'P50秒', 'P95秒', 'query/组件秒', '计时完整'],
            [[m, *[number((v.get('online') or {}).get(k)) for k in ('mean_seconds', 'p50_seconds', 'p95_seconds', 'queries_per_sum_component_second')], v['all_domains_complete']]
             for m, v in costs['online'].items()]))
        lines += ['', '固定种子稳定性：', '', '```json', json.dumps(costs['stability'], ensure_ascii=False, indent=2), '```',
                  '', '配对消融差值（前项减后项）：', '', '```json', json.dumps(costs['paired_ablations'], ensure_ascii=False, indent=2), '```',
                  '', '候选合集覆盖独立列在成本JSON的candidate_union字段，不能当作最终Recall@100。', '']
    lines += ['', '## Run清单', '']
    lines.append(table(['域', '方法', '路径', 'SHA256'], [[d, m, r['run_path'], r['run_sha256']] for d, records in result['domains'].items() for m, r in records.items()]))
    lines += ['', '## 案例与消融', '',
              'cases.json按每方法nDCG最大正差、最大负差以及固定字典序无变化选取，各类最多固定数量；包含原追问、历史、金标ID和前100相关文档名次。消融应作为独立method参数纳入审计，缺失消融不能用主表替代。', '',
              '至少核验：BiGRU移除当前问题条件/固定选历史词；DAN去交互；双视角交换检索器/两路同用M09；B1→DIVER→混合→重排。神经方案固定种子全部报告。', '']
    output = args.output or args.root / f'reports/{args.split}.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.root / f'reports/{args.split}_diagnostics.md'
    if diagnostics_path.exists():
        lines += ['', diagnostics_path.read_text()]
    output.write_text('\n'.join(lines))
    dump(output.parent / 'inventory.json', inv)
    dump(output.parent / 'cases.json', cases(args.root, args.split, perquery, methods, args.cases_per_kind))
    dump(output.parent / 'summary.json', {'complete': result.get('full_experiment_complete', False), 'requested_scope_complete': result['complete'], 'macro': result['macro'], 'missing': result['missing'], 'report': str(output)})
    print(output)


if __name__ == '__main__':
    main()
