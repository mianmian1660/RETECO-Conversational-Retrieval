"""第三轮进度汇总：每域/每模型完成量与预计剩余工时。

以 ``T/manifests/jobs.json`` 的任务图、账本状态、evidence 的 topic 集合和
逐篇分数文件里的 ``stats`` 为依据，输出：
- 每个 (scope, stage, model, protocol, domain, split) 组的完成 topic / 缺 topic；
- 已测 pairs 与 evidence 期望 pairs 的比例；
- 由实测 pairs/秒推算的剩余秒数与小时数（没有实测吞吐时写 null，不臆造）；
- 每域、每模型汇总，以及按卡的剩余 GPU 小时与保守墙钟估计。

CLI::

    python src/pipeline/round3_collect.py --root T [--scope valid|dev] [--json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time

from common.base import dump
from pipeline import round3_ledger as ledger
from pipeline.round3_run import load_config

SCORE_STAGES = ('scores', 'thinking', 'recall', 'lw')
WINDOWS_PER_TURN = 14
LW_ORDERS = 2


def evidence_path(root, job):
    return Path(root) / 'evidence' / str(job.get('domain')) / f"{job.get('split')}.json"


def load_evidence(root, job):
    path = evidence_path(root, job)
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        return None
    return value.get('topics') if isinstance(value.get('topics'), dict) else None


def expected_pairs(topics, protocol):
    if not topics:
        return None
    if protocol == 'top100':
        return sum(len(item.get('candidates', [])) + len(item.get('tail', []))
                   for item in topics.values())
    return sum(len(item.get('candidates', [])) for item in topics.values())


def group_files(root, jobs):
    files = []
    for job in jobs:
        for pattern in job.get('artifacts', []):
            for path in sorted(Path(root).glob(pattern)):
                if path.is_file() and not path.name.endswith('.tmp'):
                    files.append(path)
    return sorted(set(files))


def group_metrics(root, members):
    first = members[0]
    topics = load_evidence(root, first)
    covered, pairs, seconds, failed, windows = set(), 0, 0.0, 0, 0
    files = group_files(root, members)
    for path in files:
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(value.get('topics'), dict):
            covered.update(value['topics'])
        stats = value.get('stats') or {}
        pairs += int(stats.get('pairs') or 0)
        seconds += float(stats.get('seconds') or 0)
        failed += int(stats.get('failed') or 0)
        windows += int(stats.get('windows') or 0)
    expected = expected_pairs(topics, first.get('protocol')) if topics else None
    if first.get('stage') == 'lw' and topics:
        expected = len(topics) * WINDOWS_PER_TURN * LW_ORDERS
    complete = all((ledger.load_record(root, job['id']) or {}).get('status') == 'succeeded'
                   for job in members)
    if topics:
        covered_expected = len(covered & set(topics))
        missing = len(topics) - covered_expected
    else:
        covered_expected = None
        missing = None
    return {'scope': first.get('scope'), 'stage': first.get('stage'),
            'model': first.get('model'), 'protocol': first.get('protocol'),
            'template': first.get('template') or 'native',
            'order': first.get('order') or '',
            'domain': first.get('domain'), 'split': first.get('split'),
            'shard_jobs': [job['id'] for job in members],
            'files': len(files), 'jobs_complete': complete,
            'expected_topics': len(topics) if topics else None,
            'covered_topics': covered_expected, 'missing_topics': missing,
            'expected_pairs': expected,
            'measured_pairs': pairs, 'measured_windows': windows,
            'failed_pairs': failed, 'measured_seconds': seconds,
            'pairs_per_second': ((windows / seconds) if seconds > 0 and windows
                                 and first.get('stage') == 'lw'
                                 else (pairs / seconds) if seconds > 0 and pairs else None)}


def remaining_seconds(entry):
    if entry['pairs_per_second'] is None or entry['expected_pairs'] is None:
        return None
    measured = entry['measured_windows'] if entry['stage'] == 'lw' and entry['measured_windows'] \
        else entry['measured_pairs']
    remaining = max(0, entry['expected_pairs'] - measured)
    return remaining / entry['pairs_per_second']


def collect(root, cfg, scope=None):
    root = Path(root)
    plan = root / 'manifests/jobs.json'
    assert plan.exists(), f'缺少任务计划 {plan}'
    jobs = json.loads(plan.read_text(encoding='utf-8')).get('jobs', [])
    selected = [job for job in jobs
                if (not scope or job.get('scope') in scope)
                and job.get('stage') in SCORE_STAGES]
    groups = {}
    for job in selected:
        key = (job.get('scope'), job.get('stage'), job.get('model'), job.get('protocol'),
               job.get('domain'), job.get('split'), job.get('template') or 'native',
               job.get('order') or '')
        groups.setdefault(key, []).append(job)
    entries = [group_metrics(root, members) for _, members in sorted(groups.items())]
    for entry in entries:
        entry['remaining_seconds'] = remaining_seconds(entry)
        entry['remaining_hours'] = (entry['remaining_seconds'] / 3600
                                    if entry['remaining_seconds'] is not None else None)
        entry['complete'] = (entry['jobs_complete']
                             and (entry['missing_topics'] in (0, None)))

    by_domain, by_model = {}, {}
    for entry in entries:
        domain_key = f"{entry['scope']}:{entry['domain']}"
        domain = by_domain.setdefault(domain_key, {
            'scope': entry['scope'], 'domain': entry['domain'],
            'groups': 0, 'complete_groups': 0, 'missing_topics': 0,
            'expected_topics': 0, 'covered_topics': 0})
        domain['groups'] += 1
        domain['complete_groups'] += int(entry['complete'])
        if entry['missing_topics'] is not None:
            domain['missing_topics'] = max(domain['missing_topics'], entry['missing_topics'])
        if entry['expected_topics'] is not None:
            domain['expected_topics'] = max(domain['expected_topics'], entry['expected_topics'])
            domain['covered_topics'] = max(domain['covered_topics'],
                                           entry['covered_topics'] or 0)
        model_key = f"{entry['scope']}:{entry['model']}"
        model = by_model.setdefault(model_key, {
            'scope': entry['scope'], 'model': entry['model'],
            'groups': 0, 'complete_groups': 0, 'expected_pairs': 0,
            'measured_pairs': 0, 'remaining_pairs': None,
            'remaining_hours': 0.0, 'measured_seconds': 0.0})
        model['groups'] += 1
        model['complete_groups'] += int(entry['complete'])
        if entry['expected_pairs'] is not None:
            model['expected_pairs'] += entry['expected_pairs']
        model['measured_pairs'] += entry['measured_pairs']
        model['measured_seconds'] += entry['measured_seconds']
        if entry['remaining_seconds'] is not None:
            model['remaining_hours'] += entry['remaining_seconds'] / 3600
            model['remaining_pairs'] = (model['remaining_pairs'] or 0) + max(
                0, entry['expected_pairs'] - entry['measured_pairs'])
    for model in by_model.values():
        model['percent_complete'] = (
            100.0 * model['measured_pairs'] / model['expected_pairs']
            if model['expected_pairs'] else None)

    # 剩余墙钟：把每组的剩余秒数平均分给它的分片任务，再按卡相加。
    per_gpu = {}
    dual_seconds = 0.0
    for entry in entries:
        if entry['remaining_seconds'] is None:
            continue
        members = [job for job in selected
                   if (job.get('scope'), job.get('stage'), job.get('model'),
                       job.get('protocol'), job.get('domain'), job.get('split'),
                       job.get('template') or 'native', job.get('order') or '') ==
                   (entry['scope'], entry['stage'], entry['model'], entry['protocol'],
                    entry['domain'], entry['split'], entry['template'], entry['order'])]
        share = entry['remaining_seconds'] / max(len(members), 1)
        for job in members:
            gpus = [g for g in str(job.get('gpu') or '2').split(',') if g]
            if len(gpus) > 1:
                dual_seconds += share
                for gpu in gpus:
                    per_gpu[gpu] = per_gpu.get(gpu, 0.0) + share
            else:
                per_gpu[gpus[0]] = per_gpu.get(gpus[0], 0.0) + share
    lane_hours = {gpu: seconds / 3600 for gpu, seconds in sorted(per_gpu.items())}
    wall = max(lane_hours.values()) if lane_hours else None
    remaining_gpu_hours = sum(lane_hours.values()) if lane_hours else None
    return {'schema': 'round3-collect-v1', 'at': time.time(), 'root': str(root),
            'scope': sorted(scope) if scope else None,
            'groups': entries, 'by_domain': by_domain, 'by_model': by_model,
            'remaining_gpu_hours': remaining_gpu_hours,
            'remaining_lane_hours': lane_hours,
            'remaining_wall_hours_estimate': wall,
            'note': '墙钟估计为两条单卡队列中较长者；双卡任务按两卡各计一份，'
                    '未含加载、切换与串行依赖；无实测吞吐的组未计入。'}


def print_table(result):
    wall = result['remaining_wall_hours_estimate']
    gpu_hours = result['remaining_gpu_hours']
    print(f"root={result['root']} scope={result['scope']} "
          f"remaining_gpu_h={'?' if gpu_hours is None else round(gpu_hours, 2)} "
          f"wall_estimate_h={'?' if wall is None else round(wall, 2)}")
    print(f"{'scope':<10} {'model':<22} {'protocol':<15} {'domain':<20} "
          f"{'topics':>12} {'pairs':>18} {'hours':>10} complete")
    for entry in result['groups']:
        topics = ('?' if entry['expected_topics'] is None
                  else f"{entry['covered_topics']}/{entry['expected_topics']}")
        pairs = ('?' if entry['expected_pairs'] is None
                 else f"{entry['measured_pairs']}/{entry['expected_pairs']}")
        hours = '?' if entry['remaining_hours'] is None else f"{entry['remaining_hours']:.2f}"
        print(f"{entry['scope']:<10} {str(entry['model']):<22} {str(entry['protocol']):<15} "
              f"{str(entry['domain']):<20} {topics:>12} {pairs:>18} {hours:>10} "
              f"{entry['complete']}")
    print('\nPer domain:')
    for key, value in sorted(result['by_domain'].items()):
        print(f"  {key:<40} groups={value['complete_groups']}/{value['groups']} "
              f"topics={value['covered_topics']}/{value['expected_topics']} "
              f"missing={value['missing_topics']}")
    print('\nPer model:')
    for key, value in sorted(result['by_model'].items()):
        percent = ('?' if value['percent_complete'] is None
                   else f"{value['percent_complete']:.1f}%")
        print(f"  {key:<40} groups={value['complete_groups']}/{value['groups']} "
              f"pairs={value['measured_pairs']}/{value['expected_pairs']} ({percent}) "
              f"remaining_h={value['remaining_hours']:.2f}")
    print('\nRemaining per lane (hours):', result['remaining_lane_hours'])


def main():
    p = argparse.ArgumentParser(description='第三轮进度与剩余工时')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--scope', action='append', choices=('valid', 'dev', 'fullcorpus'))
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    cfg = load_config()
    result = collect(a.root, cfg, a.scope)
    dump(Path(a.root) / 'manifests/collect.json', result)
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_table(result)


if __name__ == '__main__':
    main()
