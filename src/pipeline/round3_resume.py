"""第三轮中断恢复：扫描分片状态、缺片、失败原因与精确重跑命令。

读取 ``T/manifests/jobs.json`` 与 ``T/jobs/*.json``，逐任务给出：
complete / missing / failed / running / interrupted / artifact-missing / blocked。
对逐篇打分与 LW，另外按 evidence 的 topic 集合计算覆盖与缺片，并给出对应分片任务。

``--run`` 会把失败、缺失、中断、产物缺失以及缺 topic 的分片任务重新送入
``round3_parallel.py queue --retry-failed --force-jobs ...``；其余已完成任务跳过。

CLI::

    python src/pipeline/round3_resume.py --root T [--scope valid|dev|fullcorpus] \
        [--stage scores] [--run] [--max-jobs N] [--json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import shlex
import socket
import subprocess
import time

from common.base import REPO, dump
from pipeline import round3_ledger as ledger
from pipeline.round3_run import load_config, stage_list

PARALLEL = REPO / 'src/pipeline/round3_parallel.py'
SCORE_STAGES = ('scores', 'thinking', 'recall', 'lw')
NEEDS_RERUN = ('failed', 'missing', 'interrupted', 'artifact-missing', 'corrupt')


def load_jobs(root):
    path = Path(root) / 'manifests/jobs.json'
    assert path.exists(), f'没有任务计划: {path}；先运行 round3_run.py plan 或 valid 入口'
    value = json.loads(path.read_text(encoding='utf-8'))
    return value.get('jobs', value), path


def tail(path, lines=20):
    path = Path(path)
    if not path.exists():
        return None
    try:
        content = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return None
    return '\n'.join(content[-lines:])


def evidence_topics(root, job):
    path = Path(root) / 'evidence' / str(job.get('domain')) / f"{job.get('split')}.json"
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        return None
    topics = value.get('topics')
    return set(topics) if isinstance(topics, dict) else None


def covered_topics(root, jobs):
    topics, files = set(), 0
    for job in jobs:
        for pattern in job.get('artifacts', []):
            for path in sorted(Path(root).glob(pattern)):
                if not path.is_file() or path.name.endswith('.tmp'):
                    continue
                files += 1
                try:
                    value = json.loads(path.read_text(encoding='utf-8'))
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(value.get('topics'), dict):
                    topics.update(value['topics'])
    return topics, files


def classify(root, job):
    record = ledger.load_record(root, job['id'])
    if record is None:
        return 'missing', record, ledger.artifact_state(root, job.get('artifacts'))
    status = record.get('status')
    state = ledger.artifact_state(root, job.get('artifacts'))
    if status == 'succeeded':
        if job.get('artifacts') and not state['complete']:
            return 'artifact-missing', record, state
        return 'complete', record, state
    if status == 'running':
        if ledger.pid_alive(record.get('pid')) and \
                record.get('host') == socket.gethostname():
            return 'running', record, state
        return 'interrupted', record, state
    return status or 'missing', record, state


def rerun_command(root, job, retry=False):
    gpu = job.get('gpu')
    ledger_parts = [sys.executable, str(REPO / 'src/pipeline/round3_ledger.py'), 'run',
                    '--root', str(root), '--job', job['id'], '--stage',
                    job.get('stage', '')]
    if gpu:
        ledger_parts += ['--gpu', gpu]
    if job.get('config'):
        ledger_parts += ['--config', job['config']]
    if job.get('deps'):
        ledger_parts += ['--deps', *job['deps']]
    if job.get('artifacts'):
        ledger_parts += ['--artifacts', *job['artifacts']]
    if retry:
        ledger_parts.append('--retry')
    ledger_parts += ['--'] + list(job.get('command', []))
    if not gpu:
        return shlex.join(ledger_parts)
    return shlex.join([sys.executable, str(PARALLEL), 'run', '--root', str(root),
                       '--gpu', gpu, '--label', job['id'], '--'] + ledger_parts)


def scan(root, cfg, scope=None, stages=None):
    jobs, plan_path = load_jobs(root)
    selected = [job for job in jobs
                if (not scope or job.get('scope') in scope)
                and (not stages or job.get('stage') in stages)]
    rows = {}
    for job in selected:
        status, record, state = classify(root, job)
        rows[job['id']] = {'job': job, 'status': status, 'record': record, 'artifact': state}

    # 依赖导致的阻塞单独标出，避免把等待误报为可重跑。
    changed = True
    while changed:
        changed = False
        for job in selected:
            row = rows[job['id']]
            if row['status'] in ('complete', 'running', 'blocked'):
                continue
            if any((rows.get(dep) or {}).get('status') in
                   ('failed', 'blocked', 'missing', 'interrupted', 'artifact-missing')
                   for dep in job.get('deps', [])):
                row['status'] = 'blocked'
                changed = True

    groups = {}
    for job in selected:
        if job.get('stage') not in SCORE_STAGES or job.get('protocol') == 'lw':
            continue
        key = (job.get('scope'), job.get('stage'), job.get('model'),
               job.get('protocol'), job.get('domain'), job.get('split'),
               job.get('template') or 'native', job.get('order') or '')
        groups.setdefault(key, []).append(job)
    coverage = {}
    for key, members in groups.items():
        expected = evidence_topics(root, members[0])
        if expected is None:
            continue
        covered, files = covered_topics(root, members)
        missing = sorted(expected - covered)
        entry = {'scope': key[0], 'stage': key[1], 'model': key[2], 'protocol': key[3],
                 'domain': key[4], 'split': key[5], 'template': key[6],
                 'order': key[7], 'expected_topics': len(expected),
                 'covered_topics': len(covered & expected), 'missing_topics': len(missing),
                 'missing_sample': missing[:20], 'files': files,
                 'shard_jobs': [job['id'] for job in members]}
        coverage['|'.join(str(part) for part in key)] = entry

    incomplete = [entry for entry in coverage.values() if entry['missing_topics'] > 0]
    for entry in incomplete:
        for job_id in entry['shard_jobs']:
            if rows[job_id]['status'] == 'complete':
                rows[job_id]['status'] = 'incomplete-topics'
                rows[job_id]['coverage'] = entry

    summary = {}
    for row in rows.values():
        summary[row['status']] = summary.get(row['status'], 0) + 1
    rerun = []
    for job_id, row in sorted(rows.items()):
        status = row['status']
        if status not in NEEDS_RERUN + ('incomplete-topics', 'blocked'):
            continue
        record = row['record'] or {}
        rerun.append({
            'job': job_id, 'stage': row['job'].get('stage'), 'scope': row['job'].get('scope'),
            'status': status, 'gpu': row['job'].get('gpu'),
            'deps': row['job'].get('deps'),
            'returncode': record.get('returncode'),
            'error': (record.get('error') or '')[:4000] or None,
            'log': record.get('log'),
            'log_tail': tail(record['log']) if record.get('log') else None,
            'rerun': rerun_command(root, row['job'], retry=status in NEEDS_RERUN),
        })
    result = {'schema': 'round3-resume-v1', 'at': time.time(), 'root': str(root),
              'plan': str(plan_path), 'scope': sorted(scope) if scope else None,
              'stages': sorted(stages) if stages else None,
              'summary': summary, 'jobs': rerun, 'coverage': coverage,
              'incomplete_groups': len(incomplete),
              'complete': not rerun and not incomplete}
    return result, jobs, rows


def main():
    p = argparse.ArgumentParser(description='第三轮中断恢复扫描')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--scope', action='append', choices=('valid', 'dev', 'fullcorpus'))
    p.add_argument('--stage', action='append')
    p.add_argument('--run', action='store_true', help='按扫描结果重跑缺失/失败/缺 topic 的任务')
    p.add_argument('--max-jobs', type=int, default=0)
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    cfg = load_config()
    stages = stage_list(a.stage) if a.stage else None
    result, jobs, rows = scan(a.root, cfg, a.scope, stages)
    dump(a.root / 'manifests/resume.json', result)
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"root={result['root']} summary={result['summary']} "
              f"incomplete_groups={result['incomplete_groups']}")
        for item in result['jobs']:
            print(f"\n[{item['status']}] {item['job']} stage={item['stage']} gpu={item['gpu']}")
            if item.get('error'):
                print('  error:', item['error'].splitlines()[0][:300])
            if item.get('log_tail'):
                print('  log tail:', item['log_tail'].splitlines()[-1][:300])
            print('  rerun:', item['rerun'])
    if a.run:
        scope = a.scope or sorted({job.get('scope') for job in jobs if job.get('scope')})
        selected = [row for row in rows.values() if row['status'] in NEEDS_RERUN +
                    ('incomplete-topics',) and row['status'] != 'blocked']
        if not selected:
            print(json.dumps({'resume': 'nothing-to-run', 'complete': result['complete']},
                             ensure_ascii=False))
            return
        run_stages = sorted({row['job'].get('stage') for row in selected})
        force = sorted({row['job']['id'] for row in selected})
        command = [sys.executable, str(PARALLEL), 'queue', '--root', str(a.root),
                   '--jobs-file', str(Path(a.root) / 'manifests/jobs.json'),
                   '--stages', ','.join(run_stages), '--retry-failed',
                   '--force-jobs', ','.join(force)]
        for each in scope:
            command += ['--scope', each]
        if a.max_jobs:
            command += ['--max-jobs', str(a.max_jobs)]
        print(json.dumps({'resume_command': command}, ensure_ascii=False), flush=True)
        sys.exit(subprocess.run(command, cwd=REPO).returncode)


if __name__ == '__main__':
    main()
