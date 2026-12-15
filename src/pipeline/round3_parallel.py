"""第三轮单卡任务队列与双卡文件锁。

规则（执行前以当次 nvidia-smi 为准）：
- 只允许物理 GPU 2、3；
- 单卡任务只取对应卡锁，因此两张卡上的不同任务可以并行；
- 双卡任务（``--gpu 2,3``）按固定顺序先取 gpu2 锁、再取 gpu3 锁；任一失败立即释放已取的锁；
- 每次真正启动子进程前，用 nvidia-smi 记录卡号、UUID、占用与剩余显存，
  写到 ``T/manifests/gpu/`` 下的 JSON 与原始文本；
- ``queue`` 读取 ``T/manifests/jobs.json`` 的依赖图，最多同时运行两个单卡任务，
  双卡任务只在两卡都空闲时启动；失败任务不会连坐独立组，只会阻塞其依赖者。

锁文件默认位于 ``/tmp/reteco-round3-gpu2.lock``、``/tmp/reteco-round3-gpu3.lock``，
可用 ``ROUND3_LOCK_DIR`` 改目录。

CLI::

    python src/pipeline/round3_parallel.py snapshot --root T [--gpus 2,3]
    python src/pipeline/round3_parallel.py run --root T --gpu 2,3 [--label JOB] -- cmd ...
    python src/pipeline/round3_parallel.py queue --root T --jobs-file T/manifests/jobs.json \
        [--scope valid|dev|fullcorpus] [--stages a,b] [--max-jobs N] [--retry-failed] [--dry-run]
    python src/pipeline/round3_parallel.py status --root T
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone

from common.base import REPO, dump
from pipeline.round3_ledger import load_record

PARALLEL = Path(__file__).resolve()
LEDGER = PARALLEL.with_name('round3_ledger.py')
LOCK_DIR = Path(os.environ.get('ROUND3_LOCK_DIR', '/tmp'))
GPU_LOCK = {gpu: LOCK_DIR / f'reteco-round3-gpu{gpu}.lock' for gpu in ('2', '3')}
ALLOWED_GPUS = ('2', '3')


def utc_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def assert_server():
    assert Path.home().as_posix().startswith('/home/'), 'GPU 实验只在服务器运行'


def parse_gpus(value):
    if value in (None, '', 'none'):
        return []
    parts = [p.strip() for p in str(value).split(',') if p.strip()]
    bad = [p for p in parts if p not in ALLOWED_GPUS]
    assert not bad, f'只允许物理 GPU 2、3，收到 {bad}'
    return sorted(parts)


class GpuLocks:
    """按固定顺序获取多把卡锁；失败时释放已取的锁。"""

    def __init__(self, gpus, timeout=None):
        self.gpus = parse_gpus(','.join(gpus) if isinstance(gpus, (list, tuple)) else gpus)
        assert self.gpus, '至少需要一张卡'
        self.timeout = timeout
        self.handles = []

    def _acquire(self, gpu):
        handle = GPU_LOCK[gpu].open('a')
        if not self.timeout:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return handle
        deadline = time.monotonic() + float(self.timeout)
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    handle.close()
                    raise TimeoutError(f'GPU {gpu} 锁等待超过 {self.timeout}s')
                time.sleep(1)

    def __enter__(self):
        try:
            for gpu in sorted(self.gpus):
                self.handles.append(self._acquire(gpu))
        except BaseException:
            self.release()
            raise
        return self

    def release(self):
        while self.handles:
            handle = self.handles.pop()
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()

    def __exit__(self, *exc):
        self.release()
        return False


def gpu_snapshot(root, gpus, label='snapshot', config=None):
    """调用 nvidia-smi 记录卡号、UUID、占用与剩余显存；返回结构化快照。"""
    assert_server()
    gpus = parse_gpus(','.join(gpus) if isinstance(gpus, (list, tuple)) else gpus)
    query = 'index,uuid,pci.bus_id,name,memory.total,memory.used,memory.free,utilization.gpu'
    raw = subprocess.check_output(['nvidia-smi', '-i', ','.join(gpus), '--query-gpu=' + query,
                                   '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in raw.strip().splitlines():
        fields = [field.strip() for field in line.split(',')]
        assert len(fields) == 8, line
        index, uuid, bus, name, total, used, free, util = fields
        assert index in gpus, f'nvidia-smi 返回未授权卡号 {index}'
        rows.append({'index': index, 'uuid': uuid, 'pci_bus_id': bus, 'name': name,
                     'memory_total_mib': int(float(total)), 'memory_used_mib': int(float(used)),
                     'memory_free_mib': int(float(free)), 'utilization_gpu_pct': int(float(util))})
    missing = sorted(set(gpus) - {row['index'] for row in rows})
    assert not missing, f'nvidia-smi 未找到 GPU {missing}'
    if config:
        expected = json.loads(Path(config).read_text(encoding='utf-8')).get('gpu_uuid', {})
        for row in rows:
            if str(row['index']) in expected:
                assert row['uuid'] == expected[str(row['index'])], \
                    f"GPU {row['index']} UUID 与配置不符: {row['uuid']}"
    full = subprocess.check_output(['nvidia-smi'], text=True)
    folder = Path(root) / 'manifests/gpu'
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f'{utc_stamp()}-{label}'
    record = {'at': time.time(), 'utc': datetime.now(timezone.utc).isoformat(),
              'requested': gpus, 'gpus': rows,
              'query_command': ['nvidia-smi', '-i', ','.join(gpus), '--query-gpu=' + query,
                                '--format=csv,noheader,nounits']}
    dump(base.with_suffix('.json'), record)
    base.with_suffix('.txt').write_text(full, encoding='utf-8')
    record['path'] = str(base.with_suffix('.json'))
    record['raw_path'] = str(base.with_suffix('.txt'))
    return record


def cmd_snapshot(a):
    assert_server()
    record = gpu_snapshot(a.root, a.gpus, 'snapshot', a.config)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def cmd_run(a):
    assert_server()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    assert command, '缺少子命令；用 -- command ...'
    gpus = parse_gpus(a.gpu)
    with GpuLocks(gpus, a.timeout):
        snapshot = gpu_snapshot(a.root, gpus, a.label or 'run', a.config)
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(gpus),
               'ROUND3_GPU_LOCK': ','.join(gpus)}
        started = time.time()
        code = subprocess.run(command, cwd=REPO, env=env).returncode
        result = {'label': a.label, 'gpus': gpus, 'returncode': code,
                  'seconds': time.time() - started, 'snapshot': snapshot['path']}
        print(json.dumps(result, ensure_ascii=False), flush=True)
    sys.exit(code)


def load_jobs(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    jobs = value['jobs'] if isinstance(value, dict) else value
    ids = [job['id'] for job in jobs]
    assert len(ids) == len(set(ids)), 'jobs.json 存在重复任务 id'
    known = set(ids)
    for job in jobs:
        missing = [dep for dep in job.get('deps', []) if dep not in known]
        assert not missing, f'{job["id"]} 依赖未登记任务 {missing}'
    return jobs


def topological(jobs):
    order, visiting, done = [], set(), set()

    def visit(job_id, by_id):
        if job_id in done:
            return
        assert job_id not in visiting, f'依赖图存在环: {job_id}'
        visiting.add(job_id)
        for dep in by_id[job_id].get('deps', []):
            visit(dep, by_id)
        visiting.remove(job_id)
        done.add(job_id)
        order.append(by_id[job_id])

    by_id = {job['id']: job for job in jobs}
    for job in jobs:
        visit(job['id'], by_id)
    return order


def job_complete(root, job):
    record = load_record(root, job['id']) or {}
    if record.get('status') != 'succeeded':
        return False
    if not job.get('artifacts'):
        return True
    state = record.get('artifacts') or {}
    return bool(state.get('complete'))


def dep_status(root, job):
    return {dep: (load_record(root, dep) or {}).get('status', 'missing') for dep in job.get('deps', [])}


def queue_command(root, job, retry_failed, force=False):
    gpu = job.get('gpu')
    config = job.get('config') or str(REPO / 'configs/round3.json')
    ledger_cmd = [sys.executable, str(LEDGER), 'run', '--root', str(root),
                  '--job', job['id'], '--stage', job.get('stage', ''),
                  '--config', str(config)]
    if gpu:
        ledger_cmd += ['--gpu', gpu]
    if job.get('deps'):
        ledger_cmd += ['--deps', *job['deps']]
    if job.get('artifacts'):
        ledger_cmd += ['--artifacts', *job['artifacts']]
    if retry_failed or force:
        ledger_cmd.append('--retry')
    ledger_cmd += ['--'] + list(job['command'])
    if not gpu:
        return ledger_cmd  # CPU 任务不需要卡锁，也不占 GPU lane
    return [sys.executable, str(PARALLEL), 'run', '--root', str(root), '--gpu', gpu,
            '--label', job['id'], '--'] + ledger_cmd


def cmd_queue(a):
    jobs = load_jobs(a.jobs_file)
    ordered = topological(jobs)
    scope = set(a.scope) if a.scope else None
    stages = set(a.stages.split(',')) if a.stages else None
    selected = [job for job in ordered
                if (not scope or job.get('scope') in scope)
                and (not stages or job.get('stage') in stages)]

    if a.dry_run:
        print(f'root={a.root} scope={sorted(scope) if scope else "all"} '
              f'stages={sorted(stages) if stages else "all"} jobs={len(selected)}')
        for job in selected:
            status = (load_record(a.root, job['id']) or {}).get('status', 'missing')
            deps = dep_status(a.root, job)
            print(f'{job["id"]:<58} stage={str(job.get("stage") or ""):<12} '
                  f'gpu={str(job.get("gpu") or "cpu"):<4} '
                  f'status={status:<10} deps={deps}')
        print(json.dumps({'selected': len(selected), 'already_complete':
                          sum(1 for job in selected if job_complete(a.root, job))}, ensure_ascii=False))
        return

    assert_server()
    if not selected:
        print(json.dumps({'selected': 0, 'complete': True}, ensure_ascii=False))
        return
    logs = Path(a.root) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    force = {item for item in (a.force_jobs or '').split(',') if item}
    pending = [job for job in selected
               if job['id'] in force or not job_complete(a.root, job)]
    skipped = len(selected) - len(pending)
    running = {}
    started = failed = blocked = 0
    blocked_ids, failure_ids = set(), set()

    def start(job):
        nonlocal started
        command = queue_command(a.root, job, a.retry_failed, job['id'] in force)
        log = (logs / f'queue-{job["id"]}.log').open('a', encoding='utf-8')
        log.write(f'\n=== queue start {datetime.now(timezone.utc).isoformat()} ===\n')
        log.flush()
        process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        running[job['id']] = {'job': job, 'process': process, 'log': log,
                              'gpus': set(parse_gpus(job.get('gpu'))),
                              'started': time.time()}
        started += 1
        print(json.dumps({'event': 'start', 'job': job['id'], 'gpu': job.get('gpu'),
                          'pid': process.pid}, ensure_ascii=False), flush=True)

    print(json.dumps({'event': 'queue', 'selected': len(selected), 'pending': len(pending),
                      'already_complete': skipped, 'retry_failed': a.retry_failed},
                     ensure_ascii=False), flush=True)
    try:
        while True:
            changed = True
            while changed:
                changed = False
                busy = set().union(*(item['gpus'] for item in running.values())) if running else set()
                gpu_running = sum(1 for item in running.values() if item['gpus'])
                cpu_running = sum(1 for item in running.values() if not item['gpus'])
                for job in pending:
                    if job['id'] in running or job['id'] in blocked_ids:
                        continue
                    if a.max_jobs and started >= a.max_jobs:
                        break
                    deps = dep_status(a.root, job)
                    if any(status == 'failed' or status == 'corrupt' for status in deps.values()):
                        blocked += 1
                        blocked_ids.add(job['id'])
                        print(json.dumps({'event': 'blocked', 'job': job['id'], 'deps': deps},
                                         ensure_ascii=False), flush=True)
                        changed = True
                        break
                    if any(status != 'succeeded' for status in deps.values()):
                        continue
                    gpus = set(parse_gpus(job.get('gpu')))
                    if gpus:
                        if gpu_running >= a.lanes:
                            continue
                        if gpus & busy:
                            continue
                        if len(gpus) > 1 and any(item['gpus'] for item in running.values()):
                            continue
                        if len(gpus) == 1 and any(len(item['gpus']) > 1
                                                  for item in running.values()):
                            continue
                    elif cpu_running >= a.cpu_lanes:
                        continue
                    start(job)
                    changed = True
                    break
            finished = [job_id for job_id, item in running.items() if item['process'].poll() is not None]
            for job_id in finished:
                item = running.pop(job_id)
                item['log'].close()
                record = load_record(a.root, job_id) or {}
                code = record.get('status')
                print(json.dumps({'event': 'finish', 'job': job_id, 'status': code,
                                  'returncode': item['process'].returncode,
                                  'seconds': round(time.time() - item['started'], 1)},
                                 ensure_ascii=False), flush=True)
                if code != 'succeeded':
                    failed += 1
                    failure_ids.add(job_id)
            remaining = [job for job in pending
                         if job['id'] not in running and job['id'] not in blocked_ids]
            if not running and (not remaining or (a.max_jobs and started >= a.max_jobs)):
                break
            if not running and not remaining:
                break
            time.sleep(a.poll)
    except KeyboardInterrupt:
        for item in running.values():
            item['process'].terminate()
        for item in running.values():
            try:
                item['process'].wait(timeout=30)
            except subprocess.TimeoutExpired:
                item['process'].kill()
        print(json.dumps({'event': 'interrupted', 'running': sorted(running),
                          'hint': '已终止本队列启动的子进程；用 run_round3_resume.sh 续跑'},
                         ensure_ascii=False), flush=True)
        sys.exit(130)

    wait_ids = [job['id'] for job in pending
                if job['id'] not in blocked_ids and not job_complete(a.root, job)]
    summary = {'selected': len(selected), 'started': started, 'already_complete': skipped,
               'failed': sorted(failure_ids), 'blocked': sorted(blocked_ids),
               'still_missing': wait_ids, 'complete': not failure_ids and not blocked_ids and not wait_ids}
    dump(Path(a.root) / 'manifests/queue-last.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    sys.exit(0 if summary['complete'] else 1)


def cmd_status(a):
    rows = []
    for gpu in ALLOWED_GPUS:
        handle = GPU_LOCK[gpu].open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = False
            fcntl.flock(handle, fcntl.LOCK_UN)
        except BlockingIOError:
            busy = True
        finally:
            handle.close()
        rows.append({'gpu': gpu, 'lock': str(GPU_LOCK[gpu]), 'busy': busy})
    print(json.dumps({'root': str(a.root), 'locks': rows}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description='第三轮 GPU 队列与双卡锁')
    sub = p.add_subparsers(dest='cmd', required=True)

    snap = sub.add_parser('snapshot')
    snap.add_argument('--root', type=Path, required=True)
    snap.add_argument('--gpus', default='2,3')
    snap.add_argument('--config', type=Path)

    run = sub.add_parser('run')
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--gpu', required=True)
    run.add_argument('--label')
    run.add_argument('--timeout', type=float, help='等待卡锁的秒数；默认一直等')
    run.add_argument('--config', type=Path)
    run.add_argument('command', nargs=argparse.REMAINDER)

    queue = sub.add_parser('queue')
    queue.add_argument('--root', type=Path, required=True)
    queue.add_argument('--jobs-file', type=Path)
    queue.add_argument('--scope', action='append', choices=('valid', 'dev', 'fullcorpus'))
    queue.add_argument('--stages')
    queue.add_argument('--lanes', type=int, default=2)
    queue.add_argument('--cpu-lanes', type=int, default=4)
    queue.add_argument('--max-jobs', type=int, default=0)
    queue.add_argument('--poll', type=float, default=5.0)
    queue.add_argument('--retry-failed', action='store_true')
    queue.add_argument('--force-jobs', default='', help='逗号分隔；这些任务即使已成功也重跑')
    queue.add_argument('--dry-run', action='store_true')

    status = sub.add_parser('status')
    status.add_argument('--root', type=Path, required=True)

    a = p.parse_args()
    if a.cmd == 'queue' and a.jobs_file is None:
        a.jobs_file = a.root / 'manifests/jobs.json'
    {'snapshot': cmd_snapshot, 'run': cmd_run, 'queue': cmd_queue,
     'status': cmd_status}[a.cmd](a)


if __name__ == '__main__':
    main()
