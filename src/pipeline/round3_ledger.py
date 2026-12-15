"""第三轮任务账本：任务 id、依赖、状态、命令、起止时间、GPU、退出码、日志与产物 sha。

设计要点：
- 记录写在 ``T/jobs/<job>.json``，原子替换；``T/jobs/ledger.jsonl`` 追加事件流。
- 同一任务重复启动是幂等的：已成功且产物齐全时直接返回 0，不重复执行。
- 进程中断（记录为 running 但 pid 已消失）可自动续跑，保留旧 attempt。
- 失败任务必须显式 ``--retry`` 才重跑；旧 attempt 与旧日志始终保留。
- GPU 锁不在这里获取，由 ``round3_parallel.py`` 统一管理；本模块只记录与快照。
- 产物用 glob 描述；成功后展开并记录每个文件的字节数与 sha256。

CLI::

    python src/pipeline/round3_ledger.py run --root T --job ID \
        [--stage STAGE] [--deps a b] [--gpu 2|3|2,3] \
        [--artifacts 'scores/x/**/*.json' ...] [--retry] [--no-wait] [--dry-run] \
        -- command arg ...
    python src/pipeline/round3_ledger.py status --root T --job ID
    python src/pipeline/round3_ledger.py list --root T [--stage STAGE]
    python src/pipeline/round3_ledger.py verify --root T --job ID
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import traceback

from common.base import REPO, dump, sha

SCHEMA = 'round3-ledger-v1'
ALLOWED_GPUS = ('2', '3')
THREAD_VARS = {'OMP_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8',
               'MKL_NUM_THREADS': '8', 'TOKENIZERS_PARALLELISM': 'false'}


def utc(ts=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() if ts is None else ts))


def jobs_dir(root):
    return Path(root) / 'jobs'


def record_path(root, job):
    return jobs_dir(root) / (job + '.json')


def log_path(root, job):
    return jobs_dir(root) / (job + '.log')


def parse_gpus(value):
    if value in (None, '', 'none'):
        return []
    parts = [p.strip() for p in str(value).split(',') if p.strip()]
    bad = [p for p in parts if p not in ALLOWED_GPUS]
    assert not bad, f'只允许物理 GPU 2、3，收到 {bad}'
    assert len(parts) == len(set(parts)), f'GPU 重复: {value}'
    return sorted(parts)


def load_record(root, job):
    path = record_path(root, job)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return {'schema': SCHEMA, 'job': job, 'status': 'corrupt', 'path': str(path)}


def save_record(root, record):
    path = record_path(root, record['job'])
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, record)


def append_event(root, event):
    folder = jobs_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps({'at': time.time(), 'utc': utc(), **event}, ensure_ascii=False)
    with (folder / 'ledger.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def artifact_state(root, patterns):
    """展开 glob，返回是否齐全与每个文件的大小、sha256。

    空 glob 列表视为齐全（仅凭退出码判定），但 digest 为 None。
    """
    root = Path(root)
    files, missing = [], []
    for pattern in patterns or []:
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matches:
            missing.append(pattern)
        for path in matches:
            files.append({'path': path.relative_to(root).as_posix(),
                          'bytes': path.stat().st_size, 'sha256': sha(path)})
    files = sorted(files, key=lambda item: item['path'])
    digest = None
    if files:
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {'complete': not missing, 'missing': missing, 'files': files, 'digest': digest}


def git_head():
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    except subprocess.CalledProcessError:
        return None


def config_sha(path):
    path = Path(path)
    return sha(path) if path.exists() else None


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _record_running(record):
    if record.get('status') != 'running':
        return False
    if record.get('host') and record['host'] != socket.gethostname():
        return False
    return pid_alive(record.get('pid'))


def _close_attempt(record, status, returncode=None, note=None):
    attempts = record.setdefault('attempts', [])
    if attempts:
        attempt = attempts[-1]
        attempt.setdefault('started_at', record.get('started_at'))
        attempt['finished_at'] = time.time()
        attempt['seconds'] = attempt['finished_at'] - attempt['started_at'] if attempt.get('started_at') else None
        attempt['returncode'] = returncode
        attempt['status'] = status
        if note:
            attempt['note'] = note
    record['finished_at'] = time.time()
    if record.get('started_at'):
        record['seconds'] = record['finished_at'] - record['started_at']


def record_internal(root, job, stage, status='succeeded', command=None,
                    artifacts=(), artifact_patterns=(), error=None, deps=(),
                    gpu=None, extra=None):
    """登记由编排器自身完成（不经过子进程）的步骤，例如 preflight / protocol。"""
    root = Path(root)
    previous = load_record(root, job) or {}
    record = {
        'schema': SCHEMA, 'job': job, 'stage': stage,
        'deps': list(deps), 'command': command or ['internal:' + job],
        'gpu': gpu, 'gpus': parse_gpus(gpu), 'host': socket.gethostname(), 'pid': os.getpid(),
        'status': status, 'created_at': previous.get('created_at', time.time()),
        'started_at': time.time(), 'finished_at': time.time(), 'seconds': 0.0,
        'code_sha': git_head(), 'config_sha': previous.get('config_sha'),
        'artifact_patterns': list(artifact_patterns), 'artifacts': None,
        'log': str(log_path(root, job)), 'internal': True,
        'attempts': previous.get('attempts', []),
    }
    record['attempts'].append({'index': len(record['attempts']) + 1, 'pid': os.getpid(),
                               'started_at': record['started_at'], 'finished_at': record['finished_at'],
                               'seconds': 0.0, 'returncode': 0 if status == 'succeeded' else 1,
                               'status': status})
    if artifact_patterns:
        record['artifacts'] = artifact_state(root, artifact_patterns)
    if error:
        record['error'] = error
    if extra:
        record.update(extra)
    record['artifact_patterns'] = list(artifact_patterns)
    save_record(root, record)
    append_event(root, {'event': 'internal', 'job': job, 'stage': stage, 'status': status,
                        'artifact_digest': (record.get('artifacts') or {}).get('digest')})
    return record


class _Terminated(Exception):
    pass


def run_job(root, job, stage=None, deps=(), gpu=None, command=(), artifacts=(),
            retry=False, wait=True, dry_run=False, config=None, extra_env=None):
    """执行或复用任务；返回 (exit_code, record)。"""
    root = Path(root)
    assert job and all(ch.isalnum() or ch in '-_.' for ch in job), f'非法任务名 {job!r}'
    gpus = parse_gpus(gpu)
    gpu_text = ','.join(gpus) if gpus else None
    folder = jobs_dir(root)
    folder.mkdir(parents=True, exist_ok=True)

    with (folder / (job + '.lock')).open('a') as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        existing = load_record(root, job)

        if existing and existing.get('status') == 'succeeded':
            state = artifact_state(root, artifacts)
            complete = existing.get('artifacts')
            ok = state['complete'] if artifacts else True
            drift = bool(complete and complete.get('digest') and state.get('digest')
                         and complete['digest'] != state['digest'])
            if ok:
                print(json.dumps({'job': job, 'status': 'succeeded', 'reused': True,
                                  'artifact_digest': state.get('digest'),
                                  'artifact_drift': drift}, ensure_ascii=False), flush=True)
                return 0, existing
            if not retry:
                print(json.dumps({'job': job, 'status': 'failed', 'reason': 'artifact_missing',
                                  'missing': state['missing'],
                                  'hint': '诊断后用 --retry 显式重跑'}, ensure_ascii=False), flush=True)
                return 2, existing

        if existing and existing.get('status') == 'running':
            if _record_running(existing):
                if not wait:
                    print(json.dumps({'job': job, 'status': 'running', 'pid': existing.get('pid')},
                                     ensure_ascii=False), flush=True)
                    return 3, existing
                while _record_running(existing):
                    time.sleep(10)
                    existing = load_record(root, job) or existing
                if existing.get('status') == 'succeeded':
                    return 0, existing
                if not retry:
                    print(json.dumps({'job': job, 'status': existing.get('status'),
                                      'hint': '前置进程已失败；诊断后加 --retry'}, ensure_ascii=False), flush=True)
                    return 2, existing
            else:
                # 进程已消失：判定为中断，保留 attempt 并允许续跑。
                existing['status'] = 'interrupted'
                existing['interrupted_at'] = time.time()
                _close_attempt(existing, 'interrupted', None, 'pid not alive on admission')
                save_record(root, existing)
                append_event(root, {'event': 'interrupted', 'job': job, 'stage': stage})

        if existing and existing.get('status') in ('failed', 'corrupt') and not retry:
            print(json.dumps({'job': job, 'status': existing.get('status'),
                              'returncode': existing.get('returncode'),
                              'error': (existing.get('error') or '')[:2000],
                              'hint': '保留失败日志；诊断后加 --retry 重跑同一任务'},
                             ensure_ascii=False), flush=True)
            return 2, existing

        attempts = list((existing or {}).get('attempts', []))
        record = {
            'schema': SCHEMA, 'job': job, 'stage': stage,
            'deps': list(deps), 'command': list(command),
            'gpu': gpu_text, 'gpus': gpus, 'host': socket.gethostname(), 'pid': os.getpid(),
            'status': 'waiting', 'created_at': (existing or {}).get('created_at', time.time()),
            'requested_at': time.time(), 'code_sha': git_head(),
            'config_sha': config_sha(config) if config else None,
            'artifact_patterns': list(artifacts), 'artifacts': None,
            'log': str(log_path(root, job)), 'attempts': attempts,
        }
        if dry_run:
            record['status'] = 'planned'
            record['deps_state'] = {dep: (load_record(root, dep) or {}).get('status') for dep in deps}
            print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
            return 0, record

        assert Path.home().as_posix().startswith('/home/'), '实验任务只在服务器运行'
        record['status'] = 'waiting'
        save_record(root, record)
        append_event(root, {'event': 'admitted', 'job': job, 'stage': stage, 'gpu': gpu_text})

        # 依赖必须已经成功；这是账本级保护，队列另做调度级检查。
        failed_deps = []
        for dep in deps:
            dep_record = load_record(root, dep) or {}
            if dep_record.get('status') != 'succeeded':
                failed_deps.append({'dep': dep, 'status': dep_record.get('status', 'missing')})
        if failed_deps:
            record.update(status='failed', error='dependency_not_succeeded',
                          returncode=None, failed_deps=failed_deps, finished_at=time.time())
            save_record(root, record)
            append_event(root, {'event': 'failed', 'job': job, 'error': record['error']})
            print(json.dumps({'job': job, 'status': 'failed', 'failed_deps': failed_deps},
                             ensure_ascii=False), flush=True)
            return 2, record

        attempt_index = len(attempts) + 1
        attempt = {'index': attempt_index, 'pid': os.getpid(), 'started_at': time.time(),
                   'status': 'running', 'log': str(log_path(root, job))}
        record['attempts'].append(attempt)
        record.update(status='running', started_at=attempt['started_at'], pid=os.getpid(),
                      returncode=None, error=None)
        save_record(root, record)
        append_event(root, {'event': 'started', 'job': job, 'stage': stage,
                            'attempt': attempt_index, 'gpu': gpu_text})

        env = {**os.environ}
        for key, value in THREAD_VARS.items():
            env.setdefault(key, value)
        env.update({'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'CUDA_VISIBLE_DEVICES': gpu_text or '', 'ROUND3_ROOT': str(root),
                    'ROUND3_JOB': job, 'ROUND3_STAGE': stage or '',
                    'ROUND3_CODE_SHA': record.get('code_sha') or '',
                    'ROUND3_CONFIG_SHA': record.get('config_sha') or ''})
        if extra_env:
            env.update({k: str(v) for k, v in extra_env.items()})

        previous_handler = signal.getsignal(signal.SIGTERM)

        def _handler(signum, frame):
            raise _Terminated(f'signal {signum}')

        signal.signal(signal.SIGTERM, _handler)
        returncode, error = None, None
        try:
            with log_path(root, job).open('a', encoding='utf-8') as stream:
                stream.write(f'\n=== attempt {attempt_index} {utc()} gpu={gpu_text or "cpu"} ===\n')
                stream.write('command: ' + json.dumps(list(command), ensure_ascii=False) + '\n')
                stream.flush()
                process = subprocess.Popen(list(command), cwd=REPO, env=env,
                                           stdout=stream, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
                record['pid'] = process.pid
                attempt['pid'] = process.pid
                save_record(root, record)
                try:
                    returncode = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=30)
                    raise
        except _Terminated as exc:
            returncode, error = 130, f'interrupted: {exc}'
        except Exception:
            returncode, error = 1, traceback.format_exc()
        finally:
            signal.signal(signal.SIGTERM, previous_handler)

        state = artifact_state(root, artifacts)
        success = returncode == 0 and state['complete']
        if returncode == 0 and not state['complete']:
            error = 'artifact_missing: ' + ', '.join(state['missing'])
        if error is None and returncode not in (0, None):
            error = f'exit_code_{returncode}'
        record['artifacts'] = state
        record['exit_code'] = returncode
        record['returncode'] = returncode
        record['error'] = error
        _close_attempt(record, 'succeeded' if success else ('interrupted' if returncode == 130 else 'failed'),
                       returncode, None if success else error)
        record['status'] = 'succeeded' if success else ('interrupted' if returncode == 130 else 'failed')
        record['artifact_state_at_finish'] = state['complete']
        save_record(root, record)
        append_event(root, {'event': record['status'], 'job': job, 'stage': stage,
                            'attempt': attempt_index, 'returncode': returncode,
                            'artifact_digest': state.get('digest'), 'seconds': record.get('seconds')})
        if not success:
            print(json.dumps({'job': job, 'status': record['status'], 'returncode': returncode,
                              'error': (error or '')[:2000], 'missing': state['missing'],
                              'log': record['log']}, ensure_ascii=False), flush=True)
            return (returncode or 1), record
        print(json.dumps({'job': job, 'status': 'succeeded', 'seconds': record.get('seconds'),
                          'artifact_digest': state.get('digest'), 'files': len(state['files'])},
                         ensure_ascii=False), flush=True)
        return 0, record


def summarize(root, stage=None):
    folder = jobs_dir(root)
    rows = []
    for path in sorted(folder.glob('*.json')):
        if path.name == 'jobs.json':
            continue
        record = load_record(root, path.stem) or {}
        if stage and record.get('stage') != stage:
            continue
        rows.append({'job': path.stem, 'stage': record.get('stage'), 'status': record.get('status'),
                     'gpu': record.get('gpu'), 'seconds': record.get('seconds'),
                     'returncode': record.get('returncode'), 'pid': record.get('pid'),
                     'attempts': len(record.get('attempts', []))})
    return rows


def main():
    p = argparse.ArgumentParser(description='第三轮任务账本')
    sub = p.add_subparsers(dest='cmd', required=True)

    run = sub.add_parser('run', help='执行任务；已成功且产物齐全时幂等返回')
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--job', required=True)
    run.add_argument('--stage')
    run.add_argument('--deps', nargs='*', default=[])
    run.add_argument('--gpu', choices=('2', '3', '2,3'))
    run.add_argument('--artifacts', nargs='*', default=[], metavar='GLOB')
    run.add_argument('--config', type=Path, default=REPO / 'configs/round3.json')
    run.add_argument('--retry', action='store_true', help='显式重跑失败/产物缺失的任务；保留旧 attempt')
    run.add_argument('--no-wait', action='store_true', help='同任务已在运行时不等待，直接返回 3')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('command', nargs=argparse.REMAINDER)

    status = sub.add_parser('status')
    status.add_argument('--root', type=Path, required=True)
    status.add_argument('--job', required=True)
    status.add_argument('--json', action='store_true')

    listing = sub.add_parser('list')
    listing.add_argument('--root', type=Path, required=True)
    listing.add_argument('--stage')

    verify = sub.add_parser('verify')
    verify.add_argument('--root', type=Path, required=True)
    verify.add_argument('--job', required=True)

    a = p.parse_args()
    if a.cmd == 'run':
        command = a.command[1:] if a.command[:1] == ['--'] else a.command
        assert command or a.dry_run, '缺少命令；用 -- command ...'
        code, _ = run_job(a.root, a.job, a.stage, a.deps, a.gpu, command, a.artifacts,
                          retry=a.retry, wait=not a.no_wait, dry_run=a.dry_run, config=a.config)
        sys.exit(code)
    if a.cmd == 'status':
        record = load_record(a.root, a.job)
        if record is None:
            print(json.dumps({'job': a.job, 'status': 'missing'}, ensure_ascii=False))
            sys.exit(1)
        if a.json:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            print(f"{a.job}: {record.get('status')} gpu={record.get('gpu')} "
                  f"attempts={len(record.get('attempts', []))} log={record.get('log')}")
        return
    if a.cmd == 'list':
        rows = summarize(a.root, a.stage)
        for row in rows:
            print(f"{row['job']:<60} {str(row['stage']):<12} {str(row['status']):<12} "
                  f"gpu={str(row['gpu']):<4} {row['seconds'] if row['seconds'] is None else round(row['seconds'], 1)}s")
        print(json.dumps({'jobs': len(rows),
                          'by_status': {s: sum(1 for r in rows if r['status'] == s)
                                        for s in sorted({r['status'] for r in rows})}},
                         ensure_ascii=False))
        return
    if a.cmd == 'verify':
        record = load_record(a.root, a.job)
        assert record, f'没有任务记录 {a.job}'
        state = artifact_state(a.root, record.get('artifact_patterns'))
        expected = record.get('artifacts') or {}
        same = state.get('digest') == expected.get('digest')
        print(json.dumps({'job': a.job, 'status': record.get('status'),
                          'artifacts_complete': state['complete'], 'matches_record': same,
                          'missing': state['missing'], 'current_digest': state.get('digest'),
                          'recorded_digest': expected.get('digest')}, ensure_ascii=False))
        sys.exit(0 if state['complete'] and same else 1)


if __name__ == '__main__':
    main()
