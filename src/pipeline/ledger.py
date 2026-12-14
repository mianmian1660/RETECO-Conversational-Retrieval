"""服务器任务账本：独立进程、授权卡排他锁、非零失败与不可覆盖日志。"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[2]


def save(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=REPO / 'runs/method-sweep-20261202')
    p.add_argument('--job', required=True)
    p.add_argument('--config', type=Path, default=REPO / 'configs/method_sweep.json')
    p.add_argument('--gpu', choices=['2', '3'])
    p.add_argument('--detach', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    assert Path.home().as_posix().startswith('/home/'), '实验任务只在服务器运行'
    assert a.job.replace('-', '').replace('_', '').isalnum()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    assert command
    folder = a.root / 'jobs'
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / f'{a.job}.json'
    log = folder / f'{a.job}.log'
    if a.detach:
        assert not state.exists() and not log.exists(), '保留旧任务；重试须使用新的任务名称'
        args = [sys.executable, str(Path(__file__).resolve()), '--root', str(a.root), '--job', a.job, '--config', str(a.config)]
        if a.gpu:
            args += ['--gpu', a.gpu]
        with log.open('x') as stream:
            child = subprocess.Popen(args + ['--'] + command, cwd=REPO, stdout=stream,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        print(json.dumps({'job': a.job, 'pid': child.pid, 'log': str(log)}), flush=True)
        return
    record = {'job': a.job, 'pid': os.getpid(), 'command': command,
              'requested_at': time.time(), 'gpu': a.gpu, 'status': 'waiting',
              'code_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
              'config_sha': hashlib.sha256(a.config.read_bytes()).hexdigest()}
    save(state, record)
    try:
        lock = None
        if a.gpu:
            lock_folder = REPO / 'runs' / '.gpu-locks'
            lock_folder.mkdir(parents=True, exist_ok=True)
            lock = (lock_folder / f'gpu-{a.gpu}.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX)
            record['gpu_snapshot'] = subprocess.check_output(['nvidia-smi'], text=True)
            record['gpu_identity'] = subprocess.check_output(['nvidia-smi', '-i', a.gpu,
                '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'], text=True)
        record['requested_code_sha']=record['code_sha']
        record['requested_config_sha']=record['config_sha']
        record['code_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
        record['config_sha']=hashlib.sha256(a.config.read_bytes()).hexdigest()
        record['code_sha_scope']='at execution after GPU admission'
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': a.gpu or '', 'OMP_NUM_THREADS': '8',
               'OPENBLAS_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8', 'TOKENIZERS_PARALLELISM': 'false',
               'PYTHONUNBUFFERED': '1', 'PYTHONUTF8':'1', 'PYTHONIOENCODING':'utf-8', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
               'SWEEP_CODE_SHA': record['code_sha'], 'SWEEP_CONFIG_SHA': record['config_sha']}
        if '.venv-round2' in command[0]:
            headers = Path.home() / '.local/py310dev/usr/include'
            assert (headers / 'python3.10/Python.h').exists(), 'Training compiler needs user-space Python 3.10 headers'
            env['CPATH'] = str(headers / 'python3.10') + ':' + str(headers) + (':' + env['CPATH'] if env.get('CPATH') else '')
            record['compiler_headers'] = str(headers)
        record.update(status='running', started_at=time.time())
        save(state, record)
        result = subprocess.run(command, cwd=REPO, env=env)
        record.update(status='succeeded' if result.returncode == 0 else 'failed',
                      returncode=result.returncode, finished_at=time.time())
        record['seconds'] = record['finished_at'] - record['started_at']
        save(state, record)
        sys.exit(result.returncode)
    except Exception:
        record.update(status='failed', finished_at=time.time(), error=traceback.format_exc())
        save(state, record)
        raise


if __name__ == '__main__':
    main()
