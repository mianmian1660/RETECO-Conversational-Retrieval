"""Contract section 8: GPU 2/3 locks, fixed dual-card order, idempotence, resume."""
import fcntl
import json
import os
import sys
from pathlib import Path

import pytest

from test_round3_support import dump

from pipeline import round3_ledger as ledger
from pipeline import round3_parallel as parallel


@pytest.fixture
def server_home(monkeypatch):
    """run_job refuses to execute outside /home; tests only need the guard."""
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: Path('/home/tester')))
    return Path('/home/tester')


@pytest.fixture
def locks_dir(tmp_path, monkeypatch):
    folder = tmp_path / 'locks'
    folder.mkdir()
    mapping = {gpu: folder / f'gpu{gpu}.lock' for gpu in ('2', '3')}
    monkeypatch.setattr(parallel, 'GPU_LOCK', mapping)
    monkeypatch.setattr(parallel, 'LOCK_DIR', folder)
    return mapping


def test_parse_gpus_only_allows_physical_2_and_3():
    assert ledger.parse_gpus('2') == ['2']
    assert ledger.parse_gpus('3') == ['3']
    assert ledger.parse_gpus('3,2') == ['2', '3']
    assert ledger.parse_gpus('') == [] and ledger.parse_gpus(None) == []
    with pytest.raises(AssertionError):
        ledger.parse_gpus('0')
    with pytest.raises(AssertionError):
        ledger.parse_gpus('2,4')
    with pytest.raises(AssertionError):
        ledger.parse_gpus('2,2')
    assert parallel.parse_gpus('2,3') == ['2', '3']


def test_dual_card_locks_are_taken_in_fixed_order_and_released(locks_dir):
    with parallel.GpuLocks(['3', '2'], timeout=0.05) as held:
        assert [handle.name for handle in held.handles] == \
            [str(locks_dir['2']), str(locks_dir['3'])]
        for gpu in ('2', '3'):
            with locks_dir[gpu].open('a') as probe:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for gpu in ('2', '3'):
        with locks_dir[gpu].open('a') as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)


def test_failed_second_lock_releases_the_first(locks_dir):
    locks = parallel.GpuLocks(['2', '3'])
    calls = []
    real = locks._acquire

    def flaky(gpu):
        calls.append(gpu)
        if gpu == '3':
            raise TimeoutError('injected second-lock failure')
        return real(gpu)

    locks._acquire = flaky
    with pytest.raises(TimeoutError):
        locks.__enter__()
    assert calls == ['2', '3']
    with locks_dir['2'].open('a') as probe:  # the first lock was released
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe, fcntl.LOCK_UN)


def test_single_card_lock_timeout_then_reacquire(locks_dir):
    with parallel.GpuLocks(['2']):
        with pytest.raises(TimeoutError):
            with parallel.GpuLocks(['2'], timeout=0.05):
                pass
    # The timed-out waiter closed its handle without releasing the owner's lock;
    # after the owner exits the same card is immediately available again.
    with parallel.GpuLocks(['2'], timeout=0.05) as held:
        assert [handle.name for handle in held.handles] == [str(locks_dir['2'])]


def test_cpu_job_is_not_wrapped_in_a_gpu_lock(tmp_path):
    job = {'id': 'cpu', 'gpu': None, 'stage': 'metrics', 'command': ['echo', 'hi']}
    command = parallel.queue_command(tmp_path, job, retry_failed=False)
    assert command[0] == sys.executable
    assert parallel.__file__ not in command


def test_topological_order_dependencies_and_cycles():
    jobs = [{'id': 'c', 'deps': ['b']}, {'id': 'b', 'deps': ['a']}, {'id': 'a'}]
    assert [job['id'] for job in parallel.topological(jobs)] == ['a', 'b', 'c']
    with pytest.raises(AssertionError):
        parallel.topological([{'id': 'a', 'deps': ['b']}, {'id': 'b', 'deps': ['a']}])


def test_load_jobs_rejects_unknown_dependency(tmp_path):
    good = dump(tmp_path / 'jobs.json',
                {'jobs': [{'id': 'a'}, {'id': 'b', 'deps': ['a']}]})
    assert [job['id'] for job in parallel.load_jobs(good)] == ['a', 'b']
    bad = dump(tmp_path / 'bad.json', [{'id': 'a', 'deps': ['missing']}])
    with pytest.raises(AssertionError):
        parallel.load_jobs(bad)
    duplicate = dump(tmp_path / 'dup.json', [{'id': 'a'}, {'id': 'a'}])
    with pytest.raises(AssertionError):
        parallel.load_jobs(duplicate)


def test_queue_command_keeps_dual_card_order(tmp_path):
    job = {'id': 'j', 'gpu': '2,3', 'stage': 'scores', 'deps': ['pre'],
           'artifacts': ['scores/**/*.json'], 'command': ['echo', 'hi']}
    command = parallel.queue_command(tmp_path, job, retry_failed=True)
    assert command[command.index('--gpu') + 1] == '2,3'
    assert '--retry' in command
    assert '--deps' in command and 'pre' in command
    assert command[-2:] == ['echo', 'hi']
    assert '--' in command


def test_dry_run_records_plan_without_execution_or_server_guard(tmp_path):
    code, record = ledger.run_job(tmp_path, 'plan', stage='s', gpu='2',
                                  command=['echo', 'noop'],
                                  artifacts=['out/*.json'], dry_run=True)
    assert code == 0 and record['status'] == 'planned'
    assert record['gpus'] == ['2']
    assert not (tmp_path / 'out').exists()
    assert not ledger.record_path(tmp_path, 'plan').exists()  # dry run plans only


def seed(tmp_path, job='job', **fields):
    record = {'schema': ledger.SCHEMA, 'job': job, 'stage': 'test', 'status': 'succeeded',
              'attempts': [{'index': 1, 'status': 'succeeded', 'returncode': 0}],
              'artifacts': None, 'log': str(ledger.log_path(tmp_path, job)),
              'created_at': 1.0, 'code_sha': 'abc', 'config_sha': 'def'}
    record.update(fields)
    ledger.save_record(tmp_path, record)
    return record


def test_succeeded_job_is_idempotent_and_artifacts_are_reverified(tmp_path, server_home):
    artifact = tmp_path / 'out/result.json'
    artifact.parent.mkdir()
    artifact.write_text('{}')
    marker = tmp_path / 'marker'
    seed(tmp_path, artifacts=ledger.artifact_state(tmp_path, ['out/*.json']))
    command = [sys.executable, '-c', f'open({str(marker)!r}, "w").close()']
    code, record = ledger.run_job(tmp_path, 'job', command=command,
                                  artifacts=['out/*.json'])
    assert code == 0 and record['status'] == 'succeeded'
    assert not marker.exists()  # not executed again
    assert len(record['attempts']) == 1

    # Artifact drift/missing requires an explicit retry.
    artifact.unlink()
    code, record = ledger.run_job(tmp_path, 'job', command=command,
                                  artifacts=['out/*.json'])
    assert code == 2
    assert not marker.exists()


def test_failed_job_requires_retry_and_retry_preserves_attempts(tmp_path, server_home):
    seed(tmp_path, status='failed', returncode=7, error='boom',
         attempts=[{'index': 1, 'status': 'failed', 'returncode': 7}])
    log = ledger.log_path(tmp_path, 'job')
    log.write_text('old failure log\n')
    command = [sys.executable, '-c',
               'import os, pathlib; p=pathlib.Path(os.environ["ROUND3_ROOT"])/"out/x.json"; '
               'p.parent.mkdir(parents=True, exist_ok=True); p.write_text("{}")']
    code, record = ledger.run_job(tmp_path, 'job', command=command,
                                  artifacts=['out/*.json'])
    assert code == 2 and record['status'] == 'failed'
    assert not (tmp_path / 'out/x.json').exists()

    code, record = ledger.run_job(tmp_path, 'job', command=command,
                                  artifacts=['out/*.json'], retry=True)
    assert code == 0 and record['status'] == 'succeeded'
    assert (tmp_path / 'out/x.json').exists()
    assert [attempt['status'] for attempt in record['attempts']] == \
        ['failed', 'succeeded']
    assert 'old failure log' in log.read_text()  # old log is never overwritten


def test_interrupted_running_job_is_recovered_and_continues(tmp_path, server_home):
    # Dead pid on this host: explicitly recorded as interrupted, then resumed.
    seed(tmp_path, job='local', status='running', pid=999_999,
         host=__import__('socket').gethostname(),
         attempts=[{'index': 1, 'status': 'running', 'pid': 999_999}])
    code, record = ledger.run_job(tmp_path, 'local', command=[sys.executable, '-c', 'pass'])
    assert code == 0
    assert record['attempts'][0]['status'] == 'interrupted'
    assert record['attempts'][-1]['status'] == 'succeeded'
    events = (tmp_path / 'jobs/ledger.jsonl').read_text()
    assert 'interrupted' in events


def test_dependency_failure_blocks_execution(tmp_path, server_home):
    marker = tmp_path / 'marker'
    code, record = ledger.run_job(
        tmp_path, 'job', deps=['pre'], command=[sys.executable, '-c', 'pass'])
    assert code == 2
    assert record['status'] == 'failed'
    assert record['failed_deps'] == [{'dep': 'pre', 'status': 'missing'}]
    assert not marker.exists()

    seed(tmp_path, job='pre', status='failed')
    code, record = ledger.run_job(tmp_path, 'job2', deps=['pre'],
                                  command=[sys.executable, '-c', 'pass'])
    assert code == 2 and record['failed_deps'][0]['status'] == 'failed'


def test_exit_zero_without_artifact_is_a_failure(tmp_path, server_home):
    code, record = ledger.run_job(tmp_path, 'job', command=[sys.executable, '-c', 'pass'],
                                  artifacts=['out/*.json'])
    assert code == 1
    assert record['status'] == 'failed'
    assert 'artifact_missing' in record['error']
    assert record['artifact_state_at_finish'] is False
