"""第三轮冻结与 dev 门禁。

- ``audit``：查看协议登记时间是否早于所有新 valid 分数，并检查分数文件指纹。
- ``freeze``：在 valid 全部产物完成后校验配置、源码、模型 revision、提示、先验与
  选中方案指纹，写 ``T/manifests/frozen.json``。冻结不可覆盖。
- ``check``：dev 入口调用；断言冻结存在，且当前配置/源码/模型/提示/先验/选中方案
  与冻结记录一致。

只复用 ``configs/round3.json``，不读取旧的 ``configs/method_sweep.json``。

CLI::

    python src/pipeline/round3_freeze.py audit  --root T
    python src/pipeline/round3_freeze.py freeze --root T [--selection T/manifests/selection.json]
    python src/pipeline/round3_freeze.py check  --root T --split dev
    python src/pipeline/round3_freeze.py show   --root T
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import subprocess
import time

from common.base import REPO, dump, fingerprint, sha
from pipeline.round3_run import (CONFIG_PATH, load_config, pairwise_models, lw_models,
                                 path_pattern)

SCHEMA = 'round3-frozen-v1'
SCORE_STAGES = ('scores', 'thinking', 'recall', 'lw')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def git_head():
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                       text=True).strip()
    except subprocess.CalledProcessError:
        return None


def source_hashes():
    files = sorted((REPO / 'src').rglob('*.py'))
    files += sorted((REPO / 'scripts').glob('run_round3_*.sh'))
    setup = REPO / 'scripts/setup_round3.sh'
    if setup.exists():
        files.append(setup)
    return {path.relative_to(REPO).as_posix(): sha(path) for path in files}


def model_records(cfg):
    folder = Path.home() / 'models/reteco-round3'
    records, errors = {}, []
    for key, spec in cfg['models'].items():
        path = folder / key / 'verified.json'
        if not path.exists():
            errors.append({'model': key, 'error': 'verified.json 缺失', 'path': str(path)})
            continue
        try:
            verified = load_json(path)
        except Exception as exc:  # noqa: BLE001
            errors.append({'model': key, 'error': repr(exc)})
            continue
        for field in ('repo', 'revision'):
            if spec.get(field) and verified.get(field) != spec[field]:
                errors.append({'model': key, 'field': field, 'expected': spec[field],
                               'verified': verified.get(field)})
        missing = [item['file'] for item in verified.get('files', [])
                   if not (folder / key / item['file']).exists()]
        if missing:
            errors.append({'model': key, 'error': '权重缺失', 'files': missing[:10]})
        records[key] = {'repo': verified.get('repo'), 'revision': verified.get('revision'),
                        'precision': verified.get('precision'), 'license': verified.get('license'),
                        'architecture': verified.get('architecture'),
                        'verified_sha256': sha(path),
                        'weight_manifest_sha256': hashlib.sha256(json.dumps(
                            verified.get('files', []), sort_keys=True).encode()).hexdigest(),
                        'weight_files': len(verified.get('files', [])),
                        'files': verified.get('files', [])}
    return records, errors


def score_files(root, split):
    files = []
    for folder_name in ('scores', 'scores-thinking/scores'):
        folder = Path(root) / folder_name
        if not folder.exists():
            continue
        files += [path for path in folder.glob(f'*/*/*/{split}*.json')
                  if not path.name.endswith('.tmp')
                  and path.parent.parent.name != 'fullcorpus']
    return sorted(files)


def score_audit(root, split, cfg=None):
    files = score_files(root, split)
    records, errors = [], []
    prompt_shas, config_shas, revisions = {}, {}, {}
    totals = {'files': len(files), 'topics': 0, 'pairs': 0, 'failed': 0,
              'seconds': 0.0, 'peak_gpu_gb': 0.0}
    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            parts = path.relative_to(root / 'scores').parts
        except ValueError:
            parts = path.relative_to(root / 'scores-thinking/scores').parts
        model, protocol = (parts[0], parts[1]) if len(parts) >= 4 else ('?', '?')
        try:
            value = load_json(path)
        except Exception as exc:  # noqa: BLE001
            errors.append({'file': relative, 'error': repr(exc)})
            continue
        topics = value.get('topics') or {}
        stats = value.get('stats') or {}
        meta = value.get('model_meta') or {}
        entry = {'file': relative, 'model': model, 'protocol': protocol,
                 'topics': len(topics), 'sha256': sha(path),
                 'domain': value.get('domain'), 'split': value.get('split'),
                 'evidence_sha': value.get('evidence_sha'),
                 'prompt_sha': value.get('prompt_sha'),
                 'config_sha': value.get('config_sha'),
                 'revision': meta.get('revision'),
                 'thinking': value.get('thinking'), 'template': value.get('template'),
                 'pairs': stats.get('pairs'), 'failed': stats.get('failed'),
                 'seconds': stats.get('seconds'), 'peak_gpu_gb': stats.get('peak_gpu_gb')}
        records.append(entry)
        totals['topics'] += len(topics)
        totals['pairs'] += int(stats.get('pairs') or 0)
        totals['failed'] += int(stats.get('failed') or 0)
        totals['seconds'] += float(stats.get('seconds') or 0)
        totals['peak_gpu_gb'] = max(totals['peak_gpu_gb'], float(stats.get('peak_gpu_gb') or 0))
        if protocol == 'lw':
            continue
        if not value.get('prompt_sha'):
            errors.append({'file': relative, 'error': '缺少 prompt_sha'})
        else:
            prompt_shas.setdefault(value['prompt_sha'], []).append(relative)
        if not value.get('config_sha'):
            errors.append({'file': relative, 'error': '缺少 config_sha'})
        else:
            config_shas.setdefault(value['config_sha'], []).append(relative)
        if cfg and model in cfg.get('models', {}) and cfg['models'][model].get('revision'):
            expected = cfg['models'][model]['revision']
            if meta.get('revision') and meta['revision'] != expected:
                errors.append({'file': relative, 'error': 'model revision 不符',
                               'expected': expected, 'actual': meta.get('revision')})
            revisions.setdefault(expected, []).append(relative)
        if value.get('thinking') is True and protocol == 'first-thinking':
            pass
    return {'files': records, 'errors': errors, 'totals': totals,
            'prompt_shas': {key: len(value) for key, value in prompt_shas.items()},
            'config_shas': {key: len(value) for key, value in config_shas.items()},
            'revisions': {key: len(value) for key, value in revisions.items()},
            'prompt_sha_map': {key: value for key, value in prompt_shas.items()},
            'config_sha_map': {key: value for key, value in config_shas.items()}}


def protocol_audit(root):
    root = Path(root)
    protocol_path = root / 'manifests/protocol.json'
    if not protocol_path.exists():
        return {'ok': False, 'error': '协议未登记；先运行 round3_run.py protocol'}
    protocol = load_json(protocol_path)
    registered = float(protocol.get('registered_at') or 0)
    if not registered:
        return {'ok': False, 'error': '协议缺少 registered_at'}
    jobs = []
    for path in (root / 'jobs').glob('*.json'):
        try:
            record = load_json(path)
        except Exception:  # noqa: BLE001
            continue
        if record.get('stage') not in SCORE_STAGES:
            continue
        for attempt in record.get('attempts', []):
            if attempt.get('started_at'):
                jobs.append({'job': record.get('job'), 'attempt': attempt.get('index'),
                             'started_at': attempt['started_at'],
                             'stage': record.get('stage')})
    early_jobs = [job for job in jobs if job['started_at'] < registered]
    files = score_files(root, 'valid')
    mtimes = [{'file': path.relative_to(root).as_posix(), 'mtime': path.stat().st_mtime}
              for path in files]
    early_files = [item for item in mtimes if item['mtime'] < registered]
    return {'ok': not early_jobs and not early_files,
            'protocol': str(protocol_path), 'protocol_sha256': sha(protocol_path),
            'registered_at': registered, 'registered_at_utc': protocol.get('registered_at_utc'),
            'scores_before_protocol': {'jobs': early_jobs, 'files': early_files},
            'score_jobs_seen': len(jobs), 'score_files_seen': len(files)}


def selection_record(path):
    path = Path(path)
    if not path.exists():
        return None, {'error': 'selection 文件不存在', 'path': str(path)}
    try:
        value = load_json(path)
    except Exception as exc:  # noqa: BLE001
        return None, {'error': repr(exc), 'path': str(path)}
    return {'path': str(path), 'sha256': sha(path), 'fingerprint': fingerprint(value),
            'keys': sorted(value) if isinstance(value, dict) else None}, None


def _require_file(path, label):
    path = Path(path)
    assert path.exists(), f'{label} 不存在: {path}'
    return path


def audit(root, cfg):
    result = protocol_audit(root)
    scores = score_audit(root, 'valid', cfg)
    result['scores'] = scores
    result['ok'] = result['ok'] and not scores['errors'] and scores['totals']['files'] > 0
    return result


def freeze(root, cfg, selection_path=None, metrics_path=None, independent_path=None):
    root = Path(root)
    frozen_path = root / 'manifests/frozen.json'
    assert not frozen_path.exists(), '冻结不可覆盖；修复后须新建运行根并重跑受影响结果'
    audit_result = audit(root, cfg)
    assert audit_result['ok'], f'冻结前审计未通过: {json.dumps(audit_result, ensure_ascii=False)[:4000]}'
    protocol_path = root / 'manifests/protocol.json'
    protocol = load_json(protocol_path)
    config_sha = sha(CONFIG_PATH) if CONFIG_PATH.exists() else None
    if protocol.get('config_sha'):
        assert protocol['config_sha'] == config_sha, '协议登记后配置发生变化'
    selection_path = Path(selection_path or path_pattern(cfg, 'selection'))
    if not selection_path.is_absolute():
        selection_path = root / selection_path
    selection, selection_error = selection_record(selection_path)
    assert selection_error is None, f'选中方案不可用: {selection_error}'
    metrics_path = Path(metrics_path or root / path_pattern(cfg, 'metrics', split='valid'))
    independent_path = Path(independent_path or
                            root / path_pattern(cfg, 'independent', split='valid'))
    _require_file(metrics_path, 'valid 指标')
    _require_file(independent_path, '独立复算')
    metrics = load_json(metrics_path)
    independent = load_json(independent_path)
    if isinstance(metrics, dict) and 'complete' in metrics:
        assert metrics['complete'], 'valid 指标不完整'
    if isinstance(metrics, dict) and metrics.get('runs'):
        incomplete = sorted(label for label, record in metrics['runs'].items()
                            if record.get('status') != 'complete')
        assert not incomplete, f'valid 存在未完整运行的登记条件: {incomplete[:20]}'
    if isinstance(independent, dict):
        if 'complete' in independent:
            assert independent['complete'], '独立复算不完整'
        if independent.get('max_abs_error') is not None:
            assert float(independent['max_abs_error']) < 1e-10, \
                f"独立复算误差过大: {independent['max_abs_error']}"
        a_checks = (independent.get('a_group') or {}).get('checks') or {}
        failed_a = [name for name, check in a_checks.items() if not check.get('passed')]
        assert not failed_a, f'A 组基线复算未通过: {failed_a}'
    models, model_errors = model_records(cfg)
    assert not model_errors, f'模型校验失败: {model_errors}'
    prior_relative = path_pattern(cfg, 'prior')
    prior_path = root / prior_relative
    _require_file(prior_path, '先验')
    scores = audit_result['scores']
    prompt_shas = scores['prompt_sha_map']
    evidence = {}
    for domain in cfg['domains']:
        path = root / 'evidence' / domain / 'valid.json'
        if path.exists():
            evidence[domain] = {'path': path.relative_to(root).as_posix(), 'sha256': sha(path)}
    for entry in scores['files']:
        domain = entry.get('domain')
        if entry.get('evidence_sha') and domain in evidence:
            assert entry['evidence_sha'] == evidence[domain]['sha256'], \
                f"{entry['file']}: evidence_sha 与 {domain}/valid.json 不一致"
    configured_prompt = (protocol.get('template') or {}).get('prompt_sha')
    if configured_prompt:
        assert configured_prompt in prompt_shas, \
            f'配置登记 prompt_sha 未出现在分数文件中: {configured_prompt}'
    for prompt_sha, files in prompt_shas.items():
        assert files, prompt_sha
    config_shas = scores['config_sha_map']
    if config_sha:
        assert set(config_shas) <= {config_sha}, \
            f'分数文件 config_sha 与当前配置不一致: {sorted(config_shas)}'
    sources = source_hashes()
    registry = REPO / 'configs/round3_models.json'
    record = {
        'schema': SCHEMA,
        'frozen_at': time.time(), 'frozen_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                 time.gmtime()),
        'code_sha': git_head(),
        'config_path': str(CONFIG_PATH), 'config_sha': config_sha,
        'model_registry_path': str(registry),
        'model_registry_sha256': sha(registry) if registry.exists() else None,
        'protocol_path': str(protocol_path), 'protocol_sha256': sha(protocol_path),
        'protocol_registered_at': protocol.get('registered_at'),
        'protocol_registered_at_utc': protocol.get('registered_at_utc'),
        'source_hashes': sources,
        'source_digest': hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        'models': models,
        'prompts': {'configured_prompt_sha': configured_prompt,
                    'prompt_sha_map': prompt_shas,
                    'all_prompt_shas': sorted(prompt_shas)},
        'evidence': evidence,
        'prior': {'path': prior_relative, 'sha256': sha(prior_path)},
        'selection': selection,
        'metrics': {'path': str(metrics_path), 'sha256': sha(metrics_path)},
        'independent': {'path': str(independent_path), 'sha256': sha(independent_path),
                        'max_abs_error': (independent or {}).get('max_abs_error')
                        if isinstance(independent, dict) else None},
        'score_audit': {'files': scores['files'], 'totals': scores['totals'],
                        'config_shas': sorted(config_shas),
                        'prompt_shas': sorted(prompt_shas),
                        'revisions': sorted(scores['revisions'])},
        'baseline_acceptance': protocol.get('baseline_acceptance'),
        'dev_allowed': True,
        'dev_policy': 'dev 只按冻结协议执行，不用 dev 调整提示/权重/模型/种子',
    }
    dump(frozen_path, record)
    assert load_json(frozen_path) == record, '冻结记录未正确发布'
    return record


def check(root, cfg, split='dev'):
    root = Path(root)
    frozen_path = root / 'manifests/frozen.json'
    assert frozen_path.exists(), 'dev 推理必须在完整 valid 验证和冻结后运行'
    frozen = load_json(frozen_path)
    assert frozen.get('schema') == SCHEMA, '冻结记录结构异常'
    assert frozen.get('dev_allowed'), '冻结记录未允许 dev'
    errors = []
    config_sha = sha(CONFIG_PATH) if CONFIG_PATH.exists() else None
    if frozen.get('config_sha') != config_sha:
        errors.append({'field': 'config_sha', 'frozen': frozen.get('config_sha'),
                       'current': config_sha})
    protocol_path = root / 'manifests/protocol.json'
    if not protocol_path.exists():
        errors.append({'field': 'protocol', 'error': '协议文件缺失'})
    elif sha(protocol_path) != frozen.get('protocol_sha256'):
        errors.append({'field': 'protocol_sha256', 'frozen': frozen.get('protocol_sha256'),
                       'current': sha(protocol_path)})
    current_sources = source_hashes()
    for relative, expected in (frozen.get('source_hashes') or {}).items():
        path = REPO / relative
        actual = sha(path) if path.exists() else None
        if actual != expected:
            errors.append({'field': 'source', 'path': relative, 'frozen': expected,
                           'current': actual})
    registry_path = Path(frozen.get('model_registry_path') or '')
    if registry_path and frozen.get('model_registry_sha256'):
        actual = sha(registry_path) if registry_path.exists() else None
        if actual != frozen['model_registry_sha256']:
            errors.append({'field': 'model_registry', 'path': str(registry_path),
                           'frozen': frozen['model_registry_sha256'], 'current': actual})
    models, model_errors = model_records(cfg)
    errors.extend(model_errors)
    for key, expected in (frozen.get('models') or {}).items():
        actual = models.get(key) or {}
        if actual.get('verified_sha256') != expected.get('verified_sha256'):
            errors.append({'field': 'model', 'model': key,
                           'frozen': expected.get('verified_sha256'),
                           'current': actual.get('verified_sha256')})
    prior_relative = (frozen.get('prior') or {}).get('path')
    if prior_relative:
        prior_path = root / prior_relative
        actual = sha(prior_path) if prior_path.exists() else None
        if actual != (frozen.get('prior') or {}).get('sha256'):
            errors.append({'field': 'prior', 'path': prior_relative,
                           'frozen': (frozen.get('prior') or {}).get('sha256'),
                           'current': actual})
    for domain, item in (frozen.get('evidence') or {}).items():
        path = root / item['path']
        actual = sha(path) if path.exists() else None
        if actual != item['sha256']:
            errors.append({'field': 'evidence', 'domain': domain, 'path': item['path'],
                           'frozen': item['sha256'], 'current': actual})
    selection = frozen.get('selection') or {}
    selection_path = Path(selection.get('path') or '')
    if not selection_path.exists():
        errors.append({'field': 'selection', 'error': '选中方案文件缺失',
                       'path': str(selection_path)})
    elif sha(selection_path) != selection.get('sha256'):
        errors.append({'field': 'selection', 'path': str(selection_path),
                       'frozen': selection.get('sha256'), 'current': sha(selection_path)})
    configured_prompt = (frozen.get('prompts') or {}).get('configured_prompt_sha')
    current_prompt = ((cfg.get('protocol') or {}).get('prompt_sha'))
    if configured_prompt and current_prompt and configured_prompt != current_prompt:
        errors.append({'field': 'prompt_sha', 'frozen': configured_prompt,
                       'current': current_prompt})
    summary = {'split': split, 'frozen': str(frozen_path), 'ok': not errors,
               'code_sha': frozen.get('code_sha'), 'config_sha': config_sha,
               'errors': errors[:50], 'error_count': len(errors)}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise SystemExit('冻结指纹不一致；dev 入口已拒绝运行')


def main():
    p = argparse.ArgumentParser(description='第三轮冻结与 dev 门禁')
    p.add_argument('--config', type=Path, default=CONFIG_PATH)
    p.add_argument('--commands-file', type=Path)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('audit', 'freeze', 'check', 'show'):
        child = sub.add_parser(name)
        child.add_argument('--root', type=Path, required=True)
        child.add_argument('--selection', type=Path)
        child.add_argument('--metrics', type=Path)
        child.add_argument('--independent', type=Path)
        child.add_argument('--split', default='dev')
    a = p.parse_args()
    cfg = load_config(a.config, a.commands_file)
    if a.cmd == 'audit':
        result = audit(a.root, cfg)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(0 if result['ok'] else 1)
    if a.cmd == 'freeze':
        record = freeze(a.root, cfg, a.selection, a.metrics, a.independent)
        summary = {key: record[key] for key in ('schema', 'frozen_at_utc', 'code_sha',
                                                'config_sha', 'protocol_sha256',
                                                'source_digest', 'dev_allowed')}
        summary['selection'] = {key: record['selection'][key]
                                for key in ('path', 'sha256', 'fingerprint')}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    if a.cmd == 'check':
        check(a.root, cfg, a.split)
    if a.cmd == 'show':
        path = a.root / 'manifests/frozen.json'
        assert path.exists(), f'没有冻结记录: {path}'
        print(json.dumps(load_json(path), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
