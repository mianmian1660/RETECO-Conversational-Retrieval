"""校验自报成绩、检查 PR 范围、渲染 dev 榜。只用标准库，不读取原始预测。"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / 'configs/dev_manifest.json').read_text())
DOMAINS = tuple(MANIFEST['domains'])
METRICS = ('ndcg@10', 'recall@100', 'mrr@100')
BOARD = Path('leaderboard/submissions')
PROTOCOL = 'reteco-2a-dev-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def macro(domains):
    return {key: math.fsum(row[key] for row in domains.values()) / len(domains)
            for key in METRICS}


def validate(record):
    require(isinstance(record, dict) and set(record) == {
        'protocol', 'revision', 'author', 'experiment', 'method', 'commit',
        'config_sha256', 'run_sha256', 'seed', 'hardware', 'domains', 'macro'
    }, '成绩字段不完整或带有额外信息')
    validate_metadata(record)
    return validate_metrics(record)


def validate_metadata(record):
    require(record['protocol'] == PROTOCOL and record['revision'] == MANIFEST['revision'],
            '协议或数据版本错误')
    for key, pattern in {
        'author': r'[a-z0-9][a-z0-9-]{0,38}',
        'experiment': r'[a-z0-9][a-z0-9-]{0,63}',
        'commit': '[0-9a-f]{40}',
        'config_sha256': '[0-9a-f]{64}', 'run_sha256': '[0-9a-f]{64}',
        'method': r'[a-zA-Z0-9一-鿿][a-zA-Z0-9一-鿿 .+()_-]{0,79}',
        'hardware': r'[a-zA-Z0-9][a-zA-Z0-9 .+()_-]{0,59}',
    }.items():
        require(isinstance(record[key], str) and re.fullmatch(pattern, record[key]),
                f'{key} 格式错误')
    require(type(record['seed']) is int and 0 <= record['seed'] < 2**32, 'seed 错误')


def validate_metrics(record):
    domains = record['domains']
    require(isinstance(domains, dict) and set(domains) == set(DOMAINS), '必须覆盖全部 11 域')
    for domain, row in [*domains.items(), ('macro', record['macro'])]:
        keys = set(METRICS)
        if domain != 'macro':
            keys.add('turns')
        require(isinstance(row, dict) and set(row) == keys, f'{domain} 指标字段错误')
        if domain != 'macro':
            require(type(row['turns']) is int and 0 < row['turns'] <= 858, f'{domain} 轮数错误')
        for key in METRICS:
            value = row[key]
            require(type(value) in (float, int) and 0 <= value <= 1, f'{domain} {key} 超出范围')
    require(sum(row['turns'] for row in domains.values()) == 858, '必须覆盖 858 轮')
    for key, value in macro(domains).items():
        require(abs(value - record['macro'][key]) <= 1e-12, f'{key} 宏平均错误')
    return BOARD / record['author'] / (record['experiment'] + '.json')


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'JSON 含重复字段')
    return result


def load_records(root):
    folder = root / BOARD
    records = []
    require(not folder.parent.is_symlink() and not folder.is_symlink(), '不接受符号链接')
    for path in sorted(folder.rglob('*')):
        require(not path.is_symlink(), '不接受符号链接')
        if path.is_dir():
            continue
        require(path.is_file() and path.stat().st_size <= 16384, '成绩文件不得超过 16 KiB')
        record = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
        require(path.relative_to(root) == validate(record), '成绩文件路径与作者或实验名不一致')
        records.append(record)
    return records


def check_changes(changes, author):
    entries = iter(changes.removesuffix('\0').split('\0'))
    files = list(zip(entries, entries, strict=True))
    if not any(path == 'leaderboard' or path.startswith('leaderboard/') for _, path in files):
        return
    require(len(files) == 1 and files[0][0] == 'A', '成绩 PR 只允许新增一份 JSON，不可修改旧记录或混入代码')
    path = Path(files[0][1])
    require(path.parent == BOARD / author.lower() and path.suffix == '.json',
            '成绩目录必须使用 PR 作者的小写 GitHub 用户名')


METHOD_NAMES = json.loads((ROOT / 'configs/dev_method_names.json').read_text())


def display_name(record):
    """只替换历史实验的展示名，保留签名记录及其他成员提交的原名。"""
    name = METHOD_NAMES.get(record['author'], {}).get(record['experiment'], record['method'])
    require(re.fullmatch(r'[a-zA-Z0-9一-鿿][a-zA-Z0-9一-鿿 .+()_（）·-]{0,99}', name),
            '方法展示名含特殊字符')
    return name


def render(records, central=False):
    lines = ['# RETECO 2a · Dev 排行榜', '',
             '11 域等权 · 858 轮 · Top 100 · GitHub Actions 中央复算。' if central else '11 域等权 · 858 轮 · Top 100 · 成绩由成员自报，未集中复算。', '',
             '| 排名 | 成员 | 实验 | 方法 | nDCG@10 | Recall@100 | MRR@100 | 硬件 |',
             '| ---: | --- | --- | --- | ---: | ---: | ---: | --- |']
    previous = None
    rank = 0
    for index, record in enumerate(sorted(records, key=lambda r: (
            -r['macro'][METRICS[0]], r['author'], r['experiment'])), 1):
        scores = record['macro']
        if previous != scores[METRICS[0]]:
            rank, previous = index, scores[METRICS[0]]
        values = ' | '.join(f'{scores[k]:.6f}' for k in METRICS)
        lines.append(f"| {rank} | {record['author']} | {record['experiment']} | "
                     f"{display_name(record)} | {values} | {record['hardware']} |")
    if not records:
        lines.extend(['', '暂无成绩。第一份成绩 PR 合并后将在这里显示。'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pr', nargs=3, metavar=('BASE', 'HEAD', 'AUTHOR'))
    args = parser.parse_args()
    if args.pr:
        base, head, author = args.pr
        changes = subprocess.check_output(
            ['git', 'diff', '--no-renames', '--name-status', '-z', f'{base}...{head}'],
            cwd=ROOT, text=True)
        check_changes(changes, author)
    print(render(load_records(ROOT)), end='')


if __name__ == '__main__':
    main()
