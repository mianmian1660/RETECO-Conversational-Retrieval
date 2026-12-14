"""在实验服务器打包、加密 11 个 TREC 文件。上传选项需要已登录的 gh。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.leaderboard import ROOT, DOMAINS, MANIFEST, require, validate_metadata
from evaluation.score_dev import digest

REPO = 'mianmian1660/RETECO-Conversational-Retrieval'
TAG = 'dev-inbox-v2'
INBOX = Path('submissions')
LIMIT = 8 * 1024 * 1024
MAX_PLAIN = 32 * 1024 * 1024


def manifest_path(meta):
    require(isinstance(meta, dict) and set(meta) == {
        'author', 'experiment', 'method', 'hardware', 'seed', 'commit',
        'config_sha256', 'revision', 'protocol', 'bundle_sha256'
    }, '仅接受预测清单，禁止填写成绩')
    require(meta['protocol'] == 'reteco-2a-central-v2', '协议错误')
    check = dict(meta)
    check['run_sha256'] = check.pop('bundle_sha256')
    check['protocol'] = 'reteco-2a-dev-v1'
    # 与原历史记录共用元数据约束。
    validate_metadata(check)
    return INBOX / meta['author'] / (meta['experiment'] + '.json')


def seal(runs, public_key):
    from nacl.public import PublicKey, SealedBox
    payload = {}
    for domain in DOMAINS:
        path = runs / f'{domain}.trec'
        require(path.stat().st_size <= MAX_PLAIN, '文件过大')
        payload[domain] = path.read_text(encoding='utf-8')
    raw = json.dumps(payload, ensure_ascii=False).encode()
    require(len(raw) <= MAX_PLAIN, '原始预测超过 32 MiB')
    bundle = SealedBox(PublicKey(public_key)).encrypt(gzip.compress(raw, compresslevel=5))
    require(len(bundle) <= LIMIT, '压缩后超过 8 MiB')
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runs', 'config'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('author', 'experiment', 'method', 'hardware', 'commit'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    data = seal(args.runs, bytes.fromhex((ROOT / 'configs/dev_public.key.txt').read_text()))
    sha = hashlib.sha256(data).hexdigest()
    meta = dict(protocol='reteco-2a-central-v2', revision=MANIFEST['revision'],
                author=args.author.lower(), experiment=args.experiment, method=args.method,
                hardware=args.hardware, commit=args.commit, seed=args.seed,
                config_sha256=digest(args.config), bundle_sha256=sha)
    path = manifest_path(meta)
    require(not path.exists(), '实验编号已使用')
    bundle = Path('runs/inbox') / (sha + '.sealed')
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_bytes(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(path, bundle)
    if args.upload:
        subprocess.run(['gh', 'release', 'upload', TAG, str(bundle), '-R', REPO], check=True)


if __name__ == '__main__':
    main()
