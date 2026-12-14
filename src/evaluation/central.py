"""只从受信任的基线运行。PR 仅提供清单 blob，禁止检出提交方代码。"""
import argparse
from functools import lru_cache
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.leaderboard import DOMAINS, MANIFEST, ROOT, macro, render, require, unique, validate_metrics
from evaluation.score_dev import digest, references, score
from evaluation.submit_dev import INBOX, LIMIT, MAX_PLAIN, REPO, TAG, manifest_path


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def parse(raw, path, author=None):
    require(len(raw) <= 4096, '清单最大 4 KiB')
    meta = json.loads(raw, object_pairs_hook=unique)
    require(manifest_path(meta) == path, '文件名与清单不一致')
    require(author is None or meta['author'] == author.lower(), '提交人不匹配')
    return meta


def candidates(base, head, author):
    diff = git('diff', '--name-status', '-z', '--no-renames', base+'...'+head)
    fields = diff.rstrip(b'\0').split(b'\0')
    require(len(fields) % 2 == 0 and all(x == b'A' for x in fields[::2]), '只能新增清单')
    paths = [p.decode() for p in fields[1::2]]
    approved = {}
    if len(paths) > 1:
        # 批量迁移仅接受基线已核准的每份文件，不能由提交分支提供白名单。
        approved = json.loads((ROOT/'configs/dev_archive.json').read_text())['files']
        require(set(paths) == set(approved), '普通 PR 仅允许一份清单')
    return [read_candidate(head, author, path, approved.get(path)) for path in paths]


def read_candidate(head, author, path, expected):
    require(path.startswith('submissions/') and path.endswith('.json'), '清单路径错误')
    require(git('ls-tree', head, '--', path).startswith(b'100644 blob '), '仅接受普通文件')
    require(not (ROOT/path).exists(), '实验名已存在')
    ref = head + ':' + path
    require(int(git('cat-file', '-s', ref)) <= 4096, '清单过大')
    raw = git('cat-file', 'blob', ref)
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, '归档清单发生变化')
    return parse(raw, Path(path), author)


def download(url, path, limit):
    subprocess.run(['curl', '--silent', '--show-error', '--fail', '--location',
                    '--proto', '=https', '--max-filesize', str(limit), '--retry', '3',
                    '--max-time', '120', '-o', str(path), url], check=True)
    require(path.stat().st_size <= limit, '下载超限')


def dataset(cache):
    rev = MANIFEST['revision']
    for domain, files in MANIFEST['domains'].items():
        folder = cache / domain
        folder.mkdir(parents=True, exist_ok=True)
        for name, expected in files.items():
            path = folder / name
            if path.exists() and digest(path, len(expected) == 40) == expected:
                continue
            url = f'https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027/resolve/{rev}/track2_recor/{domain}/{name}'
            download(url, path, 300*1024*1024)


def decrypt(bundle, secret):
    from nacl.public import PrivateKey, SealedBox
    compressed = SealedBox(PrivateKey(bytes.fromhex(secret))).decrypt(bundle)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        raw = stream.read(MAX_PLAIN+1)
    require(len(raw) <= MAX_PLAIN, '解压超限')
    data = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(data, dict) and set(data) == set(DOMAINS), '必须覆盖 11 域')
    return data


@lru_cache(maxsize=len(DOMAINS))
def domain_data(cache, domain):
    # 复用同一进程中校验过的公开输入，不缓存提交者的预测。
    return references(cache / domain, MANIFEST['domains'][domain])


def evaluate(meta, data, temp, cache):
    rows = {}
    h = hashlib.sha256()
    for domain in DOMAINS:
        path = temp / (domain+'.trec')
        path.write_text(data[domain], encoding='utf-8')
        docs, qrels = domain_data(cache, domain)
        rows[domain] = score(path, docs, qrels)
        h.update(f'{domain} {digest(path)}\n'.encode())
    record = dict(meta, domains=rows, macro=macro(rows), run_sha256=h.hexdigest())
    validate_metrics(record)
    return record


def compute(meta, secret, cache):
    sha = meta['bundle_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / 'bundle'
        download(f'https://github.com/{REPO}/releases/download/{TAG}/{sha}.sealed', path, LIMIT)
        bundle = path.read_bytes()
        require(hashlib.sha256(bundle).hexdigest() == sha, '密文摘要不符')
        try:
            data = decrypt(bundle, secret)
            return evaluate(meta, data, folder, cache)
        except Exception:
            # 不向公开日志打印密文内的原始行、标识符或解析器异常。
            raise ValueError('无法解密或预测不合规，请核对密钥、11 域和每轮 Top 100 格式') from None


def signature(records, secret):
    key = hmac.digest(bytes.fromhex(secret), b'reteco-dev-results-v2', 'sha256')
    return hmac.new(key, json.dumps(records, sort_keys=True).encode(), 'sha256').hexdigest()


def verified_cache(secret):
    result = subprocess.run(['git', 'show', 'refs/remotes/origin/leaderboard:verified.json'],
                            cwd=ROOT, capture_output=True)
    if result.returncode:
        return {}
    saved = json.loads(result.stdout)
    rows = saved['records']
    require(hmac.compare_digest(signature(rows, secret), saved['signature']),
            '历史成绩签名不符，停止发布')
    return {r['bundle_sha256']: r for r in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pr', nargs=3, metavar=('BASE', 'HEAD', 'AUTHOR'))
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--cache', type=Path, default=Path('data/dev-cache'))
    args = parser.parse_args()
    secret = os.environ.pop('DEV_SCORING_KEY', '')
    manifests = [parse(p.read_bytes(), p.relative_to(ROOT))
                 for p in sorted((ROOT/INBOX).glob('*/*.json'))]
    if args.pr:
        manifests.extend(candidates(*args.pr))
    records = []
    if manifests:
        require(secret, '未配置评测私钥')
        history = verified_cache(secret)
        seen = set()
        ready = False
        for meta in manifests:
            sha = meta['bundle_sha256']
            require(sha not in seen, '重复提交同一密文')
            seen.add(sha)
            old = history.get(sha)
            if old and all(old[k] == v for k, v in meta.items()):
                records.append(old)
                continue
            if not ready:
                dataset(args.cache)
                ready = True
            print('Scoring', meta['author'], meta['experiment'], flush=True)
            records.append(compute(meta, secret, args.cache))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'scores.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
    if not args.pr:
        saved = dict(records=records, signature=signature(records, secret))
        (args.output / 'verified.json').write_text(json.dumps(saved, ensure_ascii=False)+'\n')
    print(render(records, central=True))


if __name__ == '__main__':
    main()
