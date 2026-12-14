"""只在服务器下载固定修订的模型；并行分段、断点续传和完整SHA256验收。"""

import sys
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import urllib.error
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def curl(url, destination, low=None, high=None):
    cmd = ['curl', '-fLsS', '--retry', '5', '--retry-all-errors', '--connect-timeout',
           '20', '--max-time', '600']
    if low is not None:
        cmd += ['-H', f'Range: bytes={low}-{high}']
    subprocess.run(cmd + ['-o', str(destination), url], check=True)


def fetch_file(endpoint, repo, revision, record, root, part_workers=4):
    name = record['rfilename']
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lfs = record.get('lfs')
    url = f'{endpoint}/{repo}/resolve/{revision}/{name}?download=true'
    if lfs:
        expected = lfs['sha256']
        size = lfs['size']
        if path.exists() and path.stat().st_size == size and digest(path) == expected:
            return {'file': name, 'sha256': expected, 'bytes': size}
        chunk = 64 * 1024 * 1024
        parts = []

        def get_part(i):
            low, high = i * chunk, min((i + 1) * chunk, size) - 1
            part = path.with_name(path.name + f'.part{i:04d}')
            expected_bytes = high - low + 1
            have = part.stat().st_size if part.exists() else 0
            assert have <= expected_bytes, f'错误分片大小: {part}'
            if have != expected_bytes:
                # 所有缺失区间均用 8 MiB 请求；避免慢镜像反复超时重传整块。
                tail_chunk = 8 * 1024 * 1024
                intervals = [(begin, min(begin + tail_chunk, high + 1) - 1)
                             for begin in range(low + have, high + 1, tail_chunk)]
                def tail(interval):
                    begin, end = interval
                    target = part.with_name(part.name + f'.tail-{begin}-{end}')
                    if not target.exists() or target.stat().st_size != end - begin + 1:
                        curl(url + f'&range={begin}-{end}', target, begin, end)
                    assert target.stat().st_size == end - begin + 1
                    return target
                with ThreadPoolExecutor(max_workers=part_workers) as tail_pool:
                    tails = list(tail_pool.map(tail, intervals))
                combined = part.with_name(part.name + '.joining')
                with combined.open('wb') as output:
                    if have:
                        with part.open('rb') as source:
                            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                                output.write(block)
                    for target in tails:
                        with target.open('rb') as source:
                            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                                output.write(block)
                combined.replace(part)
                for target in tails:
                    target.unlink()
            assert part.stat().st_size == high - low + 1, f'区间长度错误: {part}'
            return part

        with ThreadPoolExecutor(max_workers=part_workers) as pool:
            parts = list(pool.map(get_part, range((size + chunk - 1) // chunk)))
        temp = path.with_name(path.name + '.assembling')
        with temp.open('wb') as out:
            for part in parts:
                with part.open('rb') as f:
                    for data in iter(lambda: f.read(8 * 1024 * 1024), b''):
                        out.write(data)
        assert digest(temp) == expected, f'权重校验失败: {name}'
        temp.replace(path)
        for part in parts:
            part.unlink()
    else:
        # 小文件也固定修订；重新取得，避免误复用来自其他版本的配置。
        temp = path.with_name(path.name + '.download')
        curl(url, temp)
        if name.endswith('.json'):
            json.loads(temp.read_text())
        temp.replace(path)
    print(f'verified {repo}/{name}', flush=True)
    return {'file': name, 'sha256': digest(path), 'bytes': path.stat().st_size}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/method_sweep.json'))
    p.add_argument('--models', nargs='+')
    p.add_argument('--endpoint', default='https://hf-mirror.com')
    p.add_argument('--file-workers', type=int, default=2)
    p.add_argument('--part-workers', type=int, default=4)
    args = p.parse_args()
    assert Path.home().as_posix().startswith('/home/'), '模型仅下载到服务器'
    config = json.loads(args.config.read_text())
    for key in args.models or config['models']:
        spec = config['models'][key]
        repo, revision = spec['repo'], spec['revision']
        root = Path.home() / 'models/reteco-sweep' / key
        root.mkdir(parents=True, exist_ok=True)
        # 多条资源队列碰到同一模型时串行续传，避免两个 curl 同时覆盖分片。
        lock = (root / '.download.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX)
        api = f'{args.endpoint}/api/models/{repo}/revision/{revision}?blobs=true'
        for attempt in range(12):
            try:
                request = urllib.request.Request(api, headers={'User-Agent': 'reteco-research/round2'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    info = json.load(response)
                break
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 11:
                    raise
                delay = min(60, 15 * (attempt + 1))
                print(f'Metadata retry {attempt+1}: {error}; backoff {delay}s', flush=True)
                time.sleep(delay)
        assert info['sha'] == revision
        suffixes = ('.json', '.txt', '.safetensors', '.bin', '.model', '.jinja')
        files = [r for r in info['siblings'] if r['rfilename'].endswith(suffixes)
                 and not r['rfilename'].startswith(('onnx/', 'openvino/'))]
        if spec.get('subdirectory'):
            files = [r for r in files if r['rfilename'].startswith(spec['subdirectory'] + '/')]
        assert files, f'No files selected: {key}'
        manifest = []
        with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
            jobs = [pool.submit(fetch_file, args.endpoint, repo, revision, r, root, args.part_workers) for r in files]
            for job in as_completed(jobs):
                manifest.append(job.result())
        (root / 'verified.json').write_text(json.dumps({**spec, 'files': manifest,
                                                       'time': time.time()}, indent=2))
        print(f'READY {key} {revision}', flush=True)
        lock.close()


if __name__ == '__main__':
    try:
        main()
    except urllib.error.URLError as error:
        if not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504):
            print(f'Transient metadata failure: {error}', flush=True)
            sys.exit(75)
        raise
    except subprocess.CalledProcessError as error:
        if error.cmd and error.cmd[0] == 'curl' and error.returncode in (6, 7, 22, 28, 35, 52, 56):
            print(f'Transient file transport failure: {error.returncode}', flush=True)
            sys.exit(75)
        raise
