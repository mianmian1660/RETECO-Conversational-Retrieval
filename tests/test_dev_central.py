import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nacl.public import PrivateKey
from nacl.exceptions import CryptoError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation import central, submit_dev, build_site


class CentralTest(unittest.TestCase):
    def setUp(self):
        self.meta = dict(protocol='reteco-2a-central-v2', revision=central.MANIFEST['revision'],
                         author='alice', experiment='run-1', method='Test', hardware='CPU',
                         seed=42, commit='a'*40, config_sha256='b'*64, bundle_sha256='c'*64)
        self.path = Path('submissions/alice/run-1.json')

    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for domain in central.DOMAINS:
                (root / (domain+'.trec')).write_text('sample')
            key = PrivateKey.generate()
            blob = submit_dev.seal(root, bytes(key.public_key))
            self.assertEqual(central.decrypt(blob, bytes(key).hex())['biology'], 'sample')
            with self.assertRaises(CryptoError):
                central.decrypt(blob[:-1], bytes(key).hex())
            with self.assertRaises(CryptoError):
                central.decrypt(blob, bytes(PrivateKey.generate()).hex())

    def test_identity(self):
        raw = json.dumps(self.meta).encode()
        self.assertEqual(central.parse(raw, self.path, 'Alice'), self.meta)
        for author, path, data in [('bob', self.path, raw), ('alice', Path('abc'), raw),
                                   ('alice', self.path, json.dumps(dict(self.meta, macro={})).encode())]:
            with self.assertRaises(ValueError):
                central.parse(data, path, author)

    def test_diff(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(central, 'ROOT', Path(tmp)):
            def git(*args):
                return central.git('-c', 'user.name=test', '-c', 'user.email=test@example.invalid', *args)
            git('init', '-q')
            git('commit', '-qm', 'base', '--allow-empty')
            base = git('rev-parse', 'HEAD').decode().strip()
            file = Path(tmp) / self.path
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps(self.meta))
            git('add', '.')
            git('commit', '-qm', 'submit')
            head = git('rev-parse', 'HEAD').decode().strip()
            (Path(tmp) / 'code').write_text('mixed')
            git('add', '.')
            git('commit', '-qm', 'mix')
            mixed = git('rev-parse', 'HEAD').decode().strip()
            git('checkout', '-q', base)
            (Path(tmp) / 'configs').mkdir(exist_ok=True)
            (Path(tmp) / 'configs/dev_archive.json').write_text('{"files":{}}')
            self.assertEqual(central.candidates(base, head, 'alice'), [self.meta])
            with self.assertRaises(ValueError):
                central.candidates(base, mixed, 'alice')

    def test_approved_import(self):
        import hashlib
        other = dict(self.meta, experiment='run-2')
        blobs = {str(self.path): json.dumps(self.meta).encode(),
                 'submissions/alice/run-2.json': json.dumps(other).encode()}
        def git(*args):
            if args[0] == 'diff':
                return b''.join(b'A\0'+p.encode()+b'\0' for p in blobs)
            if args[0] == 'ls-tree':
                return b'100644 blob '
            data = blobs[args[-1].split(':', 1)[1]]
            return str(len(data)).encode() if args[1] == '-s' else data
        with tempfile.TemporaryDirectory() as tmp, patch.object(central, 'ROOT', Path(tmp)), patch.object(central, 'git', git):
            config = Path(tmp)/'configs/dev_archive.json'
            config.parent.mkdir()
            config.write_text(json.dumps({'files': {p: hashlib.sha256(b).hexdigest() for p,b in blobs.items()}}))
            self.assertEqual(central.candidates('base', 'head', 'alice'), [self.meta, other])
            blobs[str(self.path)] += b' '
            with self.assertRaises(ValueError):
                central.candidates('base', 'head', 'alice')

    def test_cache_integrity(self):
        secret = 'ef'*32
        data = [self.meta]
        saved = dict(records=data, signature=central.signature(data, secret))
        for bad in (False, True):
            if bad:
                self.meta['seed'] = 43
            mock = subprocess.CompletedProcess([], 0, stdout=json.dumps(saved).encode())
            with patch.object(subprocess, 'run', return_value=mock):
                if bad:
                    with self.assertRaises(ValueError):
                        central.verified_cache(secret)
                else:
                    self.assertIn('c'*64, central.verified_cache(secret))

    def test_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scores.json').write_text('[]')
            build_site.build(root)
            self.assertNotIn('__SCORES__', (root / 'site/index.html').read_text())
