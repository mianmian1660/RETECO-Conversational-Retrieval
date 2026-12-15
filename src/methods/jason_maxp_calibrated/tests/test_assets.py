import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from reteco_agg.assets import verify_remote

class AssetTests(unittest.TestCase):
    def test_remote_lfs_and_git_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'x';b=b'example';path.write_bytes(b)
            entry=SimpleNamespace(size=len(b),lfs={'sha256':hashlib.sha256(b).hexdigest()})
            verify_remote(path,entry)
            entry.lfs=None;entry.blob_id=hashlib.sha1(b'blob 7\0'+b).hexdigest();verify_remote(path,entry)
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_remote(path,entry)

if __name__=='__main__':unittest.main()
