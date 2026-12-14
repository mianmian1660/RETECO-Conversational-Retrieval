"""Freeze publication must not overwrite an index or numerical proof file."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation import audit as sweep_audit
from common import base as common
from pipeline import freeze


class FreezePublicationTest(unittest.TestCase):
    def test_marker_publication_preserves_numeric_proof_and_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            root = repo / 'run'
            cfg = {'domains':['tiny'], 'models':{}, 'methods':{
                '01_nb':'NB', '03_mlp':'MLP', '05_dan':'DAN', '06_bigru':'GRU', '07_rm3':'RM3'}}
            common.dump(repo / 'configs/method_sweep.json', cfg)
            (repo / 'src').mkdir()
            (repo / 'src/sentinel.py').write_text('# test source\n')
            common.dump(root / 'manifests/data.json', {'synthetic':True})
            common.dump(root / 'manifests/splits.json', {'synthetic':True})
            common.dump(root / 'metrics/valid.json', {'complete':True, 'macro':{
                name:{'ndcg_cut_10':.5} for name in cfg['methods']}})
            chosen = {'epochs':1, 'seed':42, 'validation_ndcg10':.5}
            selection = root / 'classical/frozen.json'
            common.dump(selection, {'methods':{
                '01_nb':{'parameter':1e-9, 'validation_ndcg10':.5},
                '03_mlp':chosen, '05_dan':{**chosen,'no_interaction':False},
                '06_bigru':{**chosen,'threshold':.3,'no_current':False}}})
            common.dump(root / 'classical/rm3.frozen.json', {'validation_ndcg10':.5})
            common.dump(root / 'numerical_probe/bf16-stable-position-v1/summary.json',
                        {'complete':True,'cases':22,'passed_cases':0})
            for encoder in ('diver','splade'):
                folder = root / 'tiny/encodings' / encoder
                common.dump(folder / 'ids.json', ['d1','d2'])
                target = folder / ('docs-0000000.npy' if encoder == 'diver' else 'docs-0000000.npz')
                if encoder == 'diver':
                    np.save(target, np.eye(2, dtype=np.float16))
                else:
                    sparse.save_npz(target, sparse.csr_matrix(np.eye(2, dtype=np.float32)))
                common.dump(folder / 'complete.json', {'count':2,'shards':[
                    {'begin':0,'end':2,'count':2,'sha256':common.sha(target)}]})
            proof = root / 'tiny/valid/15_qwenrerank.numeric.json'
            common.dump(proof, {'candidate_count':100,'allclose':True,'same_order':True,
                               'dtype':'float32','tf32':False,'max_abs_diff':1e-6})
            original_proof = proof.read_bytes()
            arguments = ['freeze','--root',str(root),'--selection',str(selection)]
            with mock.patch.object(freeze,'REPO',repo), \
                 mock.patch.object(freeze,'config',return_value=cfg), \
                 mock.patch.object(freeze.subprocess,'check_output',return_value='test-commit\n'), \
                 mock.patch.object(sweep_audit,'domain_data',return_value=({'d1','d2'},[],{'q':{'d1':1}},0)), \
                 mock.patch.object(sweep_audit,'read_checked',return_value=({},[])), \
                 mock.patch.object(common,'corpus',return_value=(['d1','d2'],['one','two'])), \
                 mock.patch.object(sys,'argv',arguments), contextlib.redirect_stdout(io.StringIO()):
                freeze.main()
                marker = root / 'manifests/frozen.json'
                self.assertTrue(marker.exists())
                self.assertEqual(json.loads(marker.read_text())['code_sha'],'test-commit')
                self.assertEqual(proof.read_bytes(),original_proof)
                marker_bytes = marker.read_bytes()
                with self.assertRaises(AssertionError):
                    freeze.main()
                self.assertEqual(marker.read_bytes(),marker_bytes)
                self.assertEqual(proof.read_bytes(),original_proof)


if __name__ == '__main__':
    unittest.main()
