"""CPU/standard-library validation; no real GPU or model claim."""
import importlib.util,subprocess,sys,unittest
from pathlib import Path
from unittest.mock import patch
SCRIPT=Path(__file__).resolve().parents[1]/'src/pipeline/retrieval25_gpu_guard.py'
spec=importlib.util.spec_from_file_location('retrieval25_gpu_guard',SCRIPT);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)

class ResourceGuardTests(unittest.TestCase):
 def test_idle_memory_budgets_and_unknown_model(self):
  g.check_idle_gpu({'free_mib':32768},0,'bge_0928')
  with self.assertRaisesRegex(RuntimeError,'insufficient'):g.check_idle_gpu({'free_mib':4096},0,'diver_4_1020')
  with self.assertRaises(ValueError):g.check_idle_gpu({'free_mib':32768},0,'different-model')

 def test_any_existing_compute_process_rejected_even_with_memory(self):
  with self.assertRaisesRegex(RuntimeError,'already has compute'):g.check_idle_gpu({'free_mib':32768},1,'diver_06')

 def test_ambiguous_visible_cards_never_selects_an_unallocated_card(self):
  rows='GPU-a, NVIDIA A100-PCIE-40GB, 580.95.05, 40960, 40000\nGPU-b, NVIDIA A100-PCIE-40GB, 580.95.05, 40960, 40000'
  with patch.object(g,'query',return_value=rows) as call:
   with self.assertRaisesRegex(RuntimeError,'Ambiguous'):g.inspect_allocated_gpu('diver_4')
   self.assertEqual(call.call_count,1)

 def test_occupancy_query_is_scoped_to_the_allocated_uuid(self):
  row='GPU-test, NVIDIA A100-PCIE-40GB, 580.95.05, 40960, 40000'
  with patch.object(g,'query',side_effect=[row,'']) as call:
   value=g.inspect_allocated_gpu('diver_4');self.assertEqual(value['uuid'],'GPU-test')
   self.assertIn('--id=GPU-test',call.call_args.args)
  with patch.object(g,'query',side_effect=[row,'GPU-test']):
   with self.assertRaisesRegex(RuntimeError,'already has compute'):g.inspect_allocated_gpu('diver_4')

 def test_cpu_helper_imports_without_any_site_packages(self):
  code="import runpy,sys;g=runpy.run_path(sys.argv[1]);g['check_idle_gpu']({'free_mib':32768},0,'bge_0928');assert 'torch' not in sys.modules"
  subprocess.run([sys.executable,'-I','-S','-c',code,str(SCRIPT)],check=True)

if __name__=='__main__':unittest.main()
