import unittest
from types import SimpleNamespace
from unittest.mock import patch
from reteco_agg.runtime import validate_gpu_policy

def device(name='NVIDIA A100',count=1,bf16=True):
    return SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:count,
        get_device_name=lambda _:name,is_bf16_supported=lambda:bf16))

class RuntimeTests(unittest.TestCase):
    def test_school_default_requires_slurm(self):
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'Slurm'):validate_gpu_policy(device())

    def test_school_rejects_other_card_and_accepts_a100(self):
        with patch.dict('os.environ',{'SLURM_JOB_ID':'test'},clear=True):
            with self.assertRaisesRegex(RuntimeError,'A100'):validate_gpu_policy(device('RTX 4090'))
            validate_gpu_policy(device())

    def test_explicit_teammate_profile_accepts_4090_without_slurm(self):
        with patch.dict('os.environ',{},clear=True):validate_gpu_policy(device('RTX 4090'),'single-gpu')

    def test_no_implicit_multi_gpu_or_cpu_fallback(self):
        for count in (0,2):
            with self.assertRaisesRegex(RuntimeError,'one visible'):validate_gpu_policy(device(count=count),'single-gpu')

    def test_bf16_and_profile_errors(self):
        with self.assertRaisesRegex(RuntimeError,'BF16'):validate_gpu_policy(device(bf16=False),'single-gpu')
        with self.assertRaises(ValueError):validate_gpu_policy(device(),'typo')
