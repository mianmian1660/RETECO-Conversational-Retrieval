"""Resource checks only; never selects a physical GPU or submits a job."""
import os

def validate_gpu_policy(torch, profile='school-a100'):
    if profile not in ('school-a100', 'single-gpu'):
        raise ValueError('Unknown execution profile')
    if profile == 'school-a100' and not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('GPU run must be inside an allocated Slurm job')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible GPU; use your own authorized allocation')
    if profile == 'school-a100' and 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected allocated A100; no silent hardware switch')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Frozen model configuration requires BF16 support')
