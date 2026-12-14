"""Start a fresh round-two root after editing only its output root and Git syncing.

Requires the immutable first-round data, core model snapshots and document index on
the compute server. Refuses to overwrite any existing experiment; all child commands run at REPO.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import subprocess
from common.base import REPO
from common.round2 import CONFIG,root
from pipeline.round2_run import command,PYTHON


def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    jobs=[
        ('setup-training-v2',None,['bash','scripts/setup_round2.sh']),
        ('download-models-v5',None,[str(PYTHON),'src/data/round2_models.py','--file-workers','1','--part-workers','2']),
        ('n01-index',2,[str(PYTHON),'src/retrieval/round2_chunks.py']),
        ('n02-fit-v3',3,[str(PYTHON),'src/methods/round2_generate.py','generate','--split','fit','--methods',
            'n02','n02_sample101','n02_sample202','m09','m11']),
        ('independent-query-sources',None,[str(PYTHON),'src/pipeline/round2_sources.py']),
        ('validation-controls',None,[str(PYTHON),'src/pipeline/round2_parallel.py','validation']),
        ('selector-lane',None,[str(PYTHON),'src/pipeline/round2_parallel.py','selector']),
        ('round2-main',None,[str(PYTHON),'src/pipeline/round2_run.py','all'])]
    if a.dry_run:
        print('Fresh root:',root())
        print('First run p0-preflight on GPU3, then dispatch:')
        for name,gpu,cmd in jobs:print(name,'GPU',gpu,cmd)
        return
    assert Path.home().as_posix().startswith('/home/'), 'Experiments only on server'
    assert not root().exists(), 'Choose a new config root; preserve previous experiments'
    command('p0-preflight',3,'src/pipeline/round2_preflight.py')
    for name,gpu,cmd in jobs:
        args=[str(PYTHON),'src/pipeline/ledger.py','--root',str(root()),'--config',str(CONFIG),
              '--job',name,'--detach']
        if gpu is not None:args+=['--gpu',str(gpu)]
        subprocess.run(args+['--']+cmd,cwd=REPO,check=True)


if __name__=='__main__':main()
