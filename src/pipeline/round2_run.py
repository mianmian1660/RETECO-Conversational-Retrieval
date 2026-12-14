"""Dependency-driven round-two driver. Every subprocess is audited; failure stops dependents.

Run from repo root on server. This command orchestrates fit/valid only. The separate
freeze/refit/dev command is deliberately gated by complete validation artifacts.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import fcntl
import json
import os
import subprocess
import time
from common.base import REPO, config, dump, sha
from common.round2 import CONFIG, root

PYTHON=REPO/'.venv-sweep/bin/python'
TRAIN_PYTHON=REPO/'.venv-round2/bin/python'


def wait_job(name):
    path=root()/'jobs'/(name+'.json')
    while True:
        value=json.loads(path.read_text()) if path.exists() else {}
        status=value.get('status')
        if status=='succeeded': return
        if status in ('failed','stopped'): raise RuntimeError(f'Dependency {name}: {value}')
        time.sleep(15)


def _command(job,gpu,script,*args,training=False,lexical=False):
    path=root()/'jobs'/(job+'.json')
    if path.exists():
        old=json.loads(path.read_text())
        if old['status']=='succeeded': return
        if old['status'] in ('waiting','running'):
            wait_job(job); return
        raise RuntimeError(f'Failed job {job}; diagnose and use an explicit retry name')
    cmd=[str(PYTHON),'src/pipeline/ledger.py','--root',str(root()),'--config',str(CONFIG),'--job',job]
    if gpu: cmd+=['--gpu',str(gpu)]
    # Foreground ledger is logged here, so command/state/log remain a reviewable unit.
    log=root()/'jobs'/(job+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as stream:
        subprocess.run(cmd+['--',str(REPO/'.venv/bin/python' if lexical else TRAIN_PYTHON if training else PYTHON),script,*map(str,args)],cwd=REPO,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)



def command(job,gpu,script,*args,training=False,lexical=False):
    # Two independent source workers may reach the same job. Claim once, then
    # reuse its successful state rather than racing log creation or duplicate GPUs.
    aliases=json.loads(os.environ.get('ROUND2_RETRY_MAP','{}'))
    job=aliases.get(job,job)
    folder=root()/'jobs'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(job+'.admission.lock')).open('a') as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        return _command(job,gpu,script,*args,training=training,lexical=lexical)

def prepare():
    wait_job('p0-preflight')
    # Initial index process predates global device locks; wait explicitly.
    wait_job('n01-index')
    command('protocol-checks',2,'src/evaluation/round2_checks.py')
    wait_job('setup-training-v2')
    command('qlora-backward-smoke-v2',2,'src/evaluation/round2_training_smoke.py','generator',training=True)
    for split in ('fit','valid'):
        command('baseline-cuda-'+split,2,'src/retrieval/round2_search.py','--split',split)
    command('n01-cuda-valid',2,'src/retrieval/round2_search.py','--split','valid','--index','chunks')
    command('cuda-backend-equivalence',None,'src/evaluation/round2_backend.py')
    for split in ('fit','valid'):
        command('n03-extract-'+split,2,'src/methods/round2_generate.py','generate','--split',split,'--methods','n03_extract')
        command('n03-rank-'+split,2,'src/methods/round2_generate.py','rank-clues','--split',split)
        command('n03-'+split,2,'src/methods/round2_generate.py','generate','--split',split,'--methods','n03','n03_no_feedback')
    wait_job('download-models-v5')
    command('selector-backward-smoke-v2',2,'src/evaluation/round2_training_smoke.py','selector',training=True)
    for split in ('fit','valid'):
        command('retpo-'+split,2,'src/methods/round2_retpo.py','--split',split)
    wait_job('n02-fit-v3')
    command('n02-valid',3,'src/methods/round2_generate.py','generate','--split','valid','--methods',
            'n02','n02_sample101','n02_sample202','m09','m11')
    for split in ('fit','valid'):
        command('pool-cuda-'+split,None,'src/methods/round2_candidates.py','--split',split)
        command('pool-search-cuda-'+split,2,'src/retrieval/round2_search.py','--split',split,'--methods',*[f'pool{i}' for i in range(8)])
        command('main-search-'+split,2,'src/retrieval/round2_search.py','--split',split,'--methods','n02','n03','n03_no_feedback','retpo',
                '--modes','append','only','no_anchors')
        command('pool-controls-'+split,None,'src/evaluation/round2_controls.py','--split',split)
        command('bm25-controls-'+split,None,'src/retrieval/round2_lexical.py','--split',split,lexical=True)
    command('fit-labels',None,'src/evaluation/round2_metrics.py','labels','--split','fit')
    dump(root()/'manifests/prepared.json',{'complete':True,'config_sha':sha(CONFIG),'finished_at':time.time()})


def learn():
    assert (root()/'manifests/prepared.json').exists()
    # A small, declared epoch grid. Select by real held-out retrieval, never loss.
    command('sft-fit',2,'src/methods/round2_learning.py','sft','--split','fit','--epochs',3,training=True)
    command('selector-fit',3,'src/methods/round2_learning.py','selector','--split','fit','--epochs',5,training=True)
    methods=['baseline','n01','n02_append','n03_append','n03_no_feedback_append','retpo_append','pool_first','pool_rrf','n03_head_append','n02_bm25_append','n02_bm25_only','n02_bm25_no_anchors']
    command('zero-valid',2,'src/methods/round2_learning.py','predict-generator','--split','valid','--name','n04_zero',training=True)
    command('zero-search',2,'src/retrieval/round2_search.py','--split','valid','--methods','n04_zero')
    methods.append('n04_zero_append')
    for epoch in range(1,4):
        name=f'n04_sft_e{epoch}'
        adapter=root()/'models/n04_sft_fit_seed42'/f'epoch{epoch}'
        command(name+'-valid',2,'src/methods/round2_learning.py','predict-generator','--split','valid','--adapter',adapter,'--name',name,training=True)
        command(name+'-search',2,'src/retrieval/round2_search.py','--split','valid','--methods',name,'--modes','append','only','no_anchors')
        methods.extend([name+'_append',name+'_only',name+'_no_anchors'])
    for epoch in range(1,6):
        name=f'n05_e{epoch}'
        adapter=root()/'models/n05_fit_seed42'/f'epoch{epoch}.pt'
        command(name+'-valid',3,'src/methods/round2_learning.py','predict-selector','--split','valid','--adapter',adapter,'--name',name,training=True)
        command(name+'-search',3,'src/retrieval/round2_search.py','--split','valid','--methods',name,'--modes','append','only','no_anchors')
        methods.extend([name+'_append',name+'_only',name+'_no_anchors'])
    wait_job('validation-controls')
    command('sft-selection-metrics',None,'src/evaluation/round2_metrics.py','evaluate','--split','valid','--methods',*methods)
    metrics=json.loads((root()/'metrics/valid.json').read_text())
    sft_epoch=max(range(1,4),key=lambda e:metrics[f'n04_sft_e{e}_append']['macro']['ndcg'])
    adapter=root()/'models/n04_sft_fit_seed42'/f'epoch{sft_epoch}'
    command('dpo-fit',2,'src/methods/round2_learning.py','dpo','--split','fit','--adapter',adapter,'--epochs',2,training=True)
    for epoch in range(1,3):
        name=f'n04_dpo_e{epoch}'
        command(name+'-valid',2,'src/methods/round2_learning.py','predict-generator','--split','valid',
            '--adapter',root()/'models/n04_dpo_fit_seed42'/f'epoch{epoch}','--name',name,training=True)
        command(name+'-search',2,'src/retrieval/round2_search.py','--split','valid','--methods',name,'--modes','append','only','no_anchors')
        methods.extend([name+'_append',name+'_only',name+'_no_anchors'])
    command('all-validation-metrics',None,'src/evaluation/round2_metrics.py','evaluate','--split','valid','--methods',*methods)
    metrics=json.loads((root()/'metrics/valid.json').read_text())
    dpo_epoch=max(range(1,3),key=lambda e:metrics[f'n04_dpo_e{e}_append']['macro']['ndcg'])
    selector_epoch=max(range(1,6),key=lambda e:metrics[f'n05_e{e}_append']['macro']['ndcg'])
    dump(root()/'manifests/selection.json',{'config_sha':sha(CONFIG),'sft_epoch':sft_epoch,'dpo_epoch':dpo_epoch,
        'selector_epoch':selector_epoch,'validation_metrics_sha':sha(root()/'metrics/valid.json'),
        'grid':{'sft':[1,2,3],'dpo':[1,2],'selector':[1,2,3,4,5]}})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','learn','all'])
    p.add_argument('--retry',action='append',default=[],metavar='OLD=NEW')
    a=p.parse_args()
    if a.retry:os.environ['ROUND2_RETRY_MAP']=json.dumps(dict(item.split('=',1) for item in a.retry))
    assert Path.home().as_posix().startswith('/home/')
    if a.stage in ('prepare','all'): prepare()
    if a.stage in ('learn','all'): learn()
    if a.stage=='all':
        from pipeline.round2_finalize import finalize
        finalize()


if __name__=='__main__':
    main()
