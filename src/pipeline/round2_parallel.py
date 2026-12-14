"""Independent GPU3 lanes with shared job admission and explicit dependencies."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import os
import time
from common.round2 import root
from pipeline.round2_run import command,wait_job


def validation():
    wait_job('cuda-backend-equivalence')
    wait_job('n03-valid')
    wait_job('retpo-valid')
    split='valid'
    command('pool-cuda-'+split,None,'src/methods/round2_candidates.py','--split',split)
    command('pool-search-cuda-'+split,3,'src/retrieval/round2_search.py','--split',split,'--methods',*[f'pool{i}' for i in range(8)])
    command('main-search-'+split,3,'src/retrieval/round2_search.py','--split',split,'--methods',
        'n02','n03','n03_no_feedback','retpo','--modes','append','only','no_anchors')
    command('pool-controls-'+split,None,'src/evaluation/round2_controls.py','--split',split)
    command('bm25-controls-'+split,None,'src/retrieval/round2_lexical.py','--split',split,lexical=True)
    command('n03-head-extract-valid',3,'src/methods/round2_generate.py','generate','--split',split,'--methods','n03_extract_head')
    command('n03-head-rank-valid',3,'src/methods/round2_generate.py','rank-clues','--split',split,
        '--clue-source','n03_extract_head','--ranked-name','n03_ranked_head')
    command('n03-head-valid',3,'src/methods/round2_generate.py','generate','--split',split,'--methods','n03_head')
    command('n03-head-search-valid',3,'src/retrieval/round2_search.py','--split',split,'--methods','n03_head')


def selector():
    wait_job('fit-labels')
    command('selector-fit',3,'src/methods/round2_learning.py','selector','--split','fit','--epochs',5,training=True)
    for epoch in range(1,6):
        name=f'n05_e{epoch}'
        command(name+'-valid',3,'src/methods/round2_learning.py','predict-selector','--split','valid',
            '--adapter',root()/'models/n05_fit_seed42'/f'epoch{epoch}.pt','--name',name,training=True)
        command(name+'-search',3,'src/retrieval/round2_search.py','--split','valid','--methods',name,
            '--modes','append','only','no_anchors')
    while not (root()/'manifests/frozen.json').exists():time.sleep(15)
    frozen=json.loads((root()/'manifests/frozen.json').read_text())
    wait_job('train-labels')
    for seed in frozen['seeds']:
        command(f'selector-refit-{seed}',3,'src/methods/round2_learning.py','selector','--split','train',
            '--seed',seed,'--epochs',frozen['selector_epoch'],training=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',choices=['validation','selector']);p.add_argument('--retry',action='append',default=[]);a=p.parse_args()
    if a.retry:os.environ['ROUND2_RETRY_MAP']=json.dumps(dict(item.split('=',1) for item in a.retry))
    (validation if a.lane=='validation' else selector)()
