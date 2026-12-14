"""One explicit recovery for the diagnosed old download dependency; no blind retry loop."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import subprocess
import time
from common.base import REPO
from common.round2 import CONFIG,root


def failure_detail(path, record):
    detail=record.get('error') or ''
    log=path.with_suffix('.log')
    if log.exists():
        detail+='\n'+log.read_text()[-16000:]
    return detail


def main():
    path=root()/'jobs/round2-driver-v4.json'
    while True:
        record=json.loads(path.read_text())
        if record['status']=='succeeded': return
        if record['status'] in ('failed','stopped'):
            # All other failures require actual diagnosis. This recovery only replaces
            # the download job deliberately stopped after observed range timeouts.
            assert 'Dependency download-models:' in failure_detail(path,record), record
            replacement=json.loads((root()/'jobs/download-models-v5.json').read_text())
            assert replacement['status']=='succeeded', 'Replacement download must be verified before recovery'
            break
        time.sleep(15)
    subprocess.run([str(REPO/'.venv-sweep/bin/python'),'src/pipeline/ledger.py','--root',str(root()),
        '--config',str(CONFIG),'--job','round2-driver-v5','--',str(REPO/'.venv-sweep/bin/python'),
        'src/pipeline/round2_run.py','all'],cwd=REPO,check=True)


if __name__=='__main__': main()
