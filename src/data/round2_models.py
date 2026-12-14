"""Pinned models, with bounded retries only for diagnosed transient network failures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import subprocess
import time


def main():
    command=[sys.executable,'src/data/model_shards.py','--config','configs/round2_five.json',
             '--models','retpo','selector',*sys.argv[1:]]
    for attempt in range(12):
        result=subprocess.run(command)
        if result.returncode==0: return
        if result.returncode!=75: result.check_returncode()
        if attempt==11: result.check_returncode()
        print(f'Transient download failure; preserve verified ranges and retry {attempt+1}/12 after 60s',flush=True)
        time.sleep(60)


if __name__=='__main__': main()
