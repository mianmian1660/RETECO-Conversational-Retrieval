"""Fill GPU3 with independent valid/transfer sources while GPU2 handles feedback."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.round2_run import command,wait_job


def main():
    wait_job('n02-fit-v3')
    command('n02-valid',3,'src/methods/round2_generate.py','generate','--split','valid','--methods',
            'n02','n02_sample101','n02_sample202','m09','m11')
    wait_job('download-models-v5')
    for split in ('fit','valid'):
        command('retpo-'+split,3,'src/methods/round2_retpo.py','--split',split)


if __name__=='__main__': main()
