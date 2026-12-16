"""Actual isolated standard-library CLI demonstration with synthetic inputs only."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);args=p.parse_args()
out=args.output.resolve()
if out.exists():raise SystemExit('Use a new output directory')
out.mkdir(parents=True)
here=Path(__file__).resolve().parent;script=here.parents[1]/'src/policy/retrieval_prior.py'
def run(*args):subprocess.run([sys.executable,'-I','-S',str(script),*map(str,args)],check=True)
run('fit','--candidates',here/'fit.jsonl','--labels',here/'labels.jsonl',
    '--manifest',here/'fit-manifest.json','--output',out/'prior.json')
prior_sha=hashlib.sha256((out/'prior.json').read_bytes()).hexdigest()
for source in ('maxp','calibrated'):
    candidates=here/('valid-'+source+'.jsonl')
    manifest=json.loads((here/'fit-manifest.json').read_text(encoding='utf-8'))
    manifest.pop('labels_sha256');manifest.update(split='valid',source=source,prior_sha256=prior_sha,
        candidate_sha256=hashlib.sha256(candidates.read_bytes()).hexdigest())
    path=out/(source+'-manifest.json');path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    run('apply','--prior',out/'prior.json','--candidates',candidates,'--manifest',path,
        '--source',source,'--output',out/source)
    lines=(out/source/'biology.trec').read_text(encoding='utf-8').splitlines()
    assert len(lines)==100 and [l.split()[3] for l in lines]==list(map(str,range(1,101)))
print('Synthetic prior fit and both application sources passed; no model, NumPy or site packages used.')
