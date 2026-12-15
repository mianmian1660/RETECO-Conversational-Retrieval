"""Validate and flatten the frozen primary's 11 TREC files for team submission."""
import argparse,json,math,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reteco_agg.core import DOMAINS,read,dump,digest
from reteco_agg.data import queries,corpus

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();name='chunkcount_calibrated_005'
    if a.output.exists():raise ValueError('Use a NEW export directory')
    if read(a.run/'COMPLETE.json')['status']!='complete':raise ValueError('Run is incomplete')
    files=[];total=0
    for domain in DOMAINS:
        path=a.run/'dev/runs'/domain/(name+'.trec')
        expected={r['topic'] for r in queries(a.data/domain/'benchmark_dev.json',domain)}
        ids={d for d,_ in corpus(a.data/domain/'documents.jsonl')};found={}
        for line in path.read_text(encoding='utf-8').splitlines():
            q,q0,d,rank,score,tag=line.split();rank=int(rank);score=float(score)
            if q0!='Q0' or q not in expected or d not in ids or not math.isfinite(score):raise ValueError('Invalid TREC identifiers or score')
            rows=found.setdefault(q,[])
            if rank!=len(rows)+1 or score!=101-rank:raise ValueError('Ranks or scores do not follow frozen encoding')
            rows.append(d)
        if set(found)!=expected or any(len(v)!=100 or len(set(v))!=100 for v in found.values()):raise ValueError('Missing/duplicate query or documents')
        total+=len(found);files.append((domain,path))
    if total!=858:raise ValueError('Expected all 858 Dev turns')
    a.output.mkdir(parents=True)
    for domain,path in files:shutil.copyfile(path,a.output/(domain+'.trec'))
    shutil.copyfile(Path(__file__).resolve().parents[1]/'configs/calibrated_frozen.json',a.output/'config.json')
    dump(a.output/'export_manifest.json',{'queries':total,'method':name,
         'files':{d+'.trec':digest(a.output/(d+'.trec')) for d,_ in files},
         'central_score_submitted':False})
    print(f'Exported and validated {total} turns in 11 TREC files; nothing uploaded.')

if __name__=='__main__':main()
