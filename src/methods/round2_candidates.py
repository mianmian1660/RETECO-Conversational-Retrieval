"""Assemble frozen candidate pool; generation outputs remain label-free."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
from common.base import config, dump, fingerprint, sha
from common.round2 import CONFIG, root, rows_for, keep, serialize

SOURCES=['m09','m11','n02','n02_sample101','n02_sample202','n03','retpo']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    a=p.parse_args()
    for domain in config()['domains']:
        folder=root()/'candidates'/domain/a.split
        source_payload={s:json.loads((folder/(s+'.json')).read_text()) for s in SOURCES}
        assert all(p['complete'] for p in source_payload.values())
        rows={}
        for row in rows_for(domain,a.split):
            candidates=[{'source':'keep','action':keep(),'completion':serialize(keep())}]
            seen={serialize(keep())}
            for source in SOURCES:
                record=source_payload[source]['rows'][row['topic']]
                text=record['completion']
                assert fingerprint(text)==record['completion_sha']
                if text not in seen:
                    candidates.append({'source':source,'action':record['action'],'completion':text})
                    seen.add(text)
            for i,candidate in enumerate(candidates):
                candidate.update(index=i,completion_sha=fingerprint(candidate['completion']))
            rows[row['topic']]={'query':row['query'],'history':row['history'],'candidates':candidates}
        dump(folder/'pool.json',{'schema':'round2-pool-v1','config_sha':sha(CONFIG),
             'source_sha':{s:sha(folder/(s+'.json')) for s in SOURCES},'rows':rows,'complete':True})
        # Retrieval gets one action per row per slot; duplicate slots use KEEP and remain masked in learning.
        for i in range(8):
            dump(folder/f'pool{i}.json',{'complete':True,'rows':{topic:{'action':value['candidates'][i]['action'] if i<len(value['candidates']) else keep()}
                  for topic,value in rows.items()}})
        print(f'POOL COMPLETE {domain} {a.split}',flush=True)


if __name__=='__main__':
    main()
