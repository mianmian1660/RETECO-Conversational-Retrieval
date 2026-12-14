"""Secondary BM25 controls, using the same cached generation as DIVER."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from common.base import REPO,config,dump,LexicalIndex,write_run,sha
from common.round2 import root,settings,rows_for,render
from methods.neural import ensure_signature


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    a=p.parse_args()
    for domain in config()['domains']:
        rows=rows_for(domain,a.split)
        assert (REPO/settings()['old_root']/domain/'lexical.joblib').exists(), 'Old lexical cache required; do not write to old root'
        index=LexicalIndex(REPO/settings()['old_root'],domain)
        source=root()/'candidates'/domain/a.split/'n02.json'
        payload=json.loads(source.read_text()); assert payload['complete']
        for mode in ('append','only','no_anchors'):
            path=root()/domain/a.split/f'n02_bm25_{mode}.trec'
            fp=ensure_signature(path.with_suffix('.signature.json'),{'generation_sha':sha(source),'mode':mode,'source_sha':sha(Path(__file__))})
            if path.exists() and path.with_suffix('.timing.json').exists(): continue
            run={}; times={}
            for row in rows:
                tick=time.perf_counter()
                query=render(row,payload['rows'][row['topic']]['action'],mode)
                run.update(index.search([row],[query])); times[row['topic']]=time.perf_counter()-tick
            write_run(path,run)
            dump(path.with_suffix('.timing.json'),{'fingerprint':fp,'seconds_by_query':times,'complete':True})
        print('BM25 COMPLETE',domain,a.split,flush=True)


if __name__=='__main__': main()
