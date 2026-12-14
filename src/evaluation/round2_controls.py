"""Candidate pool controls use the same candidates and budget as learned selection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
from common.base import config,dump,read_run,rrf,write_run
from common.round2 import root,rows_for


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['fit','valid','train','dev'],required=True)
    a=p.parse_args()
    for domain in config()['domains']:
        folder=root()/'candidates'/domain/a.split
        pool=json.loads((folder/'pool.json').read_text())['rows']
        runs=[read_run(root()/domain/a.split/f'pool{i}_append.trec') for i in range(8)]
        first,fused={},{}
        for row in rows_for(domain,a.split):
            topic=row['topic']; candidates=pool[topic]['candidates']
            first[topic]=runs[1 if len(candidates)>1 else 0][topic]
            # Variable deduplicated pool: padded KEEP slots never receive extra fusion weight.
            fused[topic]=rrf([{topic:runs[i][topic]} for i in range(len(candidates))])[topic]
        write_run(root()/domain/a.split/'pool_first.trec',first)
        write_run(root()/domain/a.split/'pool_rrf.trec',fused)


if __name__=='__main__':
    main()
