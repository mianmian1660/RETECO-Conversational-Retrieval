"""Fixed qualitative audit sample: one conversation and one turn per domain.

No judgments or result-dependent sampling. Agent review happens after all dev runs;
this is a small qualitative audit, not an estimate of the dataset-wide error rate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from common.base import config,dump,sha
from common.round2 import root,rows_for


def main():
    assert (root()/'metrics/independent.json').exists()
    rng=np.random.default_rng(42)
    sample=[]
    for domain in config()['domains']:
        rows=rows_for(domain,'dev')
        conversations={}
        for row in rows:conversations.setdefault(row['conversation'],[]).append(row)
        conversation=str(rng.choice(sorted(conversations)))
        turns=conversations[conversation]
        row=turns[int(rng.integers(len(turns)))]
        topic=row['topic']
        actions={}
        for method in ('n02','n03','n04_dpo_seed42','n05_seed42'):
            path=root()/'candidates'/domain/'dev'/(method+'.json')
            payload=json.loads(path.read_text())
            record=payload['rows'][topic]
            actions[method]={'action':record['action'],'fallback':record.get('fallback'),
                'selected_source':record.get('source'),'artifact_sha':sha(path)}
        clues=json.loads((root()/'candidates'/domain/'dev'/'n03_ranked.json').read_text())['rows'][topic]['clues']
        sample.append({'domain':domain,'conversation':conversation,'topic':topic,
            'query':row['query'],'history':row['history'],'actions':actions,'verified_feedback':clues})
    dump(root()/'reports/manual_sample.json',{'seed':42,'rule':'one uniform conversation then one uniform turn per domain',
        'purpose':'qualitative source support and drift audit; no gold-based sampling','rows':sample})
    print('MANUAL AUDIT SAMPLE READY',len(sample),'queries',4*len(sample),'method actions',flush=True)


if __name__=='__main__':main()
