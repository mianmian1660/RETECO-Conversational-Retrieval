"""Independent trec_eval-compatible verification from rank-encoded saved TREC files."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import pytrec_eval
from common.base import REPO,config,dump,filtered_judgments,read_run
from common.round2 import root,settings


def main():
    details=json.loads((root()/'metrics/dev_perquery.json').read_text())
    checks={}
    for method,domains in details.items():
        for domain,queries in domains.items():
            path=root()/domain/'dev'/(method+'.trec')
            run=read_run(path,raw=False)
            qrels=filtered_judgments(domain,'dev',set(run))
            score=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut_10','recall_100','recip_rank'}).evaluate(
                {q:dict(v) for q,v in run.items()})
            errors=[]
            for topic,v in queries.items():
                for name,key in [('ndcg','ndcg_cut_10'),('recall','recall_100'),('mrr','recip_rank')]:
                    errors.append(abs(v[name]-score[topic][key]))
            assert max(errors,default=0)<1e-10,(method,domain,max(errors))
            checks[method+'/'+domain]={'queries':len(queries),'max_error':max(errors,default=0)}
    dump(root()/'metrics/independent.json',{'complete':True,'checks':checks,'evaluator':'pytrec_eval on saved rank scores'})
    print('INDEPENDENT PASS',len(checks),flush=True)


if __name__=='__main__': main()
