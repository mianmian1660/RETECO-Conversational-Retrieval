"""Before labeling: verify native GPU FP32 migration and unchanged feedback inputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from common.base import config,read_run,filtered_judgments,dump,sha
from common.round2 import root
from evaluation.round2_metrics import metrics


def main():
    archive=root()/'ablations/cpu-search-reference'
    records={}
    if not archive.exists():
        # Fresh reproduction: no CPU-generated teacher cache is reused. Each
        # native retrieval already has an exhaustive CPU numerical shadow check.
        for split,methods in [('fit',['baseline']),('valid',['baseline','n01'])]:
            for domain in config()['domains']:
                for method in methods:
                    path=root()/domain/split/(method+'.numeric.json')
                    check=json.loads(path.read_text())
                    assert check['max_abs_error']<=2e-6
                    records[f'{domain}/{split}/{method}']=check
        dump(root()/'manifests/cuda-backend-equivalence.json',{'complete':True,'records':records,
            'feedback_cache_reuse':False,'mode':'fresh native GPU run with exhaustive CPU numerical checks'})
        print('FRESH CUDA BACKEND PASS',len(records),flush=True)
        return
    for split,methods in [('fit',['baseline']),('valid',['baseline','n01'])]:
        for domain in config()['domains']:
            for method in methods:
                before_path=archive/domain/split/(method+'.trec')
                after_path=root()/domain/split/(method+'.trec')
                before,after=read_run(before_path),read_run(after_path)
                assert set(before)==set(after)
                truth=filtered_judgments(domain,'train' if split=='fit' else 'valid',set(after))
                metric_error=0.;raw_error=0.;same5=0
                before_stats=json.loads(before_path.with_suffix('.timing.json').read_text())['stats']
                after_stats=json.loads(after_path.with_suffix('.timing.json').read_text())['stats']
                for topic in before:
                    assert before_stats[topic]['input_token_ids']==after_stats[topic]['input_token_ids']
                    same5+=[d for d,_ in before[topic][:5]]==[d for d,_ in after[topic][:5]]
                    left,right=dict(before[topic]),dict(after[topic])
                    raw_error=max(raw_error,max(abs(left[d]-right[d]) for d in set(left)&set(right)))
                    a,b=metrics(before[topic],truth[topic]),metrics(after[topic],truth[topic])
                    metric_error=max(metric_error,max(abs(a[k]-b[k]) for k in a))
                assert raw_error<=2e-6 and metric_error==0.,(domain,split,method,raw_error,metric_error)
                if method=='baseline':assert same5==len(before),'Feedback inputs changed: do not reuse teacher cache'
                records[f'{domain}/{split}/{method}']={'queries':len(before),'same_top5':same5,
                    'max_raw_error':raw_error,'max_metric_error':metric_error,
                    'before_sha':sha(before_path),'after_sha':sha(after_path)}
    dump(root()/'manifests/cuda-backend-equivalence.json',{'complete':True,'records':records,
        'feedback_cache_reuse':'all actual initial top5 and q/H token IDs unchanged',
        'precision':'FP32 exhaustive dot, TF32 disabled; FP16 stored documents; BF16 encoder unchanged'})
    print('CUDA MIGRATION PASS',len(records),'domain/split/method checks',flush=True)


if __name__=='__main__':main()
