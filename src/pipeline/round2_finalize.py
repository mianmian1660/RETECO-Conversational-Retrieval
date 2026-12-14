"""Freeze only after full validation, refit all seeds, then gated full-dev evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import subprocess
import time
from common.base import REPO,config,dump,fingerprint,read_run,sha,write_run
from common.round2 import CONFIG,settings,root,rows_for
from methods.round2_candidates import SOURCES
from pipeline.round2_run import command



def measured_valid_cost(method,model_name):
    generation=0.;retrieval=0.;count=0
    sources={'N02':['n02'],'N03':['n03','n03_extract'],'N04':[model_name],
             'N05':SOURCES+['n03_extract',model_name]}[method]
    for domain in config()['domains']:
        count+=len(rows_for(domain,'valid'))
        for source in sources:
            payload=json.loads((root()/'candidates'/domain/'valid'/(source+'.json')).read_text())
            for row in payload['rows'].values():
                timing=row.get('timing',{})
                generation+=timing.get('seconds',row.get('seconds',0.))
        path=root()/domain/'valid'/(model_name+'_append.timing.json')
        retrieval+=sum(json.loads(path.read_text())['seconds_by_query'].values())
        if method in ('N03','N05'):
            retrieval+=sum(json.loads((root()/domain/'valid/baseline.timing.json').read_text())['seconds_by_query'].values())
            clues=json.loads((root()/'candidates'/domain/'valid/n03_ranked.json').read_text())['rows']
            generation+=sum(r['seconds'] for r in clues.values())
    return (generation+retrieval)/count

def freeze():
    for name in ('preflight','protocol-checks','training-smoke-generator','training-smoke-selector','cuda-backend-equivalence'):
        record=json.loads((root()/'manifests'/(name+'.json')).read_text())
        if name!='preflight': assert record['complete'], name
    fit=json.loads((root()/'preferences/fit.json').read_text())
    quality={method:{} for method in ('n02','n03')}
    for domain in config()['domains']:
        expected={r['topic'] for r in rows_for(domain,'fit')}
        actual={r['topic'] for r in fit['rows'] if r['domain']==domain}
        assert expected==actual, f'Fit/valid label leakage or missing input: {domain}'
        index=json.loads((root()/'indexes'/domain/'complete.json').read_text())
        assert index['coverage']==1.0 and index['first_exact']==index['documents']
        for method in ('n02','n03'):
            generated=json.loads((root()/'candidates'/domain/'valid'/(method+'.json')).read_text())
            assert generated['complete']
            count=len(generated['rows'])
            failures=sum(bool(v.get('fallback')) for v in generated['rows'].values())
            quality[method][domain]={'queries':count,'fallbacks':failures,'high_fallback':failures>=.9*count}
    # A failed domain is a reported result, not a reason to hide it or tune on dev.
    # Reject a globally degenerate fallback-only implementation before publishing.
    for method,domains in quality.items():
        assert sum(v['fallbacks'] for v in domains.values()) < .9*sum(v['queries'] for v in domains.values()), f'Globally degenerate fallback method: {method}'
    assert not (root()/'preferences/valid.json').exists(), 'Validation cannot supply preference labels'
    selected=json.loads((root()/'manifests/selection.json').read_text())
    assert selected['config_sha']==sha(CONFIG)
    assert selected['validation_metrics_sha']==sha(root()/'metrics/valid.json')
    metric=json.loads((root()/'metrics/valid.json').read_text())
    reference=json.loads((root()/'models/n04_dpo_fit_seed42/reference.json').read_text())
    assert reference['frozen_before_training']
    assert reference['reference_adapter_sha']==sha(root()/'models/n04_sft_fit_seed42'/f'epoch{selected["sft_epoch"]}'/'adapter_model.safetensors')
    sft=f'n04_sft_e{selected["sft_epoch"]}_append'
    dpo=f'n04_dpo_e{selected["dpo_epoch"]}_append'
    selector=f'n05_e{selected["selector_epoch"]}_append'
    # Main N04 remains SFT+DPO even if SFT-only wins, with both scores disclosed.
    main={'N01':'n01','N02':'n02_append','N03':'n03_append','N04':dpo,'N05':selector}
    runs={}
    for domain in config()['domains']:
        topics={r['topic'] for r in rows_for(domain,'valid')}
        for method in set(main.values())|{'baseline',sft,'pool_first','pool_rrf','retpo_append','n04_zero_append','n03_head_append',
                sft.removesuffix('_append')+'_only',dpo.removesuffix('_append')+'_only'}:
            path=root()/domain/'valid'/(method+'.trec')
            run=read_run(path)
            assert set(run)==topics
            assert all(len(v)==100 and len({d for d,_ in v})==100 for v in run.values())
            assert method in metric
            runs[domain+'/'+method]=sha(path)
    online_cost={name:measured_valid_cost(name,method.removesuffix('_append')) for name,method in main.items() if name!='N01'}
    improved=[(metric[method]['macro']['ndcg']-metric['baseline']['macro']['ndcg'],name,method)
              for name,method in main.items() if name!='N01']
    improved.sort(key=lambda item:(-item[0],online_cost[item[1]],item[1]))
    joint=improved[0][1] if improved[0][0]>0 else None
    source_files=sorted((REPO/'src').rglob('*.py'))+sorted((REPO/'configs').glob('*.json'))
    record={**selected,'validation_runs':runs,'main':main,'joint':joint,
        'generation_quality_valid':quality,'online_cost_valid_seconds':online_cost,
        'online_cost_scope':'sum of measured warm source compute and retrieval; cold setup excluded',
        'main_N04':'SFT+DPO regardless of SFT-only outcome','seeds':[42,43,44],
        'source_sha':{str(p.relative_to(REPO)):sha(p) for p in source_files},
        'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'frozen_at':time.time(),'dev_status':'exploratory; methods proposed after first-round dev diagnosis'}
    path=root()/'manifests/frozen.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert old['validation_runs']==runs and old['source_sha']==record['source_sha']
    else: dump(path,record)
    return record


def assemble_train():
    # The old validation partition becomes training data only after freeze.
    for domain in config()['domains']:
        output=root()/'candidates'/domain/'train'
        for method in SOURCES+[f'pool{i}' for i in range(8)]+['pool']:
            paths=[root()/'candidates'/domain/split/(method+'.json') for split in ('fit','valid')]
            values=[json.loads(p.read_text()) for p in paths]
            assert all(v['complete'] for v in values)
            assert not set(values[0]['rows'])&set(values[1]['rows'])
            merged={**values[0]['rows'],**values[1]['rows']}
            assert set(merged)=={r['topic'] for r in rows_for(domain,'train')}
            dump(output/(method+'.json'),{'complete':True,'rows':merged,'source_sha':[sha(p) for p in paths]})
        for i in range(8):
            paths=[root()/domain/split/f'pool{i}_append.trec' for split in ('fit','valid')]
            first,second=[read_run(p) for p in paths]
            assert not set(first)&set(second)
            write_run(root()/domain/'train'/f'pool{i}_append.trec',{**first,**second})


def finalize():
    frozen=freeze()
    assemble_train()
    command('train-labels',None,'src/evaluation/round2_metrics.py','labels','--split','train')
    for seed in frozen['seeds']:
        command(f'sft-refit-{seed}',2,'src/methods/round2_learning.py','sft','--split','train','--seed',seed,
            '--epochs',frozen['sft_epoch'],training=True)
        adapter=root()/'models'/f'n04_sft_train_seed{seed}'/f'epoch{frozen["sft_epoch"]}'
        command(f'dpo-refit-{seed}',2,'src/methods/round2_learning.py','dpo','--split','train','--seed',seed,
            '--epochs',frozen['dpo_epoch'],'--adapter',adapter,training=True)
        command(f'selector-refit-{seed}',3,'src/methods/round2_learning.py','selector','--split','train','--seed',seed,
            '--epochs',frozen['selector_epoch'],training=True)
    command('dev-generation',3,'src/methods/round2_generate.py','generate','--split','dev','--methods',
        'n02','n02_sample101','n02_sample202','m09','m11')
    command('dev-baseline',2,'src/retrieval/round2_search.py','--split','dev')
    command('dev-n01',2,'src/retrieval/round2_search.py','--split','dev','--index','chunks')
    command('dev-n03-extract',3,'src/methods/round2_generate.py','generate','--split','dev','--methods','n03_extract')
    command('dev-n03-rank',2,'src/methods/round2_generate.py','rank-clues','--split','dev')
    command('dev-n03',3,'src/methods/round2_generate.py','generate','--split','dev','--methods','n03','n03_no_feedback')
    command('dev-n03-head-extract',3,'src/methods/round2_generate.py','generate','--split','dev','--methods','n03_extract_head')
    command('dev-n03-head-rank',2,'src/methods/round2_generate.py','rank-clues','--split','dev','--clue-source','n03_extract_head','--ranked-name','n03_ranked_head')
    command('dev-n03-head',3,'src/methods/round2_generate.py','generate','--split','dev','--methods','n03_head')
    command('dev-retpo',3,'src/methods/round2_retpo.py','--split','dev')
    command('dev-pool',None,'src/methods/round2_candidates.py','--split','dev')
    command('dev-pool-search',2,'src/retrieval/round2_search.py','--split','dev','--methods',*[f'pool{i}' for i in range(8)])
    command('dev-pool-controls',None,'src/evaluation/round2_controls.py','--split','dev')
    command('dev-bm25-controls',None,'src/retrieval/round2_lexical.py','--split','dev',lexical=True)
    command('dev-controlled-search',2,'src/retrieval/round2_search.py','--split','dev','--methods',
        'n02','n03','n03_head','n03_no_feedback','retpo','--modes','append','only','no_anchors')
    command('dev-zero',3,'src/methods/round2_learning.py','predict-generator','--split','dev','--name','n04_zero',training=True)
    generated=['n04_zero']
    for seed in frozen['seeds']:
        for stage,epoch in [('sft',frozen['sft_epoch']),('dpo',frozen['dpo_epoch'])]:
            name=f'n04_{stage}_seed{seed}'
            adapter=root()/'models'/f'n04_{stage}_train_seed{seed}'/f'epoch{epoch}'
            command(name+'-dev',3,'src/methods/round2_learning.py','predict-generator','--split','dev',
                '--adapter',adapter,'--name',name,training=True)
            generated.append(name)
        name=f'n05_seed{seed}'
        command(name+'-dev',3,'src/methods/round2_learning.py','predict-selector','--split','dev',
            '--adapter',root()/'models'/f'n05_train_seed{seed}'/f'epoch{frozen["selector_epoch"]}.pt','--name',name,training=True)
        generated.append(name)
    command('dev-learned-search',2,'src/retrieval/round2_search.py','--split','dev','--methods',*generated)
    command('dev-n04-history-controls',2,'src/retrieval/round2_search.py','--split','dev','--methods','n04_sft_seed42','n04_dpo_seed42','--modes','only','no_anchors')
    joint_method={'N02':'n02','N03':'n03','N04':'n04_dpo_seed42','N05':'n05_seed42'}.get(frozen['joint'])
    if joint_method:
        command('dev-joint',2,'src/retrieval/round2_search.py','--split','dev','--methods',joint_method,'--index','chunks')
    methods=['baseline','n01','n02_append','n02_only','n02_no_anchors','n03_append','n03_only','n03_no_anchors',
             'n03_head_append','n03_no_feedback_append','n04_sft_seed42_only','n04_dpo_seed42_only','n04_sft_seed42_no_anchors','n04_dpo_seed42_no_anchors','retpo_append','pool_first','pool_rrf','n02_bm25_append','n02_bm25_only','n02_bm25_no_anchors']+[m+'_append' for m in generated]
    if joint_method: methods.append(joint_method+'_append_chunks')
    command('dev-metrics',None,'src/evaluation/round2_metrics.py','evaluate','--split','dev','--methods',*methods)
    command('independent-metrics',None,'src/evaluation/round2_independent.py')
    command('manual-audit-sample',None,'src/evaluation/round2_manual_sample.py')
    command('final-report',None,'src/evaluation/round2_report.py',training=True)


if __name__=='__main__':
    finalize()
