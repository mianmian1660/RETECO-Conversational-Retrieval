"""全量实验依赖图：等待资源、两张卡排他执行、失败保留，可重启继续。

调度仅使用任务账本的成功状态，不把存在文件误认作完成。实现错误需本机修复、
Git同步后，显式 --retry-failed 新建后缀任务；不会自动改方法或吞掉异常。
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import DEFAULT_ROOT, REPO, config, dump


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--phase', choices=['validation', 'final', 'all'], default='all')
    p.add_argument('--diver-batch', type=int, default=16)
    p.add_argument('--splade-batch', type=int, default=16)
    a = p.parse_args()
    tasks = {}
    def task(name, command, deps=(), gpu=None, model=None, external=None, ready_files=()):
        tasks[name] = dict(command=command, deps=list(deps), gpu=gpu, model=model,
                          external=external, ready_files=list(ready_files))
    cpu, gpu = '.venv/bin/python', '.venv-sweep/bin/python'
    classical = lambda stage, *extra: [gpu if stage in ('validate','predict','refit','w2v-retrieve') else cpu,
                        str(REPO / 'src/methods/classical.py'),stage,'--root',str(a.root),*extra]
    pretrained = lambda stage, *extra: [gpu,str(REPO / 'src/methods/neural.py'),'--stage',stage,'--root',str(a.root),*extra]
    search = lambda stage, split: [cpu,str(REPO / 'src/retrieval/rewrite_search.py'),'--stage',stage,'--root',str(a.root),'--split',split]
    audit = lambda stage, split: [cpu,str(REPO / 'src/evaluation/audit.py'),'--stage',stage,'--root',str(a.root),'--split',split]
    task('protocol', [], external='protocol-02')
    task('baseline-valid', [], external='baseline-valid-02')
    task('w2v', [], external='w2v-01')
    task('prepare-train', classical('prepare','--splits','train'), ('w2v','protocol'))
    task('classical-validate', classical('validate'), ('prepare-train',), '3')
    task('classical-select-gru',classical('retrieve','--split','valid'),('classical-validate',))
    task('classical-predict-valid',classical('predict','--split','valid'),('classical-select-gru',),'3')
    task('w2v-valid',classical('w2v-retrieve','--split','valid'),('prepare-train',),'3')
    task('rm3-valid',classical('rm3','--split','valid'),('prepare-train',))
    task('rm3-calibration-valid',[cpu,str(REPO / 'src/retrieval/rm3_calibration.py'),'--root',str(a.root),
                                 '--split','valid'],('prepare-train',))
    for key,card,batch in [('diver','2',a.diver_batch),('splade','3',a.splade_batch)]:
        task('smoke-'+key,pretrained('encode-'+key,'--batch-size','2','--max-shards','1',
                                    '--domains','biology'),('protocol',),card,key)
        task('smoke-batch-'+key,pretrained('encode-'+key,'--batch-size',str(batch),'--max-shards','2',
                                          '--domains','biology'),('smoke-'+key,),card,key)
        extra_domains = ['--domains', *config()['domains'][:8]] if key == 'diver' else []
        task('encode-'+key,pretrained('encode-'+key,'--batch-size',str(batch),*extra_domains),('smoke-batch-'+key,),card,key)
    task('generate-valid',pretrained('generate','--split','valid','--batch-size','4'),('protocol',),'3','rewriter')
    task('quretec-valid',pretrained('quretec','--split','valid'),('protocol',),'3','quretec')
    task('sparse-valid',pretrained('sparse','--split','valid'),('encode-splade',),'3','splade')
    task('sparse-valid-backendcheck',pretrained('sparse','--split','valid'),('encode-splade',),'2','splade')
    task('encode-diver-assist',pretrained('encode-diver','--batch-size',str(a.diver_batch),
         '--domains',*config()['domains'][8:]),('generate-valid','quretec-valid','sparse-valid',
         'w2v-valid','classical-predict-valid'),'3','diver')
    early_domains = config()['domains'][:6] + config()['domains'][8:]
    task('dense-valid-early',pretrained('dense','--split','valid','--views','--domains',*early_domains),
         ('encode-diver-assist','generate-valid'),'3','diver',
         ready_files=[a.root/d/'encodings/diver/complete.json' for d in early_domains])
    task('dense-valid',pretrained('dense','--split','valid','--views'),
         ('encode-diver','encode-diver-assist','dense-valid-early','generate-valid'),'2','diver')
    task('lexical-valid',search('lexical','valid'),('generate-valid','quretec-valid','baseline-valid','prepare-train'))
    task('fuse-valid',search('fuse','valid'),('lexical-valid','dense-valid'))
    probe_job = 'reranker-bf16-probe-01'
    task('reranker-numeric-probe',[gpu,str(REPO / 'src/evaluation/rerank_probe.py'),'--root',str(a.root),
         '--batch-size','8'],('fuse-valid',),'3','reranker',
         external=probe_job if (a.root/'jobs'/f'{probe_job}.json').exists() else None)
    task('rerank-valid',pretrained('rerank','--split','valid','--batch-size','8','--skip-complete',
         '--domains',*config()['domains'][:5]),('fuse-valid',),'2','reranker')
    task('rerank-valid-assist',pretrained('rerank','--split','valid','--batch-size','8','--skip-complete',
         '--domains',*sorted(config()['domains'][5:],key=lambda d:d!='robotics')),
         ('fuse-valid','reranker-numeric-probe'),'3','reranker')
    required = list(tasks)
    task('audit-valid',audit('evaluate','valid'),required)
    task('diagnostics-valid',[cpu,str(REPO / 'src/evaluation/diagnostics.py'),'--root',str(a.root),
                              '--split','valid'],('audit-valid',))
    task('freeze',[cpu,str(REPO / 'src/pipeline/freeze.py'),'--root',str(a.root),'--selection',
                  str(a.root/'classical/frozen.json')],('audit-valid','diagnostics-valid'))
    validation_tasks = set(tasks)
    task('baseline-dev',audit('baselines','dev'),('freeze',))
    task('prepare-refit',classical('prepare-refit'),('freeze',))
    task('classical-refit',classical('refit'),('prepare-refit',),'3')
    task('prepare-dev',classical('prepare','--splits','dev'),('freeze',))
    task('benchmark-baselines',[cpu,str(REPO / 'src/retrieval/baselines.py'),'--root',str(a.root),
                               '--split','dev'],('baseline-dev','prepare-dev'))
    task('classical-predict-dev',classical('predict','--split','dev'),('classical-refit','prepare-dev'),'3')
    task('classical-retrieve-dev',classical('retrieve','--split','dev'),('classical-predict-dev',))
    task('w2v-dev',classical('w2v-retrieve','--split','dev'),('prepare-dev',),'3')
    task('rm3-dev',classical('rm3','--split','dev'),('prepare-dev','freeze'))
    task('rm3-calibration-dev',[cpu,str(REPO / 'src/retrieval/rm3_calibration.py'),'--root',str(a.root),
                               '--split','dev'],('prepare-dev','freeze'))
    task('generate-dev',pretrained('generate','--split','dev','--batch-size','4'),('freeze',),'2','rewriter')
    task('quretec-dev',pretrained('quretec','--split','dev'),('freeze',),'2','quretec')
    task('sparse-dev',pretrained('sparse','--split','dev'),('freeze',),'3','splade')
    task('dense-dev',pretrained('dense','--split','dev','--views'),('generate-dev',),'2','diver')
    task('lexical-dev',search('lexical','dev'),('generate-dev','quretec-dev','baseline-dev','prepare-dev'))
    task('fuse-dev',search('fuse','dev'),('lexical-dev','dense-dev'))
    task('rerank-dev',pretrained('rerank','--split','dev','--batch-size','8','--skip-complete',
         '--domains',*config()['domains'][:5]),('fuse-dev',),'2','reranker')
    task('rerank-dev-assist',pretrained('rerank','--split','dev','--batch-size','8','--skip-complete',
         '--domains',*config()['domains'][5:]),('fuse-dev',),'3','reranker')
    finals = list(tasks)
    task('audit-dev',audit('evaluate','dev'),finals)
    task('reproduce-nb',[gpu,str(REPO / 'src/pipeline/reproduce.py'),'--root',str(a.root)],('audit-dev',))
    ablations = ['07_rm3_no_feedback','05_dan_no_interaction','05_dan_no_interaction_matched',
                 '06_bigru_no_current','06_bigru_no_current_matched','06_bigru_rule',
                 '03_mlp_s43','03_mlp_s44','05_dan_s43','05_dan_s44','06_bigru_s43','06_bigru_s44',
                 '11_dualview_swapped','11_dualview_minimal']
    task('audit-ablations',audit('evaluate','dev')+['--methods','b1',*ablations,'--label','dev_ablations'],('audit-dev',))
    task('diagnostics-dev',[cpu,str(REPO / 'src/evaluation/diagnostics.py'),'--root',str(a.root),
                            '--split','dev'],('audit-ablations',))
    task('costs-dev',[cpu,str(REPO / 'src/evaluation/costs.py'),'--root',str(a.root),'--split','dev'],
         ('audit-ablations','reproduce-nb','diagnostics-dev'))
    task('report-dev',[cpu,str(REPO / 'src/evaluation/report.py'),'--root',str(a.root),'--split','dev'],('costs-dev',))
    if a.phase == 'validation':
        tasks = {k:v for k,v in tasks.items() if k in validation_tasks}
    processes, jobs, status = {}, {}, {}
    ledger = a.root/'jobs'
    ledger.mkdir(parents=True,exist_ok=True)
    def state(name):
        path = ledger/f'{name}.json'
        return json.loads(path.read_text()) if path.exists() else None
    for name,t in tasks.items():
        chosen = t['external'] or 'pipeline-'+name+'-01'
        if not t['external']:
            counter = 2
            while state('pipeline-'+name+f'-{counter:02d}'):
                chosen = 'pipeline-'+name+f'-{counter:02d}'
                counter += 1
        previous = state(chosen)
        if previous and previous['status']=='failed' and a.retry_failed and not t['external']:
            chosen='pipeline-'+name+f'-{counter:02d}'
        jobs[name]=chosen
    while True:
        for name,t in tasks.items():
            value=state(jobs[name])
            status[name]=value['status'] if value else 'pending'
            if name in processes and processes[name].poll() is not None:
                assert value and value['status'] in ('succeeded','failed'), (name,'runner crashed')
        if all(s=='succeeded' for s in status.values()):
            dump(a.root/'pipeline.json',{'status':'succeeded','tasks':status,'jobs':jobs,'at':time.time()})
            print('ALL REQUIRED TASKS SUCCEEDED',flush=True)
            return
        busy={tasks[n]['gpu'] for n,s in status.items() if s in ('running','waiting') and tasks[n]['gpu']}
        cpu_busy=sum(not tasks[n]['gpu'] for n,s in status.items() if s in ('running','waiting'))
        launched=False
        for name,t in tasks.items():
            if status[name]!='pending' or t['external'] or not all(status[d]=='succeeded' for d in t['deps']):
                continue
            if t['model'] and not (Path.home()/'models/reteco-sweep'/t['model']/'verified.json').exists():
                continue
            if any(not path.exists() for path in t['ready_files']):
                continue
            if t['gpu'] in busy or (not t['gpu'] and cpu_busy>=2):
                continue
            command=[sys.executable,str(REPO / 'src/pipeline/ledger.py'),'--root',str(a.root),'--job',jobs[name]]
            if t['gpu']:
                command+=['--gpu',t['gpu']]
            log=ledger/(jobs[name]+'.log')
            assert not log.exists(), ('存在无状态日志需检查',log)
            with log.open('x') as stream:
                processes[name]=subprocess.Popen(command+['--']+t['command'],cwd=REPO,stdin=subprocess.DEVNULL,
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            status[name]='waiting'
            busy.add(t['gpu']) if t['gpu'] else None
            cpu_busy+=not bool(t['gpu'])
            launched=True
            print('LAUNCHED',name,jobs[name],flush=True)
        dump(a.root/'pipeline.json',{'status':'running','tasks':status,'jobs':jobs,'at':time.time()})
        active=any(s in ('running','waiting') for s in status.values())
        if not active and any(s=='failed' for s in status.values()):
            dump(a.root/'pipeline.json',{'status':'failed','tasks':status,'jobs':jobs,'at':time.time()})
            raise RuntimeError('任务失败，依赖未执行；检查账本并在本机修复后显式重试')
        time.sleep(5)


if __name__=='__main__':
    main()
