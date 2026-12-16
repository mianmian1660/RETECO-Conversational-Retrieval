"""Course-only queue continuation. Fixed methods; no process killing or scientific-code edits."""
import argparse,csv,hashlib,json,os,re,subprocess,time
from pathlib import Path

MODELS=('diver_4','diver_06','diver_17','diver_4_1020','bge_0928')
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)

def validate_smoke(folder,config,source,expected_fingerprint=None):
 v=read(folder/'smoke/passed.json');numeric=read(folder/'smoke/numeric.json')
 if v.get('status')!='passed' or v.get('source_sha256')!=source or v.get('real_train_docs',0)<20 or v.get('long_docs',0)<4:raise ValueError('Incomplete actual smoke evidence')
 if v['embedding_dim']!=config['hidden_size'] or v['batch_single_min_cosine']<.999 or v['pooling_max_abs_error']>2e-6:raise ValueError('Actual smoke numerical validation failed')
 if max(numeric['max_abs_errors'].values())>2e-6:raise ValueError('Actual CPU/GPU numerical check failed')
 if expected_fingerprint is not None and v['model_fingerprint']!=expected_fingerprint:raise ValueError('Actual smoke model fingerprint mismatch')
 return v

def validate_valid(folder,commit,source):
 v=read(folder/'VALID_COMPLETE.json')
 if v['code_commit']!=commit or v['source_sha256']!=source:raise ValueError('Validation method provenance mismatch')
 if v['prior_sha256']!=sha(folder/'prior.json') or v['summary_sha256']!=sha(folder/'evaluation/valid/summary.json'):raise ValueError('Completed validation changed')
 s=read(folder/'evaluation/valid/summary.json')
 if s['status']!='passed' or len(s['results'])!=5 or not s['independent_pytrec_verified'] or not s['per_query_recall_invariants']:raise ValueError('Missing actual five-condition validation')
 return v

def validate_complete(run):
 v=read(run/'COMPLETE.json')
 if not(v['status']=='complete' and v['conditions']==25 and v['cross_domain_results']==50 and v['domain_conditions']==550 and v['all_independent_audits_passed']):raise ValueError('Full25/550 not complete')
 if v['valid_trec_lines']+v['dev_trec_lines']!=3215000:raise ValueError('Incomplete TREC denominator')
 return v

def states(jobs):
 if not jobs:return {}
 result=subprocess.run(['sacct','-n','-P','-j',','.join(sorted(jobs,key=int)),'--format=JobIDRaw,State,ExitCode'],capture_output=True,text=True,check=True)
 out={}
 for line in result.stdout.splitlines():
  fields=line.split('|')
  if len(fields)>=3 and fields[0] in jobs:out[fields[0]]=(fields[1].split()[0].rstrip('+'),fields[2])
 return out

def owned_receipt(course,job,run,commit):
 v=read(course/'submissions'/('job-'+job+'.json'))
 if v['job_id']!=job or Path(v['run']).resolve()!=run or v['code_commit']!=commit:raise ValueError('Not an owned fixed-method job')
 return v

def make_report(run,state):
 with (run/'RESULTS.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 if len(rows)!=25:raise ValueError('Expected25 final CSV rows')
 best=max(rows,key=lambda r:float(r['dev_ndcg_cut_10']))
 text=['# DIVER/BGE五模型×五方法：实际全量结果','',
  '本报告仅在全部25条件、50份跨域结果和550个分域组合通过独立复算后生成。公开Dev已多次观察，结论为探索性；置信区间未做多重比较校正。','',
  '方法提交：`'+state['method_commit']+'`；资源检查提交：`'+state['guard_commit']+'`；队列接续提交：`'+state['driver_commit']+'`。','',
  '本轮Dev最高宏nDCG@10：'+best['model']+' / '+best['method']+'，'+format(float(best['dev_ndcg_cut_10']),'.6f')+'。这不构成跨数据集泛化证明。','',
  '|模型|方法|valid宏nDCG@10|Dev宏nDCG@10|Dev Recall@100|Dev MRR@100|Dev相对同模型MaxP增量|',
  '|---|---|---:|---:|---:|---:|---:|']
 for r in rows:text.append('|'+ '|'.join([r['model'],r['method']]+[format(float(r[k]),'.6f') for k in ('valid_ndcg_cut_10','dev_ndcg_cut_10','dev_recall_100','dev_mrr_100','dev_delta_vs_maxp_ndcg_cut_10')])+'|')
 text+=['','同模型五行共享编码、索引和基础查询成本，不得把共享成本五次相加。预热查询时延包含编码、全库精确评分及三个基础排名，排除加载/建库/序列化；先验拟合与应用另列。详见RESULTS.csv、paired_comparisons.json及跨模型/分组诊断。',
  '', '资源失败和等待保留在ledger、resource_checks、submissions与operations中。未用历史分数补填，未提交外部榜单。','']
 (run/'FINAL_REPORT.md').write_text('\n'.join(text),encoding='utf-8')

def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',required=True,type=Path);p.add_argument('--driver-commit',required=True);p.add_argument('--watch',action='store_true');p.add_argument('--poll-seconds',type=int,default=30);p.add_argument('--max-hours',type=float,default=18)
 a=p.parse_args();plan=read(a.plan);course=Path(plan['course']).resolve();run=Path(plan['run']).resolve();method=Path(plan['method_root']).resolve();guard=Path(plan['guard_root']).resolve()
 if not all(x.is_relative_to(course) for x in (run,method,guard,a.plan.resolve())):raise ValueError('Only this course paths accepted')
 if not re.fullmatch('[0-9a-f]{40}',a.driver_commit):raise ValueError('Actual immutable driver commit required')
 code=read(run/'code.json');commit=plan['method_commit'];source=code['source_sha256']
 if code['git_commit']!=commit or Path(code['package']).resolve()!=method:raise ValueError('Frozen method identity changed')
 for model,job in plan['initial_valid_jobs'].items():
  r=owned_receipt(course,job,run,commit)
  if r['phase']!='model-valid' or r['model']!=model:raise ValueError('Initial job mismatch')
 operations=course/'operations';operations.mkdir(exist_ok=True);statefile=operations/'queue-state.json';lock=operations/'QUEUE_DRIVER.lock'
 if not a.watch:
  print(json.dumps({'mode':'dry-run; no submissions','initial_jobs':plan['initial_valid_jobs'],'remaining_models':['diver_4_1020','bge_0928'],
   'resource_policy':'Only use credits released by our own actual compute jobs. Occupied-card exits grant no credit.','method_commit':commit,'source_sha256':source},indent=2));return
 fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(fd,json.dumps({'pid':os.getpid(),'started_unix':time.time()}).encode());os.close(fd)
 try:
  state=read(statefile) if statefile.exists() else {'method_commit':commit,'guard_commit':plan['guard_commit'],'driver_commit':a.driver_commit,
   'jobs':{j:{'model':m,'phase':'model-valid','initial':True,'handled':False} for m,j in plan['initial_valid_jobs'].items()},
   'models':{m:{'smoke':None,'valid':None,'blocked':None} for m in MODELS},'credits':0,'pending_submission':None,'final_job':None,'resource_rejections':[],
   'resource_probe_count':0,'last_resource_probe_unix':0}
  if state['method_commit']!=commit or state['guard_commit']!=plan['guard_commit'] or state['driver_commit']!=a.driver_commit:raise ValueError('Controller provenance changed')
  if state['pending_submission']:raise RuntimeError('Unknown previous submission state; inspect journal before resuming')
  # Adopt already submitted own remaining-model jobs; never duplicate a manual submission.
  candidates={}
  for path in (course/'submissions').glob('job-*.json'):
   r=read(path);j=r['job_id']
   if j not in state['jobs'] and r.get('model') in ('diver_4_1020','bge_0928') and r.get('phase') in ('model-smoke','model-valid') and r.get('code_commit')==commit and Path(r['run']).resolve()==run:candidates[j]=r
  existing=states(set(candidates))
  for j,r in candidates.items():
   if j in existing and (existing[j][0] not in TERMINAL or existing[j]==('COMPLETED','0:0')):state['jobs'][j]={'model':r['model'],'phase':r['phase'],'initial':False,'handled':False}
  def save():state['updated_unix']=time.time();write(statefile,state)
  def submit(phase,model=None):
   args=[str(course/'.venv/bin/python'),str(guard/'src/pipeline/retrieval25_guard_submit.py'),'--course',str(course),'--method-root',str(method),'--run',str(run),
    '--code-commit',commit,'--guard-commit',plan['guard_commit'],'--node',plan['node'],'--phase',phase]
   if model:args+=['--model',model]
   state['pending_submission']={'phase':phase,'model':model,'args':args,'started_unix':time.time()};save()
   clean={k:v for k,v in os.environ.items() if not k.startswith('SBATCH_')}
   # Review the exact dry-run generated by the same verified helper before submit.
   dry=subprocess.run(args,cwd=method,env=clean,capture_output=True,text=True,check=True,timeout=90)
   (operations/(str(time.time_ns())+'-dryrun.log')).write_text(dry.stdout+dry.stderr)
   result=subprocess.run(args+['--confirm-submit'],cwd=method,env=clean,capture_output=True,text=True,check=True,timeout=90)
   match=re.search(r'Submitted batch job (\d+)',result.stdout)
   if not match:raise RuntimeError('Unknown submission state; no automatic duplicate retry')
   job=match[1];owned_receipt(course,job,run,commit)
   state['jobs'][job]={'model':model or 'all','phase':phase,'initial':False,'handled':False};state['pending_submission']=None;state['credits']-=1;save()
   print('SUBMITTED',job,phase,model or 'all',flush=True);return job
  deadline=time.monotonic()+a.max_hours*3600
  while time.monotonic()<deadline:
   current=states(set(state['jobs']))
   for job,info in list(state['jobs'].items()):
    if info['handled'] or job not in current:continue
    status,exitcode=current[job];info['last_state']=status
    if status not in TERMINAL:continue
    info.update(handled=True,exit_code=exitcode,finished_unix=time.time())
    model=info['model'];phase=info['phase'];folder=run/'models'/model
    resource=course/'resource_checks'/('job-'+job+'.json');guard_result=read(resource) if resource.exists() else {}
    if info['initial'] or guard_result.get('status')=='passed before model load':state['credits']+=1
    if exitcode=='75:0':
     if phase=='all':state['final_job']=None
     state['resource_rejections'].append({'job':job,'model':model,'reason':guard_result});print('RESOURCE_REJECTED_WITHOUT_MODEL_LOAD',job,flush=True);continue
    if status!='COMPLETED' or exitcode!='0:0':
     if model in state['models']:state['models'][model]['blocked']={'job':job,'state':status,'exit_code':exitcode}
     else:state['final_failure']={'job':job,'state':status,'exit_code':exitcode}
     print('RETAINED_FAILURE',job,status,exitcode,flush=True);continue
    try:
     if phase=='model-smoke':
      if guard_result.get('status')!='passed before model load':raise ValueError('Missing actual clean-allocation check')
      cfg=read(method/'configs/retrieval25.json');fp={'model':cfg['models'][model],'asset_receipt_sha256':sha(course/'models'/model/'asset_receipt.json'),
       'encoding_spec':cfg['encoding_spec'],'document_batch':cfg['document_batch']}
      expected_fp=hashlib.sha256(json.dumps(fp,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
      validate_smoke(folder,read(course/'models'/model/'config.json'),source,expected_fp);state['models'][model]['smoke']=job
     elif phase=='model-valid':validate_valid(folder,commit,source);state['models'][model]['valid']=job
     elif phase=='all':
      validate_complete(run);make_report(run,state);state['status']='complete; actual25/550 independently audited';save();print('COMPLETE_REPORT',str(run/'FINAL_REPORT.md'),flush=True);return
    except Exception as e:
     if model in state['models']:state['models'][model]['blocked']={'job':job,'evidence_error':str(e)}
     else:state['final_failure']={'job':job,'evidence_error':str(e)}
   active=[i for i in state['jobs'].values() if not i['handled']]
   waiting=any(not v['valid'] and not v['blocked'] for v in state['models'].values()) or (all(v['valid'] for v in state['models'].values()) and not state['final_job'])
   # A bounded allocation check can resume after an external allocation is released.
   # A rejected GPU never loads a model and never grants a fictitious resource credit.
   if not active and waiting and state['credits']<=0 and state['resource_probe_count']<3 and time.time()-state['last_resource_probe_unix']>=900:
    state['credits']=1;state['resource_probe_count']+=1;state['last_resource_probe_unix']=time.time();print('BOUNDED_ALLOCATION_CHECK',state['resource_probe_count'],flush=True)
   for m in ('diver_4_1020','bge_0928'):
    v=state['models'][m]
    if v['blocked'] or v['valid'] or any(i['model']==m for i in active):continue
    if state['credits']<=0:break
    phase='model-valid' if v['smoke'] else 'model-smoke';submit(phase,m)
    active=[i for i in state['jobs'].values() if not i['handled']]
   if all(v['valid'] for v in state['models'].values()) and not state['final_job'] and state['credits']>0:
    state['final_job']=submit('all');save()
   if state.get('final_failure'):state['status']='incomplete; final stage failure retained';save();raise RuntimeError(str(state['final_failure']))
   if not active and any(v['blocked'] for v in state['models'].values()):state['status']='incomplete; model failure retained, no Dev';save();return
   state['status']='waiting own resources or running fixed stages';save();time.sleep(a.poll_seconds)
  state['status']='incomplete; controller deadline reached, preserve all jobs and artifacts';save()
 finally:
  if lock.exists() and read(lock).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':main()
