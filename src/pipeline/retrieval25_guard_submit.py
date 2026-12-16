"""Submit a guarded allocation while keeping the original method commit untouched."""
import argparse,hashlib,json,os,re,subprocess,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--course',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
 p.add_argument('--method-root',type=Path,required=True);p.add_argument('--code-commit',required=True);p.add_argument('--guard-commit',required=True)
 p.add_argument('--phase',choices=['model-smoke','model-valid','model-dev','all'],required=True)
 p.add_argument('--model',choices=['diver_06','diver_17','diver_4','diver_4_1020','bge_0928'])
 p.add_argument('--node',required=True);p.add_argument('--afterok',nargs='*',default=[]);p.add_argument('--confirm-submit',action='store_true')
 a=p.parse_args();course=a.course.resolve();method=a.method_root.resolve();run=a.run.resolve();guard=Path(__file__).resolve().parents[2]
 if a.phase!='all' and not a.model:raise ValueError('An explicit model is required')
 if a.phase=='all' and a.model:raise ValueError('All always runs all five models; omit --model')
 if Path.cwd().resolve()!=method:raise ValueError('Run from the frozen retrieval method directory')
 if not all(x.is_relative_to(course) for x in (method,run,guard)):raise ValueError('Only own course paths accepted')
 if not all(re.fullmatch('[0-9a-f]{40}',x) for x in (a.code_commit,a.guard_commit)):raise ValueError('Immutable method/operational commits required')
 if not re.fullmatch('[A-Za-z0-9_-]+',a.node) or any(not x.isdecimal() for x in a.afterok):raise ValueError('Invalid exact node/job ID')
 manifest=json.loads((guard/'retrieval25_resource_guard_manifest.json').read_text())
 for name,wanted in manifest['files'].items():
  if hashlib.sha256((guard/name).read_bytes()).hexdigest()!=wanted:raise ValueError('Operational guard artifact mismatch '+name)
 python=course/'.venv/bin/python';subprocess.run([str(python),str(method/'src/pipeline/retrieval25_release.py')],check=True)
 code=json.loads((run/'code.json').read_text())
 if code['git_commit']!=a.code_commit or Path(code['package']).resolve()!=method:raise ValueError('Frozen method provenance mismatch')
 fields={'RETRIEVAL25_COURSE':str(course),'RETRIEVAL25_CODE_ROOT':str(method),'RETRIEVAL25_GUARD_ROOT':str(guard),
  'RETRIEVAL25_RUN':str(run),'RETRIEVAL25_CODE_COMMIT':a.code_commit,'RETRIEVAL25_PHASE':a.phase,'RETRIEVAL25_MODEL':a.model or '',
  'RETRIEVAL25_GUARD_BUDGET_MODEL':a.model or 'bge_0928'}
 if any(any(c in v for c in ',\n') for v in fields.values()):raise ValueError('Unsupported export path')
 logs=course/'logs';logs.mkdir(exist_ok=True)
 command=['sbatch','--partition=dga100','--gres=gpu:a100:1','--cpus-per-task=8','--mem=64G',
  '--time='+('00:30:00' if a.phase=='model-smoke' else '24:00:00'),'--nodelist='+a.node,
  '--job-name=nlp25-guard-'+a.phase+'-'+(a.model or 'all'),'--chdir='+str(method),
  '--output='+str(logs/'nlp25-%j.out'),'--error='+str(logs/'nlp25-%j.err'),
  '--export=ALL,'+','.join(k+'='+v for k,v in fields.items())]
 if a.afterok:command.append('--dependency=afterok:'+':'.join(a.afterok))
 command.append(str(guard/'scripts/retrieval25_guard_job.sh'))
 print(json.dumps({'command':command,'mode':'submit' if a.confirm_submit else 'dry-run','frozen_method_commit':a.code_commit,'operational_guard_commit':a.guard_commit},indent=2),flush=True)
 if not a.confirm_submit:return
 result=subprocess.run(command,capture_output=True,text=True,check=True);match=re.fullmatch(r'Submitted batch job (\d+)\s*',result.stdout)
 if not match:raise RuntimeError('Unknown submission state; inspect queue before retry '+result.stdout+result.stderr)
 job=match[1];value={'job_id':job,'phase':a.phase,'model':a.model or 'all','course':str(course),'run':str(run),
  'code_commit':a.code_commit,'operational_guard_commit':a.guard_commit,'operational_manifest_sha256':hashlib.sha256((guard/'retrieval25_resource_guard_manifest.json').read_bytes()).hexdigest(),
  'command':command,'receipt':result.stdout,'time_unix':time.time()}
 (course/'submissions'/('job-'+job+'.json')).write_text(json.dumps(value,indent=2)+'\n');print(result.stdout,end='')

if __name__=='__main__':main()
