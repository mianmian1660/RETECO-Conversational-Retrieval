"""Explicit own-course Slurm submission with reviewable dry run and durable receipt."""
import argparse,json,os,re,subprocess,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.retrieval25 import read,dump,digest,source_hash

def main():
 p=argparse.ArgumentParser();p.add_argument('--course',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--code-commit',required=True)
 p.add_argument('--phase',choices=['model-smoke','model-valid','freeze','model-dev','summarize','all'],required=True)
 p.add_argument('--model',default='');p.add_argument('--afterok',nargs='*',default=[]);p.add_argument('--confirm-submit',action='store_true')
 p.add_argument('--node',help='Optional allocated A100 node, to preserve the hardware cohort verified by the first smoke')
 a=p.parse_args();package=Path(__file__).resolve().parents[2];course=a.course.resolve();run=a.run.resolve()
 if Path.cwd().resolve()!=package:raise ValueError('Run from the checked-out repository root')
 if not run.is_relative_to(course) or not re.fullmatch('[0-9a-f]{40}',a.code_commit):raise ValueError('Invalid private course path or code commit')
 if a.phase.startswith('model-') and not a.model:raise ValueError('Model is required')
 if any(not re.fullmatch(r'\d+',x) for x in a.afterok):raise ValueError('Only exact numeric own-job dependencies accepted')
 if a.node and not re.fullmatch(r'[A-Za-z0-9_-]+',a.node):raise ValueError('Invalid exact node name')
 for path in (course,package,run):
  if any(c in str(path) for c in ',\n'):raise ValueError('Unsupported path in Slurm environment export')
 python=course/'.venv/bin/python'
 if not python.exists():raise ValueError('Private course environment is not prepared')
 subprocess.run([str(python),'src/pipeline/retrieval25_release.py'],check=True)
 logs=course/'logs';logs.mkdir(exist_ok=True)
 export='ALL,'+','.join(k+'='+v for k,v in {'RETRIEVAL25_COURSE':str(course),'RETRIEVAL25_CODE_ROOT':str(package),
  'RETRIEVAL25_RUN':str(run),'RETRIEVAL25_CODE_COMMIT':a.code_commit,'RETRIEVAL25_PHASE':a.phase,'RETRIEVAL25_MODEL':a.model}.items())
 command=['sbatch','--partition=dga100','--cpus-per-task=8','--mem=64G','--time='+('00:30:00' if a.phase=='model-smoke' else '24:00:00'),
  '--job-name=nlp25-'+a.phase+'-'+(a.model or 'all'),'--chdir='+str(package),
  '--output='+str(logs/'nlp25-%j.out'),'--error='+str(logs/'nlp25-%j.err'),'--export='+export]
 if a.phase in ('model-smoke','model-valid','model-dev','all'):command.append('--gres=gpu:a100:1')
 if a.node:command.append('--nodelist='+a.node)
 if a.afterok:command.append('--dependency=afterok:'+':'.join(a.afterok))
 command.append(str(package/'scripts/retrieval25_job.sh'))
 print(json.dumps({'command':command,'mode':'submit' if a.confirm_submit else 'dry-run'},indent=2),flush=True)
 if not a.confirm_submit:return
 result=subprocess.run(command,capture_output=True,text=True,check=True);match=re.fullmatch(r'Submitted batch job (\d+)\s*',result.stdout)
 if not match:raise RuntimeError('Unknown submission state; inspect actual queue before any retry: '+result.stdout+result.stderr)
 job=match[1];dump(course/'submissions'/('job-'+job+'.json'),{'job_id':job,'course':str(course),'run':str(run),'code_commit':a.code_commit,
  'source_sha256':source_hash(package),'phase':a.phase,'model':a.model,'command':command,'receipt':result.stdout,'time_unix':time.time()})
 print(result.stdout,end='')

if __name__=='__main__':main()
