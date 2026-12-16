"""Operational allocation guard; does not modify frozen retrieval code or other processes."""
import argparse,csv,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path

MIN_FREE_GIB={'diver_06':4,'diver_17':8,'diver_4':12,'diver_4_1020':12,'bge_0928':24}

def check_idle_gpu(gpu,process_count,model):
    if model not in MIN_FREE_GIB:raise ValueError('Unknown pinned retriever')
    if process_count:raise RuntimeError('Allocated GPU already has compute processes; do not load model or alter those processes')
    if gpu['free_mib']*1024**2<MIN_FREE_GIB[model]*1024**3:
        raise RuntimeError('Allocated GPU has insufficient free memory before model load')

def query(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,stderr=subprocess.STDOUT).strip()

def inspect_allocated_gpu(model):
    # NVML must expose exactly the one allocated card. Do not guess physical IDs.
    raw=query('--query-gpu=uuid,name,driver_version,memory.total,memory.free','--format=csv,noheader,nounits')
    rows=list(csv.reader(raw.splitlines(),skipinitialspace=True))
    if len(rows)!=1:raise RuntimeError('Ambiguous physical GPU visibility; do not probe or select an unallocated GPU')
    uuid,name,driver,total,free=rows[0]
    gpu={'uuid':uuid,'name':name,'driver':driver,'total_mib':int(total),'free_mib':int(free)}
    # This reads GPU occupancy only, never process commands, users, files, or other job IDs.
    raw=query('--id='+uuid,'--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits')
    processes=[line.strip() for line in raw.splitlines() if line.strip()]
    if any(line!=uuid for line in processes):raise RuntimeError('Unexpected compute-process GPU mapping')
    check_idle_gpu(gpu,len(processes),model)
    return gpu

def main():
    p=argparse.ArgumentParser();p.add_argument('--course',required=True,type=Path);p.add_argument('--run',required=True,type=Path)
    p.add_argument('--model',required=True,choices=MIN_FREE_GIB);p.add_argument('--method-root',required=True,type=Path)
    a=p.parse_args();course=a.course.resolve();run=a.run.resolve();method=a.method_root.resolve()
    if not os.getenv('SLURM_JOB_ID') or not run.is_relative_to(course) or not method.is_relative_to(course):raise ValueError('Expected own course Slurm allocation')
    record={'time_unix':time.time(),'slurm_job':os.environ['SLURM_JOB_ID'],'node':os.getenv('SLURMD_NODENAME'),
        'host_platform':platform.platform(),'host_cpu_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),None),
        'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),'slurm_job_gpus':os.getenv('SLURM_JOB_GPUS'),
        'model':a.model,'minimum_free_gib':MIN_FREE_GIB[a.model],'guard_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output=course/'resource_checks'/('job-'+os.environ['SLURM_JOB_ID']+'.json');output.parent.mkdir(exist_ok=True)
    try:
        record['gpu_before_torch']=inspect_allocated_gpu(a.model)
        # Only after confirming no compute process do we initialize our CUDA context.
        import torch
        if torch.cuda.device_count()!=1:raise RuntimeError('Expected one Slurm-visible GPU')
        expected=json.loads((run/'hardware/signature.json').read_text())['spec']['gpu']
        actual={'name':torch.cuda.get_device_name(0),'bytes':torch.cuda.get_device_properties(0).total_memory,
                'driver':record['gpu_before_torch']['driver']}
        if actual!=expected:raise RuntimeError('Allocated GPU differs from the frozen hardware cohort: '+json.dumps(actual))
        free,total=torch.cuda.mem_get_info();record.update(actual_hardware=actual,cuda_free_bytes=free,cuda_total_bytes=total)
        if free<MIN_FREE_GIB[a.model]*1024**3:raise RuntimeError('CUDA free memory insufficient after context initialization')
        record['status']='passed before model load';output.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record,indent=2),flush=True)
    except Exception as error:
        record.update(status='allocation rejected before model load',error_type=type(error).__name__,error=str(error))
        output.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True);raise SystemExit(75)

if __name__=='__main__':main()
