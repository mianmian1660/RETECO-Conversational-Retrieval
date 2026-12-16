import csv,importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
SCRIPT=Path(__file__).resolve().parents[1]/'src/pipeline/retrieval25_queue_driver.py'
spec=importlib.util.spec_from_file_location('queue_driver',SCRIPT);q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)

class QueueEvidenceTests(unittest.TestCase):
 def put(self,p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
 def test_completed_job_without_actual_smoke_artifacts_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileNotFoundError):q.validate_smoke(Path(d),{'hidden_size':2560},'source')
 def test_smoke_checks_actual_source_dimension_fingerprint_and_numeric_evidence(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);v={'status':'passed','source_sha256':'s','real_train_docs':20,'long_docs':4,'embedding_dim':2560,'batch_single_min_cosine':.9999,'pooling_max_abs_error':0.,'model_fingerprint':'f'}
   self.put(root/'smoke/passed.json',v);self.put(root/'smoke/numeric.json',{'max_abs_errors':{'first':1e-7}})
   q.validate_smoke(root,{'hidden_size':2560},'s','f')
   with self.assertRaisesRegex(ValueError,'fingerprint'):q.validate_smoke(root,{'hidden_size':2560},'s','wrong')
   with self.assertRaisesRegex(ValueError,'provenance|Incomplete'):q.validate_smoke(root,{'hidden_size':2560},'wrong','f')
   self.put(root/'smoke/numeric.json',{'max_abs_errors':{'maxp':1e-3}})
   with self.assertRaisesRegex(ValueError,'numerical'):q.validate_smoke(root,{'hidden_size':2560},'s','f')
 def test_completed_validation_hash_tampering_blocks_dev(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.put(root/'prior.json',{'prior':'p'})
   self.put(root/'evaluation/valid/summary.json',{'status':'passed','results':{str(i):{} for i in range(5)},'independent_pytrec_verified':True,'per_query_recall_invariants':True})
   self.put(root/'VALID_COMPLETE.json',{'code_commit':'c','source_sha256':'s','prior_sha256':q.sha(root/'prior.json'),'summary_sha256':q.sha(root/'evaluation/valid/summary.json')})
   q.validate_valid(root,'c','s');self.put(root/'prior.json',{'prior':'changed'})
   with self.assertRaisesRegex(ValueError,'changed'):q.validate_valid(root,'c','s')
 def test_completion_requires_all25_all550_and_full_trec_denominator(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);v={'status':'complete','conditions':25,'cross_domain_results':50,'domain_conditions':550,'all_independent_audits_passed':True,'valid_trec_lines':1070000,'dev_trec_lines':2145000}
   self.put(root/'COMPLETE.json',v);q.validate_complete(root)
   v['domain_conditions']=549;self.put(root/'COMPLETE.json',v)
   with self.assertRaises(ValueError):q.validate_complete(root)
 def test_job_receipt_must_belong_to_this_fixed_course_run(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.put(root/'submissions/job-1.json',{'job_id':'1','run':str(root/'run'),'code_commit':'c'})
   q.owned_receipt(root,'1',root/'run','c')
   with self.assertRaises(ValueError):q.owned_receipt(root,'1',root/'different','c')

 def test_synthetic_resource_release_smoke_valid_then_all_without_real_slurm(self):
  with tempfile.TemporaryDirectory() as d:
   course=Path(d);run=course/'run';method=course/'source';guard=course/'guard';ops=course/'operations';ops.mkdir()
   commit='a'*40;source='s'*64;guard_commit='b'*40;driver_commit='c'*40
   cfg={'models':{m:{'repo':m,'revision':'d'*40} for m in q.MODELS},'encoding_spec':{'synthetic':True},'document_batch':4}
   self.put(method/'configs/retrieval25.json',cfg);self.put(run/'code.json',{'git_commit':commit,'source_sha256':source,'package':str(method)})
   job_states={};submitted=[];next_job=[100]
   def valid(model):
    folder=run/'models'/model;self.put(folder/'prior.json',{'synthetic':True})
    self.put(folder/'evaluation/valid/summary.json',{'status':'passed','results':{str(i):{} for i in range(5)},'independent_pytrec_verified':True,'per_query_recall_invariants':True})
    self.put(folder/'VALID_COMPLETE.json',{'code_commit':commit,'source_sha256':source,'prior_sha256':q.sha(folder/'prior.json'),'summary_sha256':q.sha(folder/'evaluation/valid/summary.json')})
   initial={m:str(i) for i,m in enumerate(q.MODELS[:3],1)}
   for m,j in initial.items():
    self.put(course/f'submissions/job-{j}.json',{'job_id':j,'model':m,'phase':'model-valid','run':str(run),'code_commit':commit});valid(m);job_states[j]=('COMPLETED','0:0')
   for m in q.MODELS:
    self.put(course/'models'/m/'config.json',{'hidden_size':2560});self.put(course/'models'/m/'asset_receipt.json',{'synthetic':m})
   plan={'course':str(course),'run':str(run),'method_root':str(method),'guard_root':str(guard),'method_commit':commit,'guard_commit':guard_commit,'node':'synthetic','initial_valid_jobs':initial}
   self.put(ops/'plan.json',plan)
   def fake_run(args,**kwargs):
    if '--confirm-submit' not in args:return subprocess.CompletedProcess(args,0,'synthetic dry-run','')
    phase=args[args.index('--phase')+1];model=args[args.index('--model')+1] if '--model' in args else 'all';job=str(next_job[0]);next_job[0]+=1
    submitted.append((phase,model));self.put(course/f'submissions/job-{job}.json',{'job_id':job,'phase':phase,'model':model,'run':str(run),'code_commit':commit})
    self.put(course/f'resource_checks/job-{job}.json',{'status':'passed before model load'});job_states[job]=('COMPLETED','0:0')
    if phase=='model-smoke':
     fp={'model':cfg['models'][model],'asset_receipt_sha256':q.sha(course/'models'/model/'asset_receipt.json'),'encoding_spec':cfg['encoding_spec'],'document_batch':4}
     fingerprint=q.hashlib.sha256(json.dumps(fp,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
     self.put(run/'models'/model/'smoke/passed.json',{'status':'passed','source_sha256':source,'real_train_docs':20,'long_docs':4,'embedding_dim':2560,'batch_single_min_cosine':1.,'pooling_max_abs_error':0.,'model_fingerprint':fingerprint})
     self.put(run/'models'/model/'smoke/numeric.json',{'max_abs_errors':{'first':0.}})
    elif phase=='model-valid':
     self.assertTrue((run/'models'/model/'smoke/passed.json').exists());valid(model)
    elif phase=='all':
     self.assertTrue(all((run/'models'/m/'VALID_COMPLETE.json').exists() for m in q.MODELS))
     self.put(run/'COMPLETE.json',{'status':'complete','conditions':25,'cross_domain_results':50,'domain_conditions':550,'all_independent_audits_passed':True,'valid_trec_lines':1070000,'dev_trec_lines':2145000})
     rows=[{'model':m,'method':str(i),'valid_ndcg_cut_10':.1,'dev_ndcg_cut_10':.2,'dev_recall_100':.3,'dev_mrr_100':.4,'dev_delta_vs_maxp_ndcg_cut_10':0.} for m in q.MODELS for i in range(5)]
     with (run/'RESULTS.csv').open('w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return subprocess.CompletedProcess(args,0,'Submitted batch job '+job+'\n','')
   argv=['driver','--plan',str(ops/'plan.json'),'--driver-commit',driver_commit,'--watch']
   with patch.object(sys,'argv',argv),patch.object(q,'states',side_effect=lambda jobs:{j:job_states[j] for j in jobs if j in job_states}),patch.object(q.subprocess,'run',side_effect=fake_run),patch.object(q.time,'sleep',return_value=None):q.main()
   self.assertEqual(submitted,[('model-smoke','diver_4_1020'),('model-smoke','bge_0928'),('model-valid','diver_4_1020'),('model-valid','bge_0928'),('all','all')])
   self.assertTrue((run/'FINAL_REPORT.md').exists());self.assertFalse((ops/'QUEUE_DRIVER.lock').exists())

if __name__=='__main__':unittest.main()
