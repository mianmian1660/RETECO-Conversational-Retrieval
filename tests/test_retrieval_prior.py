import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(SRC))
from policy import retrieval_prior as p

FP='a'*64
def roster():
 return {name:[{'domain':'biology','topic':c+'_turn_1','conversation':c}] for name,c in [('fit','f'),('valid','v'),('dev','d')]}
def rows(split,n):
 c={'fit':'f','valid':'v','dev':'d'}[split]
 return [{'domain':'biology','topic':c+'_turn_1','doc_id':str(i),'rank':i+1,'doc_tokens':128,'tie_key':i} for i in range(n)]
def jsonl(path,values):path.write_text(''.join(json.dumps(x)+'\n' for x in values),encoding='utf-8')
def manifest(path,candidates,split,source,labels=None,prior=None):
 m={'schema':'retrieval-prior-input-v1','split':split,'source':source,'model_fingerprint':FP,
  'model':{'repo':'fixture','revision':'0'*40},'length_definition':p.LENGTH,
  'candidate_sha256':p.sha(candidates),'partitions':roster(),
  'domain_groups':{d:int(d not in p.LONG_GROUP) for d in p.DOMAINS}}
 if labels:m['labels_sha256']=p.sha(labels)
 if prior:m['prior_sha256']=p.sha(prior)
 p.write(path,m);return m

class PriorTests(unittest.TestCase):
 def test_length_boundaries_and_unknown(self):
  for length,bucket in [(0,0),(128,0),(129,1),(256,1),(257,2),(512,2),(513,3)]:
   self.assertEqual(p.group('biology',length),'0-'+str(bucket))
  self.assertEqual(p.group('law',129),'1-1')
  for length in (None,-1,True,1.5):
   with self.assertRaises(ValueError):p.group('biology',length)
  with self.assertRaises(ValueError):p.group('unknown',1)

 def fixture(self,root):
  candidates=root/'fit.jsonl';labels=root/'labels.jsonl';m=root/'fit-meta.json';prior=root/'prior.json'
  jsonl(candidates,rows('fit',30));jsonl(labels,[{'domain':'biology','topic':'f_turn_1','doc_id':'0','rel':1}])
  manifest(m,candidates,'fit','first',labels=labels)
  result=p.fit(candidates,labels,m,prior)
  return candidates,labels,m,prior,result

 def test_fit_counts_smoothing_and_no_overwrite(self):
  with tempfile.TemporaryDirectory() as tmp:
   c,l,m,f,r=self.fixture(Path(tmp));self.assertEqual(r['fit_pairs'],30)
   self.assertEqual(r['cells']['0-0'],{'P':1,'U':29,'total':30,'O':2/30,'empty':False})
   self.assertEqual(r['cells']['1-3']['O'],1)
   with self.assertRaises(ValueError):p.fit(c,l,m,f)

 def test_duplicate_missing_rank_length_and_fingerprint(self):
  allowed={('biology','f_turn_1')}
  for change in ('duplicate','rank','length','outside'):
   v=rows('fit',30)
   if change=='duplicate':v[1]['doc_id']=v[0]['doc_id']
   if change=='rank':v[2]['rank']=1
   if change=='length':del v[2]['doc_tokens']
   if change=='outside':v[2]['topic']='v_turn_1'
   with self.assertRaises(ValueError):p.validate_candidates(v,allowed,30)
  with tempfile.TemporaryDirectory() as tmp:
   *_,prior,r=self.fixture(Path(tmp))
   with self.assertRaises(ValueError):p.apply_rows(r,rows('valid',100),'maxp','b'*64)

 def test_partition_contamination_and_conversation_leakage(self):
  m={'partitions':roster()}
  m['partitions']['fit'].append(m['partitions']['valid'][0])
  with self.assertRaises(ValueError):p.roster(m,'fit')
  m={'partitions':roster()};m['partitions']['valid'][0]={'domain':'biology','topic':'f_turn_2','conversation':'f'}
  with self.assertRaises(ValueError):p.roster(m,'fit')

 def test_fit_rejects_nonfit_labels(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);c,l,m,f,r=self.fixture(root);f.unlink()
   jsonl(l,[{'domain':'biology','topic':'v_turn_1','doc_id':'0','rel':1}])
   manifest(m,c,'fit','first',labels=l)
   with self.assertRaisesRegex(ValueError,'outside fit'):p.fit(c,l,m,f)

 def test_equal_priors_preserve_order_and_tail_set(self):
  with tempfile.TemporaryDirectory() as tmp:
   *_,prior,r=self.fixture(Path(tmp));v=rows('valid',100)
   result=p.apply_rows(r,v,'maxp',FP)
   self.assertEqual([x['doc_id'] for x in result],[x['doc_id'] for x in v])
   self.assertEqual([x['doc_id'] for x in result[30:]],[x['doc_id'] for x in v[30:]])

 def test_calibrated_input_ranks_drive_prior_and_exact_ties(self):
  with tempfile.TemporaryDirectory() as tmp:
   *_,prior,r=self.fixture(Path(tmp));v=rows('valid',100)
   # odds rank1=1/15, rank2=4/15 -> exactly equal float fusion scores.
   r['cells']['0-1']={'P':3,'U':14,'total':17,'O':4/15,'empty':False};v[1]['doc_tokens']=256
   v[0]['tie_key']=20;v[1]['tie_key']=10
   result=p.apply_rows(r,v,'calibrated',FP)
   self.assertEqual(result[0]['doc_id'],'1')
   self.assertEqual(result[0]['input_rank'],2)
   # Reorder a calibrated source; original source ranks must not leak into application.
   v[0]['doc_id'],v[1]['doc_id']=v[1]['doc_id'],v[0]['doc_id']
   result2=p.apply_rows(r,v,'calibrated',FP)
   self.assertEqual(result2[0]['doc_id'],'0')

 def test_tie_keys_scoped_per_domain(self):
  v=rows('valid',100);second=[dict(r,domain='law') for r in v]
  p.validate_candidates(v+second,{('biology','v_turn_1'),('law','v_turn_1')},100,True)
  v[1]['tie_key']=v[0]['tie_key']
  with self.assertRaises(ValueError):p.validate_candidates(v,{('biology','v_turn_1')},100,True)

 def test_isolated_cli_fit_apply_both_sources_without_site_packages(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);c,l,m,_,_=self.fixture(root);script=root/'retrieval_prior.py';shutil.copy2(p.__file__,script)
   prior=root/'isolated-prior.json'
   fit=subprocess.run([sys.executable,'-I','-S',str(script),'fit','--candidates',str(c),'--labels',str(l),'--manifest',str(m),'--output',str(prior)],capture_output=True,text=True)
   self.assertEqual(fit.returncode,0,fit.stderr)
   for source in ('maxp','calibrated'):
    v=root/(source+'.jsonl');jsonl(v,rows('valid',100));meta=root/(source+'-meta.json')
    manifest(meta,v,'valid',source,prior=prior);out=root/(source+'-out')
    cp=subprocess.run([sys.executable,'-I','-S',str(script),'apply','--prior',str(prior),'--candidates',str(v),'--manifest',str(meta),'--output',str(out),'--source',source],capture_output=True,text=True)
    self.assertEqual(cp.returncode,0,cp.stderr)
    self.assertEqual(len((out/'biology.trec').read_text().splitlines()),100)
    self.assertEqual(p.load(out/'complete.json')['queries'],1)

if __name__=='__main__':unittest.main()
