from pathlib import Path
from types import SimpleNamespace
import sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common.retrieval25 import atomic_array,dump,read,digest,signature,metric,rank
from retrieval.retrieval25_index import build_index,verify_index
from retrieval.retrieval25_search import SearchIndex,search
from retrieval import retrieval25_search as engine
from retrieval.retrieval25_data import queries,split_rows,qrels
from pipeline import retrieval25 as pipeline

class Tokenizer:
 def encode(self,text,add_special_tokens=True,**kwargs):
  v=[ord(c)%13+1 for c in text]
  return v[:kwargs['max_length']] if kwargs.get('truncation') else v
 def num_special_tokens_to_add(self,_):return 0
 def build_inputs_with_special_tokens(self,ids):return ids
 def __call__(self,text,**kwargs):return {'input_ids':self.encode(text,**kwargs)}

class Encoder:
 def __init__(self):
  self.tokenizer=Tokenizer();self.receipt_sha='receipt';self.calls=0
  self.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None,empty_cache=lambda:None))
 def encode(self,sequences):
  self.calls+=1;out=[]
  for seq in sequences:
   arr=np.array([1.+sum(seq),1.+sum(x*x for x in seq),1.+len(seq)],dtype=np.float32);out.append(arr/np.linalg.norm(arr))
  return np.asarray(out,dtype=np.float32)
 def encode_query(self,row):return self.encode([self.tokenizer.encode(row['query'])])[0],{'input_tokens':len(row['query']),'query_truncated':False,'history_truncated':False}

def config():
 c=read(Path(__file__).resolve().parents[1]/'configs/retrieval25.json');c['model']=c['models']['diver_4'];c['model_fingerprint']='f'*64
 c.update(documents_per_shard=7,document_batch=4);return c

def corpus_fixture(root,n=110):
 file=root/'documents.jsonl'
 import json
 file.write_text(''.join(json.dumps({'doc_id':str(i),'content':('abcc'*(160 if i%9==0 else 3))+str(i)})+'\n' for i in range(n)),encoding='utf-8')
 return file

class RetrievalTests(unittest.TestCase):
 def test_exact_full_matrix_and_stable_corpus_ties(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);m=Encoder();out=root/'index';build_index(m,config(),corpus_fixture(root),out,'code')
   index=SearchIndex(out);q=m.encode([[2,5,7]])[0];scores=index.scores(q)
   spans=np.load(out/'spans.npy');docs=read(out/'documents.json');parents=np.load(out/'parents.npy')
   self.assertEqual(tuple(spans[0]),(0,512))
   self.assertEqual(tuple(spans[1]),(384,docs['token_lengths'][0]))
   self.assertEqual(spans[parents==0][-1,1],docs['token_lengths'][0])
   vectors=np.load(out/'vectors.npy').astype(np.float32);parents=np.load(out/'parents.npy');orders=np.load(out/'orders.npy')
   direct=vectors@q;expected=np.array([np.max(direct[parents==i]) for i in range(110)])
   np.testing.assert_allclose(scores['maxp'],expected,atol=2e-7)
   np.testing.assert_allclose(scores['first'],direct[orders==0],atol=2e-7)
   counts=np.bincount(parents);np.testing.assert_allclose(scores['calibrated'],scores['maxp'].astype(np.float64)+.005*np.log2(counts),rtol=0,atol=0)
   self.assertEqual(rank(np.array([.1,.1]),['z','a'])[0][0],'z')
   index.close()

 def test_calibration_rescues_101_before_truncation(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);ids=[str(i) for i in range(101)];scores=np.r_[np.linspace(.9,.801,100),np.repeat(.8,32)]
   vectors=np.column_stack([scores,np.sqrt(1-scores*scores)]).astype(np.float16)
   atomic_array(root/'unused.npz',test=np.array([1]))
   np.save(root/'vectors.npy',vectors);np.save(root/'parents.npy',np.r_[np.arange(100),np.repeat(100,32)])
   np.save(root/'orders.npy',np.r_[np.zeros(100,dtype=int),np.arange(32)])
   dump(root/'documents.json',{'ids':ids,'chunks_per_doc':[1]*100+[32],'token_lengths':[2]*101})
   ranked=SearchIndex(root).scores(np.array([1.,0],dtype=np.float32))
   self.assertNotIn('100',[d for d,_ in rank(ranked['maxp'],ids)])
   self.assertIn('100',[d for d,_ in rank(ranked['calibrated'],ids)])

 def test_index_mismatch_corruption_and_resume(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);m=Encoder();c=config();file=corpus_fixture(root,15);out=root/'index'
   build_index(m,c,file,out,'code');calls=m.calls
   (out/'complete.json').unlink();build_index(m,c,file,out,'code');self.assertEqual(m.calls,calls)
   other=dict(c,model={'repo':'other','revision':'a'*40})
   with self.assertRaises(ValueError):build_index(m,other,file,out,'code')
   with (out/'vectors.npy').open('ab') as f:f.write(b'corrupt')
   with self.assertRaises(ValueError):verify_index(out)

 def test_query_checkpoint_corruption_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);m=Encoder();c=config();build_index(m,c,corpus_fixture(root),root/'index','code')
   rows=[{'topic':'q','conversation':'c','domain':'biology','query':'hello','history':''}]
   original=SearchIndex
   class CPUIndex(original):
    def __init__(self,path,torch=None):super().__init__(path,None)
   with patch.object(engine,'SearchIndex',CPUIndex):
    search(m,c,rows,root/'index',root/'search','code','valid')
    path=root/'search/query-000000.json';value=read(path);value['rankings']['first'].reverse();dump(path,value)
    with self.assertRaisesRegex(ValueError,'corrupt'):search(m,c,rows,root/'index',root/'search','code','valid')

 def test_zero_positive_queries_and_nonbinary_positive_projection(self):
  with tempfile.TemporaryDirectory() as tmp:
   file=Path(tmp)/'qrels';file.write_text('q 0 absent 1\nr 0 present 2\n')
   gold,dropped=qrels(file,['present'],[{'topic':'q'},{'topic':'r'}]);self.assertEqual(gold,{'q':{},'r':{'present':1}})
   self.assertEqual(dropped,1);self.assertEqual(metric([('present',1)],{}),{'ndcg_cut_10':0.,'recall_100':0.,'mrr_100':0.})

 def test_conversation_split_is_deterministic_and_domain_local(self):
  rows=[{'conversation':str(i),'topic':str(i)+'_turn_'+str(j)} for i in range(20) for j in range(3)]
  a=split_rows(rows);b=split_rows(rows);self.assertEqual(a,b);self.assertEqual(len(a['valid']),12)
  self.assertFalse({q.split('_turn_')[0] for q in a['fit']}&{q.split('_turn_')[0] for q in a['valid']})

 def test_plan_has_all25_conditions_and_global_dev_gate(self):
  c=config();a=SimpleNamespace(assets='/assets',run='/new-run')
  p=pipeline.plan(c,a);self.assertEqual(len(p['conditions']),25);self.assertEqual(p['expected_domain_results'],550)
  with tempfile.TemporaryDirectory() as tmp,patch.object(pipeline,'context',return_value=(Path(tmp),'code')):
   with self.assertRaises(FileNotFoundError):pipeline.freeze(c,SimpleNamespace(code_commit='a'*40))

if __name__=='__main__':unittest.main()
