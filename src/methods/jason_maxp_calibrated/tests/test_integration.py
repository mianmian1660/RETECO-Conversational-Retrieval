"""Synthetic tests prove control/data flow; never label these retrieval benchmark results."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reteco_agg.core import read,dump,digest,atomic_array,scores_for,rank
from reteco_agg.index import build_index,verify_index
from reteco_agg.search import compute_features
from reteco_agg.evaluate import evaluate,select_method

class FakeTokenizer:
    def encode(self,text,add_special_tokens=True,**kw):return [3+ord(x)%50 for x in text] or [3]
    def num_special_tokens_to_add(self,_):return 2
    def build_inputs_with_special_tokens(self,ids):return [1]+ids+[2]
    def __call__(self,text,truncation=False,max_length=None):
        ids=self.encode(text,add_special_tokens=False)
        if truncation:ids=ids[:max_length-2]
        return {'input_ids':self.build_inputs_with_special_tokens(ids)}

class FakeEncoder:
    tokenizer=FakeTokenizer()
    def encode(self,sequences):
        a=np.array([[1+sum(s)%7,1+len(s)%5,1+sum(s)%11] for s in sequences],dtype=np.float32)
        return a/np.linalg.norm(a,axis=1,keepdims=True)

class IntegrationTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def config(self):
        c=read(Path(__file__).resolve().parents[1]/'configs/experiment.json');c.update(chunk_tokens=16,chunk_overlap=4,document_batch=2,documents_per_shard=3,bootstrap_repeats=50);return c
    def make_index(self):
        path=self.root/'corpus.jsonl';path.write_text(''.join(json.dumps({'doc_id':str(i),'content':('abcde '*i) or 'x'})+'\n' for i in range(1,13)))
        build_index(FakeEncoder(),self.config(),path,self.root/'index','fixture-code')
        return path
    def test_index_coverage_hash_and_safe_resume(self):
        p=self.make_index();before=digest(self.root/'index/vectors.npy')
        build_index(FakeEncoder(),self.config(),p,self.root/'index','fixture-code')
        self.assertEqual(before,digest(self.root/'index/vectors.npy'));self.assertEqual(verify_index(self.root/'index')['documents'],12)
    def test_interrupted_index_reassembles_without_reencoding(self):
        p=self.make_index();before=digest(self.root/'index/vectors.npy');(self.root/'index/complete.json').unlink()
        class NoEncode(FakeEncoder):
            def encode(self,*args):raise AssertionError('Should resume shards')
        build_index(NoEncode(),self.config(),p,self.root/'index','fixture-code')
        self.assertEqual(before,digest(self.root/'index/vectors.npy'))
    def test_shard_corruption_is_rejected(self):
        p=self.make_index();(self.root/'index/vectors.npy').write_bytes(b'broken')
        with self.assertRaises(ValueError):build_index(FakeEncoder(),self.config(),p,self.root/'index','fixture-code')
    def test_all_features_match_independent_full_matrix(self):
        self.make_index();idx=self.root/'index';vector=np.array([1,2,3],dtype=np.float32);vector/=np.linalg.norm(vector)
        vectors=np.load(idx/'vectors.npy').astype(np.float32);parents=np.load(idx/'parents.npy');orders=np.load(idx/'orders.npy')
        all_scores=vectors@vector
        expected=[]
        for p in range(12):
            scores=all_scores[parents==p];ordered=sorted(scores,reverse=True)
            expected.append([scores[0],ordered[0],ordered[min(1,len(scores)-1)],
                *[t*(np.log(np.exp(scores.astype(np.float64)/t).sum())-np.log(len(scores))) for t in [.05,.1]],np.log2(len(scores))])
        for size in [1,3,16,1000]:np.testing.assert_allclose(compute_features(idx,vector,size),expected,atol=2e-7)
    def test_independent_pytrec_eval_on_many_random_rankings(self):
        try:import pytrec_eval
        except ImportError:self.skipTest('pytrec_eval is not installed; required for target full run')
        from reteco_agg.core import metric
        rng=np.random.default_rng(5);ids=[str(i) for i in range(150)]
        gold={str(i):1 for i in rng.choice(150,30,replace=False)}
        for _ in range(30):
            pairs=rank(rng.normal(size=150),ids)
            actual=metric(pairs,gold)
            expected=pytrec_eval.RelevanceEvaluator({'q':gold},{'ndcg_cut.10','recall.100','recip_rank'}).evaluate({'q':{d:100-i for i,(d,_) in enumerate(pairs)}})['q']
            self.assertAlmostEqual(actual['ndcg_cut_10'],expected['ndcg_cut_10']);self.assertAlmostEqual(actual['recall_100'],expected['recall_100']);self.assertAlmostEqual(actual['mrr_100'],expected['recip_rank'])
    def test_full_evaluation_export_selection_and_missing_output(self):
        self.make_index();c=self.config();rows={};methods=c['methods'];vector=np.array([1,0,0],dtype=np.float32)
        features=compute_features(self.root/'index',vector,3)
        for domain in ['a','b']:
            data=self.root/'data'/domain;data.mkdir(parents=True);idx=self.root/'indexes'/domain;idx.mkdir(parents=True)
            dump(idx/'documents.json',read(self.root/'index/documents.json'))
            benchmark=[{'id':'c','turns':[{'turn_id':1,'query':'q','conversation_history':''}]}];dump(data/'benchmark_train.json',benchmark)
            (data/'qrels_train.txt').write_text('c_turn_1 0 1 1\n')
            rows[domain]=[{'topic':'c_turn_1','conversation':'c','domain':domain,'depth':0,'query':'q','history':''}]
            folder=self.root/'features'/domain/'valid';folder.mkdir(parents=True);atomic_array(folder/'q.npz',features=features)
            dump(folder/'complete.json',{'queries':{'c_turn_1':{'path':'q.npz','sha256':digest(folder/'q.npz')}}})
        result=evaluate(c,rows,self.root/'data',self.root/'indexes',self.root/'features',self.root/'reports','valid',methods,official=False)
        self.assertEqual(result['results']['maxp']['queries'],2)
        self.assertEqual(len(select_method(c,result)['families']),5)
        self.assertTrue((self.root/'reports/runs/a/maxp.trec').exists())
        (self.root/'features/a/valid/q.npz').unlink()
        with self.assertRaises(FileNotFoundError):evaluate(c,rows,self.root/'data',self.root/'indexes',self.root/'features',self.root/'reports2','valid',methods,official=False)

if __name__=='__main__':unittest.main()
