import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reteco_agg.core import (windows,finish_features,update_features,scores_for,rank,metric,query_ids,
    dump,read,signature,RunLock,write_run,cluster_interval)
from reteco_agg.search import reduce_block,compute_features
from reteco_agg.data import queries,split_rows,qrels,corpus
from reteco_agg.evaluate import select_method

class Tokenizer:
    def encode(self,text,**kw): return [ord(c) for c in text]
    def num_special_tokens_to_add(self,_): return 2
    def build_inputs_with_special_tokens(self,ids): return [1]+ids+[2]

class AggregationTests(unittest.TestCase):
    def test_window_boundaries(self):
        for n in [0,1,383,384,511,512,513,896,897,3000]:
            spans=list(windows(n,512,128));covered=set()
            for b,e in spans:
                self.assertLessEqual(e-b,512);covered.update(range(b,e))
            self.assertEqual(covered,set(range(n)))
        self.assertEqual(list(windows(513,512,128)),[(0,512),(384,513)])

    def test_invalid_windows(self):
        for args in [(2,0,0),(2,5,5),(2,5,-1),(-1,5,1)]:
            with self.assertRaises(ValueError): list(windows(*args))

    def test_reducer_matches_independent_scalar_across_block_sizes(self):
        rng=np.random.default_rng(11);counts=rng.integers(1,15,size=67)
        parents=np.repeat(np.arange(67),counts);orders=np.concatenate([np.arange(n) for n in counts])
        scores=rng.uniform(-1,1,size=len(parents)).astype(np.float32);scores[3:9]=.5
        for size in [1,2,7,31,2048]:
            first=np.full(67,np.nan,dtype=np.float32);best=np.full(67,-np.inf,dtype=np.float32);second=best.copy();seen=np.zeros(67,dtype=np.int64)
            for b in range(0,len(scores),size): reduce_block(first,best,second,seen,parents[b:b+size],orders[b:b+size],scores[b:b+size])
            actual=finish_features(first,best,second,seen)
            expected=[]
            for p in range(67):
                a=scores[parents==p];sorted_values=sorted(a,reverse=True)
                expected.append([a[0],sorted_values[0],sorted_values[min(1,len(a)-1)]])
            np.testing.assert_array_equal(actual,np.array(expected,dtype=np.float32))

    def test_negative_and_duplicate_best(self):
        f=np.full(2,np.nan,dtype=np.float32);b=np.full(2,-np.inf,dtype=np.float32);s=b.copy();n=np.zeros(2,dtype=int)
        reduce_block(f,b,s,n,np.array([0,0,1]),np.array([0,1,0]),np.array([-.2,-.2,-.5]))
        np.testing.assert_allclose(finish_features(f,b,s,n),[[-.2,-.2,-.2],[-.5,-.5,-.5]])

    def test_missing_first_is_error(self):
        with self.assertRaises(ValueError):finish_features(np.array([np.nan]),np.array([1]),np.array([1]),np.array([1]))

    def test_nan_score_rejected(self):
        with self.assertRaises(ValueError):reduce_block(np.zeros(1),np.zeros(1),np.zeros(1),np.zeros(1,dtype=int),np.array([0]),np.array([0]),np.array([np.nan]))

    def test_scores_formulas(self):
        f=np.array([[.2,.8,.6,.5,.4,2],[.7,.7,.7,.7,.7,0]],dtype=np.float32)
        np.testing.assert_allclose(scores_for(f,{'kind':'top2','weight':.25}),[.75,.7])
        np.testing.assert_allclose(scores_for(f,{'kind':'headmax','weight':.5}),[.5,.7])
        np.testing.assert_allclose(scores_for(f,{'kind':'countpen','alpha':.01}),[.78,.7])
        np.testing.assert_allclose(scores_for(f,{'kind':'lse','temperature':.05}),[.5,.7])
        np.testing.assert_allclose(scores_for(f,{'kind':'rankfusion','weight':.5}),[.5/61+.5/62]*2)

    def test_all_methods_preserve_singleton(self):
        c=read(Path(__file__).resolve().parents[1]/'configs/experiment.json')
        f=np.array([[.4,.4,.4,.4,.4,0]],dtype=np.float32)
        for m in c['methods']:
            if m['kind']!='rankfusion':self.assertAlmostEqual(float(scores_for(f,m)[0]),.4,places=6)

    def test_full_corpus_can_rescue_beyond_old_top100(self):
        ids=[str(i) for i in range(150)];f=np.tile([.1,.7,.1,.1,.1,1.],(150,1));f[140]=[.6,.6,.6,.6,.6,0]
        self.assertNotIn('140',dict(rank(scores_for(f,{'kind':'max'}),ids)))
        self.assertEqual(rank(scores_for(f,{'kind':'headmax','weight':.5}),ids)[0][0],'140')

    def test_stable_ties_corpus_order(self):
        self.assertEqual(rank(np.ones(3),['z','a','x']),[('z',1.),('a',1.),('x',1.)])

    def test_rank_rejects_bad_mapping(self):
        with self.assertRaises(ValueError):rank(np.ones(2),['a','a'])
        with self.assertRaises(ValueError):rank(np.array([np.inf]),['a'])

    def test_metrics_hand_computation(self):
        r=metric([('x',1),('g',.2),('h',.1)],{'g':1,'h':1,'absent':1})
        ideal=sum(1/math.log2(i+1) for i in [1,2,3])
        self.assertAlmostEqual(r['ndcg_cut_10'],(1/math.log2(3)+1/math.log2(4))/ideal)
        self.assertAlmostEqual(r['recall_100'],2/3);self.assertEqual(r['mrr_100'],.5)

    def test_failure_no_gold_and_zero_hits(self):
        with self.assertRaises(ValueError):metric([],{'a':0})
        self.assertEqual(metric([],{'a':1}),{'ndcg_cut_10':0,'recall_100':0,'mrr_100':0})

    def test_query_budget_current_first_recent_history(self):
        tok=Tokenizer();row={'query':'QUESTION','history':'OLD'*500+'RECENT'}
        ids,stat=query_ids(tok,row,180)
        self.assertIn(ord('Q'),ids);self.assertEqual(ids[-7:-1],tok.encode('RECENT'))
        self.assertLessEqual(len(ids),180);self.assertTrue(stat['history_truncated'])

    def test_labels_not_used_in_query_tokens(self):
        a={'query':'q','history':'h'};b={**a,'answer':'secret','gold_doc_ids':['leak'],'subquestion_reasoning':'leak'}
        self.assertEqual(query_ids(Tokenizer(),a),query_ids(Tokenizer(),b))

    def test_bootstrap_whole_conversations_and_domain_macro(self):
        p={'one':{'a':[.2,.2],'b':[.2]},'two':{'c':[.4]}}
        interval=cluster_interval(p,200)
        self.assertAlmostEqual(interval['low'],.3);self.assertAlmostEqual(interval['high'],.3)

    def test_selection_prefers_baseline_on_tie_or_loss(self):
        c={'methods':[{'id':'first','kind':'first'},{'id':'maxp','kind':'max'},{'id':'t','kind':'top2','weight':.1}], 'selection':'test'}
        for score in [.3,.5]:
            s={'results':{n:{'macro':{'ndcg_cut_10':v}} for n,v in [('maxp',.5),('t',score)]}}
            self.assertEqual(select_method(c,s)['selected']['id'],'maxp')

class FileAndDataTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_signature_change_and_resume(self):
        self.assertEqual(signature(self.root,{'a':1}),signature(self.root,{'a':1}))
        with self.assertRaises(ValueError):signature(self.root,{'a':2})
    def test_lock_does_not_remove_other_lock(self):
        with RunLock(self.root):
            with self.assertRaises(FileExistsError):
                with RunLock(self.root):pass
            self.assertTrue((self.root/'RUNNING.lock').exists())
        self.assertFalse((self.root/'RUNNING.lock').exists())
    def test_gold_projection_and_conversation_split(self):
        records=[{'id':str(i),'turns':[{'turn_id':1,'query':'q','conversation_history':'No previous conversation.','answer':'secret'},
                  {'turn_id':2,'query':'followup','conversation_history':'old','gold_doc_ids':['secret']}]} for i in range(10)]
        dump(self.root/'benchmark.json',records);rows=queries(self.root/'benchmark.json','drones')
        self.assertEqual(rows[0]['history'],'');self.assertNotIn('answer',rows[0]);self.assertNotIn('gold_doc_ids',rows[1])
        s=split_rows(rows);fit={r['conversation'] for r in rows if r['topic'] in s['fit']};valid={r['conversation'] for r in rows if r['topic'] in s['valid']}
        self.assertFalse(fit&valid);self.assertEqual(len(s['valid']),4)
        self.assertEqual(s,split_rows(rows))
    def test_conflicting_labels_and_missing_topics_rejected(self):
        rows=[{'topic':'q'}];p=self.root/'qrels.txt';p.write_text('q 0 d 1\nq 0 d 0\n')
        with self.assertRaises(ValueError):qrels(p,['d'],rows)
        p.write_text('q 0 missing 1\n')
        with self.assertRaises(ValueError):qrels(p,['d'],rows)
    def test_corpus_out_label_filter_and_dedup(self):
        p=self.root/'qrels';p.write_text('q 0 d 1\nq 0 d 1\nq 0 missing 1\n')
        labels,dropped=qrels(p,['d'],[{'topic':'q'}]);self.assertEqual(labels,{'q':{'d':1}});self.assertEqual(dropped,1)
    def test_duplicate_corpus_ids(self):
        p=self.root/'docs.jsonl';p.write_text('{"doc_id":"a","content":"x"}\n'*2)
        with self.assertRaises(ValueError):list(corpus(p))
    def test_trec_export_and_score_sidecar(self):
        p=self.root/'run.trec';pairs={'q':[('z',.2),('a',.2)]};write_run(p,pairs)
        self.assertEqual(p.read_text().splitlines(),['q Q0 z 1 2 agg','q Q0 a 2 1 agg'])
        self.assertEqual(read(p.with_suffix('.scores.json')),{'q':[['z',.2],['a',.2]]})

if __name__=='__main__':unittest.main()
