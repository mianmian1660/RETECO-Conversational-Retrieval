"""Synthetic full25 orchestration. CPU encoder replaces GPU/model, never real quality evidence."""
import contextlib,io,json,os
from pathlib import Path
from types import SimpleNamespace
import tempfile,sys,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from test_retrieval25 import Encoder,SearchIndex
from common.retrieval25 import read,dump,digest,fingerprint
from retrieval import retrieval25_encoder as encoder,retrieval25_search as engine
from pipeline import retrieval25 as pipeline

class SuiteIntegration(unittest.TestCase):
 def test_synthetic_all25_freeze_then_dev_independent_scoring_and_resume(self):
  with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
   root=Path(tmp);data=root/'data';assets=root/'assets';run=root/'run';c=read(Path(__file__).resolve().parents[1]/'configs/retrieval25.json')
   c['expected']={'documents':1210,'fit_turns':88,'valid_turns':22,'dev_turns':44,'fit_conversations':44,'valid_conversations':11,'dev_conversations':22}
   c['expected_positive_pairs']={'valid':22,'dev':44};c['bootstrap_repeats']=20
   files={}
   for d in pipeline.prior.DOMAINS:
    folder=data/d;folder.mkdir(parents=True)
    (folder/'documents.jsonl').write_text(''.join(json.dumps({'doc_id':str(i),'content':'abc '+str(i)+' '+('xy'*300 if i%20==0 else 'short')})+'\n' for i in range(110)),encoding='utf-8')
    for split,n in [('train',5),('dev',2)]:
     convs=[{'id':split+str(i),'turns':[{'turn_id':j,'query':'query '+str(j),'conversation_history':'No previous conversation.' if j==1 else 'previous'} for j in (1,2)]} for i in range(n)]
     dump(folder/('benchmark_'+split+'.json'),convs)
     (folder/('qrels_'+split+'.txt')).write_text(''.join(f'{split}{i}_turn_{j} 0 0 1\n' for i in range(n) for j in (1,2)))
    for p in folder.iterdir():files[d+'/'+p.name]=digest(p)
   dump(data/'asset_receipt.json',{'spec':c['dataset'],'files':files})
   args=SimpleNamespace(data=str(data),assets=str(assets),run=str(run),code_commit='b'*40,model=None,domains=None)
   class FakeDiver(Encoder):
    def __init__(self,*args):
     super().__init__();self.torch.cuda.reset_peak_memory_stats=lambda:None;self.torch.cuda.max_memory_allocated=lambda:0
   class CPUIndex(SearchIndex):
    def __init__(self,path,torch=None):super().__init__(path,None)
   def mc(config,args,name):return {**config,'model':config['models'][name],'model_fingerprint':fingerprint(config['models'][name])}
   def smoke(model,config,data,out,code):dump(Path(out)/'passed.json',{'status':'passed','source_sha256':code,'model_fingerprint':config['model_fingerprint'],'scope':'synthetic encoder only'})
   environment={'packages':{},'python':'synthetic','platform':'synthetic','imports':{},'gpu':{'name':'synthetic','driver':'synthetic'}}
   with patch.object(encoder,'Diver',FakeDiver),patch.object(engine,'SearchIndex',CPUIndex),patch.object(pipeline,'model_config',side_effect=mc),patch.object(pipeline,'smoke',side_effect=smoke),patch.object(pipeline,'env',return_value=environment),patch.dict(os.environ,{'SLURM_JOB_ID':'synthetic'}):
    args.model=pipeline.IDS[0]
    with self.assertRaises(FileNotFoundError):pipeline.valid_model(c,args)
    pipeline.smoke_model(c,args);pipeline.valid_model(c,args)
    with self.assertRaises(FileNotFoundError):pipeline.freeze(c,args)
    # Model-local validation is not sufficient to run any Dev arm.
    with self.assertRaises(FileNotFoundError):pipeline.dev_model(c,args)
    for name in pipeline.IDS[1:]:args.model=name;pipeline.smoke_model(c,args);pipeline.valid_model(c,args)
    pipeline.freeze(c,args);frozen=digest(run/'GLOBAL_FROZEN.json')
    envfile=run/'models'/pipeline.IDS[0]/'environment/signature.json';original=envfile.read_bytes()
    envfile.write_bytes(original+b'\n')
    with self.assertRaisesRegex(ValueError,'Frozen model artifacts changed'):pipeline.verify_freeze(c,args)
    envfile.write_bytes(original)
    for name in pipeline.IDS:args.model=name;pipeline.dev_model(c,args)
    pipeline.summarize(c,args)
    self.assertEqual(read(run/'COMPLETE.json')['domain_conditions'],550)
    self.assertEqual(len(list(run.glob('models/*/evaluation/*/audit/*/*.json'))),550)
    self.assertEqual(digest(run/'GLOBAL_FROZEN.json'),frozen)
    # Whole-chain checkpoints may resume without a new prior or altered result.
    args.model=pipeline.IDS[0];prior_hash=digest(run/'models'/args.model/'prior.json')
    pipeline.valid_model(c,args);self.assertEqual(digest(run/'models'/args.model/'prior.json'),prior_hash)
    path=run/'models'/args.model/'predictions/valid/maxp/biology.trec'
    path.write_text(path.read_text()+'tampered\n')
    with self.assertRaisesRegex(ValueError,'prediction/audit changed'):pipeline.freeze(c,args)

if __name__=='__main__':unittest.main()
