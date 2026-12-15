"""Full orchestration with synthetic encoder/CPU search. Does NOT certify A100 or DIVER weights."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from reteco_agg.core import read,dump,digest,atomic_array,fingerprint
from reteco_agg.data import queries,split_rows
from reteco_agg.search import compute_features
from reteco_agg.pipeline import run
from test_integration import FakeEncoder

class PipelineTests(unittest.TestCase):
    def test_end_to_end_freeze_then_dev_resume_and_source_guard(self):
        from reteco_agg import model
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=root/'data';weights=root/'model';weights.mkdir();data.mkdir()
            dump(weights/'asset_receipt.json',{'fixture':True});dump(data/'asset_receipt.json',{'fixture':True})
            c=read(Path(__file__).resolve().parents[1]/'configs/experiment.json')
            c.update(chunk_tokens=16,chunk_overlap=4,document_batch=2,documents_per_shard=3,bootstrap_repeats=20)
            c['expected_totals']['dev_conversations']=22;c['expected_totals']['dev_turns']=44
            splits={}
            for d in c['domains']:
                domain=data/d;domain.mkdir()
                (domain/'documents.jsonl').write_text(''.join('{"doc_id":"'+str(i)+'","content":"abc abc abc abc abc abc"}\n' for i in range(1,5)))
                for split,n in [('train',5),('dev',2)]:
                    records=[{'id':split+str(i),'turns':[{'turn_id':j,'query':'q'+str(j),'conversation_history':'h' if j>1 else ''} for j in [1,2]]} for i in range(n)]
                    dump(domain/f'benchmark_{split}.json',records)
                    rows=queries(domain/f'benchmark_{split}.json',d)
                    (domain/f'qrels_{split}.txt').write_text(''.join(f"{r['topic']} 0 1 1\n" for r in rows))
                splits[d]=split_rows(queries(domain/'benchmark_train.json',d))
            args=SimpleNamespace(data=str(data),model=str(weights),output=str(root/'results'),command='run',cpu_only=False)
            class Encoder(FakeEncoder):
                def __init__(self,*a):self.torch=SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda:0))
            observed=[]
            def cpu_search(_model,config,rows,index,out,code):
                out=Path(out);out.mkdir(parents=True,exist_ok=True)
                if out.name=='dev':self.assertTrue((root/'results/frozen.json').exists())
                observed.append(out.name);manifest={};stats={}
                for i,r in enumerate(rows):
                    path=out/f'q{i}.npz';atomic_array(path,features=compute_features(index,np.array([1.,0,0],dtype=np.float32),3))
                    manifest[r['topic']]={'path':path.name,'sha256':digest(path)};stats[r['topic']]={'seconds':0.0}
                dump(out/'complete.json',{'queries':manifest,'stats':stats})
            with patch('reteco_agg.pipeline.preflight',return_value={'splits':splits}),patch.object(model,'Diver',Encoder),\
                 patch('reteco_agg.pipeline.smoke'),patch('reteco_agg.search.search_rows',side_effect=cpu_search):
                run(args,c)
                self.assertEqual(observed,['valid']*11+['dev']*11)
                final=read(root/'results/COMPLETE.json');self.assertEqual(final['dev_turns'],44)
                frozen=digest(root/'results/frozen.json');run(args,c)
                self.assertEqual(frozen,digest(root/'results/frozen.json'))
                c['chunk_overlap']=3
                with self.assertRaises(ValueError):run(args,c)

if __name__=='__main__':unittest.main()
