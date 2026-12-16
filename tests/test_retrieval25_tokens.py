"""Regression for real Qwen fast-tokenizer EOS omission in the inherited Python API."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from tokenizers import Tokenizer,models,pre_tokenizers,processors
from transformers import PreTrainedTokenizerFast
from common.retrieval25_tokens import with_special_tokens,validate_tokenizer
from common.retrieval25 import query_ids,windows

def tokenizer(eos):
    backend=Tokenizer(models.WordLevel({'[UNK]':0,'word':1,'[EOS]':2},unk_token='[UNK]'))
    backend.pre_tokenizer=pre_tokenizers.Whitespace()
    if eos:
        backend.post_processor=processors.Sequence([processors.ByteLevel(),
            processors.TemplateProcessing(single='$A [EOS]',special_tokens=[('[EOS]',2)])])
    else: backend.post_processor=processors.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',eos_token='[EOS]')

class SpecialTokensTests(unittest.TestCase):
    def test_native_eos_postprocessor_and_no_special_template(self):
        for eos in (False,True):
            tok=tokenizer(eos);validate_tokenizer(tok)
            for n in (1,510,511,512,513,2000):
                text='word '*n;raw=tok.encode(text,add_special_tokens=False)
                cap=512-tok.num_special_tokens_to_add(False)
                parts=[with_special_tokens(tok,raw[b:e]) for b,e in windows(len(raw),cap,128)]
                self.assertEqual(parts[0],tok(text,truncation=True,max_length=512)['input_ids'])
                self.assertTrue(all(len(p)<=512 for p in parts))
                if eos:self.assertTrue(all(p[-1]==2 for p in parts))
            if eos:
                self.assertNotEqual(tok.build_inputs_with_special_tokens([1]),tok('word')['input_ids'])

    def test_query_budget_includes_actual_eos_and_keeps_current_query(self):
        tok=tokenizer(True)
        for q,h in [('word',''),('word','word '*3000),('word '*3000,'word '*100)]:
            ids,stats=query_ids(tok,{'query':q,'history':h},2048)
            self.assertLessEqual(len(ids),2048);self.assertEqual(ids[-1],2)
            self.assertEqual(stats['input_tokens'],len(ids))
        self.assertTrue(stats['query_truncated']);self.assertTrue(stats['history_truncated'])

if __name__=='__main__':unittest.main()
