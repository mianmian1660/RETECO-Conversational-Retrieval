"""Tiny randomly initialized Qwen3; validates API/pooling, NOT actual DIVER quality."""
import tempfile
import unittest
import numpy as np

class ModelAPITests(unittest.TestCase):
    def test_actual_qwen3_sdpa_load_and_last_pooling(self):
        try:
            import torch
            from transformers import AutoModel,Qwen3Config,PreTrainedTokenizerFast
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:self.skipTest('CPU torch/transformers optional for lightweight core tests')
        from reteco_agg.model import encode_sequences
        torch.manual_seed(42)
        tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'[PAD]':0,'[UNK]':1,'a':2,'b':3,'c':4},unk_token='[UNK]')),pad_token='[PAD]',unk_token='[UNK]')
        tok.padding_side='left'
        config=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=256,pad_token_id=0,use_cache=False,
                    use_sliding_window=False,sliding_window=None)
        model=AutoModel.from_config(config,attn_implementation='sdpa').eval()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder,safe_serialization=True)
            model=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
                    torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
            batch=encode_sequences(torch,tok,model,[[2,3,4],[3]],'cpu')
            singles=np.concatenate([encode_sequences(torch,tok,model,[s],'cpu') for s in [[2,3,4],[3]]])
            self.assertEqual(batch.shape,(2,32));np.testing.assert_allclose(np.linalg.norm(batch,axis=1),1,atol=1e-6)
            self.assertTrue(np.all(np.sum(batch*singles,axis=1)>.999))
            expected=[]
            for seq in [[2,3,4],[3]]:
                with torch.inference_mode():v=model(input_ids=torch.tensor([seq]),attention_mask=torch.ones((1,len(seq)),dtype=torch.long)).last_hidden_state[0,-1].float()
                expected.append(torch.nn.functional.normalize(v,dim=-1).numpy())
            np.testing.assert_allclose(batch,np.array(expected),atol=.003)

if __name__=='__main__':unittest.main()
