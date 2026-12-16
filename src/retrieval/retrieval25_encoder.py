"""No remote code execution, no quantization; same BF16 SDPA/last-token pooling as upstream."""
import time
from pathlib import Path
import numpy as np
from common.retrieval25 import read, digest, fingerprint, query_ids
from common.retrieval25_tokens import validate_tokenizer

def encode_sequences(torch,tokenizer,model,sequences,device):
    if not sequences or any(not s for s in sequences): raise ValueError('Empty token sequence')
    batch=tokenizer.pad({'input_ids':sequences},padding=True,return_tensors='pt').to(device)
    with torch.inference_mode():
        hidden=model(**batch).last_hidden_state
        positions=(batch['attention_mask']*torch.arange(hidden.shape[1],device=device)).argmax(1)
        vectors=hidden[torch.arange(hidden.shape[0],device=device),positions]
        result=torch.nn.functional.normalize(vectors.float(),dim=-1).cpu().numpy()
    if not np.isfinite(result).all(): raise ValueError('Nonfinite model output')
    return result

class Diver:
    def __init__(self, path, config):
        import torch
        from transformers import AutoModel, AutoTokenizer
        path = Path(path); receipt = read(path/'asset_receipt.json')
        if receipt['spec'] != config['model']: raise ValueError('Wrong model revision receipt')
        for name, sha in receipt['files'].items():
            if digest(path/name) != sha: raise ValueError(f'Model hash mismatch: {name}')
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required; use Slurm, not login1')
        self.torch = torch; self.config = config; self.receipt_sha = digest(path/'asset_receipt.json')
        torch.manual_seed(config['seed']); torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision('highest')
        if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 not supported; no silent dtype substitution')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        self.tokenizer_protocol = validate_tokenizer(self.tokenizer)
        start = time.perf_counter()
        self.model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        torch.cuda.synchronize(); self.load_seconds = time.perf_counter()-start
        self.encode([self.tokenizer.encode('warm up retrieval model')])

    def encode(self, sequences):
        return encode_sequences(self.torch,self.tokenizer,self.model,sequences,'cuda')

    def encode_query(self, row):
        ids, stats = query_ids(self.tokenizer, row, self.config['query_tokens'])
        return self.encode([ids])[0], {**stats, 'input_sha': fingerprint(ids)}
