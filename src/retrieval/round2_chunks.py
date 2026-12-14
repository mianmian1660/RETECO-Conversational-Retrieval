"""N01: token-exact full document coverage; immutable first-pass index + extra blocks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import os
import subprocess
import time
import numpy as np
from common.base import REPO, DATA, corpus, dump, fingerprint, model_path, sha, require_gpu
from methods.neural import gpu_modules, load_index, padded_ids, atomic_npy, ensure_signature


def windows(size, capacity, overlap):
    assert capacity > overlap >= 0
    begin = 0
    while True:
        end = min(size, begin + capacity)
        yield begin, end
        if end == size:
            break
        begin = end - overlap


def encode_ids(torch, tokenizer, model, sequences):
    batch = padded_ids(tokenizer, sequences)
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        positions = (batch['attention_mask'] * torch.arange(hidden.shape[1], device='cuda')).argmax(1)
        vectors = hidden[torch.arange(hidden.shape[0], device='cuda'), positions]
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy().astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=REPO/'configs/round2_five.json')
    p.add_argument('--domains', nargs='+')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--shard-size', type=int, default=512)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    root, old = REPO/cfg['root'], REPO/cfg['old_root']
    require_gpu(root, 'n01-chunks')
    torch, tok, model, load_seconds = gpu_modules('diver')
    capacity = cfg['chunk_tokens'] - tok.num_special_tokens_to_add(False)
    for domain in a.domains or json.loads((REPO/'configs/method_sweep.json').read_text())['domains']:
        started = time.perf_counter()
        ids, texts = corpus(domain)
        old_ids, old_matrix, old_fp = load_index(old, domain, 'diver')
        assert old_ids == ids
        folder = root/'indexes'/domain
        folder.mkdir(parents=True, exist_ok=True)
        spec = {'schema': cfg['schema'], 'config_sha': sha(a.config), 'corpus_sha': sha(DATA/domain/'documents.jsonl'),
                'old_index': old_fp, 'source_sha': sha(Path(__file__)), 'model': cfg['models']['diver']}
        fp = ensure_signature(folder/'signature.json', spec)
        extra, mapping, lengths = [], [], []
        first_exact = 0
        for parent, text in enumerate(texts):
            tokens = tok.encode(text, add_special_tokens=False)
            lengths.append(len(tokens))
            spans = list(windows(len(tokens), capacity, cfg['chunk_overlap']))
            first = tok.build_inputs_with_special_tokens(tokens[spans[0][0]:spans[0][1]])
            original = tok(text, truncation=True, max_length=cfg['chunk_tokens'])['input_ids']
            assert first == original, f'First chunk differs from frozen index: {domain}/{ids[parent]}'
            first_exact += 1
            covered = 0
            for number, (begin, end) in enumerate(spans):
                assert begin <= covered and end >= begin
                covered = end
                if number:
                    sequence = tok.build_inputs_with_special_tokens(tokens[begin:end])
                    assert len(sequence) <= cfg['chunk_tokens']
                    mapping.append({'parent': parent, 'doc_id': ids[parent], 'chunk': number,
                                    'begin': begin, 'end': end, 'token_sha': fingerprint(sequence)})
                    extra.append(sequence)
            assert covered == len(tokens)
        dump(folder/'extra.mapping.json', mapping)
        records = []
        for begin in range(0, len(extra), a.shard_size):
            end = min(begin+a.shard_size, len(extra))
            path = folder/f'extra-{begin:07d}.npy'
            done = path.with_suffix('.done.json')
            if done.exists():
                record = json.loads(done.read_text())
                assert record['fingerprint'] == fp and sha(path) == record['sha256']
            else:
                tick = time.perf_counter()
                parts = [encode_ids(torch, tok, model, extra[b:min(b+a.batch_size,end)])
                         for b in range(begin,end,a.batch_size)]
                atomic_npy(path, np.concatenate(parts))
                record = {'begin': begin, 'end': end, 'sha256': sha(path), 'fingerprint': fp,
                          'seconds': time.perf_counter()-tick}
                dump(done, record)
            records.append(record)
            print(f'N01 {domain} extra {end}/{len(extra)}', flush=True)
        dump(folder/'complete.json', {'fingerprint': fp, 'old_fingerprint': old_fp, 'documents': len(ids),
              'extra_chunks': len(extra), 'total_chunks': len(ids)+len(extra), 'first_exact': first_exact,
              'coverage': 1.0, 'shards': records, 'mapping_sha': sha(folder/'extra.mapping.json'),
              'token_counts': lengths, 'load_seconds': load_seconds, 'seconds': time.perf_counter()-started,
              'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
              'git_sha': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
        del old_matrix
        print(f'N01 COMPLETE {domain}', flush=True)


if __name__ == '__main__':
    main()
