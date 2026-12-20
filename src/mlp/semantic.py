"""Lightweight dense semantic similarity features (#7) for BM25 Top-100 candidates.

Uses a small retrieval bi-encoder (default: BAAI/bge-small-en-v1.5, 33M params) to
encode ONLY unique BM25 candidate documents (with MaxP chunking for long docs) and
query views (full_query, current_query, history, last_turn).
"""

import os
import time
from pathlib import Path
import numpy as np


BGE_QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '


class LightweightSemanticEncoder:
    """Encodes candidate docs (with chunked MaxP) and queries on CUDA or CPU."""

    def __init__(
        self,
        model_name: str = 'BAAI/bge-small-en-v1.5',
        device: str = 'auto',
        batch_size: int = 128,
        doc_chunk_tokens: int = 384,
        doc_chunk_stride: int = 256,
        max_chunks_per_doc: int = 4,
    ):
        # Default to hf-mirror if user hasn't set HF_ENDPOINT
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.batch_size = batch_size
        self.doc_chunk_tokens = doc_chunk_tokens
        self.doc_chunk_stride = doc_chunk_stride
        self.max_chunks_per_doc = max_chunks_per_doc
        self.use_bge_prefix = 'bge' in model_name.lower()

        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        if self.device.type == 'cuda':
            self.model = self.model.half()
        self.model.to(self.device)
        self.model.eval()
        print(
            f'[semantic] loaded {model_name} on {self.device} in {time.perf_counter() - t0:.1f}s',
            flush=True,
        )

    def _encode_token_batches(self, input_id_lists: list) -> np.ndarray:
        """Encode pre-tokenized id lists (with special tokens already added) -> L2-normalized float32."""
        torch = self.torch
        if not input_id_lists:
            hidden = self.model.config.hidden_size
            return np.zeros((0, hidden), dtype=np.float32)

        # Sort by length for minimal padding overhead, then restore original order
        order = sorted(range(len(input_id_lists)), key=lambda i: len(input_id_lists[i]))
        pad_id = self.tokenizer.pad_token_id or 0
        outputs = [None] * len(input_id_lists)

        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                batch_indices = order[start:start + self.batch_size]
                seqs = [input_id_lists[i] for i in batch_indices]
                max_len = max(len(s) for s in seqs)
                input_ids = np.full((len(seqs), max_len), pad_id, dtype=np.int64)
                attn_mask = np.zeros((len(seqs), max_len), dtype=np.int64)
                for bi, seq in enumerate(seqs):
                    input_ids[bi, :len(seq)] = seq
                    attn_mask[bi, :len(seq)] = 1

                t_ids = torch.as_tensor(input_ids, device=self.device)
                t_mask = torch.as_tensor(attn_mask, device=self.device)
                hidden = self.model(input_ids=t_ids, attention_mask=t_mask).last_hidden_state
                if self.use_bge_prefix:
                    vecs = hidden[:, 0]  # CLS pooling for BGE
                else:
                    mask_f = t_mask.unsqueeze(-1).to(hidden.dtype)
                    vecs = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                vecs = torch.nn.functional.normalize(vecs.float(), p=2, dim=-1).cpu().numpy()
                for bi, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = vecs[bi]

        return np.stack(outputs, axis=0).astype(np.float32)

    def encode_queries(self, texts: list, max_tokens: int = 512) -> np.ndarray:
        """Encode query strings -> (N, H) L2-normalized float32 (empty strings -> zero vector)."""
        non_empty_idx = []
        id_lists = []
        prefix = BGE_QUERY_PREFIX if self.use_bge_prefix else ''
        for i, text in enumerate(texts):
            if text and text.strip():
                non_empty_idx.append(i)
                ids = self.tokenizer.encode(
                    prefix + text.strip(),
                    add_special_tokens=True,
                    truncation=True,
                    max_length=max_tokens,
                )
                id_lists.append(ids)

        hidden = self.model.config.hidden_size
        out = np.zeros((len(texts), hidden), dtype=np.float32)
        if id_lists:
            encoded = self._encode_token_batches(id_lists)
            for pos, orig_idx in enumerate(non_empty_idx):
                out[orig_idx] = encoded[pos]
        return out

    def encode_candidate_docs(self, unique_doc_texts: list):
        """Encode unique candidate docs with sliding-window chunks for MaxP semantic similarity.

        Returns:
            chunk_vectors: (M_chunks, H) float32 L2-normalized
            doc_chunk_ranges: list of (start, end) slices per doc in unique_doc_texts
        """
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        special_budget = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
        cap = self.doc_chunk_tokens - special_budget
        stride = max(1, min(self.doc_chunk_stride, cap))

        chunk_id_lists = []
        doc_chunk_ranges = []
        for text in unique_doc_texts:
            raw_ids = self.tokenizer.encode(text or '', add_special_tokens=False)
            begin_chunk = len(chunk_id_lists)
            if not raw_ids:
                seq = ([cls_id] if cls_id is not None else []) + ([sep_id] if sep_id is not None else [])
                chunk_id_lists.append(seq)
            else:
                pos = 0
                count = 0
                while pos < len(raw_ids) and count < self.max_chunks_per_doc:
                    piece = raw_ids[pos:pos + cap]
                    seq = (
                        ([cls_id] if cls_id is not None else [])
                        + piece
                        + ([sep_id] if sep_id is not None else [])
                    )
                    chunk_id_lists.append(seq)
                    count += 1
                    if pos + cap >= len(raw_ids):
                        break
                    pos += stride
            doc_chunk_ranges.append((begin_chunk, len(chunk_id_lists)))

        chunk_vectors = self._encode_token_batches(chunk_id_lists)
        return chunk_vectors, doc_chunk_ranges


def compute_semantic_features_for_split(
    encoder: LightweightSemanticEncoder,
    rows: list,
    candidates_by_row: list,
    corpus_texts: list,
    last_turn_fn,
    full_query_fn,
) -> np.ndarray:
    """Compute 5 semantic similarity features (N, K, 5) for a split's BM25 candidates.

    Columns:
      0: full_sem_sim      (MaxP cosine between full_query and doc chunks)
      1: current_sem_sim   (MaxP cosine between current query and doc chunks)
      2: history_sem_sim   (MaxP cosine between full history and doc chunks)
      3: last_turn_sem_sim (MaxP cosine between last turn and doc chunks)
      4: sem_q_minus_h     (current_sem_sim - history_sem_sim)
    """
    unique_corpus_ids = sorted({idx for cands in candidates_by_row for idx in cands})
    local_map = {cid: li for li, cid in enumerate(unique_corpus_ids)}
    unique_texts = [corpus_texts[cid] for cid in unique_corpus_ids]

    chunk_vecs, doc_ranges = encoder.encode_candidate_docs(unique_texts)

    full_q_vecs = encoder.encode_queries([full_query_fn(r) for r in rows])
    curr_q_vecs = encoder.encode_queries([r['query'] for r in rows])
    hist_q_vecs = encoder.encode_queries([r['history'] for r in rows])
    last_q_vecs = encoder.encode_queries([last_turn_fn(r['history']) for r in rows])

    n_rows = len(rows)
    depth = len(candidates_by_row[0]) if rows else 0
    out = np.zeros((n_rows, depth, 5), dtype=np.float32)

    for qi, cands in enumerate(candidates_by_row):
        # Gather all chunk indices belonging to this query's K candidates
        chunk_slices = [doc_ranges[local_map[cid]] for cid in cands]
        all_chunk_idx = []
        offsets = []
        cur = 0
        for lo, hi in chunk_slices:
            all_chunk_idx.extend(range(lo, hi))
            offsets.append((cur, cur + (hi - lo)))
            cur += (hi - lo)

        sub_vecs = chunk_vecs[all_chunk_idx]  # (C_total, H)
        q_mat = np.stack([full_q_vecs[qi], curr_q_vecs[qi], hist_q_vecs[qi], last_q_vecs[qi]], axis=0)  # (4, H)
        sims = q_mat @ sub_vecs.T  # (4, C_total)

        for ci, (lo, hi) in enumerate(offsets):
            block = sims[:, lo:hi]
            max_sims = block.max(axis=1)  # (4,)
            out[qi, ci, 0] = max_sims[0]
            out[qi, ci, 1] = max_sims[1]
            out[qi, ci, 2] = max_sims[2]
            out[qi, ci, 3] = max_sims[3]
            out[qi, ci, 4] = max_sims[1] - max_sims[2]

    return out
