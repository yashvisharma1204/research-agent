"""
Lightweight embedder using ONNX — no torch required.
Uses the same all-MiniLM-L6-v2 model via HuggingFace tokenizers + onnxruntime.

Tuned for small instances (e.g. Render free tier, 512 MB):
  * tokenizer loaded with the `tokenizers` library directly (no `transformers`
    import, which pulls in a large module tree);
  * onnxruntime memory arena and pattern caching off, one thread, so memory
    is released after each call instead of being held at the peak;
  * one text per call, padded to a fixed 256 tokens. onnxruntime keeps
    allocations for every distinct input shape it sees, so variable batch
    sizes / lengths made memory climb by ~180 MB while embedding one paper's
    chunks. A single fixed shape keeps it flat (measured +0.4 MB for 79
    chunks). Padding is masked out of the pooling, so vectors are unchanged.
"""
from __future__ import annotations

import os
import threading

import numpy as np

_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_MAX_TOKENS = 256
_BATCH = int(os.getenv("EMBED_BATCH_SIZE", "1"))
_FIXED_PADDING = os.getenv("EMBED_FIXED_PADDING", "true").lower() == "true"

_session = None
_tokenizer = None
_input_names: set[str] = set()
_lock = threading.Lock()


def _load():
    global _session, _tokenizer, _input_names
    if _session is not None:
        return
    with _lock:
        if _session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(hf_hub_download(_MODEL_ID, filename="tokenizer.json"))
            tok.enable_truncation(max_length=_MAX_TOKENS)
            tok.enable_padding(length=_MAX_TOKENS if _FIXED_PADDING else None)
            _tokenizer = tok

            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            onnx_path = hf_hub_download(_MODEL_ID, filename="onnx/model.onnx")
            _session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            _input_names = {i.name for i in _session.get_inputs()}


def _encode_batch(texts: list[str]) -> np.ndarray:
    enc = _tokenizer.encode_batch(texts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    feeds = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in _input_names:
        feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
    tokens = _session.run(None, feeds)[0]  # (batch, seq, 384)
    # Mean over real tokens only (padding excluded), as sentence-transformers
    # does. Without the mask a text's vector depended on what it was batched with.
    m = mask[..., None].astype(np.float32)
    return (tokens * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)


def encode(texts: list[str], normalize: bool = True) -> np.ndarray:
    _load()
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    parts = [_encode_batch(texts[i:i + _BATCH]) for i in range(0, len(texts), _BATCH)]
    embeddings = np.vstack(parts)
    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-9)
    return embeddings.astype("float32")


def chunk_text(
    text: str,
    chunk_words: int = 120,
    overlap_words: int = 30,
) -> list[str]:
    """Split *text* into overlapping word-windows suitable for passage embedding.

    Uses whole-word windows (not tokens) so chunks stay human-readable and align
    with the embedder's 256-token truncation limit — ~120 words comfortably fits
    under 256 tokens for English prose. Overlap preserves context across chunk
    boundaries so a relationship split across two sentences is still retrievable.

    Returns a list with at least one chunk for any non-empty input.
    """
    if not text or not text.strip():
        return []

    words = text.split()
    if len(words) <= chunk_words:
        return [" ".join(words)]

    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks
