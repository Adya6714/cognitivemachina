"""Shared device-agnostic utilities for cross-scale state-injection experiments (GPT-NeoX & Qwen3).

Conventions
-----------
* Residual stream R_k (k = 0..L) is the input to block k; R_0 = token embedding, R_L = output of the last
  block *before* the final LayerNorm/RMSNorm. These are captured with forward hooks, so they are the exact
  tensors the next block consumes.
* Every sequence starts with a constant prefix anchor token (id 0 / <|endoftext|> for Pythia, <|endoftext|>
  pad_token_id=151643 for Qwen3). Position-0 states therefore do not depend on the text body and are copied
  from the target model. Metrics are computed on positions >= 1.
* Running the "upper" part of a model from layer k: the backbone ModuleList is temporarily sliced to
  layers[k:] and the injected states are passed as inputs_embeds with use_cache=False.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import random
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from xscale.revisions import get_dataset_spec, get_model_spec, load_revisions

BOS_ID = 0

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def _build_registry() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    models = load_revisions()["models"]
    all_models = {k: v["repo_id"] for k, v in models.items()}
    pythia = {k: v["repo_id"] for k, v in models.items() if v.get("family") == "gpt_neox"}
    qwen3 = {k: v["repo_id"] for k, v in models.items() if v.get("family") == "qwen3"}
    return all_models, pythia, qwen3


MODELS, PYTHIA, QWEN3 = _build_registry()


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device(default_device())
    dev = torch.device(device)
    if dev.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device {dev!s}; expected 'cpu' or 'cuda'")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested (--device cuda) but torch.cuda.is_available() is False")
    return dev


def parse_dtype(dtype: str | torch.dtype = "float32") -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[key]


def dtype_name(dtype: str | torch.dtype) -> str:
    dt = parse_dtype(dtype)
    return {
        torch.float32: "float32",
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
    }[dt]


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def configure_runtime(device: torch.device, threads: int | None = None) -> None:
    if device.type == "cpu":
        if threads is not None and threads > 0:
            torch.set_num_threads(threads)
        if hasattr(torch, "set_flush_denormal"):
            torch.set_flush_denormal(True)


def resolve_model_repo_and_rev(
    name: str,
    revision: str | None = None,
    use_pinned: bool = True,
) -> tuple[str, str | None, str | None]:
    """Return (repo_id, resolved_revision, family_hint)."""
    try:
        spec = get_model_spec(name)
        repo_id = spec["repo_id"]
        pinned_rev = spec["revision"]
        family = spec.get("family")
    except KeyError:
        repo_id = MODELS.get(name, name)
        pinned_rev = None
        family = None
    if revision is not None:
        return repo_id, revision, family
    return repo_id, (pinned_rev if use_pinned else None), family


def _is_pinned_sha(rev: str | None) -> bool:
    return bool(rev and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev.lower()))


def load(
    name: str,
    revision: str | None = None,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype = "float32",
    use_pinned: bool = True,
):
    dev = parse_device(device)
    dt = parse_dtype(dtype)
    repo_id, resolved_rev, _ = resolve_model_repo_and_rev(name, revision=revision, use_pinned=use_pinned)
    m = None
    if _is_pinned_sha(resolved_rev):
        try:
            m = AutoModelForCausalLM.from_pretrained(
                repo_id, revision=resolved_rev, dtype=dt, local_files_only=True
            )
        except OSError:
            m = None
    if m is None:
        m = AutoModelForCausalLM.from_pretrained(repo_id, revision=resolved_rev, dtype=dt)
    m = m.to(dev)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m._xscale_repo_id = repo_id
    m._xscale_revision = resolved_rev
    m._xscale_family = model_family(m)
    return m


def tokenizer(name: str = "70m", revision: str | None = None, use_pinned: bool = True):
    repo_id, resolved_rev, _ = resolve_model_repo_and_rev(name, revision=revision, use_pinned=use_pinned)
    if _is_pinned_sha(resolved_rev):
        try:
            return AutoTokenizer.from_pretrained(
                repo_id, revision=resolved_rev, local_files_only=True
            )
        except OSError:
            pass
    return AutoTokenizer.from_pretrained(repo_id, revision=resolved_rev)


def verify_tokenizers_identical(
    src_name: str,
    tgt_name: str,
    src_revision: str | None = None,
    tgt_revision: str | None = None,
    use_pinned: bool = True,
) -> dict[str, Any]:
    """Verify source and target tokenizers have identical vocabularies, special IDs, and encodings."""
    tok_src = tokenizer(src_name, revision=src_revision, use_pinned=use_pinned)
    tok_tgt = tokenizer(tgt_name, revision=tgt_revision, use_pinned=use_pinned)
    if tok_src.get_vocab() != tok_tgt.get_vocab():
        raise ValueError(
            f"Tokenizer vocabulary mismatch between {src_name!r} (size={len(tok_src.get_vocab())}) "
            f"and {tgt_name!r} (size={len(tok_tgt.get_vocab())})"
        )
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        if getattr(tok_src, attr, None) != getattr(tok_tgt, attr, None):
            raise ValueError(
                f"Tokenizer special token mismatch on {attr} between {src_name!r} "
                f"({getattr(tok_src, attr, None)}) and {tgt_name!r} ({getattr(tok_tgt, attr, None)})"
            )
    probes = [
        "The quick brown fox jumps over 12 lazy dogs.",
        "def f(x): return x ** 2 + 1  # UTF-8: α, β, →, ₹99.40",
        "In 2026, cross-scale latent representations diverge with depth.",
    ]
    for s in probes:
        if tok_src(s)["input_ids"] != tok_tgt(s)["input_ids"]:
            raise ValueError(f"Tokenizer encoding mismatch between {src_name!r} and {tgt_name!r} on probe {s!r}")
    return {
        "verified": True,
        "vocab_size": len(tok_tgt.get_vocab()),
        "prefix_token_id": prefix_token_id(tok_tgt),
        "bos_token_id": tok_tgt.bos_token_id,
        "eos_token_id": tok_tgt.eos_token_id,
        "pad_token_id": tok_tgt.pad_token_id,
    }


def prefix_token_id(tok) -> int:
    """Return constant position-0 anchor token id (0 for Pythia, <|endoftext|> for Qwen3)."""
    for attr in ("bos_token_id", "pad_token_id", "eos_token_id"):
        val = getattr(tok, attr, None)
        if val is not None:
            return int(val)
    return BOS_ID


def model_family(m) -> str:
    if hasattr(m, "gpt_neox"):
        return "gpt_neox"
    if hasattr(m, "model") and hasattr(m.model, "layers") and hasattr(m.model, "norm"):
        return "qwen3"
    raise TypeError(f"Unsupported model architecture: {type(m).__name__}")


def get_backbone(m):
    """Return (backbone_module, final_norm_module, lm_head_module)."""
    fam = model_family(m)
    if fam == "gpt_neox":
        return m.gpt_neox, m.gpt_neox.final_layer_norm, m.lm_head
    return m.model, m.model.norm, m.lm_head


def source_final_state(m, r_last: torch.Tensor) -> torch.Tensor:
    _, final_norm, _ = get_backbone(m)
    return final_norm(r_last)


def n_layers(m) -> int:
    return int(m.config.num_hidden_layers)


def d_model(m) -> int:
    return int(m.config.hidden_size)


def block_flops_per_token(m, seq_len: int) -> float:
    """Approximate forward FLOPs per token of one transformer block (2 * matmul MACs)."""
    d = d_model(m)
    dff = int(m.config.intermediate_size)
    fam = model_family(m)
    if fam == "gpt_neox":
        # QKV 3d^2 + out d^2 + MLP 2*d*d_ff ; attention scores/values 2*n*d (avg causal length n/2 -> n*d)
        macs = 4 * d * d + 2 * d * dff + seq_len * d
        return 2.0 * macs
    # Qwen3: GQA + explicit head_dim + SwiGLU 3-matrix MLP (gate, up, down)
    n_heads = int(m.config.num_attention_heads)
    n_kv = int(getattr(m.config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(m.config, "head_dim", d // n_heads))
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    macs = d * (q_dim + 2 * kv_dim + q_dim) + 3 * d * dff + seq_len * q_dim
    return 2.0 * macs


def head_flops_per_token(m) -> float:
    return 2.0 * d_model(m) * int(m.config.vocab_size)


# ----------------------------------------------------------------------------------------- data

def make_sequences(
    source: str,
    n_seqs: int,
    seq_len: int,
    split: str,
    seed: int = 0,
    tok=None,
    tokenizer_name: str = "70m",
    tokenizer_revision: str | None = None,
    dataset_revision: str | None = None,
    use_pinned: bool = True,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """One window per document (avoids within-document dependence between samples).
    source: 'pile' (NeelNanda/pile-10k; docs [0,5000) = 'fit', [5000,10000) = 'eval') or
            'wiki' (WikiText-103 test, article-level). Returns LongTensor [n_seqs, seq_len]."""
    from datasets import load_dataset

    if tok is None:
        tok = tokenizer(tokenizer_name, revision=tokenizer_revision, use_pinned=use_pinned)
    anchor_id = prefix_token_id(tok)
    rng = np.random.default_rng(seed)

    if source == "pile":
        spec = get_dataset_spec("pile")
        rev = dataset_revision if dataset_revision is not None else (spec["revision"] if use_pinned else None)
        ds = load_dataset(spec["repo_id"], split=spec["split"], revision=rev)
        if split == "fit":
            idx = np.arange(0, 5000)
        elif split == "eval":
            idx = np.arange(5000, 10000)
        elif split == "dev":
            idx = np.arange(4500, 5000)
        else:
            raise ValueError(f"Unsupported pile split {split!r}")
        texts = (ds[int(i)]["text"] for i in rng.permutation(idx))
    elif source == "wiki":
        spec = get_dataset_spec("wiki")
        rev = dataset_revision if dataset_revision is not None else (spec["revision"] if use_pinned else None)
        ds = load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=rev)
        arts, cur = [], []
        for line in ds["text"]:
            if line.startswith(" = ") and not line.startswith(" = = ") and cur:
                arts.append("".join(cur))
                cur = []
            cur.append(line)
        arts.append("".join(cur))
        texts = (arts[int(i)] for i in rng.permutation(len(arts)))
    else:
        raise ValueError(source)

    # One window per document for the Pile; WikiText-103 test has ~60 long articles, so up to two
    # non-overlapping windows per article are taken there (deviation D1).
    per_doc = 2 if source == "wiki" else 1
    out = []
    for t in texts:
        ids = tok(t)["input_ids"]
        for w in range(per_doc):
            chunk = ids[w * (seq_len - 1): (w + 1) * (seq_len - 1)]
            if len(chunk) < seq_len - 1 or len(out) == n_seqs:
                break
            out.append([anchor_id] + chunk)
        if len(out) == n_seqs:
            break
    if len(out) < n_seqs:
        raise RuntimeError(f"only {len(out)} sequences available")
    del ds
    gc.collect()
    return torch.tensor(out, dtype=torch.long, device=parse_device(device))


def seq_hash(x: torch.Tensor) -> str:
    return hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------------------- model internals

def residuals(m, ids: torch.Tensor):
    """Return (list of L+1 residual tensors [B,T,d], logits [B,T,V])."""
    backbone, _, _ = get_backbone(m)
    L = n_layers(m)
    store: list[torch.Tensor | None] = [None] * (L + 1)
    hooks = []

    def pre0(mod, args, kwargs):
        store[0] = args[0] if args else kwargs["hidden_states"]

    hooks.append(backbone.layers[0].register_forward_pre_hook(pre0, with_kwargs=True))
    for i, layer in enumerate(backbone.layers):
        def post(mod, args, out, i=i):
            store[i + 1] = out[0] if isinstance(out, tuple) else out

        hooks.append(layer.register_forward_hook(post))
    try:
        with torch.no_grad():
            logits = m(input_ids=ids, use_cache=False).logits
    finally:
        for h in hooks:
            h.remove()
    return store, logits


def residual_at(m, ids: torch.Tensor, k: int) -> torch.Tensor:
    """Return R_k [B,T,d] (input to block k) without running layers k..L-1 or lm_head."""
    backbone, _, _ = get_backbone(m)
    L = n_layers(m)
    assert 0 <= k <= L
    if k == L:
        R, _ = residuals(m, ids)
        return R[L]
    captured: list[torch.Tensor | None] = [None]
    full = backbone.layers
    orig_types = getattr(m.config, "layer_types", None)
    if k == 0:
        def pre0(mod, args, kwargs):
            captured[0] = args[0] if args else kwargs["hidden_states"]

        hook = full[0].register_forward_pre_hook(pre0, with_kwargs=True)
        backbone.layers = torch.nn.ModuleList(list(full)[:1])
        if isinstance(orig_types, list):
            m.config.layer_types = orig_types[:1]
    else:
        def post_k(mod, args, out):
            captured[0] = out[0] if isinstance(out, tuple) else out

        hook = full[k - 1].register_forward_hook(post_k)
        backbone.layers = torch.nn.ModuleList(list(full)[:k])
        if isinstance(orig_types, list):
            m.config.layer_types = orig_types[:k]
    try:
        with torch.no_grad():
            backbone(input_ids=ids, use_cache=False)
    finally:
        hook.remove()
        backbone.layers = full
        if isinstance(orig_types, list):
            m.config.layer_types = orig_types
    assert captured[0] is not None
    return captured[0]


def source_hidden(m, ids: torch.Tensor) -> torch.Tensor:
    """Return final-norm output [B,T,d] without computing lm_head logits."""
    backbone, _, _ = get_backbone(m)
    with torch.no_grad():
        return backbone(input_ids=ids, use_cache=False).last_hidden_state


@contextlib.contextmanager
def sliced(m, k: int):
    backbone, _, _ = get_backbone(m)
    full = backbone.layers
    orig_types = getattr(m.config, "layer_types", None)
    backbone.layers = torch.nn.ModuleList(list(full)[k:])
    if isinstance(orig_types, list):
        m.config.layer_types = orig_types[k:]
    try:
        yield m
    finally:
        backbone.layers = full
        if isinstance(orig_types, list):
            m.config.layer_types = orig_types


def run_upper(m, H: torch.Tensor, k: int) -> torch.Tensor:
    """Run blocks k..L-1, final norm, and unembedding on residual states H (input to block k)."""
    _, final_norm, lm_head = get_backbone(m)
    if k == n_layers(m):
        return lm_head(final_norm(H))
    with sliced(m, k):
        return m(inputs_embeds=H, use_cache=False).logits


def run_skip(m, H: torch.Tensor, start: int, stop: int, k_out: int | None = None) -> torch.Tensor:
    """Utility: blocks [start, stop) applied to H (returns residual, no head)."""
    backbone, _, _ = get_backbone(m)
    full = list(backbone.layers)
    x = H
    pos = torch.arange(H.shape[1], device=H.device).unsqueeze(0)
    pe = backbone.rotary_emb(x, position_ids=pos)
    mask = create_causal_mask(config=m.config, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
    for layer in full[start:stop]:
        if model_family(m) == "gpt_neox":
            o = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=pe)
        else:
            o = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=pe, use_cache=False)
        x = o[0] if isinstance(o, tuple) else o
    return x


# ----------------------------------------------------------------------------------------- metrics

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    X = X.double()
    Y = Y.double()
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    xx = (X.T @ X).norm()
    yy = (Y.T @ Y).norm()
    denom = xx * yy
    if float(denom) == 0.0:
        return 0.0
    xy = (X.T @ Y).norm() ** 2
    return float(xy / denom)


def token_metrics(logits_ref: torch.Tensor, logits: torch.Tensor, ids: torch.Tensor):
    """Per-token metrics on positions 1..T-2 predicting tokens 2..T-1 (excludes position-0 anchor).
    Returns dict of 1-D float tensors: kl (ref||q), tv, acc (1-TV, = speculative acceptance prob),
    top1 (argmax agreement), ce (cross-entropy of q on true next token)."""
    lp = torch.log_softmax(logits_ref[:, 1:-1].float(), -1)
    lq = torch.log_softmax(logits[:, 1:-1].float(), -1)
    p = lp.exp()
    q = lq.exp()
    kl = (p * (lp - lq)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    top1 = (lp.argmax(-1) == lq.argmax(-1)).float()
    tgt = ids[:, 2:]
    ce = -lq.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return {k: v.reshape(-1) for k, v in dict(kl=kl, tv=tv, acc=1 - tv, top1=top1, ce=ce).items()}


def save_json(obj, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
