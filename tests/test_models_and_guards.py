"""Unit tests for model architecture invariants (Pythia/GPTNeoX & Qwen3), tokenizers, RidgeAcc, and CUDA dirty guard."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM

from xscale.c4_methods import make_shuffled_permutation
from xscale.common import (
    n_layers,
    prefix_token_id,
    residual_at,
    residuals,
    run_upper,
    source_final_state,
    source_hidden,
    verify_tokenizers_identical,
)
from xscale.manifest import enforce_clean_tree_for_gpu
from xscale.ridge import RidgeAcc


def _tiny_pythia() -> GPTNeoXForCausalLM:
    cfg = GPTNeoXConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    m = GPTNeoXForCausalLM(cfg).eval()
    m._xscale_family = "gpt_neox"
    return m


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    m = Qwen3ForCausalLM(cfg).eval()
    m._xscale_family = "qwen3"
    return m


@pytest.mark.parametrize("builder", [_tiny_pythia, _tiny_qwen3])
def test_self_injection_exact_all_depths(builder) -> None:
    model = builder()
    L = n_layers(model)
    ids = torch.randint(0, 128, (2, 16))
    RS, full_logits = residuals(model, ids)

    sh_hidden = source_hidden(model, ids)
    sh_expected = source_final_state(model, RS[L])
    assert (sh_hidden - sh_expected).abs().max().item() < 1e-5

    for k in range(L + 1):
        rk = residual_at(model, ids, k)
        assert (rk - RS[k]).abs().max().item() < 1e-5
        inj_logits = run_upper(model, RS[k], k)
        assert (inj_logits - full_logits).abs().max().item() < 1e-5


@pytest.mark.parametrize("builder", [_tiny_pythia, _tiny_qwen3])
def test_run_upper_autograd_grad_flows(builder) -> None:
    model = builder()
    ids = torch.randint(0, 128, (2, 12))
    RS, _ = residuals(model, ids)
    k = n_layers(model) // 2
    inp = RS[k].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = run_upper(model, inp, k)
        loss = logits.pow(2).mean()
        loss.backward()
    assert inp.grad is not None
    assert torch.isfinite(inp.grad).all()
    assert inp.grad.abs().sum().item() > 0.0


def test_prefix_token_id_by_family() -> None:
    tok_pythia = SimpleNamespace(bos_token_id=0, eos_token_id=0, pad_token_id=0)
    assert prefix_token_id(tok_pythia) == 0

    tok_qwen3 = SimpleNamespace(bos_token_id=None, eos_token_id=151645, pad_token_id=151643)
    assert prefix_token_id(tok_qwen3) == 151643


def test_verify_tokenizers_identical_detects_mismatch(monkeypatch) -> None:
    class FakeTok:
        def __init__(self, vocab: dict[str, int], bos=0, eos=0, pad=0, unk=None):
            self._vocab = vocab
            self.bos_token_id = bos
            self.eos_token_id = eos
            self.pad_token_id = pad
            self.unk_token_id = unk

        def __len__(self) -> int:
            return len(self._vocab)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) % len(self._vocab) for c in text]

        def __call__(self, text: str) -> dict[str, list[int]]:
            return {"input_ids": self.encode(text)}

    t1 = FakeTok({"a": 0, "b": 1, "c": 2})
    t2 = FakeTok({"a": 0, "b": 1, "c": 2})
    t3 = FakeTok({"a": 0, "b": 1, "d": 2})
    t4 = FakeTok({"a": 0, "b": 1, "c": 2}, eos=99)

    monkeypatch.setattr("xscale.common.tokenizer", lambda name, **kw: t1 if name == "m1" else t2)
    info = verify_tokenizers_identical("m1", "m2")
    assert info["verified"] is True
    assert info["vocab_size"] == 3

    monkeypatch.setattr("xscale.common.tokenizer", lambda name, **kw: t1 if name == "m1" else t3)
    with pytest.raises(ValueError, match="Tokenizer vocabulary mismatch"):
        verify_tokenizers_identical("m1", "m3")

    monkeypatch.setattr("xscale.common.tokenizer", lambda name, **kw: t1 if name == "m1" else t4)
    with pytest.raises(ValueError, match="Tokenizer special token mismatch"):
        verify_tokenizers_identical("m1", "m4")


def test_dirty_tree_cuda_guard(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "f.txt").write_text("clean\n")
    subprocess.run(["git", "add", "f.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)

    clean_info = enforce_clean_tree_for_gpu("cuda", repo_root=tmp_path)
    assert clean_info["dirty"] is False

    (tmp_path / "f.txt").write_text("dirty\n")
    # CPU allows dirty working tree
    cpu_info = enforce_clean_tree_for_gpu("cpu", repo_root=tmp_path)
    assert cpu_info["dirty"] is True

    # CUDA refuses dirty working tree
    with pytest.raises(RuntimeError, match="Refusing GPU"):
        enforce_clean_tree_for_gpu("cuda", repo_root=tmp_path)


def test_ridge_acc_state_roundtrip_and_solve() -> None:
    torch.manual_seed(0)
    X = torch.randn(4, 16, 12)
    W_true = torch.randn(12, 8)
    b_true = torch.randn(8)
    Y = X @ W_true + b_true + 0.01 * torch.randn(4, 16, 8)

    acc1 = RidgeAcc(12, 8, device="cpu")
    acc1.add(X[:, 1:], Y[:, 1:])
    W1, b1 = acc1.solve(1e-3, out_dtype=torch.float32)

    acc2 = RidgeAcc.from_state_dict(acc1.state_dict(), device="cpu")
    W2, b2 = acc2.solve(1e-3, out_dtype=torch.float32)
    assert torch.allclose(W1, W2)
    assert torch.allclose(b1, b2)
    assert acc1.train_r2(W1, b1) > 0.99


def test_shuffled_permutation_deterministic_and_non_identity() -> None:
    p1 = make_shuffled_permutation(16, seed=0)
    p2 = make_shuffled_permutation(16, seed=0)
    p3 = make_shuffled_permutation(16, seed=1)
    assert torch.equal(p1, p2)
    assert not torch.equal(p1, torch.arange(16))
    assert not torch.equal(p1, p3)
