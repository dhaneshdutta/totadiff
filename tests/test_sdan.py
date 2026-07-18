import torch
import pytest
from totadiff.model.config import TotaDiffConfig, PRESETS
from totadiff.model.architecture import (
    ZCRMSNorm,
    WalshHadamardMLP,
    SwiGLU,
    fwht,
    get_walsh_hadamard_matrix,
    EngramMemory,
    hash_ngram_indices,
    SimpleDiffusionAttentionNetwork,
)
from totadiff.model.diffusion import compute_infilling_loss


def test_zcrms_norm():
    norm = ZCRMSNorm(dim=64)
    x = torch.randn(2, 10, 64)
    out = norm(x)
    assert out.shape == x.shape
    var = out.pow(2).mean(-1)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-2)


def test_walsh_hadamard_mlp():
    mlp = WalshHadamardMLP(d_model=64, hada_dim=64)
    x = torch.randn(2, 10, 64)
    out = mlp(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


def test_engram_memory():
    orders = (2, 3)
    heads = 2
    slots = 512
    tokens = torch.randint(0, 100, (2, 16))
    indices = hash_ngram_indices(tokens, orders, heads, slots)
    assert indices.shape == (2, 16, 4)
    assert (indices >= 0).all() and (indices < slots).all()
    
    engram = EngramMemory(d_model=64, num_tables=4, slots=slots, sub_dim=16)
    k, v = engram(indices)
    assert k.shape == (2, 16, 64)
    assert v.shape == (2, 16, 64)


def test_sdan_forward():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
        engram_layers=(0,),
        engram_slots=256,
    )
    model = SimpleDiffusionAttentionNetwork(config)
    
    input_ids = torch.randint(0, 256, (2, 32))
    timesteps = torch.tensor([0.2, 0.8])
    
    outputs = model(input_ids, timesteps=timesteps)
    assert "logits" in outputs
    assert "confidence" in outputs
    assert outputs["logits"].shape == (2, 32, 256)
    assert outputs["confidence"].shape == (2, 32)
    assert (outputs["confidence"] >= 0.0).all() and (outputs["confidence"] <= 1.0).all()


def test_swiglu():
    d_model = 64
    inter_dim = 128
    swiglu = SwiGLU(d_model, inter_dim)
    x = torch.randn(2, 10, d_model)
    out = swiglu(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


def test_fwht_butterfly():
    n = 64
    x = torch.randn(2, 8, n)
    h_mat = get_walsh_hadamard_matrix(n, x.device, x.dtype)
    y_mat = x @ h_mat
    y_fast = fwht(x)
    assert torch.allclose(y_mat, y_fast, atol=1e-4)


def test_confidence_loss_gradient():
    config = TotaDiffConfig(
        vocab_size=128,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        mlp_type="swiglu",
        max_seq_len=64,
    )
    model = SimpleDiffusionAttentionNetwork(config)
    input_ids = torch.randint(0, 128, (2, 16))
    target_ids = torch.randint(0, 128, (2, 16))
    masked_pos = torch.zeros(2, 16, dtype=torch.bool)
    masked_pos[:, 4:10] = True
    timesteps = torch.tensor([0.5, 0.5])
    
    outputs = model(input_ids, timesteps=timesteps)
    metrics = compute_infilling_loss(
        outputs["logits"],
        target_ids,
        masked_pos,
        confidence=outputs["confidence"],
        confidence_weight=0.5,
    )
    
    loss = metrics["loss"]
    assert loss.item() > 0
    assert metrics["conf_loss"].item() >= 0
    loss.backward()
    
    assert model.confidence_proj.weight.grad is not None
    assert (model.confidence_proj.weight.grad.abs().sum() > 0).item()
