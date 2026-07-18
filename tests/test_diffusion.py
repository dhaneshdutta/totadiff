import torch
import pytest
from totadiff.model.config import TotaDiffConfig
from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
from totadiff.model.diffusion import (
    get_alpha_t,
    sample_infilling_noise,
    compute_infilling_loss,
    DiffusionInfiller,
)


def test_noise_schedule():
    t_clean = torch.tensor([0.0])
    t_mask = torch.tensor([1.0])
    t_mid = torch.tensor([0.5])
    
    alpha_clean = get_alpha_t(t_clean, "cosine")
    alpha_mask = get_alpha_t(t_mask, "cosine")
    alpha_mid = get_alpha_t(t_mid, "cosine")
    
    assert torch.allclose(alpha_clean, torch.tensor([1.0]), atol=1e-3)
    assert torch.allclose(alpha_mask, torch.tensor([0.0]), atol=1e-3)
    assert 0.0 < alpha_mid.item() < 1.0


def test_infilling_noise_forward():
    B, T = 2, 20
    input_ids = torch.arange(10, 10 + T).repeat(B, 1)
    span_mask = torch.zeros(B, T, dtype=torch.bool)
    span_mask[:, 5:15] = True
    timesteps = torch.tensor([0.9, 0.9])
    mask_token_id = 1
    
    noisy_ids, is_masked = sample_infilling_noise(
        input_ids=input_ids,
        mask_span_mask=span_mask,
        timesteps=timesteps,
        mask_token_id=mask_token_id,
        schedule="cosine",
    )
    
    assert torch.equal(noisy_ids[:, :5], input_ids[:, :5])
    assert torch.equal(noisy_ids[:, 15:], input_ids[:, 15:])
    assert is_masked[:, 5:15].any()
    assert (noisy_ids[is_masked] == mask_token_id).all()


def test_infilling_sampler():
    config = TotaDiffConfig(
        vocab_size=128,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=64,
        mask_token_id=1,
    )
    model = SimpleDiffusionAttentionNetwork(config)
    infiller = DiffusionInfiller(model, config)
    
    prefix = torch.randint(10, 50, (1, 8))
    suffix = torch.randint(10, 50, (1, 6))
    
    res = infiller.complete(
        prefix_ids=prefix,
        suffix_ids=suffix,
        infill_len=12,
        num_steps=2,
        return_trajectory=True,
    )
    
    assert res["completion_ids"].shape == (1, 12)
    assert res["confidence"].shape == (1,)
    assert len(res["trajectory"]) == 3


def test_infilling_sampler_refine_and_early_exit():
    config = TotaDiffConfig(
        vocab_size=128,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=64,
        mask_token_id=1,
    )
    model = SimpleDiffusionAttentionNetwork(config)
    infiller = DiffusionInfiller(model, config)
    
    prefix = torch.randint(10, 50, (1, 8))
    suffix = torch.randint(10, 50, (1, 6))
    
    res = infiller.complete(
        prefix_ids=prefix,
        suffix_ids=suffix,
        infill_len=8,
        num_steps=4,
        refine=True,
        early_stop_threshold=0.0,
    )
    assert "steps_taken" in res
    assert res["steps_taken"] <= 4
    assert res["completion_ids"].shape == (1, 8)
