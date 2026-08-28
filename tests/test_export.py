import os
import tempfile
import pytest
import torch

from totadiff.model.config import PRESETS
from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
from totadiff.model.export import export_to_tota, load_tota_checkpoint


def test_export_and_load_tota():
    config = PRESETS["tiny"]
    config.d_model = 64
    config.attn_dim = 64
    config.intermediate_dim = 128
    config.num_heads = 4
    config.num_kv_heads = 2
    config.num_layers = 2
    config.vocab_size = 256
    config.max_seq_len = 64

    model = SimpleDiffusionAttentionNetwork(config)
    model.eval()

    with tempfile.NamedTemporaryFile(suffix=".tota", delete=False) as f:
        tmp_path = f.name

    try:
        export_to_tota(model, tmp_path, bits=4, group_size=32)
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 0

        ckpt = load_tota_checkpoint(tmp_path, device=torch.device("cpu"))
        assert ckpt["config"].mlp_type == "swiglu"
        assert ckpt["config"].d_model == 64
        assert len(ckpt["model_state_dict"]) > 0

        model2 = SimpleDiffusionAttentionNetwork(ckpt["config"])
        model2.load_state_dict(ckpt["model_state_dict"])
        model2.eval()

        dummy_input = torch.randint(0, 256, (1, 16))
        dummy_t = torch.tensor([0.5])
        out = model2(dummy_input, timesteps=dummy_t)
        assert out["logits"].shape == (1, 16, 256)
        assert out["confidence"].shape == (1, 16)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

