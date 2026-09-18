import pytest
from totadiff.completer.engine import Completer
from totadiff.model.config import TotaDiffConfig


def test_completer_complete():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    completer = Completer(config=config, device="cpu")
    
    res = completer.complete(
        prefix="def add(a, b):\n    ",
        suffix="\n    return c",
        max_tokens=16,
        num_steps=2,
        return_trajectory=True,
    )
    
    assert isinstance(res["completion"], str)
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["latency_ms"] > 0
    assert res["tokens_per_sec"] > 0
    assert len(res["trajectory"]) == 3


def test_completer_load_tota(tmp_path):
    from totadiff.model.architecture import SimpleDiffusionAttentionNetwork
    from totadiff.model.export import export_to_tota
    from totadiff.model.tokenizer import get_default_tokenizer
    
    tok = get_default_tokenizer()
    cfg = TotaDiffConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    model = SimpleDiffusionAttentionNetwork(cfg)
    tota_file = str(tmp_path / "model.tota")
    export_to_tota(model, tota_file, bits=4, group_size=32)
    
    completer = Completer(checkpoint_path=tota_file, device="cpu")
    res = completer.complete(
        prefix="import os\n",
        max_tokens=8,
        num_steps=2,
    )
    assert isinstance(res["completion"], str)
    assert 0.0 <= res["confidence"] <= 1.0


def test_completer_smart_compose():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    completer = Completer(config=config, device="cpu")
    res = completer.smart_compose(
        prefix="The project timeline is ",
        max_tokens=8,
        num_steps=2,
    )
    assert isinstance(res["completion"], str)
    assert 0.0 <= res["confidence"] <= 1.0


def test_completer_fill_blanks():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    completer = Completer(config=config, device="cpu")
    res = completer.fill_blanks(
        template="Hello [MASK] world",
        tokens_per_blank=4,
        num_steps=2,
    )
    assert "filled_text" in res
    assert "infilled_span" in res
    assert isinstance(res["filled_text"], str)


def test_completer_denoise_text():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    completer = Completer(config=config, device="cpu")
    res = completer.denoise_text(
        text="Hello ~wrold~ test",
        num_steps=2,
    )
    assert "filled_text" in res or "denoised_text" in res


def test_completer_model_info():
    config = TotaDiffConfig(
        vocab_size=256,
        d_model=64,
        attn_dim=64,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        max_seq_len=128,
    )
    completer = Completer(config=config, device="cpu")
    info = completer.get_model_info()
    assert info["parameters_total"] > 0
    assert "device" in info
    assert "config" in info

