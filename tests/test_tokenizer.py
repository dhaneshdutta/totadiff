import pytest
from totadiff.model.tokenizer import (
    get_default_tokenizer,
    TotaDiffTokenizer,
    PAD_ID,
    MASK_ID,
    BOS_ID,
    EOS_ID,
    CURSOR_ID,
    PREFIX_ID,
    SUFFIX_ID,
    INFILL_ID,
)


def test_tokenizer_encode_decode():
    tok = get_default_tokenizer()
    code = "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
    ids = tok.encode(code)
    assert len(ids) > 0
    decoded = tok.decode(ids)
    assert decoded == code


def test_tokenizer_special_ids():
    tok = get_default_tokenizer()
    assert tok.pad_token_id == PAD_ID
    assert tok.mask_token_id == MASK_ID
    assert tok.bos_token_id == BOS_ID
    assert tok.eos_token_id == EOS_ID
    assert tok.cursor_token_id == CURSOR_ID
    assert tok.fim_prefix_id == PREFIX_ID
    assert tok.fim_suffix_id == SUFFIX_ID
    assert tok.fim_middle_id == INFILL_ID


def test_tokenizer_format_fim():
    tok = get_default_tokenizer()
    prefix = "def calculate_area(radius):\n    "
    suffix = "\n    return area"
    mask_len = 8
    
    fim_ids = tok.format_fim(prefix, suffix, mask_len)
    assert fim_ids[0] == PREFIX_ID
    assert SUFFIX_ID in fim_ids
    assert INFILL_ID in fim_ids
    assert fim_ids[-mask_len:] == [MASK_ID] * mask_len


def test_tokenizer_batch_call():
    tok = get_default_tokenizer()
    batch = tok(["def foo(): pass", "let x = 10;"], max_length=32, padding=True)
    assert "input_ids" in batch
    assert "attention_mask" in batch
    assert batch["input_ids"].shape == (2, 32)
    assert batch["attention_mask"].shape == (2, 32)

