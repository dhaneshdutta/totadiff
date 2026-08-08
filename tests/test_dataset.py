import pytest
import torch
from totadiff.training.dataset import CodeInfillingDataset, InfillingDataCollator
from totadiff.model.tokenizer import get_default_tokenizer


def test_dataset_and_collator():
    tokenizer = get_default_tokenizer()
    docs = [
        "def hello_world():\n    print('Hello, world!')\n",
        "class Calculator:\n    def add(self, x, y):\n        return x + y\n",
    ]
    dataset = CodeInfillingDataset(docs, tokenizer=tokenizer, max_seq_len=64, min_doc_chars=30)
    assert len(dataset) == 2
    
    collator = InfillingDataCollator(
        tokenizer=tokenizer,
        max_seq_len=64,
        min_mask_len=2,
        max_mask_len=10,
        noise_schedule="cosine",
    )
    
    batch = collator([dataset[0], dataset[1]])
    assert "input_ids" in batch
    assert "target_ids" in batch
    assert "masked_positions" in batch
    assert "timesteps" in batch
    assert batch["input_ids"].shape == batch["target_ids"].shape
    assert batch["masked_positions"].shape == batch["target_ids"].shape
    assert batch["timesteps"].shape == (2,)


def test_dataset_jsonl_and_span_sampling():
    import tempfile, json
    tokenizer = get_default_tokenizer()
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"code": "def foo():\n    return 42\n"}) + "\n")
        f.write(json.dumps({"output": "def bar(x):\n    if x > 0:\n        return x * 2\n    return 0\n"}) + "\n")
        temp_path = f.name
        
    try:
        ds = CodeInfillingDataset(temp_path, tokenizer=tokenizer, min_doc_chars=20)
        assert len(ds) == 2
        assert "def foo" in ds[0]
        assert "def bar" in ds[1]
        
        collator = InfillingDataCollator(tokenizer=tokenizer, max_seq_len=64)
        batch = collator([ds[0], ds[1]])
        assert batch["masked_positions"].any()
    finally:
        import os
        if os.path.exists(temp_path):
            os.remove(temp_path)
