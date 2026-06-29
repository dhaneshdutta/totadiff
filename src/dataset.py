import os
import urllib.request
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast

data_dir = "data"
data_url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
data_path = os.path.join(data_dir, "TinyStories-valid.txt")
tok_path = "bpe_tokenizer.json"

def download_data():
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    if not os.path.exists(data_path):
        urllib.request.urlretrieve(data_url, data_path)

def get_tokenizer(vocab_size=8192):
    if os.path.exists(tok_path):
        return PreTrainedTokenizerFast(
            tokenizer_file=tok_path,
            bos_token="[CLS]",
            eos_token="[SEP]",
            unk_token="[UNK]",
            pad_token="[PAD]",
            mask_token="[MASK]"
        )
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
    )
    tok.train([data_path], trainer)
    tok.save(tok_path)
    return PreTrainedTokenizerFast(
        tokenizer_file=tok_path,
        bos_token="[CLS]",
        eos_token="[SEP]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        mask_token="[MASK]"
    )

class StoriesDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=128):
        self.tokenizer = tokenizer
        self.max_len = max_len
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        raw = text.split("\n\n")
        self.stories = [s.strip() for s in raw if len(s.strip()) > 50]

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):
        story = f"[CLS] {self.stories[idx]} [SEP]"
        enc = self.tokenizer(
            story,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0)
        }
