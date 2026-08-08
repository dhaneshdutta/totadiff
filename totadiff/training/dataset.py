import os
import random
import json
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Tuple, Dict, Union

from ..model.tokenizer import TotaDiffTokenizer, get_default_tokenizer, PAD_ID, MASK_ID
from ..model.diffusion import sample_infilling_noise


SUPPORTED_EXTENSIONS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".rs", ".cpp", ".c", ".h", ".hpp",
    ".go", ".java", ".json", ".yaml", ".yml", ".md", ".txt", ".sh"
)


class CodeInfillingDataset(Dataset):
    def __init__(
        self,
        data_source: Union[str, List[str]],
        tokenizer: Optional[TotaDiffTokenizer] = None,
        max_seq_len: int = 512,
        min_doc_chars: int = 40,
        max_docs: Optional[int] = None,
    ):
        self.tokenizer = tokenizer or get_default_tokenizer()
        self.max_seq_len = max_seq_len
        self.documents: List[str] = []

        if isinstance(data_source, str):
            if os.path.isdir(data_source):
                self._load_from_directory(data_source, min_doc_chars, max_docs)
            elif os.path.isfile(data_source):
                self._load_from_file(data_source, min_doc_chars, max_docs)
            else:
                self.documents = [data_source]
        elif isinstance(data_source, list):
            for item in data_source:
                if isinstance(item, str):
                    if os.path.isfile(item):
                        self._load_from_file(item, min_doc_chars, max_docs)
                    elif os.path.isdir(item):
                        self._load_from_directory(item, min_doc_chars, max_docs)
                    elif len(item) >= min_doc_chars:
                        self.documents.append(item)

        if max_docs and len(self.documents) > max_docs:
            self.documents = self.documents[:max_docs]

        if len(self.documents) == 0:
            self.documents = [
                "def calculate_fibonacci(n: int) -> int:\n    if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n",
                "def quicksort(arr: list) -> list:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n",
            ]

    def _load_from_directory(self, root_dir: str, min_chars: int, max_docs: Optional[int] = None):
        for root, _, files in os.walk(root_dir):
            for file in sorted(files):
                if any(file.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
                    full_path = os.path.join(root, file)
                    try:
                        if os.path.getsize(full_path) > 500 * 1024:
                            continue
                        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()
                            if len(content) >= min_chars:
                                self.documents.append(content)
                                if max_docs and len(self.documents) >= max_docs:
                                    return
                    except Exception:
                        pass

    def _load_from_file(self, file_path: str, min_chars: int, max_docs: Optional[int] = None):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                if file_path.endswith(".jsonl"):
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        text = (
                            data.get("code")
                            or data.get("content")
                            or data.get("output")
                            or data.get("text", "")
                        )
                        if text.startswith("```"):
                            lines = text.split("\n")
                            if len(lines) > 2 and lines[0].startswith("```") and lines[-1].strip().startswith("```"):
                                text = "\n".join(lines[1:-1])
                        if len(text) >= min_chars:
                            self.documents.append(text)
                            if max_docs and len(self.documents) >= max_docs:
                                return
                elif file_path.endswith(".json"):
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, str) and len(item) >= min_chars:
                                self.documents.append(item)
                            elif isinstance(item, dict):
                                text = item.get("code") or item.get("content") or item.get("output") or item.get("text", "")
                                if len(text) >= min_chars:
                                    self.documents.append(text)
                            if max_docs and len(self.documents) >= max_docs:
                                return
                else:
                    content = f.read()
                    chunks = content.split("\n\n\n")
                    if len(chunks) == 1:
                        chunks = content.split("\n\n")
                    for c in chunks:
                        if len(c) >= min_chars:
                            self.documents.append(c)
                            if max_docs and len(self.documents) >= max_docs:
                                return
        except Exception:
            pass

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, idx: int) -> str:
        return self.documents[idx]


class InfillingDataCollator:
    def __init__(
        self,
        tokenizer: TotaDiffTokenizer,
        max_seq_len: int = 512,
        min_mask_len: int = 1,
        max_mask_len: int = 48,
        noise_schedule: str = "cosine",
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.min_mask_len = min_mask_len
        self.max_mask_len = max_mask_len
        self.noise_schedule = noise_schedule

    def _sample_span(self, seq_len: int, tokens: List[int]) -> Tuple[int, int]:
        if seq_len <= 3:
            return 0, seq_len

        strategy = random.random()
        max_possible_mask = min(self.max_mask_len, max(1, seq_len - 2))

        # cursor at file end
        if strategy < 0.10:
            mask_len = random.randint(self.min_mask_len, max_possible_mask)
            mask_start = max(1, seq_len - mask_len)
            return mask_start, seq_len

        if strategy < 0.60:
            mask_len = random.randint(self.min_mask_len, max_possible_mask)
            max_start = max(0, seq_len - mask_len)
            mask_start = random.randint(0, max_start)
            return mask_start, min(seq_len, mask_start + mask_len)

        short_mask_len = min(random.randint(1, min(16, max_possible_mask)), max_possible_mask)
        max_start = max(0, seq_len - short_mask_len)
        mask_start = random.randint(0, max_start)
        return mask_start, mask_start + short_mask_len

    def __call__(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        batch_clean_ids = []
        batch_span_masks = []
        batch_timesteps = []

        for text in texts:
            tokens = self.tokenizer.encode(text)
            if len(tokens) > self.max_seq_len:
                start = random.randint(0, len(tokens) - self.max_seq_len)
                tokens = tokens[start : start + self.max_seq_len]
            elif len(tokens) < 4:
                tokens = tokens + [self.tokenizer.pad_token_id] * (4 - len(tokens))

            seq_len = len(tokens)
            mask_start, mask_end = self._sample_span(seq_len, tokens)

            span_mask = [False] * seq_len
            for idx in range(mask_start, mask_end):
                span_mask[idx] = True

            batch_clean_ids.append(tokens)
            batch_span_masks.append(span_mask)
            batch_timesteps.append(random.random())

        max_len = max(len(s) for s in batch_clean_ids)
        padded_clean_ids = []
        padded_span_masks = []

        for tokens, span_m in zip(batch_clean_ids, batch_span_masks):
            pad_len = max_len - len(tokens)
            padded_clean_ids.append(tokens + [PAD_ID] * pad_len)
            padded_span_masks.append(span_m + [False] * pad_len)

        clean_tensor = torch.tensor(padded_clean_ids, dtype=torch.long)
        span_tensor = torch.tensor(padded_span_masks, dtype=torch.bool)
        t_tensor = torch.tensor(batch_timesteps, dtype=torch.float32)

        noisy_tensor, masked_pos_tensor = sample_infilling_noise(
            input_ids=clean_tensor,
            mask_span_mask=span_tensor,
            timesteps=t_tensor,
            mask_token_id=MASK_ID,
            schedule=self.noise_schedule,
        )

        return {
            "input_ids": noisy_tensor,
            "target_ids": clean_tensor,
            "masked_positions": masked_pos_tensor,
            "timesteps": t_tensor,
        }
