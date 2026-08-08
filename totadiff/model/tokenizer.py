import os
from typing import List, Union, Optional, Tuple, Dict, Any, Iterable

PAD_TOKEN = "<pad>"
MASK_TOKEN = "[MASK]"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
CURSOR_TOKEN = "[CURSOR]"
FIM_PREFIX_TOKEN = "<fim_prefix>"
FIM_SUFFIX_TOKEN = "<fim_suffix>"
FIM_MIDDLE_TOKEN = "<fim_middle>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    MASK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    CURSOR_TOKEN,
    FIM_PREFIX_TOKEN,
    FIM_SUFFIX_TOKEN,
    FIM_MIDDLE_TOKEN,
]

PAD_ID = 0
MASK_ID = 1
BOS_ID = 2
EOS_ID = 3
CURSOR_ID = 4
PREFIX_ID = 5
SUFFIX_ID = 6
INFILL_ID = 7

BASE_CODE_SEEDS = [
    "    ", "        ", "            ", "  ", "\t",
    "def ", "class ", "return ", "import ", "from ", "async ", "await ", "yield ",
    "if ", "elif ", "else:", "for ", "while ", "try:", "except ", "finally:", "with ",
    "raise ", "assert ", "pass", "None", "True", "False", "self", "cls",
    "lambda ", "in ", "is ", "not ", "and ", "or ", "global ", "nonlocal ",
    "__init__", "__str__", "__repr__", "__call__", "__len__", "__getitem__",
    "int", "str", "float", "bool", "list", "dict", "set", "tuple", "Optional", "Union", "Any", "List", "Dict",
    "function ", "const ", "let ", "var ", "export ", "default ", "interface ", "type ",
    "new ", "this", "typeof ", "instanceof ", "catch ", "throw ", "Promise",
    "console.log", "setTimeout", "document", "window", "null", "undefined",
    "=>", "===", "!==", "&&", "||", "??", "?.",
    "fn ", "pub ", "struct ", "impl ", "enum ", "match ", "mut ", "ref ", "crate ",
    "func ", "package ", "go ", "defer ", "chan ", "select ",
    "namespace ", "template ", "typename ", "constexpr ", "auto ", "public:", "private:",
    " = ", " == ", " != ", " <= ", " >= ", " += ", " -= ", " *= ", " /= ",
    " -> ", " => ", "::", "...", "/*", "*/", "// ", "# ",
]


class TotaDiffTokenizer:
    def __init__(
        self,
        model_path: Optional[str] = None,
        vocab_size: int = 8192,
    ):
        self.vocab_size = vocab_size
        self.special_tokens = SPECIAL_TOKENS
        self.special_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}
        self._num_special = len(SPECIAL_TOKENS)

        self.hf_tokenizer = None
        self.sp = None

        if model_path and os.path.exists(model_path):
            if model_path.endswith(".json") or os.path.isdir(model_path):
                try:
                    from tokenizers import Tokenizer
                    json_file = model_path if model_path.endswith(".json") else os.path.join(model_path, "tokenizer.json")
                    if os.path.exists(json_file):
                        self.hf_tokenizer = Tokenizer.from_file(json_file)
                        self.vocab_size = self.hf_tokenizer.get_vocab_size()
                except Exception:
                    self.hf_tokenizer = None
            elif model_path.endswith(".spm") or model_path.endswith(".model"):
                try:
                    import sentencepiece as spm
                    self.sp = spm.SentencePieceProcessor()
                    self.sp.Load(model_path)
                    self.vocab_size = self.sp.GetPieceSize()
                except Exception:
                    self.sp = None

        if self.hf_tokenizer is None and self.sp is None:
            default_json = os.path.join(os.path.dirname(__file__), "tokenizer.json")
            if os.path.exists(default_json):
                try:
                    from tokenizers import Tokenizer
                    self.hf_tokenizer = Tokenizer.from_file(default_json)
                    self.vocab_size = self.hf_tokenizer.get_vocab_size()
                except Exception:
                    pass

    @property
    def pad_token_id(self) -> int:
        return PAD_ID

    @property
    def mask_token_id(self) -> int:
        return MASK_ID

    @property
    def bos_token_id(self) -> int:
        return BOS_ID

    @property
    def eos_token_id(self) -> int:
        return EOS_ID

    @property
    def cursor_token_id(self) -> int:
        return CURSOR_ID

    @property
    def fim_prefix_id(self) -> int:
        return PREFIX_ID

    @property
    def fim_suffix_id(self) -> int:
        return SUFFIX_ID

    @property
    def fim_middle_id(self) -> int:
        return INFILL_ID

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []

        if self.hf_tokenizer is not None:
            encoded = self.hf_tokenizer.encode(text)
            ids = encoded.ids
            if add_special_tokens:
                ids = [BOS_ID] + ids + [EOS_ID]
            return ids

        if self.sp is not None:
            ids = self.sp.Encode(text, out_type=int)
            if add_special_tokens:
                ids = [BOS_ID] + ids + [EOS_ID]
            return ids

        # byte fallback
        byte_data = text.encode("utf-8", errors="replace")
        ids = [self._num_special + b for b in byte_data]
        if add_special_tokens:
            ids = [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: Union[List[int], Tuple[int, ...]], skip_special_tokens: bool = True) -> str:
        if not ids:
            return ""

        if self.hf_tokenizer is not None:
            if skip_special_tokens:
                clean_ids = [i for i in ids if i not in (PAD_ID, MASK_ID, CURSOR_ID, PREFIX_ID, SUFFIX_ID, INFILL_ID)]
            else:
                clean_ids = list(ids)
            return self.hf_tokenizer.decode(clean_ids, skip_special_tokens=skip_special_tokens)

        if self.sp is not None:
            clean_ids = [i for i in ids if i not in (PAD_ID, MASK_ID, CURSOR_ID, PREFIX_ID, SUFFIX_ID, INFILL_ID)]
            return self.sp.Decode(clean_ids)

        byte_list = []
        for i in ids:
            if skip_special_tokens and i in self.id_to_special:
                continue
            if self._num_special <= i < (self._num_special + 256):
                byte_list.append(i - self._num_special)
            elif i < self.vocab_size:
                byte_list.append((i - self._num_special) % 256)

        return bytes(byte_list).decode("utf-8", errors="replace")

    def format_fim(self, prefix: str, suffix: str, mask_len: int) -> List[int]:
        prefix_ids = self.encode(prefix)
        suffix_ids = self.encode(suffix)
        return (
            [PREFIX_ID]
            + prefix_ids
            + [SUFFIX_ID]
            + suffix_ids
            + [INFILL_ID]
            + [MASK_ID] * mask_len
        )

    def train_from_iterator(
        self,
        texts: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        save_path: Optional[str] = None,
    ) -> "TotaDiffTokenizer":
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

        bpe_model = models.BPE()
        tok = Tokenizer(bpe_model)
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        def combined_iter():
            for seed in BASE_CODE_SEEDS:
                yield seed
            for t in texts:
                yield t

        tok.train_from_iterator(combined_iter(), trainer=trainer)
        self.hf_tokenizer = tok
        self.vocab_size = tok.get_vocab_size()

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            tok.save(save_path)

        return self

    def train_from_files(
        self,
        file_paths: List[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        save_path: Optional[str] = None,
    ) -> "TotaDiffTokenizer":
        def file_line_iter():
            for p in file_paths:
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            if line.strip():
                                yield line
                except Exception:
                    pass
        return self.train_from_iterator(file_line_iter(), vocab_size=vocab_size, min_frequency=min_frequency, save_path=save_path)

    def save(self, path: str):
        if self.hf_tokenizer is not None:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.hf_tokenizer.save(path)

    def __call__(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, Any]:
        import torch
        if isinstance(texts, str):
            texts = [texts]

        all_ids = [self.encode(t) for t in texts]
        max_len = max(len(seq) for seq in all_ids) if all_ids else 1
        if max_length is not None:
            max_len = max_length

        padded_ids = []
        attention_masks = []

        for seq in all_ids:
            if truncation and len(seq) > max_len:
                seq = seq[:max_len]
            pad_len = max_len - len(seq)
            if padding and pad_len > 0:
                padded = seq + [PAD_ID] * pad_len
                mask = [1] * len(seq) + [0] * pad_len
            else:
                padded = seq
                mask = [1] * len(seq)
            padded_ids.append(padded)
            attention_masks.append(mask)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.bool),
        }


def get_default_tokenizer() -> TotaDiffTokenizer:
    tok_path = os.path.join(os.path.dirname(__file__), "tokenizer.json")
    if os.path.exists(tok_path):
        return TotaDiffTokenizer(model_path=tok_path)

    tok = TotaDiffTokenizer(vocab_size=8192)
    tok.train_from_iterator([], vocab_size=8192, save_path=tok_path)
    return tok
