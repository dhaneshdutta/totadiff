import os
import re
import ast
import json
import random
import hashlib
import argparse
from pathlib import Path
from typing import List, Dict, Set, Optional


def extract_code_candidates(raw_text: str) -> List[str]:
    candidates = []
    text = raw_text.strip()

    if "```" in text:
        blocks = re.findall(r"```(?:python|py)?\n?(.*?)```", text, re.DOTALL)
        for b in blocks:
            b_clean = b.strip()
            if b_clean.startswith("python\n") or b_clean.startswith("py\n"):
                b_clean = b_clean.split("\n", 1)[1].strip()
            if len(b_clean) >= 40:
                candidates.append(b_clean)

    if len(text) >= 40 and not text.startswith("```"):
        candidates.append(text)

    return candidates


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def hash_content(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_from_parquet(
    repo_id: str,
    filename: str,
    max_samples: Optional[int] = None,
    require_ast_valid: bool = True,
    seen_hashes: Optional[Set[str]] = None,
) -> List[str]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    if seen_hashes is None:
        seen_hashes = set()

    local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename)
    docs = []
    table = pq.read_table(local_path)
    col_names = table.column_names

    target_col = None
    for c in ["output", "code", "content", "text"]:
        if c in col_names:
            target_col = c
            break

    if not target_col:
        return docs

    col_data = table[target_col]
    n_rows = table.num_rows

    for i in range(n_rows):
        val = col_data[i].as_py()
        if not val or not isinstance(val, str):
            continue

        candidates = extract_code_candidates(val)
        for cand in candidates:
            if len(cand) < 40 or len(cand) > 25000:
                continue
            if require_ast_valid and not is_valid_python(cand):
                continue
            h = hash_content(cand)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            docs.append(cand)
            if max_samples and len(docs) >= max_samples:
                break
        if max_samples and len(docs) >= max_samples:
            break

    return docs


def extract_from_hf_repo(
    repo_id: str,
    filename: Optional[str] = None,
    max_samples: Optional[int] = None,
    require_ast_valid: bool = True,
    seen_hashes: Optional[Set[str]] = None,
) -> List[str]:
    from huggingface_hub import hf_hub_download, HfApi

    if seen_hashes is None:
        seen_hashes = set()

    if not filename:
        api = HfApi()
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        jsonl_files = [f for f in files if f.endswith(".jsonl")]
        json_files = [f for f in files if f.endswith(".json")]
        if jsonl_files:
            filename = jsonl_files[0]
        elif json_files:
            filename = json_files[0]
        else:
            raise ValueError(f"no json found in {repo_id}")

    local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename)
    docs = []
    is_jsonl = filename.endswith(".jsonl")

    if is_jsonl:
        with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                code = (
                    item.get("code")
                    or item.get("output")
                    or item.get("content")
                    or item.get("text", "")
                )
                candidates = extract_code_candidates(code)
                for cand in candidates:
                    if len(cand) < 40 or len(cand) > 25000:
                        continue
                    if require_ast_valid and not is_valid_python(cand):
                        continue
                    h = hash_content(cand)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    docs.append(cand)
                    if max_samples and len(docs) >= max_samples:
                        break
                if max_samples and len(docs) >= max_samples:
                    break
    else:
        with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
            try:
                data = json.load(f)
            except Exception:
                data = []
        for item in data:
            if not isinstance(item, dict):
                continue
            code = (
                item.get("code")
                or item.get("output")
                or item.get("content")
                or item.get("text", "")
            )
            candidates = extract_code_candidates(code)
            for cand in candidates:
                if len(cand) < 40 or len(cand) > 25000:
                    continue
                if require_ast_valid and not is_valid_python(cand):
                    continue
                h = hash_content(cand)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                docs.append(cand)
                if max_samples and len(docs) >= max_samples:
                    break
            if max_samples and len(docs) >= max_samples:
                break

    return docs


def extract_from_local_dirs(
    directories: List[str],
    min_chars: int = 40,
    max_chars: int = 25000,
    max_files: Optional[int] = None,
    require_ast_valid: bool = True,
    seen_hashes: Optional[Set[str]] = None,
) -> List[str]:
    if seen_hashes is None:
        seen_hashes = set()

    docs = []
    for d in directories:
        d_path = Path(d)
        if not d_path.exists():
            continue
        for root, _, files in os.walk(d):
            for file in sorted(files):
                if file.endswith(".py"):
                    full_path = os.path.join(root, file)
                    try:
                        sz = os.path.getsize(full_path)
                        if sz < min_chars or sz > 300 * 1024:
                            continue
                        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()
                        if len(content) < min_chars or len(content) > max_chars:
                            continue
                        if require_ast_valid and not is_valid_python(content):
                            continue
                        h = hash_content(content)
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        docs.append(content)
                        if max_files and len(docs) >= max_files:
                            break
                    except Exception:
                        pass
    return docs


def save_dataset_split(
    docs: List[str],
    out_dir: str,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    random.shuffle(docs)

    n_total = len(docs)
    n_val = max(1, int(n_total * val_ratio))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]

    train_path = os.path.join(out_dir, "train.jsonl")
    val_path = os.path.join(out_dir, "val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps({"content": doc}) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for doc in val_docs:
            f.write(json.dumps({"content": doc}) + "\n")

    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_documents": n_total,
            "train_documents": len(train_docs),
            "val_documents": len(val_docs),
            "val_ratio": val_ratio,
        }, f, indent=2)

    return {"train_path": train_path, "val_path": val_path}


def prepare_curated_dataset(
    out_dir: str = "data",
    val_ratio: float = 0.05,
    target_count: int = 100000,
):
    seen_hashes: Set[str] = set()
    all_docs: List[str] = []

    for fname in [os.path.join(out_dir, "train.jsonl"), os.path.join(out_dir, "val.jsonl")]:
        if os.path.exists(fname):
            with open(fname, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        c = json.loads(line).get("content", "")
                        if len(c) >= 40 and is_valid_python(c):
                            h = hash_content(c)
                            if h not in seen_hashes:
                                seen_hashes.add(h)
                                all_docs.append(c)
                    except Exception:
                        pass

    tb_docs = extract_from_hf_repo(
        repo_id="TokenBender/code_instructions_122k_alpaca_style",
        filename="code_instructions_120k.json",
        require_ast_valid=True,
        seen_hashes=seen_hashes,
    )
    all_docs.extend(tb_docs)

    ca_docs = extract_from_hf_repo(
        repo_id="sahil2801/CodeAlpaca-20k",
        filename="code_alpaca_20k.json",
        require_ast_valid=True,
        seen_hashes=seen_hashes,
    )
    all_docs.extend(ca_docs)

    try:
        it_docs = extract_from_parquet(
            repo_id="iamtarun/python_code_instructions_18k_alpaca",
            filename="data/train-00000-of-00001-8b6e212f3e1ece96.parquet",
            require_ast_valid=True,
            seen_hashes=seen_hashes,
        )
        all_docs.extend(it_docs)
    except Exception:
        pass

    if len(all_docs) < target_count:
        needed = target_count - len(all_docs) + 5000
        try:
            jt_docs = extract_from_parquet(
                repo_id="jtatman/python-code-dataset-500k",
                filename="data/train-00000-of-00002.parquet",
                max_samples=needed,
                require_ast_valid=True,
                seen_hashes=seen_hashes,
            )
            all_docs.extend(jt_docs)
        except Exception:
            pass

    local_dirs = ["/usr/lib/python3.12", "/usr/lib64/python3.12"]
    loc_docs = extract_from_local_dirs(
        directories=local_dirs,
        require_ast_valid=True,
        seen_hashes=seen_hashes,
    )
    all_docs.extend(loc_docs)

    if target_count and len(all_docs) > target_count:
        random.seed(42)
        random.shuffle(all_docs)
        all_docs = all_docs[:target_count]

    save_dataset_split(all_docs, out_dir=out_dir, val_ratio=val_ratio)


def inject_synthetic_typos(text: str, error_rate: float = 0.05) -> str:
    chars = list(text)
    n = len(chars)
    i = 0
    res = []
    while i < n:
        r = random.random()
        if r < error_rate and i + 1 < n and chars[i].isalpha() and chars[i+1].isalpha():
            res.append(chars[i+1])
            res.append(chars[i])
            i += 2
        elif r < error_rate * 1.5 and chars[i] == ' ':
            i += 1
        elif r < error_rate * 1.8 and chars[i].isalpha():
            i += 1
        else:
            res.append(chars[i])
            i += 1
    return "".join(res)


def prepare_writing_dataset(out_dir: str = "data_writing", val_ratio: float = 0.05, target_count: int = 50000):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    docs = []
    seen = set()

    try:
        path = hf_hub_download(repo_id="roneneldan/TinyStories", repo_type="dataset", filename="data/train-00000-of-00004-2d5a3cd5e10034a7.parquet")
        table = pq.read_table(path)
        col = table["text"]
        for item in col:
            text = item.as_py().strip()
            if len(text) >= 60:
                h = hash_content(text)
                if h not in seen:
                    seen.add(h)
                    docs.append(text)
            if len(docs) >= target_count:
                break
    except Exception:
        pass

    if docs:
        save_dataset_split(docs, out_dir=out_dir, val_ratio=val_ratio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--writing", action="store_true")
    parser.add_argument("--target-samples", type=int, default=100000)
    parser.add_argument("--val-split", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    if args.writing:
        prepare_writing_dataset(out_dir=args.out_dir if args.out_dir != "data" else "data_writing", val_ratio=args.val_split, target_count=args.target_samples)
    elif args.all:
        prepare_curated_dataset(out_dir=args.out_dir, val_ratio=args.val_split, target_count=args.target_samples)
    else:
        print("use --all or --writing")


if __name__ == "__main__":
    main()
