"""
Run 4 data: tokenise ~15B fresh FineWeb-Edu tokens into shards that train.py reads with
train_files="train_*.bin" (see dataset.load_tokens).

$ python prepare_fineweb_shards.py --drive-dir /content/drive/MyDrive/nanogpt_data/fineweb15b \
      --old-val /content/drive/MyDrive/nanogpt_data/fineweb/val.bin

What is different from prepare_fineweb.py (which stays as it was, to reproduce runs 1-3):
- Source is the sample/100BT subset: sample/10BT (~10B tokens) cannot supply 15B.
- One shard per source parquet file (train_0000.bin, train_0001.bin, ...), each written under a
  .tmp name, flushed + fsync'ed, then renamed. manifest.json records every finished shard, so a
  rerun skips them: a dropped runtime loses at most the shard in progress.
- With --drive-dir every finished shard is copied to Drive at once (size verified) and the local
  copy deleted, so the Colab disk never has to hold all 30 GB.
- Validation reuses runs 1-3's val.bin byte for byte, so val losses stay comparable. Its documents
  are rebuilt by re-streaming sample/10BT exactly the way prepare_fineweb.py did (checked against
  the old file) and their ids are excluded from the train shards, in case sample/100BT also
  contains them.
"""

import argparse
import json
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tiktoken
from huggingface_hub import HfApi, hf_hub_download

# ---------------------------------------------------------------- settings
DATASET = "HuggingFaceFW/fineweb-edu"
TRAIN_SAMPLE = "sample/100BT"  # source of the train shards
VAL_SAMPLE = "sample/10BT"  # where runs 1-3's val.bin came from (its first 10M tokens)
TRAIN_TOKENS = 15_000_000_000  # ~30 GB of uint16
VAL_TOKENS = 10_000_000  # must equal prepare_fineweb.py's, to rebuild the same val documents
OUT_DIR = Path(__file__).resolve().parent / "data" / "fineweb15b"
NUM_PROCS = max(1, (os.cpu_count() or 2) - 1)

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # 50256, <|endoftext|>
# uint16 holds ids up to 65535; numpy would silently wrap larger ones (a bigger tokenizer needs uint32)
assert enc.max_token_value < 2**16


def safe_data_files(sample_dir):
    """The sample's parquet files in name order, without those Hugging Face's malware scan flagged unsafe
    (same rule as prepare_fineweb.safe_data_files). Returns (files, skipped)."""
    files = sorted(
        (f for f in HfApi().list_repo_tree(DATASET, repo_type="dataset", path_in_repo=sample_dir, expand=True)
         if f.path.endswith(".parquet")),
        key=lambda f: f.path,
    )
    unsafe = [f.path for f in files if f.security is not None and f.security.get("status") == "unsafe"]
    return [f.path for f in files if f.path not in unsafe], unsafe


def tokenize(text):
    """GPT-2 token ids of one document as uint16, with <|endoftext|> in front (runs in the workers)."""
    return np.array([EOT] + enc.encode_ordinary(text), dtype=np.uint16)


def tokenize_with_id(row):
    """(doc id, tokens) for one (id, text) row; keeps the id attached through the pool."""
    return row[0], tokenize(row[1])


def write_json(path, obj):
    """Write JSON atomically, so a crash never leaves a half-written manifest."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def rebuild_val_ids(old_val):
    """Ids of the documents in runs 1-3's val.bin: stream VAL_SAMPLE in prepare_fineweb.py's order and take
    documents until VAL_TOKENS. If old_val is given, the re-tokenised bytes must equal it exactly.

    Every call that stops reading early gets its own Pool: imap's feeder thread keeps pulling the input
    generator in the background, and only leaving the `with` (terminate) stops it."""
    from datasets import load_dataset

    data_files, _ = safe_data_files(VAL_SAMPLE)
    stream = load_dataset(DATASET, data_files=data_files, split="train", streaming=True)
    rows = ((row["id"], row["text"]) for row in stream)
    ids, parts, written = [], [], 0
    with Pool(NUM_PROCS) as pool:
        for doc_id, tokens in pool.imap(tokenize_with_id, rows, chunksize=64):
            tokens = tokens[: VAL_TOKENS - written]
            ids.append(doc_id)
            parts.append(tokens)
            written += len(tokens)
            if written == VAL_TOKENS:
                break
    rebuilt = np.concatenate(parts)
    if old_val is not None:
        old = np.fromfile(old_val, dtype=np.uint16)
        if not np.array_equal(old, rebuilt):
            raise RuntimeError(
                f"re-streamed val tokens differ from {old_val}: the old val documents cannot be identified, "
                "so they cannot be excluded from train. Has the dataset on the Hub changed?"
            )
        print(f"val.bin rebuilt byte for byte from {len(ids):,} {VAL_SAMPLE} documents")
    return ids, rebuilt


def write_shard(path, parquet_path, excluded, budget):
    """Tokenise one parquet file into path (at most budget tokens). Returns (tokens, docs, excluded docs)."""
    import pyarrow.parquet as pq

    n_excluded = 0

    def texts():
        nonlocal n_excluded
        for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=1024, columns=["id", "text"]):
            for doc_id, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
                if doc_id in excluded:
                    n_excluded += 1
                    continue
                yield text

    tmp = path.with_name(path.name + ".tmp")
    written, n_docs, t0 = 0, 0, time.time()
    with open(tmp, "wb", buffering=16 * 1024 * 1024) as f, Pool(NUM_PROCS) as pool:
        for tokens in pool.imap(tokenize, texts(), chunksize=64):
            tokens = tokens[: budget - written]
            tokens.tofile(f)
            written += len(tokens)
            n_docs += 1
            if written == budget:
                break
        f.flush()
        os.fsync(f.fileno())  # the bytes are on disk before the rename makes the shard "done"
    os.replace(tmp, path)
    print(f"  {path.name}: {written:,} tokens, {n_docs:,} docs, {n_excluded} val docs skipped, "
          f"{written / (time.time() - t0) / 1e6:.2f}M tok/s")
    return written, n_docs, n_excluded


def copy_verified(src, dst):
    """Copy src to dst through a .tmp name and check the size, so Drive never holds a partial shard."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != src.stat().st_size:
        raise RuntimeError(f"copy of {src} to {tmp} is incomplete")
    os.replace(tmp, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-tokens", type=int, default=TRAIN_TOKENS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR, help="local work folder")
    p.add_argument("--drive-dir", type=Path, default=None,
                   help="durable folder (Google Drive): finished shards are moved here and the manifest kept here")
    p.add_argument("--old-val", type=Path, default=None,
                   help="runs 1-3's val.bin: checked against the rebuilt val documents and copied as the new val.bin")
    p.add_argument("--cache-dir", type=Path, default=None, help="where parquet files are downloaded (default: out-dir/hf)")
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    final = args.drive_dir or out  # where finished shards, val.bin and the manifests live
    final.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or out / "hf"
    manifest_path = final / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"shards": []}
    # a shard counts as done only if the manifest lists it and the file has the recorded size
    for s in manifest["shards"]:
        if (final / s["file"]).stat().st_size != 2 * s["tokens"]:
            raise RuntimeError(f"{final / s['file']} does not match the manifest; delete it and its manifest entry")
    done = {s["source"] for s in manifest["shards"]}
    total = sum(s["tokens"] for s in manifest["shards"])
    print(f"{DATASET} {TRAIN_SAMPLE} -> {final} | target {args.train_tokens:,} train tokens | "
          f"{len(done)} shard(s), {total:,} tokens already done | {NUM_PROCS} tokeniser processes")

    # ---- validation: the old val.bin, and the ids of its documents to keep out of train
    ids_path = final / "val_doc_ids.json"
    if ids_path.exists():
        val_ids = json.loads(ids_path.read_text())
    else:
        val_ids, rebuilt = rebuild_val_ids(args.old_val)
        write_json(ids_path, val_ids)
        if args.old_val is not None:
            copy_verified(args.old_val, final / "val.bin")
        else:
            print("no --old-val given: writing the rebuilt val tokens unchecked")
            rebuilt.tofile(final / "val.bin")
    excluded = set(val_ids)

    # ---- train shards, one per parquet file, until the token target
    files, skipped = safe_data_files(TRAIN_SAMPLE)
    if skipped:
        print(f"skipping {len(skipped)} file(s) flagged unsafe: {skipped}")
    for i, source in enumerate(files):
        if total >= args.train_tokens:
            break
        if source in done:
            continue
        name = f"train_{i:04d}.bin"
        print(f"[{i + 1}/{len(files)}] {source} ({total / args.train_tokens:.0%} of target done)")
        local_parquet = hf_hub_download(DATASET, source, repo_type="dataset", local_dir=cache)
        tokens, docs, n_excl = write_shard(out / name, local_parquet, excluded, args.train_tokens - total)
        os.remove(local_parquet)  # ~2 GB each, never needed again
        if final != out:
            copy_verified(out / name, final / name)
            os.remove(out / name)
        total += tokens
        manifest["shards"].append({"file": name, "source": source, "tokens": tokens, "documents": docs,
                                   "val_docs_excluded": n_excl})
        write_json(manifest_path, manifest)

    if total < args.train_tokens:
        raise RuntimeError(f"{TRAIN_SAMPLE} ran out after {total:,} tokens; {args.train_tokens:,} were wanted")
    info = {
        "dataset": DATASET,
        "train_sample": TRAIN_SAMPLE,
        "val": f"runs 1-3's val.bin: first {VAL_TOKENS:,} tokens of {VAL_SAMPLE}, its {len(val_ids):,} documents excluded from train",
        "skipped_unsafe_files": skipped,
        "tokenizer": "gpt2 (tiktoken), <|endoftext|> before every document",
        "dtype": "uint16",
        "val_tokens": VAL_TOKENS,
        "train_tokens": total,
        "train_documents": sum(s["documents"] for s in manifest["shards"]),
        "train_shards": len(manifest["shards"]),
        "val_docs_excluded_from_train": sum(s["val_docs_excluded"] for s in manifest["shards"]),
    }
    write_json(final / "info.json", info)
    print(f"done: {total:,} train tokens in {len(manifest['shards'])} shards in {final}")


# workers re-import this file under spawn; the guard keeps them from running main() (see prepare_fineweb.py)
if __name__ == "__main__":
    main()
