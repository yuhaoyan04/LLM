#!/usr/bin/env python3
"""Inspect packed dataset: verify shape, decode samples, check token IDs."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_tokenizer(tokenizer_dir: str):
    """Load tokenizer from directory."""
    from tokenizers import Tokenizer
    tok_path = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {tokenizer_dir}")
    return Tokenizer.from_file(str(tok_path))


def load_sample_index(sample_index_path: str) -> dict:
    """Load sample index and return {sample_id: entry}."""
    index = {}
    with open(sample_index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            index[entry.get("sample_id", -1)] = entry
    return index


def main():
    parser = argparse.ArgumentParser(description="Inspect packed training dataset")
    parser.add_argument("--packed-file", required=True, help="Path to packed .bin file")
    parser.add_argument("--sample-index", default=None, help="Path to packed_sample_index.jsonl")
    parser.add_argument("--tokenizer-dir", required=True, help="Path to tokenizer directory")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    packed_path = Path(args.packed_file)
    if not packed_path.exists():
        print(f"Error: packed file not found: {packed_path}")
        sys.exit(1)

    # Load tokenizer
    try:
        tokenizer = load_tokenizer(args.tokenizer_dir)
        vocab_size = tokenizer.get_vocab_size()
        print(f"Tokenizer loaded: vocab_size={vocab_size}")
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        sys.exit(1)

    # Load sample index if available
    sample_index: dict = {}
    if args.sample_index:
        sample_index = load_sample_index(args.sample_index)
        print(f"Sample index loaded: {len(sample_index)} entries")

    # Load .bin via memmap
    total_tokens = packed_path.stat().st_size // 4
    n_samples = total_tokens // args.seq_len
    print(f"\nPacked file: {packed_path}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Seq length: {args.seq_len}")
    print(f"  Total samples: {n_samples:,}")
    print(f"  Remainder: {total_tokens % args.seq_len}")

    if n_samples == 0:
        print("No complete samples found!")
        sys.exit(1)

    mm = np.memmap(str(packed_path), dtype=np.uint32, mode="r", shape=(total_tokens,))

    # Check overall stats
    print(f"\n  Token ID range: min={mm.min()}, max={mm.max()}")
    max_allowed = vocab_size - 1
    out_of_range = (mm > max_allowed).sum()
    print(f"  Tokens > vocab_size-1 ({max_allowed}): {out_of_range}")
    if out_of_range > 0:
        print(f"  WARNING: {out_of_range} tokens exceed vocab size!")

    # Check EOS presence
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0
    print(f"  EOS token ID: {eos_id}")

    # Inspect samples
    inspect_count = min(args.num_samples, n_samples)
    print(f"\n{'='*70}")
    print(f"  Inspecting {inspect_count} sample(s)...")
    print(f"{'='*70}")

    for i in range(inspect_count):
        start = i * args.seq_len
        end = start + args.seq_len
        sample = mm[start:end].copy()

        eos_count = int((sample == eos_id).sum())
        print(f"\n  sample_id={i} shape=({len(sample)},) min_id={sample.min()} max_id={sample.max()} eos_count={eos_count}")

        # Decode preview
        try:
            decoded = tokenizer.decode(sample.tolist())
            preview = decoded[:200].replace("\n", "\\n")
            # Handle Windows console encoding
            try:
                print(f"  decoded preview: {preview}...")
            except UnicodeEncodeError:
                print(f"  decoded preview: (unicode chars, len={len(decoded)})")
        except Exception as e:
            print(f"  decode error: {e}")

        # Check sample index entry
        if i in sample_index:
            entry = sample_index[i]
            print(f"  index: domain={entry.get('data_domain', '?')}, file={Path(entry.get('packed_file', '')).name}")

        # Token distribution
        unique = len(set(sample.tolist()))
        print(f"  unique tokens: {unique}/{args.seq_len}")

    mm._mmap.close()
    print(f"\n{'='*70}")
    print("  Inspection complete.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()