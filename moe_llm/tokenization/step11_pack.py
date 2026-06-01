"""Step 11: Pack tokenized documents into fixed-length training samples.

Reads tokenized .bin files, concatenates documents within each domain,
and packs them into seq_len fixed-length uint32 arrays.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from moe_llm.tokenization.common import (
    read_bin,
    load_tokenizer_config,
)
from moe_llm.preprocessing.common import write_report, safe_divide

logger = logging.getLogger(__name__)


def run_step11(config: dict, overwrite: bool = False, log_every: int = 100) -> dict:
    """Execute Step 11: pack tokenized docs into fixed-length training samples.

    Returns summary report dict.
    """
    cfg = config["step11_packing"]
    paths = config["paths"]

    manifests_dir = Path(paths.get("manifests_dir", "manifests"))
    output_dir = Path(paths["output_dir"]) / cfg["output_dir"]
    reports_dir = Path(paths["reports_dir"])

    # Input: filter-kept manifest
    kept_manifest_path = manifests_dir / "token_filter_kept.jsonl"
    sample_index_path = manifests_dir / "packed_sample_index.jsonl"
    report_path = reports_dir / "pack_summary.json"

    # If no filter manifest, fall back to full token manifest
    if not kept_manifest_path.exists():
        kept_manifest_path = manifests_dir / "token_manifest.jsonl"
        logger.info("Using full token manifest (no filter manifest found)")

    if not kept_manifest_path.exists():
        logger.error(f"Manifest not found: {kept_manifest_path}")
        return {"step": "step11_packing", "status": "error", "error": "manifest missing"}

    # Check resume
    if sample_index_path.exists() and not overwrite:
        logger.info("Step 11 sample index exists, skipping (use --overwrite to re-run)")
        return {"step": "step11_packing", "status": "skipped"}

    seq_len = cfg.get("seq_len", 4096)
    shard_max_samples = cfg.get("shard_max_samples", 100000)
    drop_last = cfg.get("drop_last", True)

    # Base dir for resolving relative bin_file paths
    tokenized_dir = Path(paths["output_dir"]) / config["step9_tokenize"]["output_dir"]

    logger.info(f"Step 11: seq_len={seq_len}, shard_max_samples={shard_max_samples}")

    # Group docs by domain
    domain_docs: Dict[str, List[dict]] = defaultdict(list)
    with open(kept_manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            domain = rec.get("data_domain", "unknown")
            domain_docs[domain].append(rec)

    logger.info(f"Loaded {sum(len(v) for v in domain_docs.values())} docs across {len(domain_docs)} domains")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear sample index
    sample_index_path.parent.mkdir(parents=True, exist_ok=True)
    if sample_index_path.exists():
        sample_index_path.unlink()

    total_samples = 0
    total_tokens = 0
    total_dropped = 0
    domain_stats: Dict[str, dict] = {}
    sample_id_counter = 0

    import numpy as np

    for domain, docs in sorted(domain_docs.items()):
        logger.info(f"Packing domain: {domain} ({len(docs)} docs)")

        sample_id_in_file = 0
        shard_idx = 0
        buf: List[int] = []  # streaming buffer, max 2 * seq_len tokens
        domain_samples = 0
        domain_tokens = 0
        domain_dropped = 0

        def _emit_samples():
            nonlocal sample_id_in_file, shard_idx, domain_samples, domain_tokens, domain_dropped, sample_id_counter, total_samples, total_tokens

            # Emit complete samples from buffer
            while len(buf) >= seq_len:
                sample = buf[:seq_len]
                del buf[:seq_len]

                if sample_id_in_file >= shard_max_samples:
                    shard_idx += 1
                    sample_id_in_file = 0

                shard_name = f"train_{domain}_{shard_idx:06d}"
                bin_path = output_dir / f"{shard_name}.bin"

                if sample_id_in_file == 0 and bin_path.exists():
                    bin_path.unlink()

                arr = np.array(sample, dtype=np.uint32)
                with open(bin_path, "ab") as bf:
                    arr.tofile(bf)

                sample_entry = {
                    "sample_id": sample_id_counter,
                    "data_domain": domain,
                    "packed_file": bin_path.as_posix(),
                    "sample_offset": sample_id_in_file * seq_len,
                    "seq_len": seq_len,
                    "num_tokens": seq_len,
                    "source_docs": [],
                    "tokenizer_version": "tokenizer_v1",
                }

                with open(sample_index_path, "a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sample_entry, ensure_ascii=False) + "\n")

                sample_id_counter += 1
                sample_id_in_file += 1
                domain_samples += 1
                domain_tokens += seq_len
                total_samples += 1
                total_tokens += seq_len

                if total_samples % log_every == 0:
                    logger.info(f"  packed {total_samples:,} samples...")

        for doc in docs:
            bin_file = doc.get("bin_file", "")
            token_offset = doc.get("token_offset", 0)
            num_tokens = doc.get("num_tokens", 0)

            bin_path = Path(bin_file)
            if not bin_path.is_absolute():
                bin_path = tokenized_dir / bin_file

            if not bin_path.exists():
                logger.debug(f"Bin file not found: {bin_path}, skipping doc {doc.get('doc_id', '?')}")
                continue

            try:
                tokens = read_bin(bin_path, token_offset, num_tokens)
                buf.extend(tokens.tolist())
                # Emit samples as soon as we have enough tokens
                _emit_samples()
                # Cap buffer size to prevent OOM from a single huge doc
                if len(buf) > 2 * seq_len:
                    domain_dropped += len(buf) - 2 * seq_len
                    buf = buf[:2 * seq_len]
            except Exception as e:
                logger.warning(f"Error reading {bin_path}: {e}")
                continue

        # Dropped remainder in buffer (tail tokens that don't fill a whole sample)
        domain_dropped += len(buf)

        domain_stats[domain] = {
            "samples": domain_samples,
            "tokens": domain_tokens,
            "dropped_tail_tokens": domain_dropped,
        }
        total_dropped += domain_dropped

    report = {
        "step": "step11_packing",
        "status": "complete",
        "seq_len": seq_len,
        "total_samples": total_samples,
        "total_tokens": total_tokens,
        "dropped_tail_tokens": total_dropped,
        "by_domain": domain_stats,
        "sample_index_path": sample_index_path.as_posix(),
    }

    write_report(report, report_path)
    logger.info(
        f"Step 11 complete: {total_samples:,} samples, "
        f"{total_tokens:,} tokens, {total_dropped:,} dropped tail"
    )
    return report