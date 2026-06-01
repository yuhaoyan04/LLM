"""Step 5: Exact Deduplication — hash-based removal of identical records.

Normalizes text, computes SHA256 hash, and keeps only the
highest-quality record for each hash collision.
"""

import hashlib
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

from moe_llm.preprocessing.common import (
    atomic_write_jsonl,
    iter_jsonl_records,
    load_preprocessing_config,
    normalize_for_dedup,
    safe_divide,
    write_report,
)

logger = logging.getLogger(__name__)


def _compute_hash(text: str, domain: str, algorithm: str = "sha256") -> str:
    """Compute normalized text hash for exact dedup."""
    normalized = normalize_for_dedup(text, domain)
    if algorithm == "sha256":
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    elif algorithm == "md5":
        return hashlib.md5(normalized.encode("utf-8")).hexdigest()
    else:
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def run_step5(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 5 exact deduplication. Returns summary report dict.

    Uses a two-pass approach:
      Pass 1: Build hash index with best quality score per hash
      Pass 2: Stream again, output only winners
    """
    cfg = config["step5"]
    paths = config["paths"]
    step4_dir = Path(paths["output_dir"]) / config["step4"]["output_subdir"]
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    input_path = step4_dir / "kept.jsonl"
    kept_path = output_dir / "kept.jsonl"
    duplicates_path = output_dir / "duplicates.jsonl"
    index_path = output_dir / "dedup_index.json"

    if not input_path.exists():
        logger.error(f"Step 4 output not found: {input_path}")
        return {"step": "step5_exact_dedup", "status": "error", "error": "step4 output missing"}

    if kept_path.exists() and not overwrite:
        logger.info(f"Step 5 output exists, skipping")
        kept = sum(1 for _ in open(kept_path, "r", encoding="utf-8"))
        dups = sum(1 for _ in open(duplicates_path, "r", encoding="utf-8")) if duplicates_path.exists() else 0
        return {"step": "step5_exact_dedup", "status": "skipped", "existing_kept": kept, "existing_duplicates": dups}

    algorithm = cfg.get("hash_algorithm", "sha256")

    start_time = datetime.now(timezone.utc)

    # Pass 1: Build hash → best record ID mapping
    logger.info("Step 5 Pass 1: building hash index...")
    hash_index: Dict[str, Tuple[str, float]] = {}  # hash → (best_id, best_score)
    total = 0

    for rec in iter_jsonl_records(input_path):
        text = rec.get("text", "")
        domain = rec.get("data_domain", "")
        h = _compute_hash(text, domain, algorithm)
        score = rec.get("quality_score", 0.0)
        rec_id = rec.get("id", "")

        if h in hash_index:
            _, best_score = hash_index[h]
            if score > best_score:
                hash_index[h] = (rec_id, score)
        else:
            hash_index[h] = (rec_id, score)

        total += 1

    winner_ids: Set[str] = {rid for rid, _ in hash_index.values()}
    duplicate_hashes = total - len(winner_ids)
    logger.info(
        f"Hash index built: {total} records → {len(winner_ids)} unique hashes "
        f"({duplicate_hashes} duplicates found in index)"
    )

    # Save dedup index
    dedup_index = {h: {"winner_id": rid, "best_score": score} for h, (rid, score) in hash_index.items()}
    write_report(dedup_index, index_path)

    # Pass 2: Stream and split
    logger.info("Step 5 Pass 2: splitting kept/duplicates...")
    kept_count = 0
    duplicate_count = 0

    kept_records: List[dict] = []
    duplicate_records: List[dict] = []
    chunk_size = 10000

    # Clear existing
    for p in (kept_path, duplicates_path):
        if p.exists():
            p.unlink()

    def _append_jsonl(records: List[dict], path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush():
        nonlocal kept_count, duplicate_count
        if kept_records:
            _append_jsonl(kept_records, kept_path)
            kept_count += len(kept_records)
            kept_records.clear()
        if duplicate_records:
            _append_jsonl(duplicate_records, duplicates_path)
            duplicate_count += len(duplicate_records)
            duplicate_records.clear()

    for rec in iter_jsonl_records(input_path):
        rec_id = rec.get("id", "")
        if rec_id in winner_ids:
            kept_records.append(rec)
        else:
            duplicate_records.append(rec)

        if len(kept_records) >= chunk_size or len(duplicate_records) >= chunk_size:
            _flush()

    _flush()

    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

    report = {
        "step": "step5_exact_dedup",
        "status": "complete",
        "total_records": total,
        "kept": kept_count,
        "duplicates": duplicate_count,
        "unique_hashes": len(winner_ids),
        "retention_rate": round(safe_divide(kept_count, total), 4),
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(total / elapsed, 1) if elapsed > 0 else 0,
        "kept_path": kept_path.as_posix(),
        "duplicates_path": duplicates_path.as_posix(),
        "index_path": index_path.as_posix(),
    }

    report_path = reports_dir / "step5_exact_dedup_report.json"
    write_report(report, report_path)

    logger.info(
        f"Step 5 complete: {kept_count} kept, {duplicate_count} duplicates "
        f"({safe_divide(kept_count, total):.1%} retention)"
    )
    return report


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step5(cfg)
