"""Step 4: Quality Scoring — compute final quality score and bucket records.

Combines text statistics into a weighted quality score, assigns
A/B/C/D buckets, and splits into kept/rejected based on bucket threshold.
"""

import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from moe_llm.preprocessing.common import (
    atomic_write_jsonl,
    iter_jsonl_records,
    load_preprocessing_config,
    safe_divide,
    write_report,
)

logger = logging.getLogger(__name__)


def _compute_quality_score(record: dict, weights: dict) -> float:
    """Compute a weighted quality score from record statistics.

    Components:
      - unique_line_ratio: fraction of lines that are unique
      - ngram_diversity: 1.0 - char_ngrams_repeat_ratio
      - language_score: from source metadata
      - url_penalty: 1.0 - url_density
      - control_char_penalty: 1.0 - control_char_ratio
    """
    score = 0.0
    total_weight = 0.0

    # Unique line ratio
    w = weights.get("unique_line_ratio", 0.25)
    score += record.get("unique_line_ratio", 0.0) * w
    total_weight += w

    # N-gram diversity (inverse of repeat ratio)
    w = weights.get("ngram_diversity", 0.25)
    ngram_diversity = 1.0 - record.get("char_ngrams_repeat_ratio", 0.0)
    score += ngram_diversity * w
    total_weight += w

    # Language score
    w = weights.get("language_score", 0.20)
    lang_score = record.get("language_score", 0.5)
    score += lang_score * w
    total_weight += w

    # URL penalty
    w = weights.get("url_penalty", 0.15)
    url_penalty = 1.0 - min(record.get("url_density", 0.0) * 10, 1.0)  # Scale up density impact
    score += url_penalty * w
    total_weight += w

    # Control character penalty
    w = weights.get("control_char_penalty", 0.15)
    text = record.get("text", "")
    control_count = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", text))
    control_ratio = safe_divide(control_count, max(len(text), 1))
    control_penalty = 1.0 - min(control_ratio * 20, 1.0)
    score += control_penalty * w
    total_weight += w

    # Normalize to [0, 1]
    if total_weight > 0:
        score = max(0.0, min(1.0, score))

    return round(score, 6)


def _get_bucket(score: float, buckets: dict) -> str:
    """Assign score to a quality bucket."""
    for bucket_name, (low, high) in buckets.items():
        if low <= score <= high:
            return bucket_name
    # Edge case: score == 1.0 might not match [0.8, 1.0) style bounds
    for bucket_name, (low, high) in buckets.items():
        if low <= score < high or (score == high == 1.0 and low <= score <= high):
            return bucket_name
    return "D"


def run_step4(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 4 quality scoring. Returns summary report dict."""
    cfg = config["step4"]
    paths = config["paths"]
    step3_dir = Path(paths["output_dir"]) / config["step3"]["output_subdir"]
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    input_path = step3_dir / "kept.jsonl"
    kept_path = output_dir / "kept.jsonl"
    rejected_path = output_dir / "rejected.jsonl"

    if not input_path.exists():
        logger.error(f"Step 3 output not found: {input_path}")
        return {"step": "step4_scoring", "status": "error", "error": "step3 output missing"}

    if kept_path.exists() and not overwrite:
        logger.info(f"Step 4 output exists, skipping")
        kept_count = sum(1 for _ in open(kept_path, "r", encoding="utf-8"))
        rejected_count = sum(1 for _ in open(rejected_path, "r", encoding="utf-8")) if rejected_path.exists() else 0
        return {"step": "step4_scoring", "status": "skipped", "existing_kept": kept_count, "existing_rejected": rejected_count}

    weights = cfg.get("score_weights", {})
    buckets = cfg.get("buckets", {"A": [0.8, 1.0], "B": [0.6, 0.8], "C": [0.4, 0.6], "D": [0.0, 0.4]})
    reject_below = cfg.get("reject_below_bucket", "D")

    logger.info(f"Step 4: scoring with buckets {list(buckets.keys())}, reject below {reject_below}")

    # Order buckets for comparison
    bucket_order = list(buckets.keys())
    reject_threshold_idx = bucket_order.index(reject_below) if reject_below in bucket_order else len(bucket_order)

    start_time = datetime.now(timezone.utc)

    kept_count = 0
    rejected_count = 0
    bucket_counts: Counter = Counter()
    domain_buckets: Dict[str, Counter] = {}

    kept_records: List[dict] = []
    rejected_records: List[dict] = []
    chunk_size = 10000

    # Clear existing
    for p in (kept_path, rejected_path):
        if p.exists():
            p.unlink()

    def _append_jsonl(records: List[dict], path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush():
        nonlocal kept_count, rejected_count
        if kept_records:
            _append_jsonl(kept_records, kept_path)
            kept_count += len(kept_records)
            kept_records.clear()
        if rejected_records:
            _append_jsonl(rejected_records, rejected_path)
            rejected_count += len(rejected_records)
            rejected_records.clear()

    for rec in iter_jsonl_records(input_path):
        score = _compute_quality_score(rec, weights)
        bucket = _get_bucket(score, buckets)

        rec["quality_score"] = score
        rec["quality_bucket"] = bucket
        rec["int_score"] = score  # alias

        bucket_counts[bucket] += 1
        domain = rec.get("data_domain", "unknown")
        if domain not in domain_buckets:
            domain_buckets[domain] = Counter()
        domain_buckets[domain][bucket] += 1

        bucket_idx = bucket_order.index(bucket) if bucket in bucket_order else 0
        if bucket_idx < reject_threshold_idx:
            kept_records.append(rec)
        else:
            rec["reject_reasons"] = [f"quality_bucket_{bucket}"]
            rejected_records.append(rec)

        if len(kept_records) >= chunk_size or len(rejected_records) >= chunk_size:
            _flush()

    _flush()

    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
    total = kept_count + rejected_count

    report = {
        "step": "step4_scoring",
        "status": "complete",
        "total_records": total,
        "kept": kept_count,
        "rejected": rejected_count,
        "retention_rate": round(safe_divide(kept_count, total), 4),
        "bucket_distribution": dict(bucket_counts),
        "domain_bucket_distribution": {d: dict(c) for d, c in domain_buckets.items()},
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(total / elapsed, 1) if elapsed > 0 else 0,
        "kept_path": kept_path.as_posix(),
        "rejected_path": rejected_path.as_posix(),
    }

    report_path = reports_dir / "step4_scoring_report.json"
    write_report(report, report_path)

    logger.info(
        f"Step 4 complete: {kept_count} kept, {rejected_count} rejected "
        f"({safe_divide(kept_count, total):.1%} retention)"
    )
    logger.info(f"Bucket distribution: {dict(bucket_counts)}")
    return report


if __name__ == "__main__":
    import sys, json
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step4(cfg)
