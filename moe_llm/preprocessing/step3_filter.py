"""Step 3: Rule-based Filtering — apply per-domain quality filters.

Evaluates each record against domain-specific thresholds and splits
into kept/rejected streams. Each rejected record is annotated with
the specific reason(s) for rejection.
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from moe_llm.preprocessing.common import (
    ProgressTracker,
    atomic_write_jsonl,
    iter_jsonl_records,
    load_preprocessing_config,
    safe_divide,
    write_report,
)

logger = logging.getLogger(__name__)

# Control and replacement char patterns
import re
CONTROL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
REPLACEMENT_PATTERN = re.compile(r"�")


def _get_domain_rules(domain: str, step_config: dict) -> dict:
    """Get filtering rules for a domain, falling back to defaults."""
    domains_cfg = step_config.get("domains", {})
    defaults = step_config.get("default", {})
    domain_rules = domains_cfg.get(domain, {})
    merged = dict(defaults)
    merged.update(domain_rules)
    return merged


def _evaluate_record(record: dict, rules: dict) -> Tuple[bool, List[str]]:
    """
    Evaluate a record against filtering rules.

    Returns (passed, reasons) where reasons lists all rejection reasons.
    """
    reasons = []
    text = record.get("text", "")
    num_chars = record.get("num_chars", len(text))

    # Length checks
    min_chars = rules.get("min_chars", 50)
    max_chars = rules.get("max_chars", 5000000)
    if num_chars < min_chars:
        reasons.append(f"too_short({num_chars}<{min_chars})")
    if num_chars > max_chars:
        reasons.append(f"too_long({num_chars}>{max_chars})")

    # Duplicate line ratio
    max_dup_line = rules.get("max_duplicate_line_ratio", 0.85)
    dup_line_ratio = record.get("duplicate_line_ratio", 0.0)
    if dup_line_ratio > max_dup_line:
        reasons.append(f"high_dup_line_ratio({dup_line_ratio:.4f}>{max_dup_line})")

    # Char n-gram repeat
    if not record.get("skipped_expensive_stats", False):
        max_ngram = rules.get("max_char_ngram_repeat", 0.7)
        ngram_ratio = record.get("char_ngrams_repeat_ratio", 0.0)
        if ngram_ratio > max_ngram:
            reasons.append(f"high_ngram_repeat({ngram_ratio:.4f}>{max_ngram})")

    # Control characters
    max_control = rules.get("max_control_char_ratio", 0.05)
    control_count = len(CONTROL_PATTERN.findall(text))
    control_ratio = safe_divide(control_count, num_chars)
    if control_ratio > max_control:
        reasons.append(f"high_control_chars({control_ratio:.6f}>{max_control})")

    # Replacement characters
    max_repl = rules.get("max_replacement_char_ratio", 0.05)
    repl_count = len(REPLACEMENT_PATTERN.findall(text))
    repl_ratio = safe_divide(repl_count, num_chars)
    if repl_ratio > max_repl:
        reasons.append(f"high_replacement_chars({repl_ratio:.6f}>{max_repl})")

    # URL density
    max_url = rules.get("max_url_density", 0.10)
    url_density = record.get("url_density", 0.0)
    if url_density > max_url:
        reasons.append(f"high_url_density({url_density:.6f}>{max_url})")

    # Email density
    max_email = rules.get("max_email_density", 0.05)
    email_density = record.get("email_density", 0.0)
    if email_density > max_email:
        reasons.append(f"high_email_density({email_density:.6f}>{max_email})")

    passed = len(reasons) == 0
    return passed, reasons


def run_step3(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 3 filtering. Returns summary report dict."""
    cfg = config["step3"]
    paths = config["paths"]
    step2_dir = Path(paths["output_dir"]) / config["step2"]["output_subdir"]
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    input_path = step2_dir / "with_stats.jsonl"
    kept_path = output_dir / "kept.jsonl"
    rejected_path = output_dir / "rejected.jsonl"

    if not input_path.exists():
        logger.error(f"Step 2 output not found: {input_path}")
        return {"step": "step3_filter", "status": "error", "error": "step2 output missing"}

    if kept_path.exists() and not overwrite:
        logger.info(f"Step 3 output exists, skipping")
        kept_count = sum(1 for _ in open(kept_path, "r", encoding="utf-8"))
        rejected_count = sum(1 for _ in open(rejected_path, "r", encoding="utf-8")) if rejected_path.exists() else 0
        return {"step": "step3_filter", "status": "skipped", "existing_kept": kept_count, "existing_rejected": rejected_count}

    start_time = datetime.now(timezone.utc)

    kept_count = 0
    rejected_count = 0
    reason_counter: Counter = Counter()
    domain_kept: Counter = Counter()
    domain_rejected: Counter = Counter()
    domain_total: Counter = Counter()

    kept_records: List[dict] = []
    rejected_records: List[dict] = []
    chunk_size = 10000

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

    # Clear existing output files
    for p in (kept_path, rejected_path):
        if p.exists():
            p.unlink()

    for rec in iter_jsonl_records(input_path):
        domain = rec.get("data_domain", "unknown")
        rules = _get_domain_rules(domain, cfg)
        passed, reasons = _evaluate_record(rec, rules)

        domain_total[domain] += 1

        if passed:
            domain_kept[domain] += 1
            kept_records.append(rec)
        else:
            domain_rejected[domain] += 1
            rec["reject_reasons"] = reasons
            rejected_records.append(rec)
            for r in reasons:
                # Use category prefix for grouping
                category = r.split("(")[0] if "(" in r else r
                reason_counter[category] += 1

        if len(kept_records) >= chunk_size or len(rejected_records) >= chunk_size:
            _flush()

    _flush()

    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
    total = kept_count + rejected_count
    retention = safe_divide(kept_count, total)

    # Build per-domain summary
    domain_summary = {}
    for domain in sorted(domain_total.keys()):
        domain_summary[domain] = {
            "total": domain_total[domain],
            "kept": domain_kept[domain],
            "rejected": domain_rejected[domain],
            "retention": round(safe_divide(domain_kept[domain], domain_total[domain]), 4),
        }

    report = {
        "step": "step3_filter",
        "status": "complete",
        "total_records": total,
        "kept": kept_count,
        "rejected": rejected_count,
        "retention_rate": round(retention, 4),
        "top_reject_reasons": reason_counter.most_common(20),
        "domain_summary": domain_summary,
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(total / elapsed, 1) if elapsed > 0 else 0,
        "kept_path": kept_path.as_posix(),
        "rejected_path": rejected_path.as_posix(),
    }

    report_path = reports_dir / "step3_filter_report.json"
    write_report(report, report_path)

    logger.info(
        f"Step 3 complete: {kept_count} kept, {rejected_count} rejected "
        f"({retention:.1%} retention)"
    )
    logger.info(f"Top reject reasons: {reason_counter.most_common(5)}")
    return report


def _append_jsonl(records: List[dict], path: Path) -> None:
    """Append records to an existing JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import sys, json
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step3(cfg)
