"""Step 2: Text Statistics — compute comprehensive text quality metrics.

Computes character ratios, line statistics, URL/email densities,
duplicate line ratios, and character n-gram repetition.

Expensive statistics (char n-gram repeats) are skipped for very long texts
(> expensive_stats_max_chars) and the record is flagged accordingly.
"""

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from moe_llm.preprocessing.common import (
    ProgressTracker,
    atomic_write_jsonl,
    iter_jsonl_records,
    load_preprocessing_config,
    safe_divide,
    write_report,
)

logger = logging.getLogger(__name__)

# Pre-compiled regex patterns
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
CJK_PATTERN = re.compile(r"[一-鿿㐀-䶿豈-﫿]")
LATIN_PATTERN = re.compile(r"[a-zA-Z]")
DIGIT_PATTERN = re.compile(r"\d")
PUNCT_PATTERN = re.compile(r"[^\w\s]")
WHITESPACE_PATTERN = re.compile(r"\s")
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
REPLACEMENT_CHAR_PATTERN = re.compile(r"�")


def _compute_statistics(text: str, expensive_max_chars: int, ngram_n: int) -> dict:
    """Compute all text statistics for a single record."""
    if not text:
        return _empty_stats()

    num_chars = len(text)
    lines = text.split("\n")
    num_lines = len(lines)
    line_lengths = [len(line) for line in lines if line.strip()]

    stats = {
        "num_chars": num_chars,
        "num_lines": num_lines,
        "avg_line_length": round(sum(line_lengths) / len(line_lengths), 2) if line_lengths else 0,
        "max_line_length": max(line_lengths) if line_lengths else 0,
        "cjk_ratio": round(len(CJK_PATTERN.findall(text)) / num_chars, 6),
        "latin_ratio": round(len(LATIN_PATTERN.findall(text)) / num_chars, 6),
        "digit_ratio": round(len(DIGIT_PATTERN.findall(text)) / num_chars, 6),
        "punct_ratio": round(len(PUNCT_PATTERN.findall(text)) / num_chars, 6),
        "whitespace_ratio": round(len(WHITESPACE_PATTERN.findall(text)) / num_chars, 6),
        "url_count": len(URL_PATTERN.findall(text)),
        "email_count": len(EMAIL_PATTERN.findall(text)),
        "url_density": round(len(URL_PATTERN.findall(text)) / num_chars, 8) if num_chars else 0.0,
        "email_density": round(len(EMAIL_PATTERN.findall(text)) / num_chars, 8) if num_chars else 0.0,
    }

    # Line-level duplication
    if lines:
        non_empty = [l for l in lines if l.strip()]
        if non_empty:
            line_counts = Counter(non_empty)
            unique_lines = len(line_counts)
            duplicate_lines = len(non_empty) - unique_lines
            stats["duplicate_line_ratio"] = round(safe_divide(duplicate_lines, len(non_empty)), 6)
            stats["unique_line_ratio"] = round(safe_divide(unique_lines, len(non_empty)), 6)
        else:
            stats["duplicate_line_ratio"] = 0.0
            stats["unique_line_ratio"] = 0.0
    else:
        stats["duplicate_line_ratio"] = 0.0
        stats["unique_line_ratio"] = 0.0

    # Char n-gram repeat (expensive) — skip for long texts
    if num_chars > expensive_max_chars:
        stats["char_ngrams_repeat_ratio"] = 0.0
        stats["skipped_expensive_stats"] = True
    else:
        stats["char_ngrams_repeat_ratio"] = _compute_char_ngram_repeat(text, ngram_n)
        stats["skipped_expensive_stats"] = False

    return stats


def _empty_stats() -> dict:
    return {
        "num_chars": 0, "num_lines": 0, "avg_line_length": 0, "max_line_length": 0,
        "cjk_ratio": 0.0, "latin_ratio": 0.0, "digit_ratio": 0.0,
        "punct_ratio": 0.0, "whitespace_ratio": 0.0,
        "url_count": 0, "email_count": 0, "url_density": 0.0, "email_density": 0.0,
        "duplicate_line_ratio": 0.0, "unique_line_ratio": 0.0,
        "char_ngrams_repeat_ratio": 0.0, "skipped_expensive_stats": False,
    }


def _compute_char_ngram_repeat(text: str, n: int) -> float:
    """Compute the ratio of repeated character n-grams.

    Returns fraction of n-grams that appear more than once.
    Higher values indicate more repetition (lower quality).
    """
    if len(text) < n:
        return 0.0

    ngrams = [text[i:i + n] for i in range(len(text) - n + 1)]
    if not ngrams:
        return 0.0

    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return round(safe_divide(repeated, len(ngrams)), 6)


def run_step2(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 2 statistics computation. Returns summary report dict."""
    cfg = config["step2"]
    paths = config["paths"]
    step1_dir = Path(paths["output_dir"]) / config["step1"]["output_subdir"]
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    input_path = step1_dir / "normalized.jsonl"
    output_path = output_dir / "with_stats.jsonl"
    progress_path = output_dir / "progress.json"

    if not input_path.exists():
        logger.error(f"Step 1 output not found: {input_path}")
        return {"step": "step2_statistics", "status": "error", "error": "step1 output missing"}

    if output_path.exists() and not overwrite:
        logger.info(f"Step 2 output exists, skipping")
        existing = sum(1 for _ in open(output_path, "r", encoding="utf-8"))
        return {"step": "step2_statistics", "status": "skipped", "existing_records": existing}

    expensive_max_chars = cfg.get("expensive_stats_max_chars", 1000000)
    ngram_n = cfg.get("char_ngram_n", 5)

    logger.info(f"Step 2: expensive stats threshold = {expensive_max_chars} chars, ngram_n = {ngram_n}")

    total = 0
    skipped_expensive = 0
    start_time = datetime.now(timezone.utc)

    def record_generator():
        nonlocal total, skipped_expensive
        for rec in iter_jsonl_records(input_path):
            text = rec.get("text", "")
            stats = _compute_statistics(text, expensive_max_chars, ngram_n)
            rec.update(stats)
            if stats.get("skipped_expensive_stats"):
                skipped_expensive += 1
            total += 1
            yield rec

    count = atomic_write_jsonl(record_generator(), output_path)

    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

    report = {
        "step": "step2_statistics",
        "status": "complete",
        "total_records": count,
        "skipped_expensive_stats": skipped_expensive,
        "skipped_expensive_pct": round(safe_divide(skipped_expensive, count) * 100, 2),
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(count / elapsed, 1) if elapsed > 0 else 0,
        "output_path": output_path.as_posix(),
    }

    report_path = reports_dir / "step2_statistics_report.json"
    write_report(report, report_path)
    logger.info(f"Step 2 complete: {count} records, {skipped_expensive} skipped expensive stats")
    return report


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step2(cfg)
