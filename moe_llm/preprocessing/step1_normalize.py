"""Step 1: Normalize — merge raw shards into unified schema.

Walks the raw data directory, streams each shard, and normalizes every record
into the standard schema with generated IDs and metadata.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from moe_llm.preprocessing.common import (
    ProgressTracker,
    atomic_write_jsonl,
    generate_id,
    load_preprocessing_config,
    stream_file,
    write_report,
)

logger = logging.getLogger(__name__)

# How records map to standard schema — domain → record key paths
DOMAIN_FIELD_MAP = {
    "chinese": {"language": "zh", "language_score": 0.95},
    "english": {"language": "en", "language_score": 0.95},
    "code": {"language": "code", "language_score": 1.0},
    "math": {"language": "mixed", "language_score": 0.90},
    "books": {"language": "mixed", "language_score": 0.90},
    "qa": {"language": "mixed", "language_score": 0.85},
}


def _extract_domain_from_path(file_path: Path, input_dir: Path) -> str:
    """Infer data_domain from the path structure: data/raw/{domain}/..."""
    try:
        rel = file_path.relative_to(input_dir)
        return rel.parts[0]
    except ValueError:
        return "unknown"


def _extract_source_from_path(file_path: Path, input_dir: Path) -> str:
    """Infer source_dataset from the path structure: data/raw/{domain}/{source}/..."""
    try:
        rel = file_path.relative_to(input_dir)
        if len(rel.parts) >= 2:
            return rel.parts[1]
        return rel.parts[0]
    except ValueError:
        return file_path.stem


def _compute_token_count(text: str) -> int:
    """Approximate token count via whitespace splitting."""
    if not text:
        return 0
    return len(text.split())


def _normalize_record(
    raw_record: dict,
    file_path: Path,
    input_dir: Path,
    line_index: int,
) -> dict:
    """Convert a raw record into the standard schema."""
    text = raw_record.get("text", "")
    if not text:
        # Try common alternative field names
        for alt in ("content", "body", "document", "code", "sentence"):
            if alt in raw_record:
                text = str(raw_record[alt])
                break

    domain = raw_record.get("data_domain", "") or _extract_domain_from_path(file_path, input_dir)
    source = raw_record.get("source_dataset", "") or _extract_source_from_path(file_path, input_dir)

    filename = file_path.name
    record_id = generate_id(source, filename, line_index, str(text))

    domain_info = DOMAIN_FIELD_MAP.get(domain, {"language": "unknown", "language_score": 0.5})

    # Preserve any source_meta keys not already mapped
    source_meta = dict(raw_record)

    return {
        "id": record_id,
        "text": str(text),
        "source_dataset": source,
        "data_domain": domain,
        "file_path_src": file_path.as_posix(),
        "file_format": file_path.suffix.lstrip("."),
        "url": raw_record.get("url", ""),
        "date": raw_record.get("date", "") or raw_record.get("download_date", ""),
        "language": raw_record.get("language", "") or domain_info["language"],
        "language_score": float(raw_record.get("language_score", domain_info["language_score"])),
        "token_count": _compute_token_count(str(text)),
        "quality_score": float(raw_record.get("quality_score", 0.0)),
        "int_score": float(raw_record.get("int_score", 0.0)),
        "dump": raw_record.get("dump", ""),
        "source_meta": source_meta,
    }


def run_step1(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 1 normalization. Returns summary report dict."""
    cfg = config["step1"]
    paths = config["paths"]
    input_dir = Path(paths["input_dir"])
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    output_path = output_dir / "normalized.jsonl"
    progress_path = output_dir / "progress.json"

    if output_path.exists() and not overwrite:
        logger.info(f"Step 1 output exists, skipping (use --overwrite to re-run)")
        with open(output_path, "r", encoding="utf-8") as _f:
            existing_count = sum(1 for _ in _f)
        return {"step": "step1_normalize", "status": "skipped", "existing_records": existing_count}

    tracker = ProgressTracker(progress_path)

    # Discover all input files
    input_files: List[Path] = []
    for pattern in ("**/*.jsonl", "**/*.parquet", "**/*.pq"):
        input_files.extend(input_dir.glob(pattern))

    if not input_files:
        logger.warning(f"No input files found in {input_dir}")
        return {"step": "step1_normalize", "status": "no_input", "total_records": 0}

    logger.info(f"Found {len(input_files)} input file(s) in {input_dir}")

    # Filter already-completed files (resume)
    pending_files = [
        f for f in sorted(input_files)
        if not tracker.is_complete(f.as_posix())
    ]
    logger.info(
        f"{tracker.completed_count()} completed, {len(pending_files)} pending"
    )

    total_written = 0
    files_processed = 0
    start_time = datetime.now(timezone.utc)

    # If no pending files and output exists, we're done
    if not pending_files and output_path.exists():
        return {"step": "step1_normalize", "status": "complete", "total_records": total_written}

    # Write all records to a single output file (streaming)
    def record_generator():
        nonlocal total_written, files_processed
        for fpath in pending_files:
            logger.info(f"Processing: {fpath}")
            try:
                for line_idx, raw_rec in stream_file(fpath):
                    normalized = _normalize_record(raw_rec, fpath, input_dir, line_idx)
                    yield normalized
                    total_written += 1
                tracker.mark_complete(fpath.as_posix())
                files_processed += 1
            except Exception as e:
                logger.error(f"Error processing {fpath}: {e}")
                continue

    count = atomic_write_jsonl(record_generator(), output_path)

    end_time = datetime.now(timezone.utc)
    elapsed = (end_time - start_time).total_seconds()

    report = {
        "step": "step1_normalize",
        "status": "complete",
        "total_records": count,
        "files_processed": files_processed,
        "files_skipped": tracker.completed_count() - files_processed,
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(count / elapsed, 1) if elapsed > 0 else 0,
        "output_path": output_path.as_posix(),
    }

    report_path = reports_dir / "step1_normalize_report.json"
    write_report(report, report_path)
    logger.info(f"Step 1 complete: {count} records written to {output_path}")
    return report


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step1(cfg)
