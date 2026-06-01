"""Validation utilities: SHA256 hash, schema verification, file integrity."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {"id", "text", "source_dataset", "data_domain"}


def compute_sha256(file_path: Union[Path, str]) -> str:
    """Compute SHA256 hash of a file (streaming, 8MB chunks)."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def validate_file_integrity(file_path: Union[Path, str], expected_sha256: Optional[str] = None) -> Tuple[bool, str]:
    """
    Verify a file exists, is non-empty, and optionally matches expected SHA256.

    Returns (is_valid, error_message).
    """
    path = Path(file_path)
    if not path.exists():
        return False, f"File not found: {file_path}"
    if path.stat().st_size == 0:
        return False, f"File is empty: {file_path}"
    if expected_sha256:
        actual = compute_sha256(path)
        if actual != expected_sha256:
            return False, f"SHA256 mismatch for {file_path}: expected {expected_sha256[:16]}..., got {actual[:16]}..."
    return True, ""


def validate_record_schema(record: dict) -> Tuple[bool, str]:
    """
    Check that a single record has the required standard fields.

    Returns (is_valid, error_message).
    """
    missing = REQUIRED_FIELDS - set(record.keys())
    if missing:
        return False, f"Missing required fields: {missing}"
    return True, ""


def validate_shard_schema(file_path: Union[Path, str], format: str) -> Tuple[bool, str, int, int]:
    """
    Validate schema of a shard file by sampling records.

    Returns (is_valid, error_message, total_records, invalid_count).
    """
    path = Path(file_path)
    if not path.exists():
        return False, f"File not found: {file_path}", 0, 0

    invalid = 0
    total = 0
    sample_size = 1000  # Validate first N records

    try:
        if format == "jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= sample_size:
                        break
                    try:
                        rec = json.loads(line.strip())
                        total += 1
                        ok, _ = validate_record_schema(rec)
                        if not ok:
                            invalid += 1
                    except json.JSONDecodeError as e:
                        invalid += 1
                        logger.warning(f"Invalid JSON at line {i} in {file_path}: {e}")
        elif format == "parquet":
            import pandas as pd
            df = pd.read_parquet(path)
            total = min(len(df), sample_size)
            for _, row in df.head(sample_size).iterrows():
                rec = row.to_dict()
                ok, _ = validate_record_schema(rec)
                if not ok:
                    invalid += 1
    except Exception as e:
        return False, f"Error reading shard: {e}", total, invalid

    if invalid > 0:
        return False, f"{invalid}/{total} sampled records failed schema validation", total, invalid
    return True, "", total, 0
