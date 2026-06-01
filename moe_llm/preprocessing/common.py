"""Shared utilities for the preprocessing pipeline.

- Streaming JSONL I/O
- Atomic writes via .tmp + rename
- ID generation
- Text normalization
- Progress tracking for resume support
- Report writing
"""

import hashlib
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Generator, Iterator, Set, Tuple, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Streaming I/O
# ---------------------------------------------------------------------------

def stream_jsonl(path: Union[str, Path]) -> Generator[Tuple[int, dict], None, None]:
    """Yield (line_index, record_dict) from a JSONL file, one line at a time."""
    path = Path(path)
    if not path.exists():
        logger.warning(f"File not found: {path}")
        return
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                yield idx, json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON at line {idx} in {path}")
                continue


def stream_parquet(path: Union[str, Path]) -> Generator[Tuple[int, dict], None, None]:
    """Yield (row_index, record_dict) from a Parquet file in streaming fashion."""
    import pandas as pd
    path = Path(path)
    if not path.exists():
        logger.warning(f"File not found: {path}")
        return
    df = pd.read_parquet(path)
    for idx, row in df.iterrows():
        yield int(idx), row.to_dict()


def stream_file(path: Union[str, Path]) -> Generator[Tuple[int, dict], None, None]:
    """Auto-detect format and stream records from a file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from stream_jsonl(path)
    elif suffix in (".parquet", ".pq"):
        yield from stream_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def write_jsonl(records: Iterator[dict], path: Union[str, Path]) -> int:
    """Write records to a JSONL file. Returns count of records written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def atomic_write_jsonl(records: Iterator[dict], path: Union[str, Path]) -> int:
    """Write to .tmp first, then rename atomically. Returns record count."""
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    count = 0
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return count


def iter_jsonl_records(path: Union[str, Path]) -> Generator[dict, None, None]:
    """Simple generator yielding records (no index) from a JSONL file."""
    for _, rec in stream_jsonl(path):
        yield rec


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def generate_id(source_dataset: str, filename: str, line_index: int, text: str) -> str:
    """Deterministic SHA1-based ID from source metadata + text prefix."""
    content = f"{source_dataset}:{filename}:{line_index}:{text[:100]}"
    return hashlib.sha1(content.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_text(text: str, lowercase: bool = True, strip: bool = True) -> str:
    """NFKC normalize, optionally lowercase and strip whitespace."""
    text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    if strip:
        text = text.strip()
    return text


def normalize_for_dedup(text: str, domain: str) -> str:
    """Normalize text for deduplication purposes (domain-aware)."""
    text = unicodedata.normalize("NFKC", text)
    if domain != "code":
        text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Progress tracking for resume
# ---------------------------------------------------------------------------

class ProgressTracker:
    """Tracks which input files have been fully processed, enabling resume."""

    def __init__(self, progress_path: Union[str, Path]):
        self.progress_path = Path(progress_path)
        self._completed: Set[str] = set()
        if self.progress_path.exists():
            with open(self.progress_path, "r", encoding="utf-8") as f:
                self._completed = set(line.strip() for line in f if line.strip())

    def is_complete(self, file_path: str) -> bool:
        return file_path in self._completed

    def mark_complete(self, file_path: str) -> None:
        self._completed.add(file_path)
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.progress_path, "a", encoding="utf-8") as f:
            f.write(file_path + "\n")

    def completed_count(self) -> int:
        return len(self._completed)


# ---------------------------------------------------------------------------
# Report utilities
# ---------------------------------------------------------------------------

def write_report(report: dict, path: Union[str, Path]) -> None:
    """Atomically write a JSON report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def safe_divide(a: Union[int, float], b: Union[int, float]) -> float:
    """Divide a by b, returning 0.0 if b is 0."""
    return float(a) / float(b) if b else 0.0


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

class StepConfig:
    """Typed accessor for a step's configuration dict."""

    def __init__(self, config: dict, step_name: str):
        raw = config.get(step_name, {})
        self._raw = raw
        self.output_subdir = raw.get("output_subdir", step_name)
        for key, val in raw.items():
            if key != "output_subdir":
                setattr(self, key, val)


def load_preprocessing_config(config_path: Union[str, Path]) -> dict:
    """Load the preprocessing YAML configuration."""
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
