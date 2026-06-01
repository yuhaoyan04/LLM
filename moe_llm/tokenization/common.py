"""Shared utilities for tokenization pipeline (Steps 7-11).

- Binary I/O: write/read .bin files as uint32 arrays
- ShardWriter: manages .bin + .idx.jsonl pairs with auto-rotation
- Re-exports streaming utilities from preprocessing pipeline
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Re-export from preprocessing.common for convenience
# ---------------------------------------------------------------------------

from moe_llm.preprocessing.common import (  # noqa: E402, F401
    atomic_write_jsonl,
    iter_jsonl_records,
    load_preprocessing_config,
    safe_divide,
    stream_file,
    stream_jsonl,
    write_jsonl,
    write_report,
)


def load_tokenizer_config(config_path: str) -> dict:
    """Load the tokenizer YAML configuration."""
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Binary I/O (.bin = uint32 numpy array)
# ---------------------------------------------------------------------------

def write_bin(token_ids: List[int], path: Path) -> int:
    """Write a list of token IDs as uint32 .bin file. Returns count written."""
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(token_ids, dtype=np.uint32)
    arr.tofile(str(path))
    return len(token_ids)


def append_bin(token_ids: List[int], path: Path) -> int:
    """Append token IDs to existing .bin file. Returns count written."""
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(token_ids, dtype=np.uint32)
    with open(path, "ab") as f:
        arr.tofile(f)
    return len(token_ids)


def read_bin(path: Path, offset: int = 0, count: Optional[int] = None):
    """Read token IDs from a .bin file via numpy memmap. Returns np.ndarray."""
    import numpy as np
    if not path.exists():
        raise FileNotFoundError(f"Binary file not found: {path}")
    total = path.stat().st_size // 4  # uint32 = 4 bytes
    if count is None:
        count = total - offset
    mm = np.memmap(str(path), dtype=np.uint32, mode="r", offset=offset * 4, shape=(count,))
    return mm.copy()


def get_bin_length(path: Path) -> int:
    """Return number of uint32 tokens in a .bin file."""
    if not path.exists():
        return 0
    return path.stat().st_size // 4


# ---------------------------------------------------------------------------
# ShardWriter: manages .bin + .idx.jsonl shard pairs
# ---------------------------------------------------------------------------

class ShardWriter:
    """Manages .bin + .idx.jsonl file pairs with automatic shard rotation.

    Writes token IDs to .bin and document metadata to .idx.jsonl.
    When accumulated tokens exceed shard_max_tokens, rotates to a new shard.
    """

    def __init__(
        self,
        output_dir: Path,
        domain: str,
        shard_max_tokens: int = 100_000_000,
    ):
        self.output_dir = Path(output_dir) / "shards"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.domain = domain
        self.shard_max_tokens = shard_max_tokens
        self._shard_idx = 0
        self._token_offset = 0
        self._tokens_in_current = 0
        self._bin_path: Optional[Path] = None
        self._idx_path: Optional[Path] = None
        self._current_manifest: List[dict] = []
        self._total_docs = 0
        self._total_tokens = 0
        self._rotate()

    def _shard_name(self) -> str:
        return f"{self.domain}_{self._shard_idx:06d}"

    def _rotate(self) -> None:
        """Close current shard (flush idx manifest) and start a new one."""
        self._flush_idx()
        self._shard_idx += 1
        self._token_offset = 0
        self._tokens_in_current = 0
        self._bin_path = self.output_dir / f"{self._shard_name()}.bin"
        self._idx_path = self.output_dir / f"{self._shard_name()}.idx.jsonl"
        # Start fresh bin file
        if self._bin_path.exists():
            self._bin_path.unlink()

    def _flush_idx(self) -> None:
        """Append buffered index entries to .idx.jsonl."""
        if not self._current_manifest or not self._idx_path:
            return
        with open(self._idx_path, "a", encoding="utf-8") as f:
            for entry in self._current_manifest:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._current_manifest.clear()

    def add_document(
        self, token_ids: List[int], doc_meta: dict
    ) -> Optional[dict]:
        """Add a document's token IDs to the current shard.

        Args:
            token_ids: List of int token IDs (already includes EOS).
            doc_meta: Dict with doc_id, source_dataset, data_domain, etc.

        Returns:
            Index entry dict for manifest, or None if write failed.
        """
        if not token_ids:
            return None

        num_tokens = len(token_ids)

        # Rotate if needed
        if self._tokens_in_current > 0 and (
            self._tokens_in_current + num_tokens > self.shard_max_tokens
        ):
            self._rotate()

        # Write token IDs to .bin
        append_bin(token_ids, self._bin_path)

        # Build index entry
        rel_bin = self._bin_path.relative_to(self.output_dir.parent) if self._bin_path else ""
        idx_entry = {
            "doc_id": doc_meta.get("doc_id", ""),
            "source_dataset": doc_meta.get("source_dataset", ""),
            "data_domain": self.domain,
            "quality_bucket": doc_meta.get("quality_bucket", ""),
            "bin_file": rel_bin.as_posix(),
            "token_offset": self._token_offset,
            "num_tokens": num_tokens,
            "num_chars": doc_meta.get("num_chars", 0),
            "tokens_per_char": round(
                safe_divide(num_tokens, max(doc_meta.get("num_chars", 1), 1)), 4
            ),
            "eos_added": True,
        }

        self._current_manifest.append(idx_entry)
        self._token_offset += num_tokens
        self._tokens_in_current += num_tokens
        self._total_docs += 1
        self._total_tokens += num_tokens

        return idx_entry

    def finish(self) -> List[dict]:
        """Flush remaining index entries. Call when done writing."""
        self._flush_idx()
        return []

    @property
    def current_bin_path(self) -> Optional[Path]:
        return self._bin_path

    @property
    def total_docs(self) -> int:
        return self._total_docs

    @property
    def total_tokens(self) -> int:
        return self._total_tokens


# ---------------------------------------------------------------------------
# Progress tracker (simplified for tokenization pipeline)
# ---------------------------------------------------------------------------

class ProgressTracker:
    """Tracks completed input files for resume support."""

    def __init__(self, progress_path: Path):
        self.progress_path = Path(progress_path)
        self._completed: set = set()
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

    @property
    def count(self) -> int:
        return len(self._completed)