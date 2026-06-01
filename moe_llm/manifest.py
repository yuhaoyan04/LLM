"""Manifest management for tracking download state and supporting resume."""

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union


@dataclass
class ManifestEntry:
    source_name: str
    local_path: str
    num_records: int
    size_bytes: int
    sha256: str
    status: str  # "downloaded", "failed", "validating"
    download_date: str
    retry_count: int = 0
    error_message: str = ""


class ManifestManager:
    """Manages the download manifest JSONL file for resume and tracking."""

    def __init__(self, manifest_path: Union[str, Path]):
        self.manifest_path = Path(manifest_path)
        self._entries: Dict[str, ManifestEntry] = {}
        if self.manifest_path.exists():
            self._load()

    def _load(self) -> None:
        """Load existing manifest entries, keyed by local_path."""
        import dataclasses
        known_fields = {f.name for f in dataclasses.fields(ManifestEntry)}
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                filtered = {k: v for k, v in raw.items() if k in known_fields}
                entry = ManifestEntry(**filtered)
                self._entries[entry.local_path] = entry

    def _save(self) -> None:
        """Rewrite the entire manifest file."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            for entry in self._entries.values():
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def is_complete(self, local_path: str) -> bool:
        """Check if a shard is already downloaded and verified."""
        entry = self._entries.get(local_path)
        if entry and entry.status == "downloaded":
            if os.path.exists(local_path):
                actual_size = os.path.getsize(local_path)
                if actual_size == entry.size_bytes:
                    return True
        return False

    def get_entry(self, local_path: str) -> Optional[ManifestEntry]:
        return self._entries.get(local_path)

    def add_entry(self, entry: ManifestEntry) -> None:
        """Add or update an entry and persist to disk."""
        self._entries[entry.local_path] = entry
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def update_entry(self, local_path: str, **kwargs) -> None:
        """Update fields of an existing entry and persist."""
        if local_path in self._entries:
            for key, value in kwargs.items():
                setattr(self._entries[local_path], key, value)
            self._save()

    def get_entries_by_source(self, source_name: str) -> List[ManifestEntry]:
        return [e for e in self._entries.values() if e.source_name == source_name]

    def all_entries(self) -> List[ManifestEntry]:
        return list(self._entries.values())

    def source_fully_complete(self, source_name: str, expected_shards: int) -> bool:
        """Check if all expected shards for a source are downloaded."""
        entries = self.get_entries_by_source(source_name)
        downloaded = [e for e in entries if e.status == "downloaded"]
        return len(downloaded) >= expected_shards if expected_shards > 0 else len(downloaded) > 0
