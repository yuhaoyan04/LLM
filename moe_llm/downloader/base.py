"""Abstract base class for dataset downloaders."""

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from moe_llm.config import SourceConfig, GlobalSettings
from moe_llm.manifest import ManifestManager, ManifestEntry

logger = logging.getLogger(__name__)


def retry(max_attempts: int = 3, backoff_base: int = 2):
    """Decorator: retry on exception with exponential backoff."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < max_attempts - 1:
                        wait = backoff_base ** attempt
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_attempts} failed: {e}. "
                            f"Retrying in {wait}s..."
                        )
                        time.sleep(wait)
            raise last_error  # type: ignore
        return wrapper
    return decorator


class BaseDownloader(ABC):
    """Abstract base for dataset downloaders."""

    def __init__(self, settings: GlobalSettings):
        self.settings = settings
        self.retry_count = 0

    def download(
        self,
        source: SourceConfig,
        manifest: ManifestManager,
        sample_size: Optional[int] = None,
    ) -> List[ManifestEntry]:
        """
        Download a data source. Returns list of manifest entries for downloaded shards.

        Args:
            source: Source configuration.
            manifest: ManifestManager for tracking progress.
            sample_size: If set, limit to this many records (for testing).
        """
        local_dir = Path(source.local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)

        entries = self._do_download(source, local_dir, manifest, sample_size)
        return entries

    @abstractmethod
    def _do_download(
        self,
        source: SourceConfig,
        local_dir: Path,
        manifest: ManifestManager,
        sample_size: Optional[int],
    ) -> List[ManifestEntry]:
        """Perform the actual download. Implemented per-source type."""
        ...

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute SHA256 hash of a file (streaming for large files)."""
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
        return sha.hexdigest()
