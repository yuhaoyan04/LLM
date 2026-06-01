"""ModelScope dataset downloader."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from moe_llm.config import SourceConfig
from moe_llm.downloader.base import BaseDownloader, retry
from moe_llm.manifest import ManifestManager, ManifestEntry

logger = logging.getLogger(__name__)


class ModelScopeDownloader(BaseDownloader):
    """Downloads datasets from ModelScope using the official SDK."""

    def _do_download(
        self,
        source: SourceConfig,
        local_dir: Path,
        manifest: ManifestManager,
        sample_size: Optional[int],
    ) -> List[ManifestEntry]:
        entries: List[ManifestEntry] = []

        try:
            from modelscope.msdatasets import MsDataset
        except ImportError:
            logger.error(
                "ModelScope SDK not installed. Install with: pip install modelscope"
            )
            return entries

        dataset_name = source.url_or_hf_dataset
        subset = source.subset

        logger.info(f"Loading ModelScope dataset: {dataset_name}" + (f" [{subset}]" if subset else ""))

        try:
            ds = self._load_ms_dataset(MsDataset, dataset_name, subset)
        except Exception as e:
            logger.error(f"Failed to load ModelScope dataset {dataset_name}: {e}")
            return entries

        shard_index = 0
        chunk_size = self.settings.chunk_size
        buffer: List[Dict] = []
        total_records = 0

        from tqdm import tqdm
        pbar = tqdm(desc=f"Downloading {source.name}", unit="records")
        try:
            for record in ds:
                normalized = self._normalize_record(record, source)
                buffer.append(normalized)

                if len(buffer) >= chunk_size:
                    entry = self._write_shard(source, local_dir, shard_index, buffer, manifest)
                    if entry:
                        entries.append(entry)
                    total_records += len(buffer)
                    shard_index += 1
                    buffer = []
                    pbar.update(chunk_size)

                if sample_size and total_records >= sample_size:
                    break

            if buffer:
                entry = self._write_shard(source, local_dir, shard_index, buffer, manifest)
                if entry:
                    entries.append(entry)
                total_records += len(buffer)
                pbar.update(len(buffer))

        finally:
            pbar.close()

        logger.info(
            f"Source '{source.name}': downloaded {total_records} records "
            f"across {len(entries)} shard(s)"
        )
        return entries

    @retry(max_attempts=3, backoff_base=2)
    def _load_ms_dataset(self, MsDataset, dataset_name: str, subset: Optional[str]):
        """Load ModelScope dataset with retry."""
        kwargs = {"dataset_name": dataset_name}
        if subset:
            kwargs["subset_name"] = subset
        ds = MsDataset.load(**kwargs)
        # MsDataset.load may return a dict of splits
        if hasattr(ds, "__iter__"):
            return ds
        if isinstance(ds, dict):
            split_name = list(ds.keys())[0]
            return ds[split_name]
        return ds

    def _normalize_record(self, record, source: SourceConfig) -> dict:
        """Normalize a ModelScope record to the standard schema."""
        out = {}

        # Extract text from the expected column or find a string field
        text_val = ""
        if hasattr(record, source.text_column):
            text_val = getattr(record, source.text_column, "")
        elif isinstance(record, dict):
            text_val = record.get(source.text_column, "")
            if not text_val:
                for key, val in record.items():
                    if isinstance(val, str) and len(val) > 0:
                        text_val = val
                        break

        out["text"] = str(text_val) if text_val is not None else ""

        # Generate or preserve id
        if isinstance(record, dict) and "id" in record:
            out["id"] = record["id"]
        elif isinstance(record, dict) and "idx" in record:
            out["id"] = record["idx"]
        elif hasattr(record, "id"):
            out["id"] = getattr(record, "id", hashlib.sha256(str(record).encode("utf-8")).hexdigest())
        else:
            out["id"] = hashlib.sha256(str(record).encode("utf-8")).hexdigest()

        out["source_dataset"] = source.name
        out["data_domain"] = source.domain

        # Preserve extra fields as dict
        if isinstance(record, dict):
            for key, val in record.items():
                if key not in out:
                    out[key] = val

        return out

    def _write_shard(
        self,
        source: SourceConfig,
        local_dir: Path,
        shard_index: int,
        records: List[Dict],
        manifest: ManifestManager,
    ) -> Optional[ManifestEntry]:
        """Write a shard of records to disk."""
        ext = "jsonl" if source.format == "jsonl" else "parquet"
        shard_name = f"{source.name}_{shard_index:05d}.{ext}"
        shard_path = local_dir / shard_name
        local_path = shard_path.as_posix()

        if manifest.is_complete(local_path):
            logger.info(f"Skipping completed shard: {local_path}")
            return manifest.get_entry(local_path)

        if source.format == "jsonl":
            with open(shard_path, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            import pandas as pd
            df = pd.DataFrame(records)
            df.to_parquet(shard_path, index=False)

        size_bytes = shard_path.stat().st_size
        sha256 = self.compute_sha256(shard_path)

        entry = ManifestEntry(
            source_name=source.name,
            local_path=local_path,
            num_records=len(records),
            size_bytes=size_bytes,
            sha256=sha256,
            status="downloaded",
            download_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            retry_count=self.retry_count,
        )
        manifest.add_entry(entry)
        return entry
