"""Hugging Face Hub dataset downloader with streaming and resume support."""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from moe_llm.config import SourceConfig
from moe_llm.downloader.base import BaseDownloader, retry
from moe_llm.manifest import ManifestManager, ManifestEntry

logger = logging.getLogger(__name__)

# Maps common source column names to the standard schema fields
COLUMN_MAPPING = {
    "content": "text",
    "document": "text",
    "sentence": "text",
    "passage": "text",
    "body": "text",
    "code": "text",
    "source": "text",
    "answer": "text",
    "question": "text",
}


class HuggingFaceDownloader(BaseDownloader):
    """Downloads datasets from Hugging Face Hub using streaming mode."""

    def _do_download(
        self,
        source: SourceConfig,
        local_dir: Path,
        manifest: ManifestManager,
        sample_size: Optional[int],
    ) -> List[ManifestEntry]:
        entries: List[ManifestEntry] = []

        dataset_name = source.url_or_hf_dataset
        subset = source.subset

        logger.info(f"Loading HF dataset: {dataset_name}" + (f" [{subset}]" if subset else ""))

        try:
            ds = self._load_dataset(dataset_name, subset, streaming=True)
        except Exception as e:
            logger.error(f"Failed to load dataset {dataset_name}: {e}")
            return entries

        # Normalize columns to standard schema
        ds = self._normalize_columns(ds, source)

        shard_index = 0
        chunk_size = self.settings.chunk_size
        buffer: List[Dict] = []
        total_records = 0

        from tqdm import tqdm
        pbar = tqdm(desc=f"Downloading {source.name}", unit="records")
        try:
            for record in ds:
                buffer.append(record)
                if len(buffer) >= chunk_size:
                    entry = self._write_shard(
                        source, local_dir, shard_index, buffer, manifest
                    )
                    if entry:
                        entries.append(entry)
                    total_records += len(buffer)
                    shard_index += 1
                    buffer = []
                    pbar.update(chunk_size)

                if sample_size and total_records >= sample_size:
                    break

            # Write remaining records
            if buffer:
                entry = self._write_shard(
                    source, local_dir, shard_index, buffer, manifest
                )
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
    def _load_dataset(self, dataset_name: str, subset: Optional[str], streaming: bool):
        """Load a dataset with retry. Separate method for retry decorator."""
        from datasets import load_dataset
        kwargs = {"path": dataset_name, "streaming": streaming, "trust_remote_code": True}
        if subset:
            kwargs["name"] = subset
        ds = load_dataset(**kwargs)
        if isinstance(ds, dict):
            # Pick the first split
            split_name = list(ds.keys())[0]
            ds = ds[split_name]
            logger.info(f"Using split '{split_name}' for {dataset_name}")
        return ds

    def _normalize_columns(self, ds: "IterableDataset", source: SourceConfig) -> "IterableDataset":
        """Rename columns to standard schema and add source metadata."""
        def _normalize(record: dict) -> dict:
            out = {}
            # Map text column
            text_col = source.text_column
            text_val = None
            if text_col in record:
                text_val = record[text_col]
            else:
                for src_col, tgt_col in COLUMN_MAPPING.items():
                    if src_col in record and tgt_col == "text":
                        text_val = record[src_col]
                        break
                if text_val is None:
                    # Use first string column as text
                    for key, val in record.items():
                        if isinstance(val, str) and len(val) > 0:
                            text_val = val
                            break

            out["text"] = text_val if text_val is not None else ""

            # Preserve or generate id
            if "id" in record:
                out["id"] = record["id"]
            elif "idx" in record:
                out["id"] = record["idx"]
            else:
                out["id"] = hashlib.sha256(str(record).encode("utf-8")).hexdigest()

            out["source_dataset"] = source.name
            out["data_domain"] = source.domain

            # Preserve other original fields
            for key, val in record.items():
                if key not in out:
                    out[key] = val

            return out

        return ds.map(_normalize)

    def _write_shard(
        self,
        source: SourceConfig,
        local_dir: Path,
        shard_index: int,
        records: List[Dict],
        manifest: ManifestManager,
    ) -> Optional[ManifestEntry]:
        """Write a shard of records to disk and create a manifest entry."""
        ext = "jsonl" if source.format == "jsonl" else "parquet"
        shard_name = f"{source.name}_{shard_index:05d}.{ext}"
        shard_path = local_dir / shard_name
        local_path = shard_path.as_posix()

        # Skip if already complete
        if manifest.is_complete(local_path):
            logger.info(f"Skipping completed shard: {local_path}")
            return manifest.get_entry(local_path)

        if source.format == "jsonl":
            self._write_jsonl(shard_path, records)
        else:
            self._write_parquet(shard_path, records)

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

    @staticmethod
    def _write_jsonl(path: Path, records: List[Dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def _write_parquet(path: Path, records: List[Dict]) -> None:
        import pandas as pd
        df = pd.DataFrame(records)
        df.to_parquet(path, index=False)
