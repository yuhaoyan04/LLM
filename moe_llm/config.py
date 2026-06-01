"""Configuration loader for data source definitions."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import yaml


@dataclass
class SourceConfig:
    name: str
    domain: str
    type: str
    url_or_hf_dataset: str
    local_dir: str
    format: str
    text_column: str = "text"
    subset: Optional[str] = None
    shard_size_mb: int = 500


@dataclass
class GlobalSettings:
    manifest_path: str = "download_manifest.jsonl"
    report_dir: str = "reports"
    retry_attempts: int = 3
    retry_backoff_base: int = 2
    chunk_size: int = 10000
    sample_records_per_source: int = 50000


@dataclass
class DownloadConfig:
    sources: List[SourceConfig]
    settings: GlobalSettings


def load_config(config_path: Union[str, Path]) -> DownloadConfig:
    """Load and validate the sources YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    sources = []
    for s in raw.get("sources", []):
        _validate_source(s)
        sources.append(SourceConfig(
            name=s["name"],
            domain=s["domain"],
            type=s["type"],
            url_or_hf_dataset=s["url_or_hf_dataset"],
            local_dir=s["local_dir"],
            format=s["format"],
            text_column=s.get("text_column", "text"),
            subset=s.get("subset"),
            shard_size_mb=s.get("shard_size_mb", 500),
        ))

    settings_raw = raw.get("settings", {})
    settings = GlobalSettings(
        manifest_path=settings_raw.get("manifest_path", "download_manifest.jsonl"),
        report_dir=settings_raw.get("report_dir", "reports"),
        retry_attempts=settings_raw.get("retry_attempts", 3),
        retry_backoff_base=settings_raw.get("retry_backoff_base", 2),
        chunk_size=settings_raw.get("chunk_size", 10000),
        sample_records_per_source=settings_raw.get("sample_records_per_source", 50000),
    )

    return DownloadConfig(sources=sources, settings=settings)


def _validate_source(s: dict) -> None:
    required = ["name", "domain", "type", "url_or_hf_dataset", "local_dir", "format"]
    for field_name in required:
        if field_name not in s:
            raise ValueError(f"Source entry missing required field '{field_name}': {s}")
    valid_domains = {"chinese", "english", "code", "math", "books", "qa"}
    if s["domain"] not in valid_domains:
        raise ValueError(f"Source '{s['name']}': domain must be one of {valid_domains}, got '{s['domain']}'")
    valid_formats = {"jsonl", "parquet", "text"}
    if s["format"] not in valid_formats:
        raise ValueError(f"Source '{s['name']}': format must be one of {valid_formats}, got '{s['format']}'")
