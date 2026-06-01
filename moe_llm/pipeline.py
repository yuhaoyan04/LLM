"""Main pipeline orchestrator for dataset collection."""

import logging
from pathlib import Path
from typing import Dict, Optional, Union

from moe_llm.config import DownloadConfig, SourceConfig, load_config
from moe_llm.downloader.base import BaseDownloader
from moe_llm.downloader.huggingface import HuggingFaceDownloader
from moe_llm.downloader.modelscope import ModelScopeDownloader
from moe_llm.manifest import ManifestManager
from moe_llm.reporter import generate_report, log_summary
from moe_llm.validator import validate_file_integrity, validate_shard_schema

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the dataset download, validation, and reporting pipeline."""

    def __init__(self, config_path: Union[str, Path]):
        self.config_path = Path(config_path)
        self.download_config: DownloadConfig = load_config(config_path)
        self.settings = self.download_config.settings
        self.manifest = ManifestManager(self.settings.manifest_path)
        self.retry_counts: Dict[str, int] = {}
        self.validation_failures: Dict[str, int] = {}

    def run(self, sample_mode: bool = False, source_filter: Optional[str] = None) -> None:
        """Execute the full pipeline for all configured sources."""
        sources = self.download_config.sources

        if source_filter:
            sources = [s for s in sources if s.name == source_filter]
            if not sources:
                logger.error(f"No source found matching filter: {source_filter}")
                return

        logger.info(f"Pipeline starting: {len(sources)} source(s) to process")
        if sample_mode:
            logger.info(
                f"Sample mode: limiting to {self.settings.sample_records_per_source} records per source"
            )

        for source in sources:
            logger.info(f"Processing source: {source.name} [{source.domain}]")
            try:
                self._process_source(source, sample_mode)
            except Exception as e:
                logger.error(f"Failed to process source '{source.name}': {e}", exc_info=True)
                self.validation_failures[source.name] = (
                    self.validation_failures.get(source.name, 0) + 1
                )

        # Generate final report
        report = generate_report(
            self.manifest,
            report_path=f"{self.settings.report_dir}/download_report.json",
            retry_counts=self.retry_counts,
            validation_failures=self.validation_failures,
        )
        log_summary(report)

    def _process_source(self, source: SourceConfig, sample_mode: bool) -> None:
        """Download, validate, and track a single source."""
        # Choose downloader
        downloader = self._get_downloader(source)

        # Download
        sample_size = self.settings.sample_records_per_source if sample_mode else None
        entries = downloader.download(source, self.manifest, sample_size)

        # Track retries
        self.retry_counts[source.name] = downloader.retry_count

        # Validate each downloaded shard
        failed = 0
        for entry in entries:
            if entry.status != "downloaded":
                continue

            # Integrity check
            valid, err = validate_file_integrity(entry.local_path, entry.sha256)
            if not valid:
                logger.error(f"Integrity check failed for {entry.local_path}: {err}")
                self.manifest.update_entry(entry.local_path, status="failed", error_message=err)
                failed += 1
                continue

            # Schema check
            schema_valid, schema_err, total, invalid = validate_shard_schema(
                entry.local_path, source.format
            )
            if not schema_valid:
                logger.warning(
                    f"Schema check for {entry.local_path}: {schema_err} "
                    f"({invalid}/{total} invalid)"
                )
                failed += 1

        self.validation_failures[source.name] = failed

        if not entries:
            logger.warning(f"Source '{source.name}': no entries produced (may already be complete)")

    def _get_downloader(self, source: SourceConfig) -> BaseDownloader:
        """Select the appropriate downloader based on source configuration."""
        dataset_name = source.url_or_hf_dataset.lower()

        # Check for ModelScope-specific patterns
        modelscope_indicators = ["modelscope", "damo/", "alibaba"]
        is_modelscope = any(ind in dataset_name for ind in modelscope_indicators)

        if is_modelscope:
            return ModelScopeDownloader(self.settings)

        # Default to HuggingFace for everything else
        return HuggingFaceDownloader(self.settings)
