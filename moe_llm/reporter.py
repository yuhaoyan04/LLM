"""Summary report generation for the download pipeline."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Union

from moe_llm.manifest import ManifestManager

logger = logging.getLogger(__name__)


def generate_report(
    manifest: ManifestManager,
    report_path: Union[str, Path] = "reports/download_report.json",
    retry_counts: Optional[Dict[str, int]] = None,
    validation_failures: Optional[Dict[str, int]] = None,
) -> dict:
    """
    Generate a summary report from the manifest.

    Returns the report as a dict.
    """
    retry_counts = retry_counts or {}
    validation_failures = validation_failures or {}

    entries = manifest.all_entries()

    # Aggregate by source
    source_summaries: Dict[str, dict] = {}
    for entry in entries:
        src = entry.source_name
        if src not in source_summaries:
            source_summaries[src] = {
                "source_name": src,
                "total_files": 0,
                "total_records": 0,
                "total_size_bytes": 0,
                "downloaded_files": 0,
                "failed_files": 0,
            }
        s = source_summaries[src]
        s["total_files"] += 1
        if entry.status == "downloaded":
            s["total_records"] += entry.num_records
            s["total_size_bytes"] += entry.size_bytes
            s["downloaded_files"] += 1
        elif entry.status == "failed":
            s["failed_files"] += 1

    # Add retry and validation stats
    for src_name, summary in source_summaries.items():
        summary["retry_count"] = retry_counts.get(src_name, 0)
        summary["validation_failures"] = validation_failures.get(src_name, 0)
        summary["total_size_gb"] = round(summary["total_size_bytes"] / (1024 ** 3), 2)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_sources": len(source_summaries),
        "total_files": sum(s["total_files"] for s in source_summaries.values()),
        "total_records": sum(s["total_records"] for s in source_summaries.values()),
        "total_size_bytes": sum(s["total_size_bytes"] for s in source_summaries.values()),
        "total_size_gb": round(
            sum(s["total_size_bytes"] for s in source_summaries.values()) / (1024 ** 3), 2
        ),
        "total_failed_files": sum(s["failed_files"] for s in source_summaries.values()),
        "sources": sorted(source_summaries.values(), key=lambda x: x["source_name"]),
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Report written to {report_path}")
    return report


def log_summary(report: dict) -> None:
    """Print a human-readable summary of the report."""
    print("\n" + "=" * 60)
    print("  DOWNLOAD SUMMARY REPORT")
    print("=" * 60)
    print(f"  Generated:        {report['generated_at']}")
    print(f"  Total sources:    {report['total_sources']}")
    print(f"  Total files:      {report['total_files']}")
    print(f"  Total records:    {report['total_records']:,}")
    print(f"  Total size:       {report['total_size_gb']:.2f} GB")
    print(f"  Failed files:     {report['total_failed_files']}")
    print("-" * 60)
    for src in report["sources"]:
        status = "OK" if src["failed_files"] == 0 else f"{src['failed_files']} FAILED"
        print(
            f"  [{status:>10}] {src['source_name']:<25s} "
            f"{src['downloaded_files']:>4d} files  "
            f"{src['total_records']:>12,} recs  "
            f"{src['total_size_gb']:>8.2f} GB"
        )
    print("=" * 60 + "\n")
