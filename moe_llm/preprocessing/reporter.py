"""Pipeline-level summary reporter — aggregates step reports into a single overview."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from moe_llm.preprocessing.common import write_report

logger = logging.getLogger(__name__)


def aggregate_reports(reports: List[dict]) -> dict:
    """Aggregate individual step reports into a pipeline summary."""
    if not reports:
        return {"status": "no_reports"}

    total_input = 0
    total_output = 0
    step_summaries = []

    for report in reports:
        step_name = report.get("step", "unknown")
        status = report.get("status", "unknown")
        kept = report.get("kept", 0)
        total = report.get("total_records", 0)
        retention = report.get("retention_rate", 0)
        elapsed = report.get("elapsed_seconds", 0)

        step_summaries.append({
            "step": step_name,
            "status": status,
            "input": total,
            "output": kept if kept else total,
            "retention": retention,
            "elapsed_seconds": elapsed,
            "top_reject_reasons": report.get("top_reject_reasons", []),
            "bucket_distribution": report.get("bucket_distribution"),
        })

        if status == "complete":
            if step_name in ("step1_normalize",):
                total_input = total
            elif step_name in ("step6_near_dedup",):
                total_output = kept

    total_retention = (total_output / total_input) if total_input > 0 else 0

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_steps": len(reports),
        "completed_steps": sum(1 for r in reports if r.get("status") == "complete"),
        "input_records": total_input,
        "output_records": total_output,
        "overall_retention": round(total_retention, 4),
        "total_elapsed_seconds": round(sum(r.get("elapsed_seconds", 0) for r in reports), 1),
        "steps": step_summaries,
    }


def log_pipeline_summary(aggregate: dict) -> None:
    """Print a human-readable pipeline summary."""
    print("\n" + "=" * 70)
    print("  PREPROCESSING PIPELINE SUMMARY")
    print("=" * 70)
    print(f"  Generated:      {aggregate.get('generated_at', '')}")
    print(f"  Steps run:      {aggregate.get('completed_steps', 0)}/{aggregate.get('total_steps', 0)}")
    print(f"  Input records:  {aggregate.get('input_records', 0):,}")
    print(f"  Output records: {aggregate.get('output_records', 0):,}")
    print(f"  Overall retention: {aggregate.get('overall_retention', 0):.2%}")
    print(f"  Total time:     {aggregate.get('total_elapsed_seconds', 0):.1f}s")
    print("-" * 70)
    for step in aggregate.get("steps", []):
        status_icon = "[OK]" if step["status"] == "complete" else "[SKIP]"
        retention = f"{step.get('retention', 0):.1%}" if step.get('retention') else "N/A"
        elapsed = f"{step.get('elapsed_seconds', 0):.1f}s"
        print(
            f"  {status_icon} {step['step']:<22s} "
            f"in={step.get('input', 0):>10,}  "
            f"out={step.get('output', 0):>10,}  "
            f"ret={retention:>8s}  "
            f"t={elapsed}"
        )
        # Show top reject reasons if present
        reasons = step.get("top_reject_reasons", [])
        if reasons:
            top3 = reasons[:3]
            reason_str = ", ".join(f"{r[0]}:{r[1]}" if isinstance(r, list) else str(r) for r in top3)
            print(f"         Top rejects: {reason_str}")
        # Show bucket distribution if present
        buckets = step.get("bucket_distribution")
        if buckets:
            print(f"         Buckets: {buckets}")
    print("=" * 70 + "\n")
