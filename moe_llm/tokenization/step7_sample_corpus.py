"""Step 7: Tokenizer Training Corpus Sampling.

Samples documents from the filtered/deduplicated dataset using
domain-weighted + quality-weighted stratified sampling to build
a representative tokenizer training corpus.
"""

import json
import logging
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from moe_llm.preprocessing.common import iter_jsonl_records, write_report
from moe_llm.tokenization.common import load_tokenizer_config

logger = logging.getLogger(__name__)


def run_step7(config: dict, max_files: Optional[int] = None, overwrite: bool = False) -> dict:
    """Execute Step 7: sample tokenizer training corpus.

    Args:
        config: Full tokenizer config dict.
        max_files: Limit input files for dev/testing.
        overwrite: Force re-run even if output exists.

    Returns:
        Summary report dict.
    """
    cfg = config["step7_corpus"]
    paths = config["paths"]

    input_dir = Path(paths["input_dir"])
    output_dir = Path(cfg["output_dir"])
    reports_dir = Path(paths["reports_dir"])

    txt_path = output_dir / "tokenizer_train.txt"
    manifest_path = output_dir / "tokenizer_train_manifest.jsonl"
    report_path = reports_dir / "tokenizer_corpus_summary.json"

    if txt_path.exists() and not overwrite:
        logger.info("Step 7 output exists, skipping (use overwrite to re-run)")
        existing_chars = txt_path.stat().st_size if txt_path.exists() else 0
        return {"step": "step7_corpus", "status": "skipped", "existing_chars": existing_chars}

    domain_mix = cfg.get("domain_mix", {})
    quality_weight = cfg.get("quality_weight", {"A": 1.0, "B": 0.7, "C": 0.3, "D": 0.0})
    max_chars_total = cfg.get("max_chars_total", 100_000_000)
    max_chars_per_doc = cfg.get("max_chars_per_doc", 200_000)
    min_chars_per_doc = cfg.get("min_chars_per_doc", 50)
    seed = cfg.get("seed", 42)

    random.seed(seed)
    logger.info(
        f"Step 7: max_chars_total={max_chars_total:,}, seed={seed}"
    )

    # Discover input files
    if input_dir.is_dir():
        input_files = sorted(input_dir.glob("**/*.jsonl"))
    else:
        # Single file or glob
        input_files = [input_dir] if input_dir.exists() else list(Path(".").glob(str(input_dir)))

    if not input_files:
        logger.warning(f"No input files found: {input_dir}")
        return {"step": "step7_corpus", "status": "no_input"}

    if max_files:
        input_files = input_files[:max_files]

    logger.info(f"Scanning {len(input_files)} input file(s)")

    # Pass 1: collect docs by domain + bucket
    domain_buckets: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    total_docs = 0

    for fpath in input_files:
        for rec in iter_jsonl_records(fpath):
            text = rec.get("text", "")
            if not text or len(text) < min_chars_per_doc:
                continue
            domain = rec.get("data_domain", "unknown")
            bucket = rec.get("quality_bucket", "C")
            domain_buckets[domain][bucket].append(rec)
            total_docs += 1

    logger.info(f"Scanned {total_docs} valid docs across {len(domain_buckets)} domains")

    # Pass 2: sample per domain
    sampled: List[dict] = []
    domain_stats: Dict[str, dict] = {}

    for domain, total_ratio in domain_mix.items():
        domain_chars_target = int(max_chars_total * total_ratio)
        domain_chars_collected = 0
        domain_docs = 0

        buckets_data = domain_buckets.get(domain, {})
        if not buckets_data:
            logger.warning(f"No documents for domain: {domain}")
            continue

        # Sample in order: A, B, C (weighted by quality)
        for bucket in ["A", "B", "C"]:
            bucket_docs = buckets_data.get(bucket, [])
            if not bucket_docs:
                continue

            random.shuffle(bucket_docs)

            for doc in bucket_docs:
                if domain_chars_collected >= domain_chars_target:
                    break

                text = doc.get("text", "")
                num_chars_original = len(text)
                num_chars_used = min(num_chars_original, max_chars_per_doc)
                text_sample = text[:max_chars_per_doc]

                sampled.append({
                    "text": text_sample,
                    "doc_id": doc.get("id", ""),
                    "source_dataset": doc.get("source_dataset", ""),
                    "data_domain": domain,
                    "quality_bucket": bucket,
                    "num_chars_original": num_chars_original,
                    "num_chars_used": num_chars_used,
                    "sample_weight": quality_weight.get(bucket, 0.5),
                    "truncated": num_chars_original > num_chars_used,
                })

                domain_chars_collected += num_chars_used
                domain_docs += 1

            if domain_chars_collected >= domain_chars_target:
                break

        domain_stats[domain] = {
            "target_chars": domain_chars_target,
            "collected_chars": domain_chars_collected,
            "num_docs": domain_docs,
        }
        logger.info(
            f"  {domain}: {domain_docs} docs, {domain_chars_collected:,} chars "
            f"(target: {domain_chars_target:,})"
        )

    # Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write train.txt
    with open(txt_path, "w", encoding="utf-8") as f:
        for doc in sampled:
            f.write(doc["text"] + "\n")
    logger.info(f"Written {len(sampled)} docs to {txt_path}")

    # Write manifest
    manifest_dir = output_dir
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for doc in sampled:
            entry = {k: v for k, v in doc.items() if k != "text"}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Bucket distribution
    bucket_dist: Dict[str, int] = defaultdict(int)
    for doc in sampled:
        bucket_dist[doc["quality_bucket"]] += 1

    total_chars = sum(d["num_chars_used"] for d in sampled)
    report = {
        "step": "step7_corpus",
        "status": "complete",
        "total_docs_sampled": len(sampled),
        "total_chars_sampled": total_chars,
        "total_size_mb": round(total_chars / (1024 * 1024), 2),
        "domain_stats": domain_stats,
        "bucket_distribution": dict(bucket_dist),
        "train_txt_path": txt_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
    }

    write_report(report, report_path)
    logger.info(f"Step 7 complete: {len(sampled)} docs, {total_chars:,} chars")
    return report