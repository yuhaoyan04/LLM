"""Step 6: Near Deduplication — MinHash/LSH-based fuzzy dedup.

Uses datasketch MinHash + LSH to find near-duplicate document clusters.
Within each cluster, the record with the highest quality_score is kept.

Only applied to configured domains (web text + math, not code/QA).
"""

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

from moe_llm.preprocessing.common import (
    iter_jsonl_records,
    load_preprocessing_config,
    normalize_for_dedup,
    safe_divide,
    write_report,
)

logger = logging.getLogger(__name__)


def _tokenize_ngrams(text: str, n: int) -> List[str]:
    """Split text into character n-grams for MinHash."""
    if len(text) < n:
        return [text]
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def run_step6(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 6 near deduplication. Returns summary report dict."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        logger.error("datasketch not installed. Run: pip install datasketch")
        return {"step": "step6_near_dedup", "status": "error", "error": "datasketch not installed"}

    cfg = config["step6"]
    paths = config["paths"]
    step5_dir = Path(paths["output_dir"]) / config["step5"]["output_subdir"]
    output_dir = Path(paths["output_dir"]) / cfg["output_subdir"]
    reports_dir = Path(paths["reports_dir"])

    input_path = step5_dir / "kept.jsonl"
    kept_path = output_dir / "kept.jsonl"
    duplicates_path = output_dir / "duplicates.jsonl"
    cluster_manifest_path = output_dir / "cluster_manifest.jsonl"

    if not input_path.exists():
        logger.error(f"Step 5 output not found: {input_path}")
        return {"step": "step6_near_dedup", "status": "error", "error": "step5 output missing"}

    if kept_path.exists() and not overwrite:
        logger.info(f"Step 6 output exists, skipping")
        kept = sum(1 for _ in open(kept_path, "r", encoding="utf-8"))
        dups = sum(1 for _ in open(duplicates_path, "r", encoding="utf-8")) if duplicates_path.exists() else 0
        return {"step": "step6_near_dedup", "status": "skipped", "existing_kept": kept, "existing_duplicates": dups}

    apply_domains = set(cfg.get("apply_to_domains", ["chinese", "english", "code", "math"]))
    num_perm = cfg.get("num_perm", 128)
    threshold = cfg.get("threshold", 0.8)
    n_gram = cfg.get("n_gram", 5)
    lsh_bands = cfg.get("lsh_bands", 16)
    lsh_rows = cfg.get("lsh_rows", 8)

    logger.info(
        f"Step 6: MinHash(num_perm={num_perm}, n={n_gram}), "
        f"LSH(threshold={threshold}, bands={lsh_bands}), "
        f"applying to domains: {apply_domains}"
    )

    start_time = datetime.now(timezone.utc)

    # Build MinHash signatures and LSH index
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, params=(lsh_bands, lsh_rows))
    records_dict: Dict[str, dict] = {}  # record_id → record
    domain_records: Dict[str, List[str]] = defaultdict(list)  # domain → [record_ids]

    total = 0
    applicable = 0

    logger.info("Step 6: building MinHash signatures and LSH index...")
    for rec in iter_jsonl_records(input_path):
        rec_id = rec.get("id", "")
        domain = rec.get("data_domain", "")
        text = rec.get("text", "")

        records_dict[rec_id] = rec
        domain_records[domain].append(rec_id)
        total += 1

        if domain in apply_domains and text:
            applicable += 1
            normalized = normalize_for_dedup(text, domain)
            ngrams = _tokenize_ngrams(normalized, n_gram)

            mh = MinHash(num_perm=num_perm)
            for ng in ngrams:
                mh.update(ng.encode("utf-8"))

            lsh.insert(rec_id, mh)

    logger.info(f"Indexed {applicable}/{total} records into LSH (rest not in target domains)")

    # Find clusters via LSH queries
    logger.info("Step 6: finding near-duplicate clusters...")
    clusters: Dict[str, Set[str]] = {}  # cluster_leader → {member_ids}
    assigned: Set[str] = set()

    for domain in apply_domains:
        for rec_id in domain_records.get(domain, []):
            if rec_id in assigned:
                continue
            text = records_dict[rec_id].get("text", "")
            if not text:
                assigned.add(rec_id)
                continue

            normalized = normalize_for_dedup(text, domain)
            ngrams = _tokenize_ngrams(normalized, n_gram)
            mh = MinHash(num_perm=num_perm)
            for ng in ngrams:
                mh.update(ng.encode("utf-8"))

            neighbors = lsh.query(mh)
            cluster_set = set(neighbors) | {rec_id}

            # Find best quality record in cluster as leader
            best_id = rec_id
            best_score = records_dict[rec_id].get("quality_score", 0.0)
            for nid in cluster_set:
                score = records_dict.get(nid, {}).get("quality_score", 0.0)
                if score > best_score:
                    best_score = score
                    best_id = nid

            if best_id not in clusters:
                clusters[best_id] = set()

            for nid in cluster_set:
                if nid != best_id:
                    clusters[best_id].add(nid)
                assigned.add(nid)

    # Build winner/member sets
    winner_ids: Set[str] = set(clusters.keys())
    # Also keep records from non-applicable domains unchanged
    for domain, rec_ids in domain_records.items():
        if domain not in apply_domains:
            winner_ids.update(rec_ids)

    # Ensure all records are accounted for
    all_assigned_ids: Set[str] = set()
    for leader, members in clusters.items():
        all_assigned_ids.add(leader)
        all_assigned_ids.update(members)
    # Non-applicable domain records not in any cluster
    for rec_id in records_dict:
        if rec_id not in all_assigned_ids:
            winner_ids.add(rec_id)

    # Write outputs
    logger.info("Step 6: writing kept/duplicates...")
    kept_count = 0
    duplicate_count = 0

    # Clear existing
    output_dir.mkdir(parents=True, exist_ok=True)
    for p in (kept_path, duplicates_path, cluster_manifest_path):
        if p.exists():
            p.unlink()

    # Build cluster manifest
    with open(cluster_manifest_path, "w", encoding="utf-8") as cmf:
        for leader, members in clusters.items():
            cluster_entry = {
                "cluster_leader": leader,
                "cluster_size": len(members) + 1,
                "member_ids": list(members),
                "leader_score": records_dict.get(leader, {}).get("quality_score", 0.0),
            }
            cmf.write(json.dumps(cluster_entry, ensure_ascii=False) + "\n")

    kept_records: List[dict] = []
    dup_records: List[dict] = []
    chunk_size = 10000

    def _append_jsonl(records: List[dict], path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush():
        nonlocal kept_count, duplicate_count
        if kept_records:
            _append_jsonl(kept_records, kept_path)
            kept_count += len(kept_records)
            kept_records.clear()
        if dup_records:
            _append_jsonl(dup_records, duplicates_path)
            duplicate_count += len(dup_records)
            dup_records.clear()

    for rec_id, rec in records_dict.items():
        if rec_id in winner_ids:
            kept_records.append(rec)
        else:
            # Find which cluster this record belongs to
            cluster_leader = None
            for leader, members in clusters.items():
                if rec_id in members:
                    cluster_leader = leader
                    break
            rec["near_dup_cluster_leader"] = cluster_leader or "unknown"
            dup_records.append(rec)

        if len(kept_records) >= chunk_size or len(dup_records) >= chunk_size:
            _flush()

    _flush()

    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

    report = {
        "step": "step6_near_dedup",
        "status": "complete",
        "total_records": total,
        "kept": kept_count,
        "duplicates": duplicate_count,
        "num_clusters": len(clusters),
        "retention_rate": round(safe_divide(kept_count, total), 4),
        "config": {
            "num_perm": num_perm,
            "threshold": threshold,
            "n_gram": n_gram,
            "lsh_bands": lsh_bands,
            "applied_domains": list(apply_domains),
        },
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(total / elapsed, 1) if elapsed > 0 else 0,
        "kept_path": kept_path.as_posix(),
        "duplicates_path": duplicates_path.as_posix(),
        "cluster_manifest_path": cluster_manifest_path.as_posix(),
    }

    report_path = reports_dir / "step6_near_dedup_report.json"
    write_report(report, report_path)

    logger.info(
        f"Step 6 complete: {kept_count} kept, {duplicate_count} duplicates, "
        f"{len(clusters)} clusters ({safe_divide(kept_count, total):.1%} retention)"
    )
    return report


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/preprocessing.yaml"
    cfg = load_preprocessing_config(config_path)
    run_step6(cfg)
