"""Step 9: Full Tokenization — tokenize all documents to .bin + .idx format.

Streams documents from JSONL, tokenizes each, appends EOS, and writes
uint32 .bin files with per-document .idx.jsonl manifests.
"""

import json
import logging
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from moe_llm.preprocessing.common import iter_jsonl_records, write_report
from moe_llm.tokenization.common import (
    ProgressTracker,
    ShardWriter,
    load_tokenizer_config,
)

logger = logging.getLogger(__name__)


def _load_hf_tokenizer(tokenizer_dir: Path):
    """Load a HuggingFace tokenizer from directory."""
    from tokenizers import Tokenizer
    tok_path = tokenizer_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {tokenizer_dir}")
    return Tokenizer.from_file(str(tok_path))


def _get_eos_id(tokenizer_dir: Path) -> int:
    """Read EOS token ID from tokenizer_config.json."""
    config_path = tokenizer_dir / "tokenizer_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            cfg = json.load(f)
            return cfg.get("eos_token_id", 0)
    return 0


def run_step9(
    config: dict,
    max_files: Optional[int] = None,
    max_records: Optional[int] = None,
    overwrite: bool = False,
    log_every: int = 10000,
) -> dict:
    """Execute Step 9: full tokenization to .bin + .idx.

    Returns summary report dict.
    """
    cfg = config["step9_tokenize"]
    paths = config["paths"]
    tokenizer_cfg = config.get("step8_tokenizer", {})

    input_dir = Path(paths["input_dir"])
    output_dir = Path(paths["output_dir"]) / cfg["output_dir"]
    tokenizer_dir = Path(tokenizer_cfg.get("output_dir", "tokenizer/tokenizer_v1"))
    rejected_dir = output_dir / cfg.get("rejected_dir", "rejected")
    reports_dir = Path(paths["reports_dir"])
    manifests_dir = Path(paths.get("manifests_dir", "manifests"))

    shard_max_tokens = cfg.get("shard_max_tokens", 100_000_000)
    shard_by_domain = cfg.get("shard_by_domain", True)

    progress_path = output_dir / "progress.json"

    # Output paths
    manifest_path = manifests_dir / "token_manifest.jsonl"
    report_path = reports_dir / "tokenize_summary.json"
    rejected_path = rejected_dir / "tokenize_rejected.jsonl"

    # Check resume
    if manifest_path.exists() and not overwrite:
        logger.info("Step 9 manifest exists, skipping (use --overwrite to re-run)")
        return {"step": "step9_tokenize", "status": "skipped"}

    # Load tokenizer
    try:
        tokenizer = _load_hf_tokenizer(tokenizer_dir)
        eos_id = _get_eos_id(tokenizer_dir)
    except Exception as e:
        logger.error(f"Failed to load tokenizer: {e}")
        return {"step": "step9_tokenize", "status": "error", "error": str(e)}

    vocab_size = tokenizer.get_vocab_size()
    logger.info(f"Tokenizer loaded: vocab_size={vocab_size}, eos_id={eos_id}")

    # Discover files
    if input_dir.is_file():
        input_files = [input_dir]
    elif input_dir.is_dir():
        input_files = sorted(input_dir.glob("**/*.jsonl"))
    else:
        input_files = sorted(Path(".").glob(str(input_dir)))

    if not input_files:
        logger.warning(f"No input files found: {input_dir}")
        return {"step": "step9_tokenize", "status": "no_input"}

    if max_files:
        input_files = input_files[:max_files]

    tracker = ProgressTracker(progress_path)
    pending = [f for f in input_files if not tracker.is_complete(f.as_posix())]
    logger.info(
        f"Found {len(input_files)} input file(s), "
        f"{len(pending)} pending, {tracker.count} completed"
    )

    if not pending:
        logger.info("All input files already processed")
        return {"step": "step9_tokenize", "status": "skipped"}

    # Prepare outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    # Clear rejected log
    if rejected_path.exists():
        rejected_path.unlink()

    # ShardWriters per domain
    shard_writers: Dict[str, ShardWriter] = {}

    def _get_writer(domain: str) -> ShardWriter:
        if domain not in shard_writers:
            sw = ShardWriter(output_dir, domain, shard_max_tokens)
            shard_writers[domain] = sw
        return shard_writers[domain]

    # Stats
    stats_root = {
        "total_docs": 0, "total_tokens": 0, "total_chars": 0,
        "rejected": 0,
    }
    by_domain: Dict[str, dict] = defaultdict(lambda: {"docs": 0, "tokens": 0, "chars": 0})
    by_source: Dict[str, dict] = defaultdict(lambda: {"docs": 0, "tokens": 0})
    reject_reasons: Counter = Counter()

    start_time = time.time()
    last_log = start_time
    batch_tokens = 0

    manifest_file = open(manifest_path, "a", encoding="utf-8")
    try:
        for fpath in pending:
            logger.info(f"Tokenizing: {fpath}")
            file_docs = 0

            for rec in iter_jsonl_records(fpath):
                doc_id = rec.get("id", "")
                text = rec.get("text", "")
                domain = rec.get("data_domain", "unknown")
                source = rec.get("source_dataset", "unknown")
                bucket = rec.get("quality_bucket", "")

                # Rejection checks
                if not text:
                    _log_rejected(rejected_path, doc_id, source, domain, "empty_text")
                    reject_reasons["empty_text"] += 1
                    stats_root["rejected"] += 1
                    continue

                try:
                    encoded = tokenizer.encode(text)
                    ids = encoded.ids
                except Exception as e:
                    _log_rejected(rejected_path, doc_id, source, domain, "encode_error", str(e))
                    reject_reasons["encode_error"] += 1
                    stats_root["rejected"] += 1
                    continue

                if len(ids) == 0:
                    _log_rejected(rejected_path, doc_id, source, domain, "too_few_tokens")
                    reject_reasons["too_few_tokens"] += 1
                    stats_root["rejected"] += 1
                    continue

                if len(ids) > shard_max_tokens:
                    _log_rejected(rejected_path, doc_id, source, domain, "too_many_tokens")
                    reject_reasons["too_many_tokens"] += 1
                    stats_root["rejected"] += 1
                    continue

                # Append EOS
                ids.append(eos_id)

                # Write to shard
                writer = _get_writer(domain) if shard_by_domain else _get_writer("all")
                idx_entry = writer.add_document(ids, {
                    "doc_id": doc_id,
                    "source_dataset": source,
                    "quality_bucket": bucket,
                    "num_chars": len(text),
                })

                if idx_entry:
                    idx_entry["tokenizer_version"] = tokenizer_dir.name
                    manifest_file.write(json.dumps(idx_entry, ensure_ascii=False) + "\n")

                # Update stats
                num_tokens = len(ids)
                stats_root["total_docs"] += 1
                stats_root["total_tokens"] += num_tokens
                stats_root["total_chars"] += len(text)
                by_domain[domain]["docs"] += 1
                by_domain[domain]["tokens"] += num_tokens
                by_domain[domain]["chars"] += len(text)
                by_source[source]["docs"] += 1
                by_source[source]["tokens"] += num_tokens

                file_docs += 1
                batch_tokens += num_tokens

                # Progress logging
                if stats_root["total_docs"] % log_every == 0:
                    now = time.time()
                    elapsed = now - last_log
                    speed = log_every / elapsed if elapsed > 0 else 0
                    tok_speed = batch_tokens / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"  docs={stats_root['total_docs']:,} tokens={stats_root['total_tokens']:,} "
                        f"speed={speed:.0f} docs/s, {tok_speed:.0f} tok/s"
                    )
                    last_log = now
                    batch_tokens = 0

                if max_records and stats_root["total_docs"] >= max_records:
                    break

            tracker.mark_complete(fpath.as_posix())
            logger.info(f"  Completed {fpath}: {file_docs} docs")

            if max_records and stats_root["total_docs"] >= max_records:
                break
    finally:
        manifest_file.close()
        for writer in shard_writers.values():
            writer.finish()

    elapsed = time.time() - start_time

    # Build domain stats
    domain_stats_out = {}
    for d, s in by_domain.items():
        domain_stats_out[d] = {
            "docs": s["docs"],
            "tokens": s["tokens"],
            "chars": s["chars"],
            "avg_tokens_per_char": round(
                s["tokens"] / max(s["chars"], 1), 4
            ),
        }

    source_stats_out = {}
    for src, s in by_source.items():
        source_stats_out[src] = {"docs": s["docs"], "tokens": s["tokens"]}

    total = stats_root["total_docs"]
    report = {
        "step": "step9_tokenize",
        "status": "complete",
        "tokenizer_version": tokenizer_dir.name,
        "num_docs": total,
        "num_rejected": stats_root["rejected"],
        "total_tokens": stats_root["total_tokens"],
        "total_chars": stats_root["total_chars"],
        "avg_tokens_per_doc": round(stats_root["total_tokens"] / max(total, 1), 1),
        "avg_tokens_per_char": round(
            stats_root["total_tokens"] / max(stats_root["total_chars"], 1), 4
        ),
        "by_domain": domain_stats_out,
        "by_source_dataset": source_stats_out,
        "rejection_reasons": dict(reject_reasons),
        "elapsed_seconds": round(elapsed, 1),
        "records_per_second": round(total / elapsed, 1) if elapsed > 0 else 0,
        "manifest_path": manifest_path.as_posix(),
    }

    write_report(report, report_path)
    logger.info(
        f"Step 9 complete: {total} docs tokenized, {stats_root['total_tokens']:,} tokens, "
        f"{stats_root['rejected']} rejected"
    )
    return report


def _log_rejected(path: Path, doc_id: str, source: str, domain: str, reason: str, error: str = "") -> None:
    """Append a rejected record to the rejection log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "doc_id": doc_id,
        "source_dataset": source,
        "data_domain": domain,
        "reason": reason,
        "error": error,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")