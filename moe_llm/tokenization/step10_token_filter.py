"""Step 10: Token-Level Filtering.

Filters documents based on tokenization statistics:
- Minimum token count per domain
- Maximum tokens per document
- Tokens-per-character ratio
- .bin file existence and offset validity
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from moe_llm.preprocessing.common import write_report, safe_divide
from moe_llm.tokenization.common import load_tokenizer_config

logger = logging.getLogger(__name__)


def run_step10(config: dict, overwrite: bool = False) -> dict:
    """Execute Step 10: token-level filtering.

    Reads token_manifest.jsonl and splits into kept/rejected
    based on token-statistics thresholds.

    Returns summary report dict.
    """
    cfg = config["step10_token_filter"]
    paths = config["paths"]

    manifests_dir = Path(paths.get("manifests_dir", "manifests"))
    reports_dir = Path(paths["reports_dir"])

    input_path = manifests_dir / "token_manifest.jsonl"
    kept_path = manifests_dir / "token_filter_kept.jsonl"
    rejected_path = manifests_dir / "token_filter_rejected.jsonl"
    report_path = reports_dir / "token_filter_summary.json"

    if not input_path.exists():
        logger.error(f"Token manifest not found: {input_path}")
        return {"step": "step10_token_filter", "status": "error", "error": "manifest missing"}

    if kept_path.exists() and not overwrite:
        logger.info("Step 10 outputs exist, skipping")
        kept_count = sum(1 for _ in open(kept_path, "r", encoding="utf-8"))
        rejected_count = sum(1 for _ in open(rejected_path, "r", encoding="utf-8"))
        return {"step": "step10_token_filter", "status": "skipped", "existing_kept": kept_count, "existing_rejected": rejected_count}

    # Load thresholds
    min_tokens = cfg.get("min_tokens", {})
    max_tokens_per_char = cfg.get("max_tokens_per_char", {})
    max_tokens_per_doc = cfg.get("max_tokens_per_doc", 2_000_000)

    # Base dir for resolving relative bin_file paths
    tokenized_dir = Path(paths["output_dir"]) / config["step9_tokenize"]["output_dir"]

    logger.info(f"Step 10: max_tokens_per_doc={max_tokens_per_doc:,}")

    kept_count = 0
    rejected_count = 0
    reason_counter: Counter = Counter()
    domain_kept: Dict[str, int] = defaultdict(int)
    domain_rejected: Dict[str, int] = defaultdict(int)
    domain_total: Dict[str, int] = defaultdict(int)

    # Clear outputs
    for p in (kept_path, rejected_path):
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()

    kept_f = open(kept_path, "w", encoding="utf-8")
    rejected_f = open(rejected_path, "w", encoding="utf-8")

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                domain = rec.get("data_domain", "unknown")
                num_tokens = rec.get("num_tokens", 0)
                tokens_per_char = rec.get("tokens_per_char", 0)
                bin_file = rec.get("bin_file", "")

                domain_total[domain] += 1
                reasons: List[str] = []

                # Check min tokens
                min_tok = min_tokens.get(domain, 20)
                if num_tokens < min_tok:
                    reasons.append(f"too_few_tokens({num_tokens}<{min_tok})")

                # Check max tokens per doc
                if num_tokens > max_tokens_per_doc:
                    reasons.append(f"too_many_tokens({num_tokens}>{max_tokens_per_doc})")

                # Check token/char ratio
                max_ratio = max_tokens_per_char.get(domain, 3.0)
                if tokens_per_char > max_ratio:
                    reasons.append(f"tokens_per_char_too_high({tokens_per_char:.4f}>{max_ratio})")

                # Check bin file existence (resolve relative paths against tokenized dir)
                if not bin_file:
                    reasons.append("missing_bin_file")
                else:
                    bin_path = Path(bin_file)
                    if not bin_path.is_absolute():
                        bin_path = tokenized_dir / bin_file
                    if not bin_path.exists():
                        reasons.append("missing_bin_file")

                if reasons:
                    rec["token_filter"] = {"keep": False, "reasons": reasons}
                    rejected_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rejected_count += 1
                    domain_rejected[domain] += 1
                    for r in reasons:
                        cat = r.split("(")[0] if "(" in r else r
                        reason_counter[cat] += 1
                else:
                    rec["token_filter"] = {"keep": True, "reasons": []}
                    kept_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept_count += 1
                    domain_kept[domain] += 1
    finally:
        kept_f.close()
        rejected_f.close()

    total = kept_count + rejected_count

    # Domain summary
    domain_summary = {}
    for d in sorted(domain_total.keys()):
        domain_summary[d] = {
            "total": domain_total[d],
            "kept": domain_kept[d],
            "rejected": domain_rejected[d],
            "retention": round(safe_divide(domain_kept[d], domain_total[d]), 4),
        }

    report = {
        "step": "step10_token_filter",
        "status": "complete",
        "total_records": total,
        "kept": kept_count,
        "rejected": rejected_count,
        "retention_rate": round(safe_divide(kept_count, total), 4),
        "top_reject_reasons": reason_counter.most_common(20),
        "domain_summary": domain_summary,
        "kept_path": kept_path.as_posix(),
        "rejected_path": rejected_path.as_posix(),
    }

    write_report(report, report_path)
    logger.info(
        f"Step 10 complete: {kept_count} kept, {rejected_count} rejected "
        f"({safe_divide(kept_count, total):.1%} retention)"
    )
    logger.info(f"Top reject reasons: {reason_counter.most_common(5)}")
    return report