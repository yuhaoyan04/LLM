#!/usr/bin/env python3
"""Unified CLI for the MOE-LLM pre-training data pipeline.

Usage:
    moe-llm download --config config/sources.yaml
    moe-llm download --sample

    moe-llm preprocess --step all
    moe-llm preprocess --step 1-3
    moe-llm preprocess --dry-run

    moe-llm sample-corpus
    moe-llm train-tokenizer
    moe-llm tokenize
    moe-llm token-filter
    moe-llm pack

    moe-llm inspect --packed-file ... --tokenizer-dir ...

    moe-llm run-all   # Run the entire pipeline end-to-end
"""

import argparse
import logging
import sys
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Subcommand: download
# ---------------------------------------------------------------------------

def cmd_download(args):
    """Stage 1: Download raw datasets from HuggingFace / ModelScope."""
    from moe_llm.pipeline import Pipeline

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config file not found: {args.config}")
        sys.exit(1)

    pipeline = Pipeline(config_path)
    pipeline.run(
        sample_mode=args.sample,
        source_filter=args.source,
    )


def add_download_parser(subparsers):
    p = subparsers.add_parser("download", help="Download raw datasets (Stage 1)")
    p.add_argument("--config", default="config/sources.yaml", help="Path to sources YAML config")
    p.add_argument("--sample", action="store_true", help="Download small samples (~50K records per source)")
    p.add_argument("--source", default=None, help="Download only the specified source by name")
    p.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    p.set_defaults(func=cmd_download)


# ---------------------------------------------------------------------------
# Subcommand: preprocess
# ---------------------------------------------------------------------------

def cmd_preprocess(args):
    """Stage 2: Preprocessing steps 1-6."""
    from moe_llm.preprocessing.common import load_preprocessing_config, write_report
    from moe_llm.preprocessing.reporter import aggregate_reports, log_pipeline_summary

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config file not found: {args.config}")
        sys.exit(1)

    config = load_preprocessing_config(config_path)
    steps = _parse_step_range(args.step)
    paths = config["paths"]

    logger = logging.getLogger("pipeline")
    logger.info(f"Steps to run: {steps}")

    if args.dry_run:
        step_names = {
            1: "step1_normalize", 2: "step2_statistics", 3: "step3_filter",
            4: "step4_scoring", 5: "step5_exact_dedup", 6: "step6_near_dedup",
        }
        print("\nDRY RUN — would execute:")
        for s in steps:
            print(f"  Step {s}: {step_names.get(s, 'unknown')}")
        print(f"  Overwrite: {args.overwrite}")
        return

    step_map = {
        1: ("step1_normalize", "run_step1"),
        2: ("step2_statistics", "run_step2"),
        3: ("step3_filter", "run_step3"),
        4: ("step4_scoring", "run_step4"),
        5: ("step5_exact_dedup", "run_step5"),
        6: ("step6_near_dedup", "run_step6"),
    }

    reports = []
    for step_num in steps:
        module_name, func_name = step_map.get(step_num, (None, None))
        if not module_name:
            logger.warning(f"Unknown step: {step_num}")
            continue

        logger.info(f"{'='*50}")
        logger.info(f"Running Step {step_num}: {module_name}")
        logger.info(f"{'='*50}")

        try:
            import importlib
            module = importlib.import_module(f"moe_llm.preprocessing.{module_name}")
            run_func = getattr(module, func_name)
            report = run_func(config, overwrite=args.overwrite)
            reports.append(report)
        except Exception as e:
            logger.error(f"Step {step_num} failed: {e}", exc_info=True)
            reports.append({"step": module_name, "status": "error", "error": str(e)})

    aggregate = aggregate_reports(reports)
    report_path = Path(paths["reports_dir"]) / "pipeline_summary.json"
    write_report(aggregate, report_path)
    log_pipeline_summary(aggregate)


def _parse_step_range(step_arg: str):
    step_arg = step_arg.strip().lower()
    if step_arg == "all":
        return [1, 2, 3, 4, 5, 6]
    if "-" in step_arg:
        parts = step_arg.split("-")
        if len(parts) == 2:
            return list(range(int(parts[0]), int(parts[1]) + 1))
    return [int(s.strip()) for s in step_arg.split(",")]


def add_preprocess_parser(subparsers):
    p = subparsers.add_parser("preprocess", help="Preprocessing pipeline (Stage 2, steps 1-6)")
    p.add_argument("--config", default="config/preprocessing.yaml", help="Path to preprocessing YAML config")
    p.add_argument("--step", default="all", help="Step(s) to run: 'all', '1-3', '4', '1,3,5'")
    p.add_argument("--overwrite", action="store_true", help="Force re-run even if outputs exist")
    p.add_argument("--dry-run", action="store_true", help="Show what would be done without executing")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(func=cmd_preprocess)


# ---------------------------------------------------------------------------
# Subcommand: sample-corpus
# ---------------------------------------------------------------------------

def cmd_sample_corpus(args):
    """Stage 3, Step 7: Sample tokenizer training corpus."""
    from moe_llm.tokenization.common import load_tokenizer_config
    from moe_llm.tokenization.step7_sample_corpus import run_step7

    config = load_tokenizer_config(args.config)
    if args.input_dir:
        config["paths"]["input_dir"] = args.input_dir
    if args.max_chars_total:
        config["step7_corpus"]["max_chars_total"] = args.max_chars_total
    if args.output:
        config["step7_corpus"]["output_dir"] = str(Path(args.output).parent)
    if args.manifest:
        config["step7_corpus"]["manifest_path"] = args.manifest

    run_step7(config, max_files=args.max_files, overwrite=args.overwrite)


def add_sample_corpus_parser(subparsers):
    p = subparsers.add_parser("sample-corpus", help="Sample tokenizer training corpus (Step 7)")
    p.add_argument("--config", default="config/tokenizer_config.yaml")
    p.add_argument("--input-dir", default=None, help="Override input directory")
    p.add_argument("--output", default=None, help="Override output .txt path")
    p.add_argument("--manifest", default=None, help="Override manifest path")
    p.add_argument("--max-chars-total", type=int, default=None)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_sample_corpus)


# ---------------------------------------------------------------------------
# Subcommand: train-tokenizer
# ---------------------------------------------------------------------------

def cmd_train_tokenizer(args):
    """Stage 3, Step 8: Train BPE tokenizer."""
    from moe_llm.tokenization.common import load_tokenizer_config
    from moe_llm.tokenization.step8_train_tokenizer import run_step8

    config = load_tokenizer_config(args.config)
    if args.output_dir:
        config["step8_tokenizer"]["output_dir"] = args.output_dir
    if args.vocab_size:
        config["step8_tokenizer"]["vocab_size"] = args.vocab_size
    if args.min_frequency:
        config["step8_tokenizer"]["min_frequency"] = args.min_frequency

    report = run_step8(config, overwrite=args.overwrite)
    if report.get("status") == "error":
        sys.exit(1)


def add_train_tokenizer_parser(subparsers):
    p = subparsers.add_parser("train-tokenizer", help="Train BPE tokenizer (Step 8)")
    p.add_argument("--config", default="config/tokenizer_config.yaml")
    p.add_argument("--output-dir", default=None, help="Output directory for tokenizer")
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--min-frequency", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_train_tokenizer)


# ---------------------------------------------------------------------------
# Subcommand: tokenize
# ---------------------------------------------------------------------------

def cmd_tokenize(args):
    """Stage 4, Step 9: Full dataset tokenization."""
    from moe_llm.tokenization.common import load_tokenizer_config
    from moe_llm.tokenization.step9_tokenize import run_step9

    config = load_tokenizer_config(args.config)
    if args.input_dir:
        config["paths"]["input_dir"] = args.input_dir
    if args.tokenizer_dir:
        config["step8_tokenizer"]["output_dir"] = args.tokenizer_dir
    if args.output_dir:
        config["paths"]["output_dir"] = args.output_dir
    if args.manifest:
        config["paths"]["manifests_dir"] = str(Path(args.manifest).parent)
    if args.shard_max_tokens:
        config["step9_tokenize"]["shard_max_tokens"] = args.shard_max_tokens

    report = run_step9(
        config,
        max_files=args.max_files,
        max_records=args.max_records,
        overwrite=args.overwrite,
        log_every=args.log_every,
    )
    if report.get("status") == "error":
        sys.exit(1)


def add_tokenize_parser(subparsers):
    p = subparsers.add_parser("tokenize", help="Full dataset tokenization (Step 9)")
    p.add_argument("--config", default="config/tokenizer_config.yaml")
    p.add_argument("--input-dir", default=None, help="Input directory or JSONL file")
    p.add_argument("--tokenizer-dir", default=None, help="Tokenizer directory")
    p.add_argument("--output-dir", default=None, help="Output directory")
    p.add_argument("--manifest", default=None, help="Global manifest path")
    p.add_argument("--shard-max-tokens", type=int, default=None)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--max-records", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-every", type=int, default=10000)
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_tokenize)


# ---------------------------------------------------------------------------
# Subcommand: token-filter
# ---------------------------------------------------------------------------

def cmd_token_filter(args):
    """Stage 4, Step 10: Token-level quality filtering."""
    from moe_llm.tokenization.common import load_tokenizer_config
    from moe_llm.tokenization.step10_token_filter import run_step10

    config = load_tokenizer_config(args.config)
    if args.input:
        config["paths"]["manifests_dir"] = str(Path(args.input).parent)
    if args.kept:
        config["step10_token_filter"]["kept_path"] = args.kept
    if args.rejected:
        config["step10_token_filter"]["rejected_path"] = args.rejected

    run_step10(config, overwrite=args.overwrite)


def add_token_filter_parser(subparsers):
    p = subparsers.add_parser("token-filter", help="Token-level filtering (Step 10)")
    p.add_argument("--config", default="config/tokenizer_config.yaml")
    p.add_argument("--input", default=None, help="Path to token_manifest.jsonl")
    p.add_argument("--kept", default=None, help="Output path for kept manifest")
    p.add_argument("--rejected", default=None, help="Output path for rejected manifest")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_token_filter)


# ---------------------------------------------------------------------------
# Subcommand: pack
# ---------------------------------------------------------------------------

def cmd_pack(args):
    """Stage 5, Step 11: Pack into fixed-length training samples."""
    from moe_llm.tokenization.common import load_tokenizer_config
    from moe_llm.tokenization.step11_pack import run_step11

    config = load_tokenizer_config(args.config)
    if args.token_manifest:
        config["paths"]["manifests_dir"] = str(Path(args.token_manifest).parent)
    if args.output_dir:
        config["paths"]["output_dir"] = args.output_dir
    if args.seq_len:
        config["step11_packing"]["seq_len"] = args.seq_len
    if args.shard_max_samples:
        config["step11_packing"]["shard_max_samples"] = args.shard_max_samples

    run_step11(config, overwrite=args.overwrite, log_every=args.log_every)


def add_pack_parser(subparsers):
    p = subparsers.add_parser("pack", help="Pack tokenized docs into training samples (Step 11)")
    p.add_argument("--config", default="config/tokenizer_config.yaml")
    p.add_argument("--token-manifest", default=None, help="Path to token_filter_kept.jsonl")
    p.add_argument("--output-dir", default=None, help="Output directory for packed .bin files")
    p.add_argument("--sample-index", default=None, help="Output path for sample index")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--shard-max-samples", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_pack)


# ---------------------------------------------------------------------------
# Subcommand: inspect
# ---------------------------------------------------------------------------

def cmd_inspect(args):
    """Inspect packed training dataset."""
    import json
    import numpy as np

    packed_path = Path(args.packed_file)
    if not packed_path.exists():
        print(f"Error: packed file not found: {packed_path}")
        sys.exit(1)

    # Load tokenizer
    from tokenizers import Tokenizer
    tok_path = Path(args.tokenizer_dir) / "tokenizer.json"
    if not tok_path.exists():
        print(f"Error: tokenizer.json not found in {args.tokenizer_dir}")
        sys.exit(1)
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    print(f"Tokenizer loaded: vocab_size={vocab_size}")

    # Load sample index
    sample_index = {}
    if args.sample_index:
        with open(args.sample_index, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                sample_index[entry.get("sample_id", -1)] = entry
        print(f"Sample index loaded: {len(sample_index)} entries")

    total_tokens = packed_path.stat().st_size // 4
    n_samples = total_tokens // args.seq_len
    print(f"\nPacked file: {packed_path}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Seq length: {args.seq_len}")
    print(f"  Total samples: {n_samples:,}")
    print(f"  Remainder: {total_tokens % args.seq_len}")

    if n_samples == 0:
        print("No complete samples found!")
        sys.exit(1)

    mm = np.memmap(str(packed_path), dtype=np.uint32, mode="r", shape=(total_tokens,))
    print(f"\n  Token ID range: min={mm.min()}, max={mm.max()}")
    max_allowed = vocab_size - 1
    out_of_range = (mm > max_allowed).sum()
    print(f"  Tokens > vocab_size-1 ({max_allowed}): {out_of_range}")

    eos_id = tokenizer.token_to_id("<|endoftext|>") or 0
    print(f"  EOS token ID: {eos_id}")

    inspect_count = min(args.num_samples, n_samples)
    print(f"\n{'='*70}")
    print(f"  Inspecting {inspect_count} sample(s)...")
    print(f"{'='*70}")

    for i in range(inspect_count):
        start = i * args.seq_len
        end = start + args.seq_len
        sample = mm[start:end].copy()
        eos_count = int((sample == eos_id).sum())
        print(f"\n  sample_id={i} shape=({len(sample)},) min_id={sample.min()} max_id={sample.max()} eos_count={eos_count}")

        try:
            decoded = tokenizer.decode(sample.tolist())
            preview = decoded[:200].replace("\n", "\\n")
            try:
                print(f"  decoded preview: {preview}...")
            except UnicodeEncodeError:
                print(f"  decoded preview: (unicode chars, len={len(decoded)})")
        except Exception as e:
            print(f"  decode error: {e}")

        if i in sample_index:
            entry = sample_index[i]
            print(f"  index: domain={entry.get('data_domain', '?')}, file={Path(entry.get('packed_file', '')).name}")
        unique = len(set(sample.tolist()))
        print(f"  unique tokens: {unique}/{args.seq_len}")

    mm._mmap.close()
    print(f"\n{'='*70}")
    print("  Inspection complete.")
    print(f"{'='*70}")


def add_inspect_parser(subparsers):
    p = subparsers.add_parser("inspect", help="Inspect packed training dataset")
    p.add_argument("--packed-file", required=True, help="Path to packed .bin file")
    p.add_argument("--sample-index", default=None, help="Path to packed_sample_index.jsonl")
    p.add_argument("--tokenizer-dir", required=True, help="Path to tokenizer directory")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_inspect)


# ---------------------------------------------------------------------------
# Subcommand: run-all
# ---------------------------------------------------------------------------

def cmd_run_all(args):
    """Run the entire pipeline end-to-end."""
    logger = logging.getLogger("run-all")
    logger.info("=== MOE-LLM Full Pipeline ===")

    # Determine base directory
    base = Path(args.project_dir)

    # Step 1: Download (if requested)
    if not args.skip_download:
        logger.info("--- Stage 1: Download ---")
        from moe_llm.pipeline import Pipeline
        config_path = base / "config" / "sources.yaml"
        if config_path.exists():
            pipeline = Pipeline(config_path)
            pipeline.run(sample_mode=args.sample)
        else:
            logger.warning(f"Download config not found: {config_path}, skipping")

    # Step 2: Preprocess
    if not args.skip_preprocess:
        logger.info("--- Stage 2: Preprocessing (Steps 1-6) ---")
        from moe_llm.preprocessing.common import load_preprocessing_config, write_report
        from moe_llm.preprocessing.reporter import aggregate_reports, log_pipeline_summary

        config_path = base / "config" / "preprocessing.yaml"
        if not config_path.exists():
            logger.error(f"Preprocessing config not found: {config_path}")
        else:
            config = load_preprocessing_config(config_path)
            paths = config["paths"]
            reports = []

            step_map = {
                1: ("step1_normalize", "run_step1"),
                2: ("step2_statistics", "run_step2"),
                3: ("step3_filter", "run_step3"),
                4: ("step4_scoring", "run_step4"),
                5: ("step5_exact_dedup", "run_step5"),
                6: ("step6_near_dedup", "run_step6"),
            }

            import importlib
            for step_num in range(1, 7):
                module_name, func_name = step_map[step_num]
                logger.info(f"Running Step {step_num}: {module_name}")
                try:
                    module = importlib.import_module(f"moe_llm.preprocessing.{module_name}")
                    run_func = getattr(module, func_name)
                    report = run_func(config, overwrite=args.overwrite)
                    reports.append(report)
                except Exception as e:
                    logger.error(f"Step {step_num} failed: {e}", exc_info=True)

            aggregate = aggregate_reports(reports)
            report_path = Path(paths["reports_dir"]) / "pipeline_summary.json"
            write_report(aggregate, report_path)
            log_pipeline_summary(aggregate)

    # Step 3: Tokenizer training
    if not args.skip_tokenizer:
        logger.info("--- Stage 3: Tokenizer Training (Steps 7-8) ---")
        from moe_llm.tokenization.common import load_tokenizer_config
        from moe_llm.tokenization.step7_sample_corpus import run_step7
        from moe_llm.tokenization.step8_train_tokenizer import run_step8

        config_path = base / "config" / "tokenizer_config.yaml"
        config = load_tokenizer_config(str(config_path))

        logger.info("Step 7: Sampling corpus...")
        run_step7(config, overwrite=args.overwrite)

        logger.info("Step 8: Training tokenizer...")
        report = run_step8(config, overwrite=args.overwrite)
        if report.get("status") == "error":
            logger.error("Tokenizer training failed, stopping")
            return

    # Step 4: Full tokenization
    if not args.skip_tokenize:
        logger.info("--- Stage 4: Tokenization (Steps 9-10) ---")
        from moe_llm.tokenization.common import load_tokenizer_config
        from moe_llm.tokenization.step9_tokenize import run_step9
        from moe_llm.tokenization.step10_token_filter import run_step10

        config_path = base / "config" / "tokenizer_config.yaml"
        config = load_tokenizer_config(str(config_path))

        logger.info("Step 9: Tokenizing dataset...")
        report = run_step9(config, overwrite=args.overwrite)
        if report.get("status") == "error":
            logger.error("Tokenization failed, stopping")
            return

        logger.info("Step 10: Token-level filtering...")
        run_step10(config, overwrite=args.overwrite)

    # Step 5: Packing
    if not args.skip_pack:
        logger.info("--- Stage 5: Packing (Step 11) ---")
        from moe_llm.tokenization.common import load_tokenizer_config
        from moe_llm.tokenization.step11_pack import run_step11

        config_path = base / "config" / "tokenizer_config.yaml"
        config = load_tokenizer_config(str(config_path))

        logger.info("Step 11: Packing...")
        run_step11(config, overwrite=args.overwrite)

    logger.info("=== Pipeline Complete ===")


def add_run_all_parser(subparsers):
    p = subparsers.add_parser("run-all", help="Run the entire pipeline end-to-end")
    p.add_argument("--project-dir", default=".", help="Project root directory")
    p.add_argument("--sample", action="store_true", help="Download in sample mode")
    p.add_argument("--overwrite", action="store_true", help="Force re-run all steps")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-preprocess", action="store_true")
    p.add_argument("--skip-tokenizer", action="store_true")
    p.add_argument("--skip-tokenize", action="store_true")
    p.add_argument("--skip-pack", action="store_true")
    p.add_argument("--log-level", default="INFO")
    p.set_defaults(func=cmd_run_all)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MOE-LLM: Pre-training Data Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  moe-llm download --sample                    # Download sample data
  moe-llm preprocess --step all                # Run full preprocessing
  moe-llm preprocess --step 1-3 --dry-run      # Preview preprocessing
  moe-llm sample-corpus                        # Sample tokenizer corpus
  moe-llm train-tokenizer --vocab-size 64000   # Train tokenizer
  moe-llm tokenize                             # Full tokenization
  moe-llm token-filter                         # Token-level filtering
  moe-llm pack --seq-len 4096                  # Pack training samples
  moe-llm inspect --packed-file ... --tokenizer-dir ...
  moe-llm run-all                              # Run entire pipeline
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Pipeline stage")

    add_download_parser(subparsers)
    add_preprocess_parser(subparsers)
    add_sample_corpus_parser(subparsers)
    add_train_tokenizer_parser(subparsers)
    add_tokenize_parser(subparsers)
    add_token_filter_parser(subparsers)
    add_pack_parser(subparsers)
    add_inspect_parser(subparsers)
    add_run_all_parser(subparsers)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Set up logging
    log_level = getattr(args, "log_level", "INFO")
    verbose = getattr(args, "verbose", False)
    setup_logging("DEBUG" if verbose else log_level)

    args.func(args)


if __name__ == "__main__":
    main()
