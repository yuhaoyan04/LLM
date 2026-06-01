"""Step 8: Train BPE Tokenizer.

Uses HuggingFace `tokenizers` library to train a byte-level BPE tokenizer
on the sampled corpus. Saves tokenizer.json + config + special_tokens_map.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Verification samples for tokenizer quality check
VERIFY_SAMPLES = [
    ("chinese", "今天天气很好，我们开始训练大模型。人工智能正在改变世界。"),
    ("english", "Large language models require high-quality data for pre-training."),
    ("code", "def hello_world():\n    print(\"hello, world\")\n    return 42"),
    ("math", "Let f(x)=x^2, then \\int_0^1 f(x) dx = 1/3."),
    ("mixed_cn_en", "在NLP领域，BERT and GPT models have achieved great success."),
]


def run_step8(config: dict, overwrite: bool = False) -> dict:
    """Train a BPE tokenizer. Returns a report dict."""
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    except ImportError:
        logger.error("HuggingFace 'tokenizers' not installed. Run: pip install tokenizers")
        return {"step": "step8_tokenizer", "status": "error", "error": "tokenizers not installed"}

    cfg = config["step8_tokenizer"]
    paths = config["paths"]
    corpus_cfg = config.get("step7_corpus", {})

    corpus_dir = Path(corpus_cfg.get("output_dir", "tokenizer_corpus"))
    train_txt = corpus_dir / "tokenizer_train.txt"
    output_dir = Path(cfg["output_dir"])
    reports_dir = Path(paths["reports_dir"])

    tokenizer_json = output_dir / "tokenizer.json"
    config_json = output_dir / "tokenizer_config.json"
    special_tokens_json = output_dir / "special_tokens_map.json"
    report_path = reports_dir / "tokenizer_report.json"

    if tokenizer_json.exists() and not overwrite:
        logger.info("Step 8 output exists, skipping")
        return {"step": "step8_tokenizer", "status": "skipped"}

    if not train_txt.exists():
        logger.error(f"Training corpus not found: {train_txt}")
        return {"step": "step8_tokenizer", "status": "error", "error": "training corpus missing"}

    # Config values
    vocab_size = cfg.get("vocab_size", 64000)
    min_frequency = cfg.get("min_frequency", 2)
    special_tokens_cfg = cfg.get("special_tokens", {})
    pad_token = special_tokens_cfg.get("pad_token", "<|pad|>")
    unk_token = special_tokens_cfg.get("unk_token", "<|unk|>")
    eos_token = special_tokens_cfg.get("eos_token", "<|endoftext|>")
    bos_token = special_tokens_cfg.get("bos_token")

    # Collect special tokens
    special_tokens = [pad_token, unk_token, eos_token]
    if bos_token:
        special_tokens.append(bos_token)

    logger.info(f"Training BPE tokenizer: vocab_size={vocab_size}, min_freq={min_frequency}")
    logger.info(f"Special tokens: {special_tokens}")

    # Initialize tokenizer
    tokenizer = Tokenizer(BPE(unk_token=unk_token))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    # Train
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )

    logger.info(f"Training on: {train_txt}")
    tokenizer.train(files=[str(train_txt)], trainer=trainer)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_json))
    logger.info(f"Tokenizer saved to: {tokenizer_json}")

    # Get actual token IDs
    pad_id = tokenizer.token_to_id(pad_token)
    unk_id = tokenizer.token_to_id(unk_token)
    eos_id = tokenizer.token_to_id(eos_token)
    bos_id = tokenizer.token_to_id(bos_token) if bos_token else None

    # Write tokenizer_config.json
    tok_config = {
        "tokenizer_type": "bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "model_max_length": 4096,
        "pad_token": pad_token,
        "pad_token_id": pad_id,
        "unk_token": unk_token,
        "unk_token_id": unk_id,
        "eos_token": eos_token,
        "eos_token_id": eos_id,
        "bos_token": bos_token,
        "bos_token_id": bos_id,
    }
    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(tok_config, f, indent=2, ensure_ascii=False)

    # Write special_tokens_map.json
    special_map = {
        "pad_token": pad_token,
        "unk_token": unk_token,
        "eos_token": eos_token,
    }
    if bos_token:
        special_map["bos_token"] = bos_token
    with open(special_tokens_json, "w", encoding="utf-8") as f:
        json.dump(special_map, f, indent=2, ensure_ascii=False)

    # Verification
    verify_results = []
    for name, text in VERIFY_SAMPLES:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids)
        roundtrip_ok = text == decoded
        verify_results.append({
            "name": name,
            "text": text[:80],
            "num_chars": len(text),
            "num_tokens": len(encoded.ids),
            "tokens_per_char": round(len(encoded.ids) / max(len(text), 1), 4),
            "roundtrip_ok": roundtrip_ok,
        })
        logger.info(
            f"  Verify [{name}]: chars={len(text)}, tokens={len(encoded.ids)}, "
            f"ratio={len(encoded.ids)/max(len(text),1):.3f}, roundtrip={roundtrip_ok}"
        )

    report = {
        "step": "step8_tokenizer",
        "status": "complete",
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "unk_token_id": unk_id,
        "tokenizer_json": tokenizer_json.as_posix(),
        "verification": verify_results,
    }

    from moe_llm.tokenization.common import write_report as _wr
    _wr(report, report_path)

    logger.info(f"Step 8 complete: vocab_size={tokenizer.get_vocab_size()}")
    return report