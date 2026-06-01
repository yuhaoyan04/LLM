# MOE-LLM: Pre-training Data Pipeline

A production-grade data pipeline for LLM pre-training, covering the full lifecycle from raw data collection to packed training samples.

## Pipeline Overview

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌──────────────────┐    ┌─────────────┐
│  Stage 1    │    │    Stage 2       │    │    Stage 3      │    │    Stage 4       │    │  Stage 5    │
│  Download   │───▶│  Preprocessing   │───▶│  Tokenizer      │───▶│  Tokenization    │───▶│  Packing    │
│             │    │  (Steps 1-6)     │    │  (Steps 7-8)    │    │  (Steps 9-10)    │    │  (Step 11)  │
└─────────────┘    └──────────────────┘    └─────────────────┘    └──────────────────┘    └─────────────┘
                         │                        │                      │                      │
                         ▼                        ▼                      ▼                      ▼
                  filtered/dedup'd             BPE tokenizer         domain-sharded         train_{domain}
                  JSONL documents              (vocab=64K)           .bin + .idx            _XXXXXX.bin
                                                                                           (seq_len=4096)
```

### Preprocessing Detail (Steps 1-6)

```
Step 1: Normalize     →  Standardize schema, merge all raw shards
Step 2: Statistics    →  Compute character/line/ngram quality metrics
Step 3: Filter        →  Domain-specific rule-based filtering
Step 4: Scoring       →  Weighted quality scores (A/B/C/D buckets)
Step 5: Exact Dedup   →  SHA256 hash-based duplicate removal
Step 6: Near Dedup    →  MinHash+LSH fuzzy duplicate clustering
```

## Directory Structure

```
moe-llm/
├── config/                        # Configuration files
│   ├── sources.yaml               #   Data source definitions (11 sources, ~500GB target)
│   ├── preprocessing.yaml         #   Preprocessing params, thresholds, scoring weights
│   └── tokenizer_config.yaml      #   Tokenizer & packing config
├── moe_llm/                       # Main package
│   ├── __init__.py
│   ├── cli.py                     #   Unified CLI entry point
│   ├── config.py                  #   Source config loader
│   ├── manifest.py                #   Download manifest (resume support)
│   ├── validator.py               #   File integrity & schema validation
│   ├── reporter.py                #   Download summary reporter
│   ├── pipeline.py                #   Download orchestrator
│   ├── downloader/                #   Data downloaders
│   │   ├── base.py                #     Abstract base + retry decorator
│   │   ├── huggingface.py         #     HuggingFace Hub streaming downloader
│   │   └── modelscope.py          #     ModelScope SDK downloader
│   ├── preprocessing/             #   Preprocessing pipeline (Steps 1-6)
│   │   ├── common.py              #     Shared I/O, text normalization, progress tracking
│   │   ├── step1_normalize.py     #     Schema normalization & merge
│   │   ├── step2_statistics.py    #     Text quality statistics
│   │   ├── step3_filter.py        #     Rule-based filtering
│   │   ├── step4_scoring.py       #     Quality scoring & bucketing
│   │   ├── step5_exact_dedup.py   #     SHA256 exact dedup (2-pass)
│   │   ├── step6_near_dedup.py    #     MinHash+LSH near dedup
│   │   └── reporter.py            #     Pipeline summary reporter
│   └── tokenization/              #   Tokenizer & packing (Steps 7-11)
│       ├── common.py              #     Binary I/O, ShardWriter, config loader
│       ├── step7_sample_corpus.py #     Domain-weighted corpus sampling
│       ├── step8_train_tokenizer.py #   BPE tokenizer training
│       ├── step9_tokenize.py      #     Full dataset tokenization
│       ├── step10_token_filter.py #     Token-level quality filtering
│       └── step11_pack.py         #     Pack into fixed-length samples
├── scripts/
│   └── inspect_packed_dataset.py  #   Verify packed training data
├── data/                          # Data directory (created on first run)
│   ├── raw/                       #   Downloaded raw shards
│   ├── processed/                 #   Intermediate preprocessing outputs
│   └── tokenization/              #   Tokenized .bin files & packed outputs
├── reports/                       # JSON summary reports per stage
├── pyproject.toml                 # Package metadata & dependencies
└── requirements.txt               # pip-compatible dependency list
```

## Installation

### Prerequisites

- Python 3.10+
- 16GB+ RAM recommended (100GB+ for full-scale processing)

### Install from source

```bash
# Clone or navigate to project directory
cd moe-llm

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# Install in development mode
pip install -e .

# Or with dev dependencies
pip install -e ".[dev]"
```

### Verify installation

```bash
moe-llm --help
```

## Configuration

### 1. Data Sources (`config/sources.yaml`)

Defines where to download data from. Each source specifies:

```yaml
sources:
  - name: chinese_wiki          # Unique identifier
    domain: chinese             # Domain: chinese/english/code/math/books/qa
    type: hf                    # Downloader type
    url_or_hf_dataset: "..."    # HuggingFace dataset ID or URL
    local_dir: data/raw/chinese/wiki
    format: jsonl               # Output format: jsonl / parquet
    text_column: text           # Column containing text
    shard_size_mb: 500

settings:
  manifest_path: manifests/download_manifest.jsonl
  retry_attempts: 3
  chunk_size: 10000
  sample_records_per_source: 50000
```

### 2. Preprocessing (`config/preprocessing.yaml`)

Controls filtering thresholds per domain, quality scoring weights, and dedup parameters:

```yaml
step3:
  domains:
    chinese:
      min_chars: 100
      max_chars: 5000000
      max_duplicate_line_ratio: 0.85
      max_url_density: 0.10
    code:
      min_chars: 50
      max_duplicate_line_ratio: 0.95

step4:
  score_weights:
    unique_line_ratio: 0.25
    ngram_diversity: 0.25
    language_score: 0.20
    url_penalty: 0.15
    control_char_penalty: 0.15
  buckets:
    A: [0.8, 1.0]
    B: [0.6, 0.8]
    C: [0.4, 0.6]
    D: [0.0, 0.4]

step6:
  num_perm: 128
  threshold: 0.8
  n_gram: 5
```

### 3. Tokenizer (`config/tokenizer_config.yaml`)

Controls corpus sampling ratios, tokenizer hyperparameters, and packing config:

```yaml
step7_corpus:
  domain_mix:
    chinese: 0.30
    english: 0.30
    code: 0.25
    math: 0.10
    books: 0.03
    qa: 0.02

step8_tokenizer:
  vocab_size: 64000
  min_frequency: 2

step11_packing:
  seq_len: 4096
  shard_max_samples: 100000
```

## Usage Guide

All commands support `--help` for detailed options.

### Stage 1: Download Raw Data

```bash
# Full download (all sources)
moe-llm download

# Sample mode (~50K records per source, for testing)
moe-llm download --sample

# Single source
moe-llm download --source chinese_wiki

# Custom config
moe-llm download --config custom_sources.yaml

# Verbose logging
moe-llm download -v
```

**Output:** `data/raw/{domain}/{source}/*.jsonl` + download manifest

### Stage 2: Preprocess (Steps 1-6)

```bash
# Run all preprocessing steps
moe-llm preprocess --step all

# Run specific steps
moe-llm preprocess --step 1-3     # Normalize → Filter
moe-llm preprocess --step 4       # Quality scoring only

# Preview without executing
moe-llm preprocess --dry-run

# Force re-run (overwrite existing outputs)
moe-llm preprocess --step all --overwrite
```

**Output** (cumulative through steps):

| Step | Output |
|------|--------|
| Step 1 | `data/processed/step1_normalize/normalized.jsonl` |
| Step 2 | `data/processed/step2_statistics/with_stats.jsonl` |
| Step 3 | `data/processed/step3_filter/kept.jsonl` + `rejected.jsonl` |
| Step 4 | `data/processed/step4_scoring/kept.jsonl` + `rejected.jsonl` |
| Step 5 | `data/processed/step5_exact_dedup/kept.jsonl` + `duplicates.jsonl` + `dedup_index.json` |
| Step 6 | `data/processed/step6_near_dedup/kept.jsonl` + `duplicates.jsonl` + `cluster_manifest.jsonl` |

Reports are written to `reports/processing/`.

### Stage 3: Train Tokenizer (Steps 7-8)

```bash
# Sample a representative training corpus
moe-llm sample-corpus

# With overrides
moe-llm sample-corpus --max-chars-total 50000000

# Train BPE tokenizer
moe-llm train-tokenizer

# With custom vocab size
moe-llm train-tokenizer --vocab-size 32000
```

**Output:**
- `tokenizer_corpus/tokenizer_train.txt` — Training corpus
- `tokenizer/tokenizer_v1/tokenizer.json` — Trained BPE tokenizer
- `tokenizer/tokenizer_v1/tokenizer_config.json` — Token config
- `tokenizer/tokenizer_v1/special_tokens_map.json` — Special tokens

### Stage 4: Full Tokenization (Steps 9-10)

```bash
# Tokenize the entire filtered/deduplicated dataset
moe-llm tokenize

# Limit records for testing
moe-llm tokenize --max-records 10000

# Custom shard size
moe-llm tokenize --shard-max-tokens 50000000

# Token-level quality filtering
moe-llm token-filter
```

**Output:**
- `data/tokenization/tokenized/shards/{domain}_{shard:06d}.bin` — uint32 token IDs
- `data/tokenization/tokenized/shards/{domain}_{shard:06d}.idx.jsonl` — Document index
- `manifests/token_manifest.jsonl` — Global manifest
- `manifests/token_filter_kept.jsonl` — Post-filter kept documents

### Stage 5: Pack into Training Samples (Step 11)

```bash
# Pack into fixed-length sequences
moe-llm pack

# Custom sequence length
moe-llm pack --seq-len 2048

# Custom shard size
moe-llm pack --shard-max-samples 50000
```

**Output:**
- `data/tokenization/packed/train_{domain}_{shard:06d}.bin` — Packed uint32 arrays (seq_len=4096)
- `manifests/packed_sample_index.jsonl` — Sample-level index

### End-to-End Run

```bash
# Run the entire pipeline
moe-llm run-all

# Skip certain stages
moe-llm run-all --skip-download --overwrite

# Sample mode (quick test)
moe-llm run-all --sample

# From a specific project directory
moe-llm run-all --project-dir /path/to/project
```

### Inspect Packed Data

```bash
moe-llm inspect \
  --packed-file data/tokenization/packed/train_chinese_000000.bin \
  --tokenizer-dir tokenizer/tokenizer_v1 \
  --num-samples 5 \
  --seq-len 4096
```

Or use the standalone script:

```bash
python scripts/inspect_packed_dataset.py \
  --packed-file data/tokenization/packed/train_chinese_000000.bin \
  --tokenizer-dir tokenizer/tokenizer_v1
```

## Data Formats

### Standard Record Schema

Every processed record has this schema after Step 1:

```json
{
  "id": "sha1-hash",
  "text": "document content...",
  "source_dataset": "wiki",
  "data_domain": "chinese",
  "file_path_src": "data/raw/chinese/wiki/shard_00001.jsonl",
  "file_format": "jsonl",
  "url": "",
  "date": "",
  "language": "zh",
  "language_score": 0.95,
  "token_count": 150,
  "quality_score": 0.85,
  "quality_bucket": "A",
  "int_score": 0.85,
  "dump": "",
  "source_meta": { ... }
}
```

### Binary Format

Tokenized data is stored as uint32 numpy arrays in `.bin` files:

```python
import numpy as np
tokens = np.memmap("train_chinese_000000.bin", dtype=np.uint32, mode="r")
tokens = tokens.reshape(-1, 4096)  # Reshape to (num_samples, seq_len)
```

### Sample Index

Each packed sample has a corresponding entry in the sample index:

```json
{
  "sample_id": 0,
  "data_domain": "chinese",
  "packed_file": "train_chinese_000000.bin",
  "sample_offset": 0,
  "seq_len": 4096,
  "num_tokens": 4096,
  "tokenizer_version": "tokenizer_v1"
}
```

## Key Features

- **Resumability**: All steps support resume via progress tracking — restart on failure without redoing work
- **Streaming**: Memory-efficient streaming I/O for large datasets (no full in-memory loads)
- **Multi-source**: Unified download abstraction supporting HuggingFace Hub and ModelScope
- **Domain-aware**: Per-domain filtering thresholds, quality scoring, and tokenization
- **Deduplication**: Two-stage dedup — exact (SHA256) + near-duplicate (MinHash/LSH)
- **Config-driven**: All pipeline parameters externalized in YAML configs
- **Atomic writes**: File writes use .tmp + rename to prevent corruption
- **Comprehensive reporting**: JSON reports at every stage with retention rates and statistics

## Running at Scale

For production-scale processing (TB-scale datasets):

1. **Memory**: Use a machine with 128GB+ RAM for near-dedup (Step 6 builds in-memory LSH index)
2. **Storage**: Ensure 2-3x the raw data size for intermediate outputs
3. **Disk I/O**: Use NVMe SSDs for the `data/` directory
4. **Parallelism**: Steps 9-11 are single-process by design for deterministic sharding; parallelize by running per-domain in separate processes

```bash
# Example: Run tokenization per domain in parallel
for domain in chinese english code math books qa; do
    moe-llm tokenize --input-dir "data/processed/step6_near_dedup/${domain}" &
done
wait
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'moe_llm'` | Run `pip install -e .` from project root |
| Out of memory during Step 6 | Reduce `num_perm` in config or add more RAM |
| Download stalled | Set shorter `chunk_size` in `sources.yaml` |
| Step outputs exist but want re-run | Use `--overwrite` flag |
| Invalid HuggingFace dataset | Check dataset name and add `trust_remote_code: true` |
