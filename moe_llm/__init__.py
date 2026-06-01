"""MOE-LLM: LLM pre-training data pipeline.

Stages:
  1. Download  -- Collect raw data from HuggingFace / ModelScope
  2. Preprocess -- Normalize, filter, score, dedup (steps 1-6)
  3. Tokenizer  -- Sample corpus, train BPE tokenizer (steps 7-8)
  4. Tokenize   -- Full tokenization to .bin + token-level filters (steps 9-10)
  5. Pack       -- Pack into fixed-length training samples (step 11)
"""

__version__ = "1.0.0"
