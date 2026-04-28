#!/bin/bash
# ─────────────────────────────────────────────────────────────
# Bird Embedding Server — Run processing
# Usage:  bash run.sh
# ─────────────────────────────────────────────────────────────
set -e

source venv/bin/activate
python3 process_embeddings.py
