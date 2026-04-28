#!/bin/bash
# ─────────────────────────────────────────────────────────────
# Bird Embedding Server — One-time setup on Ubuntu (RunPod)
# Run from the workspace root:  bash setup.sh
# ─────────────────────────────────────────────────────────────
set -e

echo ""
echo "============================================================"
echo "  Bird Embedding Server — Setup"
echo "============================================================"

# 1. System deps (libsndfile needed by librosa/soundfile for FLAC)
echo ""
echo "  [1/4] Installing system packages ..."
apt-get update -qq && apt-get install -y -qq python3 python3-venv python3-pip libsndfile1 > /dev/null 2>&1
echo "         Done."

# 2. Python venv
echo ""
echo "  [2/4] Creating Python virtual environment ..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
echo "         Activated venv at $(which python3)"

# 3. Install Python packages
echo ""
echo "  [3/4] Installing Python dependencies ..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "         Done."

# 4. Verify
echo ""
echo "  [4/4] Quick verification ..."
python3 - <<'PY'
import birdnetlib, numpy, tensorflow
print("         birdnetlib imported OK")
print(f"         numpy       {numpy.__version__}")
print(f"         tensorflow  {tensorflow.__version__}")
PY
echo ""
echo "============================================================"
echo "  Setup complete. Run:  bash run.sh"
echo "============================================================"
echo ""
