#!/usr/bin/env bash
# One-command setup and smoke test. Run from anywhere: bash quickstart.sh
set -euo pipefail
cd "$(dirname "$0")"
# Keep the environment isolated from other Python installations on PYTHONPATH (e.g. ROS).
unset PYTHONPATH

PY="${PYTHON:-python3}"
"$PY" - <<'P'
import sys
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is required (found %d.%d)" % sys.version_info[:2])
P

if [ ! -d venv ]; then "$PY" -m venv venv; fi
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install --quiet --upgrade pip
# The extra index lets pip pick the small CPU-only PyTorch build on Linux and Windows;
# on macOS the default wheels are already CPU builds.
python -m pip install --quiet -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

echo "== environment check =="
python src/check_env.py
echo "== shared split check =="
python src/make_split.py --check
echo "== CNN on the ten chip characters (expect HD44780A00) =="
python src/predict_cnn.py --cpu
echo "== MLP (expect HD44780A00) =="
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6 --device cpu
echo "== SVM on HOG (expect HD4A780A00) =="
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib \
    --task6-dir data/processed/task6
echo "Quick start finished."
