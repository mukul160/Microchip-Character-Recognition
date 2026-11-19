#!/usr/bin/env bash
# One-command setup and smoke test. Run from anywhere: bash quickstart.sh
set -euo pipefail
cd "$(dirname "$0")"
# Keep the environment isolated from other Python installations on PYTHONPATH (e.g. ROS).
unset PYTHONPATH

# Progress bar: one tick per step, with elapsed time (the pip install is the slow one).
TOTAL=7; DONE=0; T0=$(date +%s)
bar() {  # bar "what is running now"
    local w=28 f=$((DONE * 28 / TOTAL)) e=$(( $(date +%s) - T0 )) on="" off=""
    while [ ${#on} -lt "$f" ]; do on+="#"; done
    while [ ${#off} -lt $((w - f)) ]; do off+="-"; done
    local eta="--"
    [ "$DONE" -gt 0 ] && eta="~$(( e * (TOTAL - DONE) / DONE ))s"
    printf '[%s%s] %d/%d  elapsed %ds  remaining %s  %s\n' "$on" "$off" "$DONE" "$TOTAL" "$e" "$eta" "$1"
}
step() { bar "next: $1"; }   # call before a step
tick() { DONE=$((DONE + 1)); }

# The pinned versions (numpy 2.5.3, scipy 1.18.1, ...) need Python 3.12 or newer. Use $PYTHON if set,
# otherwise the newest suitable interpreter on PATH. If there is none, a private Python 3.12 is
# downloaded automatically (with "uv", installed into .uv_bootstrap/), so nothing has to be typed.
ok_python() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; }
PY=""; USE_UV=0
if [ -n "${PYTHON:-}" ]; then
    if ok_python "$PYTHON"; then PY="$PYTHON"; fi
else
    for c in python3.14 python3.13 python3.12 python3 python; do
        if command -v "$c" >/dev/null 2>&1 && ok_python "$c"; then PY="$c"; break; fi
    done
fi
if [ -z "$PY" ]; then
    found="$(${PYTHON:-python3} --version 2>&1)" || found="${found:-no python3 on PATH}"
    echo "No Python 3.12+ found ($found). Downloading a private Python 3.12 (one time, about 1 minute)."
    BOOT="$PWD/.uv_bootstrap"
    if [ ! -x "$BOOT/bin/uv" ]; then
        BASEPY="$(command -v python3 || command -v python || true)"
        if [ -z "$BASEPY" ] || ! "$BASEPY" -m pip --version >/dev/null 2>&1; then
            echo "ERROR: cannot fetch Python 3.12 automatically (no python3 with pip found)." >&2
            echo "Install Python 3.12 or newer (e.g. 'sudo apt install python3.12 python3.12-venv') and run quickstart.sh again." >&2
            exit 1
        fi
        "$BASEPY" -m pip install --quiet --target "$BOOT" uv >/dev/null \
            || { echo "ERROR: could not install the downloader (is the internet reachable?)." >&2; exit 1; }
        chmod +x "$BOOT/bin/uv" 2>/dev/null || true
    fi
    USE_UV=1
    PY="python3.12 (downloaded)"
fi
echo "Using $PY"

step "create virtual environment"
if [ -d venv ] && ! ok_python venv/bin/python 2>/dev/null && ! ok_python venv/Scripts/python 2>/dev/null; then
    echo "The existing venv/ was built with an older Python; rebuilding it."
    rm -rf venv
fi
if [ ! -d venv ]; then
    if [ "$USE_UV" = 1 ]; then
        "$BOOT/bin/uv" venv --quiet --seed --python 3.12 venv
    else
        "$PY" -m venv venv
    fi
fi
tick
# shellcheck disable=SC1091
source venv/bin/activate
step "install packages (a few minutes on a first run)"
python -m pip install --quiet --upgrade pip
# The extra index lets pip pick the small CPU-only PyTorch build on Linux and Windows;
# on macOS the default wheels are already CPU builds.
python -m pip install --quiet -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
tick

step "environment check"
echo "== environment check =="
python src/check_env.py
tick
step "shared split check"
echo "== shared split check =="
python src/make_split.py --check
tick
step "CNN on the chip"
echo "== CNN on the ten chip characters (expect HD44780A00) =="
python src/predict_cnn.py --cpu
tick
step "MLP on the chip"
echo "== MLP (expect HD44780A00) =="
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6 --device cpu
tick
step "SVM on the chip"
echo "== SVM on HOG (expect HD4A780A00) =="
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib \
    --task6-dir data/processed/task6
tick
bar done
echo "Quick start finished."
