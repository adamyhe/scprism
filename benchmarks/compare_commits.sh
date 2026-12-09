#!/usr/bin/env bash
# Compare benchmark_tumor_embedding.py output between two git refs.
#
# Written to answer a specific question: how much did the redundant
# fixed_mask reassignment fix (commit fffa121) actually help on CUDA,
# versus on the Apple Silicon/MPS hardware it was diagnosed and fixed on?
# Defaults isolate exactly that commit. Pass explicit refs to answer the
# broader question instead (e.g. the whole torch-gpu-tier1-optimizations
# branch vs. its pre-session baseline).
#
# Usage (run from the repo root, on a machine with a CUDA GPU):
#
#   bash benchmarks/compare_commits.sh
#   bash benchmarks/compare_commits.sh 7c2b030 HEAD
#   bash benchmarks/compare_commits.sh 5242d80 HEAD -- --full
#
# Anything after a literal `--` is forwarded to benchmark_tumor_embedding.py
# (default: --quick).
#
# Set REPEATS to run each side more than once and report mean ± stdev
# instead of a single sample (default: 3):
#
#   REPEATS=5 bash benchmarks/compare_commits.sh
#
# Runs `uv sync --inexact` after each checkout -- numba and scikit-learn are
# core dependencies (always installed), so instaprism is numba-accelerated
# by default; check the "acceleration" column in the output to confirm.
#
# Deliberately does NOT sync the `torch` extra: `uv sync --extra torch`
# always reinstalls torch to match the lockfile's resolved (newest)
# version, which silently undoes any manual install you did for hardware
# compatibility. This matters a lot on older GPUs — e.g. Pascal-era cards
# like the Tesla P100 (compute capability sm_60) aren't supported by
# current PyTorch wheels at all, and need a pinned older build:
#   uv pip install --reinstall "torch==2.6" --torch-backend cu124
# See README.md's "Torch install issues" section. Install torch yourself
# (with whatever pin your GPU needs) before running this script; it will
# fail fast with a pointer back here if torch isn't importable.
#
# Safe to run with uncommitted changes: they're stashed and restored.
# Leaves the repo back on its original branch/ref when done, even on error.

set -euo pipefail

BEFORE_ARG="${1:-5242d80}"
AFTER_ARG="${2:-HEAD}"
shift $(( $# >= 2 ? 2 : $# )) || true
if [ "${1:-}" = "--" ]; then
    shift
fi
BENCH_ARGS=("$@")
if [ "${#BENCH_ARGS[@]}" -eq 0 ]; then
    BENCH_ARGS=(--quick)
fi
REPEATS="${REPEATS:-3}"

OUT_DIR="benchmark_commit_comparison"
mkdir -p "$OUT_DIR"

# Resolve to concrete SHAs up front — "HEAD" must mean the branch tip we
# started on, not wherever HEAD happens to point after the first checkout.
BEFORE_REF="$(git rev-parse "$BEFORE_ARG")"
AFTER_REF="$(git rev-parse "$AFTER_ARG")"
ORIGINAL_REF="$(git symbolic-ref --short -q HEAD || git rev-parse HEAD)"
STASHED=0
if ! git diff --quiet HEAD --; then
    echo "Stashing uncommitted changes..."
    git stash push -u -m "compare_commits.sh autostash"
    STASHED=1
fi

cleanup() {
    echo "Restoring original ref: $ORIGINAL_REF"
    git checkout --quiet "$ORIGINAL_REF"
    if [ "$STASHED" -eq 1 ]; then
        git stash pop
    fi
}
trap cleanup EXIT

run_at() {
    local ref="$1"
    local label="$2"
    echo
    echo "=== $label ($ref), $REPEATS repeat(s) ==="
    git checkout --quiet "$ref"
    git log --oneline -1
    # --inexact: sync without touching (or removing) an already-installed
    # torch — see the header comment for why.
    uv sync --inexact
    if ! uv run --no-sync python -c "import torch" >/dev/null 2>&1; then
        cat >&2 <<'MSG'
torch is not importable in this environment. Install it yourself first,
picking whatever build matches your GPU — see README.md's "Torch install
issues" section. For example:
  uv pip install --reinstall torch --torch-backend auto
For Pascal-era GPUs (e.g. Tesla P100, compute capability 6.0), current
PyTorch wheels have dropped sm_60 kernels entirely; pin an older build:
  uv pip install --reinstall "torch==2.6" --torch-backend cu124
MSG
        exit 1
    fi
    for i in $(seq 1 "$REPEATS"); do
        echo "  repeat $i/$REPEATS..."
        uv run --no-sync python benchmarks/benchmark_tumor_embedding.py \
            "${BENCH_ARGS[@]}" \
            --json-out "$OUT_DIR/${label}_${i}.json" \
            > "$OUT_DIR/${label}_${i}.md"
    done
}

run_at "$BEFORE_REF" "before"
run_at "$AFTER_REF" "after"

python3 - "$OUT_DIR" "$REPEATS" <<'PYEOF'
import json
import statistics
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
repeats = int(sys.argv[2])


def load(label):
    per_key = {}
    for i in range(1, repeats + 1):
        rows = json.load(open(out_dir / f"{label}_{i}.json"))["rows"]
        for r in rows:
            key = (r["backend"], r["device"], r["variant"])
            per_key.setdefault(key, []).append(r["seconds"])
    return per_key


before = load("before")
after = load("after")

print()
print(f"=== Diff: after vs before (mean of {repeats} repeat(s) +/- stdev) ===")
print(
    f"{'backend':18s} {'device':6s} {'variant':10s} "
    f"{'before(s)':>16s} {'after(s)':>16s} {'speedup':>9s}"
)
for key in sorted(set(before) & set(after)):
    b_vals, a_vals = before[key], after[key]
    b_mean, a_mean = statistics.mean(b_vals), statistics.mean(a_vals)
    b_sd = statistics.stdev(b_vals) if len(b_vals) > 1 else 0.0
    a_sd = statistics.stdev(a_vals) if len(a_vals) > 1 else 0.0
    ratio = b_mean / a_mean if a_mean else float("nan")
    backend, device, variant = key
    b_str = f"{b_mean:.3f}+/-{b_sd:.3f}"
    a_str = f"{a_mean:.3f}+/-{a_sd:.3f}"
    print(f"{backend:18s} {device:6s} {variant:10s} {b_str:>16s} {a_str:>16s} {ratio:8.2f}x")

missing_after = set(before) - set(after)
missing_before = set(after) - set(before)
if missing_after:
    print(f"\nRows only in before (dropped or renamed): {sorted(missing_after)}")
if missing_before:
    print(f"\nRows only in after (new): {sorted(missing_before)}")
PYEOF

echo
echo "Raw per-repeat outputs saved under $OUT_DIR/ (before_1.md, before_1.json, ...)"
