#!/usr/bin/env bash
# Portable runner for the scprism technical-note benchmark suite (B1-B6 + R).
#
# Works on both a local workstation (e.g. Ryzen + RTX 5080) and an external
# Linux/HPC server (e.g. multi-core CPU + A100/H100 + R BayesPrism/InstaPrism).
#
# Usage:
#   bash benchmarks/paper/run_all.sh --preset quick
#   bash benchmarks/paper/run_all.sh --preset paper --n-jobs 8 --out-dir benchmarks/paper/results/workstation
#   bash benchmarks/paper/run_all.sh --preset server --n-jobs 16 --include-slow --run-r-bayesprism --out-dir benchmarks/paper/results/hpc_a100

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PRESET="paper"
N_JOBS=""
REPEATS=3
OUT_DIR=""
DATA_DIR="${REPO_ROOT}/tests/data/gbm"
INCLUDE_SLOW=0
INCLUDE_TORCH_CPU=0
RUN_R_BAYESPRISM=0
RUN_R_EMBEDDING=0
PYTHON_BIN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --n-jobs) N_JOBS="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --include-slow) INCLUDE_SLOW=1; shift ;;
    --include-torch-cpu) INCLUDE_TORCH_CPU=1; shift ;;
    --run-r-bayesprism) RUN_R_BAYESPRISM=1; shift ;;
    --run-r-embedding) RUN_R_EMBEDDING=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Resolve Python binary: explicit > repo .venv > uv run > python3
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "Could not find Python interpreter; pass --python /path/to/python" >&2
    exit 1
  fi
fi

if [[ -z "${N_JOBS}" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    CORES="$(nproc)"
  else
    CORES=8
  fi
  N_JOBS=$(( CORES < 16 ? CORES : 16 ))
fi

HOST_TAG="$(hostname -s 2>/dev/null || echo host)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/benchmarks/paper/results/${HOST_TAG}_${PRESET}"
fi
mkdir -p "${OUT_DIR}"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER:-user}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_cache_${USER:-user}}"

PY_PRESET="${PRESET}"
if [[ "${PRESET}" == "server" ]]; then
  PY_PRESET="paper"
  INCLUDE_SLOW=1
  RUN_R_BAYESPRISM=1
fi

echo "=== scprism paper benchmark suite ==="
echo "Host:       ${HOST_TAG}"
echo "Preset:     ${PRESET} (python preset=${PY_PRESET})"
echo "Python:     ${PYTHON_BIN}"
echo "n_jobs:     ${N_JOBS}"
echo "repeats:    ${REPEATS}"
echo "data_dir:   ${DATA_DIR}"
echo "out_dir:    ${OUT_DIR}"
echo "====================================="

B1_EXTRA=()
if [[ "${INCLUDE_SLOW}" -eq 1 ]]; then
  B1_EXTRA+=(--include-slow)
fi
if [[ "${INCLUDE_TORCH_CPU}" -eq 1 ]]; then
  B1_EXTRA+=(--include-torch-cpu)
fi

"${PYTHON_BIN}" -m benchmarks.paper.bench_gbm_deconv \
  --preset "${PY_PRESET}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}" \
  --repeats "${REPEATS}" \
  "${B1_EXTRA[@]}"

"${PYTHON_BIN}" -m benchmarks.paper.bench_scaling \
  --preset "${PY_PRESET}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}" \
  --repeats "${REPEATS}"

"${PYTHON_BIN}" -m benchmarks.paper.bench_ablations \
  --preset "${PY_PRESET}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}" \
  --repeats "${REPEATS}"

"${PYTHON_BIN}" -m benchmarks.paper.bench_embedding \
  --preset "${PY_PRESET}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}" \
  --repeats "${REPEATS}"

"${PYTHON_BIN}" -m benchmarks.paper.bench_ground_truth \
  --preset "${PY_PRESET}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}"

"${PYTHON_BIN}" -m benchmarks.paper.bench_hybrid_cv \
  --preset "${PY_PRESET}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --n-jobs "${N_JOBS}" \
  --repeats "${REPEATS}"

if [[ "${RUN_REAL_COHORTS:-0}" -eq 1 ]]; then
  REAL_EXTRA=()
  if [[ "${PY_PRESET}" == "quick" ]]; then
    REAL_EXTRA+=(--quick)
  fi
  "${PYTHON_BIN}" -m benchmarks.paper.bench_gtex_cohort \
    --out-dir "${OUT_DIR}" \
    --n-jobs "${N_JOBS}" \
    --repeats "${REPEATS}" \
    "${REAL_EXTRA[@]}"

  "${PYTHON_BIN}" -m benchmarks.paper.bench_brca_cohort \
    --out-dir "${OUT_DIR}" \
    --n-jobs "${N_JOBS}" \
    --repeats "${REPEATS}" \
    "${REAL_EXTRA[@]}"
fi

if command -v Rscript >/dev/null 2>&1; then
  R_EXTRA=()
  if [[ "${PY_PRESET}" == "quick" ]]; then
    R_EXTRA+=(--n-samples 10 --repeats 1)
  else
    R_EXTRA+=(--repeats "${REPEATS}")
  fi
  if [[ "${RUN_R_BAYESPRISM}" -eq 1 ]]; then
    R_EXTRA+=(--run-bayesprism)
  fi
  if [[ "${RUN_R_EMBEDDING}" -eq 1 ]]; then
    R_EXTRA+=(--with-embedding)
  fi
  Rscript "${SCRIPT_DIR}/bench_r_gbm.R" \
    --data-dir "${DATA_DIR}" \
    --out-json "${OUT_DIR}/b1_r_gbm.json" \
    --n-cores "${N_JOBS}" \
    "${R_EXTRA[@]}"
else
  echo "[R-bench] Rscript not found on PATH; skipping R comparison."
fi

echo "=== All benchmarks finished -> ${OUT_DIR} ==="
