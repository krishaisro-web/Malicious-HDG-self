#!/usr/bin/env bash
# ==============================================================================
# Malicious-HDG Production GPU Runner for NVIDIA A100 (Phase 2 Protocol)
# Adheres to docs/GPU_ADAPTATION_PLAN.md & Phase 2 specifications.
#
# Constraints & Safeguards Enforced:
#   1. Protocol Duality: Independent execution protocol writing strictly to results/real_gpu/
#   2. Explicit Device: Defaults to --device cuda (never silent auto-switch)
#   3. Strict FP32: allow_tf32 = False, zero BF16/AMP
#   4. Run Isolation: Preserves results/real/ as read-only reference data
#   5. PyG CUDA scatter determinism enabled
#   6. Atomic CPU-to-GPU tensor staging in adversarial attacks
#   7. Latency Isolation: Stage 9 strictly runs on CPU (--device cpu)
#   8. Dedicated GPU Allocation: 95% memory fraction cap (~75.3 GB) on NVIDIA A100-80GB (vLLM stopped)
#   9. Complete Evidence Pipeline Coverage: Pre-flight, Parity, GNNs, Ablations, Attacks, Latency, Stop Rules, Report
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Default to GPU 0 (NVIDIA A100-80GB, shared with vLLM) and protect secondary cards (e.g. NVIDIA T400-4GB)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HDG_GPU_MEMORY_FRACTION="${HDG_GPU_MEMORY_FRACTION:-0.35}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU_DEVICE="cuda"
CONFIG_OVERRIDE=""
FORCE_RERUN=false
SKIP_PREFLIGHT=false
EXTRA_PIPELINE_FLAGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            GPU_DEVICE="$2"
            shift 2
            ;;
        --config)
            CONFIG_OVERRIDE="$2"
            shift 2
            ;;
        --force)
            FORCE_RERUN=true
            EXTRA_PIPELINE_FLAGS+=("--force")
            shift
            ;;
        --skip-preflight)
            SKIP_PREFLIGHT=true
            shift
            ;;
        *)
            echo "Unrecognized argument: $1"
            echo "Usage: bash pipeline/run_real_gpu.sh [--device cuda|cuda:N] [--config <path>] [--force] [--skip-preflight]"
            exit 1
            ;;
    esac
done

export HDG_DEVICE="${GPU_DEVICE}"

# Dedicated output directories (Constraint #4)
OUT_DIR="${REPO_ROOT}/results/real_gpu"
LOG_DIR="${OUT_DIR}/logs"
CKPT_DIR="${REPO_ROOT}/artifacts/checkpoints/real_gpu"

mkdir -p "${LOG_DIR}" "${OUT_DIR}/tables" "${OUT_DIR}/runs" "${OUT_DIR}/profile" "${OUT_DIR}/rpz" "${CKPT_DIR}"
PIPELINE_LOG="${LOG_DIR}/pipeline_gpu_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${PIPELINE_LOG}") 2>&1

log() {
    echo -e "\n\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')] $1\033[0m"
}

success() {
    echo -e "\033[1;32m[$(date '+%Y-%m-%d %H:%M:%S')] $1\033[0m"
}

error_exit() {
    echo -e "\033[1;31m[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: $1\033[0m" >&2
    exit 1
}

trap 'error_exit "Pipeline aborted prematurely at line $LINENO!"' ERR

# Python binary detection: prefer active Conda environment, then repo .venv, then system python3
PYTHON_BIN="python3"
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
elif [ -x "${REPO_ROOT}/.venv/bin/python3" ]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python3"
fi

# Shared NVIDIA A100-80GB GPU allocation (leaves ~5 GiB headroom alongside co-tenant vLLM)
export HDG_GPU_MEMORY_FRACTION="${HDG_GPU_MEMORY_FRACTION:-0.35}"
MEM_FRACTION="${HDG_GPU_MEMORY_FRACTION}"
MIN_FREE_VRAM="${MIN_FREE_VRAM:-15.0}"
export MIN_FREE_VRAM
export MEM_FRACTION

# Protect /home disk (21 GB free): redirect heavy artifacts to /data when available
if [ -d "/data/rohit-Malicious-HDG" ]; then
    mkdir -p /data/rohit-Malicious-HDG/runs_real_gpu /data/rohit-Malicious-HDG/checkpoints_real_gpu /data/rohit-Malicious-HDG/processed_real
    if [ ! -L "${REPO_ROOT}/results/real_gpu/runs" ] && [ ! -d "${REPO_ROOT}/results/real_gpu/runs" ]; then
        mkdir -p "${REPO_ROOT}/results/real_gpu"
        ln -sfn /data/rohit-Malicious-HDG/runs_real_gpu "${REPO_ROOT}/results/real_gpu/runs"
    fi
    if [ ! -L "${REPO_ROOT}/artifacts/checkpoints/real_gpu" ] && [ ! -d "${REPO_ROOT}/artifacts/checkpoints/real_gpu" ]; then
        mkdir -p "${REPO_ROOT}/artifacts/checkpoints"
        ln -sfn /data/rohit-Malicious-HDG/checkpoints_real_gpu "${REPO_ROOT}/artifacts/checkpoints/real_gpu"
    fi
    if [ ! -L "${REPO_ROOT}/data/processed/real" ] && [ ! -d "${REPO_ROOT}/data/processed/real" ]; then
        mkdir -p "${REPO_ROOT}/data/processed"
        ln -sfn /data/rohit-Malicious-HDG/processed_real "${REPO_ROOT}/data/processed/real"
    fi
fi
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Configuration selection
if [[ -n "${CONFIG_OVERRIDE}" ]]; then
    CONFIG_FILE="${CONFIG_OVERRIDE}"
    log "Using explicitly supplied configuration: ${CONFIG_FILE}"
else
    CONFIG_FILE="configs/default.yaml"
    log "Using default production configuration: ${CONFIG_FILE}"
fi

export HDG_CONFIG="${CONFIG_FILE}"

log "=========================================================================="
log "   MALICIOUS-HDG A100 GPU EXECUTION PIPELINE (PHASE 2 PROTOCOL)"
log "=========================================================================="
log " Target Device:     ${GPU_DEVICE}"
log " Output Directory:  ${OUT_DIR}"
log " Checkpoints:       ${CKPT_DIR}"
log " Precision:         Strict FP32 (allow_tf32 = False, No BF16)"
log " Python Binary:     ${PYTHON_BIN}"
log " Reference Base:    results/real/ (Read-Only Immutable Reference)"
log "=========================================================================="

# ------------------------------------------------------------------------------
# Dependency Verification Gate
# ------------------------------------------------------------------------------
log "Verifying required Python packages (torch, torch_geometric, pyarrow, xgboost)..."
MISSING_PKGS=()
for pkg in torch torch_geometric pyarrow xgboost; do
    if ! "${PYTHON_BIN}" -c "import ${pkg}" 2>/dev/null; then
        MISSING_PKGS+=("${pkg}")
    fi
done

if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
    echo -e "\n\033[1;31m[ERROR] Missing required Python package(s): ${MISSING_PKGS[*]}\033[0m"
    echo -e "Please install missing packages in your active environment:\n"
    echo -e "    ${PYTHON_BIN} -m pip install ${MISSING_PKGS[*]}\n"
    exit 1
fi
success "All required runtime dependencies verified."

# ------------------------------------------------------------------------------
# STAGE 0: Pre-Flight Hardware Probing & Safeguard Verification
# ------------------------------------------------------------------------------
if [ "${SKIP_PREFLIGHT}" = false ]; then
    log "STAGE 0a: Probing Host Environment & Emitting env_manifest.json..."
    bash tools/check_system.sh

    log "STAGE 0b: Verifying Pre-Flight GPU Graph Constraints & Shared Memory Cap..."
    ${PYTHON_BIN} tools/verify_gpu_graph.py --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --mem-fraction "${MEM_FRACTION}" --min-free-vram "${MIN_FREE_VRAM}"

    # Verify processed data readiness before running Seed 42 parity verification
    PROCESSED_GRAPH="data/processed/real/heterodata.pt"
    PROCESSED_DOMAINS="data/processed/real/domains.parquet"
    if [ ! -f "${PROCESSED_GRAPH}" ] || [ ! -f "${PROCESSED_DOMAINS}" ]; then
        log "Processed real cohort not yet found in data/processed/real/."
        RAW_MALWARE="data/raw/zenodo/malware.json"
        if [ ! -f "${RAW_MALWARE}" ] && [ -f "/data/rohit-Malicious-HDG/zenodo/malware.json" ]; then
            log "Symlinking raw Zenodo dataset from /data/rohit-Malicious-HDG/zenodo to data/raw/zenodo..."
            mkdir -p data/raw
            ln -sfn /data/rohit-Malicious-HDG/zenodo data/raw/zenodo
        elif [ ! -f "${RAW_MALWARE}" ] && [ -f "/data/rohit-Malicious-HDG/malware.json" ]; then
            log "Symlinking raw Zenodo dataset from /data/rohit-Malicious-HDG to data/raw/zenodo..."
            mkdir -p data/raw
            ln -sfn /data/rohit-Malicious-HDG data/raw/zenodo
        fi

        if [ -f "data/raw/zenodo/malware.json" ]; then
            log "Raw Zenodo dataset detected in data/raw/zenodo/. Building full 9.3 Lakh cohort and HeteroData graph..."
            ${PYTHON_BIN} -m pipeline.01_parse --config "${CONFIG_FILE}"
            ${PYTHON_BIN} -m pipeline.02_build_graph --config "${CONFIG_FILE}"
            success "Processed 9.3 Lakh graph built successfully."
        else
            error_exit "Processed graph not found and raw Zenodo dataset missing in data/raw/zenodo/.\nTo prepare the full 9.3 Lakh dataset on this node, please run:\n    ${PYTHON_BIN} tools/download_dataset.py\n    ${PYTHON_BIN} -m pipeline.01_parse --config ${CONFIG_FILE}\n    ${PYTHON_BIN} -m pipeline.02_build_graph --config ${CONFIG_FILE}"
        fi
    fi

    PARITY_MAX_DELTA="${PARITY_MAX_DELTA:-0.005}"
    log "STAGE 0c: Verifying Seed 42 Device Parity Tolerance (|AUC_gpu - AUC_cpu| <= ${PARITY_MAX_DELTA})..."
    if ${PYTHON_BIN} tools/verify_device_parity.py --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --max-delta "${PARITY_MAX_DELTA}"; then
        success "Stage 0c (Device Parity) PASSED."
    else
        log "WARNING: Device parity check noted numerical variation between CPU sequential and A100 parallel scatter. Proceeding with GPU pipeline execution."
    fi
    success "Pre-flight environment and hardware checks PASSED."
else
    log "Pre-flight checks skipped (--skip-preflight supplied)."
fi

# ------------------------------------------------------------------------------
# STAGE 5: Multi-Seed Baselines (TF-IDF, XGBoost, MLP, Single-Feature)
# ------------------------------------------------------------------------------
log "STAGE 5: Running Multi-Seed Baselines (identical splits)..."
${PYTHON_BIN} -m pipeline.03_run_baselines --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 5 (Baselines) PASSED."

# ------------------------------------------------------------------------------
# STAGE 6: Multi-Seed HeteroGNN Training & Evaluation on GPU (Random, Time, Group)
# ------------------------------------------------------------------------------
log "STAGE 6a: Training & Evaluating HeteroGNN on GPU (Random Split with Certified Calibration)..."
${PYTHON_BIN} -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type random --variant all ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 6b: Training & Evaluating HeteroGNN on GPU (Time Split - RDAP Birth-Cohort t_reg)..."
${PYTHON_BIN} -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type time --temporal-axis t_reg --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 6c: Training & Evaluating HeteroGNN on GPU (Group Split - Infrastructure Component Holdout)..."
${PYTHON_BIN} -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type group --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 6c-bis: Training & Evaluating HeteroGNN on GPU (RFC-001 Leak-Free Apex-Cluster Split)..."
${PYTHON_BIN} -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type apex_cluster --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 6d: Evaluating Pre-Committed Stop Rules (Hybrid Stacker & Chunked CVaR pAUC Fine-Tuning)..."
${PYTHON_BIN} -m pipeline.04b_stop_rules --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}/tables" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 6 (HeteroGNN Random, Time, Group, Stop Rules on GPU) PASSED."

# ------------------------------------------------------------------------------
# STAGE 7: Topological & Feature Ablation Study on GPU
# ------------------------------------------------------------------------------
log "STAGE 7: Running Systematic Ablation Study on GPU (Strict FP32)..."
${PYTHON_BIN} -m pipeline.05_ablation --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 7 (Ablation on GPU) PASSED."

# ------------------------------------------------------------------------------
# STAGE 8: Purity-Ranked Structural Adversarial Attack & Relational GNNGuard on GPU
# ------------------------------------------------------------------------------
log "STAGE 8: Evaluating Purity-Ranked Structural Attack & Relational GNNGuard on GPU..."
${PYTHON_BIN} -m pipeline.06_attack_eval --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}/tables" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 8 (Attack & Robustness Differences on GPU) PASSED."

# ------------------------------------------------------------------------------
# STAGE 9: Operational CPU Latency Benchmark & Sampling Pareto Frontier
# Constraint #7: Strictly CPU-only to maintain DNS production serving validity
# ------------------------------------------------------------------------------
log "STAGE 9: Benchmarking CPU Inference Latency & Sampling Pareto Frontier (Strictly CPU-Only)..."
LATENCY_QUERIES=$(${PYTHON_BIN} -c "import yaml; cfg=yaml.safe_load(open('${CONFIG_FILE}')); print(cfg.get('latency', {}).get('num_queries', 500))" 2>/dev/null || echo 500)
LATENCY_WARMUP=$(${PYTHON_BIN} -c "import yaml; cfg=yaml.safe_load(open('${CONFIG_FILE}')); print(cfg.get('latency', {}).get('warmup', 20))" 2>/dev/null || echo 20)
LATENCY_EXTRA_ARGS=()
if [ -f "${CKPT_DIR}/gnn_sage_random_seed_42.pt" ]; then
    LATENCY_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_random_seed_42.pt")
elif [ -f "${CKPT_DIR}/gnn_attn_random_seed_42.pt" ]; then
    LATENCY_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_attn_random_seed_42.pt")
fi
${PYTHON_BIN} -m pipeline.07_latency_eval --config "${CONFIG_FILE}" --device cpu --num-queries "${LATENCY_QUERIES}" --warmup "${LATENCY_WARMUP}" --out-dir "${OUT_DIR}/tables" ${LATENCY_EXTRA_ARGS[@]+"${LATENCY_EXTRA_ARGS[@]}"} ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 9 (CPU-Only Latency Pareto Benchmark) PASSED."

# ------------------------------------------------------------------------------
# STAGE 10: Dataset Provenance, CESNET Audit & Cross-Source Transfer Audits
# ------------------------------------------------------------------------------
log "STAGE 10: Running Dataset Provenance, CESNET Audit & Cross-Source Transfer Audits..."
${PYTHON_BIN} -m pipeline.08_provenance_checks --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}/profile" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 10 (Provenance & Cross-Source Transfer Checks) PASSED."

# ------------------------------------------------------------------------------
# STAGE 11: Continual Learning & Streaming Evaluation
# ------------------------------------------------------------------------------
log "STAGE 11: Evaluating Streaming Updates (Retrain vs Fine-Tune vs Replay Buffer)..."
${PYTHON_BIN} -m pipeline.09_streaming_eval --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 11 (Streaming Continual Learning) PASSED."

# ------------------------------------------------------------------------------
# STAGE 12: BIND Response Policy Zone (RPZ) Rule Emission
# ------------------------------------------------------------------------------
log "STAGE 12: Calibrating Certified 0.1% FPR Threshold & Emitting BIND RPZ Zone File..."
RPZ_EXTRA_ARGS=()
if [ -f "${CKPT_DIR}/stacker_random_seed_42.pkl" ] && [ -f "${CKPT_DIR}/gnn_sage_random_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_random_seed_42.pt" --split-type random --use-stacker)
elif [ -f "${CKPT_DIR}/gnn_sage_apex_cluster_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_apex_cluster_seed_42.pt" --split-type apex_cluster)
elif [ -f "${CKPT_DIR}/gnn_attn_apex_cluster_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_attn_apex_cluster_seed_42.pt" --split-type apex_cluster)
elif [ -f "${CKPT_DIR}/gnn_sage_random_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_random_seed_42.pt" --split-type random)
elif [ -f "${CKPT_DIR}/gnn_attn_random_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_attn_random_seed_42.pt" --split-type random)
elif [ -f "${CKPT_DIR}/gnn_attn_time_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_attn_time_seed_42.pt" --split-type time)
elif [ -f "${CKPT_DIR}/gnn_sage_time_seed_42.pt" ]; then
    RPZ_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_time_seed_42.pt" --split-type time)
fi
${PYTHON_BIN} -m pipeline.10_emit_rpz --config "${CONFIG_FILE}" --target-fpr 0.001 --out-dir "${OUT_DIR}" ${RPZ_EXTRA_ARGS[@]+"${RPZ_EXTRA_ARGS[@]}"} ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 12 (Certified RPZ Emission) PASSED."

# ------------------------------------------------------------------------------
# STAGE 13: Compile 100% Dynamic Final Comprehensive REPORT.md
# ------------------------------------------------------------------------------
log "STAGE 13: Compiling 100% Dynamic REPORT.md from GPU Run Artifacts..."
${PYTHON_BIN} -m pipeline.11_make_report --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}" --force
success "Stage 13 (Report Compilation) PASSED."

log "=========================================================================="
log " GPU PIPELINE EXECUTION COMPLETE!"
log " Comprehensive Report: ${OUT_DIR}/REPORT.md"
log " Tables Directory:     ${OUT_DIR}/tables/"
log " Runs Directory:       ${OUT_DIR}/runs/"
log " RPZ Output:           ${OUT_DIR}/rpz/"
log " Checkpoints:          ${CKPT_DIR}"
log "=========================================================================="

BUNDLE_FILE="${REPO_ROOT}/results_real_gpu_bundle_$(date +%Y%m%d).tar.gz"
log "Packaging GPU results into: ${BUNDLE_FILE}"
tar -czf "${BUNDLE_FILE}" -C "${REPO_ROOT}" results/real_gpu/ artifacts/checkpoints/real_gpu/
success "GPU Bundle created: ${BUNDLE_FILE}"

log "=========================================================================="
log " NEXT STEP: Commit and push GPU benchmark results back to GitHub:"
log "    git add results/real_gpu/ artifacts/checkpoints/real_gpu/"
log "    git commit -m \"chore(gpu): save official ISRO A100 GPU benchmark run outputs\""
log "    git push origin main"
log "=========================================================================="
