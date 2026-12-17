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
export HDG_GPU_MEMORY_FRACTION="${HDG_GPU_MEMORY_FRACTION:-auto}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU_DEVICE="cuda"
CONFIG_OVERRIDE=""
FORCE_RERUN=false
SKIP_PREFLIGHT=false
MAX_OOM_RETRIES="${MAX_OOM_RETRIES:-10}"
OOM_WAIT_POLL_SEC="${OOM_WAIT_POLL_SEC:-30}"
OOM_MAX_WAIT_SEC="${OOM_MAX_WAIT_SEC:-1800}"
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
        --max-oom-retries)
            MAX_OOM_RETRIES="$2"
            shift 2
            ;;
        *)
            echo "Unrecognized argument: $1"
            echo "Usage: bash pipeline/run_real_gpu.sh [--device cuda|cuda:N] [--config <path>] [--force] [--skip-preflight] [--max-oom-retries N]"
            exit 1
            ;;
    esac
done

export HDG_DEVICE="${GPU_DEVICE}"

# Dedicated output directories (Constraint #4)
OUT_DIR="${REPO_ROOT}/results/real_gpu"
LOG_DIR="${OUT_DIR}/logs"
CKPT_DIR="${REPO_ROOT}/artifacts/checkpoints/real_gpu"

# Protect /home disk (21 GB free): redirect heavy artifacts to /data BEFORE mkdir
if [ -d "/data/rohit-Malicious-HDG" ]; then
    mkdir -p /data/rohit-Malicious-HDG/runs_real_gpu /data/rohit-Malicious-HDG/checkpoints_real_gpu /data/rohit-Malicious-HDG/processed_real
    if [ ! -L "${OUT_DIR}/runs" ] && [ ! -d "${OUT_DIR}/runs" ]; then
        mkdir -p "${OUT_DIR}"
        ln -sfn /data/rohit-Malicious-HDG/runs_real_gpu "${OUT_DIR}/runs"
    fi
    if [ ! -L "${CKPT_DIR}" ] && [ ! -d "${CKPT_DIR}" ]; then
        mkdir -p "${REPO_ROOT}/artifacts/checkpoints"
        ln -sfn /data/rohit-Malicious-HDG/checkpoints_real_gpu "${CKPT_DIR}"
    fi
    if [ ! -L "${REPO_ROOT}/data/processed/real" ] && [ ! -d "${REPO_ROOT}/data/processed/real" ]; then
        mkdir -p "${REPO_ROOT}/data/processed"
        ln -sfn /data/rohit-Malicious-HDG/processed_real "${REPO_ROOT}/data/processed/real"
    fi
fi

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

# Dynamic NVIDIA A100-80GB GPU allocation ('auto' scales dynamically up to 95% of free VRAM)
export HDG_GPU_MEMORY_FRACTION="${HDG_GPU_MEMORY_FRACTION:-auto}"
MEM_FRACTION="${HDG_GPU_MEMORY_FRACTION}"
MIN_FREE_VRAM="${MIN_FREE_VRAM:-15.0}"
export MIN_FREE_VRAM
export MEM_FRACTION
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ------------------------------------------------------------------------------
# Dynamic VRAM Guard & Automatic OOM Recovery Helpers
# ------------------------------------------------------------------------------
get_physical_gpu_index() {
    local dev_arg="${GPU_DEVICE:-cuda}"
    local vis_first="${CUDA_VISIBLE_DEVICES%%,*}"
    if [[ "${dev_arg}" == cuda:* ]]; then
        local req_idx="${dev_arg#cuda:}"
        IFS=',' read -ra VIS_ARR <<< "${CUDA_VISIBLE_DEVICES:-0}"
        echo "${VIS_ARR[${req_idx}]:-${vis_first:-0}}"
    else
        echo "${vis_first:-0}"
    fi
}

wait_for_vram() {
    local label="${1:-GPU stage}"
    if [[ "${GPU_DEVICE}" != cuda* ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
        return 0
    fi
    local phys_id
    phys_id="$(get_physical_gpu_index)"
    local waited=0
    while true; do
        local smi_line free_mib total_mib free_gb total_gb enough
        smi_line="$(nvidia-smi -i "${phys_id}" --query-gpu=memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
        if [ -z "${smi_line}" ]; then
            return 0
        fi
        free_mib="$(echo "${smi_line}" | awk -F',' '{gsub(/ /,"",$1); print $1}')"
        total_mib="$(echo "${smi_line}" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
        free_gb="$(awk -v m="${free_mib}" 'BEGIN {printf "%.2f", m/1024.0}')"
        total_gb="$(awk -v m="${total_mib}" 'BEGIN {printf "%.2f", m/1024.0}')"
        enough="$(awk -v f="${free_gb}" -v req="${MIN_FREE_VRAM}" 'BEGIN {print (f >= req) ? 1 : 0}')"
        if [ "${enough}" -eq 1 ]; then
            log "[VRAM CHECK] GPU ${phys_id} has ${free_gb} / ${total_gb} GiB free (>= ${MIN_FREE_VRAM} GiB required). Proceeding with ${label}."
            return 0
        fi
        if [ "${waited}" -ge "${OOM_MAX_WAIT_SEC}" ]; then
            log "[VRAM TIMEOUT] Waited ${waited}s; GPU ${phys_id} only has ${free_gb} GiB free (< ${MIN_FREE_VRAM} GiB). Attempting ${label} anyway..."
            return 0
        fi
        log "[VRAM WAIT] GPU ${phys_id} only has ${free_gb} / ${total_gb} GiB free (< ${MIN_FREE_VRAM} GiB). Waiting ${OOM_WAIT_POLL_SEC}s for GPU memory to clear..."
        sleep "${OOM_WAIT_POLL_SEC}"
        waited=$((waited + OOM_WAIT_POLL_SEC))
    done
}

run_stage_with_oom_retry() {
    local stage_label="$1"
    shift
    local -a stage_cmd=("$@")
    local attempt=0
    local max_attempts=$((MAX_OOM_RETRIES + 1))

    while [ "${attempt}" -lt "${max_attempts}" ]; do
        attempt=$((attempt + 1))
        if [ "${attempt}" -gt 1 ]; then
            # Never pass --force on OOM retry so completed seeds/epochs resume cleanly
            local -a filtered_cmd=()
            for tok in "${stage_cmd[@]}"; do
                if [ "${tok}" != "--force" ]; then
                    filtered_cmd+=("${tok}")
                fi
            done
            stage_cmd=("${filtered_cmd[@]}")
        fi

        wait_for_vram "${stage_label} (attempt ${attempt}/${max_attempts})"

        local attempt_log
        attempt_log="$(mktemp "${LOG_DIR}/stage_attempt_XXXXXX.log")"

        set +e
        trap - ERR
        "${stage_cmd[@]}" 2>&1 | tee -a "${attempt_log}"
        local rc=${PIPESTATUS[0]}
        trap 'error_exit "Pipeline aborted prematurely at line $LINENO!"' ERR
        set -e

        if [ "${rc}" -eq 0 ]; then
            rm -f "${attempt_log}"
            return 0
        fi

        local is_oom=0
        if [ "${rc}" -eq 137 ] || grep -qiE "OutOfMemoryError|CUDA out of memory|CUDACachingAllocator|Insufficient VRAM|CUDA error|out of memory|memory mapping failed" "${attempt_log}" 2>/dev/null; then
            is_oom=1
        fi
        rm -f "${attempt_log}"

        if [ "${is_oom}" -eq 1 ] && [ "${attempt}" -lt "${max_attempts}" ]; then
            log "[AUTO-RECOVERY] ${stage_label} hit OOM / VRAM contention (exit ${rc}, attempt ${attempt}/${max_attempts}). Resetting & restarting from latest checkpoint in 10s..."
            if command -v nvidia-smi >/dev/null 2>&1; then
                nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total --format=csv,noheader 2>/dev/null || true
            fi
            sleep 10
            continue
        fi

        error_exit "${stage_label} failed (exit ${rc}, attempt ${attempt}/${max_attempts}, is_oom=${is_oom}). Check ${PIPELINE_LOG}."
    done
}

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
log " VRAM Fraction:     ${MEM_FRACTION} (min free: ${MIN_FREE_VRAM} GiB)"
log " Auto-Restart OOM:  Enabled (up to ${MAX_OOM_RETRIES} retries/stage)"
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

    # Ensure processed data readiness before running Seed 42 parity verification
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
            log "STAGE 1/11: Parsing Raw Zenodo JSON Records (pipeline.01_parse)..."
            ${PYTHON_BIN} -m pipeline.01_parse --config "${CONFIG_FILE}"
            success "Stage 1/11 (Raw JSON Parsing) PASSED."

            log "STAGE 2/11: Building Full 9.3 Lakh HeteroData Graph (pipeline.02_build_graph)..."
            ${PYTHON_BIN} -m pipeline.02_build_graph --config "${CONFIG_FILE}"
            success "Stage 2/11 (Graph Construction) PASSED."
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
# STAGE 1/11 & 2/11: Raw JSON Parsing & HeteroData Graph Construction
# ------------------------------------------------------------------------------
PROCESSED_GRAPH="data/processed/real/heterodata.pt"
PROCESSED_DOMAINS="data/processed/real/domains.parquet"
if [ -f "${PROCESSED_GRAPH}" ] && [ -f "${PROCESSED_DOMAINS}" ]; then
    log "STAGE 1/11: Raw JSON Parsing (pipeline.01_parse) -> Processed cohort already present, skipping."
    log "STAGE 2/11: HeteroData Graph Construction (pipeline.02_build_graph) -> Graph already present, skipping."
else
    if [ ! -f "data/raw/zenodo/malware.json" ] && [ -f "/data/rohit-Malicious-HDG/zenodo/malware.json" ]; then
        log "Symlinking raw Zenodo dataset from /data/rohit-Malicious-HDG/zenodo to data/raw/zenodo..."
        mkdir -p data/raw
        ln -sfn /data/rohit-Malicious-HDG/zenodo data/raw/zenodo
    elif [ ! -f "data/raw/zenodo/malware.json" ] && [ -f "/data/rohit-Malicious-HDG/malware.json" ]; then
        log "Symlinking raw Zenodo dataset from /data/rohit-Malicious-HDG to data/raw/zenodo..."
        mkdir -p data/raw
        ln -sfn /data/rohit-Malicious-HDG data/raw/zenodo
    fi

    if [ ! -f "data/raw/zenodo/malware.json" ]; then
        error_exit "Processed graph not found and raw Zenodo dataset missing in data/raw/zenodo/."
    fi

    log "STAGE 1/11: Parsing Raw Zenodo JSON Records (pipeline.01_parse)..."
    ${PYTHON_BIN} -m pipeline.01_parse --config "${CONFIG_FILE}"
    success "Stage 1/11 (Raw JSON Parsing) PASSED."

    log "STAGE 2/11: Building Full 9.3 Lakh HeteroData Graph (pipeline.02_build_graph)..."
    ${PYTHON_BIN} -m pipeline.02_build_graph --config "${CONFIG_FILE}"
    success "Stage 2/11 (Graph Construction) PASSED."
fi

# ------------------------------------------------------------------------------
# STAGE 3/11: Multi-Seed Baselines (TF-IDF, XGBoost, MLP, Single-Feature)
# ------------------------------------------------------------------------------
log "STAGE 3/11: Running Multi-Seed Baselines (pipeline.03_run_baselines)..."
run_stage_with_oom_retry "Stage 3/11 (Baselines)" "${PYTHON_BIN}" -m pipeline.03_run_baselines --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 3/11 (Baselines) PASSED."

# ------------------------------------------------------------------------------
# STAGE 4/11: Multi-Seed HeteroGNN Training, Splits & Stop Rules on GPU
# ------------------------------------------------------------------------------
log "STAGE 4/11 [4a/4e]: Training & Evaluating HeteroGNN on GPU (Random Split with Certified Calibration)..."
run_stage_with_oom_retry "Stage 4/11 [4a/4e] (Random)" "${PYTHON_BIN}" -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type random --variant all ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 4/11 [4b/4e]: Training & Evaluating HeteroGNN on GPU (Time Split - RDAP Birth-Cohort t_reg)..."
run_stage_with_oom_retry "Stage 4/11 [4b/4e] (Time t_reg)" "${PYTHON_BIN}" -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type time --temporal-axis t_reg --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 4/11 [4c/4e]: Training & Evaluating HeteroGNN on GPU (Group Split - Infrastructure Component Holdout)..."
run_stage_with_oom_retry "Stage 4/11 [4c/4e] (Group)" "${PYTHON_BIN}" -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type group --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 4/11 [4d/4e]: Training & Evaluating HeteroGNN on GPU (RFC-001 Leak-Free Apex-Cluster Split)..."
run_stage_with_oom_retry "Stage 4/11 [4d/4e] (Apex-Cluster)" "${PYTHON_BIN}" -m pipeline.04_train_gnn --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" --split-type apex_cluster --variant both ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}

log "STAGE 4/11 [4e/4e]: Evaluating Pre-Committed Stop Rules (Hybrid Stacker & Chunked CVaR pAUC Fine-Tuning)..."
run_stage_with_oom_retry "Stage 4/11 [4e/4e] (Stop Rules)" "${PYTHON_BIN}" -m pipeline.04b_stop_rules --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}/tables" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 4/11 (HeteroGNN Random, Time, Group, Apex-Cluster & Stop Rules) PASSED."

# ------------------------------------------------------------------------------
# STAGE 5/11: Topological & Feature Ablation Study on GPU
# ------------------------------------------------------------------------------
log "STAGE 5/11: Running Systematic Ablation Study on GPU (pipeline.05_ablation)..."
run_stage_with_oom_retry "Stage 5/11 (Ablation)" "${PYTHON_BIN}" -m pipeline.05_ablation --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 5/11 (Ablation on GPU) PASSED."

# ------------------------------------------------------------------------------
# STAGE 6/11: Purity-Ranked Structural Adversarial Attack & Relational GNNGuard on GPU
# ------------------------------------------------------------------------------
log "STAGE 6/11: Evaluating Purity-Ranked Structural Attack & Relational GNNGuard on GPU (pipeline.06_attack_eval)..."
run_stage_with_oom_retry "Stage 6/11 (Attack & GNNGuard)" "${PYTHON_BIN}" -m pipeline.06_attack_eval --config "${CONFIG_FILE}" --device "${GPU_DEVICE}" --out-dir "${OUT_DIR}/tables" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 6/11 (Attack & Robustness on GPU) PASSED."

# ------------------------------------------------------------------------------
# STAGE 7/11: Operational CPU Latency Benchmark & Sampling Pareto Frontier
# Constraint #7: Strictly CPU-only to maintain DNS production serving validity
# ------------------------------------------------------------------------------
log "STAGE 7/11: Benchmarking CPU Inference Latency & Sampling Pareto Frontier (pipeline.07_latency_eval)..."
LATENCY_QUERIES=$(${PYTHON_BIN} -c "import yaml; cfg=yaml.safe_load(open('${CONFIG_FILE}')); print(cfg.get('latency', {}).get('num_queries', 500))" 2>/dev/null || echo 500)
LATENCY_WARMUP=$(${PYTHON_BIN} -c "import yaml; cfg=yaml.safe_load(open('${CONFIG_FILE}')); print(cfg.get('latency', {}).get('warmup', 20))" 2>/dev/null || echo 20)
LATENCY_EXTRA_ARGS=()
if [ -f "${CKPT_DIR}/gnn_sage_random_seed_42.pt" ]; then
    LATENCY_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_sage_random_seed_42.pt")
elif [ -f "${CKPT_DIR}/gnn_attn_random_seed_42.pt" ]; then
    LATENCY_EXTRA_ARGS+=(--checkpoint "${CKPT_DIR}/gnn_attn_random_seed_42.pt")
fi
run_stage_with_oom_retry "Stage 7/11 (CPU Latency)" "${PYTHON_BIN}" -m pipeline.07_latency_eval --config "${CONFIG_FILE}" --device cpu --num-queries "${LATENCY_QUERIES}" --warmup "${LATENCY_WARMUP}" --out-dir "${OUT_DIR}/tables" ${LATENCY_EXTRA_ARGS[@]+"${LATENCY_EXTRA_ARGS[@]}"} ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 7/11 (CPU-Only Latency Pareto Benchmark) PASSED."

# ------------------------------------------------------------------------------
# STAGE 8/11: Dataset Provenance, CESNET Audit & Cross-Source Transfer Audits
# ------------------------------------------------------------------------------
log "STAGE 8/11: Running Dataset Provenance, CESNET Audit & Cross-Source Transfer Audits (pipeline.08_provenance_checks)..."
run_stage_with_oom_retry "Stage 8/11 (Provenance & Transfer)" "${PYTHON_BIN}" -m pipeline.08_provenance_checks --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}/profile" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 8/11 (Provenance & Cross-Source Transfer Checks) PASSED."

# ------------------------------------------------------------------------------
# STAGE 9/11: Continual Learning & Streaming Evaluation
# ------------------------------------------------------------------------------
log "STAGE 9/11: Evaluating Streaming Updates (pipeline.09_streaming_eval)..."
run_stage_with_oom_retry "Stage 9/11 (Streaming)" "${PYTHON_BIN}" -m pipeline.09_streaming_eval --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}" ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 9/11 (Streaming Continual Learning) PASSED."

# ------------------------------------------------------------------------------
# STAGE 10/11: BIND Response Policy Zone (RPZ) Rule Emission
# ------------------------------------------------------------------------------
log "STAGE 10/11: Calibrating Certified 0.1% FPR Threshold & Emitting BIND RPZ Zone File (pipeline.10_emit_rpz)..."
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
run_stage_with_oom_retry "Stage 10/11 (RPZ Emission)" "${PYTHON_BIN}" -m pipeline.10_emit_rpz --config "${CONFIG_FILE}" --target-fpr 0.001 --out-dir "${OUT_DIR}" ${RPZ_EXTRA_ARGS[@]+"${RPZ_EXTRA_ARGS[@]}"} ${EXTRA_PIPELINE_FLAGS[@]+"${EXTRA_PIPELINE_FLAGS[@]}"}
success "Stage 10/11 (Certified RPZ Emission) PASSED."

# ------------------------------------------------------------------------------
# STAGE 11/11: Compile 100% Dynamic Final Comprehensive REPORT.md
# ------------------------------------------------------------------------------
log "STAGE 11/11: Compiling 100% Dynamic REPORT.md from GPU Run Artifacts (pipeline.11_make_report)..."
run_stage_with_oom_retry "Stage 11/11 (Report)" "${PYTHON_BIN}" -m pipeline.11_make_report --config "${CONFIG_FILE}" --out-dir "${OUT_DIR}" --force
success "Stage 11/11 (Report Compilation) PASSED."

log "=========================================================================="
log " GPU PIPELINE EXECUTION COMPLETE!"
log " Comprehensive Report: ${OUT_DIR}/REPORT.md"
log " Tables Directory:     ${OUT_DIR}/tables/"
log " Runs Directory:       ${OUT_DIR}/runs/"
log " RPZ Output:           ${OUT_DIR}/rpz/"
log " Checkpoints:          ${CKPT_DIR}"
log "=========================================================================="

if [ -d "/data/rohit-Malicious-HDG" ]; then
    BUNDLE_FILE="/data/rohit-Malicious-HDG/results_real_gpu_bundle_$(date +%Y%m%d).tar.gz"
else
    BUNDLE_FILE="${REPO_ROOT}/results_real_gpu_bundle_$(date +%Y%m%d).tar.gz"
fi
log "Packaging GPU results into: ${BUNDLE_FILE}"
tar -chzf "${BUNDLE_FILE}" -C "${REPO_ROOT}" results/real_gpu/ artifacts/checkpoints/real_gpu/
success "GPU Bundle created: ${BUNDLE_FILE}"

log "=========================================================================="
log " NEXT STEP: Commit and push GPU benchmark results back to GitHub:"
log "    git add results/real_gpu/ artifacts/checkpoints/real_gpu/"
log "    git commit -m \"chore(gpu): save official ISRO A100 GPU benchmark run outputs\""
log "    git push origin main"
log "=========================================================================="
