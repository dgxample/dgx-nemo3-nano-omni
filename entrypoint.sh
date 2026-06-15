#!/bin/bash
set -e

SECURITY_LEVEL="${SECURITY_LEVEL:-strict}"

# First pass: running as root — apply security then drop to containeruser.
# Export _PHASE before exec so the re-invoked script sees it and skips this block.
if [ "${_PHASE:-root}" = "root" ]; then
    if [ "${SECURITY_LEVEL}" = "strict" ]; then
        if ! command -v iptables >/dev/null 2>&1; then
            echo "[startup] FATAL: iptables not found — rebuild the image (iptables must be installed unconditionally)" >&2
            exit 1
        fi
        iptables -A OUTPUT -d 127.0.0.11 -j DROP
    fi
    # Named volumes mount as root-owned; fix ownership before dropping privileges.
    chown containeruser:containeruser /app/.cache /app/.triton
    export _PHASE=user
    exec setpriv --reuid=containeruser --regid=containeruser --clear-groups \
         --inh-caps=-all --bounding-set=-all "$0" "$@"
fi

MODEL_VARIANT="${MODEL_VARIANT:-NVFP4}"
API_PORT="${API_PORT:-5000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
# Set to the measured block count to skip the 6-8 minute profiling pass on startup.
# Formula: max_num_seqs * max_model_len / block_size(16).
# At max-num-seqs=8, max-model-len=131072: 8 * 131072 / 16 = 65536.
# Leave at 0 to let vLLM profile and report the value, then set it here permanently.
NUM_GPU_BLOCKS="${NUM_GPU_BLOCKS:-0}"
MODEL_PATH="/models/${MODEL_VARIANT}"
VLLM_LOG=/tmp/vllm.log

# ---------------------------------------------------------------------------
# Pre-load diagnostics
# ---------------------------------------------------------------------------

log_memory_summary() {
    local label="$1"
    echo "=== MEMORY: ${label} ==="

    # GPU (on DGX Spark this is the unified pool reported from the GPU's view)
    if command -v nvidia-smi &>/dev/null; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free \
            --format=csv,noheader,nounits \
        | awk -F', ' '{
            if ($4 == 0 && $3 == 0)
                printf "  GPU%-2s %-28s (unified memory — see System RAM below)\n", $1, "("$2")"
            else
                printf "  GPU%-2s %-28s total=%6d MiB  used=%6d MiB  free=%6d MiB\n",
                       $1, "("$2")", $4, $3, $5
          }'
    fi

    # System RAM — on DGX Spark (unified LPDDR5X) this IS the GPU memory pool
    if [ -f /proc/meminfo ]; then
        awk '
            /^MemTotal/     { total = $2 }
            /^MemAvailable/ { avail = $2 }
            END {
                used = total - avail
                printf "  System RAM                   total=%6d MiB  used=%6d MiB  free=%6d MiB\n",
                       total/1024, used/1024, avail/1024
            }
        ' /proc/meminfo
    fi

    # /dev/shm — shows actual container shm allocation vs the shm_size: cap
    if [ -d /dev/shm ]; then
        df -m /dev/shm 2>/dev/null \
        | awk 'NR==2 {printf "  /dev/shm (container cap)     total=%6d MiB  used=%6d MiB  free=%6d MiB\n",
                              $2, $3, $4}'
    fi

    echo ""
}

check_memory_architecture() {
    local gpu_mib sys_mib
    # GB10 (DGX Spark) returns [N/A] for GPU memory via --query-gpu because it uses
    # unified memory. Strip anything non-numeric; if the result is empty or zero, skip.
    gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
              | head -1 | grep -oE '^[0-9]+' || true)
    sys_mib=$(awk '/^MemTotal/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
    [ -z "$gpu_mib" ] || [ -z "$sys_mib" ] || [ "$sys_mib" -eq 0 ] || [ "$gpu_mib" -eq 0 ] && return

    local pct=$(( gpu_mib * 100 / sys_mib ))
    if [ "$pct" -gt 90 ]; then
        local budget=$(echo "$gpu_mib $GPU_MEMORY_UTILIZATION" | awk '{printf "%d", $1 * $2}')
        local kv_est=$(( budget - 21000 ))
        echo "WARNING: Unified memory architecture detected (GPU mem ≈ system RAM)."
        echo "  GPU memory reported          : ${gpu_mib} MiB"
        echo "  System RAM total             : ${sys_mib} MiB"
        echo "  GPU_MEMORY_UTILIZATION budget: ${budget} MiB"
        echo "  Estimated KV cache slice     : ~${kv_est} MiB  (budget minus ~21 GB weights)"
        echo "  CPU offload wastes memory here: CPU and GPU share the same physical DRAM."
        echo "  Consider --max-num-batched-tokens to cap KV cache by token count instead."
        echo ""
    fi
}

check_model_directory() {
    echo "=== MODEL DIRECTORY ==="
    du -sh /models/*/ 2>/dev/null | awk '{printf "  %s  %s\n", $1, $2}' || true
    local _count
    _count=$(ls -d /models/NVFP4 /models/FP8 /models/BF16 2>/dev/null | wc -l)
    if [ "$_count" -gt 1 ]; then
        echo "  NOTE: Multiple variants present. Only ${MODEL_VARIANT} will be loaded."
    fi
    echo "  Loading: ${MODEL_PATH}"
    echo ""
}

# ---------------------------------------------------------------------------
# Post-load memory monitor (background)
#
# Parses vLLM's own startup log for the per-component breakdown:
#   initial_memory_usage  = model weights + framework overhead before profiling
#   memory_usage_post_profile = weights as loaded for inference
#   kv_cache_size         = KV cache pre-allocation
#   non_torch_memory      = CUDA kernels, misc
#
# Also checks for CPU blocks > 0, which on DGX Spark means the model's KV
# blocks are being mirrored into the same physical DRAM — pure waste.
# ---------------------------------------------------------------------------

# Probe vLLM's /health endpoint and classify the result. Prints exactly one of:
#   HEALTHY       — HTTP 200, engine is ready to serve
#   STARTING      — connection refused / not listening yet (normal during load)
#   ERROR:<code>  — server IS listening but returned a non-200 (engine failed,
#                   or middleware is raising on every request)
# The old check used a bare urlopen, which raises on any non-200 and so could not
# tell a dead-but-listening engine from one still starting — it just looped
# "warmup" forever. The 5s timeout also keeps a wedged socket from stalling us.
probe_health() {
    python3 - "$((API_PORT + 1))" <<'PY' 2>/dev/null
import sys, urllib.request, urllib.error
port = sys.argv[1]
try:
    r = urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=5)
    print("HEALTHY" if r.status == 200 else "ERROR:%s" % r.status)
except urllib.error.HTTPError as e:
    print("ERROR:%s" % e.code)
except Exception:
    print("STARTING")
PY
}

start_memory_monitor() {
    (
        local elapsed=0
        local phase="loading weights"
        local phase_start=0
        local status err_count=0
        while true; do
            status=$(probe_health)
            [ "$status" = "HEALTHY" ] && break
            sleep 10
            elapsed=$(( elapsed + 10 ))

            # Detect phase transitions by watching the log
            if [ "$phase" = "loading weights" ] \
               && grep -q "safetensors checkpoint shards: 100%" "$VLLM_LOG" 2>/dev/null; then
                phase_start=$elapsed
                if [ "${NUM_GPU_BLOCKS}" -gt 0 ]; then
                    phase="encoder warmup"
                    echo "=== PHASE 2/2: encoder warmup starting — no vLLM output during this (~2 min) ==="
                else
                    phase="encoder + KV cache profiling"
                    echo "=== PHASE 2/2: encoder + KV cache profiling starting — no vLLM output during this (~7 min) ==="
                fi
            fi

            case "$status" in
                ERROR:*)
                    # Listening but /health is failing — the engine is up in name
                    # only (crashed engine core, or middleware raising on every
                    # request). Surface it loudly instead of masking it as warmup.
                    err_count=$(( err_count + 1 ))
                    if [ $(( err_count % 6 )) -eq 1 ]; then
                        echo "=== MONITOR: ERROR — /health returned HTTP ${status#ERROR:} (server up, engine NOT healthy) at ${elapsed}s ==="
                        echo "    This is a failure, not warmup. Recent vLLM error lines:"
                        grep -iE 'error|traceback|exception' "$VLLM_LOG" 2>/dev/null \
                            | grep -viE 'GET /health|Internal Server Error' | tail -5 | sed 's/^/      /' \
                            || echo "      (no error lines in $VLLM_LOG — check full container logs)"
                    fi
                    ;;
                *)
                    err_count=0
                    if [ $(( elapsed % 60 )) -eq 0 ]; then
                        local since=$(( elapsed - phase_start ))
                        echo "=== MONITOR: ${phase} (${since}s in this phase, ${elapsed}s total) ==="
                    fi
                    ;;
            esac
        done

        echo ""
        echo "=== VLLM MEMORY BREAKDOWN (from startup log) ==="

        # Modern vLLM emits a structured profiling line, e.g.:
        #   memory_usage_post_profile=22.43GiB non_torch_memory=0.51GiB
        #   kv_cache_size=54.37GiB gpu_memory_utilization=0.60
        if grep -q "memory_usage_post_profile" "$VLLM_LOG" 2>/dev/null; then
            grep "memory_usage_post_profile" "$VLLM_LOG" | tail -1 \
                | grep -oE '[a-z_]+=[-0-9.]+GiB' \
                | awk -F= '{printf "  %-35s %s\n", $1, $2}'
        else
            echo "  (profiling line not found — vLLM may be an older version)"
        fi

        # Block counts appear in all vLLM versions:
        #   # GPU blocks: 45123, # CPU blocks: 0
        local block_line
        block_line=$(grep "GPU blocks:" "$VLLM_LOG" 2>/dev/null | tail -1)
        if [ -n "$block_line" ]; then
            echo ""
            # Strip the log prefix so only the useful part prints
            echo "  $(echo "$block_line" | sed 's/.*\] //')"

            local cpu_blocks
            cpu_blocks=$(echo "$block_line" | grep -oE 'CPU blocks: [0-9]+' | grep -oE '[0-9]+')
            if [ -n "$cpu_blocks" ] && [ "$cpu_blocks" -gt 0 ]; then
                echo ""
                echo "  *** CPU offload ACTIVE: ${cpu_blocks} CPU blocks allocated."
                echo "  *** On DGX Spark (unified memory) this allocates the same"
                echo "  *** physical DRAM twice. Lower --gpu-memory-utilization or"
                echo "  *** add --cpu-offload-gb 0 to disable."
            fi
        fi

        log_memory_summary "POST-LOAD"

        echo "=== PER-PROCESS GPU ALLOCATION (nvidia-smi) ==="
        nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory \
            --format=csv,noheader,nounits 2>/dev/null \
            | awk -F', ' '{printf "  PID %-8s %-40s %7d MiB\n", $1, $2, $3}' \
            || echo "  (no compute processes found)"

        echo ""
        echo "=== VLLM CACHE METRICS (/metrics) ==="
        local m
        m=$(python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$((API_PORT + 1))/metrics').read().decode())" 2>/dev/null || true)
        if [ -n "$m" ]; then
            # Cache fill % and preemption count — what actually matters at runtime
            echo "$m" \
                | grep -E '^vllm:(gpu_cache_usage_perc|cpu_cache_usage_perc|num_preemptions_total)' \
                | sed 's/{[^}]*}//' \
                | awk '{printf "  %-45s %s\n", $1, $2}'
            local cpu_usage
            cpu_usage=$(echo "$m" | grep '^vllm:cpu_cache_usage_perc' \
                        | sed 's/{[^}]*}//' | awk '{print $2}')
            if [ -n "$cpu_usage" ] && awk "BEGIN{exit !($cpu_usage > 0)}"; then
                echo "  *** cpu_cache_usage_perc > 0: CPU offload is active (wasteful on unified memory)"
            fi
        else
            echo "  Metrics endpoint not responding."
        fi
        echo ""

        # Periodic lightweight snapshots — cache fill % and preemptions are
        # the useful runtime signals; total memory doesn't change after load.
        while true; do
            sleep 300
            echo "=== PERIODIC: $(date '+%Y-%m-%d %H:%M:%S') ==="
            m=$(python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$((API_PORT + 1))/metrics').read().decode())" 2>/dev/null || true)
            if [ -n "$m" ]; then
                echo "$m" \
                    | grep -E '^vllm:(gpu_cache_usage_perc|cpu_cache_usage_perc|num_requests_running|num_preemptions_total)' \
                    | sed 's/{[^}]*}//' \
                    | awk '{printf "  %-45s %s\n", $1, $2}'
            fi
            log_memory_summary "PERIODIC"
        done
    ) &
    MONITOR_PID=$!
}

# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------

echo ""
echo "=== STARTUP: model=${MODEL_VARIANT} | port=${API_PORT} | gpu_mem_util=${GPU_MEMORY_UTILIZATION} ==="
echo ""
log_memory_summary "PRE-LOAD"
check_memory_architecture
check_model_directory

echo "=== CACHE ==="
echo "  Triton:        $(du -sh /app/.triton        2>/dev/null | cut -f1 || echo '0B') at /app/.triton"
echo "  TorchInductor: $(du -sh /app/.cache/torchinductor 2>/dev/null | cut -f1 || echo '0B') at /app/.cache/torchinductor"
echo "  (populated = warm cache, ~2 min warmup; 0B = cold cache, ~15 min warmup)"
echo ""

if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: Model directory not found at ${MODEL_PATH}"
    exit 1
fi

# ---------------------------------------------------------------------------
# Launch vLLM
#
# Not using exec so we can tee vLLM's output to a log file for the monitor
# to parse. The tail -f mirrors it back to stdout so docker logs still works.
# ---------------------------------------------------------------------------

COMMON_ARGS=(
    "${MODEL_PATH}"
    --served-model-name nemo3-nano-omni
    --trust-remote-code
    --host 127.0.0.1
    --port "$((API_PORT + 1))"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --cpu-offload-gb 0
    --enforce-eager
    --media-io-kwargs '{"video":{"num_frames":256,"fps":1}}'
    --video-pruning-rate 0.5
    --enable-auto-tool-choice
    --tool-call-parser qwen3_coder
    --reasoning-parser nemotron_v3
)

# Skip the 6-8 minute profiling pass when NUM_GPU_BLOCKS is set.
# The profiling run exists only to measure how many KV cache blocks fit in memory.
# Measured value from first run: 203,091 blocks (3,249,456 tokens, 46.49 GiB).
# With --max-num-seqs 8 and --max-model-len 131072, the maximum usable blocks at
# any moment is 8 * 131072 / 16 = 65536, so 203091 pre-allocates ~137k wasted blocks.
if [ "${NUM_GPU_BLOCKS}" -gt 0 ]; then
    COMMON_ARGS+=(--num-gpu-blocks-override "${NUM_GPU_BLOCKS}")
    echo "=== STARTUP: phase 1/2 — loading weights (~30s)  |  phase 2/2 — encoder warmup (~2 min) ==="
else
    echo "=== STARTUP: phase 1/2 — loading weights (~30s)  |  phase 2/2 — encoder + KV profiling (~7 min) ==="
    echo "    Tip: set NUM_GPU_BLOCKS=65536 to cut phase 2 from ~7 min to ~2 min"
fi

if [ "${MODEL_VARIANT}" = "NVFP4" ]; then
    VARIANT_ARGS=(
        --max-num-seqs 8
        --kv-cache-dtype fp8
        --moe-backend flashinfer_cutlass
    )
elif [ "${MODEL_VARIANT}" = "FP8" ]; then
    VARIANT_ARGS=(--dtype auto)
elif [ "${MODEL_VARIANT}" = "BF16" ]; then
    VARIANT_ARGS=(--dtype bfloat16)
else
    echo "ERROR: Unknown MODEL_VARIANT '${MODEL_VARIANT}'. Must be NVFP4, FP8, or BF16."
    exit 1
fi

touch "$VLLM_LOG"

start_memory_monitor

USE_HTTPS="${USE_HTTPS:-false}"
if [ "$USE_HTTPS" = "true" ]; then
    if [ ! -f "/certs/cert.pem" ]; then
        echo "ERROR: USE_HTTPS=true but /certs/cert.pem not found. Run ./setup to generate a certificate."
        exit 1
    fi
    _SSL_ARGS="--ssl-certfile /certs/cert.pem --ssl-keyfile /certs/key.pem"
    echo "=== STARTUP: launching web UI proxy on port ${API_PORT} (HTTPS, cert from /certs) ==="
else
    _SSL_ARGS=""
    echo "=== STARTUP: launching web UI proxy on port ${API_PORT} (HTTP) ==="
fi

cd /app && python3 -m uvicorn webui_proxy:app \
    --host 0.0.0.0 \
    --port "${API_PORT}" \
    ${_SSL_ARGS} \
    --log-level info 2>&1 | \
    grep --line-buffered -v '"GET /health HTTP' &
PROXY_PID=$!

echo "=== PHASE 1/2: loading model weights ==="
vllm serve "${COMMON_ARGS[@]}" "${VARIANT_ARGS[@]}" 2>&1 | \
    awk '!seen[$0]++{print; fflush()}' | \
    grep --line-buffered -v "Auto-prefetch is disabled because the filesystem" | \
    tee "$VLLM_LOG" &
PIPELINE_PID=$!

trap 'kill $PIPELINE_PID $MONITOR_PID $PROXY_PID 2>/dev/null; wait $PIPELINE_PID; exit' SIGTERM SIGINT

wait $PIPELINE_PID
EXIT_CODE=$?
kill $MONITOR_PID $PROXY_PID 2>/dev/null
exit $EXIT_CODE
