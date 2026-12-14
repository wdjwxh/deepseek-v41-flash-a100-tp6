#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image=${1:-deepseek-v41-flash-a100-tp6:local}
model=${DS41F_MODEL_DIR:?set DS41F_MODEL_DIR to the official 1017 snapshot directory}
gpus=${DS41F_GPU_IDS:?set DS41F_GPU_IDS to comma-separated GPU indices}
tp=${DS41F_TP:-6}
name=${DS41F_CONTAINER:-deepseek-v41-flash-a100-tp$tp}
port=${DS41F_PORT:-18968}
cache=${DS41F_CACHE_DIR:-$project/cache}
cpus=${DS41F_CPUS:-40}
argmax=${DS41F_LOCAL_ARGMAX:-1}
layout_args=()
collective_args=()
case "$tp" in
    6)
        profile=${DS41F_CONTROLS_DIR:-$project/config}
        max_seqs=16
        vision=${DS41F_VISION:-0}
        layout_args=(--hf-overrides '{"num_attention_heads":96,"o_groups":12,"site_tp6_virtual_heads":true}')
        collective_args=(--disable-custom-all-reduce)
        ;;
    8)
        profile=${DS41F_CONTROLS_DIR:-$project/config/tp8}
        max_seqs=64
        vision=${DS41F_VISION:-1}
        ;;
    *)
        echo "DS41F_TP must be 6 or 8" >&2
        exit 1
        ;;
esac

api_args=()
case "$vision" in
    0)
        memory_fraction=0.85
        layout_args+=(--language-model-only)
        ;;
    1)
        memory_fraction=0.90
        api_args=(--tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
                  --tool-call-parser deepseek_v41 --enable-auto-tool-choice
                  --mm-encoder-tp-mode data --limit-mm-per-prompt '{"image":67}'
                  --mm-processor-cache-gb 0)
        ;;
    *)
        echo "DS41F_VISION must be 0 or 1" >&2
        exit 1
        ;;
esac

docker=(docker)
if (( EUID != 0 )); then
    docker=(sudo -n docker)
fi

if [[ $model != /* || $cache != /* || $profile != /* ]]; then
    echo "Model, cache and profile directories must be absolute paths" >&2
    exit 1
fi
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "DS41F_PORT must be a TCP port from 1 to 65535" >&2
    exit 1
fi
if [[ ! $name =~ ^[a-zA-Z0-9][a-zA-Z0-9-]*$ || ! $argmax =~ ^[01]$ ]]; then
    echo "Use a container name with letters, digits and hyphens, and set DS41F_LOCAL_ARGMAX to 0 or 1" >&2
    exit 1
fi
index_list="^[0-9]+(,[0-9]+){$((tp-1))}$"
if [[ ! $gpus =~ $index_list ]]; then
    echo "Select $tp comma-separated GPU indices for TP$tp" >&2
    exit 1
fi
if ! nvidia-smi --id="$gpus" --query-gpu=index,compute_cap,memory.total,memory.used --format=csv,noheader,nounits |
    awk -F, -v tp="$tp" '
        NF == 4 && $2+0 == 8.0 && $3+0 >= 79000 && $4+0 <= 64 { seen[$1+0] = 1; rows++ }
        END { exit !(rows == tp && length(seen) == tp) }
    '; then
    echo "Select $tp distinct idle SM80 GPUs with 80 GiB each" >&2
    exit 1
fi
if [[ ! -r "$profile/profile.json" ]]; then
    echo "Missing readable $profile/profile.json" >&2
    exit 1
fi
if (( EUID == 0 )); then
    test -r "$model/model.safetensors.index.json"
else
    sudo -n test -r "$model/model.safetensors.index.json"
fi
"${docker[@]}" image inspect "$image" >/dev/null
if "${docker[@]}" container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists. Use docker start to reuse it." >&2
    exit 1
fi
if [[ -n $(ss -Hltn "sport = :$port") ]]; then
    echo "TCP $port is in use" >&2
    exit 1
fi
available_gib=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
limit_gib=$((available_gib - 128))
if (( limit_gib > 480 )); then limit_gib=480; fi
if (( limit_gib < 320 )); then
    echo "Need at least 448 GiB available RAM for Engram and the host reserve" >&2
    exit 1
fi

spec_argmax=false
if [[ $argmax == 1 ]]; then spec_argmax=true; fi
numa_args=()
if [[ -n ${DS41F_NUMA_NODES:-} ]]; then
    if [[ ! $DS41F_NUMA_NODES =~ $index_list ]]; then
        echo "DS41F_NUMA_NODES must contain one CPU NUMA node per selected GPU" >&2
        exit 1
    fi
    IFS=, read -r -a nodes <<< "$DS41F_NUMA_NODES"
    numa_args=(--numa-bind --numa-bind-nodes "${nodes[@]}")
fi
mkdir -p -- "$cache"

"${docker[@]}" run -d --name "$name" --restart=no \
    --gpus "\"device=$gpus\"" \
    --network=host --shm-size=16g --ulimit memlock=-1 \
    --memory="${limit_gib}g" --memory-swap="${limit_gib}g" --cpus="$cpus" \
    --mount "type=bind,source=$model,target=/models/1017,readonly" \
    --mount "type=bind,source=$cache,target=/site-cache" \
    --mount "type=bind,source=$profile,target=/site-controls,readonly" \
    --env TRITON_CACHE_DIR=/site-cache/triton --env TORCHINDUCTOR_CACHE_DIR=/site-cache/torchinductor \
    --env LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    --env NCCL_CUMEM_ENABLE=0 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env SITE_ENGRAM_CHUNKED_PIN=1 --env SITE_TP6_CONTROLS=/site-controls/profile.json \
    --label "dgx.project=ds41f-sm80-tp$tp" --entrypoint vllm "$image" serve /models/1017 \
    --host 127.0.0.1 --port "$port" --served-model-name deepseek-v4.1-flash \
    --tensor-parallel-size "$tp" --pipeline-parallel-size 1 \
    "${layout_args[@]}" --dtype bfloat16 \
    --engram-config '{"cpu_offload":true,"use_thp":true}' "${collective_args[@]}" \
    --max-model-len 524288 --max-num-seqs "$max_seqs" --max-num-batched-tokens 8192 \
    --long-prefill-token-threshold 2048 --enable-prefix-caching --enable-prompt-tokens-details \
    --gpu-memory-utilization "$memory_fraction" \
    --compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_decode_cudagraph_capture_requests\":$max_seqs}" \
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"use_local_argmax_reduction\":$spec_argmax}" \
    "${numa_args[@]}" "${api_args[@]}"
