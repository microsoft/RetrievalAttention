# !/bin/bash

if [ $# -ne 6 ]; then
    echo "Usage: $0 <model_name> $1 <task_name> $2 <attn_type> $3 <dtype> $4 <budget_ratio> $5 <estimate_ratio>"
    exit 1
fi

NUM_EXAMPLES=-1
MODEL=${1}
TASK=${2}
ATTN_TYPE=${3}
DTYPE=${4}
BUDGET_RATIO=${5}
ESTIMATE_RATIO=${6}

RESULT_DIR="./results/pred/${MODEL}/${ATTN_TYPE}"
RESULT_DIR_E="./results/pred_e/${MODEL}/${ATTN_TYPE}"

echo "remove previous result file..."
rm -f "${RESULT_DIR}/${TASK}.jsonl"
rm -f "${RESULT_DIR_E}/${TASK}.jsonl"

get_numa_cmd() {
    command -v numactl >/dev/null 2>&1 || return 0
    local gpu_id="${CUDA_VISIBLE_DEVICES:-}"
    gpu_id="${gpu_id%%,*}"
    gpu_id="${gpu_id:-0}"
    local bdf
    bdf=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$gpu_id" 2>/dev/null | head -n1 | tr '[:upper:]' '[:lower:]' | sed 's/^0000\([0-9a-f]\{4\}:\)/\1/' || true)
    local node
    node=$(cat "/sys/bus/pci/devices/${bdf}/numa_node" 2>/dev/null || true)
    if [[ "$node" =~ ^[0-9]+$ ]] && numactl --cpunodebind="$node" true 2>/dev/null; then
        echo "numactl --cpunodebind=${node}"
    fi
}
NUMA_CMD=$(get_numa_cmd)

echo "Start to predict..."
$NUMA_CMD python -u pred.py \
    --task ${TASK} \
    --attn_type ${ATTN_TYPE} \
    --model ${MODEL} \
    --dtype ${DTYPE} \
    --device auto \
    --retrieval_budget ${BUDGET_RATIO} \
    --estimation_budget ${ESTIMATE_RATIO} \
    --num_examples ${NUM_EXAMPLES}
