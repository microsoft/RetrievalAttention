set -ex

MODEL_NAME_OR_PATH=$1
ATTN_TYPE=$2
DATA_NAME=$3
START=$4
NUM_TEST_SAMPLE=$5
OUTPUT_DIR=${MODEL_NAME_OR_PATH}/math_eval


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

export TOKENIZERS_PARALLELISM=false
$NUMA_CMD python -u math_eval.py \
    --model_name_or_path ${MODEL_NAME_OR_PATH} \
    --data_name ${DATA_NAME} \
    --output_dir ${OUTPUT_DIR} \
    --split "test" \
    --prompt_type "orz" \
    --num_test_sample ${NUM_TEST_SAMPLE} \
    --max_tokens_per_call 32768 \
    --seed 2025 \
    --n_sampling 8 \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --start ${START} \
    --end -1 \
    --save_outputs \
    --overwrite \
    --attn_type ${ATTN_TYPE} \
    --do_sample \
    --dtype "bf16" \
    --batch_size 8
