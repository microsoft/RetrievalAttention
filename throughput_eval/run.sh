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

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "Running different context lengths ..."
    bash run_different_lengths.sh

    echo "Running different models ..."
    bash run_different_models.sh

    echo "Running different tasks ..."
    bash run_different_tasks.sh

    echo "Running end2end test ..."
    bash run_e2e.sh

    echo "Done"
fi