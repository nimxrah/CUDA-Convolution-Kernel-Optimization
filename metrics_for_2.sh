#!/bin/bash

# List of implementations to test
impls=("variant3")

echo "Starting metric collection..."
echo "========================================"

for impl in "${impls[@]}"; do
    echo ""
    echo "========================================"
    echo "Implementation: $impl"
    echo "========================================"

    # -----------------------------------------------------------
    # Memory Bandwidth
    # -----------------------------------------------------------
    echo ""
    echo "[Memory Bandwidth] dram__throughput.avg.pct_of_peak_sustained_elapsed"
    ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed \
        ./gpu_conv --impl=$impl --n=16 --h=2048 --w=2048 --k=11 --iters=1

    # -----------------------------------------------------------
    # L1 Cache Hit Rate
    # -----------------------------------------------------------
    echo ""
    echo "[L1 Cache Hit Rate] l1tex__t_sector_hit_rate.pct"
    ncu --metrics l1tex__t_sector_hit_rate.pct \
        ./gpu_conv --impl=$impl --n=16 --h=2048 --w=2048 --k=11 --iters=1

    # -----------------------------------------------------------
    # Shared-Memory Bank Conflicts
    # -----------------------------------------------------------
    echo ""
    echo "[Bank Conflicts] l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"
    ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum \
        ./gpu_conv --impl=$impl --n=16 --h=2048 --w=2048 --k=11 --iters=1

done

echo ""
echo "All metrics collected."
