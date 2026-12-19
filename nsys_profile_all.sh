#!/bin/bash

# List of implementations to test
impls=("variant4")

echo "Starting nsys metric collection..."
echo "========================================"

for impl in "${impls[@]}"; do
    echo ""
    echo "========================================"
    echo "Implementation: $impl"
    echo "========================================"
    nsys profile   --trace=cuda,osrt,nvtx   --stats=true   -o $impl \
        ./gpu_conv --impl=$impl --n=16 --h=2048 --w=2048 --k=11 --iters=1

done

echo ""
echo "All metrics collected."
