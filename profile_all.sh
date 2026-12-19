#!/bin/bash

# List of implementations to test
impls=("naive" "variant1" "variant2" "variant3" "variant4")

echo "Starting metric collection..."
echo "========================================"

for impl in "${impls[@]}"; do
    echo ""
    echo "========================================"
    echo "Implementation: $impl"
    echo "========================================"
    ncu --set full -o $impl.ncu-rep \
        ./gpu_conv --impl=$impl --n=16 --h=2048 --w=2048 --k=11 --iters=1

done

echo ""
echo "All metrics collected."


