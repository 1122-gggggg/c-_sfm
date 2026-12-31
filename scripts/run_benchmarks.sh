#!/usr/bin/env bash
set -euo pipefail

cmake -B build -DCMAKE_BUILD_TYPE=Release -DCUBA_ENABLE_CUDA=ON -DCUBA_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/cuba_benchmark results
