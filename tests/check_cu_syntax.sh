#!/usr/bin/env bash
# Type-check src/gpu/pr_gpu.cu without nvcc: <<<grid,block>>> launches are rewritten to ordinary
# calls and a fake CUDA runtime header is used. This catches typos, wrong argument counts and type
# errors in the host code and kernels. It does NOT prove the kernels run correctly on a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v nvcc >/dev/null 2>&1; then
  echo "nvcc found: compiling for real"; nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fopenmp -c src/gpu/pr_gpu.cu -o /dev/null; exit 0
fi
mkdir -p tests/tmp
sed -E 's/([A-Za-z_0-9]+(<[^<>]*>)?)<<<([^>]*)>>>\(/PR_CFG(\3), \1(/' src/gpu/pr_gpu.cu > tests/tmp/pr_gpu_check.cpp
sed -i 's|#include "\.\./|#include "../src/|; s|#include "mapping.hpp"|#include "../src/gpu/mapping.hpp"|' tests/tmp/pr_gpu_check.cpp
g++ -std=c++17 -Wall -Wextra -Wno-unused-value -Wno-unused-parameter -fopenmp -fsyntax-only -Itests/cuda_stub -Isrc tests/tmp/pr_gpu_check.cpp
echo "  PASS pr_gpu.cu type-checks against the fake CUDA header (not compiled by nvcc)"
