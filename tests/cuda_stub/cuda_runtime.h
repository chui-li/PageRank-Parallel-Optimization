// Minimal fake CUDA runtime, used ONLY by tests/check_cu_syntax.sh to type-check src/gpu/pr_gpu.cu
// with g++ when no nvcc is installed. Nothing here executes on a GPU; calls are no-ops.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
struct dim3 { unsigned x = 1, y = 1, z = 1; };
static dim3 threadIdx, blockIdx, blockDim, gridDim;
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
typedef struct CUevent_st* cudaEvent_t;
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount; size_t totalGlobalMem; };
inline const char* cudaGetErrorString(cudaError_t) { return ""; }
template <class T> cudaError_t cudaMalloc(T**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaSuccess; }
inline float __shfl_down_sync(unsigned, float v, int) { return v; }
inline double __shfl_down_sync(unsigned, double v, int) { return v; }
inline double atomicAdd(double* p, double v) { return *p += v; }
// kernel launches "k<<<cfg>>>(args)" are rewritten by the checker to "PR_CFG(cfg), k(args)"
template <class A, class B> int PR_CFG(A, B) { return 0; }
