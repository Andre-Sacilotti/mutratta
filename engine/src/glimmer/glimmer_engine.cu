// engine/src/glimmer/glimmer_engine.cu - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU CUDA engine

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "glimmer_ada_attn.cuh"
#include "glimmer_ada_sm89.cuh"
#include "glimmer_ampere_sm86.cuh"
#include "glimmer_attn70.cuh"
#include "glimmer_bitplane_head.cuh"
#include "glimmer_cond_loop.cuh"
#include "glimmer_cpu_ffn.hpp"
#include "glimmer_cpu_selector.hpp"
#include "glimmer_dp4a_pp.cuh"
#include "glimmer_dp4a_t16.cuh"
#include "glimmer_engine.hpp"
#include "glimmer_flash_attn_tc.cuh"
#include "glimmer_fp4_tc.cuh"
#include "glimmer_host_pool.hpp"
#include "glimmer_iq_repack.cuh"
#include "glimmer_kernels.cuh"
#include "glimmer_kv_pool.hpp"
#include "glimmer_mxfp8_prefill.cuh"
#include "glimmer_nvfp4_prefill.cuh"
#include "glimmer_sm120_wave2.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_prefill70.cuh"
#include "glimmer_protocol.hpp"
#include "glimmer_runtime_flags.hpp"
#include "glimmer_slot_cache.hpp"
#include "glimmer_suffix.hpp"
#include "glimmer_tc16.cuh"
#include "glimmer_tiled_sm86.cuh"
#include "glimmer_tiles70.hpp"
#include "glimmer_v70.hpp"
#include "glimmer_vision.hpp"
#include "nc_image_ids.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ---- Dynamic CUDA Driver VMM loader (zero static CUDA::cuda_driver link dependency) ----

struct VmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const VmmApi& get() {
        static VmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

struct VmmBuffer {
    int dev = 0;
    CUdeviceptr base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        if (cudaSetDevice(dev) != cudaSuccess) return false;
        (void)cudaFree(nullptr); // Ensure CUDA primary context is active before driver calls.
        const auto& api = VmmApi::get();
        if (!api.ok) return false;
        int vmm_supported = 0;
        if (api.dev_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                         static_cast<CUdevice>(dev)) != CUDA_SUCCESS ||
            !vmm_supported) {
            return false;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        if (api.get_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        reserved_bytes = ((max_bytes + gran - 1) / gran) * gran;
        if (api.reserve(&base, reserved_bytes, 0, 0, 0) != CUDA_SUCCESS) {
            base = 0;
            reserved_bytes = 0;
            return false;
        }
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base || gran == 0) return false;
        const auto& api = VmmApi::get();
        if (!api.ok) return false;
        const size_t target = ((needed_bytes + gran - 1) / gran) * gran;
        if (target > reserved_bytes) return false;
        if (target <= mapped_bytes) return true;
        if (cudaSetDevice(dev) != cudaSuccess) return false;

        // Allocate and map physical backing in `gran`-sized (2 MiB) chunks so Windows WDDM
        // VidMm does not stall or fragment trying to satisfy a single multi-tens-of-MiB block.
        const size_t old_chunks = mapped_bytes / gran;
        const size_t new_chunks = target / gran;
        handles.reserve(new_chunks);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;

        auto rollback = [&](size_t mapped_end) {
            for (size_t c = mapped_end; c > old_chunks; --c) {
                const size_t idx = c - 1;
                (void)api.unmap(base + idx * gran, gran);
                (void)api.release(handles[idx]);
                handles.pop_back();
            }
        };

        for (size_t c = old_chunks; c < new_chunks; ++c) {
            CUmemGenericAllocationHandle h{};
            if (api.create(&h, gran, &prop, 0) != CUDA_SUCCESS) {
                rollback(c);
                return false;
            }
            if (api.map(base + c * gran, gran, 0, h, 0) != CUDA_SUCCESS) {
                (void)api.release(h);
                rollback(c);
                return false;
            }
            handles.push_back(h);
        }

        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = dev;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.access(base + mapped_bytes, target - mapped_bytes, &desc, 1) != CUDA_SUCCESS) {
            rollback(new_chunks);
            return false;
        }
        mapped_bytes = target;
        return true;
    }

    void release() {
        if (!base) return;
        (void)cudaSetDevice(dev);
        const auto& api = VmmApi::get();
        if (api.ok) {
            for (size_t i = 0; i < handles.size(); ++i) {
                const CUresult ru = api.unmap(base + i * gran, gran);
                if (ru != CUDA_SUCCESS) {
                    std::fprintf(stderr, "[glimmer] cuMemUnmap failed: %d\n", static_cast<int>(ru));
                }
                const CUresult rr = api.release(handles[i]);
                if (rr != CUDA_SUCCESS) {
                    std::fprintf(stderr, "[glimmer] cuMemRelease failed: %d\n", static_cast<int>(rr));
                }
            }
            const CUresult rf = api.free_va(base, reserved_bytes);
            if (rf != CUDA_SUCCESS) {
                std::fprintf(stderr, "[glimmer] cuMemAddressFree failed: %d\n", static_cast<int>(rf));
            }
        }
        handles.clear();
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
    }
};

// ---- Tensor-parallel allreduce helpers (optional FP16 wire format with F16C CPU reduction) ----
__global__ void k_tp_ar_f32_to_half(const float* __restrict__ src, __half* __restrict__ dst, int n2) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n2) {
        const float2 v = reinterpret_cast<const float2*>(src)[i];
        reinterpret_cast<__half2*>(dst)[i] = __floats2half2_rn(v.x, v.y);
    }
}
__global__ void k_tp_ar_half_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n2) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n2) {
        const __half2 h = reinterpret_cast<const __half2*>(src)[i];
        reinterpret_cast<float2*>(dst)[i] = make_float2(__low2float(h), __high2float(h));
    }
}
// GPU-only TP2 allreduce over mapped pinned host memory: each GPU writes its half local partial
// into its own host-mapped slot and reads the peer partial from the peer slot.  Blocks are paired
// by blockIdx and synchronize through host-mapped per-block flags (no host API sync, no CPU sum).
// Vectorized 16B path (8 halfs/thread/iter) with system-release/acquire flags.
__device__ __forceinline__ void tp_ar_st_release_sys(unsigned int* p, unsigned int v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned int tp_ar_ld_acquire_sys(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__global__ void k_tp_ar_gpu_f16(const float* __restrict__ in, float* __restrict__ out,
                                __half* __restrict__ local_half,
                                __half* __restrict__ my_host_half,
                                const __half* __restrict__ peer_host_half,
                                unsigned int* __restrict__ my_flags,
                                const unsigned int* __restrict__ peer_flags,
                                unsigned int gen, int n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int nth = static_cast<int>(blockDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int n8 = n >> 3;
    for (int i = bid * nth + tid; i < n8; i += nb * nth) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(in) + 2 * i);
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(in) + 2 * i + 1);
        const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
        const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
        const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
        const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        u.z = *reinterpret_cast<const uint32_t*>(&h2);
        u.w = *reinterpret_cast<const uint32_t*>(&h3);
        reinterpret_cast<uint4*>(local_half)[i] = u;
        reinterpret_cast<uint4*>(my_host_half)[i] = u;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        tp_ar_st_release_sys(my_flags + bid, gen);
        while (tp_ar_ld_acquire_sys(peer_flags + bid) < gen) {}
    }
    __syncthreads();
    const uint4* peer4 = reinterpret_cast<const uint4*>(peer_host_half);
    for (int i = bid * nth + tid; i < n8; i += nb * nth) {
        const uint4 a = reinterpret_cast<const uint4*>(local_half)[i];
        const uint4 b = __ldcg(peer4 + i);
        const __half2 o0 = __hadd2(*reinterpret_cast<const __half2*>(&a.x), *reinterpret_cast<const __half2*>(&b.x));
        const __half2 o1 = __hadd2(*reinterpret_cast<const __half2*>(&a.y), *reinterpret_cast<const __half2*>(&b.y));
        const __half2 o2 = __hadd2(*reinterpret_cast<const __half2*>(&a.z), *reinterpret_cast<const __half2*>(&b.z));
        const __half2 o3 = __hadd2(*reinterpret_cast<const __half2*>(&a.w), *reinterpret_cast<const __half2*>(&b.w));
        const float2 f0 = __half22float2(o0), f1 = __half22float2(o1);
        const float2 f2 = __half22float2(o2), f3 = __half22float2(o3);
        float4* o = reinterpret_cast<float4*>(out);
        o[2 * i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        o[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
#else
    (void)in; (void)out; (void)local_half; (void)my_host_half; (void)peer_host_half;
    (void)my_flags; (void)peer_flags; (void)gen; (void)n;
#endif
}
// Strided-row variant: input is packed [rows, row_len] contiguous; output is written at
// row*out_stride + out_col + col. Used to pipeline TP2 allreduce by output-column halves.
__global__ void k_tp_ar_gpu_f16_range(const float* __restrict__ in, float* __restrict__ out,
                                      __half* __restrict__ local_half,
                                      __half* __restrict__ my_host_half,
                                      const __half* __restrict__ peer_host_half,
                                      unsigned int* __restrict__ my_flags,
                                      const unsigned int* __restrict__ peer_flags,
                                      unsigned int gen, int rows, int row_len,
                                      int out_stride, int out_col) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int nth = static_cast<int>(blockDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int n8r = row_len >> 3;
    const int total8 = rows * n8r;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    uint4* loc4 = reinterpret_cast<uint4*>(local_half);
    uint4* my4 = reinterpret_cast<uint4*>(my_host_half);
    for (int i = bid * nth + tid; i < total8; i += nb * nth) {
        const float4 v0 = __ldg(in4 + 2 * i);
        const float4 v1 = __ldg(in4 + 2 * i + 1);
        const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
        const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
        const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
        const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        u.z = *reinterpret_cast<const uint32_t*>(&h2);
        u.w = *reinterpret_cast<const uint32_t*>(&h3);
        loc4[i] = u;
        my4[i] = u;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        tp_ar_st_release_sys(my_flags + bid, gen);
        while (tp_ar_ld_acquire_sys(peer_flags + bid) < gen) {}
    }
    __syncthreads();
    const uint4* peer4 = reinterpret_cast<const uint4*>(peer_host_half);
    float4* out4 = reinterpret_cast<float4*>(out);
    const int out_row4 = (out_stride + out_col) >> 2; // not used; kept per-row below
    (void)out_row4;
    for (int i = bid * nth + tid; i < total8; i += nb * nth) {
        const int row = i / n8r;
        const int c8 = i - row * n8r;
        const uint4 a = loc4[i];
        const uint4 b = __ldcg(peer4 + i);
        const __half2 o0 = __hadd2(*reinterpret_cast<const __half2*>(&a.x), *reinterpret_cast<const __half2*>(&b.x));
        const __half2 o1 = __hadd2(*reinterpret_cast<const __half2*>(&a.y), *reinterpret_cast<const __half2*>(&b.y));
        const __half2 o2 = __hadd2(*reinterpret_cast<const __half2*>(&a.z), *reinterpret_cast<const __half2*>(&b.z));
        const __half2 o3 = __hadd2(*reinterpret_cast<const __half2*>(&a.w), *reinterpret_cast<const __half2*>(&b.w));
        const float2 f0 = __half22float2(o0), f1 = __half22float2(o1);
        const float2 f2 = __half22float2(o2), f3 = __half22float2(o3);
        const size_t dst4 = (static_cast<size_t>(row) * static_cast<size_t>(out_stride) +
                             static_cast<size_t>(out_col)) / 4u + static_cast<size_t>(c8) * 2u;
        out4[dst4] = make_float4(f0.x, f0.y, f1.x, f1.y);
        out4[dst4 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
#else
    (void)in; (void)out; (void)local_half; (void)my_host_half; (void)peer_host_half;
    (void)my_flags; (void)peer_flags; (void)gen; (void)rows; (void)row_len;
    (void)out_stride; (void)out_col;
#endif
}

// Copy a contiguous range of tiled weight chunks [tile][chunk_off .. chunk_off+dst_chunks)
// into a compact tiled buffer with stride dst_chunks chunks per tile.
__global__ void k_copy_tiled_chunk_slice(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                         int n_tiles, int src_chunks, int chunk_off, int dst_chunks,
                                         int chunk_bytes) {
    const size_t total = static_cast<size_t>(n_tiles) * static_cast<size_t>(dst_chunks);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
         idx < total; idx += stride) {
        const int tile = static_cast<int>(idx / static_cast<size_t>(dst_chunks));
        const int c = static_cast<int>(idx % static_cast<size_t>(dst_chunks));
        const uint8_t* sp = src + (static_cast<size_t>(tile) * static_cast<size_t>(src_chunks) +
                                   static_cast<size_t>(chunk_off) + static_cast<size_t>(c)) *
                                  static_cast<size_t>(chunk_bytes);
        uint8_t* dp = dst + idx * static_cast<size_t>(chunk_bytes);
        for (int off = 0; off < chunk_bytes; off += 16) {
            *reinterpret_cast<uint4*>(dp + off) = *reinterpret_cast<const uint4*>(sp + off);
        }
    }
}

// FP32 GPU-only TP2 allreduce over the same mapped-host ring (fully lossless float sum).
__global__ void k_tp_ar_gpu_f32(const float* __restrict__ in, float* __restrict__ out,
                                float* __restrict__ my_host,
                                const float* __restrict__ peer_host,
                                unsigned int* __restrict__ my_flags,
                                const unsigned int* __restrict__ peer_flags,
                                unsigned int gen, int n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int nth = static_cast<int>(blockDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int n4 = n >> 2;
    float4* const my4 = reinterpret_cast<float4*>(my_host);
    const float4* const in4 = reinterpret_cast<const float4*>(in);
    for (int i = bid * nth + tid; i < n4; i += nb * nth) {
        my4[i] = in4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        tp_ar_st_release_sys(my_flags + bid, gen);
        while (tp_ar_ld_acquire_sys(peer_flags + bid) < gen) {}
    }
    __syncthreads();
    const float4* const peer4 = reinterpret_cast<const float4*>(peer_host);
    float4* const out4 = reinterpret_cast<float4*>(out);
    for (int i = bid * nth + tid; i < n4; i += nb * nth) {
        const float4 a = in4[i];
        const float4 b = __ldcg(peer4 + i);
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
#else
    (void)in; (void)out; (void)my_host; (void)peer_host; (void)my_flags; (void)peer_flags; (void)gen; (void)n;
#endif
}

// Strided-row FP32 allreduce variant for draft TP2 down-projection pipelining.
__global__ void k_tp_ar_gpu_f32_range(const float* __restrict__ in, float* __restrict__ out,
                                      float* __restrict__ my_host,
                                      const float* __restrict__ peer_host,
                                      unsigned int* __restrict__ my_flags,
                                      const unsigned int* __restrict__ peer_flags,
                                      unsigned int gen, int rows, int row_len,
                                      int out_stride, int out_col) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int nth = static_cast<int>(blockDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int n4r = row_len >> 2;
    const int total4 = rows * n4r;
    float4* const my4 = reinterpret_cast<float4*>(my_host);
    const float4* const in4 = reinterpret_cast<const float4*>(in);
    for (int i = bid * nth + tid; i < total4; i += nb * nth) {
        my4[i] = in4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        tp_ar_st_release_sys(my_flags + bid, gen);
        while (tp_ar_ld_acquire_sys(peer_flags + bid) < gen) {}
    }
    __syncthreads();
    const float4* const peer4 = reinterpret_cast<const float4*>(peer_host);
    float4* const out4 = reinterpret_cast<float4*>(out);
    for (int i = bid * nth + tid; i < total4; i += nb * nth) {
        const int row = i / n4r;
        const int c4 = i - row * n4r;
        const float4 a = in4[i];
        const float4 b = __ldcg(peer4 + i);
        const size_t dst4 = (static_cast<size_t>(row) * static_cast<size_t>(out_stride) +
                             static_cast<size_t>(out_col)) / 4u + static_cast<size_t>(c4);
        out4[dst4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
#else
    (void)in; (void)out; (void)my_host; (void)peer_host; (void)my_flags; (void)peer_flags;
    (void)gen; (void)rows; (void)row_len; (void)out_stride; (void)out_col;
#endif
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,f16c")))
static void tp_ar_sum_half_avx2(uint16_t* a, const uint16_t* b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i ha = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256 fa = _mm256_cvtph_ps(ha);
        const __m256 fb = _mm256_cvtph_ps(hb);
        const __m128i hs = _mm256_cvtps_ph(_mm256_add_ps(fa, fb), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(a + i), hs);
    }
    for (; i < n; ++i) {
        const float v = __half2float(*reinterpret_cast<const __half*>(&a[i])) +
                        __half2float(*reinterpret_cast<const __half*>(&b[i]));
        const __half h = __float2half_rn(v);
        std::memcpy(&a[i], &h, sizeof(uint16_t));
    }
}
#endif
static void tp_ar_sum_half_cpu(uint16_t* a, const uint16_t* b, size_t n) {
#if defined(__x86_64__) || defined(__i386__)
    static const bool use_avx2 = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    if (use_avx2) {
        tp_ar_sum_half_avx2(a, b, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const float v = __half2float(*reinterpret_cast<const __half*>(&a[i])) +
                        __half2float(*reinterpret_cast<const __half*>(&b[i]));
        const __half h = __float2half_rn(v);
        std::memcpy(&a[i], &h, sizeof(uint16_t));
    }
}

// ---- Small RAII CUDA Helpers ----

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count_ = 0;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable) {
        reset();
        if (count == 0) return;
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
        count_ = count;
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr; }
    size_t count() const { return count_; }
    explicit operator bool() const { return ptr != nullptr; }
};

// Zero-copy host-mapped memory buffer for spilled global NoPE KV layers (0 bytes VRAM).
// Respects safe OS/cgroup pin ceilings: uses cudaHostAllocMapped within pin_remaining,
// and cleanly falls back to page-aligned pageable RAM + cudaHostRegisterMapped beyond the ceiling.
struct HostMappedBuf {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t bytes = 0;
    bool is_pinned = false;
    bool is_registered = false;
    std::vector<uint8_t> pageable_backing;

    HostMappedBuf() = default;
    ~HostMappedBuf() { reset(); }
    HostMappedBuf(const HostMappedBuf&) = delete;
    HostMappedBuf& operator=(const HostMappedBuf&) = delete;

    bool alloc(int dev, size_t nbytes, size_t& pin_remaining) {
        reset();
        if (nbytes == 0) return true;
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        if (pin_remaining >= nbytes) {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && hp) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp) {
                    host_ptr = hp;
                    dev_ptr = dp;
                    bytes = nbytes;
                    is_pinned = true;
                    pin_remaining -= nbytes;
                    return true;
                }
                (void)cudaGetLastError();
                cudaFreeHost(hp);
            } else {
                (void)cudaGetLastError();
            }
        }
        // Safe pageable RAM fallback + zero-copy mapping (respects Windows WDDM pin ceiling & Linux cgroup).
        pageable_backing.resize(nbytes + 4096u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(pageable_backing.data());
        const uintptr_t aligned = (raw + 4095u) & ~uintptr_t{4095u};
        void* hp = reinterpret_cast<void*>(aligned);
        if (cudaHostRegister(hp, nbytes, cudaHostRegisterMapped) == cudaSuccess) {
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp) {
                host_ptr = hp;
                dev_ptr = dp;
                bytes = nbytes;
                is_registered = true;
                return true;
            }
            (void)cudaGetLastError();
            (void)cudaHostUnregister(hp);
        } else {
            (void)cudaGetLastError();
        }
        pageable_backing.clear();
        return false;
    }

    void reset() {
        if (is_pinned && host_ptr) {
            cudaFreeHost(host_ptr);
        } else if (is_registered && host_ptr) {
            cudaHostUnregister(host_ptr);
        }
        host_ptr = nullptr;
        dev_ptr = nullptr;
        bytes = 0;
        is_pinned = false;
        is_registered = false;
        pageable_backing.clear();
    }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

struct PhaseProfState {
    bool inited = false;
    bool enabled = false;
    static constexpr int kMaxEvents = 8192;
    cudaEvent_t ev[kMaxEvents] = {};
    int cur = 0;
    struct Span { int a, b, cat; };
    std::vector<Span> spans;
    double ms[32] = {};
    long long cnt[32] = {};
    void ensure() {
        if (inited) return;
        inited = true;
        const char* e = std::getenv("GLIMMER_PHASE_PROF");
        enabled = e != nullptr && std::atoi(e) != 0;
        if (!enabled) return;
        cudaSetDevice(0);
        for (int i = 0; i < kMaxEvents; ++i) cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
        spans.reserve(2048);
    }
    int begin(int cat, cudaStream_t s) {
        ensure();
        if (!enabled) return -1;
        if (cur + 2 > kMaxEvents || spans.size() >= 4000) return -1;
        int a = cur++, b = cur++;
        cudaEventRecord(ev[a], s);
        spans.push_back(Span{a, b, cat});
        return static_cast<int>(spans.size()) - 1;
    }
    void end(int idx, cudaStream_t s) {
        if (idx < 0) return;
        cudaEventRecord(ev[spans[static_cast<size_t>(idx)].b], s);
    }
    void flush() {
        if (!enabled || spans.empty()) return;
        cudaSetDevice(0);
        cudaDeviceSynchronize();
        for (const auto& sp : spans) {
            float m = 0.0f;
            cudaEventElapsedTime(&m, ev[sp.a], ev[sp.b]);
            ms[sp.cat] += static_cast<double>(m);
            cnt[sp.cat] += 1;
        }
        spans.clear();
        cur = 0;
    }
    void dump(double steps) {
        if (!enabled) return;
        static const char* kNames[16] = {
            "T_proj_qkv", "T_attn", "T_wo", "T_wait_ar1", "T_phase2_ffn",
            "T_wait_ar2", "T_norm2", "T_logits", "T_other8", "T_other9",
            "T_other10", "T_other11", "T_other12", "T_other13", "T_other14", "T_other15"};
        std::fprintf(stderr, "[phase-prof] per-step GPU0 stream spans (ms):\n");
        double sum = 0.0;
        for (int i = 0; i < 16; ++i) {
            if (cnt[i] == 0) continue;
            const double m = ms[i] / steps;
            sum += m;
            std::fprintf(stderr, "[phase-prof]   %-12s %.3f ms  (spans/step %.1f)\n", kNames[i], m,
                         static_cast<double>(cnt[i]) / steps);
        }
        static const char* kDNames[10] = {
            "D_init", "D_conv_q8", "D_qkv", "D_attn", "D_wo",
            "D_conv2", "D_gu_dn", "D_ar_post", "D_head", "D_extra"};
        for (int i = 16; i < 26; ++i) {
            if (cnt[i] == 0) continue;
            const double m = ms[i] / steps;
            sum += m;
            std::fprintf(stderr, "[phase-prof]   %-12s %.3f ms  (spans/step %.1f)\n", kDNames[i - 16], m,
                         static_cast<double>(cnt[i]) / steps);
        }
        std::fprintf(stderr, "[phase-prof]   sum %.3f ms/step\n", sum);
    }
};

static PhaseProfState g_phase_prof;

// ---- Cleanroom Type & KV Format Converters ----

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline cudaDataType_t qtype_to_cuda_dtype(int qt) {
    if (qt == 0) return CUDA_R_32F;
    if (qt == 1) return CUDA_R_16F;
    if (qt == 30) return CUDA_R_16BF;
    throw std::runtime_error("Unsupported float matrix qtype for cuBLAS: " + std::to_string(qt));
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline kernels::KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return kernels::KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return kernels::KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return kernels::KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return kernels::KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return kernels::KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return kernels::KvCacheFmt::NvFp4;
        default:            return kernels::KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(__half);
    }
}

inline int width_to_graph_idx(int W) noexcept {
    switch (W) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

inline int batch_bucket_idx(int B_pad) noexcept {
    switch (B_pad) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

// ---- Small Device Utility Kernels ----

__global__ void k_scale_f32(float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void k_scale_f32_dev(float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
}

__global__ void __launch_bounds__(256) k_fp8_amax_reduce(
    const float* __restrict__ x, int64_t n, uint32_t* __restrict__ d_amax_u32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            // IEEE-754 non-negative floats are strictly monotonic under uint32 atomicMax.
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

__global__ void __launch_bounds__(256) k_f32_to_fp8_scaled(
    const float* __restrict__ in, __nv_fp8_e4m3* __restrict__ out, int64_t n,
    const uint32_t* __restrict__ d_amax_u32, float* __restrict__ d_act_scale) {
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = fmaxf(amax * (1.0f / 440.0f), 1e-6f);
    const float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_act_scale = scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        out[i] = __nv_fp8_e4m3(in[i] * inv_scale);
    }
}

__global__ void k_interleave_kv_rows(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kv_out, int T, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || c >= kv_dim) return;
    const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
    const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
    kv_out[dst_row + c] = k[src_off];
    kv_out[dst_row + kv_dim + c] = v[src_off];
}

// Bytes per 256-element superblock for token_embd qtypes gathered by k_gather_embed_superblock_f32; 0 = not a superblock type.
__host__ __device__ __forceinline__ constexpr size_t embed_superblock_bytes(int qtype) noexcept {
    return qtype == 10 ? 84u    // Q2_K
         : qtype == 12 ? 144u   // Q4_K
         : qtype == 14 ? 210u   // Q6_K
         : qtype == 18 ? 98u    // IQ3_XXS
                       : 0u;
}

// True when token_embd rows of this qtype / width can be gathered zero-copy on the GPU.
inline bool embed_qtype_gpu_supported(int qtype, int n_embd) noexcept {
    if (embed_superblock_bytes(qtype) != 0u) return n_embd >= 256 && (n_embd & 255) == 0;
    if (qtype == 8) return n_embd >= 32 && (n_embd & 31) == 0;
    return qtype == 0 || qtype == 1 || qtype == 30;
}

// Cleanroom zero-copy GPU embedding gather for Q2_K (10), Q4_K (12), Q6_K (14) and IQ3_XXS (18) token_embd tables
// (0 extra VRAM, 0 spills).
// Grid: (T), Block: (512). Supports optional unit RMSNorm matching launch_gather_embed_f32.
__global__ void __launch_bounds__(512) k_gather_embed_superblock_f32(
    const uint8_t* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size,
    bool rms_norm,
    float rms_eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t tok = d_tok_ids[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int n_sb = n_embd >> 8;
    const size_t sb_bytes = embed_superblock_bytes(emb_qtype);
    const uint8_t* row = emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_sb) * sb_bytes;
    float* dst = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(n_embd);

    // Double accumulation + exact 1/sqrt match dequant_embeddings_to_f32, so GPU rows equal the host path.
    double sq_sum = 0.0;
    for (int col = tid; col < n_embd; col += 512) {
        const int sb = col >> 8;
        const int el = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(sb) * sb_bytes;
        float v = 0.0f;
        if (emb_qtype == 12) {
            const uint16_t d_u16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const uint16_t m_u16 = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const float dmin = __half2float(__ushort_as_half(m_u16));
            const int b = el >> 5; // 0..7
            const int j = b >> 1;  // 0..3
            const int hi = b & 1;
            const int l = el & 31;
            int sc = 0, mn = 0;
            if (b < 4) {
                sc = blk[4 + b] & 63;
                mn = blk[4 + b + 4] & 63;
            } else {
                sc = (blk[4 + b + 4] & 0xF) | ((blk[4 + b - 4] >> 6) << 4);
                mn = (blk[4 + b + 4] >> 4) | ((blk[4 + b] >> 6) << 4);
            }
            const uint8_t qb = blk[16 + 32 * j + l];
            const int q = hi ? (qb >> 4) : (qb & 0xF);
            v = fmaf(d * static_cast<float>(sc), static_cast<float>(q), -dmin * static_cast<float>(mn));
        } else if (emb_qtype == 10) { // Q2_K: 16 B 4-bit scale/min pairs, 64 B 2-bit quants, fp16 d, fp16 dmin
            const uint16_t d_u16 = static_cast<uint16_t>(blk[80]) | (static_cast<uint16_t>(blk[81]) << 8);
            const uint16_t m_u16 = static_cast<uint16_t>(blk[82]) | (static_cast<uint16_t>(blk[83]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const float dmin = __half2float(__ushort_as_half(m_u16));
            const uint8_t sm = blk[el >> 4];
            const uint8_t qb = blk[16 + 32 * (el >> 7) + (el & 31)];
            const int q = (qb >> (2 * ((el >> 5) & 3))) & 3;
            // Separately rounded (no FMA contraction) so rows match the host dequantizer exactly.
            v = __fsub_rn(__fmul_rn(d * static_cast<float>(sm & 0xF), static_cast<float>(q)),
                          __fmul_rn(dmin, static_cast<float>(sm >> 4)));
        } else if (emb_qtype == 18) { // IQ3_XXS: fp16 d, 64 B grid indices, 8 x u32 (4-bit scale + 4 x 7-bit signs)
            const uint16_t d_u16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const uint8_t* ss = blk + 66 + 4 * (el >> 5); // only 2-byte aligned
            const uint32_t aux = static_cast<uint32_t>(ss[0]) | (static_cast<uint32_t>(ss[1]) << 8) |
                                 (static_cast<uint32_t>(ss[2]) << 16) | (static_cast<uint32_t>(ss[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t grid = strata::nemochonk::iq::c_iq3xxs_grid[blk[2 + (el >> 2)]];
            const uint8_t sgn = strata::nemochonk::iq::c_ksigns_iq2xs[(aux >> (7 * ((el >> 3) & 3))) & 127u];
            const float mag = db * static_cast<float>((grid >> (8 * (el & 3))) & 0xFFu);
            v = ((sgn >> (el & 7)) & 1) ? -mag : mag;
        } else {
            const uint16_t d_u16 = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const int n = el >> 7;
            const int rem = el & 127;
            const int q_id = rem >> 5;
            const int l = rem & 31;
            const uint8_t ql = blk[64 * n + ((q_id & 1) ? 32 : 0) + l];
            const int q4 = (q_id >= 2) ? (ql >> 4) : (ql & 0xF);
            const uint8_t qh = blk[128 + 32 * n + l];
            const int q2 = (qh >> (2 * q_id)) & 3;
            const int sc = static_cast<int8_t>(blk[192 + 8 * n + 2 * q_id + (l >> 4)]);
            v = d * static_cast<float>(sc) * static_cast<float>((q4 | (q2 << 4)) - 32);
        }
        dst[col] = v;
        if (rms_norm) sq_sum += static_cast<double>(v) * static_cast<double>(v);
    }

    if (!rms_norm) return;
    __shared__ double s_warp[16];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
    if (lane == 0) s_warp[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 16) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(static_cast<float>(s_warp[0] / n_embd) + rms_eps);
    for (int col = tid; col < n_embd; col += 512) {
        dst[col] *= inv;
    }
}

inline void launch_gather_embed_any_f32(
    const void* emb_table, int emb_qtype, const int32_t* d_tok_ids, float* out_f32,
    int T, int n_embd, int vocab_size, cudaStream_t stream,
    bool rms_norm = false, float rms_eps = 1e-5f) {
    if (embed_superblock_bytes(emb_qtype) != 0u) {
        if (T <= 0 || n_embd <= 0 || (n_embd & 255) != 0) return;
        k_gather_embed_superblock_f32<<<static_cast<unsigned>(T), 512, 0, stream>>>(
            static_cast<const uint8_t*>(emb_table), emb_qtype, d_tok_ids, out_f32,
            n_embd, vocab_size, rms_norm, rms_eps);
        return;
    }
    if (T == 1 && !rms_norm) {
        kernels::launch_gather_embed_one_f32(emb_table, emb_qtype, d_tok_ids, out_f32, n_embd, vocab_size, stream);
    } else {
        kernels::launch_gather_embed_f32(emb_table, emb_qtype, d_tok_ids, out_f32, T, n_embd, vocab_size, stream, rms_norm, rms_eps);
    }
}

// ---- Per-Device RAII cuBLASLt FP8 Strided GEMM Cache ----

struct Fp8LtPlanCache {
    struct CachedPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lW = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    struct Key {
        int T = 0;
        int tile_n = 0;
        int K = 0;
        int ldc = 0;
        bool operator==(const Key& o) const noexcept {
            return T == o.T && tile_n == o.tile_n && K == o.K && ldc == o.ldc;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            size_t h = static_cast<size_t>(k.T) * 2654435761u;
            h ^= (static_cast<size_t>(k.tile_n) << 16) ^ static_cast<size_t>(k.K);
            h ^= (static_cast<size_t>(k.ldc) << 32);
            return h;
        }
    };

    std::unordered_map<Key, CachedPlan, KeyHash> plans;

    void clear() {
        for (auto& kv : plans) {
            if (kv.second.lY) cublasLtMatrixLayoutDestroy(kv.second.lY);
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lW) cublasLtMatrixLayoutDestroy(kv.second.lW);
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
    }

    ~Fp8LtPlanCache() { clear(); }

    bool run(cublasLtHandle_t lt, void* ws_buf, size_t ws_bytes,
             const __nv_fp8_e4m3* W_fp8, const __nv_fp8_e4m3* A_fp8,
             float* Y_f32, int T, int tile_n, int K, int ldc,
             float alpha, cudaStream_t s) {
        if (!lt || !W_fp8 || !A_fp8 || !Y_f32 || T <= 0 || tile_n <= 0 || K <= 0 || ldc < tile_n) {
            return false;
        }
        const Key key{T, tile_n, K, ldc};
        auto it = plans.find(key);
        if (it == plans.end()) {
            CachedPlan plan;
            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;
            if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                if (cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_8F_E4M3, K, tile_n, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, T, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lY, CUDA_R_32F, tile_n, T, ldc) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                        cublasLtMatmulHeuristicResult_t heur{};
                        int returned = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(
                                lt, plan.desc, plan.lW, plan.lA, plan.lY, plan.lY,
                                pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
                            returned > 0) {
                            plan.algo = heur.algo;
                            plan.ok = true;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
            }
            it = plans.emplace(key, plan).first;
        }
        const CachedPlan& plan = it->second;
        if (!plan.ok) return false;
        const float beta = 0.0f;
        return cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                              Y_f32, plan.lY, Y_f32, plan.lY, &plan.algo, ws_buf, ws_bytes, s) ==
               CUBLAS_STATUS_SUCCESS;
    }
};


// ---- Ampere sm_86 High-Throughput Prefill Helpers (Scaled FP16-16F 142T & Per-Row/Per-Tok INT8 IMMA 284T) ----
__global__ void k_f32_to_f16_rowscale(const float* __restrict__ x, __half* __restrict__ y,
                                      float* __restrict__ row_scale, int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(K);
    __half* yr = y + static_cast<size_t>(t) * static_cast<size_t>(K);
    float amax = 0.0f;
    if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const float sc = (m > 1e-12f) ? (m * (1.0f / 16.0f)) : 1.0f;
        row_scale[t] = sc;
        sm[0] = (m > 1e-12f) ? (16.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0 && (reinterpret_cast<uintptr_t>(yr) & 7u) == 0) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        auto* yr2 = reinterpret_cast<__half2*>(yr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            yr2[2 * i]     = __floats2half2_rn(v.x * inv, v.y * inv);
            yr2[2 * i + 1] = __floats2half2_rn(v.z * inv, v.w * inv);
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv);
    }
}

__global__ void k_f16_to_f32_rowscale(const __half* __restrict__ y16, float* __restrict__ y32,
                                      const float* __restrict__ s_x, float extra_s,
                                      int tile_n, int T, int N, int row0) {
    const int total = T * tile_n;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / tile_n;
    const int r = idx - t * tile_n;
    y32[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r)] =
        __half2float(y16[idx]) * (s_x[t] * extra_s);
}

// #11340: Scatter-SwiGLU & scatter-cols for GPU-streamed host FFN during prefill (T >= 16).
__global__ void k_swiglu_scatter_cols(const float* __restrict__ g, const float* __restrict__ u,
                                      float* __restrict__ dst, int T, int cur_r, int total_r, int r0) {
    const int total = T * cur_r;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / cur_r;
    const int j = idx - t * cur_r;
    const float gv = g[idx];
    const float sig = 1.0f / (1.0f + __expf(-gv));
    dst[static_cast<size_t>(t) * static_cast<size_t>(total_r) + static_cast<size_t>(r0 + j)] = (gv * sig) * u[idx];
}

__global__ void k_scatter_cols(const float* __restrict__ src, float* __restrict__ dst,
                               int T, int cur_r, int total_cols, int r0) {
    const int total = T * cur_r;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / cur_r;
    const int j = idx - t * cur_r;
    dst[static_cast<size_t>(t) * static_cast<size_t>(total_cols) + static_cast<size_t>(r0 + j)] = src[idx];
}

__global__ void k_f32_to_i8_rowscale(const float* __restrict__ x, int8_t* __restrict__ y,
                                     float* __restrict__ row_scale, int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(K);
    int8_t* yr = y + static_cast<size_t>(t) * static_cast<size_t>(K);
    float amax = 0.0f;
    const bool vec4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(yr) & 3u) == 0);
    if (vec4) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const float sc = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        row_scale[t] = sc;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    if (vec4) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        auto* yr4 = reinterpret_cast<char4*>(yr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            yr4[i] = make_char4(static_cast<signed char>(q0), static_cast<signed char>(q1),
                                static_cast<signed char>(q2), static_cast<signed char>(q3));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            yr[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(xr[i] * inv))));
        }
    }
}

__global__ void k_bf16_to_i8_rowscale(const __nv_bfloat16* __restrict__ w_bf16, int8_t* __restrict__ w_i8,
                                      float* __restrict__ w_scale, int tile_n, int K) {
    const int r = blockIdx.x;
    if (r >= tile_n) return;
    const __nv_bfloat16* wr = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K);
    int8_t* yr = w_i8 + static_cast<size_t>(r) * static_cast<size_t>(K);
    float amax = 0.0f;
    const int K8 = K >> 3;
    const auto* wr8 = reinterpret_cast<const uint4*>(wr);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        const uint4 p = wr8[i];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&p.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&p.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&p.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&p.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        w_scale[r] = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    auto* yr8 = reinterpret_cast<uint2*>(yr);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        const uint4 p = wr8[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.w));
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.x * inv))))))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.y * inv)))))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.x * inv)))))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.y * inv)))))) << 24);
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.x * inv))))))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.y * inv)))))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3.x * inv)))))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3.y * inv)))))) << 24);
        yr8[i] = make_uint2(q0, q1);
    }
}


__global__ void k_dequant_q4k_tile_i8_rowscale(const uint8_t* __restrict__ src, int8_t* __restrict__ dst_i8,
                                               float* __restrict__ w_scale, int row0, int tile_n, int K) {
    const int r = blockIdx.x;
    if (r >= tile_n) return;
    const int nsb_row = K >> 8;
    const uint8_t* row_src = src + static_cast<size_t>(row0 + r) * static_cast<size_t>(nsb_row) * 144u;
    int8_t* row_dst = dst_i8 + static_cast<size_t>(r) * static_cast<size_t>(K);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (int sb = warp; sb < nsb_row; sb += 8) {
        const uint8_t* p = row_src + static_cast<size_t>(sb) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const bool hi = (g >= 2);
            const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
            const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
            const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
            const float d0 = d * static_cast<float>(scp & 0xFFu), n0 = dmin * static_cast<float>(mnp & 0xFFu);
            const float d1 = d * static_cast<float>((scp >> 8) & 0xFFu), n1 = dmin * static_cast<float>((mnp >> 8) & 0xFFu);
            const uint8_t v = __ldg(p + 16 + 32 * g + lane);
            amax = fmaxf(amax, fmaxf(fabsf(fmaf(d0, static_cast<float>(v & 15u), -n0)),
                                     fabsf(fmaf(d1, static_cast<float>(v >> 4),  -n1))));
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        w_scale[r] = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];

    for (int sb = warp; sb < nsb_row; sb += 8) {
        const uint8_t* p = row_src + static_cast<size_t>(sb) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu))) * inv;
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) * inv;
        int8_t* y = row_dst + static_cast<size_t>(sb) * 256u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const bool hi = (g >= 2);
            const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
            const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
            const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
            const float d0 = d * static_cast<float>(scp & 0xFFu), n0 = dmin * static_cast<float>(mnp & 0xFFu);
            const float d1 = d * static_cast<float>((scp >> 8) & 0xFFu), n1 = dmin * static_cast<float>((mnp >> 8) & 0xFFu);
            const uint8_t v = __ldg(p + 16 + 32 * g + lane);
            y[64 * g + lane]      = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(d0, static_cast<float>(v & 15u), -n0)))));
            y[64 * g + 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(d1, static_cast<float>(v >> 4),  -n1)))));
        }
    }
}

__global__ void k_i32_to_f32_scale_inplace(float* __restrict__ y_f32, const float* __restrict__ s_w,
                                           const float* __restrict__ s_x, float extra_s,
                                           int tile_n, int T, int N, int row0) {
    const int tile_n4 = tile_n >> 2;
    const int total4 = T * tile_n4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int t = idx / tile_n4;
    const int r4 = idx - t * tile_n4;
    const int r = r4 << 2;
    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r);
    const int4 vi = *reinterpret_cast<const int4*>(y_f32 + off);
    const float4 sw = *reinterpret_cast<const float4*>(s_w + r);
    const float sx = s_x[t] * extra_s;
    float4 vf;
    vf.x = static_cast<float>(vi.x) * (sw.x * sx);
    vf.y = static_cast<float>(vi.y) * (sw.y * sx);
    vf.z = static_cast<float>(vi.z) * (sw.z * sx);
    vf.w = static_cast<float>(vi.w) * (sw.w * sx);
    *reinterpret_cast<float4*>(y_f32 + off) = vf;
}

enum class ActBufFormat { Invalid, Fp16, Fp16Perm, Bf16, Fp8, NvFp4, MxFp8, NvFp4Lt, Fp16Scaled, Int8Row };
enum class LogitMode { None, LastRaw, AllRaw, LastGreedyArgmax, AllGreedyArgmax };

struct DeviceWorkspace {
    static constexpr size_t kTileDeqPanelBytes = 16ull * 1024ull * 1024ull; // baseline 16 MiB x 2 = 32 MiB
    static constexpr size_t kLtWsBytes = 8ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 64;

    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool is_uma = false;
    bool volta_prefill70_ok = false;
    bool volta_split70_ok = false;
    bool volta_tables_init = false;
    bool volta_v70_scratch_init = false;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    CudaEventGuard ev_tok_h2d;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    Fp8LtPlanCache fp8_cache;
    ada_sm89::Fp8LtAdaPlanCache fp8_ada_cache;
    mxfp8::MxFp8PlanCache mxfp8_cache;
    nvfp4lt::NvFp4PlanCache nvfp4_cache;
    sm120w2::Context sm120_w2;

    // Dynamic tile dequantization pool (32 MiB tight GPUs, 96-160 MiB single-shot full-matrix Blackwell)
    uint8_t* tile_deq_buf = nullptr;
    size_t tile_deq_pool_bytes = 2ull * kTileDeqPanelBytes;
    size_t tile_deq_panel_bytes = kTileDeqPanelBytes;
    uint8_t* mxfp8_act_sf = nullptr; // Blackwell MXFP8/NVFP4 swizzled activation scale factors (~5.2 MiB)
    uint32_t* d_amax_u32 = nullptr;
    float* d_act_scale = nullptr;
    int32_t* d_tok_ids = nullptr; // [max(kMaxChunk, 64)] token IDs for zero-copy GPU embedding gather

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (holds stacked K+V [max_t, 512] or draft K [max_t, 1024])
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    void*  ffn_q8_1 = nullptr;  // [3, (I+31)/32] dedicated non-aliasing Q8_1 buffer for T=1..3 fused SwiGLU->down
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr; // [max_logit_rows]
    int32_t* topk_ids = nullptr;   // [max_arg_rows, 64] target sampler top-k ids
    float* topk_probs = nullptr;   // [max_arg_rows, 64] normalized target sampling probs
    kernels::DraftCand* topk_part = nullptr; // 2-stage argmax & topk16 scratch
    uint8_t* topk_part_cnt = nullptr;        // [15 * 16] valid candidate counts per topk16 split
    int32_t* topk_bin = nullptr;             // [max_arg_rows] fast top-64 threshold bins
    int32_t* topk_cnt = nullptr;             // [max_arg_rows] fast top-64 candidate counts
    uint8_t* topk_ovf = nullptr;             // [max_arg_rows] fast top-64 overflow flags
    kernels::DraftCand* topk_cand = nullptr; // [max_arg_rows * kTopkCandCap] candidate scratch
    kernels::DraftCand* topk_out = nullptr;  // [max_arg_rows * 64] half-vocab top-64 candidates
    float* topk_thresh = nullptr; // [rows] sample threshold for draft topk16 seed
    kernels::DraftCand* split_cands = nullptr; // [draft_sel_rows * 16] draft LM-head half candidates
    uint8_t* split_cand_cnt = nullptr;         // [draft_sel_rows]
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // shared activation scratch: Q8_1 / FP16 / BF16 / FP8
    __half* x_f16 = nullptr;
    bool q8_1_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool nvfp4_act_has_dyn_scale = false;

    // Hybrid CPU+GPU FFN overlapped execution resources (allocated only if any layer on this device is split)
    bool has_hybrid_ffn = false;
    cudaStream_t copy_out_stream = nullptr;
    cudaStream_t copy_in_stream = nullptr;
    CudaEventGuard ev_x_ready;
    CudaEventGuard ev_d2h_done;
    CudaEventGuard ev_h2d_done;
    CudaEventGuard ev_h2d_slot_done[2];
    CudaEventGuard ev_cpu_y_consumed[2];
    CudaEventGuard ev_ffn_stage_ready[2];
    CudaEventGuard ev_ffn_stage_done[2];
    bool slot_h2d_pending[2] = {false, false};
    bool slot_y_consumed_pending[2] = {false, false};
    float* d_y_cpu[2] = {nullptr, nullptr}; // 2 private non-aliased [kMaxChunk, H] device slots
    uint8_t* d_ffn_stage[2] = {nullptr, nullptr}; // 2x 8 MiB ping-pong GPU staging for host FFN prefill (#11340)
    size_t ffn_stage_bytes = 0;
    PinnedBuf<float> h_ffn_x[2];
    PinnedBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;
    CpuFfnActBuf cpu_ffn_a_act;

    // DFlash-2 tap & scratch buffers (only on draft / tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // aliases Arena B
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, selector_rank]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15]
    float* df_cand_q = nullptr; // [15, 16]
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16]
    int32_t* df_anchor = nullptr; // [1]
    int* df_d_kv_len = nullptr; // [1]
    int* df_d_min_pos = nullptr; // [1] lower bound on valid draft KV positions (#11186)
    int* df_slot_pos = nullptr; // [64] per-slot draft proposal positions
    int* df_slot_len = nullptr; // [64] per-slot draft attention context lengths
    float* df_pack = nullptr;   // [draft_rows, 5*H] packed committed tap rows for batched ingest

    // Solo KV caches per layer on this device (when !paged_batch_active)
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;

    // Paged batching KV pools (single GPU, when paged_batch_active)
    std::vector<void*> batch_swa_k;      // [n_layers] non-null for SWA layers: [parallel_slots * batch_swa_cap]
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;   // [n_global_layers] [total_phys_pages * 64]
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;    // [parallel_slots * max_pages_per_slot]
    int32_t* d_slot_ids = nullptr;       // [64] fixed decode batch slot ids
    int32_t* d_slot_pos = nullptr;       // [64] fixed decode batch slot positions
    int32_t* d_prefill_slot_ids = nullptr; // [kMaxChunk] paged prefill slot ids
    int32_t* d_prefill_slot_pos = nullptr; // [kMaxChunk] paged prefill positions
    int32_t* d_batch_argmax = nullptr;   // [64] fixed decode argmax output
    int32_t* d_batch_accept = nullptr;   // [64] suffix/ze verify accept flags (paged)
    int32_t* d_batch_draft  = nullptr;   // [64] paged row token ids for ze verify

    // Split-KV + TC16 Split-K scratch
    __half* tp_ar_half = nullptr; // [kMaxChunk * H] TP allreduce FP16 staging
    cudaStream_t ar_stream = nullptr; // auxiliary stream for pipelined TP2 allreduce
    CudaEventGuard ev_pipe_h0;
    CudaEventGuard ev_pipe_h1;
    CudaEventGuard ev_pipe_done;
    CudaEventGuard ev_aux_in;
    CudaEventGuard ev_aux_out;
    float* pipe_tmp[2] = {nullptr, nullptr}; // [16, H/2] packed half-output staging
    bool pipe_down_req = false;
    bool pipe_down_done = false;
    float* kv_part_o = nullptr;
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;

    // Sparse global attention (long-context paged decode)
    uint32_t* sparse_page_bounds = nullptr; // [n_global_layers][total_phys_pages][128] packed half2(lo,hi)
    uint32_t* sparse_scores = nullptr;      // [parallel_slots][max_pages_per_slot] sortable keys
    int32_t* sparse_pages = nullptr;        // [parallel_slots][max_pages_per_slot] selected logical pages
    int32_t* sparse_counts = nullptr;       // [parallel_slots] selected page counts

    // Draft KV ring buffers
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    // Draft history staging buffers (HiDraft-style evidence rows)
    std::vector<__half*> df_stage_k; // [n_layers][parallel_slots][kDraftStageRows][n_kv][head_dim]
    std::vector<__half*> df_stage_v;
    __half* df_arch_kv = nullptr;    // [n_layers*2][16][n_kv][head_dim] sampled-tap KV scratch
    int32_t* df_arch_row_pos = nullptr; // [16] absolute positions of sampled rows

    // Zero-copy host-mapped global KV allocations (0 VRAM bytes)
    std::vector<std::unique_ptr<HostMappedBuf>> host_kv_bufs;
    size_t host_kv_bytes = 0;
    size_t host_kv_pinned_bytes = 0;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    template <typename T>
    T* alloc_host_mapped_kv(size_t nbytes, size_t& pin_remaining) {
        auto buf = std::make_unique<HostMappedBuf>();
        if (!buf->alloc(dev, nbytes, pin_remaining)) return nullptr;
        T* dp = static_cast<T*>(buf->dev_ptr);
        host_kv_bytes += nbytes;
        if (buf->is_pinned) host_kv_pinned_bytes += nbytes;
        host_kv_bufs.push_back(std::move(buf));
        return dp;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        const bool any_gpu = (stream || copy_out_stream || copy_in_stream || cublas || lt ||
                              ev_emb_h2d || ev_tok_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty());
        if (any_gpu) cudaSetDevice(dev);
        fp8_cache.clear();
        fp8_ada_cache.clear();
        mxfp8_cache.clear();
        nvfp4_cache.clear();
        sm120_w2.release();
        ev_emb_h2d.reset();
        ev_tok_h2d.reset();
        ev_x_ready.reset();
        ev_d2h_done.reset();
        ev_h2d_done.reset();
        ev_h2d_slot_done[0].reset();
        ev_h2d_slot_done[1].reset();
        ev_cpu_y_consumed[0].reset();
        ev_cpu_y_consumed[1].reset();
        ev_ffn_stage_ready[0].reset();
        ev_ffn_stage_ready[1].reset();
        ev_ffn_stage_done[0].reset();
        ev_ffn_stage_done[1].reset();
        for (int s = 0; s < 2; ++s) {
            if (d_ffn_stage[s]) { cudaFree(d_ffn_stage[s]); d_ffn_stage[s] = nullptr; }
        }
        ffn_stage_bytes = 0;
        h_ffn_x[0].reset();
        h_ffn_x[1].reset();
        h_ffn_y[0].reset();
        h_ffn_y[1].reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        host_kv_bufs.clear();
        host_kv_bytes = 0;
        host_kv_pinned_bytes = 0;
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_out_stream) { cudaStreamDestroy(copy_out_stream); copy_out_stream = nullptr; }
        if (copy_in_stream) { cudaStreamDestroy(copy_in_stream); copy_in_stream = nullptr; }
        if (ar_stream) { cudaStreamDestroy(ar_stream); ar_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Pre-scan GGUF tensor byte counts so plan_glimmer_placement() gets exact per-layer sizes before GPU upload.
void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float); // norm vectors
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

constexpr int kDraftSampleStride = 16;
constexpr int kDraftArchivePageTokens = 256;
constexpr int kDraftStageRows = 256;

// Host-side archive of sampled DFlash draft KV rows (one row per 16 committed positions,
// grouped into 256-token pages with lazy allocation). Used to stage historical evidence rows
// into the draft attention kernel at long context.
struct DraftArchivePage {
    uint16_t valid = 0;
    std::vector<uint8_t> data;
};

struct DraftArchive {
    size_t row_bytes = 0;
    std::vector<std::unique_ptr<DraftArchivePage>> pages;

    explicit DraftArchive(size_t rb = 0) : row_bytes(rb) {}
    DraftArchive(const DraftArchive& o) : row_bytes(o.row_bytes) {
        pages.resize(o.pages.size());
        for (size_t i = 0; i < o.pages.size(); ++i) {
            if (!o.pages[i]) continue;
            auto pg = std::make_unique<DraftArchivePage>();
            pg->valid = o.pages[i]->valid;
            pg->data = o.pages[i]->data;
            pages[i] = std::move(pg);
        }
    }
    DraftArchive& operator=(const DraftArchive& o) {
        if (this == &o) return *this;
        row_bytes = o.row_bytes;
        pages.clear();
        pages.resize(o.pages.size());
        for (size_t i = 0; i < o.pages.size(); ++i) {
            if (!o.pages[i]) continue;
            auto pg = std::make_unique<DraftArchivePage>();
            pg->valid = o.pages[i]->valid;
            pg->data = o.pages[i]->data;
            pages[i] = std::move(pg);
        }
        return *this;
    }

    void put(int pos, const uint8_t* row) {
        if (pos < 0 || row_bytes == 0) return;
        const int off = pos % kDraftArchivePageTokens;
        if (off % kDraftSampleStride != 0) return;
        const int page_idx = pos / kDraftArchivePageTokens;
        const int sample = off / kDraftSampleStride;
        if (static_cast<int>(pages.size()) <= page_idx) pages.resize(static_cast<size_t>(page_idx) + 1u);
        if (!pages[static_cast<size_t>(page_idx)]) {
            auto pg = std::make_unique<DraftArchivePage>();
            pg->data.resize(static_cast<size_t>(kDraftArchivePageTokens / kDraftSampleStride) * row_bytes);
            pages[static_cast<size_t>(page_idx)] = std::move(pg);
        }
        auto& pg = *pages[static_cast<size_t>(page_idx)];
        std::memcpy(pg.data.data() + static_cast<size_t>(sample) * row_bytes, row, row_bytes);
        pg.valid = static_cast<uint16_t>(pg.valid | (uint16_t(1) << sample));
    }

    bool has(int pos) const {
        if (pos < 0 || row_bytes == 0) return false;
        const int off = pos % kDraftArchivePageTokens;
        if (off % kDraftSampleStride != 0) return false;
        const int page_idx = pos / kDraftArchivePageTokens;
        if (page_idx < 0 || page_idx >= static_cast<int>(pages.size()) || !pages[static_cast<size_t>(page_idx)]) return false;
        return (pages[static_cast<size_t>(page_idx)]->valid & (uint16_t(1) << (off / kDraftSampleStride))) != 0;
    }

    const uint8_t* row(int pos) const {
        if (!has(pos)) return nullptr;
        const int page_idx = pos / kDraftArchivePageTokens;
        const int sample = (pos % kDraftArchivePageTokens) / kDraftSampleStride;
        return pages[static_cast<size_t>(page_idx)]->data.data() + static_cast<size_t>(sample) * row_bytes;
    }

    bool any_at_or_after(int first) const {
        if (first < 0) first = 0;
        for (int p = first / kDraftArchivePageTokens; p < static_cast<int>(pages.size()); ++p) {
            const auto& pg = pages[static_cast<size_t>(p)];
            if (!pg) continue;
            for (int s = 0; s < kDraftArchivePageTokens / kDraftSampleStride; ++s) {
                const int pos = p * kDraftArchivePageTokens + s * kDraftSampleStride;
                if (pos >= first && (pg->valid & (uint16_t(1) << s))) return true;
            }
        }
        return false;
    }

    void erase_from(int first) {
        if (first < 0) first = 0;
        const int first_page = first / kDraftArchivePageTokens;
        for (int p = first_page; p < static_cast<int>(pages.size()); ++p) {
            auto& pg = pages[static_cast<size_t>(p)];
            if (!pg) continue;
            for (int s = 0; s < kDraftArchivePageTokens / kDraftSampleStride; ++s) {
                const int pos = p * kDraftArchivePageTokens + s * kDraftSampleStride;
                if (pos >= first) pg->valid = static_cast<uint16_t>(pg->valid & ~(uint16_t(1) << s));
            }
            if (!pg->valid) pages[static_cast<size_t>(p)].reset();
        }
    }
};

struct BatchSlotRuntime {
    std::unique_ptr<SuffixDrafter> suffix;
    bool active = false;
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    uint64_t ze_seed = 42ULL;
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens; // prompt + generated tokens held in this slot
    int64_t swa_oldest = 0;          // earliest token still intact in this slot's SWA ring
    bool draft_ready = false;        // per-slot DFlash draft KV cache populated
    int64_t draft_valid_lo = 0;      // earliest position with valid draft KV (ring-limited)
    int bounds_done_pages = 0;       // sparse page bounds summarized for full committed pages
    std::shared_ptr<DraftArchive> draft_archive; // sampled draft KV history (HiDraft-style)
    uint64_t staged_hash = 0;        // hash of currently staged historical rows
    int staged_count = 0;            // number of staged rows currently valid in GPU stage buffers
    int staged_anchor = -1;          // slot pos at last history selection
    bool stage_attempted = false;    // selection already attempted since admission/refresh
};

} // namespace

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;   // Wide-64 linear suffix max verify width
    static constexpr int kGraphWidthCount = 7;  // W in {1, 2, 4, 8, 16, 32, 64}
    static constexpr int kBatchBucketCount = 7; // B in {1, 2, 4, 8, 16, 32, 64}

    GlimmerEngineOptions options;
    GlimmerRuntimeFlags flags;
    GlimmerModelData model;
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    kernels::KvCacheFmt global_kv_fmt = kernels::KvCacheFmt::Fp16;
    kernels::KvCacheFmt swa_kv_fmt = kernels::KvCacheFmt::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;

    int kMaxChunk = 256;
    int kv_splits_t1 = 64;
    int kv_splits_t16 = 32;
    bool use_fast_exp2 = false;
    bool disable_tc16 = false;
    bool use_q4k_group_repack = false;
    bool use_kvq_tc_split = false;
    bool use_batch_sync_consolidate = false;
    bool volta_pack_q4k = true;
    bool volta_tiles70 = true;
    int volta_target_blocks = v70::kDefaultTargetBlocks;
    int volta_tiles70_warps = tiles70::kDefaultWarps;
    GlimmerArchClass arch_class = GlimmerArchClass::Unknown;
    bool use_fp8_prefill = false;
    bool use_sm86_fast_prefill = false;
    bool use_nvfp4_prefill = true;
    bool use_suffix = true;
    bool use_batch_dflash = false;
    bool use_ze_spec = false;
    bool use_sample_reject = false;
    bool defer_lm_softcap = false; // skip k_softcap_scale when fast topk consumes raw logits
    bool output_head_split_ready = false; // dual-GPU vocab-half LM head mirror built
    bool split_lm_head_step = false;      // current batched step uses split LM head projection
    float* output_norm_peer = nullptr;    // output_norm copy on GPU1 for split projection
    float draft_q_temp_scale = 1.0f;
    float draft_dot_scale = 1.0f;
    int draft_q_topk = 0;
    bool reject_debug = false;
    std::vector<std::vector<DraftQ16>> bdf_last_q;
    int draft_offer_k = 15;
    int draft_block_m = 16;
    int tc16_bm_mode = 0;
    bool prof_ops = false;
    bool prof_rounds = false;
    bool tap_pinned = false;           // Auto-enabled on dual-GPU without P2P (zero user env vars!)
    bool enable_kv_flash_fp32 = false; // Auto-enabled on Turing/Volta/Pascal (sm < 8.0)
    bool enable_sm61_dp4a = false;     // Auto-enabled on Pascal (sm_61) / Volta (sm_70)
    int kv_resident_layers = kGlimmerGlobalLayers; // 0..13 global NoPE layers in VRAM; rest host-mapped
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }

    SuffixDrafter suffix;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching state
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> 0..n_global_layers-1 or -1 for SWA
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    bool paged_kv_vmm = false;
    int64_t paged_kv_mapped_pages = 0;
    bool sparse_attn_enabled = false;
    bool sparse_ready = false;
    int sparse_min_tokens = 65536;
    int sparse_total_pages = 384;
    int sparse_sink_pages = 64;
    int sparse_recent_tokens = 8192;
    float sparse_alpha = 1.0f;
    int sparse_normalize = 1;
    struct DfIngestRow { int slot = 0; int row_off = 0; int T = 0; int pos = 0; };
    bool draft_archive_enabled = false;
    int hidraft_max_rows = kDraftStageRows;
    int hidraft_refresh = 32;
    int hidraft_mode = 0;
    int64_t bdf_prof_stage_sel = 0;
    int64_t bdf_prof_stage_up = 0;
    int64_t bdf_prof_stage_rows = 0;
    int64_t bdf_prof_suffix_slots = 0;
    int64_t bdf_prof_suffix_accepted = 0;
    int64_t bdf_prof_draft_skips = 0;
    int64_t bdf_prof_committed = 0;
    int64_t bdf_prof_offered = 0;
    int64_t bdf_prof_accepted = 0;
    double bdf_prof_draft_s = 0.0;
    double bdf_prof_target_s = 0.0;
    double bdf_prof_ingest_s = 0.0;
    int64_t bdf_prof_steps = 0;
    SharedKvPageCore kv_pool;
    TieredKvTracker tiered_kv;
    uint64_t batch_fence = 1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    PinnedBuf<int32_t> h_slot_ids;
    PinnedBuf<int32_t> h_slot_pos;
    PinnedBuf<int32_t> h_batch_tokens;
    std::vector<int32_t> h_prefill_slot_ids;
    std::vector<int32_t> h_prefill_slot_pos;

    // Host selector pinned staging (~17 KiB D2H + ~1 KiB H2D)
    PinnedBuf<kernels::DraftCand> h_df_cands;
    PinnedBuf<uint8_t> h_df_cand_cnt;
    PinnedBuf<kernels::DraftCand> h_df_cands_hi;
    PinnedBuf<uint8_t> h_df_cand_cnt_hi;
    PinnedBuf<uint8_t> h_q8_stage;
    PinnedBuf<kernels::DraftCand> h_topk_half[2];
    PinnedBuf<float> h_df_gate;
    PinnedBuf<int32_t> h_df_ids_sel;
    PinnedBuf<float> h_df_cand_q_sel;
    PinnedBuf<int32_t> h_df_slot_pos;
    PinnedBuf<int32_t> h_df_slot_len;
    PinnedBuf<__half> h_arch_chunk;      // [n_layers*2*16][n_kv][head_dim] D2H staging
    PinnedBuf<int32_t> h_arch_pos;       // [16] sampled row positions H2D
    PinnedBuf<int32_t> h_sparse_pages;   // [parallel_slots][max_pages_per_slot] D2H
    PinnedBuf<int32_t> h_sparse_counts;  // [parallel_slots] D2H
    PinnedBuf<uint8_t> h_stage_upload;   // [parallel_slots][kDraftStageRows][row_bytes] H2D staging

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];          // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft
    OpStat qtype_stats[64];      // indexed by qtype (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;

    // Compact modulo ring capacities (no power-of-2 4096 rounding)
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;

    // Universal exact 2-stage bit-plane LM head (on tail device model.num_gpus - 1)
    bphead::BitplaneHead bp_head;
    bool use_bitplane_head = false;

    // Zero-copy host-mapped token_embd table for GPU batched embedding gather
    void* d_emb_table = nullptr;
    bool emb_table_registered = false;
    PinnedBuf<int32_t> h_tok_ids;
    bool h_tok_busy = false;

    DeviceWorkspace ws[2];
    PinnedBuf<float> h_emb;
    PinnedBuf<float> h_batch_logits;
    size_t h_batch_logits_cap = 0;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    float* d_pen_rep = nullptr;
    float* d_pen_freq = nullptr;
    float* d_pen_pres = nullptr;
    size_t pen_cap = 0;
    int pen_param_cap = 0;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;
    std::vector<float> h_pen_rep;
    std::vector<float> h_pen_freq;
    std::vector<float> h_pen_pres;

    // Solo prompt prefix cache state
    std::vector<int32_t> cached_prompt;
    bool kv_corrupted = false;
    int kv_valid_end = 0;
    int cur_pos0 = 0;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    // #11615: 2-slot host-RAM SWA tail checkpoints (0 B VRAM) so rollbacks past target_swa_ring_cap
    // restore the live SWA window instead of wiping the entire prefix cache to 0.
    struct SwaHostCheckpoint {
        SwaCheckpointRange range{};
        size_t row_bytes = 0;
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
        void clear() { range = {}; row_bytes = 0; k_data.clear(); v_data.clear(); }
        bool covers(int matched, int sw_win) const noexcept {
            return !k_data.empty() && !v_data.empty() && range.covers(matched, sw_win);
        }
    };
    SwaHostCheckpoint swa_ckpt[2];
    bool swa_ckpt_allowed = false;

    void clear_swa_checkpoints() {
        swa_ckpt[0].clear();
        swa_ckpt[1].clear();
    }

    bool can_restore_swa_checkpoint(int raw_matched) const noexcept {
        if (!swa_ckpt_allowed || paged_batch_active || raw_matched <= 0) return false;
        return swa_ckpt[1].covers(raw_matched, target_sw_win) ||
               swa_ckpt[0].covers(raw_matched, target_sw_win);
    }

    void save_swa_checkpoint(int slot, int anchor_pos) {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || slot < 0 || slot > 1) return;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx || target_sw_win <= 0 || anchor_pos < target_sw_win) return;
        // #12314: Capture the full available SWA ring (up to ring_cap) so growing sessions keep maximum
        // rollback coverage (e.g. 2,048 tokens on swa_ring=6144 instead of truncating at sw_win+1024).
        const int rows = std::min(anchor_pos, ring_cap);
        const int oldest = anchor_pos - rows;
        if (oldest < static_cast<int>(target_swa_oldest)) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        int n_swa = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) ++n_swa;
        }
        if (n_swa <= 0 || rb == 0) return;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        auto& ck = swa_ckpt[slot];
        const size_t layer_bytes = static_cast<size_t>(rows) * rb;
        const size_t total_bytes = static_cast<size_t>(n_swa) * layer_bytes;
        try {
            ck.k_data.resize(total_bytes);
            ck.v_data.resize(total_bytes);
        } catch (...) {
            ck.clear();
            return;
        }
        const int s0 = oldest % ring_cap;
        const int n1 = std::min(rows, ring_cap - s0);
        const int n2 = rows - n1;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
            const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
            uint8_t* hk = ck.k_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            uint8_t* hv = ck.v_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * rb, dk,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * rb, dv,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
            }
            ++sw_i;
        }
        ck.row_bytes = rb;
        ck.range = SwaCheckpointRange{anchor_pos, oldest};
    }

    bool restore_swa_checkpoint_for(int matched) {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || matched <= 0) return false;
        const SwaHostCheckpoint* ck = nullptr;
        if (swa_ckpt[1].covers(matched, target_sw_win)) ck = &swa_ckpt[1];
        else if (swa_ckpt[0].covers(matched, target_sw_win)) ck = &swa_ckpt[0];
        if (!ck) return false;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx) return false;
        const int earliest = std::max(0, matched + 1 - target_sw_win);
        const int rows = matched - earliest;
        if (rows <= 0) return true;
        const int ck_rows = ck->range.anchor_pos - ck->range.oldest_pos;
        const int src_off = earliest - ck->range.oldest_pos;
        const size_t rb = ck->row_bytes;
        const size_t layer_bytes = static_cast<size_t>(ck_rows) * rb;
        const int d0 = earliest % ring_cap;
        const int n1 = std::min(rows, ring_cap - d0);
        const int n2 = rows - n1;
        const auto& cfg = model.cfg;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                              : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
            uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                              : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
            const uint8_t* hk = ck->k_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            const uint8_t* hv = ck->v_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * rb, hk,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * rb, hv,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
            }
            ++sw_i;
        }
        target_swa_oldest = earliest;
        return true;
    }

    // Dual-GPU synchronization & staging
    PinnedBuf<float> h_stage_res;
    bool p2p_ok = false;
    bool tp_active = false;
    sm120w2::TpAllReduceChannel tp_ar;
    PinnedBuf<float> h_tp_ar[2];
    PinnedBuf<__half> h_tp_ar_h[2];
    bool tp_ar_fp16 = false;
    bool tp_ar_gpu = false;
    int tp_ar_call_idx = 0;
    int paged_ctx_hint = 0;
    bool paged_multirow_ok = false;
    int paged_n_groups = 1;
    int paged_prefill_slot = 0;
    static constexpr int kTpArMaxBlocks = 16;
    uint32_t* h_ar_flags = nullptr;
    __half* h_ar_mapped = nullptr;
    uint32_t* d_ar_flags[2] = {nullptr, nullptr};
    __half* d_ar_buf[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    __half* d_ar_peer[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t ar_max_elems = 0;

    // Task 18c opt-in head-major FP16 global KV (`STRATA_GLIMMER_KV_HEADMAJOR=1`) -> `launch_gqa128_fp16`
    bool kv_headmajor_fp16 = false;
    int graph_hm_kv_len = 0;
    int cur_hm_len = 0;

    // #11341/#11286 Host-RAM conversation slot KV cache (`--slot-cache-mib`)
    HostSlotCache slot_cache;

    int tail_device() const noexcept { return tp_active ? 0 : (model.num_gpus - 1); }
    int local_n_head() const noexcept { return tp_active ? (model.cfg.n_head / 2) : model.cfg.n_head; }
    int local_n_kv() const noexcept { return tp_active ? (model.cfg.n_kv / 2) : model.cfg.n_kv; }
    int local_n_ff() const noexcept { return tp_active ? (model.cfg.n_ff / 2) : model.cfg.n_ff; }

    void check_tp_ar_ok() const {
        if (!tp_active || !tp_ar.available()) return;
        int bad_rank = -1;
        uint32_t bad_code = 0;
        if (!tp_ar.check_ok(&bad_rank, &bad_code)) {
            throw std::runtime_error("sm120 TP AllReduce channel error on rank " +
                                     std::to_string(bad_rank) + " code=" + std::to_string(bad_code));
        }
    }

    ParkedSlotKey make_slot_cache_key() const noexcept {
        ParkedSlotKey k{};
        k.global_kv_mode = static_cast<int>(global_kv_mode);
        k.swa_kv_mode = static_cast<int>(swa_kv_mode);
        k.sw_win = target_sw_win;
        k.kv_headmajor = kv_headmajor_fp16;
        k.tp_active = tp_active;
        k.n_global_layers = n_global_layers;
        k.n_swa_layers = model.cfg.n_layers - n_global_layers;
        k.max_ctx = max_ctx;
        k.n_kv_local = local_n_kv();
        return k;
    }

    void park_live_solo_slot(const ParkedSlotEntry* restoring = nullptr) {
        if (!slot_cache.enabled() || paged_batch_active || kv_corrupted) return;
        const int kv_len = std::min(kv_valid_end, static_cast<int>(cached_prompt.size()));
        if (kv_len <= 0) return;

        const auto& cfg = model.cfg;
        const int n_kv_l = local_n_kv();
        const int ring_cap = target_swa_ring_cap;
        const int swa_old = std::min<int>(kv_len, static_cast<int>(std::max<int64_t>(0, target_swa_oldest)));
        const int swa_rows = std::max(0, kv_len - swa_old);
        const size_t g_rb = kv_row_bytes_for_mode(global_kv_mode, n_kv_l, cfg.head_dim);
        const size_t s_rb = kv_row_bytes_for_mode(swa_kv_mode, n_kv_l, cfg.head_dim);
        const int n_swa = cfg.n_layers - n_global_layers;

        const size_t g_layer_bytes = static_cast<size_t>(kv_len) * g_rb;
        const size_t s_layer_bytes = static_cast<size_t>(swa_rows) * s_rb;
        const size_t g_total = static_cast<size_t>(n_global_layers) * g_layer_bytes;
        const size_t s_total = static_cast<size_t>(n_swa) * s_layer_bytes;

        auto snapshot_rank = [&](int rank,
                                 std::vector<uint8_t>& gk, std::vector<uint8_t>& gv,
                                 std::vector<uint8_t>& sk, std::vector<uint8_t>& sv) {
            int gi = 0, si = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int d = tp_active ? rank : model.layers[l].device;
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cfg.sw_pattern[l] == 0) {
                    const uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                    const uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                    uint8_t* hk = gk.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    uint8_t* hv = gv.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    if (kv_headmajor_fp16 && global_kv_mode == KvMode::Fp16) {
                        const size_t head_row_b = static_cast<size_t>(cfg.head_dim) * sizeof(__half);
                        const size_t head_cap_b = static_cast<size_t>(max_ctx) * head_row_b;
                        const size_t head_len_b = static_cast<size_t>(kv_len) * head_row_b;
                        for (int h = 0; h < n_kv_l; ++h) {
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(h) * head_len_b,
                                                          dk + static_cast<size_t>(h) * head_cap_b,
                                                          head_len_b, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(h) * head_len_b,
                                                          dv + static_cast<size_t>(h) * head_cap_b,
                                                          head_len_b, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk, g_layer_bytes, cudaMemcpyDeviceToHost));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv, g_layer_bytes, cudaMemcpyDeviceToHost));
                    }
                    ++gi;
                } else {
                    if (swa_rows > 0) {
                        const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                        const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                        uint8_t* hk = sk.data() + static_cast<size_t>(si) * s_layer_bytes;
                        uint8_t* hv = sv.data() + static_cast<size_t>(si) * s_layer_bytes;
                        if (ring_cap > 0 && ring_cap < max_ctx) {
                            const int s0 = swa_old % ring_cap;
                            const int n1 = std::min(swa_rows, ring_cap - s0);
                            const int n2 = swa_rows - n1;
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            if (n2 > 0) {
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * s_rb, dk,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * s_rb, dv,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                            }
                        } else {
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                        }
                    }
                    ++si;
                }
            }
        };

        auto snapshot = [&](ParkedSlotEntry& e) {
            e.swa_oldest = swa_old;
            e.swa_rows = swa_rows;
            e.global_row_bytes = g_rb;
            e.swa_row_bytes = s_rb;
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
            snapshot_rank(0, e.global_k, e.global_v, e.swa_k, e.swa_v);
            if (tp_active) snapshot_rank(1, e.tp1_global_k, e.tp1_global_v, e.tp1_swa_k, e.tp1_swa_v);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        };
        const std::span<const int32_t> ids(cached_prompt.data(), static_cast<size_t>(kv_len));
        if (slot_cache.park(make_slot_cache_key(), ids, g_total, s_total, restoring, snapshot)) {
            std::fprintf(stderr, "[glimmer] slot_cache parked %d tokens (%.1f MiB used / %.1f MiB budget, entries=%zu)\n",
                         kv_len,
                         static_cast<double>(slot_cache.used_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(slot_cache.budget_bytes()) / (1024.0 * 1024.0),
                         slot_cache.entry_count());
        }
    }

    bool restore_parked_solo_slot(const ParkedSlotEntry& e, int matched) {
        if (paged_batch_active || matched <= 0 || matched > e.kv_len) return false;
        const auto& cfg = model.cfg;
        const int n_kv_l = local_n_kv();
        const int ring_cap = target_swa_ring_cap;
        const int earliest = (target_sw_win > 0)
                                 ? std::max(e.swa_oldest, std::max(0, matched + 1 - target_sw_win))
                                 : e.swa_oldest;
        if (earliest < e.swa_oldest || earliest > matched) return false;
        const int restore_swa_rows = matched - earliest;
        const int src_swa_off = earliest - e.swa_oldest;
        if (src_swa_off + restore_swa_rows > e.swa_rows) return false;

        ensure_kv_mapped(matched);

        const size_t g_rb = e.global_row_bytes;
        const size_t s_rb = e.swa_row_bytes;
        const size_t g_src_layer_b = static_cast<size_t>(e.kv_len) * g_rb;
        const size_t g_copy_b = static_cast<size_t>(matched) * g_rb;
        const size_t s_src_layer_b = static_cast<size_t>(e.swa_rows) * s_rb;

        auto restore_rank = [&](int rank,
                                const std::vector<uint8_t>& gk, const std::vector<uint8_t>& gv,
                                const std::vector<uint8_t>& sk, const std::vector<uint8_t>& sv) {
            int gi = 0, si = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int d = tp_active ? rank : model.layers[l].device;
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cfg.sw_pattern[l] == 0) {
                    uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                    uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                    const uint8_t* hk = gk.data() + static_cast<size_t>(gi) * g_src_layer_b;
                    const uint8_t* hv = gv.data() + static_cast<size_t>(gi) * g_src_layer_b;
                    if (kv_headmajor_fp16 && global_kv_mode == KvMode::Fp16) {
                        const size_t head_row_b = static_cast<size_t>(cfg.head_dim) * sizeof(__half);
                        const size_t head_cap_b = static_cast<size_t>(max_ctx) * head_row_b;
                        const size_t head_src_b = static_cast<size_t>(e.kv_len) * head_row_b;
                        const size_t head_cpy_b = static_cast<size_t>(matched) * head_row_b;
                        for (int h = 0; h < n_kv_l; ++h) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(h) * head_cap_b,
                                                               hk + static_cast<size_t>(h) * head_src_b,
                                                               head_cpy_b, cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(h) * head_cap_b,
                                                               hv + static_cast<size_t>(h) * head_src_b,
                                                               head_cpy_b, cudaMemcpyHostToDevice, w.stream));
                        }
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                    }
                    ++gi;
                } else {
                    if (restore_swa_rows > 0) {
                        uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                          ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                          : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                        uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                          ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                          : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                        const uint8_t* hk = sk.data() + static_cast<size_t>(si) * s_src_layer_b +
                                            static_cast<size_t>(src_swa_off) * s_rb;
                        const uint8_t* hv = sv.data() + static_cast<size_t>(si) * s_src_layer_b +
                                            static_cast<size_t>(src_swa_off) * s_rb;
                        if (ring_cap > 0 && ring_cap < max_ctx) {
                            const int d0 = earliest % ring_cap;
                            const int n1 = std::min(restore_swa_rows, ring_cap - d0);
                            const int n2 = restore_swa_rows - n1;
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * s_rb, hk,
                                                               static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * s_rb, hv,
                                                               static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            if (n2 > 0) {
                                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * s_rb,
                                                                   static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * s_rb,
                                                                   static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            }
                        } else {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(earliest) * s_rb, hk,
                                                               static_cast<size_t>(restore_swa_rows) * s_rb,
                                                               cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(earliest) * s_rb, hv,
                                                               static_cast<size_t>(restore_swa_rows) * s_rb,
                                                               cudaMemcpyHostToDevice, w.stream));
                        }
                    }
                    ++si;
                }
            }
        };

        restore_rank(0, e.global_k, e.global_v, e.swa_k, e.swa_v);
        if (tp_active) {
            restore_rank(1, e.tp1_global_k, e.tp1_global_v, e.tp1_swa_k, e.tp1_swa_v);
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        clear_swa_checkpoints();
        cached_prompt.assign(e.tokens.begin(), e.tokens.begin() + matched);
        kv_valid_end = matched;
        target_swa_oldest = earliest;
        draft_kv_oldest = matched;
        draft_kv_valid_from = matched;
        kv_corrupted = false;
        std::fprintf(stderr, "[glimmer] slot_cache restored %d/%d tokens from host RAM (swa_oldest=%d)\n",
                     matched, e.kv_len, earliest);
        return true;
    }

    CudaEventGuard ev_tap[2];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;
    CudaEventGuard ev_stage_h2d[2];
    CudaEventGuard ev_split_head;
    int stage_h2d_dev = -1;
    bool stage_h2d_pending = false;

    // CUDA Graphs: solo per-width W in {1, 2, 4, 8, 16, 32, 64}, draft, and batched decode B in {1, 2, 4, 8, 16, 32, 64}
    // State: 0 = cold (eager warmup to populate cuBLASLt caches), 1 = warm (capture+launch), 2 = captured/attempted.
    cudaGraphExec_t graph_greedy_no_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_taps_state[kGraphWidthCount] = {};
    cudaGraph_t graph_verify16_raw = nullptr;
    cudaGraphExec_t graph_raw_no_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraph_t graph_draft_raw = nullptr;
    uint8_t graph_draft_state = 0;
    cudaGraph_t graph_tap_ingest16_raw = nullptr;
    cudaGraphExec_t graph_tap_ingest16 = nullptr;
    uint8_t graph_tap_ingest16_state = 0;
    bool graph_tap_ingest16_tried = false;
    condloop::CondLoopRunner cond_loop;
    bool cond_loop_tried = false;
    cudaGraphExec_t graph_batch_greedy[kBatchBucketCount] = {};
    uint8_t graph_batch_greedy_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_raw[kBatchBucketCount] = {};
    uint8_t graph_batch_raw_state[kBatchBucketCount] = {};
    PinnedBuf<int32_t> h_df_anchor;

    struct RepackedEntry {
        GpuMatrix* mat = nullptr;
        int dev = 0;
        int priority = 0;
        size_t bytes = 0;
    };
    std::vector<RepackedEntry> repacked_entries;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) impl->invalidate_cache();
        }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        clear_swa_checkpoints();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const noexcept {
        return ((w.sm_major > 7) || (w.sm_major == 7 && w.sm_minor >= 5)) && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace& w) const noexcept {
        return w.sm_major > 8 || (w.sm_major == 8 && w.sm_minor >= 9);
    }

    bool can_gpu_embed() const noexcept {
        return d_emb_table != nullptr && embed_qtype_gpu_supported(model.tok_embd.qtype, model.cfg.n_embd);
    }

    void gather_embed_gpu(DeviceWorkspace& w, const int32_t* d_ids, float* out_f32,
                          int T, bool rms_norm) const {
        const int qt = model.tok_embd.qtype;
        const int H = model.cfg.n_embd;
        const int V = model.cfg.vocab_size;
        if (qt == 12 && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
            ada_sm89::launch_ada_gather_embed_q4k(
                d_emb_table, d_ids, out_f32, T, H, V, rms_norm, model.cfg.rms_eps, w.stream);
            return;
        }
        launch_gather_embed_any_f32(
            d_emb_table, qt, d_ids, out_f32, T, H, V, w.stream, rms_norm, model.cfg.rms_eps);
    }

    bool will_use_nvfp4_lt(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                           bool is_batched_decode = false) const noexcept {
        if (!use_fp8_prefill || !nvfp4lt::available(w.sm_major, w.sm_minor) ||
            w.mxfp8_act_sf == nullptr || ((mat.n_in & 31) != 0) || ((mat.n_out & 15) != 0)) {
            return false;
        }
        // Native NVFP4 (qtype=40): prepacked uses zero-repack cuBLASLt at T >= 8; raw repacks at T >= 16.
        if (mat.qtype == 40) {
            return (mat.nvfp4_prepacked ? (T >= 8) : (T >= 16)) &&
                   mat.n_in >= 64 && ((mat.n_in & 63) == 0);
        }
        // Non-NVFP4 <= 4.5 bpw quantized packs: keep T <= 32 on 1-pass tc16_wide; use NVFP4 cuBLASLt for T >= 64 (C=64 & prefill).
        if (!use_nvfp4_prefill || is_float_qtype(mat.qtype) || bphead::is_beneficial_for_qtype(mat.qtype)) {
            return false;
        }
        if (mat.qtype == 42 && ((mat.n_in & 63) != 0)) return false;
        // #11367: On BwSmall (SM120 < 160 SMs, e.g. RTX 5080/5070 Ti), MXFP8 beats NVFP4 for
        // short/medium chunks (T <= 1024: +45%..+92%), while NVFP4 beats MXFP8 for T >= 1536/2048/4096 (+25%..+28%).
        if (arch_class == GlimmerArchClass::BwSmall && flags.prefill_mxfp8_override < 0 && T < 1536) {
            return false;
        }
        return (T >= 64) && (mat.n_out >= 1024 || !is_batched_decode);
    }

    bool will_use_mxfp8_lt(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                           bool is_batched_decode = false) const noexcept {
        if (!use_fp8_prefill || !mxfp8::available(w.sm_major, w.sm_minor) ||
            w.mxfp8_act_sf == nullptr || is_float_qtype(mat.qtype) ||
            mat.nvfp4_prepacked ||
            ((mat.n_in & 31) != 0) || ((mat.n_out & 15) != 0)) {
            return false;
        }
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        // Keep T <= 64 on 1-pass tc16_wide when enabled; use MXFP8 cuBLASLt for dense prefill (T > 64) or non-TC16 fallback.
        if (T > 64 || (!allow_tc16(w) && T >= 32)) {
            return true;
        }
        return false;
    }

    bool will_use_fp4_tc(const DeviceWorkspace& w, const GpuMatrix& mat, int T) const noexcept {
        if (mat.nvfp4_prepacked || will_use_nvfp4_lt(w, mat, T, false)) return false;
        return mat.qtype == 40 && T >= 16 &&
               fp4tc::available(w.sm_major, w.sm_minor) &&
               mat.n_in >= fp4tc::kStepK && ((mat.n_in & 63) == 0) && ((mat.n_out & 15) == 0);
    }

    bool will_use_q8_1_proj(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                            bool is_batched_decode) const noexcept {
        if (mat.packed) return T == 1 && mat.packed_q4k();
        if (is_float_qtype(mat.qtype) || ((mat.n_in & 31) != 0)) return false;
        if (mat.nvfp4_prepacked) return T <= 7;
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_fp4_tc(w, mat, T)) return false;
        return (T <= 16) || (T <= 64 && (is_batched_decode || allow_tc16(w)));
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        if (h_emb_busy_dev < 0) {
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[d].ev_emb_h2d.get()));
            }
        } else {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        }
        h_emb_busy = false;
        h_emb_busy_dev = 0;
    }

    void wait_h_tok() {
        if (!h_tok_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_tok_h2d.get()));
        h_tok_busy = false;
    }

    int active_target_swa_ring_cap() const noexcept {
        return paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
    }

    void note_target_kv_write(int pos0, int T) {
        const int cap = active_target_swa_ring_cap();
        if (cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, uint8_t& state, Fn&& body,
                              cudaGraph_t* out_raw_graph = nullptr,
                              bool warmup_first = false) {
        if (state == 0 && warmup_first) {
            // Run 1 eager pass first so cuBLASLt heuristic caches & lazy modules initialize outside capture.
            state = 1;
            body();
            return true;
        }
        if (state < 2) {
            state = 2;
#ifdef _WIN32
            // #11509: Avoid pushing tight Windows WDDM cards into Shared GPU Memory thrashing during graph capture/upload.
            {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (768ull << 20)) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
#endif
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    if (inst_err != cudaSuccess) {
                        cudaGetLastError();
                        cudaGraphDestroy(g);
                        exec = nullptr;
                    } else if (exec) {
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                            cudaSetDevice(dev);
                            cudaGraphExecDestroy(exec);
                            cudaGraphDestroy(g);
                            exec = nullptr;
                        } else if (out_raw_graph != nullptr) {
                            if (*out_raw_graph) cudaGraphDestroy(*out_raw_graph);
                            *out_raw_graph = g;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    } else {
                        cudaGraphDestroy(g);
                    }
                } else {
                    cudaGetLastError();
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    explicit Impl(const GlimmerEngineOptions& opts)
        : options(opts),
          flags(GlimmerRuntimeFlags::from_process_env()),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          use_kv_split(flags.kv_split),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          use_fast_exp2(opts.fast_exp2 || flags.fast_exp2),
          disable_tc16(opts.disable_tc16 || flags.no_tc16),
          use_q4k_group_repack(flags.q4k_group_repack),
          use_kvq_tc_split(flags.kvq_tc_split),
          use_batch_sync_consolidate(flags.batch_sync_consolidate),
          volta_pack_q4k(flags.pack_q4k),
          volta_tiles70(flags.tiles70),
          volta_target_blocks(flags.v70_blocks),
          volta_tiles70_warps(flags.tiles70_warps),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 7 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          prof_ops(opts.profile_ops || flags.profile_ops),
          prof_rounds(opts.profile_rounds || flags.profile) {

        if (const char* ar_env = std::getenv("GLIMMER_AR_FP16")) {
            tp_ar_fp16 = std::atoi(ar_env) != 0;
        }
        if (const char* dfm_env = std::getenv("GLIMMER_DF_M")) {
            const int v = std::atoi(dfm_env);
            if (v >= 2 && v <= 16) draft_block_m = v;
        }
        {
            const int cap_m = std::min(16, draft_offer_k + 1);
            if (draft_block_m < 2) draft_block_m = cap_m;
            if (draft_block_m > cap_m) draft_block_m = cap_m;
        }
        if (opts.gpus != 1 && opts.gpus != 2) {
            throw std::runtime_error("strata-glimmer supports --gpus 1 or 2");
        }
        if (parallel_slots > 1 && opts.gpus > 1 && opts.tp_mode != 1) {
            throw std::runtime_error("Multi-request continuous batching (--parallel > 1) on 2 GPUs requires --tp 1");
        }
        // Match T=1 and T=16 Global KV split count (32) on <= 32K contexts for tighter greedy parity.
        kv_splits_t1 = flags.has_kv_splits_t1
                           ? std::clamp(flags.kv_splits_t1, 1, DeviceWorkspace::kMaxKvSplits)
                           : ((max_ctx <= 32768) ? 32 : 64);
        if (flags.has_kv_splits_t16) {
            kv_splits_t16 = std::clamp(flags.kv_splits_t16, 1, DeviceWorkspace::kMaxKvSplits);
        }
        use_ze_spec = flags.ze_spec();
        if (const char* sm = std::getenv("GLIMMER_SPEC_MODE")) {
            if (std::strcmp(sm, "reject") == 0 || std::strcmp(sm, "sample") == 0) {
                use_sample_reject = true;
                use_ze_spec = true;
            }
        }
        if (const char* qt = std::getenv("GLIMMER_DRAFT_Q_TEMP")) {
            const float v = std::strtof(qt, nullptr);
            if (std::isfinite(v) && v > 1e-3f) draft_q_temp_scale = v;
        }
        if (const char* ds = std::getenv("GLIMMER_DRAFT_DOT_SCALE")) {
            const float v = std::strtof(ds, nullptr);
            if (std::isfinite(v)) draft_dot_scale = v;
        }
        if (const char* qk = std::getenv("GLIMMER_DRAFT_Q_TOPK")) {
            const int v = std::atoi(qk);
            if (v >= 0 && v <= 16) draft_q_topk = v;
        }
        reject_debug = std::getenv("GLIMMER_REJECT_DEBUG") != nullptr;
        tc16_bm_mode = flags.tc16_bm_mode;

        // 1. Probe CUDA devices & Host RAM for whole-PC placement planning.
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " CUDA device(s) available");
        }

        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;
        preq.host_pin_ceiling_bytes = host_ram.safe_pin_ceiling_bytes;
        if (flags.kv_resident_override >= 0) {
            preq.kv_resident_override = std::clamp(flags.kv_resident_override, 0, kGlimmerGlobalLayers);
        }
        uint64_t vram_cap_override_bytes = 0ull;
        if (flags.vram_gib_cap >= GlimmerRuntimeFlags::kMinVramGibCap) {
            vram_cap_override_bytes = static_cast<uint64_t>(flags.vram_gib_cap * static_cast<double>(kGiB));
        }

        for (int d = 0; d < opts.gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            size_t free_b = 0, total_b = 0;
            GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            if (d == 0) {
                preq.sm_major = prop.major;
                preq.sm_minor = prop.minor;
                preq.sm_count = prop.multiProcessorCount;
                preq.is_uma = (prop.integrated != 0);
            }
            const uint64_t res_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), prop.integrated != 0, preq.is_windows);
            uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + res_b);
            if (vram_cap_override_bytes > 0) {
                eff_total = std::min<uint64_t>(eff_total, vram_cap_override_bytes);
            }
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        // Auto-enable pre-Ampere (Turing / Volta / Pascal) optimal paths out of the box (zero env vars).
        if (flags.kv_flash_fp32_override >= 0) {
            enable_kv_flash_fp32 = (flags.kv_flash_fp32_override != 0);
        } else {
            enable_kv_flash_fp32 = (preq.sm_major < 8);
        }
        if (flags.sm61_dp4a_override >= 0) {
            enable_sm61_dp4a = (flags.sm61_dp4a_override != 0);
        } else {
            // Auto-ON on Pascal (sm_61) which lacks Tensor Cores; Volta (sm_70) uses 125-TFLOPS FP16 TC!
            enable_sm61_dp4a = (preq.sm_major == 6 && preq.sm_minor >= 1);
        }
        if (preq.sm_major == 8 && preq.sm_minor == 6) {
            if (flags.q4k_group_repack_override < 0) {
                use_q4k_group_repack = true;
            }
        }
        // SM80+ (Ampere/Ada/Hopper/Blackwell): split-stage Q4_0/Q5_0 KV-cache TC attention
        // delivers +55%..+67% faster 32K DFlash-2 decode and +3%..+10% faster quantized-KV
        // prefill with 100% bit-exact parity; GLIMMER_KVQ_TC_SPLIT=0 opts out.
        if (preq.sm_major >= 8 && flags.kvq_tc_split_override < 0) {
            use_kvq_tc_split = true;
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        const GlimmerPlacementPlan plan = plan_glimmer_placement(preq);
        arch_class = plan.arch;
        kv_resident_layers = std::clamp(plan.kv_resident_layers, 0, kGlimmerGlobalLayers);

        // 2. Resolve final runtime options (honoring explicit user overrides over Auto).
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        if (opts.swa_kv_mode != KvMode::Auto) {
            swa_kv_mode = opts.swa_kv_mode;
        } else {
            // Honor planner auto SWA KV format (Q8_0 automatically at C >= 32 or high-C VRAM pressure).
            swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        }
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        // Prefill chunk size (honor planner dynamic chunk 256/1024/2048/4096; always >= 64 for C64).
        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 4096);
        } else if (flags.prefill_chunk > 0) {
            kMaxChunk = std::clamp(flags.prefill_chunk, 64, 8192);
        } else {
            const uint64_t total_usable = plan.usable_vram_bytes[0] + plan.usable_vram_bytes[1];
            const bool tight_vram = (!preq.is_uma && total_usable <= 13ull * kGiB);
            const int min_auto_chunk = (parallel_slots > 1 && parallel_slots < 16 && !tight_vram) ? 256 : 64;
            kMaxChunk = std::clamp(plan.prefill_chunk, min_auto_chunk, 4096);
            if (parallel_slots == 1 && tight_vram && plan.total_cpu_ffn_bytes > 0 && kMaxChunk > 128) {
                kMaxChunk = 128; // Saves ~180 MiB activation scratch on 12 GB spilled cards
            }
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));

        // Suffix Lookahead policy (default ON standalone & chained unless explicitly disabled).
        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            use_suffix = flags.suffix;
        }

        // FP8 / MXFP8 / NVFP4 tiled TC prefill policy (SM89/90/120/121).
        const bool sm_has_fp8 = (preq.sm_major > 8) || (preq.sm_major == 8 && preq.sm_minor >= 9);
        if (opts.prefill_fp8 == 0) {
            use_fp8_prefill = false;
        } else if (opts.prefill_fp8 == 1) {
            use_fp8_prefill = sm_has_fp8;
        } else {
            use_fp8_prefill = sm_has_fp8 && plan.tuning.supports_fp8_tc && !flags.bf16_prefill;
        }
        // Ampere sm_86 (RTX 3090/3080): Per-Token Scaled FP16-16F (142 TFLOPS, Pos0KL < 0.0015) by default;
        // respects --no-fp8-prefill and GLIMMER_BF16_PREFILL=1 for bit-exact BF16+FP32 fallback.
        use_sm86_fast_prefill = (preq.sm_major == 8 && preq.sm_minor == 6) &&
                                (opts.prefill_fp8 != 0) && !flags.bf16_prefill;
        // GB10 (sm_121) on CUDA 12.8 cuBLASLt corrupts NVFP4 prefill while MXFP8 is 4.6x faster than BF16 and 100% bit-exact.
        // On discrete SM120a (both BwBig and BwSmall), NVFP4 beats MXFP8 by +43% to +55% across pp512..pp32768 on Q4_K & IQ3_XXS.
        // Keep GLIMMER_PREFILL_MXFP8=1 available as an explicit opt-in override while preserving the unconditional Gb10 guard.
        const bool default_nvfp4 = true;
        use_nvfp4_prefill = use_fp8_prefill &&
                            (plan.arch != GlimmerArchClass::Gb10) &&
                            ((flags.prefill_mxfp8_override >= 0)
                                 ? (flags.prefill_mxfp8_override == 0)
                                 : default_nvfp4);

        // Host-RAM DFlash-2 selector & CPU FFN load options.
        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            for (int l = 0; l < kGlimmerLayers; ++l) load_opts.cpu_ffn_groups[l] = g;
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }

        const int split_override = (opts.split_layer > 0)
                                       ? opts.split_layer
                                       : ((opts.gpus == 2) ? plan.split_layer : 0);

        // 3. Load optional CPU vision encoder & image caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            const bool vision_gpu = (plan.vision_mode == GlimmerVisionMode::GpuLazy);
            const bool vision_gpu_fast = vision_gpu && flags.vision_gpu_fast;
            vision->set_use_gpu(vision_gpu);
            vision->set_gpu_options(vision_gpu_fast, flags.vision_gpu_resident);
            const char* vision_label = !vision_gpu ? "CPU/RAM (0 VRAM)"
                                     : !vision_gpu_fast ? "GPU (zero-cuBLAS BF16, CPU fallback)"
                                     : flags.vision_gpu_resident ? "GPU (cuBLAS BF16, resident)"
                                     : "GPU (cuBLAS BF16, stream-2slot)";
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on %s: %s (image_size=%d, proj_dim=%d)\n",
                         vision_label,
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }

        load_opts.pack_q4k_sm70 = volta_pack_q4k;
        load_opts.tiles70_sm70 = volta_tiles70;
        // Decide 2-GPU Tensor Parallelism (`--tp 1` or auto on identical 2x sm_120 without CPU FFN split).
        bool want_tp = false;
        if (opts.gpus == 2 && opts.split_layer == 0) {
            if (opts.tp_mode == 1) {
                want_tp = true;
            } else if (parallel_slots == 1 && opts.tp_mode < 0 && plan.total_cpu_ffn_bytes == 0) {
                cudaDeviceProp p0{}, p1{};
                if (cudaGetDeviceProperties(&p0, 0) == cudaSuccess &&
                    cudaGetDeviceProperties(&p1, 1) == cudaSuccess &&
                    p0.major == 12 && p0.minor == 0 && p1.major == 12 && p1.minor == 0 &&
                    p0.multiProcessorCount == p1.multiProcessorCount) {
                    want_tp = true;
                }
            }
        }
        load_opts.tp_mode = want_tp;
        // 4. Load target (+ optional DFlash-2 draft) weights with placement options.
        model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);
        tp_active = model.tp_mode;
        if (opts.slot_cache_mib > 0) {
            slot_cache.set_budget_mib(opts.slot_cache_mib);
        }

        // 5. Validate loaded model dimensions & contracts.
        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.qtype >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.qtype), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }

        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0 || dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer invalid draft sliding_window or target_layers");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16 ||
                dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer invalid draft selector/mask parameters");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
            if (model.df_sel_pred.qtype != 30 || model.df_sel_succ.qtype != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (qtype=30) draft selector tables");
            }
            if (model.selector_on_host) {
                if (!model.h_sel_pred || !model.h_sel_succ) {
                    throw std::runtime_error("strata-glimmer host_selector active but pinned selector tables null");
                }
                host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                const int h_sel_rows = std::max<int>(15, parallel_slots * std::max(1, draft_block_m - 1));
                h_df_cands.alloc(static_cast<size_t>(h_sel_rows) * 16u);
                h_df_cand_cnt.alloc(static_cast<size_t>(h_sel_rows));
                h_df_cands_hi.alloc(static_cast<size_t>(h_sel_rows) * 16u);
                h_df_cand_cnt_hi.alloc(static_cast<size_t>(h_sel_rows));
                h_q8_stage.alloc(static_cast<size_t>(h_sel_rows) *
                                 static_cast<size_t>((cfg.n_embd + 31) / 32) * 36u);
                h_df_gate.alloc(static_cast<size_t>(h_sel_rows) * static_cast<size_t>(dc.selector_rank));
                h_df_ids_sel.alloc(static_cast<size_t>(kMaxDraft));
                h_df_cand_q_sel.alloc(static_cast<size_t>(h_sel_rows) * 16u);
                h_df_slot_pos.alloc(64u);
                h_df_slot_len.alloc(64u);
            }
        }

        // 6. Inspect CPU FFN splits & spin up HostFfnPool if any layer is split.
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[2] = {0, 0};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr,
                         "[glimmer] hybrid CPU+GPU FFN active: %d layers split (%d groups, %.1f MiB RAM, %d CPU workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / (1024.0 * 1024.0), n_workers);
        }

        // 7. Compute compact modulo SWA & draft KV ring capacities (NO power-of-2 4096 rounding!).
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        // #11555: Keep target SWA rollback slack >= 2048 (+68 MiB) even at chunk=256 or explicit --prefill-chunk
        // when no CPU FFN spill occurred, preventing tiny BPE rollbacks from wiping the entire prefix cache.
        const bool ample_swa_headroom = (!has_cpu_ffn && kMaxChunk >= 256 && target_sw_win >= 256);
        swa_ckpt_allowed = (parallel_slots == 1 && host_ram.usable_budget_bytes >= 8ull * kGiB);
        const int swa_slack = (ample_swa_headroom && parallel_slots == 1) ? std::max(max_write_t, 2048) : max_write_t;
        compute_compact_ring_caps(max_ctx, target_sw_win, swa_slack,
                                  target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            if (const char* dsw_env = std::getenv("GLIMMER_DRAFT_SW_WIN")) {
                const int v = std::atoi(dsw_env);
                if (v >= 256) draft_sw_win = std::min(max_ctx, v);
            }
            // Draft KV ring needs >= sliding_window + 32 (2080) for fixed-T=16 CondLoop tap ingest;
            // give up to 2048 rollback slack on ample-VRAM solo setups (#11186).
            const bool ample_draft_headroom = (opts.prefill_chunk == 0 && !has_cpu_ffn && kMaxChunk >= 512 && draft_sw_win >= 256);
            const int df_slack = (ample_draft_headroom && parallel_slots == 1)
                                     ? std::max(2 * kMaxDraft, std::min(2048, swa_slack))
                                     : (2 * kMaxDraft);
            compute_compact_ring_caps(max_ctx, draft_sw_win, df_slack,
                                      draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        // Classify global vs SWA layers.
        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) {
                global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
            }
        }

        paged_batch_active = (parallel_slots > 1 && (model.num_gpus == 1 || tp_active));
        {
            const char* bdf_env = std::getenv("GLIMMER_BATCH_DFLASH");
            use_batch_dflash = paged_batch_active && model.df_cfg.enabled &&
                               model.selector_on_host && host_selector.ready() &&
                               draft_sw_win > 0 && draft_kv_ring_cap > 0 &&
                               static_cast<int64_t>(parallel_slots) * draft_block_m <= 64 &&
                               static_cast<int64_t>(parallel_slots) * draft_block_m <= kMaxChunk &&
                               bdf_env != nullptr && std::atoi(bdf_env) != 0;
            if (use_batch_dflash) {
                std::fprintf(stderr, "[glimmer] batch dflash enabled: M=%d offer_k=%d slots=%d max_rows=%d draft_ring=%d sw_win=%d\n",
                             draft_block_m, draft_offer_k, parallel_slots,
                             parallel_slots * draft_block_m, draft_kv_ring_cap, draft_sw_win);
                if (const char* h = std::getenv("GLIMMER_HIDRAFT")) {
                    if (std::atoi(h) != 0 && model.df_cfg.n_head == 32 && model.df_cfg.n_kv == 8 &&
                        model.df_cfg.head_dim == 128 && model.df_cfg.n_layers > 0) {
                        draft_archive_enabled = true;
                        if (const char* e = std::getenv("GLIMMER_HIDRAFT_ROWS")) {
                            const int v = std::atoi(e);
                            if (v >= 1 && v <= kDraftStageRows) hidraft_max_rows = v;
                        }
                        if (const char* e = std::getenv("GLIMMER_HIDRAFT_REFRESH")) {
                            const int v = std::atoi(e);
                            if (v >= 0) hidraft_refresh = v;
                        }
                        if (const char* e = std::getenv("GLIMMER_HIDRAFT_MODE")) {
                            const int v = std::atoi(e);
                            if (v >= 0 && v <= 3) hidraft_mode = v;
                        }
                    }
                }
            }
        }
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            batch_prefill_chunk = std::min(kMaxChunk, (parallel_slots >= 16) ? 64 : 256);
            const int batch_swa_slack = (ample_swa_headroom && parallel_slots <= 4)
                                            ? std::max(batch_prefill_chunk, 2048)
                                            : batch_prefill_chunk;
            batch_swa_cap = (target_sw_win > 0 && target_sw_win + batch_swa_slack < max_ctx)
                                ? (target_sw_win + batch_swa_slack)
                                : max_ctx;
            max_pages_per_slot = (max_ctx + 63) / 64;
            sparse_attn_enabled = true;
            if (const char* e = std::getenv("GLIMMER_SPARSE")) {
                if (std::atoi(e) == 0) sparse_attn_enabled = false;
            }
            int sparse_tokens = 24576;
            int sink_tokens = 4096;
            int recent_tokens = 8192;
            float alpha_val = 1.0f;
            int norm_val = 1;
            if (const char* e = std::getenv("GLIMMER_SPARSE_MIN_TOKENS")) {
                const int v = std::atoi(e);
                if (v >= 0) sparse_min_tokens = v;
            }
            if (const char* e = std::getenv("GLIMMER_SPARSE_TOKENS")) {
                const int v = std::atoi(e);
                if (v >= 1024) sparse_tokens = v;
            }
            if (const char* e = std::getenv("GLIMMER_SPARSE_SINK_TOKENS")) {
                const int v = std::atoi(e);
                if (v >= 0) sink_tokens = v;
            }
            if (const char* e = std::getenv("GLIMMER_SPARSE_RECENT_TOKENS")) {
                const int v = std::atoi(e);
                if (v >= 0) recent_tokens = v;
            }
            if (const char* e = std::getenv("GLIMMER_SPARSE_ALPHA")) {
                const float v = std::strtof(e, nullptr);
                if (std::isfinite(v)) alpha_val = std::max(0.0f, std::min(4.0f, v));
            }
            if (std::getenv("GLIMMER_SPARSE_RAW")) norm_val = 0;
            sparse_total_pages = std::max(24, sparse_tokens / 64);
            if (sparse_total_pages > max_pages_per_slot) sparse_total_pages = max_pages_per_slot;
            sparse_sink_pages = std::max(0, sink_tokens / 64);
            if (sparse_sink_pages > sparse_total_pages / 4) sparse_sink_pages = sparse_total_pages / 4;
            const int max_recent_tokens = std::max(0, sparse_total_pages - sparse_sink_pages - 16) * 64;
            sparse_recent_tokens = std::max(0, std::min(recent_tokens, max_recent_tokens));
            sparse_alpha = alpha_val;
            sparse_normalize = norm_val;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) throw std::runtime_error("strata-glimmer max_k overflow");
        max_k = (max_k + 31) & ~31;

        // 8. Dual-GPU peer access & events.
        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            if (flags.tap_pinned_override >= 0) {
                tap_pinned = (flags.tap_pinned_override != 0);
            } else {
                // Auto-enable pinned host bounce on non-P2P dual-GPU topologies (avoids ~150ms PCIe cudaMemcpyDefault stalls).
                tap_pinned = !p2p_ok;
            }
            ev_tap[0].create(0, cudaEventDisableTiming);
            ev_tap[1].create(1, cudaEventDisableTiming);
            ev_split_head.create(0, cudaEventDisableTiming);
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            if (tap_pinned && model.df_cfg.enabled && model.draft_device == 0) {
                ev_stage_h2d[0].create(0, cudaEventDisableTiming);
            }
            ev_stage_h2d[1].create(1, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_stage_res.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        }

        // 9. Allocate per-device workspaces, 32 MiB double-buffered tile unpack pool, and KV caches.
        struct VoltaTableRollbackGuard {
            DeviceWorkspace* ws_arr = nullptr;
            int n_gpus = 0;
            bool active = true;
            ~VoltaTableRollbackGuard() {
                if (!active || !ws_arr) return;
                for (int d = 0; d < n_gpus; ++d) {
                    if (ws_arr[d].volta_tables_init) {
                        tiles70::release_device_tables(d);
                        ws_arr[d].volta_tables_init = false;
                    }
                    if (ws_arr[d].volta_v70_scratch_init) {
                        v70::release_device_scratch(d);
                        ws_arr[d].volta_v70_scratch_init = false;
                    }
                }
            }
        } volta_table_guard{ws, model.num_gpus, true};
        const int tail_dev = tail_device();
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        const int batch_row_cap = paged_batch_active && use_batch_dflash
            ? std::min(64, std::max(parallel_slots * draft_block_m, parallel_slots * 16))
            : parallel_slots;
        const int batch_logit_rows = paged_batch_active
            ? batch_bucket(use_batch_dflash ? batch_row_cap : parallel_slots)
            : 0;
        max_logit_rows = std::max(solo_logit_cap, batch_logit_rows);
        h_topk_half[0].alloc(64u * 64u);
        h_topk_half[1].alloc(64u * 64u);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            w.sm_major = prop.major;
            w.sm_minor = prop.minor;
            w.sm_count = prop.multiProcessorCount;
            w.is_uma = (prop.integrated != 0);
            if (w.sm_major == 7 && w.sm_minor == 0) {
                if (tiles70::has_sm70_device_code(d)) {
                    const size_t t70_need = tiles70::split_scratch_floats_needed(
                        kMaxDraft, volta_target_blocks, volta_tiles70_warps);
                    tiles70::init_device_tables(d, t70_need);
                    w.volta_tables_init = true;
                }
                if (v70::has_sm70_device_code(d)) {
                    const size_t v70_need = v70::split_scratch_floats_needed(256, volta_target_blocks);
                    v70::init_device_scratch(d, v70_need);
                    w.volta_v70_scratch_init = true;
                }
                int max_optin_smem = 0;
                GLIMMER_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, d));
                auto sm70_attr_ok = [](auto fn) -> bool {
                    cudaFuncAttributes attr{};
                    const cudaError_t e = cudaFuncGetAttributes(&attr, fn);
                    if (e != cudaSuccess) {
                        cudaGetLastError();
                        return false;
                    }
                    return attr.binaryVersion == 70 && attr.ptxVersion == 70;
                };
                if (max_optin_smem >= kernels::prefill70::kSmemBytes &&
                    sm70_attr_ok(kernels::k_prefill_attention70<true>) &&
                    sm70_attr_ok(kernels::k_prefill_attention70<false>)) {
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_prefill_attention70<true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::prefill70::kSmemBytes));
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_prefill_attention70<false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::prefill70::kSmemBytes));
                    w.volta_prefill70_ok = true;
                }
                if (max_optin_smem >= kernels::split70::smem_bytes(8) &&
                    sm70_attr_ok(kernels::k_split_attention70<true, 8, 16, true>) &&
                    sm70_attr_ok(kernels::k_split_attention70<false, 8, 16, true>)) {
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_split_attention70<true, 8, 16, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::split70::smem_bytes(8)));
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_split_attention70<false, 8, 16, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::split70::smem_bytes(8)));
                    w.volta_split70_ok = true;
                }
            }
            if (use_kvq_tc_split && w.sm_major >= 8) {
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
            }

            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.ar_stream, cudaStreamNonBlocking));
            w.ev_pipe_h0.create(d, cudaEventDisableTiming);
            w.ev_pipe_h1.create(d, cudaEventDisableTiming);
            w.ev_pipe_done.create(d, cudaEventDisableTiming);
            w.ev_aux_in.create(d, cudaEventDisableTiming);
            w.ev_aux_out.create(d, cudaEventDisableTiming);
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            w.ev_tok_h2d.create(d, cudaEventDisableTiming);
            if (cublasCreate(&w.cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasCreate failed");
            }
            cublasSetStream(w.cublas, w.stream);
            if (cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasLtCreate failed");
            }
            w.lt_ws = w.alloc<uint8_t>(DeviceWorkspace::kLtWsBytes);

            // Dynamic tile dequantization pool (32 MiB baseline; 96-160 MiB single-shot full-matrix on Blackwell;
            // 128 MiB = 2 x 64 MiB panels on Ada sm_89 when VRAM headroom allows so FP8 prefill runs 2 tiles vs 9!).
            w.tile_deq_pool_bytes = std::max<size_t>(
                2ull * DeviceWorkspace::kTileDeqPanelBytes,
                static_cast<size_t>(plan.tile_deq_pool_bytes));
            if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && use_fp8_prefill &&
                w.tile_deq_pool_bytes < 128ull * kMiB) {
                size_t free_ada = 0, total_ada = 0;
                if (cudaMemGetInfo(&free_ada, &total_ada) == cudaSuccess && free_ada >= 2048ull * kMiB) {
                    w.tile_deq_pool_bytes = 128ull * kMiB;
                }
            }
            if (w.sm_major == 8 && w.sm_minor == 6) {
                // Expand tile dequantization pool on sm_86 to eliminate tiny 16 MiB tile launch overhead
                // (fixes dual-GPU PP2 command-queue stall and unlocks full-tile ldg8 GEMMs).
                // On 1x GPU IQ* models, keep 64 MiB so headroom R4 repacking loses zero matrices.
                bool dev_has_iq = false;
                for (const auto& lw : model.layers) {
                    if (lw.device != d) continue;
                    if (r4::repack_mode_for_qtype(lw.wffn_gate.qtype) >= 0 ||
                        r4::repack_mode_for_qtype(lw.wffn_down.qtype) >= 0 ||
                        r4::repack_mode_for_qtype(lw.wq.qtype) >= 0) {
                        dev_has_iq = true;
                        break;
                    }
                }
                const size_t target_pool = (paged_batch_active || !dev_has_iq)
                                               ? (64ull * kMiB)
                                               : ((model.num_gpus == 2) ? (256ull * kMiB) : (64ull * kMiB));
                size_t free_amp = 0, total_amp = 0;
                if (cudaMemGetInfo(&free_amp, &total_amp) == cudaSuccess) {
                    if (free_amp >= 3072ull * kMiB && w.tile_deq_pool_bytes < target_pool) {
                        w.tile_deq_pool_bytes = target_pool;
                    } else if (free_amp >= 1024ull * kMiB && w.tile_deq_pool_bytes < 64ull * kMiB) {
                        w.tile_deq_pool_bytes = 64ull * kMiB;
                    }
                }
            }
            w.tile_deq_panel_bytes = w.tile_deq_pool_bytes / 2u;
            w.tile_deq_buf = w.alloc<uint8_t>(w.tile_deq_pool_bytes);
            if ((mxfp8::available(w.sm_major, w.sm_minor) || nvfp4lt::available(w.sm_major, w.sm_minor)) &&
                use_fp8_prefill) {
                const size_t sf_bytes = std::max(
                    mxfp8::act_sf_bytes(kMaxChunk, max_k),
                    nvfp4lt::act_sf_bytes(kMaxChunk, max_k));
                if (sf_bytes > 0) {
                    w.mxfp8_act_sf = w.alloc<uint8_t>(sf_bytes);
                }
            }
            w.d_amax_u32   = w.alloc<uint32_t>(1);
            w.d_act_scale  = w.alloc<float>(1);
            if (d == 0) {
                w.d_tok_ids = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
            }

            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            // Lifetime-aliased activation arenas (Arena A: Q/K/V/gate/attn_out & FFN gate/act; Arena B: branch & FFN up)
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;
            if (tp_active) w.tp_ar_half = w.alloc<__half>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            if (model.num_gpus == 2 && d != model.draft_device && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            }

            // Shared activation quant buffer (Q8_1 / FP16 / BF16 / FP8 / NVFP4 / MXFP8)
            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const int max_k_pad64 = (max_k + 63) & ~63;
            const size_t act_scratch = std::max<size_t>({
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(__half),
                fp4tc::act_scratch_bytes(kMaxChunk, max_k_pad64),
                mxfp8::act_fp8_bytes(kMaxChunk, max_k),
                nvfp4lt::act_fp4_bytes(kMaxChunk, max_k)});
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            w.q8_1  = shared_act;
            w.x_f16 = reinterpret_cast<__half*>(shared_act);
            const size_t ffn_q8_rows = (w.sm_major >= 8) ? 64u : 3u;
            w.ffn_q8_1 = w.alloc<uint8_t>(ffn_q8_rows * ((static_cast<size_t>(I) + 31u) / 32u) * 36u);

            // Blackwell Wave-2 sm_120a bridge (strictly sm_120; excludes sm_121 GB10 and pre-Blackwell).
            if (w.sm_major == 12 && w.sm_minor == 0) {
                const int max_n_w2 = std::max({H, I, cfg.vocab_size, cfg.n_head * cfg.head_dim});
                w.sm120_w2.init(d, kMaxChunk, max_k, max_n_w2);
            }

            // Hybrid CPU+GPU FFN per-device double-buffered copy streams & private d_y_cpu[2]
            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_out_stream, cudaStreamNonBlocking));
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_in_stream, cudaStreamNonBlocking));
                w.ev_x_ready.create(d, cudaEventDisableTiming);
                w.ev_d2h_done.create(d, cudaEventDisableTiming);
                w.ev_h2d_done.create(d, cudaEventDisableTiming);
                for (int s = 0; s < 2; ++s) {
                    w.ev_h2d_slot_done[s].create(d, cudaEventDisableTiming);
                    w.ev_cpu_y_consumed[s].create(d, cudaEventDisableTiming);
                    w.ev_ffn_stage_ready[s].create(d, cudaEventDisableTiming);
                    w.ev_ffn_stage_done[s].create(d, cudaEventDisableTiming);
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                // #11340: Allocate lightweight 2x 8 MiB (fallback 2x 4 MiB) ping-pong GPU staging buffers
                // for streaming host FFN weights to GPU Tensor Cores during prefill (T >= 16).
                for (size_t try_bytes : {size_t{8u * 1024u * 1024u}, size_t{4u * 1024u * 1024u}}) {
                    void* p0 = nullptr;
                    void* p1 = nullptr;
                    if (cudaMalloc(&p0, try_bytes) == cudaSuccess &&
                        cudaMalloc(&p1, try_bytes) == cudaSuccess) {
                        w.d_ffn_stage[0] = static_cast<uint8_t*>(p0);
                        w.d_ffn_stage[1] = static_cast<uint8_t*>(p1);
                        w.ffn_stage_bytes = try_bytes;
                        break;
                    }
                    if (p0) cudaFree(p0);
                    if (p1) cudaFree(p1);
                    (void)cudaGetLastError();
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV + TC16 Split-K scratch
            const int n_head_l = local_n_head();
            const int n_kv_l = local_n_kv();
            if (use_kv_split && cfg.head_dim == 128 && n_kv_l > 0 && n_head_l == 16 * n_kv_l) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(n_head_l) *
                                    static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                w.kv_part_o_floats = n_ml * static_cast<size_t>(cfg.head_dim);
                w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
            }

            // Logits, argmax, topk16, and DFlash-2 scratch
            const bool is_tail  = (d == tail_device());
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            const int draft_sel_rows = model.df_cfg.enabled
                                           ? std::max<int>(15, parallel_slots * std::max(1, draft_block_m - 1))
                                           : 15;
            const bool split_peer = tp_active && model.num_gpus == 2 && d == 1 &&
                                    model.df_cfg.enabled && ((cfg.vocab_size & 31) == 0);
            if (is_tail || is_draft || split_peer) {
                const int lm_cols = split_peer ? (cfg.vocab_size / 2) : cfg.vocab_size;
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(lm_cols));
                const size_t topk_elems = std::max<size_t>({
                    15u * 16u * 16u,
                    static_cast<size_t>(draft_sel_rows) * 16u * 16u,
                    static_cast<size_t>(max_arg_rows) * 32u});
                w.topk_part = w.alloc<kernels::DraftCand>(topk_elems);
                w.topk_bin = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                w.topk_cnt = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                w.topk_ovf = w.alloc<uint8_t>(static_cast<size_t>(max_arg_rows));
                w.topk_cand = w.alloc<kernels::DraftCand>(
                    static_cast<size_t>(max_arg_rows) * static_cast<size_t>(kernels::kTopkCandCap));
                w.topk_out = w.alloc<kernels::DraftCand>(static_cast<size_t>(max_arg_rows) * 64u);
                w.topk_thresh = w.alloc<float>(static_cast<size_t>(std::max(max_arg_rows, draft_sel_rows)));
                if (split_peer) {
                    w.topk_part_cnt = w.alloc<uint8_t>(static_cast<size_t>(draft_sel_rows) * 16u);
                    w.split_cands = w.alloc<kernels::DraftCand>(static_cast<size_t>(draft_sel_rows) * 16u);
                    w.split_cand_cnt = w.alloc<uint8_t>(static_cast<size_t>(draft_sel_rows));
                }
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                w.topk_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows) * 64u);
                w.topk_probs = w.alloc<float>(static_cast<size_t>(max_arg_rows) * 64u);
                if (model.df_cfg.enabled && !is_draft) {
                    w.df_cands  = w.alloc<kernels::DraftCand>(static_cast<size_t>(draft_sel_rows) * 16u);
                    w.df_cand_q = w.alloc<float>(static_cast<size_t>(draft_sel_rows) * 16u);
                    w.df_ids    = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                    w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                }
            }
            if (is_draft) {
                w.topk_part_cnt = w.alloc<uint8_t>(static_cast<size_t>(draft_sel_rows) * 16u);
                const auto& dc = model.df_cfg;
                const int draft_rows = std::max<int>(kMaxDraft, parallel_slots * draft_block_m);
                w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch; // aliases Arena B
                w.df_delta = w.alloc<float>(static_cast<size_t>(draft_rows) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(static_cast<size_t>(draft_sel_rows) * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<kernels::DraftCand>(static_cast<size_t>(draft_sel_rows) * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(static_cast<size_t>(draft_sel_rows));
                w.df_cand_q = w.alloc<float>(static_cast<size_t>(draft_sel_rows) * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(1);
                w.df_d_kv_len = w.alloc<int>(1);
                w.df_d_min_pos = w.alloc<int>(1);
                w.df_slot_pos = w.alloc<int>(64);
                w.df_slot_len = w.alloc<int>(64);
                const int draft_pack_rows = std::max<int>(
                    draft_rows, paged_batch_active ? std::min(64, parallel_slots * 16) : draft_rows);
                w.df_pack = w.alloc<float>(static_cast<size_t>(draft_pack_rows) * 5u * static_cast<size_t>(H));
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_min_pos, 0);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                const size_t cache_slots = paged_batch_active ? static_cast<size_t>(parallel_slots) : 1u;
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = cache_slots * static_cast<size_t>(draft_kv_alloc_cap) *
                                         static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                }
                if (paged_batch_active && draft_archive_enabled) {
                    const size_t stage_slot_elems = static_cast<size_t>(kDraftStageRows) *
                                                    static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    const size_t stage_elems = cache_slots * stage_slot_elems;
                    w.df_stage_k.assign(static_cast<size_t>(dc.n_layers), nullptr);
                    w.df_stage_v.assign(static_cast<size_t>(dc.n_layers), nullptr);
                    for (int l = 0; l < dc.n_layers; ++l) {
                        w.df_stage_k[static_cast<size_t>(l)] = w.alloc<__half>(stage_elems);
                        w.df_stage_v[static_cast<size_t>(l)] = w.alloc<__half>(stage_elems);
                    }
                    const size_t arch_elems = static_cast<size_t>(dc.n_layers) * 2u * 16u *
                                              static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_arch_kv = w.alloc<__half>(arch_elems);
                    w.df_arch_row_pos = w.alloc<int32_t>(16u);
                }
            }

            // Allocate KV caches: either Paged Multi-Request pools (parallel_slots > 1) or Solo pools (C1).
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, n_kv_l, cfg.head_dim);
            const size_t swa_row_bytes    = kv_row_bytes_for_mode(swa_kv_mode, n_kv_l, cfg.head_dim);
            int can_map_host_kv = 0;
            (void)cudaDeviceGetAttribute(&can_map_host_kv, cudaDevAttrCanMapHostMemory, d);
            size_t host_kv_pin_rem = static_cast<size_t>(plan.pinned_kv_budget_bytes);

            if (paged_batch_active) {
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_row_bytes;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] == 0) continue;
                    w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) *
                                                   static_cast<size_t>(max_pages_per_slot));
                GLIMMER_CUDA_CHECK(cudaMemset(
                    w.d_page_tables, 0xFF,
                    static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
                w.d_slot_ids         = w.alloc<int32_t>(64);
                w.d_slot_pos         = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax     = w.alloc<int32_t>(64);
                w.d_batch_accept     = w.alloc<int32_t>(64);
                w.d_batch_draft      = w.alloc<int32_t>(64);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
            } else {
                if (d == 0) {
                    const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                        opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                    tiered_kv.configure(
                        plan.global_kv_vram_bytes,
                        plan.global_kv_ram_tier1_bytes,
                        plan.global_kv_ssd_tier2_bytes,
                        resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
                }
                w.cache_k.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_k8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));

                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (!tp_active && model.layers[l].device != d) continue;
                    const bool is_full = (cfg.sw_pattern[l] == 0);
                    const int g_idx = global_layer_idx[static_cast<size_t>(l)];
                    const bool spill_to_host = is_full && (g_idx >= kv_resident_layers) && (can_map_host_kv != 0);
                    const KvMode lkv = is_full ? global_kv_mode : swa_kv_mode;
                    const size_t rb = is_full ? global_row_bytes : swa_row_bytes;
                    const int cap = is_full ? max_ctx : target_swa_alloc_cap;
                    const size_t total_bytes = static_cast<size_t>(cap) * rb;
                    if (spill_to_host) {
                        void* pk = w.alloc_host_mapped_kv<uint8_t>(total_bytes, host_kv_pin_rem);
                        void* pv = w.alloc_host_mapped_kv<uint8_t>(total_bytes, host_kv_pin_rem);
                        if (!pk || !pv) {
                            throw std::runtime_error("Host-mapped global KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (elastic && is_full) {
                        const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * rb;
                        if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                            !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                            throw std::runtime_error("CUDA VMM elastic KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                        void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                        void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (lkv == KvMode::Fp16) {
                        const size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(n_kv_l) *
                                             static_cast<size_t>(cfg.head_dim);
                        w.cache_k[l] = w.alloc<__half>(elems);
                        w.cache_v[l] = w.alloc<__half>(elems);
                    } else {
                        w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                        w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                    }
                }
                if (elastic) {
                    bool dev_has_vmm = false;
                    size_t min_mapped = SIZE_MAX;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if ((!tp_active && model.layers[l].device != d) || cfg.sw_pattern[l] != 0) continue;
                        if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue;
                        dev_has_vmm = true;
                        min_mapped = std::min(min_mapped, std::min(w.vmm_k[l].mapped_bytes, w.vmm_v[l].mapped_bytes));
                    }
                    if (dev_has_vmm) {
                        // Commit initial VMM page-table and access updates before any stream capture or launch.
                        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                        const int dev_cap_tok = (global_row_bytes > 0)
                                                    ? std::min(max_ctx, static_cast<int>(min_mapped / global_row_bytes))
                                                    : max_ctx;
                        kv_mapped_tokens = (kv_mapped_tokens == 0) ? dev_cap_tok : std::min(kv_mapped_tokens, dev_cap_tok);
                    }
                }
            }
        }
        if (paged_batch_active) {
            const int n_kv_l = local_n_kv();
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, n_kv_l, cfg.head_dim);
            const uint64_t bytes_per_page_1layer = 2ull * 64ull * static_cast<uint64_t>(global_row_bytes);
            const int64_t max_needed_pages = static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
            int64_t avail_pages = max_needed_pages;
            for (int d = 0; d < model.num_gpus; ++d) {
                int owned_global = 0;
                for (int g = 0; g < n_global_layers; ++g) {
                    int gl = -1;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if (global_layer_idx[static_cast<size_t>(l)] == g) { gl = l; break; }
                    }
                    if (gl >= 0 && (tp_active || model.layers[static_cast<size_t>(gl)].device == d)) ++owned_global;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                if (vram_cap_override_bytes > 0) {
                    const uint64_t used_so_far = model.vram_bytes[d] + ws[d].alloc_bytes;
                    const uint64_t sim_free = (vram_cap_override_bytes > used_so_far)
                                                  ? (vram_cap_override_bytes - used_so_far) : 0ull;
                    free_b = std::min<size_t>(free_b, static_cast<size_t>(sim_free));
                }
                const uint64_t paged_reserve = std::min<uint64_t>(
                    plan.vram_safety_reserve_bytes, 256ull * kMiB);
                const uint64_t reserve_b = std::min<uint64_t>(
                    paged_reserve,
                    (free_b > 256ull * kMiB) ? (free_b - 256ull * kMiB) : 0ull);
                const uint64_t avail = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
                const uint64_t bpp = static_cast<uint64_t>(std::max(1, owned_global)) * bytes_per_page_1layer;
                const int64_t pages_d = static_cast<int64_t>(avail / std::max<uint64_t>(1ull, bpp));
                avail_pages = std::min(avail_pages, pages_d);
            }
            // Reserve the full logical pool in virtual address space but map only a small physical prefix
            // (2 MiB per buffer) up front.  Physical pages grow on demand via ensure_paged_kv_mapped(),
            // which evicts shadow R4 tiles if VRAM gets tight.  This keeps the full R4 speed on short and
            // medium sessions while still allowing the full parallel_slots x max_ctx KV pool on long ones.
            bool vmm_ok = true;
            for (int d = 0; d < model.num_gpus && vmm_ok; ++d) {
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));
                for (int l = 0; l < cfg.n_layers && vmm_ok; ++l) {
                    if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                    if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                    const size_t max_bytes = static_cast<size_t>(max_needed_pages) * 64u * global_row_bytes;
                    const size_t init_bytes = std::min<size_t>(max_bytes, 2ull << 20);
                    if (!w.vmm_k[static_cast<size_t>(l)].init(d, max_bytes, init_bytes) ||
                        !w.vmm_v[static_cast<size_t>(l)].init(d, max_bytes, init_bytes)) {
                        vmm_ok = false;
                        break;
                    }
                    w.alloc_bytes += w.vmm_k[static_cast<size_t>(l)].mapped_bytes +
                                     w.vmm_v[static_cast<size_t>(l)].mapped_bytes;
                }
            }
            int64_t initial_mapped_pages = max_needed_pages;
            if (vmm_ok) {
                for (int d = 0; d < model.num_gpus && vmm_ok; ++d) {
                    auto& w = ws[d];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                        if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                        if (!w.vmm_k[static_cast<size_t>(l)].base || !w.vmm_v[static_cast<size_t>(l)].base) {
                            vmm_ok = false;
                            break;
                        }
                        const int g = global_layer_idx[static_cast<size_t>(l)];
                        w.paged_global_k[static_cast<size_t>(g)] = reinterpret_cast<void*>(w.vmm_k[static_cast<size_t>(l)].base);
                        w.paged_global_v[static_cast<size_t>(g)] = reinterpret_cast<void*>(w.vmm_v[static_cast<size_t>(l)].base);
                        const size_t cap_bytes = std::min(w.vmm_k[static_cast<size_t>(l)].mapped_bytes,
                                                          w.vmm_v[static_cast<size_t>(l)].mapped_bytes);
                        const int64_t cap_pages = static_cast<int64_t>(cap_bytes / (64ull * global_row_bytes));
                        initial_mapped_pages = std::min(initial_mapped_pages, cap_pages);
                    }
                }
            }
            if (vmm_ok && initial_mapped_pages > 0) {
                paged_kv_vmm = true;
                paged_kv_mapped_pages = initial_mapped_pages;
                total_phys_pages = max_needed_pages;
            } else {
                // Roll back partial VMM mappings and fall back to the preallocated pool that fits today.
                for (int d = 0; d < model.num_gpus; ++d) {
                    auto& w = ws[d];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if (w.vmm_k[static_cast<size_t>(l)].base) {
                            w.alloc_bytes = (w.alloc_bytes >= w.vmm_k[static_cast<size_t>(l)].mapped_bytes)
                                                ? (w.alloc_bytes - w.vmm_k[static_cast<size_t>(l)].mapped_bytes) : 0;
                            w.vmm_k[static_cast<size_t>(l)].release();
                        }
                        if (w.vmm_v[static_cast<size_t>(l)].base) {
                            w.alloc_bytes = (w.alloc_bytes >= w.vmm_v[static_cast<size_t>(l)].mapped_bytes)
                                                ? (w.alloc_bytes - w.vmm_v[static_cast<size_t>(l)].mapped_bytes) : 0;
                            w.vmm_v[static_cast<size_t>(l)].release();
                        }
                    }
                }
                paged_kv_vmm = false;
                paged_kv_mapped_pages = 0;
                total_phys_pages = static_cast<int64_t>(std::min<int64_t>(max_needed_pages, avail_pages));
                if (total_phys_pages < parallel_slots) {
                    throw std::runtime_error(
                        "Insufficient free VRAM for paged global KV pool (need at least " +
                        std::to_string(parallel_slots) + " pages, available " +
                        std::to_string(avail_pages) + "; try --kv q4_1 or --kv-swa q8_0)");
                }
                if (total_phys_pages < max_pages_per_slot) {
                    std::fprintf(stderr, "[glimmer] warning: paged KV pool %lld pages < one slot max %d pages; per-slot context capped at %lld tokens\n",
                                 static_cast<long long>(total_phys_pages), max_pages_per_slot,
                                 static_cast<long long>(total_phys_pages) * 64ll);
                }
            }
            kv_resident_layers = n_global_layers;
            kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot, 64);
            if (!paged_kv_vmm) {
                const size_t pool_layer_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_row_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    int gl = -1;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if (global_layer_idx[static_cast<size_t>(l)] == g) { gl = l; break; }
                    }
                    for (int d = 0; d < model.num_gpus; ++d) {
                        if (!tp_active && gl >= 0 && model.layers[static_cast<size_t>(gl)].device != d) continue;
                        auto& w = ws[d];
                        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                        w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                        w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                    }
                }
            }
            const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
            const uint64_t total_pool_bytes =
                static_cast<uint64_t>(total_phys_pages) * static_cast<uint64_t>(n_global_layers) * bytes_per_page_1layer;
            tiered_kv.configure(total_pool_bytes, 0, plan.global_kv_ssd_tier2_bytes,
                                resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
            if (paged_kv_vmm) {
                const uint64_t mapped_pool_bytes =
                    static_cast<uint64_t>(paged_kv_mapped_pages) * static_cast<uint64_t>(n_global_layers) * bytes_per_page_1layer;
                std::fprintf(stderr, "[glimmer] paged pool: pages=%lld (lazy VMM: %.0f mapped / %.0f max MiB global KV), per-slot max=%d tokens\n",
                             static_cast<long long>(total_phys_pages),
                             static_cast<double>(mapped_pool_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(total_pool_bytes) / (1024.0 * 1024.0),
                             max_pages_per_slot * 64);
            } else {
                std::fprintf(stderr, "[glimmer] paged pool: pages=%lld (%.0f MiB global KV), per-slot max=%d tokens\n",
                             static_cast<long long>(total_phys_pages),
                             static_cast<double>(total_pool_bytes) / (1024.0 * 1024.0),
                             max_pages_per_slot * 64);
            }
            if (sparse_attn_enabled && n_global_layers > 0 &&
                global_kv_mode == KvMode::Q4_1 && local_n_kv() == 1) {
                const size_t per_layer_elems = static_cast<size_t>(total_phys_pages) * 128u;
                for (int d = 0; d < model.num_gpus; ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    auto& w = ws[d];
                    w.sparse_page_bounds = w.alloc<uint32_t>(
                        static_cast<size_t>(n_global_layers) * per_layer_elems);
                    w.sparse_scores = w.alloc<uint32_t>(
                        static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot));
                    w.sparse_pages = w.alloc<int32_t>(
                        static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot));
                    w.sparse_counts = w.alloc<int32_t>(static_cast<size_t>(parallel_slots));
                    GLIMMER_CUDA_CHECK(cudaMemsetAsync(
                        w.sparse_counts, 0, static_cast<size_t>(parallel_slots) * sizeof(int32_t), w.stream));
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                sparse_ready = true;
                const double bounds_mib = static_cast<double>(
                    static_cast<size_t>(n_global_layers) * per_layer_elems * sizeof(uint32_t)) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                             "[glimmer] sparse global attention: budget=%d pages (sink=%d recent=%d tok), alpha=%.2f norm=%d, min_ctx=%d, bounds=%.0f MiB/GPU\n",
                             sparse_total_pages, sparse_sink_pages, sparse_recent_tokens,
                             sparse_alpha, sparse_normalize, sparse_min_tokens, bounds_mib);
            } else {
                sparse_attn_enabled = false;
                sparse_ready = false;
            }
        }
        if (draft_archive_enabled && paged_batch_active && sparse_ready) {
            const auto& dc = model.df_cfg;
            const size_t kvdim = static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
            const size_t row_bytes = static_cast<size_t>(dc.n_layers) * 2u * kvdim * sizeof(__half);
            h_arch_chunk.alloc(static_cast<size_t>(dc.n_layers) * 2u * 16u * kvdim);
            h_arch_pos.alloc(16u);
            h_sparse_pages.alloc(static_cast<size_t>(parallel_slots) * static_cast<size_t>(std::max(1, max_pages_per_slot)));
            h_sparse_counts.alloc(static_cast<size_t>(parallel_slots));
            h_stage_upload.alloc(static_cast<size_t>(parallel_slots) * static_cast<size_t>(kDraftStageRows) * row_bytes);
            std::fprintf(stderr,
                         "[glimmer] hidraft enabled: stride=%d stage_rows=%d(max=%d) page_tokens=%d refresh=%d mode=%d row_bytes=%zu "
                         "stage_upload=%.1f MiB sparse_pages=%.1f KiB\n",
                         kDraftSampleStride, kDraftStageRows, hidraft_max_rows, kDraftArchivePageTokens,
                         hidraft_refresh, hidraft_mode, row_bytes,
                         static_cast<double>(parallel_slots * kDraftStageRows * row_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(parallel_slots * max_pages_per_slot * 4) / 1024.0);
        } else if (draft_archive_enabled) {
            draft_archive_enabled = false;
        }
        if (elastic && !paged_batch_active && kv_mapped_tokens == 0) {
            kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);
        }

        // 10. Host pinned I/O buffers & zero-copy host-mapped embedding registration.
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_tok_ids.alloc(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
        h_out_ids.alloc(static_cast<size_t>(std::max(kMaxSoloVerify, 64)));
        h_out_acc.alloc(static_cast<size_t>(kMaxSoloVerify));
        {
            if (embed_qtype_gpu_supported(model.tok_embd.qtype, cfg.n_embd) && !model.tok_embd.data.empty()) {
                int can_map = 0;
                if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && can_map) {
                    void* host_ptr = const_cast<uint8_t*>(model.tok_embd.data.data());
                    const size_t host_bytes = model.tok_embd.data.size();
                    cudaError_t reg_err = cudaHostRegister(
                        host_ptr, host_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                    if (reg_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        reg_err = cudaHostRegister(host_ptr, host_bytes, cudaHostRegisterMapped);
                    }
                    if (reg_err == cudaSuccess) {
                        void* dev_ptr = nullptr;
                        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr != nullptr) {
                            d_emb_table = dev_ptr;
                            emb_table_registered = true;
                        } else {
                            (void)cudaGetLastError();
                            (void)cudaHostUnregister(host_ptr);
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (paged_batch_active) {
            h_slot_ids.alloc(64);
            h_slot_pos.alloc(64);
            h_batch_tokens.alloc(64);
            h_prefill_slot_ids.resize(static_cast<size_t>(kMaxChunk));
            h_prefill_slot_pos.resize(static_cast<size_t>(kMaxChunk));
        }
        if (model.df_cfg.enabled) {
            h_df_anchor.alloc(1);
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        h_ids.resize(static_cast<size_t>(kMaxSoloVerify));
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
        }

        // Enable PDL (Programmatic Dependent Launch) on Hopper / Blackwell (sm_90+).
        {
            bool all_sm90 = true;
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].sm_major < 9) all_sm90 = false;
            }
            strata::glimmer::pdl::set_enabled(all_sm90);
        }

        // 10a. Load-time zero-overhead NVFP4 (qtype=40) pre-repack to cuBLASLt layout on Blackwell (SM120/SM121).
        repack_model_nvfp4_weights_blackwell();

        // 10-tp. Task 20 Dual-Blackwell Fused AllReduce channel + fallback bounce buffers.
        if (tp_active) {
            (void)tp_ar.init(0, 1, 128);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_tp_ar[0].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            h_tp_ar[1].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            h_tp_ar_h[0].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            h_tp_ar_h[1].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            if (tp_ar_fp16 && model.num_gpus == 2) {
                ar_max_elems = static_cast<size_t>(std::min(kMaxChunk, 64)) * static_cast<size_t>(H);
                bool map_ok = true;
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_ar_flags),
                                  2u * 2u * static_cast<size_t>(kTpArMaxBlocks) * sizeof(uint32_t),
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    (void)cudaGetLastError();
                    h_ar_flags = nullptr;
                    map_ok = false;
                }
                if (map_ok && cudaHostAlloc(reinterpret_cast<void**>(&h_ar_mapped),
                                            2u * 2u * ar_max_elems * sizeof(__half),
                                            cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    (void)cudaGetLastError();
                    h_ar_mapped = nullptr;
                    map_ok = false;
                }
                if (map_ok) {
                    std::memset(h_ar_flags, 0, 2u * 2u * static_cast<size_t>(kTpArMaxBlocks) * sizeof(uint32_t));
                    for (int g = 0; g < 2 && map_ok; ++g) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(g));
                        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ar_flags[g]), h_ar_flags, 0) != cudaSuccess) {
                            (void)cudaGetLastError();
                            map_ok = false;
                            break;
                        }
                        for (int slot = 0; slot < 2; ++slot) {
                            __half* hp = h_ar_mapped + (static_cast<size_t>(slot) * 2u + static_cast<size_t>(g)) * ar_max_elems;
                            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ar_buf[slot][g]), hp, 0) != cudaSuccess) {
                                (void)cudaGetLastError();
                                map_ok = false;
                                break;
                            }
                            __half* hp_peer = h_ar_mapped + (static_cast<size_t>(slot) * 2u + static_cast<size_t>(1 - g)) * ar_max_elems;
                            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ar_peer[slot][g]), hp_peer, 0) != cudaSuccess) {
                                (void)cudaGetLastError();
                                map_ok = false;
                                break;
                            }
                        }
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                }
                tp_ar_gpu = map_ok;
                if (tp_ar_gpu) {
                    const int Hcfg = model.cfg.n_embd;
                    int wide_half = Hcfg / 2;
                    const int dn0 = ((Hcfg * 3 / 4) / 64) * 64;
                    if (dn0 > 64 && Hcfg - dn0 >= 64 && (Hcfg % 128) == 0) wide_half = dn0;
                    const size_t pipe_elems = static_cast<size_t>(16) * static_cast<size_t>(Hcfg > 0 ? wide_half : 0);
                    if (pipe_elems > 0) {
                        for (int g = 0; g < 2; ++g) {
                            GLIMMER_CUDA_CHECK(cudaSetDevice(g));
                            ws[g].pipe_tmp[0] = ws[g].alloc<float>(pipe_elems);
                            ws[g].pipe_tmp[1] = ws[g].alloc<float>(pipe_elems);
                        }
                        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    }
                    std::fprintf(stderr, "[glimmer] GPU FP16 allreduce enabled (mapped host ring, %.1f MiB pinned, %d blocks)\n",
                                 static_cast<double>(4u * ar_max_elems * sizeof(__half)) / (1024.0 * 1024.0),
                                 kTpArMaxBlocks);
                }
            }
        }

        // 10-hm. Task 18c Opt-in Head-Major FP16 Global KV (`STRATA_GLIMMER_KV_HEADMAJOR=1`) -> `launch_gqa128_fp16`.
        {
            const char* hm_env = std::getenv("STRATA_GLIMMER_KV_HEADMAJOR");
            const bool want_hm = (hm_env != nullptr && std::atoi(hm_env) != 0);
            if (want_hm && !paged_batch_active && !elastic && global_kv_mode == KvMode::Fp16 &&
                ws[0].sm120_w2.has(sm120w2::kGqa128Fp16) &&
                (model.num_gpus == 1 || ws[1].sm120_w2.has(sm120w2::kGqa128Fp16))) {
                kv_headmajor_fp16 = true;
                std::fprintf(stderr, "[glimmer] sm120_gqa128_fp16 head-major global KV enabled (max_ctx=%d, n_kv_local=%d)\n",
                             max_ctx, local_n_kv());
            }
        }

        // 10b. Universal exact 2-stage bit-plane LM head (built after weights + KV + draft so headroom is exact).
        {
            const int lm_dev = tail_device();
            if (plan.enable_bitplane_head &&
                model.output_weight.d_ptr != nullptr &&
                !model.output_weight.packed &&
                bphead::available(ws[lm_dev].sm_major, ws[lm_dev].sm_minor) &&
                bphead::supports_qtype(model.output_weight.qtype) &&
                bphead::is_beneficial_for_qtype(model.output_weight.qtype)) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(lm_dev));
                if (bp_head.build(model.output_weight.qtype, model.output_weight.d_ptr,
                                  cfg.n_embd, cfg.vocab_size, model.output_weight.nvfp4_scale,
                                  (1536ull << 20), ws[lm_dev].stream)) {
                    use_bitplane_head = true;
                    ws[lm_dev].alloc_bytes += bp_head.bytes();
                    std::fprintf(stderr, "[glimmer] bitplane_head=1 (%.1f MiB)\n",
                                 static_cast<double>(bp_head.bytes()) / (1024.0 * 1024.0));
                }
            }
        }

        // 10b2. Load-time zero-overhead sm_86 in-place 16-row MMA-tiled repack for Q4_K / Q6_K (0 extra VRAM).
        repack_model_tiled_sm86();

        // 10c. Automatic lossless VRAM-headroom IQ* -> R4 TC-tile repacking (zero env vars, dynamically evictable).
        repack_model_iq_headroom(plan.arch);

        // 10d. Optional draft TP2 (attention replicated, FFN tensor-parallel across both GPUs).
        if (use_batch_dflash && paged_batch_active && model.num_gpus == 2 &&
            model.df_cfg.enabled && model.draft_device == 0 && !draft_archive_enabled) {
            const char* no_dtp2 = std::getenv("GLIMMER_NO_DRAFT_TP2");
            if (!(no_dtp2 && std::atoi(no_dtp2) != 0)) {
                setup_draft_tp2();
            }
        }

        // 11. Populate EngineRuntimeInfo diagnostic summary.
        rt_info.arch_class = glimmer_arch_name(plan.arch);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
        rt_info.draft_ring_cap = draft_kv_ring_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.df_cfg.enabled && model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = use_fp8_prefill;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.tp_active = tp_active;
        rt_info.kv_headmajor_fp16 = kv_headmajor_fp16;
        rt_info.slot_cache_mib = opts.slot_cache_mib;
        rt_info.kv_tier2_ssd_bytes = tiered_kv.budget(KvTier::Tier2Ssd);
        rt_info.kv_spill_dir = tiered_kv.spill_dir();
        rt_info.host_ffn_bytes = host_ffn_bytes;
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        std::fprintf(stderr,
                     "[glimmer] ready: arch=%s kv_global=%s(res=%d/%d,host_mib=%.1f,hm=%d,ssd_tier2_mib=%.1f,spill=%d) kv_swa=%s ctx=%d parallel=%d chunk=%d swa_ring=%d "
                     "draft=%d(host_sel=%d,ring=%d) suffix=%d fp8_pf=%d nvfp4_pf=%d tile_mib=%zu bp_head=%d gpu_emb=%d cpu_ffn=%d/%d paged_pages=%lld tp=%d(ar=%s) slot_cache_mib=%d\n",
                     rt_info.arch_class.c_str(), rt_info.global_kv_name.c_str(),
                     kv_resident_layers, n_global_layers,
                     static_cast<double>(ws[0].host_kv_bytes + (model.num_gpus > 1 ? ws[1].host_kv_bytes : 0u)) / (1024.0 * 1024.0),
                     kv_headmajor_fp16 ? 1 : 0,
                     static_cast<double>(rt_info.kv_tier2_ssd_bytes) / (1024.0 * 1024.0),
                     tiered_kv.ssd_spill_active() ? 1 : 0,
                     rt_info.swa_kv_name.c_str(),
                     rt_info.max_context, rt_info.batch_slots, kMaxChunk, rt_info.swa_ring_cap,
                     rt_info.dflash_loaded ? 1 : 0, rt_info.host_selector_active ? 1 : 0,
                     rt_info.draft_ring_cap, rt_info.suffix_enabled ? 1 : 0,
                     rt_info.fp8_prefill_active ? 1 : 0, use_nvfp4_prefill ? 1 : 0,
                     ws[0].tile_deq_pool_bytes / (1024u * 1024u), use_bitplane_head ? 1 : 0,
                     can_gpu_embed() ? 1 : 0, rt_info.cpu_ffn_layers_split,
                     rt_info.total_cpu_ffn_groups, static_cast<long long>(total_phys_pages),
                     tp_active ? 1 : 0, tp_ar.transport_name(), rt_info.slot_cache_mib);
        // 12. Pre-build CUDA Conditional Graph Speculative Loop once at load() so the first request
        //     gets zero capture/instantiation overhead inside decode_s.
        if (condloop::available() && model.df_cfg.enabled && !has_cpu_ffn &&
            !model.selector_on_host && can_gpu_embed() && model.num_gpus == 1 &&
            !paged_batch_active && !kv_headmajor_fp16 && !prof_ops && !prof_rounds &&
            std::min(draft_offer_k + 1, model.df_cfg.block_size) == condloop::kBlockSize &&
            condloop::draft_ring_cap_valid(draft_kv_ring_cap, draft_sw_win, max_ctx) &&
            max_ctx >= condloop::kBlockSize + 2) {
            cond_loop_tried = true;
            auto& tw = ws[0];
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            ensure_kv_mapped(condloop::kBlockSize + 2);
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.d_tok_ids, 0, sizeof(int32_t) * condloop::kBlockSize, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_ids, 0, sizeof(int32_t) * condloop::kBlockSize, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_anchor, 0, sizeof(int32_t), tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(
                tw.taps, 0, static_cast<size_t>(condloop::kBlockSize) * 5u * static_cast<size_t>(cfg.n_embd) * sizeof(float),
                tw.stream));
            kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.d_pos, 0);
            kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.df_d_kv_len, 1);
            // Warm up each body once to populate cuBLASLt/kernel caches before graph capture.
            ingest_draft_taps_body(condloop::kBlockSize);
            draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
            target_verify16_body_gpu();
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

            condloop::CondLoopCaptureBindings cb{};
            cb.device = 0;
            cb.d_pos = tw.d_pos;
            cb.d_tap_pos = tw.d_pos;
            cb.d_df_kv_len = tw.df_d_kv_len;
            cb.d_anchor_id = tw.df_anchor;
            cb.d_df_ids = tw.df_ids;
            cb.d_tok_ids = tw.d_tok_ids;
            cb.d_argmax_ids = tw.argmax_ids;
            cb.draft_kv_ring_cap = draft_kv_ring_cap;
            cb.draft_sw_win = draft_sw_win;
            cb.max_ctx = max_ctx;

            auto emit_draft = [&]() {
                draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
            };
            auto emit_verify = [&]() {
                target_verify16_body_gpu();
            };
            auto emit_tap_ingest = [&]() {
                ingest_draft_taps_body(condloop::kBlockSize);
            };

            const bool prev_pdl = strata::glimmer::pdl::is_enabled();
            bool used_pdl = prev_pdl;
            std::string cerr;
            bool ok = cond_loop.build_from_capture(
                cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr);
            if (!ok && prev_pdl) {
                strata::glimmer::pdl::set_enabled(false);
                std::string cerr2;
                ok = cond_loop.build_from_capture(
                    cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr2);
                strata::glimmer::pdl::set_enabled(prev_pdl);
                if (ok) {
                    used_pdl = false;
                } else {
                    cerr += " | retry(pdl=0): " + cerr2;
                }
            }
            tw.q8_1_valid = false;
            tw.x_f16_fmt = ActBufFormat::Invalid;
            if (ok) {
                std::fprintf(stderr, "[glimmer] cond_loop ready (pdl=%d)\n", used_pdl ? 1 : 0);
            } else {
                std::fprintf(stderr, "[glimmer] cond_loop build skipped: %s\n", cerr.c_str());
            }
        }

        // 12b. Ada sm_89 init-time solo CUDA Graph pre-capture (zero first-request capture tax!).
        prewarm_solo_graphs_ada();
        volta_table_guard.active = false;
    }

    ~Impl() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
            if (ws[d].copy_out_stream) cudaStreamSynchronize(ws[d].copy_out_stream);
            if (ws[d].copy_in_stream) cudaStreamSynchronize(ws[d].copy_in_stream);
        }
        cudaSetDevice(0);
        cond_loop.reset();
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        if (graph_tap_ingest16) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_tap_ingest16);
            graph_tap_ingest16 = nullptr;
            cudaSetDevice(0);
        }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
        }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
        }
        h_df_anchor.reset();
        if (d_pen_rows || d_pen_ids || d_pen_cnts || d_pen_rep || d_pen_freq || d_pen_pres) {
            cudaSetDevice(tail_device());
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids)  { cudaFree(d_pen_ids);  d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            if (d_pen_rep)  { cudaFree(d_pen_rep);  d_pen_rep = nullptr; }
            if (d_pen_freq) { cudaFree(d_pen_freq); d_pen_freq = nullptr; }
            if (d_pen_pres) { cudaFree(d_pen_pres); d_pen_pres = nullptr; }
            pen_cap = 0;
            pen_param_cap = 0;
        }
        host_ffn_pool.reset();
        evict_all_repacked();
        for (int d = 0; d < model.num_gpus; ++d) {
            if (ws[d].volta_tables_init) {
                tiles70::release_device_tables(d);
                ws[d].volta_tables_init = false;
            }
            if (ws[d].volta_v70_scratch_init) {
                v70::release_device_scratch(d);
                ws[d].volta_v70_scratch_init = false;
            }
        }
        bp_head.reset();
        ev_op0.reset();
        ev_op1.reset();
        ev_tap[0].reset();
        ev_tap[1].reset();
        ev_tap_done.reset();
        ev_draft_out.reset();
        ev_stage_h2d[0].reset();
        ev_stage_h2d[1].reset();
        ev_split_head.reset();
        stage_h2d_dev = -1;
        stage_h2d_pending = false;
        if (emb_table_registered && !model.tok_embd.data.empty()) {
            cudaHostUnregister(const_cast<uint8_t*>(model.tok_embd.data.data()));
            emb_table_registered = false;
            d_emb_table = nullptr;
        }
        h_tok_ids.reset();
        h_emb.reset();
        h_batch_logits.reset();
        h_batch_logits_cap = 0;
        h_out_ids.reset();
        h_out_acc.reset();
        h_stage_res.reset();
        tp_ar.release();
        h_tp_ar[0].reset();
        h_tp_ar[1].reset();
        if (h_ar_flags != nullptr) {
            cudaFreeHost(h_ar_flags);
            h_ar_flags = nullptr;
        }
        if (h_ar_mapped != nullptr) {
            cudaFreeHost(h_ar_mapped);
            h_ar_mapped = nullptr;
        }
        h_slot_ids.reset();
        h_slot_pos.reset();
        h_batch_tokens.reset();
        h_df_cands.reset();
        h_df_cand_cnt.reset();
        h_df_cands_hi.reset();
        h_df_cand_cnt_hi.reset();
        h_q8_stage.reset();
        h_topk_half[0].reset();
        h_topk_half[1].reset();
        h_df_gate.reset();
        h_df_ids_sel.reset();
        h_df_cand_q_sel.reset();
        h_df_slot_pos.reset();
        h_df_slot_len.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    // ---- Load-Time Zero-Overhead Blackwell NVFP4 (qtype=40) Pre-Repack ----

    void repack_model_nvfp4_weights_blackwell() {
        if (!use_fp8_prefill) return;
        const double t0 = now_sec();
        int repacked_count = 0;
        size_t total_new_bytes = 0;
        int64_t total_delta_bytes = 0;
        const void* old_out_ptr = model.output_weight.d_ptr;

        auto repack_one = [&](GpuMatrix& mat) {
            if (mat.qtype != 40 || mat.d_ptr == nullptr || !mat.owns_mem || mat.nvfp4_prepacked) return;
            if (mat.n_in < 64 || (mat.n_in & 63) != 0 || (mat.n_out & 15) != 0) return;
            const int d = mat.device;
            if (d < 0 || d >= model.num_gpus) return;
            auto& w = ws[d];
            if (!nvfp4lt::available(w.sm_major, w.sm_minor) || w.mxfp8_act_sf == nullptr) return;

            const int N = mat.n_out;
            const int K = mat.n_in;
            const int kb16_pad = ((K >> 4) + 3) & ~3;
            const size_t fp4_b = nvfp4lt::detail::align256(static_cast<size_t>(N) * static_cast<size_t>(K >> 1));
            const size_t sf_b = nvfp4lt::detail::align256(
                static_cast<size_t>((N + 127) & ~127) * static_cast<size_t>(kb16_pad));
            const size_t new_bytes = fp4_b + sf_b;

            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* new_buf = nullptr;
            if (cudaMalloc(&new_buf, new_bytes) != cudaSuccess || new_buf == nullptr) {
                (void)cudaGetLastError();
                return;
            }
            uint8_t* new_fp4 = new_buf;
            uint8_t* new_sf = new_buf + fp4_b;
            const bool ok = nvfp4lt::repack_nvfp4_tile_to_lt(
                mat.d_ptr, 0, N, K, new_fp4, new_sf, w.stream);
            if (!ok || cudaStreamSynchronize(w.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_buf);
                return;
            }

            void* old_ptr = mat.d_ptr;
            const size_t old_bytes = mat.bytes;
            model.replace_gpu_alloc(d, old_ptr, new_buf, old_bytes, new_bytes);
            mat.d_ptr = new_fp4;
            mat.d_nvfp4_fp4 = new_fp4;
            mat.d_nvfp4_sf = new_sf;
            mat.nvfp4_kb16_pad = kb16_pad;
            mat.nvfp4_prepacked = true;
            mat.bytes = new_bytes;

            ++repacked_count;
            total_new_bytes += new_bytes;
            total_delta_bytes += static_cast<int64_t>(new_bytes) - static_cast<int64_t>(old_bytes);
        };

        for (auto& lw : model.layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        for (auto& lw : model.tp_peer_layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        repack_one(model.output_weight);
        if (model.output_weight_draft.d_ptr == old_out_ptr && !model.output_weight_draft.owns_mem &&
            model.output_weight.nvfp4_prepacked) {
            model.output_weight_draft.d_ptr = model.output_weight.d_ptr;
            model.output_weight_draft.d_nvfp4_fp4 = model.output_weight.d_nvfp4_fp4;
            model.output_weight_draft.d_nvfp4_sf = model.output_weight.d_nvfp4_sf;
            model.output_weight_draft.nvfp4_kb16_pad = model.output_weight.nvfp4_kb16_pad;
            model.output_weight_draft.nvfp4_prepacked = true;
            model.output_weight_draft.bytes = model.output_weight.bytes;
        } else {
            repack_one(model.output_weight_draft);
        }
        if (model.df_cfg.enabled) {
            repack_one(model.df_fc);
            repack_one(model.df_sel_hidden);
            for (auto& dl : model.df_layers) {
                repack_one(dl.wq);
                repack_one(dl.wk);
                repack_one(dl.wv);
                repack_one(dl.wo);
                repack_one(dl.wffn_gate);
                repack_one(dl.wffn_up);
                repack_one(dl.wffn_down);
                repack_one(dl.attn_conv_proj);
                repack_one(dl.ffn_conv_proj);
            }
        }

        if (repacked_count > 0) {
            std::fprintf(stderr,
                         "[glimmer] nvfp4_prepack: %d matrices (%.2f GiB, delta=%+.1f MiB) in %.0f ms\n",
                         repacked_count,
                         static_cast<double>(total_new_bytes) / (1024.0 * 1024.0 * 1024.0),
                         static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Load-Time Zero-Overhead Ampere sm_86 16-Row MMA-Tiled Q4_K / Q6_K Repack ----

    void repack_model_tiled_sm86() {
        if (flags.disable_sm86_tiled) return;

        bool any_sm86 = false;
        for (int d = 0; d < model.num_gpus; ++d) {
            if (ws[d].sm_major == 8 && ws[d].sm_minor == 6) any_sm86 = true;
        }
        if (!any_sm86) return;

        const double t0 = now_sec();
        int cnt[8] = {};
        size_t total_bytes = 0;
        const void* old_out_ptr = model.output_weight.d_ptr;

        auto repack_one = [&](GpuMatrix& mat) {
            if (mat.d_ptr == nullptr || !mat.owns_mem || mat.packed || mat.nvfp4_prepacked) return;
            if (mat.d_repack != nullptr || mat.sm86_tiled_kind != tiled86::kNone) return;
            const int kind = tiled86::tiled_kind_for_qtype(mat.qtype);
            if (!tiled86::is_inplace_tiled(kind)) return;
            if (mat.n_in < 256 || (mat.n_in & 255) != 0 || mat.n_out < 16 || (mat.n_out & 15) != 0) return;
            const int d = mat.device;
            if (d < 0 || d >= model.num_gpus) return;
            auto& w = ws[d];
            if (!(w.sm_major == 8 && w.sm_minor == 6)) return;

            const int N = mat.n_out;
            const int K = mat.n_in;
            const size_t chunk_sz = tiled86::tiled_chunk_bytes(kind);
            const size_t new_bytes = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * chunk_sz;
            if (new_bytes != mat.bytes) return; // exact 0-byte overhead invariant

            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            void* new_buf = nullptr;
            if (cudaMalloc(&new_buf, new_bytes) != cudaSuccess || new_buf == nullptr) {
                (void)cudaGetLastError();
                return;
            }
            const bool ok = tiled86::launch_repack_to_tiled(kind, mat.d_ptr, new_buf, K, N, w.stream);
            if (!ok || cudaStreamSynchronize(w.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_buf);
                return;
            }

            void* old_ptr = mat.d_ptr;
            model.replace_gpu_alloc(d, old_ptr, new_buf, mat.bytes, new_bytes);
            mat.d_ptr = new_buf;
            mat.sm86_tiled_kind = kind;
            ++cnt[kind];
            total_bytes += new_bytes;
        };

        for (auto& lw : model.layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        // Keep output_weight raw if BitplaneHead Stage 2 reads raw GGUF blocks from it.
        if (!use_bitplane_head) {
            repack_one(model.output_weight);
            if (model.output_weight_draft.d_ptr == old_out_ptr && !model.output_weight_draft.owns_mem &&
                model.output_weight.sm86_tiled_kind != tiled86::kNone) {
                model.output_weight_draft.d_ptr = model.output_weight.d_ptr;
                model.output_weight_draft.sm86_tiled_kind = model.output_weight.sm86_tiled_kind;
                model.output_weight_draft.bytes = model.output_weight.bytes;
            } else {
                repack_one(model.output_weight_draft);
            }
        }
        if (model.df_cfg.enabled) {
            repack_one(model.df_fc);
            repack_one(model.df_sel_hidden);
            for (auto& dl : model.df_layers) {
                repack_one(dl.wq);
                repack_one(dl.wk);
                repack_one(dl.wv);
                repack_one(dl.wo);
                repack_one(dl.wffn_gate);
                repack_one(dl.wffn_up);
                repack_one(dl.wffn_down);
                repack_one(dl.attn_conv_proj);
                repack_one(dl.ffn_conv_proj);
            }
        }

        const int ntot = cnt[tiled86::kQ4K] + cnt[tiled86::kQ6K] + cnt[tiled86::kQ3K] + cnt[tiled86::kQ2K] + cnt[tiled86::kIQ4XS];
        if (ntot > 0) {
            std::fprintf(stderr,
                         "[glimmer] sm86_tiled: %d Q4_K + %d Q6_K + %d Q3_K + %d Q2_K + %d IQ4_XS (%.2f GiB, +0.0 MiB) in %.0f ms\n",
                         cnt[tiled86::kQ4K], cnt[tiled86::kQ6K], cnt[tiled86::kQ3K], cnt[tiled86::kQ2K], cnt[tiled86::kIQ4XS],
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Automatic Lossless VRAM-Headroom IQ* -> R4 TC-Tile Repacking & Dynamic Eviction ----

    void invalidate_target_cuda_graphs() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
        }
        cudaSetDevice(0);
        cond_loop.reset();
        cond_loop_tried = false;
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
            graph_greedy_no_taps_state[i] = 0;
            graph_greedy_taps_state[i] = 0;
            graph_raw_no_taps_state[i] = 0;
            graph_raw_taps_state[i] = 0;
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
            graph_batch_greedy_state[i] = 0;
            graph_batch_raw_state[i] = 0;
        }
    }

    void evict_all_repacked() {
        if (repacked_entries.empty()) return;
        for (auto& e : repacked_entries) {
            if (e.mat && e.mat->d_repack) {
                cudaSetDevice(e.dev);
                cudaFree(e.mat->d_repack);
                if (ws[e.dev].alloc_bytes >= e.bytes) ws[e.dev].alloc_bytes -= e.bytes;
                else ws[e.dev].alloc_bytes = 0;
                e.mat->d_repack = nullptr;
                e.mat->repack_bytes = 0;
                e.mat->repack_mode = r4::R4_NONE;
                if (e.mat->sm86_tiled_kind == tiled86::kR4) e.mat->sm86_tiled_kind = tiled86::kNone;
            }
        }
        repacked_entries.clear();
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        cudaSetDevice(0);
    }

    size_t evict_repacked_for_bytes(int dev, size_t need_bytes) {
        if (repacked_entries.empty() || need_bytes == 0) return 0;
        size_t freed = 0;
        int evicted = 0;
        // Evict lowest-priority shadow tiles first (repacked_entries is sorted highest->lowest priority).
        for (int i = static_cast<int>(repacked_entries.size()) - 1; i >= 0 && freed < need_bytes; --i) {
            auto& e = repacked_entries[static_cast<size_t>(i)];
            if (e.dev != dev || !e.mat || !e.mat->d_repack) continue;
            if (evicted == 0) {
                invalidate_target_cuda_graphs();
            }
            cudaSetDevice(dev);
            cudaFree(e.mat->d_repack);
            e.mat->d_repack = nullptr;
            e.mat->repack_bytes = 0;
            e.mat->repack_mode = r4::R4_NONE;
            if (e.mat->sm86_tiled_kind == tiled86::kR4) e.mat->sm86_tiled_kind = tiled86::kNone;
            if (ws[dev].alloc_bytes >= e.bytes) ws[dev].alloc_bytes -= e.bytes;
            else ws[dev].alloc_bytes = 0;
            size_t restored = 0;
            if (e.mat->d_ptr == nullptr && e.mat->host_raw_backup && !e.mat->host_raw_backup->empty()) {
                const size_t raw_b = e.mat->host_raw_backup->size();
                void* d_raw = nullptr;
                if (cudaMalloc(&d_raw, raw_b) == cudaSuccess && d_raw != nullptr) {
                    if (cudaMemcpy(d_raw, e.mat->host_raw_backup->data(), raw_b,
                                   cudaMemcpyHostToDevice) == cudaSuccess) {
                        e.mat->d_ptr = d_raw;
                        e.mat->owns_mem = true;
                        e.mat->bytes = raw_b;
                        model.vram_bytes[dev] += raw_b;
                        restored = raw_b;
                        e.mat->host_raw_backup.reset();
                    } else {
                        (void)cudaGetLastError();
                        cudaFree(d_raw);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            freed += (e.bytes > restored) ? (e.bytes - restored) : 0;
            ++evicted;
            repacked_entries.erase(repacked_entries.begin() + i);
        }
        if (evicted > 0) {
            rt_info.vram_bytes[dev] = model.vram_bytes[dev] + ws[dev].alloc_bytes;
            std::fprintf(stderr, "[glimmer] iq_repack evicted %d shadow matrices (%.1f MiB freed on dev %d for KV growth)\n",
                         evicted, static_cast<double>(freed) / (1024.0 * 1024.0), dev);
            cudaSetDevice(0);
        }
        return freed;
    }

    static inline const void* r4_tiled_ptr(const GpuMatrix& m) noexcept {
        if (m.sm86_tiled_kind != tiled86::kR4 || m.repack_mode < 0) return nullptr;
        return m.d_repack ? m.d_repack : m.d_ptr;
    }

    static inline bool d_ptr_is_tiled(const GpuMatrix& m) noexcept {
        return tiled86::is_inplace_tiled(m.sm86_tiled_kind) ||
               (m.sm86_tiled_kind == tiled86::kR4 && m.d_repack == nullptr);
    }

    void repack_model_iq_headroom(GlimmerArchClass arch) {
        if (flags.disable_iq_repack) return;
        // Per-architecture separation:
        // - GB10 (273 GB/s LPDDR5X UMA) is strictly DRAM-bandwidth-bound so compact 2.1-2.5 bpw IQ* beats 4.5 bpw R4 by +38%.
        // - Volta (sm_70) lacks INT8 Tensor Cores so compact IQ* beats 4.5 bpw R4 DP4A/FP16-dequant.
        if (arch == GlimmerArchClass::Gb10 || arch == GlimmerArchClass::Volta) return;
        if (disable_tc16 && ws[0].sm_major >= 8) return;
        const double t0 = now_sec();

        struct Cand {
            GpuMatrix* mat = nullptr;
            int dev = 0;
            int layer = 0;
            int role_order = 0; // 0=ffn_gate, 1=ffn_up, 2=ffn_down, 3=wq, 4=wgate, 5=wo, 6=wk/wv/wkv
            int priority = 0;
            size_t rbytes = 0;
            int mode = r4::R4_NONE;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(model.layers.size()) * 9u);

        auto add_cand = [&](GpuMatrix& m, int layer, int role_order, int role_bonus) {
            if (!m.d_ptr || !m.owns_mem || m.packed || m.d_repack != nullptr) return;
            const int mode = r4::repack_mode_for_qtype(m.qtype);
            if (mode < 0) return;
            // On SM80+, IQ3_S (3.44 bpw) and IQ3_XXS (3.06 bpw) already saturate native TC kernels (511-692 GB/s);
            // repacking only ultra-low-bit IQ1_M/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S yields +25%..+81% wins and saves 2.5-4 GiB VRAM.
            if (ws[0].sm_major >= 8 && !(ws[0].sm_major == 8 && ws[0].sm_minor == 6) && (mode == r4::R4_IQ3S_32 || mode == r4::R4_IQ3XXS_32)) return;
            if (m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 255) != 0) return;
            const size_t rb = r4::repack_r4_bytes(m.n_in, m.n_out);
            if (rb == 0) return;
            const int prio = r4::repack_priority_for_qtype(m.qtype) + role_bonus;
            cands.push_back(Cand{&m, m.device, layer, role_order, prio, rb, mode});
        };

        for (int l = 0; l < static_cast<int>(model.layers.size()); ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            add_cand(lw.wffn_gate, l, 0, 40);
            add_cand(lw.wffn_up,   l, 1, 40);
            add_cand(lw.wffn_down, l, 2, 30);
            add_cand(lw.wq,        l, 3, 20);
            add_cand(lw.wgate,     l, 4, 20);
            add_cand(lw.wo,        l, 5, 10);
            add_cand(lw.wkv,       l, 6, 5);
            add_cand(lw.wk,        l, 6, 5);
            add_cand(lw.wv,        l, 6, 5);
        }
        for (int l = 0; l < static_cast<int>(model.tp_peer_layers.size()); ++l) {
            auto& lw = model.tp_peer_layers[static_cast<size_t>(l)];
            add_cand(lw.wffn_gate, l, 0, 40);
            add_cand(lw.wffn_up,   l, 1, 40);
            add_cand(lw.wffn_down, l, 2, 30);
            add_cand(lw.wq,        l, 3, 20);
            add_cand(lw.wgate,     l, 4, 20);
            add_cand(lw.wo,        l, 5, 10);
            add_cand(lw.wkv,       l, 6, 5);
            add_cand(lw.wk,        l, 6, 5);
            add_cand(lw.wv,        l, 6, 5);
        }
        if (cands.empty()) return;

        // Priority order: highest qtype+role priority first, keeping (ffn_gate, ffn_up) of the same layer paired.
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.role_order < b.role_order;
        });

        size_t budget[2] = {0, 0};
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
#ifdef _WIN32
            // Keep enough Windows WDDM headroom for DWM, cuBLASLt prefill caches, and cond_loop graph upload
            // so VidMm does not page allocations out on 16 GB discrete GPUs.
            const size_t cond_extra = (model.num_gpus == 1 && model.df_cfg.enabled) ? (384ull << 20) : 0u;
            const size_t reserve = std::max<size_t>(2048ull << 20, total_b / 8u) + cond_extra;
#else
            const size_t reserve = (arch == GlimmerArchClass::Gb10)
                                       ? std::max<size_t>(4096ull << 20, total_b / 10u)
                                       : std::max<size_t>(256ull << 20, total_b / 48u);
#endif
            budget[d] = (free_b > reserve) ? (free_b - reserve) : 0u;
        }

        // Pass 0 (sm_86): repack the shared target/draft LM head into an in-place R4TiledChunk.
        // It removes the raw IQ3_XXS LM-head bottleneck from every decode step (and from every DFlash round).
        if (!use_bitplane_head && model.output_weight.d_ptr != nullptr && model.output_weight.owns_mem &&
            !model.output_weight.packed && !model.output_weight.nvfp4_prepacked &&
            model.output_weight.nvfp4_scale == 1.0f) {
            const int mode = r4::repack_mode_for_qtype(model.output_weight.qtype);
            const int od = model.output_weight.device;
            if (mode >= 0 && od >= 0 && od < model.num_gpus &&
                (model.output_weight.n_in & 255) == 0 && (model.output_weight.n_out & 15) == 0) {
                const size_t alloc_b = static_cast<size_t>(model.output_weight.n_out >> 4) *
                                       static_cast<size_t>(model.output_weight.n_in >> 8) *
                                       sizeof(tiled86::R4TiledChunk);
                const size_t tmp_b = r4::repack_r4_bytes(model.output_weight.n_in, model.output_weight.n_out);
                const size_t raw_b = model.output_weight.bytes;
                const size_t net_b = (alloc_b > raw_b) ? (alloc_b - raw_b) : 0u;
                GLIMMER_CUDA_CHECK(cudaSetDevice(od));
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    net_b <= budget[od] && free_b > alloc_b + tmp_b + (256ull << 20)) {
                    void* d_r4 = nullptr;
                    void* d_tmp = nullptr;
                    if (cudaMalloc(&d_r4, alloc_b) == cudaSuccess &&
                        cudaMalloc(&d_tmp, tmp_b) == cudaSuccess) {
                        const bool ok = r4::launch_repack_iq_to_r4(model.output_weight.qtype,
                                                                   model.output_weight.d_ptr, d_tmp,
                                                                   model.output_weight.n_in, model.output_weight.n_out,
                                                                   ws[od].stream) &&
                                        tiled86::launch_repack_r4_to_r4tiled(d_tmp, d_r4,
                                                                             model.output_weight.n_in, model.output_weight.n_out,
                                                                             ws[od].stream);
                        if (ok) {
                            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[od].stream));
                            void* old_ptr = model.output_weight.d_ptr;
                            cudaFree(old_ptr);
                            model.output_weight.d_ptr = d_r4;
                            model.output_weight.d_repack = nullptr;
                            model.output_weight.repack_bytes = 0;
                            model.output_weight.repack_mode = mode;
                            model.output_weight.sm86_tiled_kind = tiled86::kR4;
                            model.output_weight.bytes = alloc_b;
                            if (alloc_b >= raw_b) model.vram_bytes[od] += (alloc_b - raw_b);
                            else if (model.vram_bytes[od] >= (raw_b - alloc_b)) model.vram_bytes[od] -= (raw_b - alloc_b);
                            budget[od] = (budget[od] > net_b) ? (budget[od] - net_b) : 0u;
                            if (model.output_weight_draft.d_ptr == old_ptr && !model.output_weight_draft.owns_mem) {
                                model.output_weight_draft.d_ptr = d_r4;
                                model.output_weight_draft.repack_mode = mode;
                                model.output_weight_draft.sm86_tiled_kind = tiled86::kR4;
                                model.output_weight_draft.bytes = alloc_b;
                            }
                            std::fprintf(stderr, "[glimmer] output_weight -> R4 TC tile (%.1f MiB, +%.1f MiB)\n",
                                         static_cast<double>(alloc_b) / (1024.0 * 1024.0),
                                         static_cast<double>(net_b) / (1024.0 * 1024.0));
                        }
                        if (d_tmp) cudaFree(d_tmp);
                        if (!ok && d_r4) cudaFree(d_r4);
                    } else {
                        if (d_tmp) cudaFree(d_tmp);
                        if (d_r4) cudaFree(d_r4);
                        (void)cudaGetLastError();
                    }
                }
            }
        }

        const bool want_r4_tiled = !flags.disable_sm86_tiled;
        void* d_r4_tmp[2] = {nullptr, nullptr};
        size_t tmp_cap[2] = {0, 0};
        if (want_r4_tiled) {
            for (const auto& c : cands) {
                if (ws[c.dev].sm_major == 8 && ws[c.dev].sm_minor == 6 && (c.mat->n_out & 15) == 0) {
                    if (c.rbytes > tmp_cap[c.dev]) tmp_cap[c.dev] = c.rbytes;
                }
            }
            for (int d = 0; d < model.num_gpus; ++d) {
                if (tmp_cap[d] > 0) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    if (cudaMalloc(&d_r4_tmp[d], tmp_cap[d]) != cudaSuccess) {
                        (void)cudaGetLastError();
                        d_r4_tmp[d] = nullptr;
                    }
                }
            }
        }

        int repacked_cnt = 0;
        int repacked_r4t_shadow = 0;
        int repacked_r4t_inplace = 0;
        size_t total_rbytes = 0;
        size_t inplace_net_bytes = 0;

        // Pass 1 (sm_86): replace IQ3_S / IQ3_XXS in-place with permanent R4TiledChunk.
        // R4TiledChunk beats raw IQ3_S/IQ3_XXS in 100% of regimes (T=1 +11-14%, T=16 +35-50%, prefill +50%)
        // while costing only +0.93 bpw net instead of +4.375 bpw shadow (unlocking 100% R4Tiled coverage + ~5 GiB VRAM).
        for (const auto& c : cands) {
            const bool use_r4t = (d_r4_tmp[c.dev] != nullptr && (c.mat->n_out & 15) == 0 && c.rbytes <= tmp_cap[c.dev]);
            if (!use_r4t || !c.mat->owns_mem) continue;
            if (c.mode != r4::R4_IQ3S_32 && c.mode != r4::R4_IQ3XXS_32) continue;
            const size_t alloc_b = static_cast<size_t>(c.mat->n_out >> 4) *
                                   static_cast<size_t>(c.mat->n_in >> 8) * sizeof(tiled86::R4TiledChunk);
            const size_t raw_b = c.mat->bytes;
            const size_t net_b = (alloc_b > raw_b) ? (alloc_b - raw_b) : 0u;
            if (net_b > budget[c.dev]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(c.dev));
            void* d_r4 = nullptr;
            const cudaError_t err = cudaMalloc(&d_r4, alloc_b);
            if (err != cudaSuccess || d_r4 == nullptr) {
                (void)cudaGetLastError();
                continue;
            }
            const bool ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4_tmp[c.dev],
                                                       c.mat->n_in, c.mat->n_out, ws[c.dev].stream) &&
                            tiled86::launch_repack_r4_to_r4tiled(d_r4_tmp[c.dev], d_r4,
                                                                 c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            if (!ok) {
                (void)cudaGetLastError();
                cudaFree(d_r4);
                continue;
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[c.dev].stream));
            cudaFree(c.mat->d_ptr);
            c.mat->d_ptr = d_r4;
            c.mat->d_repack = nullptr;
            c.mat->repack_bytes = 0;
            c.mat->repack_mode = c.mode;
            c.mat->sm86_tiled_kind = tiled86::kR4;
            c.mat->bytes = alloc_b;
            if (alloc_b >= raw_b) model.vram_bytes[c.dev] += (alloc_b - raw_b);
            else if (model.vram_bytes[c.dev] >= (raw_b - alloc_b)) model.vram_bytes[c.dev] -= (raw_b - alloc_b);
            budget[c.dev] -= net_b;
            inplace_net_bytes += net_b;
            ++repacked_r4t_inplace;
            ++repacked_cnt;
        }

        // Pass 2: evictable shadow R4 (R4TiledChunk on sm_86, row-major R4 on other arches) for remaining IQ* (IQ1/IQ2)
        for (const auto& c : cands) {
            if (c.mat->sm86_tiled_kind == tiled86::kR4 || c.mat->d_repack != nullptr) continue;
            const bool use_r4t = (d_r4_tmp[c.dev] != nullptr && (c.mat->n_out & 15) == 0 && c.rbytes <= tmp_cap[c.dev]);
            const size_t alloc_b = use_r4t
                ? (static_cast<size_t>(c.mat->n_out >> 4) * static_cast<size_t>(c.mat->n_in >> 8) * sizeof(tiled86::R4TiledChunk))
                : c.rbytes;
            if (alloc_b > budget[c.dev]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(c.dev));
            void* d_r4 = nullptr;
            const cudaError_t err = cudaMalloc(&d_r4, alloc_b);
            if (err != cudaSuccess || d_r4 == nullptr) {
                (void)cudaGetLastError();
                budget[c.dev] = 0;
                continue;
            }
            bool ok = false;
            if (use_r4t) {
                ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4_tmp[c.dev],
                                                c.mat->n_in, c.mat->n_out, ws[c.dev].stream) &&
                     tiled86::launch_repack_r4_to_r4tiled(d_r4_tmp[c.dev], d_r4,
                                                          c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            } else {
                ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4,
                                                c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            }
            if (!ok) {
                (void)cudaGetLastError();
                cudaFree(d_r4);
                continue;
            }
            c.mat->d_repack = d_r4;
            c.mat->repack_bytes = alloc_b;
            c.mat->repack_mode = c.mode;
            if (use_r4t) {
                c.mat->sm86_tiled_kind = tiled86::kR4;
                ++repacked_r4t_shadow;
            }
            budget[c.dev] -= alloc_b;
            ws[c.dev].alloc_bytes += alloc_b;
            total_rbytes += alloc_b;
            ++repacked_cnt;
            repacked_entries.push_back(RepackedEntry{c.mat, c.dev, c.priority, alloc_b});
        }

        // Pass 3: reclaim raw GPU copies of shadowed IQ* matrices into host RAM, then use the freed
        // VRAM to cover any remaining candidates (GPU0 is tight because it also holds draft + LM head).
        {
            static const bool skip_reclaim = []() {
                const char* e = std::getenv("GLIMMER_NO_FREE_RAW");
                return e != nullptr && std::atoi(e) != 0;
            }();
            if (!skip_reclaim) {
                size_t total_reclaimed = 0;
                int pass3_total = 0;
                size_t pass3_rbytes = 0;
                for (int rd = 0; rd < model.num_gpus; ++rd) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(rd));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[rd].stream));
                    for (auto& e : repacked_entries) {
                        if (e.dev != rd || !e.mat || !e.mat->d_repack || !e.mat->d_ptr || !e.mat->owns_mem) continue;
                        const size_t raw_b = e.mat->bytes;
                        if (raw_b == 0) continue;
                        auto backup = std::make_shared<std::vector<uint8_t>>();
                        try { backup->resize(raw_b); } catch (...) { continue; }
                        if (cudaMemcpy(backup->data(), e.mat->d_ptr, raw_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        void* old_ptr = e.mat->d_ptr;
                        if (cudaFree(old_ptr) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                        e.mat->d_ptr = nullptr;
                        e.mat->host_raw_backup = std::move(backup);
                        if (model.vram_bytes[rd] >= raw_b) model.vram_bytes[rd] -= raw_b;
                        else model.vram_bytes[rd] = 0;
                        budget[rd] += raw_b;
                        total_reclaimed += raw_b;
                    }
                    for (const auto& c : cands) {
                        if (c.dev != rd) continue;
                        if (c.mat->sm86_tiled_kind == tiled86::kR4 || c.mat->d_repack != nullptr) continue;
                        if (!c.mat->d_ptr || !c.mat->owns_mem || c.mat->packed) continue;
                        const bool use_r4t = (d_r4_tmp[rd] != nullptr && (c.mat->n_out & 15) == 0 && c.rbytes <= tmp_cap[rd]);
                        const size_t alloc_b = use_r4t
                            ? (static_cast<size_t>(c.mat->n_out >> 4) * static_cast<size_t>(c.mat->n_in >> 8) * sizeof(tiled86::R4TiledChunk))
                            : c.rbytes;
                        size_t free_b = 0, total_b = 0;
                        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                        const size_t safety = 192ull << 20;
                        if (free_b < alloc_b + safety) continue;
                        void* d_r4 = nullptr;
                        if (cudaMalloc(&d_r4, alloc_b) != cudaSuccess || d_r4 == nullptr) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        bool ok = false;
                        if (use_r4t) {
                            ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4_tmp[rd],
                                                            c.mat->n_in, c.mat->n_out, ws[rd].stream) &&
                                 tiled86::launch_repack_r4_to_r4tiled(d_r4_tmp[rd], d_r4,
                                                                      c.mat->n_in, c.mat->n_out, ws[rd].stream);
                        } else {
                            ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4,
                                                            c.mat->n_in, c.mat->n_out, ws[rd].stream);
                        }
                        if (!ok) { (void)cudaGetLastError(); cudaFree(d_r4); continue; }
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[rd].stream));
                        const size_t raw_b = c.mat->bytes;
                        auto backup = std::make_shared<std::vector<uint8_t>>();
                        bool backed = false;
                        try { backup->resize(raw_b); } catch (...) { backed = false; }
                        if (raw_b > 0 && backup->size() == raw_b &&
                            cudaMemcpy(backup->data(), c.mat->d_ptr, raw_b, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            backed = true;
                        } else {
                            (void)cudaGetLastError();
                        }
                        if (backed) {
                            void* old_ptr = c.mat->d_ptr;
                            if (cudaFree(old_ptr) == cudaSuccess) {
                                c.mat->d_ptr = nullptr;
                                c.mat->host_raw_backup = std::move(backup);
                                if (model.vram_bytes[rd] >= raw_b) model.vram_bytes[rd] -= raw_b;
                                else model.vram_bytes[rd] = 0;
                                budget[rd] += raw_b;
                                total_reclaimed += raw_b;
                            } else {
                                (void)cudaGetLastError();
                            }
                        }
                        c.mat->d_repack = d_r4;
                        c.mat->repack_bytes = alloc_b;
                        c.mat->repack_mode = c.mode;
                        if (use_r4t) {
                            c.mat->sm86_tiled_kind = tiled86::kR4;
                            ++repacked_r4t_shadow;
                        }
                        budget[rd] = (budget[rd] > alloc_b) ? (budget[rd] - alloc_b) : 0;
                        ws[rd].alloc_bytes += alloc_b;
                        total_rbytes += alloc_b;
                        pass3_rbytes += alloc_b;
                        ++repacked_cnt;
                        ++pass3_total;
                        repacked_entries.push_back(RepackedEntry{c.mat, rd, c.priority, alloc_b});
                    }
                }
                std::sort(repacked_entries.begin(), repacked_entries.end(),
                          [](const RepackedEntry& a, const RepackedEntry& b) {
                              return a.priority > b.priority;
                          });
                if (total_reclaimed > 0 || pass3_total > 0) {
                    std::fprintf(stderr,
                                 "[glimmer] raw-weight reclaim: %.2f GiB kept in host RAM, pass3 repacked %d matrices (%.2f GiB)\n",
                                 static_cast<double>(total_reclaimed) / (1024.0 * 1024.0 * 1024.0),
                                 pass3_total,
                                 static_cast<double>(pass3_rbytes) / (1024.0 * 1024.0 * 1024.0));
                }
            }
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            if (d_r4_tmp[d]) cudaFree(d_r4_tmp[d]);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (repacked_r4t_inplace > 0 || repacked_r4t_shadow > 0) {
            std::fprintf(stderr,
                         "[glimmer] sm86_r4_tiled: %d/%zu IQ* (%d in-place +%.2f GiB net, %d shadow %.2f GiB evictable)\n",
                         repacked_r4t_inplace + repacked_r4t_shadow, cands.size(),
                         repacked_r4t_inplace, static_cast<double>(inplace_net_bytes) / (1024.0 * 1024.0 * 1024.0),
                         repacked_r4t_shadow, static_cast<double>(total_rbytes) / (1024.0 * 1024.0 * 1024.0));
        }

        // Optional dual-GPU vocab-split mirror of the R4 LM head (target + batch draft LM head).
        if (tp_active && model.num_gpus == 2 && !use_bitplane_head &&
            model.output_weight.d_ptr != nullptr && model.output_weight.owns_mem &&
            !model.output_weight.packed && !model.output_weight.nvfp4_prepacked &&
            model.output_weight.nvfp4_scale == 1.0f &&
            model.output_weight.sm86_tiled_kind == tiled86::kR4 &&
            model.output_weight.d_repack == nullptr && model.output_weight.repack_mode >= 0 &&
            model.output_weight.device == 0 &&
            (model.output_weight.n_out % 32) == 0 && model.df_cfg.enabled &&
            ((model.cfg.vocab_size & 31) == 0) && ws[1].logits != nullptr &&
            model.output_norm.d_ptr != nullptr && model.output_norm.len == model.cfg.n_embd) {
            const int V = model.output_weight.n_out;
            const int v0 = V / 2;
            const int chunks = model.output_weight.n_in >> 8;
            const size_t half_bytes = static_cast<size_t>(v0 >> 4) * static_cast<size_t>(chunks) *
                                      sizeof(tiled86::R4TiledChunk);
            const size_t full_bytes = static_cast<size_t>(V >> 4) * static_cast<size_t>(chunks) *
                                      sizeof(tiled86::R4TiledChunk);
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            size_t free_b = 0, total_b = 0;
            const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
                                (free_b > half_bytes + (1024ull << 20));
            if (!mem_ok) (void)cudaGetLastError();
            if (mem_ok && half_bytes * 2 == full_bytes) {
                uint8_t* d_mirror = ws[1].alloc<uint8_t>(half_bytes);
                const size_t chunk_b = 64ull << 20;
                PinnedBuf<uint8_t> stage;
                stage.alloc(chunk_b);
                const uint8_t* src = static_cast<const uint8_t*>(model.output_weight.d_ptr) + half_bytes;
                size_t done = 0;
                while (done < half_bytes) {
                    const size_t cb = std::min(chunk_b, half_bytes - done);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(stage.get(), src + done, cb,
                                                       cudaMemcpyDeviceToHost, ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_mirror + done, stage.get(), cb,
                                                       cudaMemcpyHostToDevice, ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                    done += cb;
                }
                output_norm_peer = ws[1].alloc<float>(static_cast<size_t>(model.cfg.n_embd));
                PinnedBuf<float> nstage;
                nstage.alloc(static_cast<size_t>(model.cfg.n_embd));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(nstage.get(), model.output_norm.d_ptr,
                                                   static_cast<size_t>(model.cfg.n_embd) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(output_norm_peer, nstage.get(),
                                                   static_cast<size_t>(model.cfg.n_embd) * sizeof(float),
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                model.output_weight_lo = model.output_weight;
                model.output_weight_lo.n_out = v0;
                model.output_weight_lo.bytes = half_bytes;
                model.output_weight_lo.owns_mem = false;
                model.output_weight_hi = model.output_weight;
                model.output_weight_hi.d_ptr = d_mirror;
                model.output_weight_hi.n_out = v0;
                model.output_weight_hi.bytes = half_bytes;
                model.output_weight_hi.device = 1;
                model.output_weight_hi.owns_mem = false;
                output_head_split_ready = true;
                std::fprintf(stderr, "[glimmer] LM head split enabled: 2 x %d cols (mirror %.1f MiB on GPU1)\n",
                             v0, static_cast<double>(half_bytes) / (1024.0 * 1024.0));
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            }
        }

        if (repacked_cnt > 0) {
            // Keep R4-repacked IQ models on their unified R4+TC16 path unless sm120 mask was explicitly overridden.
            if (std::getenv("STRATA_GLIMMER_SM120_MASK") == nullptr) {
                for (int d = 0; d < model.num_gpus; ++d) ws[d].sm120_w2.release();
            }
            std::fprintf(stderr,
                         "[glimmer] iq_repack: %d/%zu IQ* matrices -> R4 TC tiles (%.2f GiB headroom shadow, %.1f ms)\n",
                         repacked_cnt, cands.size(),
                         static_cast<double>(total_rbytes) / (1024.0 * 1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Unified Cleanroom Matrix Projection (Float / Q8_1 GEMV / Wide TC16 / 32 MiB Tiled TC Prefill) ----

    void maybe_apply_nvfp4_scale(DeviceWorkspace& w, const GpuMatrix& mat, float* y_f32, int T) {
        if (mat.qtype == 40 && mat.nvfp4_scale != 1.0f) {
            const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(mat.n_out);
            const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            k_scale_f32<<<blocks, 256, 0, w.stream>>>(y_f32, total, mat.nvfp4_scale);
        }
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 8 && T == prof_op_t_filter;
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1, is_batched_decode);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.qtype >= 0 && mat.qtype < 64 && prof_op_cat != 7) {
                qtype_stats[mat.qtype].ms += ms;
                qtype_stats[mat.qtype].calls += 1;
                qtype_stats[mat.qtype].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        const int qt = mat.qtype;

        // 0-sm120. Blackwell Wave-2 (sm_120a ONLY) A/B-gated decode (M=1,4,8) & TMA quantized prefill (M>=64).
        // Never override faster R4 TC tiles with raw IQ decode; use iq_single_sm120 only when R4 repack is absent.
        if (w.sm120_w2.available() && !mat.packed && !mat.nvfp4_prepacked && mat.nvfp4_scale == 1.0f) {
            const bool use_pdl = pdl::is_enabled();
            const bool is_iq_repacked = (r4_tiled_ptr(mat) != nullptr);
            if ((T == 1 || T == 4 || T == 8) && !is_iq_repacked &&
                w.sm120_w2.supports_decode(qt, T, N, K, mat.d_ptr) &&
                w.sm120_w2.launch_decode(qt, mat.d_ptr, x_f32, y_f32, T, N, K, reuse_q8_1, w.stream, use_pdl)) {
                return;
            }
            if (T >= 64 &&
                w.sm120_w2.supports_prefill(qt, T, N, K, mat.d_ptr) &&
                w.sm120_w2.launch_prefill(qt, mat.d_ptr, x_f32, y_f32, T, N, K, reuse_q8_1, w.stream, use_pdl)) {
                return;
            }
        }

        // 0. Volta (sm_70) 16-row tiled Q4_K / low-bit fast paths (credit: @merbanan, @cobra91).
        if (mat.packed) {
            const void* wp[1] = { mat.d_ptr };
            float* ys[1] = { y_f32 };
            const int ns[1] = { N };
            if (T > kMaxDraft && T <= 256 && mat.packed_q4k()) {
                if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                    v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                    w.x_f16_fmt = ActBufFormat::Fp16Perm;
                    w.q8_1_valid = false;
                }
                v70::q4k_wide(1, wp, ys, ns, w.x_f16, K, T, w.stream, volta_target_blocks, w.dev);
                return;
            }
            if (T == 1 && mat.packed_q4k()) {
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                v70::q4k_vec(1, wp, ys, ns, w.q8_1, K, w.stream);
                return;
            }
            if (T <= kMaxDraft) {
                if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                    v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                    w.x_f16_fmt = ActBufFormat::Fp16Perm;
                    w.q8_1_valid = false;
                }
                if (mat.packed_q4k()) {
                    v70::q4k_block(1, wp, ys, ns, w.x_f16, K, T, w.stream, volta_target_blocks, w.dev);
                } else {
                    tiles70::block(static_cast<tiles70::Kind>(mat.tiles_kind), 1, wp, ys, ns,
                                   w.x_f16, K, T, w.stream, volta_target_blocks, volta_tiles70_warps, w.dev);
                }
                return;
            }
            // 16-row-aligned N-tiled double-buffered dequantization into w.tile_deq_buf (no full I*H allocation).
            if (w.x_f16_fmt != ActBufFormat::Fp16) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                w.x_f16_fmt = ActBufFormat::Fp16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__half)) /
                                                 static_cast<size_t>(K));
            max_tile_rows &= ~15;
            if (max_tile_rows < 16) {
                throw std::runtime_error("Volta packed weights: tile dequant pool too small for K=" +
                                         std::to_string(K));
            }
            const bool q4k = mat.packed_q4k();
            const float alpha = q4k ? 1.0f : (1.0f / tiles70::kDequantScale);
            const float beta = 0.0f;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__half*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                if (q4k) {
                    v70::q4k_dequant_f16(mat.d_ptr, panel, K, N, w.stream, row0, tile_n);
                } else {
                    tiles70::dequant_f16(static_cast<tiles70::Kind>(mat.tiles_kind), mat.d_ptr, panel,
                                         K, N, w.stream, row0, tile_n, w.dev);
                }
                const auto st = cublasGemmEx(
                    w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tile_n, T, K, &alpha,
                    panel, CUDA_R_16F, K,
                    w.x_f16, CUDA_R_16F, K,
                    &beta, y_f32 + row0, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw CudaError("Volta packed cublasGemmEx failed status=" + std::to_string(int(st)));
                }
            }
            return;
        }

        // 1. Float matrices: F32 (0), F16 (1), BF16 (30) — with safe pre-SM80 tiled widening for BF16!
        if (is_float_qtype(qt)) {
            const float alpha = 1.0f;
            const float beta = 0.0f;

            // Pre-SM80 BF16 weights: widen in 16 MiB tiles to FP32 (T==1) or FP16 (T>1) instead of CUDA_R_16BF!
            if (qt == 30 && w.sm_major < 8) {
                const auto* src_bf16 = static_cast<const uint16_t*>(mat.d_ptr);
                if (T == 1) {
                    int max_rows = static_cast<int>((DeviceWorkspace::kTileDeqPanelBytes / sizeof(float)) /
                                                    static_cast<size_t>(K));
                    if (max_rows >= 16) max_rows &= ~15;
                    if (max_rows < 1) throw std::runtime_error("BF16 F32 tile buffer too small for K=" + std::to_string(K));
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_rows, ++ti) {
                        const int tile_n = std::min(max_rows, N - row0);
                        auto* panel = reinterpret_cast<float*>(
                            w.tile_deq_buf + static_cast<size_t>(ti & 1) * DeviceWorkspace::kTileDeqPanelBytes);
                        glimmer_widen_bf16_tile_f32(
                            src_bf16 + static_cast<size_t>(row0) * static_cast<size_t>(K),
                            panel, static_cast<int64_t>(tile_n) * static_cast<int64_t>(K), w.stream);
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, 1, K, &alpha,
                            panel, CUDA_R_32F, K,
                            x_f32, CUDA_R_32F, K,
                            &beta, y_f32 + row0, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx BF16->F32 pre-SM80 failed status=" + std::to_string(int(st)));
                        }
                    }
                    return;
                }
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                int max_rows = static_cast<int>((DeviceWorkspace::kTileDeqPanelBytes / sizeof(__half)) /
                                                static_cast<size_t>(K));
                if (max_rows >= 16) max_rows &= ~15;
                if (max_rows < 1) throw std::runtime_error("BF16 F16 tile buffer too small for K=" + std::to_string(K));
                for (int row0 = 0, ti = 0; row0 < N; row0 += max_rows, ++ti) {
                    const int tile_n = std::min(max_rows, N - row0);
                    auto* panel = reinterpret_cast<__half*>(
                        w.tile_deq_buf + static_cast<size_t>(ti & 1) * DeviceWorkspace::kTileDeqPanelBytes);
                    glimmer_widen_bf16_tile_f16(
                        src_bf16 + static_cast<size_t>(row0) * static_cast<size_t>(K),
                        panel, static_cast<int64_t>(tile_n) * static_cast<int64_t>(K), w.stream);
                    const auto st = cublasGemmEx(
                        w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tile_n, T, K, &alpha,
                        panel, CUDA_R_16F, K,
                        w.x_f16, CUDA_R_16F, K,
                        &beta, y_f32 + row0, CUDA_R_32F, N,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw CudaError("cublasGemmEx BF16->F16 pre-SM80 failed status=" + std::to_string(int(st)));
                    }
                }
                return;
            }

            const void* b_ptr = x_f32;
            const cudaDataType_t dt_a = qtype_to_cuda_dtype(qt);
            cudaDataType_t dt_b = CUDA_R_32F;
            if (qt == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16F;
            } else if (qt == 30) {
                if (w.sm_major >= 8 && T >= 1 && T <= 32 && K >= 1024 &&
                    tc16::launch_bf16_tc_wide(mat.d_ptr, x_f32, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                              K, N, T, w.sm_major, w.sm_count, w.stream)) {
                    return;
                }
                if (w.x_f16_fmt != ActBufFormat::Bf16) {
                    kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                        x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16BF;
            }
            const auto st = cublasGemmEx(
                w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, T, K, &alpha,
                mat.d_ptr, dt_a, K,
                b_ptr, dt_b, K,
                &beta, y_f32, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw CudaError("cublasGemmEx failed status=" + std::to_string(int(st)) +
                                " qtype=" + std::to_string(qt) +
                                " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        // 2a-lt. Blackwell cuBLASLt NVFP4 (zero-repack prepacked path for qtype=40; tiled path for other <=4.5 bpw).
        if (mat.nvfp4_prepacked) {
            if (T <= 7) {
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!nvfp4lt::launch_gemv_prepacked_q8_1(
                        mat.d_nvfp4_fp4, mat.d_nvfp4_sf, mat.nvfp4_kb16_pad,
                        w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                    throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_q8_1 failed K=" +
                                             std::to_string(K) + " N=" + std::to_string(N) +
                                             " T=" + std::to_string(T));
                }
                return;
            }
            auto* a_nvfp4 = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4Lt) {
                const bool use_dyn = (x_f32 != w.x_norm);
                q_ok = nvfp4lt::quant_f32_to_nvfp4_lt(
                    x_f32, T, K, a_nvfp4, w.mxfp8_act_sf, w.stream,
                    use_dyn ? w.d_amax_u32 : nullptr,
                    use_dyn ? w.d_act_scale : nullptr);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = use_dyn;
                    w.q8_1_valid = false;
                }
            }
            if (!q_ok || !nvfp4lt::run_prepacked_gemm(
                             w.nvfp4_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                             mat.d_nvfp4_fp4, mat.d_nvfp4_sf, mat.nvfp4_kb16_pad, mat.nvfp4_scale,
                             a_nvfp4, w.mxfp8_act_sf, y_f32, T, N, K,
                             w.tile_deq_buf, w.tile_deq_pool_bytes, w.stream,
                             w.nvfp4_act_has_dyn_scale ? w.d_act_scale : nullptr)) {
                throw std::runtime_error("nvfp4lt::run_prepacked_gemm failed K=" +
                                         std::to_string(K) + " N=" + std::to_string(N) +
                                         " T=" + std::to_string(T));
            }
            return;
        }
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) {
            auto* a_nvfp4 = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4Lt) {
                const bool use_dyn = (x_f32 != w.x_norm);
                q_ok = nvfp4lt::quant_f32_to_nvfp4_lt(
                    x_f32, T, K, a_nvfp4, w.mxfp8_act_sf, w.stream,
                    use_dyn ? w.d_amax_u32 : nullptr,
                    use_dyn ? w.d_act_scale : nullptr);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = use_dyn;
                    w.q8_1_valid = false;
                }
            }
            const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;
            if (q_ok && nvfp4lt::run_tiled_gemm(
                            w.nvfp4_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                            qt, mat.d_ptr, nvfp4_s, a_nvfp4, w.mxfp8_act_sf,
                            y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                            w.stream, w.nvfp4_act_has_dyn_scale ? w.d_act_scale : nullptr,
                            w.tile_deq_pool_bytes)) {
                return;
            }
        }

        // 2a-mx. Blackwell cuBLASLt MXFP8 (743 TFLOPS prefill, 1,505 GB/s C32, 1,473 GB/s C64, single-shot full-matrix!).
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) {
            auto* a_mxfp8 = reinterpret_cast<uint8_t*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::MxFp8) {
                mxfp8::quant_f32_to_mxfp8(x_f32, T, K, a_mxfp8, w.mxfp8_act_sf, w.stream);
                w.x_f16_fmt = ActBufFormat::MxFp8;
                w.q8_1_valid = false;
            }
            const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;
            if (mxfp8::run_tiled_gemm(
                    w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                    qt, mat.d_ptr, nvfp4_s, a_mxfp8, w.mxfp8_act_sf,
                    y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                    w.stream, w.tile_deq_pool_bytes)) {
                return;
            }
        }

        // 2a. Legacy custom Blackwell mxf4nvf4 fallback for NVFP4 (qt == 40) if cuBLASLt NVFP4 unavailable.
        if (will_use_fp4_tc(w, mat, T)) {
            auto* fp4_act = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4) {
                q_ok = fp4tc::quant_f32_to_nvfp4(x_f32, fp4_act, T, K, w.stream);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4;
                    w.q8_1_valid = false;
                }
            }
            if (q_ok && fp4tc::gemm_nvfp4(reinterpret_cast<const uint8_t*>(mat.d_ptr), fp4_act,
                                          y_f32, T, N, K, mat.nvfp4_scale, w.stream)) {
                return;
            }
        }

        // 2a-sm61. Opt-in cleanroom sm_61+ DP4A Q4_K x Q8_1 kernels (T=2..16 verify/draft & T>16 prefill).
        if (allow_sm61_dp4a(w) && qt == 12 && (K & 255) == 0 &&
            (reinterpret_cast<std::uintptr_t>(mat.d_ptr) & 15u) == 0u && T >= 2) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (T <= 16) {
                if (dp4a_sm61::launch_dp4a_t16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            } else {
                if (dp4a_sm61::launch_dp4a_prefill_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
        }

        // 2b. Quantized decode T = 1..3 (all 22 quantized formats via direct Q8_1 DP4A GEMV,
        //     or single-table e2m1x16_bf16x2_scaled NVFP4 decode on Ada sm_89!).
        if (T <= 3) {
            if (qt == 40 && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && (K & 63) == 0) {
                auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
                if (w.x_f16_fmt != ActBufFormat::Bf16) {
                    kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                if (ada_sm89::launch_ada_nvfp4_gemv(
                        mat.d_ptr, x_bf16, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                    return;
                }
            }
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (w.sm_major < 7 || (w.sm_major == 7 && w.sm_minor < 5)) {
                if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                    r4::launch_r4_dp4a(mat.repack_mode, mat.d_repack, w.q8_1, y_f32, K, N, T, w.stream)) {
                    return;
                }
            }
            if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind)) {
                if (!tiled86::launch_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    throw std::runtime_error("tiled86::launch_tiled_gemv failed kind=" + std::to_string(mat.sm86_tiled_kind));
                }
                return;
            }
            if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                (mat.d_repack == nullptr || mat.d_ptr == nullptr ||
                 mat.repack_mode == r4::R4_IQ3S_32 || mat.repack_mode == r4::R4_IQ3XXS_32) &&
                tiled86::launch_r4_tiled_gemv(mat.repack_mode, rp, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 3. Quantized verify (T = 4..16), Wide-32/64 suffix, and batched decode (T = 4..64):
        //    unified INT8 Tensor Core dispatch (keeps T <= 64 on tc16_wide unless NVFP4 already hit fp4tc).
        //    On Volta SM70 (no INT8 TC), route T >= 16 repacked R4 matrices straight to Section 4c FP16 Tensor Cores!
        const bool volta_r4_fp16_tc = (w.sm_major == 7 && w.sm_minor == 0 && T >= 16 &&
                                       mat.d_repack != nullptr && mat.repack_mode >= 0);
        if (!volta_r4_fp16_tc && (T <= 16 || (T <= 64 && (is_batched_decode || allow_tc16(w))))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (allow_tc16(w)) {
                if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind) &&
                    tiled86::launch_tiled_tc(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32,
                                             w.kv_part_o, w.kv_part_o_floats,
                                             K, N, T, w.stream)) {
                    return;
                }
                if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                    tiled86::launch_r4_tiled_tc(mat.repack_mode, rp, w.q8_1, y_f32,
                                                w.kv_part_o, w.kv_part_o_floats,
                                                K, N, T, w.stream)) {
                    return;
                }
                if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                    r4::launch_r4_tc(mat.repack_mode, mat.d_repack, w.q8_1, y_f32,
                                     w.kv_part_o, w.kv_part_o_floats, K, N, T,
                                     w.sm_major, w.sm_minor, w.sm_count, w.stream)) {
                    return;
                }
                if (!std::getenv("GLIMMER_NO_AMP86") &&
                    !(use_q4k_group_repack && qt == 12) &&
                    w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6) &&
                    amp86::launch_amp86_tc(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, tc16_bm_mode)) {
                    return;
                }
                if (!(use_q4k_group_repack && qt == 12) &&
                    ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
                    if (qt == 8 && N <= 1024 && w.kv_part_o != nullptr &&
                        ada_sm89::launch_ada_tc_q8_0_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                            K, N, T, w.stream)) {
                        return;
                    }
                    if (qt == 12 && N <= 4096 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                        ada_sm89::launch_ada_tc_q4k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                           K, N, T, w.stream)) {
                        return;
                    }
                    if (qt == 40 &&
                        ada_sm89::launch_ada_nvfp4_w4_tc_gemm(mat.d_ptr, w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                        return;
                    }
                    if (ada_sm89::launch_ada_tc_dispatch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, tc16_bm_mode, w.stream)) {
                        maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                        return;
                    }
                }
                if (qt == 12 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                    tc16::launch_tc16_q4k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                 K, N, T, w.stream, 0, 0, use_q4k_group_repack)) {
                    return;
                }
                if (qt == 8 && N <= 1024 && w.kv_part_o != nullptr &&
                    w.kv_part_o_floats >= static_cast<size_t>(13) * static_cast<size_t>(T) * static_cast<size_t>(N) &&
                    tc16::launch_tc16_q8_0_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, K, N, T, w.stream)) {
                    return;
                }
                if (T <= 16 && w.kv_part_o != nullptr && tc16_bm_mode == 0 && w.sm_count >= 128 &&
                    tc16::launch_tc16_wide_splitk(qt, mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                  K, N, T, w.sm_count, w.stream)) {
                    return;
                }
                const int eff_bm = (tc16_bm_mode != 0)
                                       ? tc16_bm_mode
                                       : ((w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6) &&
                                           T <= 16 && N >= 4096 && N < 16384)
                                              ? 32
                                              : 0);
                if (use_q4k_group_repack && qt == 12 && w.sm_major >= 8 &&
                    tc16::launch_tc16_wide(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, eff_bm, true)) {
                    return;
                }
                if (qt == 13 && T >= 4 && T <= 16 && N <= 512 && w.kv_part_o != nullptr &&
                    tc16::launch_tc16_q5k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                 K, N, T, w.sm_count, w.stream)) {
                    maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                    return;
                }
                if (glimmer_tc16_dispatch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, eff_bm, w.stream)) {
                    maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                    return;
                }
            }
            if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                r4::launch_r4_dp4a(mat.repack_mode, mat.d_repack, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind) &&
                tiled86::launch_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                tiled86::launch_r4_tiled_gemv(mat.repack_mode, rp, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 fallback failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 4. Prefill T > 16: 32 MiB (2 x 16 MiB) Double-Buffered Tiled Tensor Core Unpack + GEMM!
        const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;

        // 4a. SM89 / SM90 / SM120 / SM121 FP8 Tensor Core tiled prefill.
        if (use_fp8_prefill && allow_fp8_tc(w) && (K & 15) == 0 && (N & 15) == 0) {
            // Blackwell SM120/SM121 cuBLASLt MXFP8 (VEC32_UE8M0) direct-dequant tiled prefill.
            if (mxfp8::available(w.sm_major, w.sm_minor) && w.mxfp8_act_sf != nullptr &&
                !mat.nvfp4_prepacked && (T > 64 || (!allow_tc16(w) && T >= 32)) &&
                (K & 31) == 0 && (N & 15) == 0) {
                auto* a_mxfp8 = reinterpret_cast<uint8_t*>(w.x_f16);
                if (w.x_f16_fmt != ActBufFormat::MxFp8) {
                    mxfp8::quant_f32_to_mxfp8(x_f32, T, K, a_mxfp8, w.mxfp8_act_sf, w.stream);
                    w.x_f16_fmt = ActBufFormat::MxFp8;
                    w.q8_1_valid = false;
                }
                if (mxfp8::run_tiled_gemm(w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                          qt, mat.d_ptr, nvfp4_s, a_mxfp8, w.mxfp8_act_sf,
                                          y_f32, T, N, K, w.tile_deq_buf,
                                          w.tile_deq_panel_bytes, w.stream, w.tile_deq_pool_bytes)) {
                    return;
                }
            }
            auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Fp8) {
                const int64_t total_x = static_cast<int64_t>(T) * static_cast<int64_t>(K);
                const unsigned red_blks = static_cast<unsigned>(std::min<int64_t>(256, (total_x + 255) / 256));
                k_zero_u32<<<1, 1, 0, w.stream>>>(w.d_amax_u32);
                k_fp8_amax_reduce<<<red_blks, 256, 0, w.stream>>>(x_f32, total_x, w.d_amax_u32);
                k_f32_to_fp8_scaled<<<static_cast<unsigned>((total_x + 255) / 256), 256, 0, w.stream>>>(
                    x_f32, a_fp8, total_x, w.d_amax_u32, w.d_act_scale);
                w.x_f16_fmt = ActBufFormat::Fp8;
                w.q8_1_valid = false;
            }
            const bool is_ada = ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor);
            const size_t fp8_panel_bytes = is_ada ? w.tile_deq_panel_bytes : DeviceWorkspace::kTileDeqPanelBytes;
            int max_tile_rows = static_cast<int>(fp8_panel_bytes / static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else max_tile_rows &= ~15;

            if (max_tile_rows >= 16) {
                bool fp8_ok = true;
                bool scale_fused = false;
                constexpr float kWeightFp8Scale = 32.0f;
                const float alpha = nvfp4_s * (1.0f / kWeightFp8Scale);
                if (is_ada) {
                    scale_fused = true;
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        uint8_t* panel = w.tile_deq_buf + static_cast<size_t>(ti & 1) * fp8_panel_bytes;
                        if (!glimmer_dequant_tile_fp8_e4m3(qt, mat.d_ptr, panel, nullptr,
                                                           row0, tile_n, K, kWeightFp8Scale, w.stream) ||
                            !w.fp8_ada_cache.run(w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                                 reinterpret_cast<const __nv_fp8_e4m3*>(panel),
                                                 a_fp8, w.d_act_scale, y_f32 + row0, T, tile_n, K, N, alpha, w.stream)) {
                            fp8_ok = false;
                            scale_fused = false;
                            break;
                        }
                    }
                }
                if (!is_ada || !fp8_ok) {
                    fp8_ok = true;
                    scale_fused = false;
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        uint8_t* panel = w.tile_deq_buf + static_cast<size_t>(ti & 1) * fp8_panel_bytes;
                        if (!glimmer_dequant_tile_fp8_e4m3(qt, mat.d_ptr, panel, nullptr,
                                                           row0, tile_n, K, kWeightFp8Scale, w.stream) ||
                            !w.fp8_cache.run(w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                             reinterpret_cast<const __nv_fp8_e4m3*>(panel),
                                             a_fp8, y_f32 + row0, T, tile_n, K, N, alpha, w.stream)) {
                            fp8_ok = false;
                            break;
                        }
                    }
                }
                if (fp8_ok) {
                    if (!scale_fused) {
                        const int64_t total_y = static_cast<int64_t>(T) * static_cast<int64_t>(N);
                        k_scale_f32_dev<<<static_cast<unsigned>((total_y + 255) / 256), 256, 0, w.stream>>>(
                            y_f32, total_y, w.d_act_scale);
                    }
                    return;
                }
            }
        }

        // 4b-sm86. Ampere sm_86 High-Throughput Prefill (disabled by --no-fp8-prefill / GLIMMER_BF16_PREFILL=1):
        //   Default: Per-Token Scaled FP16-16F (142 TFLOPS, Pos0KL < 0.0015, 0 HC-flips).
        //   Opt-in GLIMMER_SM86_INT8_PREFILL=1: Hybrid Direct Q4_K->INT8 IMMA (284 TOPS, K<=8192) + Scaled FP16-16F (ffn_down).
        if (use_sm86_fast_prefill && w.sm_major == 8 && w.sm_minor == 6 &&
            T >= 16 && T <= 16384 && (K & 7) == 0 && (N & 3) == 0 && w.lt_ws != nullptr) {
            const bool want_i8 = flags.sm86_int8_prefill && (K <= 8192);
            const bool want_f16 = !want_i8;
            if (want_i8) {
                auto* x_i8 = reinterpret_cast<int8_t*>(w.x_f16);
                auto* s_x  = reinterpret_cast<float*>(w.lt_ws);
                auto* s_w  = s_x + 16384;
                if (w.x_f16_fmt != ActBufFormat::Int8Row) {
                    k_f32_to_i8_rowscale<<<T, 256, 0, w.stream>>>(x_f32, x_i8, s_x, T, K);
                    w.x_f16_fmt = ActBufFormat::Int8Row;
                    w.q8_1_valid = false;
                }
                const bool direct_q4k = (qt == 12 && (K & 255) == 0 && mat.d_repack == nullptr);
                const size_t panel_cap = direct_q4k ? w.tile_deq_pool_bytes : w.tile_deq_panel_bytes;
                int max_tile_rows = static_cast<int>(
                    (panel_cap / (direct_q4k ? sizeof(int8_t) : sizeof(__nv_bfloat16))) / static_cast<size_t>(K));
                if (max_tile_rows >= 64) max_tile_rows &= ~63;
                else if (max_tile_rows >= 16) max_tile_rows &= ~15;
                max_tile_rows = std::min(max_tile_rows, 32768);
                if (max_tile_rows >= 16) {
                    auto* panel_bf16 = reinterpret_cast<__nv_bfloat16*>(w.tile_deq_buf);
                    auto* panel_i8   = direct_q4k
                        ? reinterpret_cast<int8_t*>(w.tile_deq_buf)
                        : reinterpret_cast<int8_t*>(w.tile_deq_buf + w.tile_deq_panel_bytes);
                    const int32_t alpha_i32 = 1;
                    const int32_t beta_i32 = 0;
                    for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        if (direct_q4k) {
                            if (mat.sm86_tiled_kind == tiled86::kQ4K) {
                                if (!tiled86::launch_dequant_q4k_tiled_i8_rowscale(
                                        mat.d_ptr, panel_i8, s_w, row0, tile_n, K, w.stream)) {
                                    throw std::runtime_error("tiled86::launch_dequant_q4k_tiled_i8_rowscale failed");
                                }
                            } else {
                                k_dequant_q4k_tile_i8_rowscale<<<tile_n, 256, 0, w.stream>>>(
                                    static_cast<const uint8_t*>(mat.d_ptr), panel_i8, s_w, row0, tile_n, K);
                            }
                        } else {
                            const bool deq_ok = tiled86::is_inplace_tiled(mat.sm86_tiled_kind)
                                ? tiled86::launch_dequant_tiled_bf16(mat.sm86_tiled_kind, mat.d_ptr, panel_bf16, row0, tile_n, K, w.stream)
                                : (r4_tiled_ptr(mat) != nullptr
                                    ? tiled86::launch_dequant_r4_tiled_bf16(mat.repack_mode, r4_tiled_ptr(mat), panel_bf16, row0, tile_n, K, w.stream)
                                    : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                                        ? r4::launch_dequant_r4_tile_bf16(mat.repack_mode, mat.d_repack, panel_bf16, row0, tile_n, K, w.stream)
                                        : glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel_bf16, row0, tile_n, K, w.stream)));
                            if (!deq_ok) {
                                throw std::runtime_error("glimmer_dequant_tile_bf16 (sm86 i8) failed for qtype=" + std::to_string(qt));
                            }
                            k_bf16_to_i8_rowscale<<<tile_n, 256, 0, w.stream>>>(panel_bf16, panel_i8, s_w, tile_n, K);
                        }
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, T, K, &alpha_i32,
                            panel_i8, CUDA_R_8I, K,
                            x_i8, CUDA_R_8I, K,
                            &beta_i32, reinterpret_cast<int32_t*>(y_f32 + row0), CUDA_R_32I, N,
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx sm86 INT8 IMMA failed status=" + std::to_string(int(st)));
                        }
                        const int total4 = T * (tile_n >> 2);
                        k_i32_to_f32_scale_inplace<<<(total4 + 255) / 256, 256, 0, w.stream>>>(
                            y_f32, s_w, s_x, nvfp4_s, tile_n, T, N, row0);
                    }
                    return;
                }
            } else if (want_f16) {
                auto* s_x = reinterpret_cast<float*>(w.lt_ws);
                if (w.x_f16_fmt != ActBufFormat::Fp16Scaled) {
                    k_f32_to_f16_rowscale<<<T, 256, 0, w.stream>>>(x_f32, w.x_f16, s_x, T, K);
                    w.x_f16_fmt = ActBufFormat::Fp16Scaled;
                    w.q8_1_valid = false;
                }
                const bool big_pool = (w.tile_deq_pool_bytes >= 64ull * kMiB);
                const size_t y_buf_bytes = big_pool ? (w.tile_deq_pool_bytes / 4u)
                                                    : (DeviceWorkspace::kLtWsBytes - 256u * 1024u);
                const size_t panel_bytes = big_pool ? (w.tile_deq_pool_bytes - y_buf_bytes)
                                                    : w.tile_deq_panel_bytes;
                auto* y_f16 = big_pool
                    ? reinterpret_cast<__half*>(w.tile_deq_buf + panel_bytes)
                    : reinterpret_cast<__half*>(static_cast<uint8_t*>(w.lt_ws) + 256u * 1024u);
                const size_t y_f16_cap = y_buf_bytes / sizeof(__half);
                int max_tile_rows = static_cast<int>(std::min<size_t>(
                    (panel_bytes / sizeof(__half)) / static_cast<size_t>(K),
                    y_f16_cap / static_cast<size_t>(T)));
                if (max_tile_rows >= 64) max_tile_rows &= ~63;
                else if (max_tile_rows >= 16) max_tile_rows &= ~15;
                if (max_tile_rows >= 16) {
                    const __half alpha_h = __float2half(1.0f);
                    const __half beta_h  = __float2half(0.0f);
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        auto* panel = big_pool
                            ? reinterpret_cast<__half*>(w.tile_deq_buf)
                            : reinterpret_cast<__half*>(w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                        const bool deq_ok = tiled86::is_inplace_tiled(mat.sm86_tiled_kind)
                            ? tiled86::launch_dequant_tiled_fp16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                            : (r4_tiled_ptr(mat) != nullptr
                                ? tiled86::launch_dequant_r4_tiled_fp16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                                : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                                    ? r4::launch_dequant_r4_tile_fp16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                                    : glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
                        if (!deq_ok) {
                            throw std::runtime_error("glimmer_dequant_tile_fp16 (sm86 16F) failed for qtype=" + std::to_string(qt));
                        }
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, T, K, &alpha_h,
                            panel, CUDA_R_16F, K,
                            w.x_f16, CUDA_R_16F, K,
                            &beta_h, y_f16, CUDA_R_16F, tile_n,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx sm86 FP16-16F failed status=" + std::to_string(int(st)));
                        }
                        const int total = T * tile_n;
                        k_f16_to_f32_rowscale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                            y_f16, y_f32, s_x, nvfp4_s, tile_n, T, N, row0);
                    }
                    return;
                }
            }
        }

        // 4b. SM80+ BF16 Tensor Core tiled prefill (double-buffered across w.tile_deq_panel_bytes).
        if (w.sm_major >= 8) {
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("BF16 tile unpack pool too small for K=" + std::to_string(K));
            }
            const float alpha = nvfp4_s;
            const float beta = 0.0f;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__nv_bfloat16*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                const bool deq_ok = tiled86::is_inplace_tiled(mat.sm86_tiled_kind)
                    ? tiled86::launch_dequant_tiled_bf16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                    : (r4_tiled_ptr(mat) != nullptr
                        ? tiled86::launch_dequant_r4_tiled_bf16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                        : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                            ? r4::launch_dequant_r4_tile_bf16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                            : glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
                if (!deq_ok) {
                    throw std::runtime_error("glimmer_dequant_tile_bf16 failed for qtype=" + std::to_string(qt));
                }
                const auto st = cublasGemmEx(
                    w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tile_n, T, K, &alpha,
                    panel, CUDA_R_16BF, K,
                    x_bf16, CUDA_R_16BF, K,
                    &beta, y_f32 + row0, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw CudaError("cublasGemmEx tiled BF16 prefill failed status=" + std::to_string(int(st)) +
                                    " qtype=" + std::to_string(qt));
                }
            }
            return;
        }

        // 4c. Pre-SM80 (SM75 / SM70) FP16 Tensor Core tiled prefill (32 MiB double-buffered).
        if (w.x_f16_fmt != ActBufFormat::Fp16) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.x_f16_fmt = ActBufFormat::Fp16;
            w.q8_1_valid = false;
        }
        int max_tile_rows = static_cast<int>((DeviceWorkspace::kTileDeqPanelBytes / sizeof(__half)) /
                                             static_cast<size_t>(K));
        if (max_tile_rows >= 64) max_tile_rows &= ~63;
        else if (max_tile_rows >= 16) max_tile_rows &= ~15;
        if (max_tile_rows < 1) {
            throw std::runtime_error("FP16 tile unpack pool too small for K=" + std::to_string(K));
        }
        const float alpha = nvfp4_s;
        const float beta = 0.0f;
        for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
            const int tile_n = std::min(max_tile_rows, N - row0);
            auto* panel = reinterpret_cast<__half*>(
                w.tile_deq_buf + static_cast<size_t>(ti & 1) * DeviceWorkspace::kTileDeqPanelBytes);
            const bool deq_ok = tiled86::is_inplace_tiled(mat.sm86_tiled_kind)
                ? tiled86::launch_dequant_tiled_fp16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                : (r4_tiled_ptr(mat) != nullptr
                    ? tiled86::launch_dequant_r4_tiled_fp16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                    : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                        ? r4::launch_dequant_r4_tile_fp16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                        : glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
            if (!deq_ok) {
                throw std::runtime_error("glimmer_dequant_tile_fp16 failed for qtype=" + std::to_string(qt));
            }
            const auto st = cublasGemmEx(
                w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tile_n, T, K, &alpha,
                panel, CUDA_R_16F, K,
                w.x_f16, CUDA_R_16F, K,
                &beta, y_f32 + row0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw CudaError("cublasGemmEx tiled FP16 prefill failed status=" + std::to_string(int(st)) +
                                " qtype=" + std::to_string(qt));
            }
        }
    }

    // ---- Shared FFN Layer Helper (Hybrid CPU+GPU Overlap, Fused T=1..3 SwiGLU, TC16, and Prefill) ----

    void run_gpu_ffn_slice(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                           int T, int ff_dim, bool is_batched_decode) {
        const int H = model.cfg.n_embd;
        const bool prepacked_gu = (T >= 1 && T <= 3 &&
                                   lw.wffn_gate.nvfp4_prepacked && lw.wffn_up.nvfp4_prepacked);
        if (prepacked_gu && w.ffn_q8_1 != nullptr &&
            !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0)) {
            prof_op_cat = 3;
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!nvfp4lt::launch_gemv_prepacked_swiglu_to_q8_1(
                    lw.wffn_gate.d_nvfp4_fp4, lw.wffn_gate.d_nvfp4_sf, lw.wffn_gate.nvfp4_kb16_pad,
                    lw.wffn_gate.nvfp4_scale,
                    lw.wffn_up.d_nvfp4_fp4, lw.wffn_up.d_nvfp4_sf, lw.wffn_up.nvfp4_kb16_pad,
                    lw.wffn_up.nvfp4_scale,
                    w.q8_1, nullptr, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_swiglu_to_q8_1 failed on layer " +
                                         std::to_string(l));
            }
            prof_op_cat = 4;
            if (lw.wffn_down.nvfp4_prepacked) {
                if (!nvfp4lt::launch_gemv_prepacked_q8_1(
                        lw.wffn_down.d_nvfp4_fp4, lw.wffn_down.d_nvfp4_sf, lw.wffn_down.nvfp4_kb16_pad,
                        w.ffn_q8_1, w.branch, ff_dim, H, T, lw.wffn_down.nvfp4_scale, w.stream)) {
                    throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_q8_1 down failed on layer " +
                                             std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                       w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                maybe_apply_nvfp4_scale(w, lw.wffn_down, w.branch, T);
            }
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            prof_op_cat = -1;
            return;
        }
        if (T >= 1 && T <= 3 &&
            lw.wffn_gate.sm86_tiled_kind == tiled86::kQ4K &&
            lw.wffn_up.sm86_tiled_kind == tiled86::kQ4K &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            (ff_dim & 31) == 0) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            prof_op_cat = 3;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!tiled86::launch_q4k_tiled_ffn_gu_gemv(
                    lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1,
                    w.ffn_act, w.ffn_q8_1, H, ff_dim, T, direct_q8_dn, w.stream)) {
                throw std::runtime_error("tiled86::launch_q4k_tiled_ffn_gu_gemv failed on layer " + std::to_string(l));
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                qtype_stats[12].ms += ms; qtype_stats[12].calls += 2; qtype_stats[12].bytes += btot;
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr &&
                           (lw.wffn_down.d_repack == nullptr || lw.wffn_down.d_ptr == nullptr ||
                            lw.wffn_down.repack_mode == r4::R4_IQ3S_32 || lw.wffn_down.repack_mode == r4::R4_IQ3XXS_32)) {
                    dn_ok = tiled86::launch_r4_tiled_gemv(lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                } else {
                    dn_ok = glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("tiled86 ffn_down T<=3 failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }
        const bool can_fused_swiglu_gemv =
            (T >= 1 && T <= 3 &&
             lw.wffn_gate.d_ptr != nullptr && lw.wffn_up.d_ptr != nullptr &&
             r4_tiled_ptr(lw.wffn_gate) == nullptr && r4_tiled_ptr(lw.wffn_up) == nullptr &&
             !w.sm120_w2.supports_decode(lw.wffn_gate.qtype, T, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr) &&
             !d_ptr_is_tiled(lw.wffn_gate) &&
             !d_ptr_is_tiled(lw.wffn_up) &&
             !lw.wffn_gate.packed && !lw.wffn_up.packed && !lw.wffn_down.packed &&
             !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
             !lw.wffn_down.nvfp4_prepacked &&
             !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
             lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f);

        prof_op_cat = 3;
        if (can_fused_swiglu_gemv) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (direct_q8_dn) {
                if (!glimmer_gemv_ffn_swiglu_to_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_to_q8_1 failed on layer " + std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_ffn_swiglu_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_q8_1 failed on layer " + std::to_string(l));
                }
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms;
                op_stats[3].calls += 2;
                op_stats[3].bytes += btot;
                if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                    lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                    qtype_stats[lw.wffn_gate.qtype].ms += ms;
                    qtype_stats[lw.wffn_gate.qtype].calls += 2;
                    qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                }
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr &&
                           (lw.wffn_down.d_repack == nullptr || lw.wffn_down.d_ptr == nullptr ||
                            lw.wffn_down.repack_mode == r4::R4_IQ3S_32 || lw.wffn_down.repack_mode == r4::R4_IQ3XXS_32)) {
                    dn_ok = tiled86::launch_r4_tiled_gemv(lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                } else {
                    dn_ok = glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_q8 = w.q8_1_valid;
        const bool sm120_handles_dn =
            w.sm120_w2.available() && !lw.wffn_down.packed && !lw.wffn_down.nvfp4_prepacked &&
            lw.wffn_down.nvfp4_scale == 1.0f &&
            (w.sm120_w2.supports_decode(lw.wffn_down.qtype, T, lw.wffn_down.n_out, ff_dim, lw.wffn_down.d_ptr) ||
             w.sm120_w2.supports_prefill(lw.wffn_down.qtype, T, lw.wffn_down.n_out, ff_dim, lw.wffn_down.d_ptr));
        const bool fuse_q8_epi_ffn = flags.fuse_q8_epi && !sm120_handles_dn;
        const bool can_fuse_dn_nvfp4 = fuse_q8_epi_ffn &&
                                       ((ff_dim & 31) == 0) &&
                                       will_use_nvfp4_lt(w, lw.wffn_down, T, is_batched_decode);
        const bool can_fuse_dn = !can_fuse_dn_nvfp4 && fuse_q8_epi_ffn &&
                                 ((ff_dim & 31) == 0) &&
                                 will_use_q8_1_proj(w, lw.wffn_down, T, is_batched_decode);
        bool ffn_fused_done = false;
        // Zero-copy fused sm_86 R4Tiled OR In-Place Tiled (Q4K/Q3K/Q2K/IQ4XS) Gate+Up -> SwiGLU -> Q8_1 -> Down (T=4..64).
        const bool can_r4_tiled_gu = (r4_tiled_ptr(lw.wffn_gate) != nullptr &&
                                      r4_tiled_ptr(lw.wffn_up) != nullptr);
        const bool can_inp_tiled_gu = (lw.wffn_gate.sm86_tiled_kind == lw.wffn_up.sm86_tiled_kind &&
                                       (lw.wffn_gate.sm86_tiled_kind == tiled86::kQ4K ||
                                        lw.wffn_gate.sm86_tiled_kind == tiled86::kQ3K ||
                                        lw.wffn_gate.sm86_tiled_kind == tiled86::kQ2K ||
                                        lw.wffn_gate.sm86_tiled_kind == tiled86::kIQ4XS));
        if (can_fuse_dn && allow_tc16(w) && T >= 4 && T <= 64 &&
            w.ffn_q8_1 != nullptr && (can_r4_tiled_gu || can_inp_tiled_gu) &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !is_float_qtype(lw.wffn_down.qtype) && lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!reuse_ffn_q8) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool gu_ok = can_r4_tiled_gu
                ? tiled86::launch_r4_tiled_ffn_gu_hetero_tc(
                    lw.wffn_gate.repack_mode, r4_tiled_ptr(lw.wffn_gate),
                    lw.wffn_up.repack_mode, r4_tiled_ptr(lw.wffn_up),
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.stream)
                : tiled86::launch_tiled_ffn_gu_tc(
                    lw.wffn_gate.sm86_tiled_kind, lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.stream);
            if (gu_ok) {
                if (time_gu) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                    op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                    if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms;
                        qtype_stats[lw.wffn_gate.qtype].calls += 2;
                        qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                    }
                }
                prof_op_cat = 4;
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr) {
                    bool split_done = false;
                    const int Ntot = lw.wffn_down.n_out;
                    if (w.pipe_down_req && w.pipe_tmp[0] != nullptr && w.pipe_tmp[1] != nullptr &&
                        T >= 4 && T <= 16 && lw.wffn_down.repack_mode >= 0 &&
                        (Ntot & 127) == 0 && (ff_dim & 255) == 0) {
                        const int N0 = ((Ntot * 3 / 4) / 64) * 64;
                        const int N1 = Ntot - N0;
                        const bool ok0 = N0 > 64 && N1 >= 64 && tiled86::launch_r4_tiled_tc_subrange(
                            lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.pipe_tmp[0],
                            ff_dim, N0, 0, w.kv_part_o, w.kv_part_o_floats, T, w.stream);
                        if (ok0) {
                            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h0.get(), w.stream));
                            const bool ok1 = tiled86::launch_r4_tiled_tc_subrange(
                                lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.pipe_tmp[1],
                                ff_dim, N1, N0, w.kv_part_o, w.kv_part_o_floats, T, w.stream);
                            if (ok1) {
                                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h1.get(), w.stream));
                                split_done = true;
                            }
                        }
                    }
                    if (split_done) {
                        dn_ok = true;
                        w.pipe_down_done = true;
                    } else {
                        dn_ok = tiled86::launch_r4_tiled_tc(
                            lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch,
                            w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                    }
                } else if (lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                    dn_ok = r4::launch_r4_tc(
                        lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                        w.sm_major, w.sm_minor, w.sm_count, w.stream);
                } else {
                    dn_ok = (!std::getenv("GLIMMER_NO_AMP86") &&
                             amp86::launch_amp86_tc(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, tc16_bm_mode)) ||
                            glimmer_tc16_dispatch(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream) ||
                            glimmer_gemv_q8_1(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("tiled86 unified zero-copy ffn_down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        // Zero-copy fused R4 Gate+Up -> SwiGLU -> Q8_1 -> Down (SM80+, T=4..32, eliminates FP32 HBM round-trip!).
        if (can_fuse_dn && allow_tc16(w) && w.sm_major >= 8 && T >= 4 && T <= 32 &&
            !w.sm120_w2.supports_decode(lw.wffn_gate.qtype, T, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr) &&
            w.ffn_q8_1 != nullptr &&
            lw.wffn_gate.sm86_tiled_kind != tiled86::kR4 && lw.wffn_up.sm86_tiled_kind != tiled86::kR4 &&
            lw.wffn_gate.d_repack != nullptr && lw.wffn_up.d_repack != nullptr &&
            lw.wffn_gate.repack_mode >= 0 && lw.wffn_gate.repack_mode == lw.wffn_up.repack_mode &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !is_float_qtype(lw.wffn_down.qtype) && lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!reuse_ffn_q8) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (r4::launch_r4_ffn_gu_swiglu_q8_1(
                    lw.wffn_gate.repack_mode, lw.wffn_gate.d_repack, lw.wffn_up.d_repack,
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.sm_major, w.stream)) {
                if (time_gu) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                    op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                    if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms;
                        qtype_stats[lw.wffn_gate.qtype].calls += 2;
                        qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                    }
                }
                prof_op_cat = 4;
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr) {
                    dn_ok = tiled86::launch_r4_tiled_tc(
                        lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                }
                if (!dn_ok && lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                    dn_ok = r4::launch_r4_tc(
                        lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                        w.sm_major, w.sm_minor, w.sm_count, w.stream);
                }
                if (!dn_ok && !std::getenv("GLIMMER_NO_AMP86") &&
                    w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6)) {
                    dn_ok = amp86::launch_amp86_tc(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, w.stream, tc16_bm_mode);
                }
                if (!dn_ok && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
                    dn_ok = ada_sm89::launch_ada_tc_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                }
                if (!dn_ok) {
                    dn_ok = glimmer_tc16_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                }
                if (!dn_ok) {
                    dn_ok = glimmer_gemv_q8_1(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("r4 fused ffn_down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        if (can_fuse_dn && allow_tc16(w) && T >= 4 && T <= 32 &&
            !w.sm120_w2.supports_decode(lw.wffn_gate.qtype, T, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr) &&
            lw.wffn_gate.sm86_tiled_kind == tiled86::kNone && lw.wffn_up.sm86_tiled_kind == tiled86::kNone &&
            lw.wffn_gate.qtype == 12 && lw.wffn_up.qtype == 12 &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked) {
            if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && T >= 4 && T <= 32 &&
                w.ffn_q8_1 != nullptr && !is_float_qtype(lw.wffn_down.qtype) &&
                lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
                const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_ffn_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (ada_sm89::launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(
                        lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                        lw.wffn_gate.n_in, ff_dim, T, w.stream)) {
                    if (time_gu) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                        op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                        qtype_stats[12].ms += ms; qtype_stats[12].calls += 2; qtype_stats[12].bytes += btot;
                    }
                    prof_op_cat = 4;
                    const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                    if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                    bool dn_ok = ada_sm89::launch_ada_tc_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                    if (!dn_ok) {
                        dn_ok = glimmer_tc16_dispatch(
                            lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                            ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                    }
                    if (!dn_ok) {
                        throw std::runtime_error("ada fused ffn_down failed on layer " + std::to_string(l));
                    }
                    if (time_dn) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                        if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                            qtype_stats[lw.wffn_down.qtype].ms += ms;
                            qtype_stats[lw.wffn_down.qtype].calls += 1;
                            qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                        }
                    }
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    prof_op_cat = -1;
                    return;
                }
            } else if (T >= 4 && T <= 16) {
                const bool zero_copy_q4k = (w.sm_major >= 8 && w.ffn_q8_1 != nullptr &&
                                            !is_float_qtype(lw.wffn_down.qtype) &&
                                            lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0);
                const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_ffn_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                void* q8_dst = zero_copy_q4k ? w.ffn_q8_1 : static_cast<void*>(w.ffn_act);
                if (tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(
                        lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, q8_dst,
                        lw.wffn_gate.n_in, ff_dim, T, w.stream)) {
                    if (time_gu) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                        op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                        qtype_stats[12].ms += ms; qtype_stats[12].calls += 2; qtype_stats[12].bytes += btot;
                    }
                    if (zero_copy_q4k) {
                        prof_op_cat = 4;
                        const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                        if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                        bool dn_ok = false;
                        if (lw.wffn_down.qtype == 12 && w.kv_part_o != nullptr && tc16_bm_mode == 0) {
                            dn_ok = tc16::launch_tc16_q4k_splitk(
                                lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, 0, 0, use_q4k_group_repack);
                        }
                        if (!dn_ok && use_q4k_group_repack && lw.wffn_down.qtype == 12) {
                            const int eff_bm = (tc16_bm_mode != 0) ? tc16_bm_mode : 32;
                            dn_ok = tc16::launch_tc16_wide(
                                12, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, eff_bm, true);
                        }
                        if (!dn_ok && lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                            dn_ok = r4::launch_r4_tc(
                                lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                                w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                                w.sm_major, w.sm_minor, w.sm_count, w.stream);
                        }
                        if (!dn_ok) {
                            const int eff_bm = (tc16_bm_mode != 0) ? tc16_bm_mode : 32;
                            dn_ok = glimmer_tc16_dispatch(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, eff_bm, w.stream);
                        }
                        if (!dn_ok) {
                            dn_ok = glimmer_gemv_q8_1(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream);
                        }
                        if (!dn_ok) {
                            throw std::runtime_error("tc16 zero-copy ffn_down failed on layer " + std::to_string(l));
                        }
                        if (time_dn) {
                            cudaEventRecord(ev_op1.get(), w.stream);
                            cudaEventSynchronize(ev_op1.get());
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                            op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                            if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                                qtype_stats[lw.wffn_down.qtype].ms += ms;
                                qtype_stats[lw.wffn_down.qtype].calls += 1;
                                qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                            }
                        }
                        w.q8_1_valid = false;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        prof_op_cat = -1;
                        return;
                    }
                    const size_t ffn_q8_bytes = static_cast<size_t>(T) * (static_cast<size_t>(ff_dim) >> 5) * 36u;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.q8_1, w.ffn_act, ffn_q8_bytes, cudaMemcpyDeviceToDevice, w.stream));
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    ffn_fused_done = true;
                }
            }
        }
        bool reuse_dn = false;
        if (ffn_fused_done) {
            reuse_dn = true;
        } else {
            project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, is_batched_decode);
            project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, is_batched_decode);
            if (can_fuse_dn_nvfp4 &&
                nvfp4lt::launch_swiglu_quant_nvfp4_lt(
                    w.ffn_g, w.ffn_u, T, ff_dim,
                    reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                w.nvfp4_act_has_dyn_scale = false;
                w.q8_1_valid = false;
                reuse_dn = true;
            } else if (can_fuse_dn) {
                kernels::launch_swiglu_quant_q8_1(
                    w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * ff_dim, false, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_dn = true;
            } else {
                kernels::k_swiglu_inplace<<<(((T * ff_dim + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                    w.ffn_g, w.ffn_u, T * ff_dim);
            }
        }
        prof_op_cat = 4;
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, reuse_dn, is_batched_decode);
        prof_op_cat = -1;
    }

    // #11340: GPU-streamed host FFN execution for prefill (T >= 16).
    // Streams raw quantized host FFN row-chunks through 2x 8 MiB ping-pong GPU staging buffers
    // on copy_in_stream overlapped with Tensor Core project() on w.stream (~25-70x faster than CPU prefill!).
    bool run_gpu_streamed_host_ffn(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                                   int T, int slot, bool is_batched_decode) {
        const auto& hf = lw.host_ffn;
        const int H = model.cfg.n_embd;
        if (!w.d_ffn_stage[0] || !w.d_ffn_stage[1] || w.ffn_stage_bytes == 0) return false;
        const size_t gu_stride = std::max(hf.gate_row_stride, hf.up_row_stride);
        if (gu_stride == 0 || hf.down_row_stride == 0) return false;

        int gu_chunk = std::min(static_cast<int>(w.ffn_stage_bytes / gu_stride) & ~63,
                                (model.cfg.n_ff / 2) & ~63);
        int dn_chunk = std::min(static_cast<int>(w.ffn_stage_bytes / hf.down_row_stride) & ~63,
                                model.cfg.n_ff & ~63);
        if (gu_chunk < 64 || dn_chunk < 64) return false;

        // Arena A (w.ffn_act) and Arena B (w.ffn_u / w.branch) are distinct buffers of size [max_t, I].
        // Run the host FFN slice FIRST so Arena B is 100% free for non-aliasing tmp_g/tmp_u/tmp_dn,
        // then run run_gpu_ffn_slice SECOND (which writes w.branch without touching w.d_y_cpu[slot]).

        // 1. Stream gate + up row-chunks -> w.ffn_act (Arena A) using Arena B for tmp_g and tmp_u.
        bool stage_busy[2] = {false, false};
        bool x_q8_ready = false;
        for (int r0 = 0; r0 < hf.cpu_ff; r0 += gu_chunk) {
            const int cur_r = std::min(gu_chunk, hf.cpu_ff - r0);
            const size_t g_bytes = static_cast<size_t>(cur_r) * hf.gate_row_stride;
            const size_t u_bytes = static_cast<size_t>(cur_r) * hf.up_row_stride;
            float* tmp_g = w.ffn_u;
            float* tmp_u = w.ffn_u + static_cast<size_t>(T) * static_cast<size_t>(cur_r);

            if (stage_busy[0]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[0].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[0], hf.gate.data() + static_cast<size_t>(r0) * hf.gate_row_stride,
                g_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[0].get(), w.copy_in_stream));

            if (stage_busy[1]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[1].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[1], hf.up.data() + static_cast<size_t>(r0) * hf.up_row_stride,
                u_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[1].get(), w.copy_in_stream));

            GpuMatrix mg{};
            mg.d_ptr = w.d_ffn_stage[0];
            mg.qtype = hf.gate_qtype;
            mg.n_in = H;
            mg.n_out = cur_r;
            mg.bytes = g_bytes;
            mg.device = w.dev;
            mg.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[0].get(), 0));
            project(w, mg, w.x_norm, tmp_g, T, x_q8_ready, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[0].get(), w.stream));
            stage_busy[0] = true;
            x_q8_ready = true;

            GpuMatrix mu{};
            mu.d_ptr = w.d_ffn_stage[1];
            mu.qtype = hf.up_qtype;
            mu.n_in = H;
            mu.n_out = cur_r;
            mu.bytes = u_bytes;
            mu.device = w.dev;
            mu.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[1].get(), 0));
            project(w, mu, w.x_norm, tmp_u, T, true, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[1].get(), w.stream));
            stage_busy[1] = true;

            const int total_elems = T * cur_r;
            k_swiglu_scatter_cols<<<(total_elems + 255) / 256, 256, 0, w.stream>>>(
                tmp_g, tmp_u, w.ffn_act, T, cur_r, hf.cpu_ff, r0);
        }

        // 2. Stream down row-chunks: w.ffn_act (Arena A) -> tmp_dn (Arena B) -> w.d_y_cpu[slot] [T, H].
        bool act_q8_ready = false;
        int chunk_idx = 0;
        for (int r0 = 0; r0 < H; r0 += dn_chunk, ++chunk_idx) {
            const int cur_r = std::min(dn_chunk, H - r0);
            const size_t d_bytes = static_cast<size_t>(cur_r) * hf.down_row_stride;
            const int s = chunk_idx & 1;

            if (stage_busy[s]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[s].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[s], hf.down.data() + static_cast<size_t>(r0) * hf.down_row_stride,
                d_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[s].get(), w.copy_in_stream));

            GpuMatrix md{};
            md.d_ptr = w.d_ffn_stage[s];
            md.qtype = hf.down_qtype;
            md.n_in = hf.cpu_ff;
            md.n_out = cur_r;
            md.bytes = d_bytes;
            md.device = w.dev;
            md.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[s].get(), 0));
            project(w, md, w.ffn_act, w.ffn_u, T, act_q8_ready, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[s].get(), w.stream));
            stage_busy[s] = true;
            act_q8_ready = true;

            const int total_elems = T * cur_r;
            k_scatter_cols<<<(total_elems + 255) / 256, 256, 0, w.stream>>>(
                w.ffn_u, w.d_y_cpu[slot], T, cur_r, H, r0);
        }

        // Ensure copy_in_stream will not race with next layer's use of staging buffers.
        for (int s = 0; s < 2; ++s) {
            if (stage_busy[s]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[s].get(), 0));
            }
        }

        // 3. Compute GPU-resident FFN slice SECOND (w.x_norm is untouched; writes w.branch without touching w.d_y_cpu[slot]).
        if (hf.gpu_ff > 0) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }
        return true;
    }

    void run_ffn_and_post_norm(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool is_batched_decode,
                               bool emit_next_q8 = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, l, lw, T, cfg.n_ff, is_batched_decode);
            const bool next_is_w2 = (l + 1 < cfg.n_layers) &&
                w.sm120_w2.supports_decode(model.layers[l + 1].wq.qtype, T,
                                           model.layers[l + 1].wq.n_out, model.layers[l + 1].wq.n_in,
                                           model.layers[l + 1].wq.d_ptr);
            if (w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) && next_is_w2 &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                                            T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                return;
            }
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }
            return;
        }

        // Hybrid CPU+GPU overlapped FFN execution (2 private non-aliased slots!).
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;

        // #11340: For prefill / multi-token batches (T >= 16), streaming raw quantized host FFN chunks
        // over PCIe to GPU Tensor Cores is 25-70x faster than CPU FFN!
        static const bool force_cpu_prefill =
            (std::getenv("STRATA_GLIMMER_CPU_FFN_PREFILL") != nullptr &&
             std::atoi(std::getenv("STRATA_GLIMMER_CPU_FFN_PREFILL")) != 0);
        if (!force_cpu_prefill && T >= 16 && run_gpu_streamed_host_ffn(w, l, lw, T, slot, is_batched_decode)) {
            const float* branch_ptr = w.branch;
            if (hf.gpu_ff > 0) {
                kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
            } else {
                branch_ptr = w.d_y_cpu[slot];
            }
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }
            return;
        }

        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        // 1. Kick off async D2H of normalized X on copy_out_stream.
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_x_ready.get(), w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_out_stream, w.ev_x_ready.get(), 0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.h_ffn_x[slot].get(), w.x_norm, x_bytes, cudaMemcpyDeviceToHost, w.copy_out_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_d2h_done.get(), w.copy_out_stream));

        // 2. Submit GPU FFN slice concurrently on w.stream while D2H + CPU FFN execute!
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }

        // 3. Wait for D2H X (and ensure previous H2D from h_ffn_y[slot] finished), then compute CPU FFN slice.
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_d2h_done.get()));
        if (w.slot_h2d_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_h2d_slot_done[slot].get()));
            w.slot_h2d_pending[slot] = false;
        }

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        // Pre-size shared act_mid quant buffer so Phase 1 workers quantize their own 256-elem groups in L1 before barrier!
        w.cpu_ffn_a_act.T = T;
        w.cpu_ffn_a_act.K = hf.cpu_ff;
        w.cpu_ffn_a_act.f32 = nullptr;
        const bool need_q80_down = (hf.down_qtype == kQTypeQ4_0 || hf.down_qtype == kQTypeQ4_1 ||
                                    hf.down_qtype == kQTypeQ5_0 || hf.down_qtype == kQTypeQ5_1 ||
                                    hf.down_qtype == kQTypeQ8_0 || hf.down_qtype == kQTypeIQ4_NL ||
                                    hf.down_qtype == kQTypeMXFP4 || hf.down_qtype == kQTypeNVFP4 ||
                                    hf.down_qtype == kQTypeQ2_0);
        const bool need_q8k_down = (hf.down_qtype == kQTypeQ2_K || hf.down_qtype == kQTypeQ3_K ||
                                    hf.down_qtype == kQTypeQ4_K || hf.down_qtype == kQTypeQ5_K ||
                                    hf.down_qtype == kQTypeQ6_K || hf.down_qtype == kQTypeIQ2_XXS ||
                                    hf.down_qtype == kQTypeIQ2_XS || hf.down_qtype == kQTypeIQ3_XXS ||
                                    hf.down_qtype == kQTypeIQ1_S || hf.down_qtype == kQTypeIQ3_S ||
                                    hf.down_qtype == kQTypeIQ2_S || hf.down_qtype == kQTypeIQ4_XS ||
                                    hf.down_qtype == kQTypeIQ1_M);
        w.cpu_ffn_a_act.has_q80 = need_q80_down;
        w.cpu_ffn_a_act.has_q8k = need_q8k_down;
        if (need_q80_down) {
            const size_t need_q80 = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff / 32);
            if (w.cpu_ffn_a_act.q80.size() < need_q80) w.cpu_ffn_a_act.q80.resize(need_q80);
        }
        if (need_q8k_down) {
            const size_t need_q8k = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff / 256);
            if (w.cpu_ffn_a_act.q8k.size() < need_q8k) w.cpu_ffn_a_act.q8k.resize(need_q8k);
        }
        p.a_act = &w.cpu_ffn_a_act;
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) {
            cpu_ffn_slice_worker(p, wid, nw);
        });

        // 4. Async H2D of Y_cpu into private d_y_cpu[slot] on copy_in_stream (after previous GPU read finished).
        if (w.slot_y_consumed_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_cpu_y_consumed[slot].get(), 0));
            w.slot_y_consumed_pending[slot] = false;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_done.get(), w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_slot_done[slot].get(), w.copy_in_stream));
        w.slot_h2d_pending[slot] = true;

        // 5. Sum Y_gpu + Y_cpu BEFORE post_ffw_norm (post_norm_eps = 1e-8f).
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_h2d_done.get(), 0));
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        if (emit_next_q8) {
            kernels::launch_residual_rmsnorm_q8_1(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        } else {
            kernels::launch_residual_rmsnorm(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_cpu_y_consumed[slot].get(), w.stream));
        w.slot_y_consumed_pending[slot] = true;
    }

    // ---- Solo Attention Helper (All 6 KV Formats + Stacked wkv + Split-KV + TC Flash Prefill) ----

    void write_solo_kv_only(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int kv_cap, KvMode lkv, kernels::KvCacheFmt lfmt,
                            bool kv_stacked) {
        const auto& cfg = model.cfg;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int hm_cap = (kv_headmajor_fp16 && !use_rope && lkv == KvMode::Fp16) ? max_ctx : 0;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, nullptr, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream, true, hm_cap);
            return;
        }
        const dim3 g(static_cast<unsigned>(n_kv_l), static_cast<unsigned>(T));
        const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
        switch (lkv) {
            case KvMode::Q8_0:
                kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q5_0:
                kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_0:
                kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_1:
                kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::NvFp4:
                kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Fp16:
            default:
                kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, hm_cap);
                break;
        }
    }

    void run_solo_attention(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int sw_win, int kv_cap,
                            KvMode lkv, kernels::KvCacheFmt lfmt, bool kv_stacked, float attn_scale) {
        const auto& cfg = model.cfg;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int hm_cap = (kv_headmajor_fp16 && !use_rope && lkv == KvMode::Fp16) ? max_ctx : 0;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);

        // 1. QK-norm + RoPE + KV write.
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, w.q, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream, true, hm_cap);
        } else {
            const dim3 g(static_cast<unsigned>(n_head_l + n_kv_l), static_cast<unsigned>(T));
            const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
            switch (lkv) {
                case KvMode::Q8_0:
                    kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q5_0:
                    kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_0:
                    kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_1:
                    kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::NvFp4:
                    kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Fp16:
                default:
                    kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, hm_cap);
                    break;
            }
        }

        // 2. Attention compute (Task 18c sm_120a GQA128 / 419-TFLOPS FA2 TC prefill / 16:1 GQA TC Split-K / fallbacks).
        // 2-hm. Task 18c: Blackwell native sm_120a GQA-128 FP16 head-major global NoPE decode/verify (`kv_fp16_q8_sm120.cuh`).
        if (hm_cap > 0 && T >= 1 && T <= 32) {
            const int hm_len = std::min(hm_cap, std::max(cur_pos0 + T, cur_hm_len));
            if (w.sm120_w2.launch_gqa128_fp16(
                    w.cache_k[l], w.cache_v[l], hm_cap, hm_len, 0, w.d_pos,
                    T, n_head_l, n_kv_l, /*token_major=*/true,
                    w.q, attn_scale, w.attn_out, w.stream, pdl::is_enabled())) {
                return;
            }
        }
        const bool gqa16_std = (cfg.head_dim == 128 && n_kv_l > 0 && n_head_l == 16 * n_kv_l);
        const bool do_split = use_kv_split && w.kv_part_o != nullptr && T >= 1 && T <= kMaxDraft && gqa16_std && hm_cap == 0;
        const int bw_big_t1_splits = (w.sm_major >= 12 && w.sm_count >= 128 &&
                                      fatc::available(w.sm_major, w.sm_minor) &&
                                      fatc::supports_kv_fmt(static_cast<int>(lfmt)))
                                         ? 85
                                         : kv_splits_t1;
        const int splits = (T == 1)
                               ? ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t1, 8) : bw_big_t1_splits)
                               : ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t16, 8) : kv_splits_t16);
        const dim3 g1(static_cast<unsigned>(n_kv_l), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(splits));

        // 2a-ada. Cleanroom Non-TMA Ada sm_89 L2-Grouped FlashAttention-2 Prefill (128 SMs, 72 MB L2).
        if (T > 16 && gqa16_std && hm_cap == 0 &&
            ada_attn::available(w.sm_major, w.sm_minor) &&
            ada_attn::supports_kv_fmt(static_cast<int>(lfmt))) {
            if (ada_attn::launch_ada_attn_prompt_sm89(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                    w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, attn_scale, w.sm_major, w.sm_minor, w.stream)) {
                return;
            }
        }
        // 2a. SM80+ Tensor-Core FlashAttention-2 Prefill (Fp16 / Q8_0 / Q4_1 / NvFp4; BN=32 SWA, BN=64 Global).
        if ((T > 16 || hm_cap > 0) && gqa16_std &&
            fatc::available(w.sm_major, w.sm_minor) &&
            fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
            const int end_tokens = std::min(max_ctx, std::max(cur_pos0 + T, T));
            const size_t stage_half_bytes =
                static_cast<size_t>(end_tokens) * static_cast<size_t>(n_kv_l) * static_cast<size_t>(cfg.head_dim) * sizeof(__half);
            if (hm_cap == 0 && T > 64 && end_tokens > 1024 && sw_win == 0 && lfmt != kernels::KvCacheFmt::Fp16 &&
                w.tile_deq_buf != nullptr && w.tile_deq_pool_bytes >= 2u * stage_half_bytes &&
                (w.branch == nullptr || !fatc::prefill_bm128_ready())) {
                auto* stage_k = reinterpret_cast<__half*>(w.tile_deq_buf);
                auto* stage_v = reinterpret_cast<__half*>(w.tile_deq_buf + stage_half_bytes);
                if (fatc::launch_stage_kv_to_fp16(
                        static_cast<int>(lfmt), ck_ptr, cv_ptr, stage_k, stage_v,
                        w.d_pos, end_tokens, T, n_kv_l, w.stream) &&
                    fatc::launch_flash_prefill_gqa16_tc(
                        fatc::kKvFp16, w.q, stage_k, stage_v, w.attn_out,
                        w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                        0, end_tokens, attn_scale, w.sm_major, w.stream)) {
                    return;
                }
            }
            const size_t tok_bytes = 2u * static_cast<size_t>(n_kv_l) * static_cast<size_t>(cfg.head_dim) * sizeof(__half);
            const int seg_tokens = static_cast<int>(std::min<size_t>(w.tile_deq_pool_bytes / tok_bytes, 1u << 30)) & ~63;
            if (hm_cap == 0 && T > 64 && end_tokens > 1024 && sw_win == 0 && lfmt != kernels::KvCacheFmt::Fp16 &&
                w.tile_deq_buf != nullptr && w.branch != nullptr && seg_tokens >= 1024 &&
                fatc::prefill_bm128_ready()) {
                auto* stage_k = reinterpret_cast<__half*>(w.tile_deq_buf);
                auto* stage_v = stage_k + static_cast<size_t>(seg_tokens) * n_kv_l * cfg.head_dim;
                float* st_m = w.branch;
                float* st_l = w.branch + static_cast<size_t>(T) * n_head_l;
                for (int s0 = 0; s0 < end_tokens; s0 += seg_tokens) {
                    const int s1 = std::min(end_tokens, s0 + seg_tokens);
                    if (!fatc::launch_stage_kv_to_fp16(
                            static_cast<int>(lfmt), ck_ptr, cv_ptr, stage_k, stage_v,
                            w.d_pos, s1 - s0, T, n_kv_l, w.stream, s0) ||
                        !fatc::launch_flash_prefill_gqa16_seg(
                            w.q, stage_k, stage_v, w.attn_out, st_m, st_l, w.d_pos, T,
                            n_head_l, n_kv_l, cfg.head_dim, s0, s1, s1 == end_tokens,
                            attn_scale, w.stream)) {
                        throw std::runtime_error("segmented KV prefill attention failed");
                    }
                }
                return;
            }
            if (fatc::launch_flash_prefill_gqa16_tc(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                    w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, attn_scale, w.sm_major, w.stream, hm_cap)) {
                return;
            }
        }
        // 2b. SM80+ 16:1 GQA Tensor-Core Split-K Decode & Verify (M=16 fills 100% of m16n8k16 even at T=1!).
        if (do_split &&
            fatc::available(w.sm_major, w.sm_minor) &&
            fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
            if (fatc::launch_gqa16_splitk_tc(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr,
                    w.kv_part_o, w.kv_part_m, w.kv_part_l, w.d_pos,
                    T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, true, attn_scale, splits, w.sm_major, w.stream)) {
                if (splits > 64) {
                    fatc::launch_gqa_split_reduce_wide(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, n_head_l, splits, w.stream);
                } else {
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, n_head_l, cfg.head_dim, splits, splits, w.stream);
                }
                return;
            }
        }

        switch (lkv) {
            case KvMode::Q8_0: {
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_tc_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (w.volta_prefill70_ok && T > 16 && gqa16_std) {
                    kernels::k_prefill_attention70<true><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)),
                                                           kernels::prefill70::kWarps * 32,
                                                           kernels::prefill70::kSmemBytes, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (w.volta_split70_ok && T >= 1 && T <= kMaxDraft) {
                        const dim3 g1_v70(static_cast<unsigned>((T + 7) / 8),
                                          static_cast<unsigned>(cfg.n_kv),
                                          static_cast<unsigned>(splits));
                        kernels::k_split_attention70<true, 8, 16, true><<<g1_v70, 256,
                                                                          kernels::split70::smem_bytes(8), w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale, splits);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q5_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    if (use_kvq_tc_split && T > 64) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    const bool use_tc = use_kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int s2_splits = use_tc
                        ? ((sw_win > 0 && sw_win <= 2048)
                               ? std::min((w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                                 w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                          : kv_splits_t16),
                                          16)
                               : (w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                        w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                 : kv_splits_t16))
                        : splits;
                    if (use_tc) {
                        const dim3 g1_tc(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(s2_splits));
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, s2_splits, s2_splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    if (use_kvq_tc_split) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    const bool use_tc = use_kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int s2_splits = use_tc
                        ? ((sw_win > 0 && sw_win <= 2048)
                               ? std::min((w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                                 w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                          : kv_splits_t16),
                                          16)
                               : (w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                        w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                 : kv_splits_t16))
                        : splits;
                    if (use_tc) {
                        const dim3 g1_tc(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(s2_splits));
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, s2_splits, s2_splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_1: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_q4_1(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, w.sm_major, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q4_1_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::NvFp4: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_nvfp4(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, w.sm_major, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Fp16:
            default: {
                if (T > 16 && gqa16_std) {
                    if (w.sm_major >= 8) {
                        if (flags.pf_q8tile) {
                            static bool smem_cfg_done[64] = {};
                            if (w.dev >= 0 && w.dev < 64 && !smem_cfg_done[w.dev]) {
                                cudaFuncSetAttribute(
                                    kernels::k_gqa_flash_tc_prefill_q8t_async,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
                                smem_cfg_done[w.dev] = true;
                            }
                            kernels::k_gqa_flash_tc_prefill_q8t_async<<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        } else {
                            kernels::k_gqa_flash_tc_prefill<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        }
                    } else if (w.volta_prefill70_ok) {
                        kernels::k_prefill_attention70<false><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)),
                                                                kernels::prefill70::kWarps * 32,
                                                                kernels::prefill70::kSmemBytes, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else {
                        kernels::k_gqa_flash_prefill<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (do_split) {
                    if (w.volta_split70_ok && T >= 1 && T <= kMaxDraft) {
                        const dim3 g1_v70(static_cast<unsigned>((T + 7) / 8),
                                          static_cast<unsigned>(cfg.n_kv),
                                          static_cast<unsigned>(splits));
                        kernels::k_split_attention70<false, 8, 16, true><<<g1_v70, 256,
                                                                           kernels::split70::smem_bytes(8), w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale, splits);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
        }
    }

    // ---- Emit Logits (Fused Softcap+Argmax vs Raw Softcapped) ----

    static void cpu_merge_df_cands(
        const kernels::DraftCand* lo, const uint8_t* cnt_lo,
        const kernels::DraftCand* hi, const uint8_t* cnt_hi,
        int rows, int v0, kernels::DraftCand* out, uint8_t* out_cnt) {
        for (int r = 0; r < rows; ++r) {
            const kernels::DraftCand* a = lo + static_cast<size_t>(r) * 16u;
            const kernels::DraftCand* b = hi + static_cast<size_t>(r) * 16u;
            const int na = std::min(16, static_cast<int>(cnt_lo[r]));
            const int nb = std::min(16, static_cast<int>(cnt_hi[r]));
            kernels::DraftCand tmp[16];
            int i = 0, j = 0, n = 0;
            while (n < 16 && (i < na || j < nb)) {
                bool take_a;
                if (i >= na) take_a = false;
                else if (j >= nb) take_a = true;
                else {
                    const float sa = a[i].score, sb = b[j].score;
                    const int ida = a[i].id, idb = b[j].id + v0;
                    take_a = (sa > sb) || (sa == sb && ida < idb);
                }
                if (take_a) {
                    tmp[n++] = a[i++];
                } else {
                    kernels::DraftCand c = b[j++];
                    c.id += v0;
                    tmp[n++] = c;
                }
            }
            kernels::DraftCand* o = out + static_cast<size_t>(r) * 16u;
            for (int k = 0; k < 16; ++k) {
                o[k] = (k < n) ? tmp[k] : kernels::DraftCand{-INFINITY, 0};
            }
            out_cnt[r] = static_cast<uint8_t>(n);
        }
    }

    static void cpu_finalize_target_topk_split(
        const kernels::DraftCand* lo, const kernels::DraftCand* hi,
        int rows, int v0, int v1, int vocab,
        const kernels::TargetTopkBatchParams& params,
        int32_t* out_ids, float* out_probs) {
        for (int row = 0; row < rows; ++row) {
            const kernels::DraftCand* a = lo + static_cast<size_t>(row) * 64u;
            const kernels::DraftCand* b = hi + static_cast<size_t>(row) * 64u;
            int32_t* oid = out_ids + static_cast<size_t>(row) * 64u;
            float* opr = out_probs + static_cast<size_t>(row) * 64u;
            const kernels::TargetTopkRowParam rp = params.row[row];
            if (!(rp.top_k > 0 && rp.top_k <= 64 && rp.top_k < vocab)) {
                for (int j = 0; j < 64; ++j) { oid[j] = -1; opr[j] = 0.0f; }
                continue;
            }
            float mscore[64];
            int32_t mid[64];
            int n = 0, i = 0, j = 0;
            while (n < 64) {
                const bool v0ok = (i < 64) && (a[i].score > -INFINITY) && !std::isnan(a[i].score) &&
                                  a[i].id >= 0 && a[i].id < v0;
                const bool v1ok = (j < 64) && (b[j].score > -INFINITY) && !std::isnan(b[j].score) &&
                                  b[j].id >= 0 && b[j].id < v1;
                if (!v0ok && !v1ok) break;
                bool take_a;
                if (!v1ok) take_a = true;
                else if (!v0ok) take_a = false;
                else {
                    const float sa = a[i].score, sb = b[j].score;
                    const int ida = a[i].id, idb = b[j].id + v0;
                    take_a = (sa > sb) || (sa == sb && ida < idb);
                }
                if (take_a) { mscore[n] = a[i].score; mid[n] = a[i].id; ++i; }
                else { mscore[n] = b[j].score; mid[n] = b[j].id + v0; ++j; }
                ++n;
            }
            if (n == 0) {
                for (int k = 0; k < 64; ++k) { oid[k] = -1; opr[k] = 0.0f; }
                continue;
            }
            const float row_max = mscore[0];
            if (std::isnan(row_max) || row_max == -INFINITY) {
                for (int k = 0; k < 64; ++k) { oid[k] = -1; opr[k] = 0.0f; }
                continue;
            }
            const float min_cut = (rp.min_p > 0.0f) ? (row_max + ::logf(rp.min_p) / rp.inv_temp) : -INFINITY;
            float prob[64];
            int n_keep = 0;
            for (int k = 0; k < rp.top_k && k < n; ++k) {
                if (k > 0 && mscore[k] < min_cut) break;
                float w;
                if (std::isnan(mscore[k])) w = 0.0f;
                else if (std::isinf(row_max) && row_max > 0.0f) {
                    w = (std::isinf(mscore[k]) && mscore[k] > 0.0f) ? 1.0f : 0.0f;
                } else {
                    w = ::expf((mscore[k] - row_max) * rp.inv_temp);
                }
                prob[k] = w;
                ++n_keep;
            }
            double z = 0.0;
            for (int k = 0; k < n_keep; ++k) z += static_cast<double>(prob[k]);
            if (rp.top_p < 1.0f && z > 0.0 && n_keep > 1) {
                double cum = 0.0;
                int keep_p = 0;
                for (int k = 0; k < n_keep; ++k) {
                    cum += static_cast<double>(prob[k]);
                    keep_p = k + 1;
                    if (cum >= static_cast<double>(rp.top_p) * z) break;
                }
                n_keep = keep_p;
            }
            double total = 0.0;
            for (int k = 0; k < n_keep; ++k) total += static_cast<double>(prob[k]);
            const float inv_z = (total > 0.0) ? static_cast<float>(1.0 / total) : 0.0f;
            for (int k = 0; k < 64; ++k) {
                if (k < n_keep) { oid[k] = mid[k]; opr[k] = prob[k] * inv_z; }
                else { oid[k] = -1; opr[k] = 0.0f; }
            }
        }
    }

    void emit_target_logits(DeviceWorkspace& w, int T, LogitMode logit_mode, bool is_batched_decode = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        const int logit_rows = all_rows ? T : 1;
        const float* logit_x = w.x_norm + (all_rows ? 0 : static_cast<size_t>(T - 1) * static_cast<size_t>(H));

        static const bool split_dbg_emit = [](){ const char* e=std::getenv("GLIMMER_SPLIT_DEBUG"); return e && std::atoi(e)!=0; }();
        if (split_lm_head_step && is_batched_decode && logit_mode == LogitMode::AllRaw &&
            output_head_split_ready && ws[1].logits != nullptr &&
            model.output_weight_lo.d_ptr != nullptr && model.output_weight_hi.d_ptr != nullptr) {
            if (split_dbg_emit) {
                std::fprintf(stderr, "[split-dbg] emit-split rows=%d q8valid0=%d q8valid1=%d x0[0]=%.6f x1[0]=%.6f\n",
                             logit_rows, ws[0].q8_1_valid?1:0, ws[1].q8_1_valid?1:0,
                             ws[0].x_norm[0], ws[1].x_norm[0]);
            }
            project(ws[0], model.output_weight_lo, logit_x, ws[0].logits, logit_rows,
                    ws[0].q8_1_valid, true);
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            project(ws[1], model.output_weight_hi, ws[1].x_norm, ws[1].logits, logit_rows,
                    ws[1].q8_1_valid, true);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            return;
        }

        // Universal exact 2-stage bit-plane greedy argmax (100.000% identical to softcapped argmax since
        // tanh(x * scale / cap) * cap is strictly increasing for scale > 0).
        if (use_bitplane_head && cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            const void* q8_ptr = ((all_rows || T == 1) && w.q8_1_valid) ? w.q8_1 : nullptr;
            const bool time_lm = prof_ops_active && ev_op0 && w.dev == 0 && logit_rows == prof_op_t_filter;
            if (time_lm) cudaEventRecord(ev_op0.get(), w.stream);
            if (bp_head.exact_argmax(model.output_weight.d_ptr, model.output_weight.qtype,
                                     model.output_weight.nvfp4_scale, logit_x, q8_ptr,
                                     logit_rows, out_ids, w.stream)) {
                if (time_lm) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[5].ms += ms;
                    op_stats[5].calls += 1;
                    op_stats[5].bytes += static_cast<double>(bp_head.bytes());
                }
                return;
            }
        }

        const bool reuse_lm_q8 = (all_rows || T == 1) && w.q8_1_valid;
        prof_op_cat = 5;
        project(w, model.output_weight, logit_x, w.logits, logit_rows, reuse_lm_q8, is_batched_decode);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            kernels::launch_logits_epilogue_argmax(
                w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap, w.stream);
        } else if (!defer_lm_softcap) {
            const int total = logit_rows * cfg.vocab_size;
            kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                w.logits, total, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    bool next_lm_wants_q8_1(const DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? T : 1;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return (logit_rows <= bphead::kMaxT) && ((model.cfg.n_embd & 31) == 0);
        }
        return will_use_q8_1_proj(w, model.output_weight, logit_rows, is_batched_decode);
    }

    // ---- Task 20: Dual-Blackwell TP=2 AllReduce & Forward Path ----

    void tp_allreduce_pair(float* x0, float* x1, int T, int H) {
        if (tp_ar.available() &&
            tp_ar.allreduce_f32_pair(x0, x1, T, H, ws[0].stream, ws[1].stream, pdl::is_enabled())) {
            return;
        }
        // Portable pinned-host fallback (also used when STRATA_GLIMMER_TP_ALLREDUCE=0 for A/B benchmarking).
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
        const size_t bytes = n * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[0].get(), x0, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[1].get(), x1, bytes, cudaMemcpyDeviceToHost, ws[1].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
        float* p0 = h_tp_ar[0].get();
        const float* p1 = h_tp_ar[1].get();
        for (size_t i = 0; i < n; ++i) p0[i] += p1[i];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(x0, p0, bytes, cudaMemcpyHostToDevice, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(x1, p0, bytes, cudaMemcpyHostToDevice, ws[1].stream));
    }

    void forward_target_body_tp2(int T, LogitMode logit_mode, bool capture_taps) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int q_dim_l = n_head_l * cfg.head_dim;
        const int kv_dim_l = n_kv_l * cfg.head_dim;
        const int ff_l = local_n_ff();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        for (int r = 0; r < 2; ++r) {
            const auto& lw0 = (r == 0) ? model.layers[0] : model.tp_peer_layers[0];
            auto& w = ws[r];
            GLIMMER_CUDA_CHECK(cudaSetDevice(r));
            if (w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                w.sm120_w2.rmsnorm_q8(w.res, lw0.attn_norm.d_ptr, w.x_norm,
                                      T, H, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (will_use_q8_1_proj(w, lw0.wq, T, false)) {
                kernels::launch_rmsnorm_q8_1(
                    w.res, lw0.attn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_rmsnorm(w.res, lw0.attn_norm.d_ptr, w.x_norm, T, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                for (int r = 0; r < 2; ++r) {
                    const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                    auto& w = ws[r];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                    const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                    const bool reuse_in_q8 = w.q8_1_valid;
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                }
                break;
            }

            // Phase 1: Parallel Attention + Local Wo partial sum on Rank 0 and Rank 1.
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else {
                    project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
                run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);
                const bool sm120_handles_wo =
                    w.sm120_w2.available() && !lw.wo.packed && !lw.wo.nvfp4_prepacked &&
                    lw.wo.nvfp4_scale == 1.0f &&
                    (w.sm120_w2.supports_decode(lw.wo.qtype, T, lw.wo.n_out, lw.wo.n_in, lw.wo.d_ptr) ||
                     w.sm120_w2.supports_prefill(lw.wo.qtype, T, lw.wo.n_out, lw.wo.n_in, lw.wo.d_ptr));
                const bool fuse_q8_epi = flags.fuse_q8_epi && !sm120_handles_wo;
                const bool can_fuse_wo_nvfp4 = fuse_q8_epi && ((q_dim_l & 31) == 0) &&
                                               will_use_nvfp4_lt(w, lw.wo, T, false);
                const bool can_fuse_wo = !can_fuse_wo_nvfp4 && fuse_q8_epi && ((q_dim_l & 31) == 0) &&
                                         will_use_q8_1_proj(w, lw.wo, T, false);
                bool reuse_wo = false;
                if (can_fuse_wo_nvfp4 &&
                    nvfp4lt::launch_attn_gate_quant_nvfp4_lt(
                        w.attn_out, w.attn_gate, T, q_dim_l,
                        reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = false;
                    w.q8_1_valid = false;
                    reuse_wo = true;
                } else if (can_fuse_wo) {
                    kernels::launch_attn_gate_quant_q8_1(
                        w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim_l, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    reuse_wo = true;
                } else {
                    kernels::k_attn_gate<<<(T * q_dim_l + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim_l);
                }
                project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);
            }

            // AllReduce #1: sum attention Wo partial sums across GPU 0 & GPU 1 BEFORE post_attn_norm (1e-8f).
            tp_allreduce_pair(ws[0].branch, ws[1].branch, T, H);

            // Phase 2: Post-attn residual norm + Parallel FFN local partial sum on Rank 0 and Rank 1.
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const bool ffn_in_q8 = will_use_q8_1_proj(w, lw.wffn_gate, T, false);
                const bool ffn_is_w2 = r4_tiled_ptr(lw.wffn_gate) == nullptr &&
                    w.sm120_w2.supports_decode(lw.wffn_gate.qtype, T, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr);
                if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                    w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else if (ffn_in_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                }
                run_gpu_ffn_slice(w, l, lw, T, ff_l, /*is_batched_decode=*/false);
            }

            // AllReduce #2: sum FFN down partial sums across GPU 0 & GPU 1 BEFORE post_ffw_norm (1e-8f).
            tp_allreduce_pair(ws[0].branch, ws[1].branch, T, H);

            // Phase 3: Post-FFN residual norm + next layer attn_norm (or output_norm on GPU 0 at last_layer).
            for (int r = 0; r < 2; ++r) {
                if (last_layer && r == 1) continue; // GPU 0 owns output_norm, output_weight, and DFlash-2!
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const float* next_w = last_layer
                    ? model.output_norm.d_ptr
                    : ((r == 0) ? model.layers[l + 1].attn_norm.d_ptr : model.tp_peer_layers[l + 1].attn_norm.d_ptr);
                const bool emit_next_q8 = last_layer
                    ? next_lm_wants_q8_1(w, T, logit_mode, false)
                    : will_use_q8_1_proj(w, (r == 0) ? model.layers[l + 1].wq : model.tp_peer_layers[l + 1].wq, T, false);
                const bool next_is_w2 = !last_layer &&
                    w.sm120_w2.supports_decode(((r == 0) ? model.layers[l + 1] : model.tp_peer_layers[l + 1]).wq.qtype, T,
                                               ((r == 0) ? model.layers[l + 1] : model.tp_peer_layers[l + 1]).wq.n_out,
                                               ((r == 0) ? model.layers[l + 1] : model.tp_peer_layers[l + 1]).wq.n_in,
                                               ((r == 0) ? model.layers[l + 1] : model.tp_peer_layers[l + 1]).wq.d_ptr);
                if (w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) && next_is_w2 &&
                    w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                                                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else if (emit_next_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                }
            }

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    ws[0].taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    ws[0].res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                    cudaMemcpyDeviceToDevice, ws[0].stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            emit_target_logits(ws[0], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    // ---- Solo Forward Pass ----

    void forward_target_body(int T, LogitMode logit_mode, bool capture_taps) {
        if (tp_active) {
            forward_target_body_tp2(T, logit_mode, capture_taps);
            return;
        }
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (ws[0].sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
            ws[0].sm120_w2.rmsnorm_q8(ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                                      T, H, cfg.rms_eps, ws[0].stream, pdl::is_enabled())) {
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else if (will_use_q8_1_proj(ws[0], model.layers[0].wq, T, false)) {
            kernels::launch_rmsnorm_q8_1(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(ws[0].q8_1), T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
            ws[0].sm120_w2.invalidate_q8();
        } else {
            kernels::launch_rmsnorm(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
            ws[0].sm120_w2.invalidate_q8();
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                if (stage_h2d_pending) {
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_stage_h2d[stage_h2d_dev].get(), 0));
                    stage_h2d_pending = false;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes,
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[0].get(), ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_tap[0].get(), 0));
                try {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes,
                                                       cudaMemcpyHostToDevice, ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                    stage_h2d_dev = 1;
                    stage_h2d_pending = true;
                } catch (...) {
                    (void)cudaSetDevice(1);
                    (void)cudaStreamSynchronize(ws[1].stream);
                    stage_h2d_pending = false;
                    throw;
                }
                if (will_use_q8_1_proj(ws[1], lw.wq, T, false)) {
                    kernels::launch_rmsnorm_q8_1(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(ws[1].q8_1), T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            // Skip unread final-layer attention output & FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                break;
            }

            // Q, K+V (stacked Q8_0 or split), Gate projections.
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            if (allow_tc16(w) && T >= 4 && T <= 64 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = kv_stacked
                    ? tiled86::launch_q4k_tiled_multi_tc(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled86::launch_q4k_tiled_multi_tc(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(
                        lw.wq.bytes + (kv_stacked ? lw.wkv.bytes : (lw.wk.bytes + lw.wv.bytes)) + lw.wgate.bytes);
                    const int ncalls = kv_stacked ? 3 : 4;
                    op_stats[0].ms += ms; op_stats[0].calls += ncalls; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += ncalls; qtype_stats[12].bytes += btot;
                }
            } else if (T >= 1 && T <= 3 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = kv_stacked
                    ? tiled86::launch_q4k_tiled_multi_gemv(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled86::launch_q4k_tiled_multi_gemv(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(
                        lw.wq.bytes + (kv_stacked ? lw.wkv.bytes : (lw.wk.bytes + lw.wv.bytes)) + lw.wgate.bytes);
                    const int ncalls = kv_stacked ? 3 : 4;
                    op_stats[0].ms += ms; op_stats[0].calls += ncalls; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += ncalls; qtype_stats[12].bytes += btot;
                }
            } else if (allow_tc16(w) && T >= 4 && T <= 32 &&
                !w.sm120_w2.supports_decode(lw.wq.qtype, T, lw.wq.n_out, lw.wq.n_in, lw.wq.d_ptr) &&
                lw.wq.sm86_tiled_kind == tiled86::kNone && lw.wk.sm86_tiled_kind == tiled86::kNone &&
                lw.wv.sm86_tiled_kind == tiled86::kNone && lw.wgate.sm86_tiled_kind == tiled86::kNone &&
                lw.wq.qtype == 12 && lw.wk.qtype == 12 &&
                lw.wv.qtype == 12 && lw.wgate.qtype == 12) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = (w.sm_major == 8 && w.sm_minor == 6 &&
                    tc16::launch_tc16_q4k_multi_3stage(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream)) ||
                    tc16::launch_tc16_q4k_multi(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms; op_stats[0].calls += 4; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += 4; qtype_stats[12].bytes += btot;
                }
            } else if (kv_stacked && T >= 1 && T <= 3 && !prof_ops_active &&
                       !w.sm120_w2.supports_decode(lw.wq.qtype, T, lw.wq.n_out, lw.wq.n_in, lw.wq.d_ptr) &&
                       !d_ptr_is_tiled(lw.wq) && !d_ptr_is_tiled(lw.wkv) && !d_ptr_is_tiled(lw.wgate) &&
                       !lw.wq.packed && !lw.wkv.packed && !lw.wgate.packed &&
                       !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                       !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                       lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, T, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (kv_stacked && allow_tc16(w) && T >= 4 && T <= 64 &&
                       ((r4_tiled_ptr(lw.wq) != nullptr && r4_tiled_ptr(lw.wgate) != nullptr) ||
                        (lw.wq.sm86_tiled_kind == lw.wgate.sm86_tiled_kind &&
                         (lw.wq.sm86_tiled_kind == tiled86::kQ4K || lw.wq.sm86_tiled_kind == tiled86::kQ3K ||
                          lw.wq.sm86_tiled_kind == tiled86::kQ2K || lw.wq.sm86_tiled_kind == tiled86::kIQ4XS)))) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool pair_ok = (lw.wq.sm86_tiled_kind == tiled86::kR4)
                    ? tiled86::launch_r4_tiled_hetero_pair_tc(
                        lw.wq.repack_mode, r4_tiled_ptr(lw.wq), w.q, lw.wq.n_out,
                        lw.wgate.repack_mode, r4_tiled_ptr(lw.wgate), w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled86::launch_tiled_pair_tc(
                        lw.wq.sm86_tiled_kind, lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!pair_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms; op_stats[0].calls += 2; op_stats[0].bytes += btot;
                    if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                        qtype_stats[lw.wq.qtype].ms += ms; qtype_stats[lw.wq.qtype].calls += 2; qtype_stats[lw.wq.qtype].bytes += btot;
                    }
                }
                project(w, lw.wkv, w.x_norm, w.k, T, true);
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wkv, w.x_norm, w.k, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            } else {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);

            const bool sm120_handles_wo =
                w.sm120_w2.available() && !lw.wo.packed && !lw.wo.nvfp4_prepacked &&
                lw.wo.nvfp4_scale == 1.0f &&
                (w.sm120_w2.supports_decode(lw.wo.qtype, T, lw.wo.n_out, lw.wo.n_in, lw.wo.d_ptr) ||
                 w.sm120_w2.supports_prefill(lw.wo.qtype, T, lw.wo.n_out, lw.wo.n_in, lw.wo.d_ptr));
            const bool fuse_q8_epi = flags.fuse_q8_epi && !sm120_handles_wo;
            const bool can_fuse_wo_nvfp4 = fuse_q8_epi && ((q_dim & 31) == 0) &&
                                           will_use_nvfp4_lt(w, lw.wo, T, false);
            const bool can_fuse_wo = !can_fuse_wo_nvfp4 && fuse_q8_epi && ((q_dim & 31) == 0) &&
                                     will_use_q8_1_proj(w, lw.wo, T, false);
            bool reuse_wo = false;
            if (can_fuse_wo_nvfp4 &&
                nvfp4lt::launch_attn_gate_quant_nvfp4_lt(
                    w.attn_out, w.attn_gate, T, q_dim,
                    reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                w.nvfp4_act_has_dyn_scale = false;
                w.q8_1_valid = false;
                reuse_wo = true;
            } else if (can_fuse_wo) {
                kernels::launch_attn_gate_quant_q8_1(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);

            // Post-attention norm (post_norm_eps = 1e-8f) + FFN pre-norm (rms_eps = 1e-5f) + fused Q8_1!
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, T, false);
            const bool ffn_is_w2 = !lw.host_ffn.active() && r4_tiled_ptr(lw.wffn_gate) == nullptr &&
                w.sm120_w2.supports_decode(lw.wffn_gate.qtype, T, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr);
            if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                            T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }

            // FFN (hybrid CPU+GPU overlap or fused SwiGLU GEMV or TC16/prefill) + post-FFN norm (1e-8f) + fused Q8_1!
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, T, logit_mode, false)
                           : (!cross && will_use_q8_1_proj(w, model.layers[l + 1].wq, T, false));
            run_ffn_and_post_norm(w, l, lw, T, next_w, /*is_batched_decode=*/false, emit_next_q8);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDeviceToDevice, w.stream));
                } else if (tap_pinned) {
                    // Async pinned-host bounce using cross-device stream events (zero host CPU sync stalls!).
                    const size_t t_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_stage_h2d[stage_h2d_dev].get(), 0));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_stage_res.get(), w.res, t_bytes, cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    try {
                        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                            tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                            5ULL * static_cast<size_t>(H) * sizeof(float),
                            h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                            static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                            cudaMemcpyHostToDevice, tw.stream));
                        GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                        stage_h2d_dev = model.draft_device;
                        stage_h2d_pending = true;
                    } catch (...) {
                        (void)cudaSetDevice(model.draft_device);
                        (void)cudaStreamSynchronize(tw.stream);
                        stage_h2d_pending = false;
                        throw;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            emit_target_logits(ws[td], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
            }
            std::string err;
            if (!forward_paged_embeddings_slot(0, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged embedding ingest failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        cur_pos0 = pos0;
        cur_hm_len = std::min(max_ctx, pos0 + T);
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        const size_t emb_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32, emb_bytes, cudaMemcpyHostToDevice, ws[0].stream));
        if (tp_active) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, emb_f32, emb_bytes, cudaMemcpyHostToDevice, ws[1].stream));
        }
        note_target_kv_write(pos0, T);
        forward_target_body(T, logit_mode, capture_taps);
    }

    void forward_target(const int32_t* token_ids, int T, int pos0,
                        LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target while batch slots are active");
            }
            std::string err;
            if (!forward_paged_tokens_slot(0, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged solo forward failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        cur_pos0 = pos0;
        cur_hm_len = std::min(max_ctx, pos0 + T);
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed() && model.num_gpus == 1 && T <= std::max(kMaxChunk, kMaxSoloVerify);
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                               static_cast<size_t>(T) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            const size_t emb_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(), emb_bytes,
                                               cudaMemcpyHostToDevice, ws[0].stream));
            if (tp_active) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_emb.get(), emb_bytes,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ws[1].ev_emb_h2d.get(), ws[1].stream));
                h_emb_busy = true;
                h_emb_busy_dev = 1;
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            } else {
                GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        }
        note_target_kv_write(pos0, T);

        auto run_target = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(ws[0], ws[0].d_tok_ids, ws[0].res, T, /*rms_norm=*/true);
            }
            forward_target_body(T, logit_mode, capture_taps);
        };

        // Per-width CUDA Graphs for W in {1, 2, 4, 8, 16, 32, 64} (single GPU, no CPU FFN split, not profiling).
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0) {
            if (kv_headmajor_fp16) {
                const int want_len = std::min(max_ctx, std::max(1024, (pos0 + T + 1023) & ~1023));
                if (pos0 + T > graph_hm_kv_len ||
                    (graph_hm_kv_len > 1024 && pos0 + T + 2048 < graph_hm_kv_len)) {
                    invalidate_target_cuda_graphs();
                    graph_hm_kv_len = want_len;
                }
                cur_hm_len = graph_hm_kv_len;
            }
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool warm_lt = (T >= 16) || elastic || kv_headmajor_fp16;
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                cudaGraph_t* raw_out = (capture_taps && T == kMaxDraft) ? &graph_verify16_raw : nullptr;
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, raw_out, warm_lt)) {
                    return;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, nullptr, warm_lt)) {
                    return;
                }
            }
        }
        run_target();
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || paged_batch_active || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * rb;

        size_t grow_dev[2] = {0, 0};
        size_t min_mapped = SIZE_MAX;
        bool has_vmm = false;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue;
            has_vmm = true;
            const size_t cur_k = w.vmm_k[l].mapped_bytes;
            const size_t cur_v = w.vmm_v[l].mapped_bytes;
            min_mapped = std::min(min_mapped, std::min(cur_k, cur_v));
            if (need_bytes > cur_k) grow_dev[d] += (need_bytes - cur_k);
            if (need_bytes > cur_v) grow_dev[d] += (need_bytes - cur_v);
        }
        if (!has_vmm) {
            kv_mapped_tokens = max_ctx;
            return;
        }
        if (grow_dev[0] == 0 && grow_dev[1] == 0) {
            kv_mapped_tokens = (rb > 0) ? std::min(max_ctx, static_cast<int>(min_mapped / rb)) : max_ctx;
            return;
        }

        // Quiesce all streams and destroy cached CUDA graphs before mutating VMM page tables:
        // Windows WDDM binds VidMm residency lists into uploaded cudaGraphExec_t objects, so
        // growing cuMemMap ranges underneath live graphs or in-flight kernels can deadlock.
        invalidate_target_cuda_graphs();

        // Dynamically evict lowest-priority repacked IQ* shadow tiles if elastic KV growth needs VRAM headroom.
        if (!repacked_entries.empty()) {
            for (int d = 0; d < model.num_gpus; ++d) {
                if (grow_dev[d] == 0) continue;
                cudaSetDevice(d);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const size_t safety = 512ull << 20;
                    const size_t want = grow_dev[d] + safety;
                    if (free_b < want) {
                        evict_repacked_for_bytes(d, want - free_b);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            cudaSetDevice(0);
        }

        bool grew_dev[2] = {false, false};
        size_t new_min_mapped = SIZE_MAX;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue; // host-mapped global layer
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            bool ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            if (!ok && !repacked_entries.empty()) {
                // Retry once after evicting additional repacked shadow headroom on device d.
                evict_repacked_for_bytes(d, std::max<size_t>(256ull << 20, need_bytes * 4u));
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            if (now > prev) {
                w.alloc_bytes += (now - prev);
                rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
                grew_dev[d] = true;
            }
            if (!ok) {
                cudaSetDevice(0);
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            new_min_mapped = std::min(new_min_mapped, std::min(w.vmm_k[l].mapped_bytes, w.vmm_v[l].mapped_bytes));
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            if (!grew_dev[d]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kv_mapped_tokens = (rb > 0 && new_min_mapped != SIZE_MAX)
                               ? std::min(max_ctx, static_cast<int>(new_min_mapped / rb))
                               : target_tokens;
    }

    // ---- Penalties & Verification Helpers ----

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) throw std::overflow_error("penalty entry count exceeds launch range");
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) throw std::overflow_error("penalty buffer capacity exceeds launch range");
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids)  cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids  = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = tail_device();
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    void ensure_pen_row_params(int td, int n_rows) {
        if (n_rows <= pen_param_cap && d_pen_rep && d_pen_freq && d_pen_pres) return;
        const int new_cap = std::max({16, n_rows, pen_param_cap * 2});
        const size_t bytes = static_cast<size_t>(new_cap) * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaFloatGuard {
            float* p = nullptr;
            ~CudaFloatGuard() { if (p) cudaFree(p); }
            float* release() { float* out = p; p = nullptr; return out; }
        };
        CudaFloatGuard nr, nf, np;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nf.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&np.p, bytes));
        if (d_pen_rep)  cudaFree(d_pen_rep);
        if (d_pen_freq) cudaFree(d_pen_freq);
        if (d_pen_pres) cudaFree(d_pen_pres);
        d_pen_rep = nr.release();
        d_pen_freq = nf.release();
        d_pen_pres = np.release();
        pen_param_cap = new_cap;
    }

    void apply_penalties_batch_step_gpu(const std::vector<int>& step_slots, int B_run) {
        const int vocab = model.cfg.vocab_size;
        h_pen_rep.assign(static_cast<size_t>(B_run), 1.0f);
        h_pen_freq.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_pres.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        std::unordered_map<int32_t, int32_t> counts;
        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (!st.opts.penalties_active()) continue;
            validate_penalties(st.opts);
            h_pen_rep[static_cast<size_t>(i)] = st.opts.penalty_repeat;
            h_pen_freq[static_cast<size_t>(i)] = st.opts.penalty_freq;
            h_pen_pres[static_cast<size_t>(i)] = st.opts.penalty_present;
            const auto& hist = st.pen_hist;
            const int last_n = st.opts.penalty_last_n;
            const size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                                         ? 0
                                         : (hist.size() - static_cast<size_t>(last_n));
            counts.clear();
            counts.reserve(std::min<size_t>((hist.size() - win_start) + 16u, 4096u));
            for (size_t j = win_start; j < hist.size(); ++j) {
                const int32_t id = hist[j];
                if (id >= 0 && id < vocab) ++counts[id];
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(i);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = tail_device();
        auto& tw = ws[td];
        ensure_pen_buf(td, n_entries);
        ensure_pen_row_params(td, B_run);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const size_t pbytes = static_cast<size_t>(B_run) * sizeof(float);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rep, h_pen_rep.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_freq, h_pen_freq.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_pres, h_pen_pres.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        kernels::k_apply_penalties_sparse_per_row<<<(n_entries_i + 255) / 256, 256, 0, tw.stream>>>(
            tw.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            d_pen_rep, d_pen_freq, d_pen_pres);
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t read_argmax_one() {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return h_out_ids.get()[0];
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.argmax_ids, model.cfg.vocab_size);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            check_tp_ar_ok();
            return h_out_ids.get()[0];
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(),
            w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
            static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<static_cast<unsigned>(count), 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        return read_argmax_ids(count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = tail_device();
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = tail_device();
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (h_draft_ids) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    // ---- DFlash-2 Tap Ingest & Proposal (with Fused Conv+Norm+Q8_1, Epilogue TopK16, & Host Selector) ----

    void ingest_draft_taps_body(int T) {
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, T, true);
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        ingest_draft_taps_body(T);
    }

    void ingest_draft_taps_16_graph(int df_pos0) {
        if (!model.df_cfg.enabled) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, kMaxDraft);
        auto body = [&]() { ingest_draft_taps_body(kMaxDraft); };
        if (prof_ops_active || has_cpu_ffn ||
            !run_or_capture_graph(model.draft_device, w.stream, graph_tap_ingest16, graph_tap_ingest16_state,
                                  body, nullptr, /*warmup_first=*/true)) {
            body();
        }
    }

    void prewarm_solo_graphs_ada() {
        if (!ada_sm89::is_ada_sm89(ws[0].sm_major, ws[0].sm_minor)) return;
        if (model.num_gpus != 1 || has_cpu_ffn || prof_ops || paged_batch_active || max_ctx < 256) return;
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        // #11509: Check actual free VRAM before pre-capturing multi-graph executables.
        // On tight Windows WDDM cards (e.g. 12 GB RTX 4070 Ti with DFlash-2 loaded), uploading 6 full-model
        // CUDA graphs overflows dedicated VRAM into 4+ GiB Shared GPU Memory and triggers VidMm packet stalls.
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
#ifdef _WIN32
        constexpr size_t kMinPrewarmBytes = 2048ull << 20;
        constexpr size_t kMinSuffixPrewarmBytes = 3072ull << 20;
#else
        constexpr size_t kMinPrewarmBytes = 768ull << 20;
        constexpr size_t kMinSuffixPrewarmBytes = 1536ull << 20;
#endif
        if (free_b < kMinPrewarmBytes) return;
        ensure_kv_mapped(std::min(max_ctx, 64));
        std::vector<int32_t> dummy_ids(64u, 0);
        if (model.df_cfg.enabled) {
            // Capture graph_draft (state 0->1->2)
            (void)draft_propose(0, 0);
            (void)draft_propose(0, 0);
            // Capture graph_greedy_taps[W=16] (state 0->1->2)
            const int df_w = std::min(draft_offer_k + 1, model.df_cfg.block_size);
            if (df_w <= max_ctx) {
                forward_target(dummy_ids.data(), df_w, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                forward_target(dummy_ids.data(), df_w, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
            }
            // Capture graph_tap_ingest16 (state 0->1->2)
            if (condloop::draft_ring_cap_valid(draft_kv_ring_cap, draft_sw_win, max_ctx)) {
                ingest_draft_taps_16_graph(0);
                ingest_draft_taps_16_graph(0);
            }
            // Pre-capture suffix verify graphs (W=8, 32, 64) only when ample VRAM headroom remains
            if (use_suffix && max_ctx >= 64 && free_b >= kMinSuffixPrewarmBytes) {
                forward_target(dummy_ids.data(), 8, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                forward_target(dummy_ids.data(), 8, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                const int max_w = (use_bitplane_head && model.cfg.logit_scale > 0.0f)
                                      ? kMaxSoloVerify
                                      : std::min(kMaxSoloVerify, max_logit_rows);
                if (max_w >= 32) {
                    forward_target(dummy_ids.data(), 32, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                    forward_target(dummy_ids.data(), 32, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                }
                if (max_w >= 64) {
                    forward_target(dummy_ids.data(), 64, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                    forward_target(dummy_ids.data(), 64, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                }
            }
        } else {
            forward_target(dummy_ids.data(), 1, 0, LogitMode::LastGreedyArgmax, /*capture_taps=*/false);
            forward_target(dummy_ids.data(), 1, 0, LogitMode::LastGreedyArgmax, /*capture_taps=*/false);
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        cached_prompt.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = false;
    }

    void target_verify16_body_gpu() {
        auto& w = ws[0];
        if (can_gpu_embed() && model.num_gpus == 1) {
            gather_embed_gpu(w, w.d_tok_ids, w.res, kMaxDraft, /*rms_norm=*/true);
        }
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
    }

    void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = draft_block_m;
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));

        if (gpu_anchor_emb) {
            gather_embed_gpu(w, w.df_anchor, w.df_x, 1, /*rms_norm=*/false);
        }
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
            w.df_x, w.df_mask_emb, M, H);
        // Layer 0 initial RMSNorm
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            // Pre-attention conv_proj + fused conv(side=0) + Q8_1 quantization
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.packed && !dl.wk.packed && !dl.wv.packed &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, M) && !will_use_fp4_tc(w, dl.wk, M) &&
                                   !will_use_fp4_tc(w, dl.wv, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            if (allow_tc16(w) && M >= 4 && M <= 64 &&
                dl.wq.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wk.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wv.sm86_tiled_kind == tiled86::kQ4K) {
                if (!tiled86::launch_q4k_tiled_multi_tc(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream)) {
                    project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                }
            } else if (allow_tc16(w) &&
                dl.wq.sm86_tiled_kind == tiled86::kNone && dl.wk.sm86_tiled_kind == tiled86::kNone && dl.wv.sm86_tiled_kind == tiled86::kNone &&
                dl.wq.qtype == 12 && dl.wk.qtype == 12 && dl.wv.qtype == 12 && M >= 4 && M <= 16) {
                const bool dmulti_ok = (w.sm_major == 8 && w.sm_minor == 6 &&
                    tc16::launch_tc16_q4k_multi_3stage(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream)) ||
                    tc16::launch_tc16_q4k_multi(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream);
                if (!dmulti_ok) {
                    project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                }
            } else {
                project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);
            }

            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(M)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

            if (use_kv_split && w.kv_part_o != nullptr &&
                dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                static const int df_splits_override = []() { const char* e = std::getenv("GLIMMER_DF_SPLITS"); return e ? std::atoi(e) : 0; }();
                        const int df_tc_splits = (df_splits_override > 0) ? df_splits_override
                            : ((w.sm_count >= 120) ? 16 : std::max(1, std::min(64, (w.sm_count * 2) / std::max(1, dc.n_kv))));
                if (fatc::available(w.sm_major, w.sm_minor) &&
                    fatc::launch_dflash_gqa4_splitk_tc(
                        w.q, w.df_cache_k[l], w.df_cache_v[l],
                        w.kv_part_o, w.kv_part_m, w.kv_part_l,
                        w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim,
                        dsw, dcap, attn_scale, df_tc_splits, w.sm_major, w.stream, 0, w.df_d_min_pos)) {
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, df_tc_splits, df_tc_splits, w.stream);
                } else {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                }
            } else {
                kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)), 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                    w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale, w.df_d_min_pos);
            }

            project(w, dl.wo, w.attn_out, w.branch, M, false);
            // Fused post-attn conv(side=1) + residual add + FFN RMSNorm!
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, w.stream, 0);

            // FFN pre-conv + fused conv(side=0) + Q8_1 quantization
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.packed && !dl.wffn_up.packed &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, M) && !will_use_fp4_tc(w, dl.wffn_up, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  will_use_q8_1_proj(w, dl.wffn_down, M, false) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, M);
            if (allow_tc16(w) && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wffn_up.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                (I & 255) == 0 && M >= 4 && M <= 64 &&
                tiled86::launch_q4k_tiled_ffn_gu_tc(
                    dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                    dl.wffn_gate.n_in, I, M, w.stream)) {
                bool d_ok = false;
                if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ4K) {
                    d_ok = tiled86::launch_q4k_tiled_tc(
                        dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.stream);
                } else if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ6K) {
                    d_ok = tiled86::launch_q6k_tiled_tc(
                        dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.stream);
                } else {
                    d_ok = (!std::getenv("GLIMMER_NO_AMP86") &&
                            amp86::launch_amp86_tc(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream, tc16_bm_mode)) ||
                           glimmer_tc16_dispatch(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream) ||
                           glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                }
                if (!d_ok) throw std::runtime_error("draft tiled86 zero-copy ffn_down failed");
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && allow_tc16(w) &&
                gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.qtype == 12 && dl.wffn_up.qtype == 12 && dl.wffn_down.qtype == 12 &&
                (I & 255) == 0 && M >= 4 && M <= 16 &&
                ada_sm89::launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(
                    dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                    dl.wffn_gate.n_in, I, M, w.stream) &&
                ((H <= 4096 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                  ada_sm89::launch_ada_tc_q4k_splitk(
                      dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                      I, H, M, w.stream)) ||
                 ada_sm89::launch_ada_tc_dispatch(
                     12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream))) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                const bool df_zc = (w.sm_major >= 8 && w.ffn_q8_1 != nullptr &&
                                    dl.wffn_down.qtype == 12 && (I & 255) == 0);
                if (gu_quant && dn_quant && allow_tc16(w) &&
                    dl.wffn_gate.sm86_tiled_kind == tiled86::kNone && dl.wffn_up.sm86_tiled_kind == tiled86::kNone &&
                    dl.wffn_gate.qtype == 12 && dl.wffn_up.qtype == 12 &&
                    dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                    tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(
                        dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1,
                        df_zc ? w.ffn_q8_1 : static_cast<void*>(w.ffn_act),
                        dl.wffn_gate.n_in, I, M, w.stream)) {
                    if (df_zc) {
                        bool d_ok = false;
                        if (w.kv_part_o != nullptr && tc16_bm_mode == 0) {
                            d_ok = tc16::launch_tc16_q4k_splitk(
                                dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                                I, H, M, w.stream, 0, 0, use_q4k_group_repack);
                        }
                        if (!d_ok && use_q4k_group_repack) {
                            d_ok = tc16::launch_tc16_wide(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream, tc16_bm_mode, true);
                        }
                        if (!d_ok) {
                            d_ok = glimmer_tc16_dispatch(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream);
                        }
                        if (!d_ok) {
                            d_ok = glimmer_gemv_q8_1(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                        }
                        if (!d_ok) throw std::runtime_error("draft zero-copy ffn_down failed");
                        w.q8_1_valid = false;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    } else {
                        const size_t ffn_q8_bytes = static_cast<size_t>(M) * (static_cast<size_t>(I) >> 5) * 36u;
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            w.q8_1, w.ffn_act, ffn_q8_bytes, cudaMemcpyDeviceToDevice, w.stream));
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
                    }
                } else {
                    project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                    project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

                    if (dn_quant) {
                        kernels::launch_swiglu_quant_q8_1(
                            w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), M * I, false, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    } else {
                        kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                            w.ffn_g, w.ffn_u, M * I);
                    }
                    project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
                }
            }

            // Fused post-FFN conv(side=1) + residual add + next layer attn_norm (or output_norm rows 1..15)!
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const bool lm_q8 = last_df && !is_float_qtype(model.output_weight_draft.qtype) &&
                               !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 1, dc.rms_eps, w.stream, norm_start);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        // Score 15 rows against target LM head: fast 4-bit INT8 TC bit-plane Top-16 when available,
        // else full LM head projection + fused logit epilogue topk16.
        const bool reuse_lm_q8 = !is_float_qtype(model.output_weight_draft.qtype) &&
                                 !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
        const bool host_sel_ready = model.selector_on_host && host_selector.ready();
        const int df_rows = host_sel_ready ? std::min(M - 1, draft_offer_k) : (M - 1);
        if (!(use_bitplane_head && model.draft_device == tail_device() &&
              bp_head.draft_topk16_fast(w.df_norm, reuse_lm_q8 ? w.q8_1 : nullptr, df_rows,
                                        dc.logit_scale, dc.logit_softcap,
                                        w.df_cands, w.df_cand_cnt, w.stream))) {
            project(w, model.output_weight_draft, w.df_norm, w.logits, df_rows, reuse_lm_q8);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                df_rows, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream, w.topk_thresh);
        }
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, df_rows, false);
        if (gpu_sel_in_graph && M == 16) {
            kernels::launch_dflash_selector_chain15(
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.stream);
        }
    }

    struct DraftTp2Layer {
        GpuMatrix wq, wk, wv, wo, attn_conv_proj, ffn_conv_proj;
        GpuVec attn_norm, ffn_norm, q_norm, k_norm, attn_conv_base, ffn_conv_base;
        GpuMatrix gate[2], up[2], down[2];
    };
    std::vector<DraftTp2Layer> draft_tp2_layers;
    GpuMatrix draft_tp2_fc;
    GpuVec draft_tp2_hidden_norm, draft_tp2_output_norm;
    bool draft_tp2_enabled = false;

    DFlashLayerWeights draft_get_layer(int l, int r) const {
        DFlashLayerWeights dl = model.df_layers[static_cast<size_t>(l)];
        if (!draft_tp2_enabled) return dl;
        const auto& p = draft_tp2_layers[static_cast<size_t>(l)];
        if (r == 0) {
            dl.wffn_gate = p.gate[0];
            dl.wffn_up = p.up[0];
            dl.wffn_down = p.down[0];
        } else {
            dl.attn_norm = p.attn_norm;
            dl.ffn_norm = p.ffn_norm;
            dl.q_norm = p.q_norm;
            dl.k_norm = p.k_norm;
            dl.attn_conv_base = p.attn_conv_base;
            dl.ffn_conv_base = p.ffn_conv_base;
            dl.wq = p.wq;
            dl.wk = p.wk;
            dl.wv = p.wv;
            dl.wo = p.wo;
            dl.attn_conv_proj = p.attn_conv_proj;
            dl.ffn_conv_proj = p.ffn_conv_proj;
            dl.wffn_gate = p.gate[1];
            dl.wffn_up = p.up[1];
            dl.wffn_down = p.down[1];
        }
        return dl;
    }

    bool setup_draft_tp2() {
        if (draft_tp2_enabled) return true;
        const auto& dc = model.df_cfg;
        if (!dc.enabled || !use_batch_dflash || !paged_batch_active ||
            model.num_gpus != 2 || model.draft_device != 0 || draft_archive_enabled) return false;
        if (ws[0].sm_major != 8 || ws[0].sm_minor != 6) return false;
        if (!tp_ar_gpu || !ws[1].branch || !ws[1].kv_part_o || !ws[1].ffn_q8_1 || !ws[1].q8_1 ||
            !ws[1].kv_part_o_floats) return false;
        const int max_draft_tp2_rows = parallel_slots * draft_block_m;
        if (max_draft_tp2_rows > 32 ||
            static_cast<size_t>(max_draft_tp2_rows) * static_cast<size_t>(dc.n_embd) * sizeof(float) >
                ar_max_elems * sizeof(__half)) return false;
        if (dc.n_embd != model.cfg.n_embd) return false;
        if ((dc.n_ff & 511) != 0 || (dc.n_embd & 255) != 0 || (int)model.df_layers.size() != dc.n_layers) return false;
        const size_t q4k_cb = tiled86::tiled_chunk_bytes(tiled86::kQ4K);
        if (q4k_cb == 0) return false;
        size_t need1 = 96ull << 20;
        size_t need0 = 48ull << 20;
        for (auto& dl : model.df_layers) {
            if (!dl.wq.d_ptr || !dl.wk.d_ptr || !dl.wv.d_ptr || !dl.wo.d_ptr ||
                !dl.attn_conv_proj.d_ptr || !dl.ffn_conv_proj.d_ptr) return false;
            if (dl.wq.packed || dl.wk.packed || dl.wv.packed || dl.wo.packed ||
                dl.wq.nvfp4_prepacked || dl.wk.nvfp4_prepacked || dl.wv.nvfp4_prepacked || dl.wo.nvfp4_prepacked) return false;
            if (dl.wffn_gate.sm86_tiled_kind != tiled86::kQ4K ||
                dl.wffn_up.sm86_tiled_kind != tiled86::kQ4K ||
                dl.wffn_down.sm86_tiled_kind != tiled86::kQ4K) return false;
            if (dl.wffn_gate.n_in != dc.n_embd || dl.wffn_up.n_in != dc.n_embd ||
                dl.wffn_down.n_in != dc.n_ff || dl.wffn_down.n_out != dc.n_embd ||
                dl.wffn_gate.n_out != dc.n_ff || dl.wffn_up.n_out != dc.n_ff) return false;
            const size_t need_g = static_cast<size_t>(dc.n_ff >> 4) * static_cast<size_t>(dc.n_embd >> 8) * q4k_cb;
            const size_t need_d = static_cast<size_t>(dc.n_embd >> 4) * static_cast<size_t>(dc.n_ff >> 8) * q4k_cb;
            if (dl.wffn_gate.bytes != need_g || dl.wffn_up.bytes != need_g || dl.wffn_down.bytes != need_d) return false;
            need1 += dl.wq.bytes + dl.wk.bytes + dl.wv.bytes + dl.wo.bytes +
                     dl.attn_conv_proj.bytes + dl.ffn_conv_proj.bytes;
            need1 += (static_cast<size_t>(dl.attn_norm.len) + static_cast<size_t>(dl.ffn_norm.len) +
                      static_cast<size_t>(dl.q_norm.len) + static_cast<size_t>(dl.k_norm.len) +
                      static_cast<size_t>(dl.attn_conv_base.len) + static_cast<size_t>(dl.ffn_conv_base.len)) *
                     sizeof(float);
            need1 += need_g; // gate half
            need1 += need_g; // up half
            need1 += need_d / 2; // down half
            need0 += need_d / 2;
        }
        if (!model.df_fc.d_ptr || !model.df_hidden_norm.d_ptr || !model.df_output_norm.d_ptr) return false;
        need1 += model.df_fc.bytes +
                 (static_cast<size_t>(model.df_hidden_norm.len) + static_cast<size_t>(model.df_output_norm.len)) * sizeof(float);
        const int H = model.cfg.n_embd;
        const int draft_rows = std::max<int>(kMaxDraft, parallel_slots * draft_block_m);
        const int draft_pack_rows = std::max<int>(draft_rows, paged_batch_active ? std::min(64, parallel_slots * 16) : draft_rows);
        const size_t cache_slots = paged_batch_active ? static_cast<size_t>(parallel_slots) : 1u;
        need1 += static_cast<size_t>(dc.n_layers) * 2u * cache_slots *
                 static_cast<size_t>(draft_kv_alloc_cap) * static_cast<size_t>(dc.n_kv) *
                 static_cast<size_t>(dc.head_dim) * sizeof(__half);
        need1 += static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H) * sizeof(float);
        need1 += (static_cast<size_t>(draft_rows) * (3u * static_cast<size_t>(H) + 1664u) +
                  static_cast<size_t>(draft_pack_rows) * 5u * static_cast<size_t>(H)) * sizeof(float);
        size_t free1 = 0, total1 = 0;
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        size_t free0 = 0, total0 = 0;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (free1 < need1 + (512ull << 20) || free0 < need0 + (256ull << 20)) {
            std::fprintf(stderr, "[glimmer] draft TP2 disabled (mem gpu0 free=%.0f MiB need=%.0f, gpu1 free=%.0f MiB need=%.0f)\n",
                         free0 / (1024.0 * 1024.0), need0 / (1024.0 * 1024.0),
                         free1 / (1024.0 * 1024.0), need1 / (1024.0 * 1024.0));
            return false;
        }
        PinnedBuf<uint8_t> stage;
        stage.alloc(64ull << 20);
        auto copy12 = [&](void* dst1, const void* src0, size_t bytes) {
            if (!bytes) return;
            const size_t cap = stage.count();
            size_t done = 0;
            while (done < bytes) {
                const size_t cb = std::min(cap, bytes - done);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(stage.get(), static_cast<const uint8_t*>(src0) + done, cb,
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst1) + done, stage.get(), cb,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                done += cb;
            }
        };
        // GPU1 workspace extras for draft TP2.
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        auto& w1 = ws[1];
        w1.df_ctx = w1.branch;
        w1.df_delta = w1.alloc<float>(static_cast<size_t>(draft_rows) * 1664u);
        w1.df_prep = w1.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
        w1.df_x = w1.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
        w1.df_mask_emb = w1.alloc<float>(static_cast<size_t>(H));
        w1.df_norm = w1.alloc<float>(static_cast<size_t>(draft_rows) * static_cast<size_t>(H));
        w1.df_d_min_pos = w1.alloc<int>(1);
        w1.df_d_kv_len = w1.alloc<int>(1);
        w1.df_slot_pos = w1.alloc<int>(64);
        w1.df_slot_len = w1.alloc<int>(64);
        w1.df_pack = w1.alloc<float>(static_cast<size_t>(draft_pack_rows) * 5u * static_cast<size_t>(H));
        w1.taps = w1.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
        w1.df_cache_k.assign(static_cast<size_t>(dc.n_layers), nullptr);
        w1.df_cache_v.assign(static_cast<size_t>(dc.n_layers), nullptr);
        for (int l = 0; l < dc.n_layers; ++l) {
            const size_t elems = cache_slots * static_cast<size_t>(draft_kv_alloc_cap) *
                                 static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
            w1.df_cache_k[static_cast<size_t>(l)] = w1.alloc<__half>(elems);
            w1.df_cache_v[static_cast<size_t>(l)] = w1.alloc<__half>(elems);
        }
        kernels::k_set_int<<<1, 1, 0, w1.stream>>>(w1.df_d_min_pos, 0);
        kernels::k_set_int<<<1, 1, 0, w1.stream>>>(w1.df_d_kv_len, 1);
        copy12(w1.df_mask_emb, ws[0].df_mask_emb, static_cast<size_t>(H) * sizeof(float));

        draft_tp2_layers.clear();
        draft_tp2_layers.resize(static_cast<size_t>(dc.n_layers));
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& src = model.df_layers[static_cast<size_t>(l)];
            auto& dst = draft_tp2_layers[static_cast<size_t>(l)];
            auto copy_mat_full = [&](const GpuMatrix& m, GpuMatrix& out) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                uint8_t* d = ws[1].alloc<uint8_t>(m.bytes);
                GpuMatrix om = m;
                om.d_ptr = d;
                om.device = 1;
                om.owns_mem = false;
                copy12(d, m.d_ptr, m.bytes);
                out = om;
            };
            copy_mat_full(src.wq, dst.wq);
            copy_mat_full(src.wk, dst.wk);
            copy_mat_full(src.wv, dst.wv);
            copy_mat_full(src.wo, dst.wo);
            copy_mat_full(src.attn_conv_proj, dst.attn_conv_proj);
            copy_mat_full(src.ffn_conv_proj, dst.ffn_conv_proj);
            auto copy_vec = [&](const GpuVec& v, GpuVec& out) {
                if (!v.d_ptr || v.len <= 0) { out = GpuVec{}; return; }
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                float* d = ws[1].alloc<float>(static_cast<size_t>(v.len));
                copy12(d, v.d_ptr, static_cast<size_t>(v.len) * sizeof(float));
                out = v;
                out.d_ptr = d;
                out.device = 1;
            };
            copy_vec(src.attn_norm, dst.attn_norm);
            copy_vec(src.ffn_norm, dst.ffn_norm);
            copy_vec(src.q_norm, dst.q_norm);
            copy_vec(src.k_norm, dst.k_norm);
            copy_vec(src.attn_conv_base, dst.attn_conv_base);
            copy_vec(src.ffn_conv_base, dst.ffn_conv_base);
            auto shard_n = [&](const GpuMatrix& m, GpuMatrix& r0, GpuMatrix& r1) {
                const int N = m.n_out, K = m.n_in;
                const size_t half_b = static_cast<size_t>(N / 2 >> 4) * static_cast<size_t>(K >> 8) * q4k_cb;
                if (half_b * 2 != m.bytes) throw std::runtime_error("draft_tp2 n-shard size mismatch");
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                uint8_t* d1 = ws[1].alloc<uint8_t>(half_b);
                const uint8_t* sm = static_cast<const uint8_t*>(m.d_ptr);
                copy12(d1, sm + half_b, half_b);
                r0 = m; r0.n_out = N / 2; r0.bytes = half_b; r0.owns_mem = false;
                r1 = m; r1.d_ptr = d1; r1.n_out = N / 2; r1.bytes = half_b; r1.device = 1; r1.owns_mem = false;
            };
            shard_n(src.wffn_gate, dst.gate[0], dst.gate[1]);
            shard_n(src.wffn_up, dst.up[0], dst.up[1]);
            {
                const int N = src.wffn_down.n_out, K = src.wffn_down.n_in;
                const int tiles = N >> 4, chunks = K >> 8, half_c = chunks / 2;
                const size_t shard_b = static_cast<size_t>(tiles) * static_cast<size_t>(half_c) * q4k_cb;
                if (shard_b * 2 != src.wffn_down.bytes) throw std::runtime_error("draft_tp2 down size mismatch");
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                uint8_t* d0 = ws[0].alloc<uint8_t>(shard_b);
                const uint8_t* sm = static_cast<const uint8_t*>(src.wffn_down.d_ptr);
                auto launch_slice = [&](uint8_t* dst, int coff) {
                    const size_t total = static_cast<size_t>(tiles) * static_cast<size_t>(half_c);
                    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 65535));
                    k_copy_tiled_chunk_slice<<<blocks, 256, 0, ws[0].stream>>>(
                        sm, dst, tiles, chunks, coff, half_c, static_cast<int>(q4k_cb));
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                };
                launch_slice(d0, 0);
                void* tmp = nullptr;
                GLIMMER_CUDA_CHECK(cudaMalloc(&tmp, shard_b));
                launch_slice(static_cast<uint8_t*>(tmp), half_c);
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                uint8_t* d1 = ws[1].alloc<uint8_t>(shard_b);
                copy12(d1, tmp, shard_b);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                cudaFree(tmp);
                dst.down[0] = src.wffn_down;
                dst.down[0].d_ptr = d0;
                dst.down[0].n_in = half_c * 256;
                dst.down[0].bytes = shard_b;
                dst.down[0].owns_mem = false;
                dst.down[1] = src.wffn_down;
                dst.down[1].d_ptr = d1;
                dst.down[1].n_in = half_c * 256;
                dst.down[1].bytes = shard_b;
                dst.down[1].device = 1;
                dst.down[1].owns_mem = false;
            }
        }
        {
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            uint8_t* dfc = ws[1].alloc<uint8_t>(model.df_fc.bytes);
            copy12(dfc, model.df_fc.d_ptr, model.df_fc.bytes);
            draft_tp2_fc = model.df_fc;
            draft_tp2_fc.d_ptr = dfc;
            draft_tp2_fc.device = 1;
            draft_tp2_fc.owns_mem = false;
            auto copy_norm = [&](const GpuVec& v, GpuVec& out) {
                float* d = ws[1].alloc<float>(static_cast<size_t>(v.len));
                copy12(d, v.d_ptr, static_cast<size_t>(v.len) * sizeof(float));
                out = v;
                out.d_ptr = d;
                out.device = 1;
            };
            copy_norm(model.df_hidden_norm, draft_tp2_hidden_norm);
            copy_norm(model.df_output_norm, draft_tp2_output_norm);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        draft_tp2_enabled = true;
        std::fprintf(stderr, "[glimmer] draft TP2 enabled (FFN sharded N/K, attention+conv replicated, caches on both GPUs)\n");
        return true;
    }

    std::vector<std::vector<int32_t>> draft_propose_batch_tp2(const std::vector<int>& slots) {
        std::vector<std::vector<int32_t>> out(slots.size());
        bdf_last_q.clear();
        bdf_last_q.resize(slots.size());
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int S = static_cast<int>(slots.size());
        const int M = draft_block_m;
        if (S <= 0 || M < 2 || !dc.enabled || !(model.selector_on_host && host_selector.ready())) return out;
        const int K = std::min(M - 1, std::max(1, draft_offer_k));
        const int T = S * M;
        const int Tsel = S * K;
        const int H = dc.n_embd;
        const int I = dc.n_ff / 2;
        const int qdim = dc.n_head * dc.head_dim;
        const int kvdim = dc.n_kv * dc.head_dim;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                  static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
        std::vector<int32_t> anchors(static_cast<size_t>(S));
        for (int s = 0; s < S; ++s) {
            anchors[static_cast<size_t>(s)] =
                batch_slots_state[static_cast<size_t>(slots[static_cast<size_t>(s)])].last_token;
        }
        static const bool dtp2_dbg = [](){ const char* e = std::getenv("GLIMMER_DRAFT_TP2_DEBUG"); return e && std::atoi(e) != 0; }();
        static bool dtp2_dbg_done = false;
        const bool dtp2_dbg_now = dtp2_dbg && !dtp2_dbg_done;
        PinnedBuf<float> dtp2_ha, dtp2_hb;
        PinnedBuf<uint16_t> dtp2_hc, dtp2_hd;
        if (dtp2_dbg_now) {
            dtp2_ha.alloc(static_cast<size_t>(T) * static_cast<size_t>(H));
            dtp2_hb.alloc(static_cast<size_t>(T) * static_cast<size_t>(H));
            dtp2_hc.alloc(1u << 20);
            dtp2_hd.alloc(1u << 20);
        }
        auto dtp2_cmp_f32 = [&](const char* tag, const float* p0, const float* p1, size_t n) {
            if (!dtp2_dbg_now) return;
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_hb.get(), p1, n * sizeof(float), cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_ha.get(), p0, n * sizeof(float), cudaMemcpyDeviceToHost));
            double md = 0.0, sum0 = 0.0, sum1 = 0.0;
            float ma0 = 0.0f, ma1 = 0.0f;
            size_t first_bad = n;
            for (size_t i = 0; i < n; ++i) {
                const float a = dtp2_ha.get()[i], b = dtp2_hb.get()[i];
                sum0 += a; sum1 += b;
                ma0 = std::max(ma0, fabsf(a)); ma1 = std::max(ma1, fabsf(b));
                const double d = fabs(static_cast<double>(a) - static_cast<double>(b));
                if (d > md) { md = d; if (first_bad == n) first_bad = i; }
            }
            std::fprintf(stderr, "[dtp2-dbg] %-14s md=%.6g ma0=%.6g ma1=%.6g sum0=%.9g sum1=%.9g first_bad=%zu\n", tag, md, ma0, ma1, sum0, sum1, first_bad);
        };
        auto dtp2_cmp_u16 = [&](const char* tag, const __half* p0, const __half* p1, size_t n) {
            if (!dtp2_dbg_now) return;
            n = std::min<size_t>(n, 1u << 20);
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_hd.get(), p1, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_hc.get(), p0, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            size_t nd = 0;
            for (size_t i = 0; i < n; ++i) if (dtp2_hc.get()[i] != dtp2_hd.get()[i]) ++nd;
            std::fprintf(stderr, "[dtp2-dbg] %-14s diff_elems=%zu/%zu\n", tag, nd, n);
        };
        if (dtp2_dbg_now) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        int pr_d16 = g_phase_prof.begin(16, ws[0].stream);
        wait_h_emb();
        for (int s = 0; s < S; ++s) {
            const int sl = slots[static_cast<size_t>(s)];
            const int pos = batch_slots_state[static_cast<size_t>(sl)].pos;
            h_df_slot_pos.get()[sl] = pos;
            h_df_slot_len.get()[sl] = pos + M;
        }
        model.dequant_embeddings_to_f32(anchors.data(), S, h_emb.get(), false);
        for (int r = 0; r < 2; ++r) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(r));
            auto& w = ws[r];
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                w.df_x, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float),
                h_emb.get(), static_cast<size_t>(H) * sizeof(float),
                static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(S),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_slot_pos, h_df_slot_pos.get(),
                                               static_cast<size_t>(parallel_slots) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_slot_len, h_df_slot_len.get(),
                                               static_cast<size_t>(parallel_slots) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            const DFlashLayerWeights dl0 = draft_get_layer(0, r);
            for (int s = 0; s < S; ++s) {
                kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
                    w.df_x + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.df_mask_emb, M, H);
            }
            kernels::launch_rmsnorm(w.df_x, dl0.attn_norm.d_ptr, w.df_norm,
                                    T, H, dc.rms_eps, w.stream);
        }
        if (pr_d16 >= 0) g_phase_prof.end(pr_d16, ws[0].stream);
        if (dtp2_dbg_now) {
            dtp2_cmp_f32("init_df_x", ws[0].df_x, ws[1].df_x, static_cast<size_t>(T) * static_cast<size_t>(H));
            dtp2_cmp_f32("init_df_norm", ws[0].df_norm, ws[1].df_norm, static_cast<size_t>(T) * static_cast<size_t>(H));
            const int sl0 = slots[0];
            dtp2_cmp_u16("cacheL0_slot0", ws[0].df_cache_k[0] + static_cast<size_t>(sl0) * slot_elems,
                         ws[1].df_cache_k[0] + static_cast<size_t>(sl0) * slot_elems, slot_elems);
            dtp2_cmp_u16("cacheL4_slot0", ws[0].df_cache_k[dc.n_layers - 1] + static_cast<size_t>(sl0) * slot_elems,
                         ws[1].df_cache_k[dc.n_layers - 1] + static_cast<size_t>(sl0) * slot_elems, slot_elems);
        }
        static const bool draft_ar_fp16 = []() {
            const char* e = std::getenv("GLIMMER_DRAFT_AR_FP16");
            return e != nullptr && std::atoi(e) != 0;
        }();
        static const bool no_draft_pipe = []() {
            const char* e = std::getenv("GLIMMER_DRAFT_PIPE");
            return !(e != nullptr && std::atoi(e) != 0);
        }();
        const int dd0 = ((H * 5 / 8) / 64) * 64;
        const int dd1 = H - dd0;
        const bool draft_pipe_global = !draft_ar_fp16 && !no_draft_pipe && !dtp2_dbg_now &&
                                       tp_ar_gpu && T >= 4 && T <= 16 && (H % 128) == 0 &&
                                       dd0 >= 128 && dd1 >= 128 &&
                                       ws[0].ar_stream != nullptr && ws[1].ar_stream != nullptr &&
                                       ws[0].pipe_tmp[0] != nullptr && ws[1].pipe_tmp[0] != nullptr &&
                                       ws[0].kv_part_o != nullptr &&
                                       ar_max_elems >= static_cast<size_t>(T) * static_cast<size_t>(dd0) * 2u;
        for (int l = 0; l < dc.n_layers; ++l) {
            auto draft_dn_ready = [&](int r) -> bool {
                const DFlashLayerWeights dl = draft_get_layer(l, r);
                if (!allow_tc16(ws[r]) || !ws[r].ffn_q8_1) return false;
                if (dl.wffn_gate.sm86_tiled_kind != tiled86::kQ4K || dl.wffn_up.sm86_tiled_kind != tiled86::kQ4K ||
                    dl.wffn_down.sm86_tiled_kind != tiled86::kQ4K) return false;
                if (dl.wffn_gate.n_out != I || dl.wffn_up.n_out != I || (I & 255) != 0) return false;
                if (dl.wffn_down.n_in != I || dl.wffn_down.n_out != H) return false;
                return true;
            };
            const bool draft_pipe_layer = draft_pipe_global && draft_dn_ready(0) && draft_dn_ready(1);
            ws[0].pipe_down_done = false;
            ws[1].pipe_down_done = false;
            for (int r = 0; r < 2; ++r) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                auto& w = ws[r];
                const DFlashLayerWeights dl = draft_get_layer(l, r);
                int pr_d17 = (r == 0) ? g_phase_prof.begin(17, w.stream) : -1;
                project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, T, false);
                const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                       !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                       !dl.wq.packed && !dl.wk.packed && !dl.wv.packed &&
                                       !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                       !will_use_fp4_tc(w, dl.wq, T) && !will_use_fp4_tc(w, dl.wk, T) &&
                                       !will_use_fp4_tc(w, dl.wv, T);
                kernels::launch_dflash_conv_q8_1(
                    w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                    qkv_quant ? nullptr : w.df_prep,
                    qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                    T, H, 0, w.stream, M);
                if (qkv_quant) {
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (pr_d17 >= 0) g_phase_prof.end(pr_d17, w.stream);
                int pr_d18 = (r == 0) ? g_phase_prof.begin(18, w.stream) : -1;
                bool qkv_done = false;
                if (allow_tc16(w) && T >= 4 && T <= 64 &&
                    dl.wq.sm86_tiled_kind == tiled86::kQ4K &&
                    dl.wk.sm86_tiled_kind == tiled86::kQ4K &&
                    dl.wv.sm86_tiled_kind == tiled86::kQ4K) {
                    qkv_done = tiled86::launch_q4k_tiled_multi_tc(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, T, w.stream);
                } else if (allow_tc16(w) && T >= 4 && T <= 32 &&
                    dl.wq.sm86_tiled_kind == tiled86::kNone && dl.wk.sm86_tiled_kind == tiled86::kNone &&
                    dl.wv.sm86_tiled_kind == tiled86::kNone &&
                    dl.wq.qtype == 12 && dl.wk.qtype == 12 && dl.wv.qtype == 12) {
                    const bool multi_ok = (w.sm_major == 8 && w.sm_minor == 6 &&
                        tc16::launch_tc16_q4k_multi_3stage(
                            dl.wq.d_ptr, w.q, dl.wq.n_out,
                            dl.wk.d_ptr, w.k, dl.wk.n_out,
                            dl.wv.d_ptr, w.v, dl.wv.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, dl.wq.n_in, T, w.stream)) ||
                        tc16::launch_tc16_q4k_multi(
                            dl.wq.d_ptr, w.q, dl.wq.n_out,
                            dl.wk.d_ptr, w.k, dl.wk.n_out,
                            dl.wv.d_ptr, w.v, dl.wv.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, dl.wq.n_in, T, w.stream);
                    qkv_done = multi_ok;
                }
                if (!qkv_done) {
                    project(w, dl.wq, w.df_prep, w.q, T, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, T, true);
                    project(w, dl.wv, w.df_prep, w.v, T, true);
                }
                if (pr_d18 >= 0) g_phase_prof.end(pr_d18, w.stream);
                int pr_d19 = (r == 0) ? g_phase_prof.begin(19, w.stream) : -1;
                for (int s = 0; s < S; ++s) {
                    const int sl = slots[static_cast<size_t>(s)];
                    kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv),
                                                      static_cast<unsigned>(M)),
                                                 static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                        w.q + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim),
                        w.k + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(kvdim),
                        w.v + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(kvdim),
                        dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                        w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems,
                        w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems,
                        w.df_slot_pos + sl, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                        dc.rms_eps, dc.rope_base, true, dcap, false);
                }
                for (int s = 0; s < S; ++s) {
                    const int sl = slots[static_cast<size_t>(s)];
                    const float* qs = w.q + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim);
                    float* os = w.attn_out + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim);
                    __half* ck = w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems;
                    __half* cv = w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems;
                    if (use_kv_split && w.kv_part_o != nullptr &&
                        dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                        static const int df_splits_override = []() { const char* e = std::getenv("GLIMMER_DF_SPLITS"); return e ? std::atoi(e) : 0; }();
                        const int df_tc_splits = (df_splits_override > 0) ? df_splits_override
                            : ((w.sm_count >= 120) ? 16 : std::max(1, std::min(64, (w.sm_count * 2) / std::max(1, dc.n_kv))));
                        if (fatc::available(w.sm_major, w.sm_minor) &&
                            fatc::launch_dflash_gqa4_splitk_tc(
                                qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim,
                                dsw, dcap, attn_scale, df_tc_splits, w.sm_major, w.stream, 0, w.df_d_min_pos)) {
                            kernels::launch_gqa_split_reduce(
                                w.kv_part_o, w.kv_part_m, w.kv_part_l, os,
                                M, dc.n_head, dc.head_dim, df_tc_splits, df_tc_splits, w.stream);
                        } else {
                            constexpr int kDfSplits = 8;
                            const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                            if (use_fast_exp2) {
                                kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                                    qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                    w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale,
                                    kDfSplits, 0, w.df_d_min_pos);
                            } else {
                                kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                                    qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                    w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale,
                                    kDfSplits, 0, w.df_d_min_pos);
                            }
                            kernels::launch_gqa_split_reduce(
                                w.kv_part_o, w.kv_part_m, w.kv_part_l, os,
                                M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                        }
                    } else {
                        kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)),
                                                         256, 0, w.stream>>>(
                            qs, ck, cv, os, w.df_slot_len + sl, dc.n_head, dc.n_kv, dc.head_dim,
                            dsw, dcap, false, attn_scale, w.df_d_min_pos);
                    }
                }
                if (pr_d19 >= 0) g_phase_prof.end(pr_d19, w.stream);
                int pr_d20 = (r == 0) ? g_phase_prof.begin(20, w.stream) : -1;
                project(w, dl.wo, w.attn_out, w.branch, T, false);
                if (r == 0 && pr_d20 >= 0) g_phase_prof.end(pr_d20, ws[0].stream);
                if (dtp2_dbg_now && l == 0) {
                    const size_t ncmp = static_cast<size_t>(T) * static_cast<size_t>(H);
                    if (r == 0) {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_ha.get(), ws[0].branch, ncmp * sizeof(float), cudaMemcpyDeviceToHost));
                    } else {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(dtp2_hb.get(), ws[1].branch, ncmp * sizeof(float), cudaMemcpyDeviceToHost));
                        double md = 0.0, s0 = 0.0, s1 = 0.0;
                        float ma0 = 0.0f, ma1 = 0.0f;
                        for (size_t i = 0; i < ncmp; ++i) {
                            const float a = dtp2_ha.get()[i], b = dtp2_hb.get()[i];
                            s0 += a; s1 += b;
                            ma0 = std::max(ma0, fabsf(a)); ma1 = std::max(ma1, fabsf(b));
                            md = std::max(md, fabs(static_cast<double>(a) - static_cast<double>(b)));
                        }
                        std::fprintf(stderr, "[dtp2-dbg] L0_wo_r0_r1  md=%.6g ma0=%.6g ma1=%.6g sum0=%.9g sum1=%.9g\n", md, ma0, ma1, s0, s1);
                    }
                }
                int pr_d21 = (r == 0) ? g_phase_prof.begin(21, w.stream) : -1;
                kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr, dl.ffn_norm.d_ptr,
                    w.df_norm, nullptr, T, H, 1, dc.rms_eps, w.stream, 0, M);
                project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, T, false);
                const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                      ((H & 31) == 0) &&
                                      !dl.wffn_gate.packed && !dl.wffn_up.packed &&
                                      !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                      !will_use_fp4_tc(w, dl.wffn_gate, T) && !will_use_fp4_tc(w, dl.wffn_up, T);
                kernels::launch_dflash_conv_q8_1(
                    w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                    gu_quant ? nullptr : w.df_prep,
                    gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                    T, H, 0, w.stream, M);
                if (gu_quant) {
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (pr_d21 >= 0) g_phase_prof.end(pr_d21, w.stream);
                int pr_d22 = (r == 0) ? g_phase_prof.begin(22, w.stream) : -1;
                const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                      will_use_q8_1_proj(w, dl.wffn_down, T, false) &&
                                      !dl.wffn_down.nvfp4_prepacked &&
                                      !will_use_fp4_tc(w, dl.wffn_down, T);
                if (allow_tc16(w) && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                    dl.wffn_gate.sm86_tiled_kind == tiled86::kQ4K &&
                    dl.wffn_up.sm86_tiled_kind == tiled86::kQ4K &&
                    dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                    (I & 255) == 0 && T >= 4 && T <= 64 &&
                    tiled86::launch_q4k_tiled_ffn_gu_tc(
                        dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                        dl.wffn_gate.n_in, I, T, w.stream)) {
                    bool d_ok = false;
                    if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ4K) {
                        bool split_done = false;
                        if (draft_pipe_layer) {
                            const bool ok0 = tiled86::launch_q4k_tiled_tc_subrange(
                                dl.wffn_down.d_ptr, w.ffn_q8_1, w.pipe_tmp[0], I, dd0, 0,
                                w.kv_part_o, w.kv_part_o_floats, T, w.stream);
                            if (ok0) {
                                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h0.get(), w.stream));
                                const bool ok1 = tiled86::launch_q4k_tiled_tc_subrange(
                                    dl.wffn_down.d_ptr, w.ffn_q8_1, w.pipe_tmp[1], I, dd1, dd0,
                                    w.kv_part_o, w.kv_part_o_floats, T, w.stream);
                                if (ok1) {
                                    GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h1.get(), w.stream));
                                    split_done = true;
                                }
                            }
                            if (!split_done) {
                                throw std::runtime_error("draft TP2 pipelined down launch failed on layer " + std::to_string(l));
                            }
                        }
                        if (split_done) {
                            w.pipe_down_done = true;
                            d_ok = true;
                        } else {
                            d_ok = tiled86::launch_q4k_tiled_tc(
                                dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                                I, H, T, w.stream);
                        }
                    } else if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ6K) {
                        d_ok = tiled86::launch_q6k_tiled_tc(
                            dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                            I, H, T, w.stream);
                    } else {
                        d_ok = glimmer_tc16_dispatch(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1,
                                                     w.branch, I, H, T, tc16_bm_mode, w.stream) ||
                               glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1,
                                                 w.branch, I, H, T, w.stream);
                    }
                    if (!d_ok) throw std::runtime_error("batch dflash tp2 ffn_down failed");
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    project(w, dl.wffn_gate, w.df_prep, w.ffn_g, T, gu_quant);
                    project(w, dl.wffn_up, w.df_prep, w.ffn_u, T, true);
                    if (dn_quant) {
                        kernels::launch_swiglu_quant_q8_1(
                            w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                            T * I, false, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    } else {
                        kernels::k_swiglu_inplace<<<(((T * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                            w.ffn_g, w.ffn_u, T * I);
                    }
                    project(w, dl.wffn_down, w.ffn_act, w.branch, T, dn_quant);
                }
                if (pr_d22 >= 0) g_phase_prof.end(pr_d22, w.stream);
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            int pr_d23 = g_phase_prof.begin(23, ws[0].stream);
            const bool draft_pipe_done = draft_pipe_layer && ws[0].pipe_down_done && ws[1].pipe_down_done;
            if (draft_pipe_done) {
                for (int d = 0; d < 2; ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[d].ar_stream, ws[d].ev_pipe_h0.get(), 0));
                }
                draft_allreduce_pipe_half(T, dd0, 0, 0);
                for (int d = 0; d < 2; ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[d].ar_stream, ws[d].ev_pipe_h1.get(), 0));
                }
                draft_allreduce_pipe_half(T, dd1, dd0, 1);
                for (int d = 0; d < 2; ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ws[d].ev_pipe_done.get(), ws[d].ar_stream));
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            } else {
                draft_allreduce_branch_f32(T);
            }
            const bool last_df = (l == dc.n_layers - 1);
            const int norm_start = last_df ? 1 : 0;
            const int out_rows = M - norm_start;
            for (int r = 0; r < 2; ++r) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                auto& w = ws[r];
                if (draft_pipe_done) {
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_pipe_done.get(), 0));
                }
                const DFlashLayerWeights dl = draft_get_layer(l, r);
                const float* next_nw;
                if (last_df) {
                    next_nw = (r == 0) ? model.df_output_norm.d_ptr : draft_tp2_output_norm.d_ptr;
                } else {
                    next_nw = (r == 0) ? model.df_layers[static_cast<size_t>(l + 1)].attn_norm.d_ptr
                                       : draft_tp2_layers[static_cast<size_t>(l + 1)].attn_norm.d_ptr;
                }
                kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr, next_nw,
                    w.df_norm, nullptr, T, H, 1, dc.rms_eps, w.stream, norm_start, M);
                if (r == 0 && pr_d23 >= 0) g_phase_prof.end(pr_d23, ws[0].stream);
            }
            if (dtp2_dbg_now) {
                char tagx[32];
                std::snprintf(tagx, sizeof(tagx), "L%d_df_x", l);
                dtp2_cmp_f32(tagx, ws[0].df_x, ws[1].df_x, static_cast<size_t>(T) * static_cast<size_t>(H));
                std::snprintf(tagx, sizeof(tagx), "L%d_branch", l);
                dtp2_cmp_f32(tagx, ws[0].branch, ws[1].branch, static_cast<size_t>(T) * static_cast<size_t>(H));
                std::snprintf(tagx, sizeof(tagx), "L%d_dfnorm", l);
                dtp2_cmp_f32(tagx, ws[0].df_norm, ws[1].df_norm, static_cast<size_t>(S) * static_cast<size_t>(out_rows) * static_cast<size_t>(H));
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        auto& w = ws[0];
        int pr_d24 = g_phase_prof.begin(24, w.stream);
        const float* sel_src = w.df_norm;
        if (M - 1 != K) {
            for (int s = 0; s < S; ++s) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.df_prep + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(H),
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(M - 1) * static_cast<size_t>(H),
                    static_cast<size_t>(K) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyDeviceToDevice, w.stream));
            }
            sel_src = w.df_prep;
        }
        static const bool no_draft_split = [](){ const char* e=std::getenv("GLIMMER_NO_DRAFT_SPLIT"); return e && std::atoi(e)!=0; }();
        const bool df_split = !no_draft_split && output_head_split_ready && !use_bitplane_head &&
            model.output_weight_lo.d_ptr != nullptr && model.output_weight_hi.d_ptr != nullptr &&
            model.output_weight_draft.d_ptr == model.output_weight.d_ptr &&
            ws[1].logits != nullptr && ws[1].split_cands != nullptr &&
            ws[1].topk_part != nullptr && ws[1].topk_part_cnt != nullptr &&
            ws[1].q8_1 != nullptr && h_df_cands_hi.get() != nullptr &&
            h_df_cand_cnt_hi.get() != nullptr && h_q8_stage.get() != nullptr &&
            ((H & 31) == 0);
        bool df_split_used = false;
        if (df_split) {
            const int v0 = model.output_weight_lo.n_out;
            const int v1 = cfg.vocab_size - v0;
            const size_t q8_bytes = static_cast<size_t>(Tsel) * static_cast<size_t>(H >> 5) * 36u;
            glimmer_quantize_q8_1(sel_src, w.q8_1, H, Tsel, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_q8_stage.get(), w.q8_1, q8_bytes,
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_split_head.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_split_head.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].q8_1, h_q8_stage.get(), q8_bytes,
                                               cudaMemcpyHostToDevice, ws[1].stream));
            ws[1].q8_1_valid = true;
            ws[1].x_f16_fmt = ActBufFormat::Invalid;
            project(ws[1], model.output_weight_hi, ws[1].x_norm, ws[1].logits, Tsel, true, false);
            kernels::launch_logits_epilogue_topk16(
                ws[1].logits, ws[1].topk_part, ws[1].topk_part_cnt,
                ws[1].split_cands, ws[1].split_cand_cnt,
                Tsel, v1, dc.logit_scale, dc.logit_softcap, ws[1].stream, ws[1].topk_thresh);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands_hi.get(), ws[1].split_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt_hi.get(), ws[1].split_cand_cnt,
                static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            project(w, model.output_weight_lo, sel_src, w.logits, Tsel, true, false);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                Tsel, v0, dc.logit_scale, dc.logit_softcap, w.stream, w.topk_thresh);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            df_split_used = true;
        } else if (!(use_bitplane_head && model.draft_device == tail_device() &&
                     bp_head.draft_topk16_fast(const_cast<float*>(sel_src), nullptr, Tsel,
                                               dc.logit_scale, dc.logit_softcap,
                                               w.df_cands, w.df_cand_cnt, w.stream))) {
            project(w, model.output_weight_draft, sel_src, w.logits, Tsel, false);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                Tsel, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream, w.topk_thresh);
        }
        project(w, model.df_sel_hidden, sel_src, w.df_gate, Tsel, false);
        if (pr_d24 >= 0) g_phase_prof.end(pr_d24, w.stream);
        if (!df_split_used) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt,
                static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_df_gate.get(), w.df_gate,
            static_cast<size_t>(Tsel) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        if (df_split_used) {
            cpu_merge_df_cands(
                h_df_cands.get(), h_df_cand_cnt.get(),
                h_df_cands_hi.get(), h_df_cand_cnt_hi.get(),
                Tsel, model.output_weight_lo.n_out, h_df_cands.get(), h_df_cand_cnt.get());
        }
        std::vector<float> cand_q(static_cast<size_t>(K) * 16u);
        std::vector<int32_t> ids(static_cast<size_t>(M));
        for (int s = 0; s < S; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(slots[static_cast<size_t>(s)])];
            const bool do_reject_sample = use_sample_reject && st.opts.temperature > 0.0f &&
                                          !st.opts.penalties_active();
            if (do_reject_sample) {
                bdf_last_q[static_cast<size_t>(s)].resize(static_cast<size_t>(K));
                host_selector.sample_chain(
                    h_df_cands.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * 16u,
                    h_df_gate.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(dc.selector_rank),
                    ids.data(), bdf_last_q[static_cast<size_t>(s)].data(),
                    anchors[static_cast<size_t>(s)],
                    h_df_cand_cnt.get() + static_cast<size_t>(s) * static_cast<size_t>(K),
                    K, st.opts.temperature, st.ze_seed, static_cast<uint64_t>(st.pos),
                    draft_q_temp_scale, draft_dot_scale, draft_q_topk);
            } else {
                host_selector.select_chain(
                    h_df_cands.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * 16u,
                    h_df_gate.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(dc.selector_rank),
                    ids.data(), cand_q.data(), anchors[static_cast<size_t>(s)],
                    h_df_cand_cnt.get() + static_cast<size_t>(s) * static_cast<size_t>(K), K);
            }
            out[static_cast<size_t>(s)].assign(ids.begin(), ids.begin() + K + 1);
        }
        if (dtp2_dbg_now) {
            dtp2_dbg_done = true;
            std::fprintf(stderr, "[dtp2-dbg] anchor0=%d chain0:", anchors.empty() ? -1 : anchors[0]);
            for (int i = 0; i < static_cast<int>(out[0].size()); ++i) std::fprintf(stderr, " %d", out[0][i]);
            std::fprintf(stderr, "\n");
        }
        g_phase_prof.flush();
        return out;
    }

    void ingest_draft_taps_slot(int slot, int row_off, int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        if (draft_tp2_enabled) {
            const int H = model.cfg.n_embd;
            const int kvdim = dc.n_kv * dc.head_dim;
            const int dcap = draft_kv_ring_cap;
            const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                      static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
            for (int r = 0; r < 2; ++r) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                auto& w = ws[r];
                const float* taps_ptr = w.taps + static_cast<size_t>(row_off) * 5u * static_cast<size_t>(H);
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_slot_pos + slot, df_pos0);
                const GpuMatrix& fc = (r == 0) ? model.df_fc : draft_tp2_fc;
                const GpuVec& hnorm = (r == 0) ? model.df_hidden_norm : draft_tp2_hidden_norm;
                project(w, fc, const_cast<float*>(taps_ptr), w.df_ctx, T, false);
                kernels::launch_rmsnorm(w.df_ctx, hnorm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const DFlashLayerWeights dl = draft_get_layer(l, r);
                    project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
                    project(w, dl.wv, w.df_ctx, w.v, T, true);
                    kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                                 static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                        nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                        w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_elems,
                        w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_elems,
                        w.df_slot_pos + slot, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                        dc.rms_eps, dc.rope_base, true, dcap, false);
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            return;
        }
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        const int H = model.cfg.n_embd;
        const int dcap = draft_kv_ring_cap;
        const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                  static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
        const float* taps_ptr = w.taps + static_cast<size_t>(row_off) * 5u * static_cast<size_t>(H);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_slot_pos + slot, df_pos0);
        project(w, model.df_fc, const_cast<float*>(taps_ptr), w.df_ctx, T, false);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, T, true);
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_elems,
                w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_elems,
                w.df_slot_pos + slot, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_archive_samples_slot(int slot, int row_off, int T, int pos0) {
        if (!draft_archive_enabled || !model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        const int H = model.cfg.n_embd;
        const int kvdim = dc.n_kv * dc.head_dim;
        int sample_rows[kDraftStageRows];
        int sample_pos[kDraftStageRows];
        int ns = 0;
        for (int r = 0; r < T; ++r) {
            const int p = pos0 + r;
            if (p < 0 || (p % kDraftSampleStride) != 0) continue;
            if (ns >= kDraftStageRows) break;
            sample_rows[ns] = row_off + r;
            sample_pos[ns] = p;
            ++ns;
        }
        if (ns == 0) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        const size_t row_bytes = static_cast<size_t>(dc.n_layers) * 2u * static_cast<size_t>(kvdim) * sizeof(__half);
        if (!st.draft_archive) {
            st.draft_archive = std::make_shared<DraftArchive>(row_bytes);
        } else if (st.draft_archive.use_count() > 1) {
            st.draft_archive = std::make_shared<DraftArchive>(*st.draft_archive);
        }
        for (int i = 0; i < ns; ++i) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.df_pack + static_cast<size_t>(i) * 5u * static_cast<size_t>(H),
                w.taps + static_cast<size_t>(sample_rows[i]) * 5u * static_cast<size_t>(H),
                static_cast<size_t>(5u * H) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
            h_arch_pos.get()[i] = sample_pos[i];
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_arch_row_pos, h_arch_pos.get(),
                                           static_cast<size_t>(ns) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
        project(w, model.df_fc, w.df_pack, w.df_ctx, ns, false);
        kernels::launch_rmsnorm(w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx,
                                ns, dc.n_embd, dc.rms_eps, w.stream);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[static_cast<size_t>(l)];
            project(w, dl.wk, w.df_ctx, w.k, ns, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, ns, true);
            __half* out_k = w.df_arch_kv + static_cast<size_t>(2 * l) * 16u * static_cast<size_t>(kvdim);
            __half* out_v = w.df_arch_kv + static_cast<size_t>(2 * l + 1) * 16u * static_cast<size_t>(kvdim);
            kernels::k_arch_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(ns)),
                                              static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.k, w.v, dl.k_norm.d_ptr, out_k, out_v, w.df_arch_row_pos,
                ns, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base);
        }
        const size_t chunk_elems = static_cast<size_t>(dc.n_layers) * 2u * 16u * static_cast<size_t>(kvdim);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_arch_chunk.get(), w.df_arch_kv,
                                           chunk_elems * sizeof(__half),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        const size_t seg_bytes = static_cast<size_t>(kvdim) * sizeof(__half);
        std::vector<uint8_t> row(row_bytes);
        const uint8_t* host = reinterpret_cast<const uint8_t*>(h_arch_chunk.get());
        for (int i = 0; i < ns; ++i) {
            for (int l = 0; l < dc.n_layers; ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    const size_t src_seg = (static_cast<size_t>(2 * l + kv) * 16u) + static_cast<size_t>(i);
                    std::memcpy(row.data() + static_cast<size_t>(2 * l + kv) * seg_bytes,
                                host + src_seg * seg_bytes, seg_bytes);
                }
            }
            st.draft_archive->put(sample_pos[i], row.data());
        }
    }

    void bdf_stage_draft_history() {
        if (!draft_archive_enabled || !sparse_ready || max_pages_per_slot <= 0 ||
            !h_sparse_pages || !h_sparse_counts || !h_stage_upload) return;
        const auto& dc = model.df_cfg;
        const int kvdim = dc.n_kv * dc.head_dim;
        const size_t slot_stage_elems = static_cast<size_t>(kDraftStageRows) * static_cast<size_t>(kvdim);
        const size_t row_bytes = static_cast<size_t>(dc.n_layers) * 2u * static_cast<size_t>(kvdim) * sizeof(__half);
        bool any_eligible = false;
        for (int s = 0; s < parallel_slots; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (!st.active || !st.draft_archive || st.pos <= sparse_min_tokens) continue;
            if (hidraft_refresh > 0 && st.stage_attempted &&
                st.pos - st.staged_anchor < hidraft_refresh) continue;
            any_eligible = true;
            break;
        }
        if (!any_eligible) return;
        auto& dw = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(dw.stream));

        struct StageSlot { int slot = -1; int n = 0; std::vector<int32_t> rows; };
        std::vector<StageSlot> uploads;
        for (int s = 0; s < parallel_slots; ++s) {
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (!st.active) continue;
            if (st.pos <= sparse_min_tokens || !st.draft_archive) {
                st.staged_count = 0;
                st.staged_hash = 0;
                st.stage_attempted = false;
                continue;
            }
            if (hidraft_refresh > 0 && st.stage_attempted &&
                st.pos - st.staged_anchor < hidraft_refresh) continue;
            const int cnt = h_sparse_counts.get()[s];
            const int32_t* pages = h_sparse_pages.get() + static_cast<size_t>(s) * static_cast<size_t>(max_pages_per_slot);
            const int limit = st.pos - draft_sw_win;
            int recent_start_page = std::max(0, (st.pos + 1 - sparse_recent_tokens)) >> 6;
            if (recent_start_page < sparse_sink_pages) recent_start_page = sparse_sink_pages;
            std::vector<int32_t> cand;
            ++bdf_prof_stage_sel;
            if (cnt > 0 && limit > 0) {
                cand.reserve(static_cast<size_t>(std::min(cnt, 512)) * 4u);
                for (int k = 0; k < cnt; ++k) {
                    const int lp = pages[k];
                    if (lp < 0) continue;
                    if (hidraft_mode == 1 && (lp < sparse_sink_pages || lp >= recent_start_page)) continue;
                    if (hidraft_mode == 2 && lp < sparse_sink_pages) continue;
                    if (hidraft_mode == 3 && lp < recent_start_page) continue;
                    const int start = lp * 64;
                    if (start >= limit) continue;
                    const int stop = std::min(start + 64, limit);
                    int p = ((start + kDraftSampleStride - 1) / kDraftSampleStride) * kDraftSampleStride;
                    for (; p < stop; p += kDraftSampleStride) {
                        if (st.draft_archive->has(p)) cand.push_back(p);
                    }
                }
            }
            const int found = static_cast<int>(cand.size());
            const int n = std::min(found, hidraft_max_rows);
            std::vector<int32_t> sel(static_cast<size_t>(n));
            uint64_t h = 1469598103934665603ULL;
            for (int j = 0; j < n; ++j) {
                const int p = cand[static_cast<size_t>(j) * static_cast<size_t>(found) / static_cast<size_t>(n)];
                sel[static_cast<size_t>(j)] = p;
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(p));
                h *= 1099511628211ULL;
            }
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(n));
            h *= 1099511628211ULL;
            st.stage_attempted = true;
            st.staged_anchor = st.pos;
            if (n == st.staged_count && h == st.staged_hash) continue;
            st.staged_hash = h;
            st.staged_count = n;
            if (n > 0) uploads.push_back({s, n, std::move(sel)});
        }
        if (uploads.empty()) return;
        for (const auto& up : uploads) {
            auto& ar = batch_slots_state[static_cast<size_t>(up.slot)].draft_archive;
            uint8_t* base = h_stage_upload.get() +
                            static_cast<size_t>(up.slot) * static_cast<size_t>(kDraftStageRows) * row_bytes;
            for (int j = 0; j < up.n; ++j) {
                const uint8_t* src = ar->row(up.rows[static_cast<size_t>(j)]);
                std::memcpy(base + static_cast<size_t>(j) * row_bytes, src, row_bytes);
            }
        }
        const size_t seg_bytes = static_cast<size_t>(kvdim) * sizeof(__half);
        for (const auto& up : uploads) {
            ++bdf_prof_stage_up;
            bdf_prof_stage_rows += up.n;
            const uint8_t* base = h_stage_upload.get() +
                                  static_cast<size_t>(up.slot) * static_cast<size_t>(kDraftStageRows) * row_bytes;
            for (int l = 0; l < dc.n_layers; ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    const uint8_t* src = base + static_cast<size_t>(2 * l + kv) * seg_bytes;
                    __half* dst = (kv == 0 ? dw.df_stage_k[static_cast<size_t>(l)]
                                           : dw.df_stage_v[static_cast<size_t>(l)]) +
                                  static_cast<size_t>(up.slot) * slot_stage_elems;
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        dst, seg_bytes, src, row_bytes, seg_bytes,
                        static_cast<size_t>(up.n), cudaMemcpyHostToDevice, dw.stream));
                }
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void ingest_draft_taps_batch(const std::vector<DfIngestRow>& items) {
        if (!model.df_cfg.enabled || items.empty()) return;
        const auto& dc = model.df_cfg;
        if (draft_tp2_enabled) {
            const int H = model.cfg.n_embd;
            const int kvdim = dc.n_kv * dc.head_dim;
            const int dcap = draft_kv_ring_cap;
            const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                      static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
            for (int r = 0; r < 2; ++r) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                auto& w = ws[r];
                int t_sum = 0;
                for (const auto& it : items) {
                    if (it.T <= 0) continue;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.df_pack + static_cast<size_t>(t_sum) * 5u * static_cast<size_t>(H),
                        w.taps + static_cast<size_t>(it.row_off) * 5u * static_cast<size_t>(H),
                        static_cast<size_t>(it.T) * 5u * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_slot_pos + it.slot, it.pos);
                    t_sum += it.T;
                }
                if (t_sum <= 0) continue;
                const GpuMatrix& fc = (r == 0) ? model.df_fc : draft_tp2_fc;
                const GpuVec& hnorm = (r == 0) ? model.df_hidden_norm : draft_tp2_hidden_norm;
                project(w, fc, w.df_pack, w.df_ctx, t_sum, false);
                kernels::launch_rmsnorm(w.df_ctx, hnorm.d_ptr, w.df_ctx, t_sum, dc.n_embd, dc.rms_eps, w.stream);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const DFlashLayerWeights dl = draft_get_layer(l, r);
                    const bool fuse_kv = allow_tc16(w) && t_sum >= 4 && t_sum <= 64 &&
                                         dl.wk.sm86_tiled_kind == tiled86::kQ4K &&
                                         dl.wv.sm86_tiled_kind == tiled86::kQ4K &&
                                         dl.wk.n_in == dl.wv.n_in;
                    if (fuse_kv) {
                        if (l == 0) {
                            glimmer_quantize_q8_1(w.df_ctx, w.q8_1, dc.n_embd, t_sum, w.stream);
                            w.q8_1_valid = true;
                            w.x_f16_fmt = ActBufFormat::Invalid;
                        }
                        if (!tiled86::launch_q4k_tiled_multi_tc(
                                dl.wk.d_ptr, w.k, dl.wk.n_out,
                                dl.wv.d_ptr, w.v, dl.wv.n_out,
                                nullptr, nullptr, 0, nullptr, nullptr, 0,
                                w.q8_1, dl.wk.n_in, t_sum, w.stream)) {
                            project(w, dl.wk, w.df_ctx, w.k, t_sum, true);
                            project(w, dl.wv, w.df_ctx, w.v, t_sum, true);
                        }
                    } else {
                        project(w, dl.wk, w.df_ctx, w.k, t_sum, l > 0);
                        project(w, dl.wv, w.df_ctx, w.v, t_sum, true);
                    }
                    int off = 0;
                    for (const auto& it : items) {
                        if (it.T <= 0) continue;
                        kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(it.T)),
                                                     static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                            nullptr,
                            w.k + static_cast<size_t>(off) * static_cast<size_t>(kvdim),
                            w.v + static_cast<size_t>(off) * static_cast<size_t>(kvdim),
                            dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                            w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(it.slot) * slot_elems,
                            w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(it.slot) * slot_elems,
                            w.df_slot_pos + it.slot, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                            dc.rms_eps, dc.rope_base, true, dcap, false);
                        off += it.T;
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            return;
        }
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        const int H = model.cfg.n_embd;
        const int kvdim = dc.n_kv * dc.head_dim;
        const int dcap = draft_kv_ring_cap;
        const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                  static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
        int t_sum = 0;
        for (const auto& it : items) {
            if (it.T <= 0) continue;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.df_pack + static_cast<size_t>(t_sum) * 5u * static_cast<size_t>(H),
                w.taps + static_cast<size_t>(it.row_off) * 5u * static_cast<size_t>(H),
                static_cast<size_t>(it.T) * 5u * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyDeviceToDevice, w.stream));
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_slot_pos + it.slot, it.pos);
            t_sum += it.T;
        }
        if (t_sum <= 0) return;
        project(w, model.df_fc, w.df_pack, w.df_ctx, t_sum, false);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, t_sum, dc.n_embd, dc.rms_eps, w.stream);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, t_sum, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, t_sum, true);
            int off = 0;
            for (const auto& it : items) {
                if (it.T <= 0) continue;
                kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(it.T)),
                                             static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                    nullptr,
                    w.k + static_cast<size_t>(off) * static_cast<size_t>(kvdim),
                    w.v + static_cast<size_t>(off) * static_cast<size_t>(kvdim),
                    dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(it.slot) * slot_elems,
                    w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(it.slot) * slot_elems,
                    w.df_slot_pos + it.slot, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                    dc.rms_eps, dc.rope_base, true, dcap, false);
                off += it.T;
            }
        }
    }

    void copy_slot_draft_cache(int from_slot, int to_slot) {
        if (!model.df_cfg.enabled || from_slot == to_slot) return;
        const auto& dc = model.df_cfg;
        const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                  static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
        const size_t bytes = slot_elems * sizeof(__half);
        const int n_ranks = draft_tp2_enabled ? 2 : 1;
        for (int r = 0; r < n_ranks; ++r) {
            const int rd = draft_tp2_enabled ? r : model.draft_device;
            auto& w = ws[rd];
            GLIMMER_CUDA_CHECK(cudaSetDevice(rd));
            for (int l = 0; l < dc.n_layers; ++l) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(to_slot) * slot_elems,
                    w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(from_slot) * slot_elems,
                    bytes, cudaMemcpyDeviceToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(to_slot) * slot_elems,
                    w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(from_slot) * slot_elems,
                    bytes, cudaMemcpyDeviceToDevice, w.stream));
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    std::vector<std::vector<int32_t>> draft_propose_batch(const std::vector<int>& slots) {
        if (draft_tp2_enabled) return draft_propose_batch_tp2(slots);
        std::vector<std::vector<int32_t>> out(slots.size());
        bdf_last_q.clear();
        bdf_last_q.resize(slots.size());
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int S = static_cast<int>(slots.size());
        const int M = draft_block_m;
        if (S <= 0 || M < 2 || !dc.enabled || !(model.selector_on_host && host_selector.ready())) return out;
        const int K = std::min(M - 1, std::max(1, draft_offer_k));
        const int T = S * M;
        const int Tsel = S * K;
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int qdim = dc.n_head * dc.head_dim;
        const int kvdim = dc.n_kv * dc.head_dim;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        const size_t slot_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                  static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
        const size_t stage_slot_elems = static_cast<size_t>(kDraftStageRows) *
                                        static_cast<size_t>(kvdim);
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        std::vector<int32_t> anchors(static_cast<size_t>(S));
        for (int s = 0; s < S; ++s) anchors[static_cast<size_t>(s)] = batch_slots_state[static_cast<size_t>(slots[static_cast<size_t>(s)])].last_token;
        wait_h_emb();
        model.dequant_embeddings_to_f32(anchors.data(), S, h_emb.get(), false);
        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
            w.df_x, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float),
            h_emb.get(), static_cast<size_t>(H) * sizeof(float),
            static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(S),
            cudaMemcpyHostToDevice, w.stream));
        for (int s = 0; s < S; ++s) {
            const int sl = slots[static_cast<size_t>(s)];
            const int pos = batch_slots_state[static_cast<size_t>(sl)].pos;
            h_df_slot_pos.get()[sl] = pos;
            h_df_slot_len.get()[sl] = pos + M;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_slot_pos, h_df_slot_pos.get(),
                                           static_cast<size_t>(parallel_slots) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_slot_len, h_df_slot_len.get(),
                                           static_cast<size_t>(parallel_slots) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
        for (int s = 0; s < S; ++s) {
            kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
                w.df_x + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                w.df_mask_emb, M, H);
        }
        static const bool base_dbg = [](){ const char* e = std::getenv("GLIMMER_DRAFT_TP2_DEBUG"); return e && std::atoi(e) != 0; }();
        static bool base_dbg_done = false;
        const bool base_dbg_now = base_dbg && !base_dbg_done;
        PinnedBuf<float> base_ha;
        if (base_dbg_now) base_ha.alloc(static_cast<size_t>(T) * static_cast<size_t>(H));
        auto base_dbg_cmp = [&](const char* tag, const float* p, size_t n) {
            if (!base_dbg_now) return;
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpy(base_ha.get(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
            double sum = 0.0; float ma = 0.0f;
            for (size_t i = 0; i < n; ++i) { sum += base_ha.get()[i]; ma = std::max(ma, fabsf(base_ha.get()[i])); }
            std::fprintf(stderr, "[base-dbg] %-14s ma=%.6g sum=%.9g\n", tag, ma, sum);
        };
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm,
                                T, H, dc.rms_eps, w.stream);
        base_dbg_cmp("init_df_x", w.df_x, static_cast<size_t>(T) * static_cast<size_t>(H));
        base_dbg_cmp("init_df_norm", w.df_norm, static_cast<size_t>(T) * static_cast<size_t>(H));

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[static_cast<size_t>(l)];
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, T, false);
            const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.packed && !dl.wk.packed && !dl.wv.packed &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, T) && !will_use_fp4_tc(w, dl.wk, T) &&
                                   !will_use_fp4_tc(w, dl.wv, T);
            for (int s = 0; s < S; ++s) {
                kernels::launch_dflash_conv_q8_1(
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.df_delta + static_cast<size_t>(s) * static_cast<size_t>(M) * 1664u,
                    dl.attn_conv_base.d_ptr,
                    qkv_quant ? nullptr : (w.df_prep + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H)),
                    qkv_quant ? (reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) +
                                 static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H >> 5)) : nullptr,
                    M, H, 0, w.stream);
            }
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            bool qkv_done = false;
            if (allow_tc16(w) && T >= 4 && T <= 64 &&
                dl.wq.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wk.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wv.sm86_tiled_kind == tiled86::kQ4K) {
                qkv_done = tiled86::launch_q4k_tiled_multi_tc(
                    dl.wq.d_ptr, w.q, dl.wq.n_out,
                    dl.wk.d_ptr, w.k, dl.wk.n_out,
                    dl.wv.d_ptr, w.v, dl.wv.n_out,
                    nullptr, nullptr, 0,
                    w.q8_1, dl.wq.n_in, T, w.stream);
            } else if (allow_tc16(w) && T >= 4 && T <= 32 &&
                dl.wq.sm86_tiled_kind == tiled86::kNone && dl.wk.sm86_tiled_kind == tiled86::kNone &&
                dl.wv.sm86_tiled_kind == tiled86::kNone &&
                dl.wq.qtype == 12 && dl.wk.qtype == 12 && dl.wv.qtype == 12) {
                const bool multi_ok = (w.sm_major == 8 && w.sm_minor == 6 &&
                    tc16::launch_tc16_q4k_multi_3stage(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, T, w.stream)) ||
                    tc16::launch_tc16_q4k_multi(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, T, w.stream);
                qkv_done = multi_ok;
            }
            if (!qkv_done) {
                project(w, dl.wq, w.df_prep, w.q, T, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, T, true);
                project(w, dl.wv, w.df_prep, w.v, T, true);
            }
            for (int s = 0; s < S; ++s) {
                const int sl = slots[static_cast<size_t>(s)];
                kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv),
                                                  static_cast<unsigned>(M)),
                                             static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                    w.q + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim),
                    w.k + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(kvdim),
                    w.v + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(kvdim),
                    dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems,
                    w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems,
                    w.df_slot_pos + sl, max_ctx, dc.n_head, dc.n_kv, dc.head_dim,
                    dc.rms_eps, dc.rope_base, true, dcap, false);
            }
            for (int s = 0; s < S; ++s) {
                const int sl = slots[static_cast<size_t>(s)];
                const float* qs = w.q + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim);
                float* os = w.attn_out + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(qdim);
                __half* ck = w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems;
                __half* cv = w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(sl) * slot_elems;
                if (use_kv_split && w.kv_part_o != nullptr &&
                    dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                    static const int df_splits_override = []() { const char* e = std::getenv("GLIMMER_DF_SPLITS"); return e ? std::atoi(e) : 0; }();
                        const int df_tc_splits = (df_splits_override > 0) ? df_splits_override
                            : ((w.sm_count >= 120) ? 16 : std::max(1, std::min(64, (w.sm_count * 2) / std::max(1, dc.n_kv))));
                    const __half* stage_k = nullptr;
                    const __half* stage_v = nullptr;
                    int stage_n = 0;
                    if (draft_archive_enabled && l < static_cast<int>(w.df_stage_k.size())) {
                        stage_n = batch_slots_state[static_cast<size_t>(sl)].staged_count;
                        if (stage_n > 0) {
                            stage_k = w.df_stage_k[static_cast<size_t>(l)] +
                                      static_cast<size_t>(sl) * stage_slot_elems;
                            stage_v = w.df_stage_v[static_cast<size_t>(l)] +
                                      static_cast<size_t>(sl) * stage_slot_elems;
                        }
                    }
                    if (fatc::available(w.sm_major, w.sm_minor) &&
                        fatc::launch_dflash_gqa4_splitk_tc(
                            qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim,
                            dsw, dcap, attn_scale, df_tc_splits, w.sm_major, w.stream, 0, w.df_d_min_pos,
                            stage_k, stage_v, stage_n)) {
                        kernels::launch_gqa_split_reduce(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, os,
                            M, dc.n_head, dc.head_dim, df_tc_splits, df_tc_splits, w.stream);
                    } else {
                        constexpr int kDfSplits = 8;
                        const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                        if (use_fast_exp2) {
                            kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                                qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale,
                                kDfSplits, 0, w.df_d_min_pos);
                        } else {
                            kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                                qs, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.df_slot_len + sl, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale,
                                kDfSplits, 0, w.df_d_min_pos);
                        }
                        kernels::launch_gqa_split_reduce(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, os,
                            M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                    }
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)),
                                                     256, 0, w.stream>>>(
                        qs, ck, cv, os, w.df_slot_len + sl, dc.n_head, dc.n_kv, dc.head_dim,
                        dsw, dcap, false, attn_scale, w.df_d_min_pos);
                }
            }
            project(w, dl.wo, w.attn_out, w.branch, T, false);
            for (int s = 0; s < S; ++s) {
                kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    w.df_x + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.branch + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.df_delta + static_cast<size_t>(s) * static_cast<size_t>(M) * 1664u,
                    dl.attn_conv_base.d_ptr, dl.ffn_norm.d_ptr,
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    nullptr, M, H, 1, dc.rms_eps, w.stream, 0);
            }
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, T, false);
            const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.packed && !dl.wffn_up.packed &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, T) && !will_use_fp4_tc(w, dl.wffn_up, T);
            for (int s = 0; s < S; ++s) {
                kernels::launch_dflash_conv_q8_1(
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.df_delta + static_cast<size_t>(s) * static_cast<size_t>(M) * 1664u,
                    dl.ffn_conv_base.d_ptr,
                    gu_quant ? nullptr : (w.df_prep + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H)),
                    gu_quant ? (reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) +
                                static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H >> 5)) : nullptr,
                    M, H, 0, w.stream);
            }
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  will_use_q8_1_proj(w, dl.wffn_down, T, false) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, T);
            if (allow_tc16(w) && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wffn_up.sm86_tiled_kind == tiled86::kQ4K &&
                dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                (I & 255) == 0 && T >= 4 && T <= 64 &&
                tiled86::launch_q4k_tiled_ffn_gu_tc(
                    dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                    dl.wffn_gate.n_in, I, T, w.stream)) {
                bool d_ok = false;
                if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ4K) {
                    d_ok = tiled86::launch_q4k_tiled_tc(
                        dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, T, w.stream);
                } else if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ6K) {
                    d_ok = tiled86::launch_q6k_tiled_tc(
                        dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, T, w.stream);
                } else {
                    d_ok = glimmer_tc16_dispatch(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1,
                                                 w.branch, I, H, T, tc16_bm_mode, w.stream) ||
                           glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1,
                                             w.branch, I, H, T, w.stream);
                }
                if (!d_ok) throw std::runtime_error("batch dflash tiled ffn_down failed");
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (gu_quant && dn_quant && allow_tc16(w) && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.qtype == 12 && dl.wffn_up.qtype == 12 && dl.wffn_down.qtype == 12 &&
                (I & 31) == 0 && T >= 4 && T <= 64) {
                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, T, true);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, T, true);
                kernels::launch_swiglu_quant_q8_1(
                    w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T * I, false, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, dl.wffn_down, w.ffn_act, w.branch, T, true);
            } else {
                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, T, gu_quant);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, T, true);
                if (dn_quant) {
                    kernels::launch_swiglu_quant_q8_1(
                        w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        T * I, false, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_swiglu_inplace<<<(((T * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, T * I);
                }
                project(w, dl.wffn_down, w.ffn_act, w.branch, T, dn_quant);
            }
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[static_cast<size_t>(l + 1)].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const int out_rows = M - norm_start;
            for (int s = 0; s < S; ++s) {
                kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    w.df_x + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.branch + static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(H),
                    w.df_delta + static_cast<size_t>(s) * static_cast<size_t>(M) * 1664u,
                    dl.ffn_conv_base.d_ptr, next_nw,
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(out_rows) * static_cast<size_t>(H),
                    nullptr, M, H, 1, dc.rms_eps, w.stream, norm_start);
            }
            if (base_dbg_now) {
                char btag[32];
                std::snprintf(btag, sizeof(btag), "L%d_df_x", l);
                base_dbg_cmp(btag, w.df_x, static_cast<size_t>(T) * static_cast<size_t>(H));
                std::snprintf(btag, sizeof(btag), "L%d_branch", l);
                base_dbg_cmp(btag, w.branch, static_cast<size_t>(T) * static_cast<size_t>(H));
                std::snprintf(btag, sizeof(btag), "L%d_dfnorm", l);
                base_dbg_cmp(btag, w.df_norm, static_cast<size_t>(S) * static_cast<size_t>(out_rows) * static_cast<size_t>(H));
            }
        }
        const float* sel_src = w.df_norm;
        if (M - 1 != K) {
            for (int s = 0; s < S; ++s) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.df_prep + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(H),
                    w.df_norm + static_cast<size_t>(s) * static_cast<size_t>(M - 1) * static_cast<size_t>(H),
                    static_cast<size_t>(K) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyDeviceToDevice, w.stream));
            }
            sel_src = w.df_prep;
        }
        static const bool no_draft_split = [](){ const char* e=std::getenv("GLIMMER_NO_DRAFT_SPLIT"); return e && std::atoi(e)!=0; }();
        const bool df_split = !no_draft_split && output_head_split_ready && !use_bitplane_head &&
            model.output_weight_lo.d_ptr != nullptr && model.output_weight_hi.d_ptr != nullptr &&
            model.output_weight_draft.d_ptr == model.output_weight.d_ptr &&
            ws[1].logits != nullptr && ws[1].split_cands != nullptr &&
            ws[1].topk_part != nullptr && ws[1].topk_part_cnt != nullptr &&
            ws[1].q8_1 != nullptr && h_df_cands_hi.get() != nullptr &&
            h_df_cand_cnt_hi.get() != nullptr && h_q8_stage.get() != nullptr &&
            ((H & 31) == 0);
        bool df_split_used = false;
        if (df_split) {
            const int v0 = model.output_weight_lo.n_out;
            const int v1 = cfg.vocab_size - v0;
            const size_t q8_bytes = static_cast<size_t>(Tsel) * static_cast<size_t>(H >> 5) * 36u;
            glimmer_quantize_q8_1(sel_src, w.q8_1, H, Tsel, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_q8_stage.get(), w.q8_1, q8_bytes,
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_split_head.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_split_head.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].q8_1, h_q8_stage.get(), q8_bytes,
                                               cudaMemcpyHostToDevice, ws[1].stream));
            ws[1].q8_1_valid = true;
            ws[1].x_f16_fmt = ActBufFormat::Invalid;
            project(ws[1], model.output_weight_hi, ws[1].x_norm, ws[1].logits, Tsel, true, false);
            kernels::launch_logits_epilogue_topk16(
                ws[1].logits, ws[1].topk_part, ws[1].topk_part_cnt,
                ws[1].split_cands, ws[1].split_cand_cnt,
                Tsel, v1, dc.logit_scale, dc.logit_softcap, ws[1].stream, ws[1].topk_thresh);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands_hi.get(), ws[1].split_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt_hi.get(), ws[1].split_cand_cnt,
                static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            project(w, model.output_weight_lo, sel_src, w.logits, Tsel, true, false);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                Tsel, v0, dc.logit_scale, dc.logit_softcap, w.stream, w.topk_thresh);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            df_split_used = true;
        } else if (!(use_bitplane_head && model.draft_device == tail_device() &&
                     bp_head.draft_topk16_fast(const_cast<float*>(sel_src), nullptr, Tsel,
                                               dc.logit_scale, dc.logit_softcap,
                                               w.df_cands, w.df_cand_cnt, w.stream))) {
            project(w, model.output_weight_draft, sel_src, w.logits, Tsel, false);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                Tsel, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream, w.topk_thresh);
        }
        project(w, model.df_sel_hidden, sel_src, w.df_gate, Tsel, false);
        if (!df_split_used) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands,
                static_cast<size_t>(Tsel) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(Tsel) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_df_gate.get(), w.df_gate,
            static_cast<size_t>(Tsel) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        if (df_split_used) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            cpu_merge_df_cands(
                h_df_cands.get(), h_df_cand_cnt.get(),
                h_df_cands_hi.get(), h_df_cand_cnt_hi.get(),
                Tsel, model.output_weight_lo.n_out, h_df_cands.get(), h_df_cand_cnt.get());
        }
        std::vector<float> cand_q(static_cast<size_t>(K) * 16u);
        std::vector<int32_t> ids(static_cast<size_t>(M));
        for (int s = 0; s < S; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(slots[static_cast<size_t>(s)])];
            const bool do_reject_sample = use_sample_reject && st.opts.temperature > 0.0f &&
                                          !st.opts.penalties_active();
            if (do_reject_sample) {
                bdf_last_q[static_cast<size_t>(s)].resize(static_cast<size_t>(K));
                host_selector.sample_chain(
                    h_df_cands.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * 16u,
                    h_df_gate.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(dc.selector_rank),
                    ids.data(), bdf_last_q[static_cast<size_t>(s)].data(),
                    anchors[static_cast<size_t>(s)],
                    h_df_cand_cnt.get() + static_cast<size_t>(s) * static_cast<size_t>(K),
                    K, st.opts.temperature, st.ze_seed, static_cast<uint64_t>(st.pos),
                    draft_q_temp_scale, draft_dot_scale, draft_q_topk);
            } else {
                host_selector.select_chain(
                    h_df_cands.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * 16u,
                    h_df_gate.get() + static_cast<size_t>(s) * static_cast<size_t>(K) * static_cast<size_t>(dc.selector_rank),
                    ids.data(), cand_q.data(), anchors[static_cast<size_t>(s)],
                    h_df_cand_cnt.get() + static_cast<size_t>(s) * static_cast<size_t>(K), K);
            }
            out[static_cast<size_t>(s)].assign(ids.begin(), ids.begin() + K + 1);
        }
        if (base_dbg_now) {
            base_dbg_done = true;
            std::fprintf(stderr, "[base-dbg] anchor0=%d chain0:", anchors.empty() ? -1 : anchors[0]);
            for (int i = 0; i < static_cast<int>(out[0].size()); ++i) std::fprintf(stderr, " %d", out[0][i]);
            std::fprintf(stderr, "\n");
        }
        return out;
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        const auto& dc = model.df_cfg;
        const int M = draft_block_m;
        const int H = dc.n_embd;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        if (gpu_anchor_emb) {
            h_df_anchor.get()[0] = anchor_id;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                               static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
            if (gpu_sel_in_graph) {
                h_df_anchor.get()[0] = anchor_id;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, gpu_anchor_emb, gpu_sel_in_graph);
        };

        cudaGraph_t* raw_draft_out = (gpu_anchor_emb && gpu_sel_in_graph) ? &graph_draft_raw : nullptr;
        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }

        if (model.selector_on_host && host_selector.ready()) {
            // Host-RAM rank-256 chain selector (~17 KiB D2H, ~1 KiB H2D, saves ~197.3 MiB VRAM!).
            const bool host_sel_ready = model.selector_on_host && host_selector.ready();
            const int R = host_sel_ready ? std::min(M - 1, draft_offer_k) : (M - 1);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, static_cast<size_t>(R) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(R) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, static_cast<size_t>(R) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));

            host_selector.select_chain(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get(), R);

            const int td = tail_device();
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_ids, h_df_ids_sel.get(), static_cast<size_t>(M) * sizeof(int32_t),
                cudaMemcpyHostToDevice, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_cand_q, h_df_cand_q_sel.get(), static_cast<size_t>(R) * 16u * sizeof(float),
                cudaMemcpyHostToDevice, tw.stream));
            if (model.num_gpus == 2 && model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    tw.df_cands, h_df_cands.get(), static_cast<size_t>(R) * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + M);
        }

        // GPU-resident selector already executed inside draft_propose_body / graph_draft!

        if (model.num_gpus == 2 && model.draft_device != tail_device()) {
            const int td = tail_device();
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, 15u * 16u * sizeof(float),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64) Helpers ----

    void sync_all_devices() {
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, local_n_kv(), model.cfg.head_dim);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            for (const auto& c : copies) {
                const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
                const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                    auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                    if (!pk || !pv) continue;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + dst_off, pk + src_off, page_bytes,
                                                       cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + dst_off, pv + src_off, page_bytes,
                                                       cudaMemcpyDeviceToDevice, w.stream));
                }
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        const size_t n_elems = static_cast<size_t>(hi - lo + 1);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            if (!w.d_page_tables) continue;
            int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, src, n_elems * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void ensure_paged_kv_mapped(int64_t needed_pages) {
        if (!paged_kv_vmm || needed_pages <= paged_kv_mapped_pages) return;
        if (needed_pages > total_phys_pages) needed_pages = total_phys_pages;
        const auto& cfg = model.cfg;
        const size_t row_bytes = kv_row_bytes_for_mode(global_kv_mode, local_n_kv(), cfg.head_dim);
        const int64_t target_pages = std::min<int64_t>(total_phys_pages, needed_pages + 768);
        const size_t need_bytes = static_cast<size_t>(target_pages) * 64ull * row_bytes;

        size_t grow[2] = {0, 0};
        bool any = false;
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                auto& k = w.vmm_k[static_cast<size_t>(l)];
                auto& v = w.vmm_v[static_cast<size_t>(l)];
                if (!k.base || !v.base) continue;
                if (need_bytes > k.mapped_bytes) grow[d] += (need_bytes - k.mapped_bytes);
                if (need_bytes > v.mapped_bytes) grow[d] += (need_bytes - v.mapped_bytes);
            }
            if (grow[d] > 0) any = true;
        }
        if (!any) {
            int64_t min_cap = total_phys_pages;
            for (int d = 0; d < model.num_gpus; ++d) {
                auto& w = ws[d];
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                    if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                    const auto& k = w.vmm_k[static_cast<size_t>(l)];
                    const auto& v = w.vmm_v[static_cast<size_t>(l)];
                    if (!k.base || !v.base) continue;
                    const size_t cb = std::min(k.mapped_bytes, v.mapped_bytes);
                    min_cap = std::min<int64_t>(min_cap, static_cast<int64_t>(cb / (64ull * row_bytes)));
                }
            }
            paged_kv_mapped_pages = min_cap;
            return;
        }

        // Quiesce both GPUs before changing VMM page tables or freeing shadow weights.
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        }
        invalidate_target_cuda_graphs();

        for (int d = 0; d < model.num_gpus; ++d) {
            if (grow[d] == 0) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t safety = 384ull << 20;
                const size_t want = grow[d] + safety;
                if (free_b < want) {
                    if (free_b < safety && (safety - free_b) > 0) evict_repacked_for_bytes(d, safety - free_b);
                    free_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < want) {
                        evict_repacked_for_bytes(d, want - free_b);
                    }
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        bool grew_dev[2] = {false, false};
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                auto& k = w.vmm_k[static_cast<size_t>(l)];
                auto& v = w.vmm_v[static_cast<size_t>(l)];
                if (!k.base || !v.base) continue;
                const size_t old_total = k.mapped_bytes + v.mapped_bytes;
                bool ok = k.ensure_mapped(need_bytes) && v.ensure_mapped(need_bytes);
                if (!ok && !repacked_entries.empty()) {
                    evict_repacked_for_bytes(d, std::max<size_t>(512ull << 20, grow[d] * 2u));
                    ok = k.ensure_mapped(need_bytes) && v.ensure_mapped(need_bytes);
                }
                if (!ok) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    throw std::runtime_error("CUDA VMM lazy paged KV grow failed on device " + std::to_string(d) +
                                             " layer " + std::to_string(l) + " need " + std::to_string(need_bytes) + " bytes");
                }
                const size_t now_total = k.mapped_bytes + v.mapped_bytes;
                if (now_total > old_total) {
                    w.alloc_bytes += (now_total - old_total);
                    grew_dev[d] = true;
                }
            }
            if (grew_dev[d]) {
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        int64_t min_cap = total_phys_pages;
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue;
                if (!tp_active && model.layers[static_cast<size_t>(l)].device != d) continue;
                const auto& k = w.vmm_k[static_cast<size_t>(l)];
                const auto& v = w.vmm_v[static_cast<size_t>(l)];
                if (!k.base || !v.base) continue;
                const size_t cb = std::min(k.mapped_bytes, v.mapped_bytes);
                min_cap = std::min<int64_t>(min_cap, static_cast<int64_t>(cb / (64ull * row_bytes)));
            }
        }
        paged_kv_mapped_pages = min_cap;
    }

    void summarize_bounds_slot(int slot, int tokens_committed) {
        if (!sparse_ready || slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        int complete = tokens_committed / 64;
        if (complete > max_pages_per_slot) complete = max_pages_per_slot;
        if (complete <= st.bounds_done_pages) return;
        const int first = st.bounds_done_pages;
        const int npages = complete - first;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            auto& w = ws[d];
            const int* pt = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
            for (int g = 0; g < n_global_layers; ++g) {
                if (!w.paged_global_k[static_cast<size_t>(g)]) continue;
                uint32_t* lb = w.sparse_page_bounds +
                    static_cast<size_t>(g) * static_cast<size_t>(total_phys_pages) * 128u;
                fatc::launch_sparse_summarize_q4_1(
                    w.paged_global_k[static_cast<size_t>(g)], pt, first, npages,
                    local_n_kv(), lb, w.stream);
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        st.bounds_done_pages = complete;
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        if (paged_kv_vmm) {
            const int64_t est = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (est > 0) {
                const int64_t bound = (kv_pool.total_pages - kv_pool.free_pages()) + est;
                ensure_paged_kv_mapped(bound);
            }
        }
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            // Reclaim deferred releases after GPU sync, then evict idle Radix cache pages.
            sync_all_devices();
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) kv_pool.evict_idle_cached(need, 0);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            if (!prep.ok && slot != 0 && !batch_slots_state.empty() &&
                !batch_slots_state[0].active && kv_pool.active_pages[0] > 0) {
                // Reclaim idle cached solo slot-0 pages so batch admission never OOMs (#11186).
                release_solo_paged_slot0();
                invalidate_cache();
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok) {
                err = prep.err;
                return false;
            }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, local_n_kv(), cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const int win = std::max(0, target_sw_win);
        const int start = (win > 0) ? std::max(0, n_tokens - win) : 0;
        const int count = n_tokens - start;
        if (count <= 0) return;
        const int ring_start = start % batch_swa_cap;
        const int seg1 = std::min(count, batch_swa_cap - ring_start);
        const int seg2 = count - seg1;
        const size_t bytes1 = static_cast<size_t>(seg1) * swa_rb;
        const size_t bytes2 = static_cast<size_t>(seg2) * swa_rb;
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            const size_t from_off = static_cast<size_t>(from_slot) * slot_stride_bytes;
            const size_t to_off = static_cast<size_t>(to_slot) * slot_stride_bytes;
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (cfg.sw_pattern[l] == 0) continue;
                auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
                auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
                if (!pk || !pv) continue;
                const size_t off1 = static_cast<size_t>(ring_start) * swa_rb;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + to_off + off1, pk + from_off + off1, bytes1, cudaMemcpyDeviceToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + to_off + off1, pv + from_off + off1, bytes1, cudaMemcpyDeviceToDevice, w.stream));
                if (seg2 > 0) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + to_off, pk + from_off, bytes2, cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + to_off, pv + from_off, bytes2, cudaMemcpyDeviceToDevice, w.stream));
                }
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void draft_allreduce_branch_f32(int T) {
        if (!tp_active || T <= 0) return;
        static const bool use_fp32 = []() {
            const char* e = std::getenv("GLIMMER_DRAFT_AR_FP16");
            return !(e && std::atoi(e) != 0);
        }();
        if (!use_fp32) { tp_allreduce_paged_rows(T, true); return; }
        const int H = model.cfg.n_embd;
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
        if (!tp_ar_gpu || (n & 3u) != 0u || n > ar_max_elems / 2u) {
            tp_allreduce_paged_rows(T, true);
            return;
        }
        const int call_idx = tp_ar_call_idx++;
        const int slot = call_idx & 1;
        const unsigned int gen = static_cast<unsigned int>((call_idx >> 1) + 1);
        const int n4 = static_cast<int>(n >> 2);
        int nb = (n4 + 255) / 256;
        if (nb > 8) nb = 8;
        if (nb < 1) nb = 1;
        for (int d = 0; d < 2; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            auto& wd = ws[d];
            float* my_host = reinterpret_cast<float*>(d_ar_buf[slot][d]);
            const float* peer_host = reinterpret_cast<const float*>(d_ar_peer[slot][d]);
            unsigned int* my_flags = d_ar_flags[d] + (slot * 2 + d) * kTpArMaxBlocks;
            const unsigned int* peer_flags = d_ar_flags[d] + (slot * 2 + (1 - d)) * kTpArMaxBlocks;
            k_tp_ar_gpu_f32<<<nb, 256, 0, wd.stream>>>(
                wd.branch, wd.branch, my_host, peer_host, my_flags, peer_flags, gen, static_cast<int>(n));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void tp_allreduce_pipe_half(int T, int row_len, int dst_col, int half_idx) {
        const int H = model.cfg.n_embd;
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(row_len);
        const int n8 = static_cast<int>(n >> 3);
        int nb = (n8 + 255) / 256;
        if (nb > 8) nb = 8;
        if (nb < 1) nb = 1;
        const int call_idx = tp_ar_call_idx++;
        const int slot = call_idx & 1;
        const unsigned int gen = static_cast<unsigned int>((call_idx >> 1) + 1);
        for (int d = 0; d < 2; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            auto& wd = ws[d];
            __half* my_host = d_ar_buf[slot][d];
            const __half* peer_host = d_ar_peer[slot][d];
            uint32_t* my_flags = d_ar_flags[d] + (slot * 2 + d) * kTpArMaxBlocks;
            const uint32_t* peer_flags = d_ar_flags[d] + (slot * 2 + (1 - d)) * kTpArMaxBlocks;
            k_tp_ar_gpu_f16_range<<<nb, 256, 0, wd.ar_stream>>>(
                wd.pipe_tmp[half_idx], wd.branch, wd.tp_ar_half, my_host, peer_host,
                my_flags, peer_flags, gen, T, row_len, H, dst_col);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void draft_allreduce_pipe_half(int T, int row_len, int dst_col, int half_idx) {
        const int H = model.cfg.n_embd;
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(row_len);
        const int n4 = static_cast<int>(n >> 2);
        int nb = (n4 + 255) / 256;
        if (nb > 8) nb = 8;
        if (nb < 1) nb = 1;
        const int call_idx = tp_ar_call_idx++;
        const int slot = call_idx & 1;
        const unsigned int gen = static_cast<unsigned int>((call_idx >> 1) + 1);
        for (int d = 0; d < 2; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            auto& wd = ws[d];
            float* my_host = reinterpret_cast<float*>(d_ar_buf[slot][d]);
            const float* peer_host = reinterpret_cast<const float*>(d_ar_peer[slot][d]);
            unsigned int* my_flags = d_ar_flags[d] + (slot * 2 + d) * kTpArMaxBlocks;
            const unsigned int* peer_flags = d_ar_flags[d] + (slot * 2 + (1 - d)) * kTpArMaxBlocks;
            k_tp_ar_gpu_f32_range<<<nb, 256, 0, wd.ar_stream>>>(
                wd.pipe_tmp[half_idx], wd.branch, my_host, peer_host, my_flags, peer_flags,
                gen, T, row_len, H, dst_col);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    void tp_allreduce_paged_rows(int T, bool gpu_ar = false) {
        if (!tp_active || T <= 0) return;
        const int H = model.cfg.n_embd;
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
        if (gpu_ar && tp_ar_gpu && ws[0].tp_ar_half && ws[1].tp_ar_half &&
            (n & 7u) == 0u && n <= ar_max_elems) {
            const int call_idx = tp_ar_call_idx++;
            const int slot = call_idx & 1;
            const unsigned int gen = static_cast<unsigned int>((call_idx >> 1) + 1);
            const int n8 = static_cast<int>(n >> 3);
            int nb = (n8 + 255) / 256;
            if (nb > 8) nb = 8;
            if (nb < 1) nb = 1;
            for (int d = 0; d < 2; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                auto& wd = ws[d];
                __half* my_host = d_ar_buf[slot][d];
                const __half* peer_host = d_ar_peer[slot][d];
                uint32_t* my_flags = d_ar_flags[d] + (slot * 2 + d) * kTpArMaxBlocks;
                const uint32_t* peer_flags = d_ar_flags[d] + (slot * 2 + (1 - d)) * kTpArMaxBlocks;
                k_tp_ar_gpu_f16<<<nb, 256, 0, wd.stream>>>(
                    wd.branch, wd.branch, wd.tp_ar_half, my_host, peer_host,
                    my_flags, peer_flags, gen, static_cast<int>(n));
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            return;
        }
        if (tp_ar_fp16 && h_tp_ar_h[0] && h_tp_ar_h[1] && ws[0].tp_ar_half && ws[1].tp_ar_half && (n & 1u) == 0u) {
            const size_t hbytes = n * sizeof(__half);
            const int n2 = static_cast<int>(n >> 1);
            const int threads = 256;
            const int blocks = (n2 + threads - 1) / threads;
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            k_tp_ar_f32_to_half<<<blocks, threads, 0, ws[0].stream>>>(ws[0].branch, ws[0].tp_ar_half, n2);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar_h[0].get(), ws[0].tp_ar_half, hbytes,
                                               cudaMemcpyDeviceToHost, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            k_tp_ar_f32_to_half<<<blocks, threads, 0, ws[1].stream>>>(ws[1].branch, ws[1].tp_ar_half, n2);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar_h[1].get(), ws[1].tp_ar_half, hbytes,
                                               cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
            tp_ar_sum_half_cpu(reinterpret_cast<uint16_t*>(h_tp_ar_h[0].get()),
                               reinterpret_cast<const uint16_t*>(h_tp_ar_h[1].get()), n);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].tp_ar_half, h_tp_ar_h[0].get(), hbytes,
                                               cudaMemcpyHostToDevice, ws[0].stream));
            k_tp_ar_half_to_f32<<<blocks, threads, 0, ws[0].stream>>>(ws[0].tp_ar_half, ws[0].branch, n2);
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].tp_ar_half, h_tp_ar_h[0].get(), hbytes,
                                               cudaMemcpyHostToDevice, ws[1].stream));
            k_tp_ar_half_to_f32<<<blocks, threads, 0, ws[1].stream>>>(ws[1].tp_ar_half, ws[1].branch, n2);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            return;
        }
        const size_t bytes = n * sizeof(float);
        float* p0 = h_tp_ar[0].get();
        const float* p1 = h_tp_ar[1].get();
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(p0, ws[0].branch, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[1].get(), ws[1].branch, bytes, cudaMemcpyDeviceToHost, ws[1].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
        for (size_t i = 0; i < n; ++i) p0[i] += p1[i];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].branch, p0, bytes, cudaMemcpyHostToDevice, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].branch, p0, bytes, cudaMemcpyHostToDevice, ws[1].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    // 2-GPU Tensor-Parallel paged forward body (both ranks hold half of every layer; paged KV is per-rank).
    void forward_paged_body_tp2(int B, const int32_t* d_sids0, const int32_t* d_spos0,
                                LogitMode logit_mode, bool capture_taps, bool is_batched_decode) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int ff_l = local_n_ff();
        const int kv_dim_l = n_kv_l * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);
        const bool use_prefill = (d_sids0 == ws[0].d_prefill_slot_ids);
        const bool gpu_ar_decode = is_batched_decode && tp_ar_gpu &&
                                   ws[0].tp_ar_half != nullptr && ws[1].tp_ar_half != nullptr;
        static const bool no_ar_pipe = []() {
            const char* e = std::getenv("GLIMMER_NO_AR_PIPE");
            return e != nullptr && std::atoi(e) != 0;
        }();
        static const bool no_pipe_wo = []() {
            const char* e = std::getenv("GLIMMER_NO_AR_PIPE_WO");
            return e != nullptr && std::atoi(e) != 0;
        }();
        static const bool no_pipe_dn = []() {
            const char* e = std::getenv("GLIMMER_NO_AR_PIPE_DN");
            return e != nullptr && std::atoi(e) != 0;
        }();
        static const bool no_aux_kv = []() {
            const char* e = std::getenv("GLIMMER_NO_AUX_KV");
            return e != nullptr && std::atoi(e) != 0;
        }();
        const int pipe_cols = H / 2;
        const bool pipe_global = gpu_ar_decode && !no_ar_pipe && B >= 4 && B <= 16 &&
                                 ws[0].ar_stream != nullptr && ws[1].ar_stream != nullptr &&
                                 ws[0].pipe_tmp[0] != nullptr && ws[1].pipe_tmp[0] != nullptr &&
                                 (H % 128) == 0 && (pipe_cols % 16) == 0 &&
                                 ar_max_elems >= static_cast<size_t>(B) * static_cast<size_t>(pipe_cols);
        auto schedule_pipe_ar = [&](int n0, int n1) {
            for (int d = 0; d < 2; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[d].ar_stream, ws[d].ev_pipe_h0.get(), 0));
            }
            tp_allreduce_pipe_half(B, n0, 0, 0);
            for (int d = 0; d < 2; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[d].ar_stream, ws[d].ev_pipe_h1.get(), 0));
            }
            tp_allreduce_pipe_half(B, n1, n0, 1);
            for (int d = 0; d < 2; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ws[d].ev_pipe_done.get(), ws[d].ar_stream));
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        };
        if (gpu_ar_decode) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            std::memset(h_ar_flags, 0, 2u * 2u * static_cast<size_t>(kTpArMaxBlocks) * sizeof(uint32_t));
            tp_ar_call_idx = 0;
        }
        auto sids_dev = [&](int d) -> const int32_t* {
            return use_prefill ? ws[d].d_prefill_slot_ids : ws[d].d_slot_ids;
        };
        auto spos_dev = [&](int d) -> const int32_t* {
            return use_prefill ? ws[d].d_prefill_slot_pos : ws[d].d_slot_pos;
        };

        // Initial layer-0 attention RMSNorm on both ranks.
        for (int r = 0; r < 2; ++r) {
            const auto& lw0 = (r == 0) ? model.layers[0] : model.tp_peer_layers[0];
            auto& w = ws[r];
            GLIMMER_CUDA_CHECK(cudaSetDevice(r));
            if (will_use_q8_1_proj(w, lw0.wq, B, is_batched_decode)) {
                kernels::launch_rmsnorm_q8_1(
                    w.res, lw0.attn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_rmsnorm(
                    w.res, lw0.attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[static_cast<size_t>(tap_idx)];

            if (last_layer && !compute_logits && !is_tap_layer) {
                for (int r = 0; r < 2; ++r) {
                    const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                    auto& w = ws[r];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                    const bool reuse_in_q8 = w.q8_1_valid;
                    const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                    const float* kv_buf = w.k;
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim_l + 255) / 256), static_cast<unsigned>(B)),
                                               256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim_l);
                        kv_buf = w.attn_out;
                    }
                    void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
                    void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
                    kernels::launch_qk_norm_rope_kv_stacked_paged(
                        lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        ck, cv, sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot, 64,
                        B, n_head_l, n_kv_l, cfg.head_dim,
                        cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                }
                break;
            }

            // Phase 1: parallel attention partial (heads sharded across ranks) + local Wo partial.
            auto wo_range_ready = [&](DeviceWorkspace& w, const GpuMatrix& m, int T) -> bool {
                if (!allow_tc16(w) || !will_use_q8_1_proj(w, m, T, is_batched_decode)) return false;
                if (m.packed || m.nvfp4_prepacked || is_float_qtype(m.qtype) || m.nvfp4_scale != 1.0f) return false;
                if ((m.n_in & 255) != 0 || m.n_out != H) return false;
                if (r4_tiled_ptr(m) != nullptr) return m.repack_mode >= 0 && m.repack_mode <= r4::R4_IQ1_16;
                return m.sm86_tiled_kind == tiled86::kIQ4XS && m.d_ptr != nullptr;
            };
            const bool pipe1_ok = pipe_global && !no_pipe_wo &&
                                  wo_range_ready(ws[0], model.layers[l].wo, B) &&
                                  wo_range_ready(ws[1], model.tp_peer_layers[l].wo, B);
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                bool reuse_in_q8 = w.q8_1_valid;
                const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                const float* kv_buf = w.k;
                bool attn_pair_done = false;
                const bool wq_q8_path = will_use_q8_1_proj(w, lw.wq, B, is_batched_decode);
                int pr_proj = (r == 0 && is_batched_decode) ? g_phase_prof.begin(0, w.stream) : -1;
                auto kv_aux_supported = [&](const GpuMatrix& m) -> bool {
                    if (m.packed || m.nvfp4_prepacked || is_float_qtype(m.qtype) || m.nvfp4_scale != 1.0f) return false;
                    if (!m.d_ptr || !allow_tc16(w) || !will_use_q8_1_proj(w, m, B, is_batched_decode)) return false;
                    if (B < 4 || B > 16 || (m.n_in & 255) != 0 || (m.n_out & 15) != 0 || m.n_in <= 0 || m.n_out <= 0) return false;
                    if (r4_tiled_ptr(m) != nullptr) return m.repack_mode >= r4::R4_IQ3S_32 && m.repack_mode <= r4::R4_IQ1_16;
                    if (tiled86::is_inplace_tiled(m.sm86_tiled_kind)) return true;
                    if (m.qtype == 13 && m.n_out <= 512) return true;
                    return false;
                };
                auto kv_aux_launch = [&](const GpuMatrix& m, float* out) -> bool {
                    const int K = m.n_in, N = m.n_out;
                    if (const void* rp = r4_tiled_ptr(m); rp != nullptr) {
                        return tiled86::launch_r4_tiled_tc(m.repack_mode, rp, w.q8_1, out,
                                                           w.kv_part_o, w.kv_part_o_floats, K, N, B, w.ar_stream);
                    }
                    if (tiled86::is_inplace_tiled(m.sm86_tiled_kind)) {
                        return tiled86::launch_tiled_tc(m.sm86_tiled_kind, m.d_ptr, w.q8_1, out,
                                                        w.kv_part_o, w.kv_part_o_floats, K, N, B, w.ar_stream);
                    }
                    if (m.qtype == 13 && N <= 512) {
                        return tc16::launch_tc16_q5k_splitk(m.d_ptr, w.q8_1, out, w.kv_part_o, w.kv_part_o_floats,
                                                            K, N, B, w.sm_count, w.ar_stream);
                    }
                    return false;
                };
                bool kv_aux_done = false;
                if (!kv_stacked && !no_aux_kv && wq_q8_path && w.ar_stream != nullptr &&
                    w.ev_aux_in && w.ev_aux_out && w.kv_part_o != nullptr &&
                    kv_aux_supported(lw.wk) && kv_aux_supported(lw.wv)) {
                    if (!reuse_in_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        reuse_in_q8 = true;
                    }
                    GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_aux_in.get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.ar_stream, w.ev_aux_in.get(), 0));
                    if (!kv_aux_launch(lw.wk, w.k) || !kv_aux_launch(lw.wv, w.v)) {
                        throw std::runtime_error("TP2 aux kv projection launch failed on layer " + std::to_string(l));
                    }
                    GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_aux_out.get(), w.ar_stream));
                    kv_aux_done = true;
                }
                const void* rp_wq = r4_tiled_ptr(lw.wq);
                const void* rp_wgate = r4_tiled_ptr(lw.wgate);
                if (rp_wq != nullptr && rp_wgate != nullptr && lw.wq.n_in == lw.wgate.n_in &&
                    !std::getenv("GLIMMER_NO_PAIR") &&
                    wq_q8_path) {
                    if (!reuse_in_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    }
                    if (tiled86::launch_r4_tiled_hetero_pair_tc(
                            lw.wq.repack_mode, rp_wq, w.q, lw.wq.n_out,
                            lw.wgate.repack_mode, rp_wgate, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        attn_pair_done = true;
                    } else {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                        attn_pair_done = true;
                    }
                }
                if (!attn_pair_done) {
                    project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                } else if (kv_aux_done) {
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_aux_out.get(), 0));
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim_l + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim_l);
                    kv_buf = w.attn_out;
                } else {
                    const void* rp_wk = r4_tiled_ptr(lw.wk);
                    const void* rp_wv = r4_tiled_ptr(lw.wv);
                    static const bool no_kvpair = [](){ const char* e = std::getenv("GLIMMER_NO_KVPAIR"); return e && std::atoi(e) != 0; }();
                    bool kv_pair_done = false;
                    if (!no_kvpair && rp_wk != nullptr && rp_wv != nullptr &&
                        lw.wk.n_in == lw.wv.n_in && lw.wk.n_out == kv_dim_l && lw.wv.n_out == kv_dim_l &&
                        will_use_q8_1_proj(w, lw.wk, B, is_batched_decode) &&
                        will_use_q8_1_proj(w, lw.wv, B, is_batched_decode)) {
                        if (!w.q8_1_valid) {
                            glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wk.n_in, B, w.stream);
                            w.q8_1_valid = true;
                            w.x_f16_fmt = ActBufFormat::Invalid;
                        }
                        if (tiled86::launch_r4_tiled_pair_small_tc(
                                lw.wk.repack_mode, rp_wk, w.k, lw.wk.n_out,
                                lw.wv.repack_mode, rp_wv, w.v, lw.wv.n_out,
                                w.q8_1, lw.wk.n_in, B, w.stream)) {
                            kv_pair_done = true;
                        } else {
                            project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                            project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                            kv_pair_done = true;
                        }
                    }
                    if (!kv_pair_done) {
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim_l + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim_l);
                    kv_buf = w.attn_out;
                }
                if (pr_proj >= 0) g_phase_prof.end(pr_proj, w.stream);
                int pr_attn = (r == 0 && is_batched_decode) ? g_phase_prof.begin(1, w.stream) : -1;
                void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
                void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot, 64,
                    B, n_head_l, n_kv_l, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

                bool paged_tc_ok = false;
                static const bool no_flash_prefill =
                    std::getenv("GLIMMER_NO_FLASH_PREFILL") != nullptr &&
                    std::atoi(std::getenv("GLIMMER_NO_FLASH_PREFILL")) != 0;
                const int score_pages_ctx = [&]() {
                    int sp = (paged_ctx_hint >> 6) + 2;
                    if (sp > max_pages_per_slot) sp = max_pages_per_slot;
                    return std::max(1, sp);
                }();
                if (!no_flash_prefill && !is_batched_decode && B > 16 && n_head_l == 16 * n_kv_l &&
                    fatc::available(w.sm_major, w.sm_minor) &&
                    fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
                    const bool sparse_prefill_layer =
                        sparse_ready && !is_local && n_kv_l == 1 &&
                        lfmt == kernels::KvCacheFmt::Q4_1 &&
                        paged_ctx_hint > sparse_min_tokens &&
                        ((paged_ctx_hint >> 6) + 1) > sparse_total_pages &&
                        w.sparse_page_bounds != nullptr;
                    bool prefill_launched = false;
                    if (sparse_prefill_layer) {
                        const uint32_t* bl = w.sparse_page_bounds +
                            static_cast<size_t>(g_idx) * static_cast<size_t>(total_phys_pages) * 128u;
                        fatc::launch_sparse_select_layer(
                            w.q, n_head_l, sids_dev(r), spos_dev(r), B,
                            w.d_page_tables, bl, w.sparse_scores, w.sparse_pages, w.sparse_counts,
                            max_pages_per_slot, score_pages_ctx, sparse_total_pages, sparse_sink_pages,
                            sparse_recent_tokens, sparse_alpha, sparse_normalize,
                            1, w.stream, paged_prefill_slot, B - 1,
                            0, paged_ctx_hint - B, paged_ctx_hint - 1);
                        prefill_launched = fatc::launch_flash_prefill_paged_sparse_gqa16_tc(
                            static_cast<int>(lfmt), w.q, ck, cv, w.attn_out, spos_dev(r),
                            B, n_head_l, n_kv_l, cfg.head_dim, attn_scale, w.sm_major, w.stream,
                            w.d_page_tables, max_pages_per_slot, paged_prefill_slot,
                            w.sparse_pages, w.sparse_counts, max_pages_per_slot);
                    } else {
                        prefill_launched = fatc::launch_flash_prefill_paged_gqa16_tc(
                            static_cast<int>(lfmt), w.q, ck, cv, w.attn_out, spos_dev(r),
                            B, n_head_l, n_kv_l, cfg.head_dim, sw_win, swa_cap, attn_scale,
                            w.sm_major, w.stream, w.d_page_tables, max_pages_per_slot, paged_prefill_slot);
                    }
                    if (prefill_launched) {
                        const int gate_n = B * n_head_l * cfg.head_dim;
                        kernels::k_attn_gate<<<(gate_n + 255) / 256, 256, 0, w.stream>>>(
                            w.attn_out, w.attn_gate, gate_n);
                        paged_tc_ok = true;
                    }
                }
                {
                    const size_t part_ml_cap = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(n_head_l) *
                                               static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                    const bool sparse_layer =
                        !paged_tc_ok && sparse_ready && is_batched_decode && !is_local &&
                        paged_multirow_ok && paged_ctx_hint > sparse_min_tokens &&
                        n_kv_l == 1 && lfmt == kernels::KvCacheFmt::Q4_1 &&
                        w.sparse_page_bounds != nullptr;
                    if (sparse_layer) {
                        const uint32_t* bl = w.sparse_page_bounds +
                            static_cast<size_t>(g_idx) * static_cast<size_t>(total_phys_pages) * 128u;
                        int score_pages = (paged_ctx_hint >> 6) + 2;
                        if (score_pages > max_pages_per_slot) score_pages = max_pages_per_slot;
                        if (score_pages < 1) score_pages = 1;
                        fatc::launch_sparse_select_layer(
                            w.q, n_head_l, sids_dev(r), spos_dev(r), B,
                            w.d_page_tables, bl, w.sparse_scores, w.sparse_pages, w.sparse_counts,
                            max_pages_per_slot, score_pages, sparse_total_pages, sparse_sink_pages,
                            sparse_recent_tokens, sparse_alpha, sparse_normalize,
                            parallel_slots, w.stream);
                        paged_tc_ok = fatc::launch_gqa16_paged_sparse_tc_multirow(
                            static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                            sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot,
                            w.sparse_pages, w.sparse_counts, max_pages_per_slot, sparse_total_pages,
                            B, n_head_l, n_kv_l, cfg.head_dim, attn_scale,
                            w.sm_major, w.sm_count, parallel_slots, paged_n_groups, w.stream);
                    }
                    const bool tc_eligible =
                        (!paged_tc_ok && n_head_l == 16 * n_kv_l && B >= 2 &&
                         w.kv_part_o != nullptr && fatc::available(w.sm_major, w.sm_minor) &&
                         fatc::supports_kv_fmt(static_cast<int>(lfmt)));
                    if (tc_eligible && paged_multirow_ok) {
                        paged_tc_ok = fatc::launch_gqa16_paged_splitk_tc_multirow(
                            static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                            sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot, 64,
                            B, n_head_l, n_kv_l, cfg.head_dim, sw_win, swa_cap, attn_scale,
                            w.sm_major, w.sm_count, parallel_slots, paged_n_groups, paged_ctx_hint, w.stream);
                    }
                    if (tc_eligible && !paged_tc_ok) {
                        paged_tc_ok = fatc::launch_gqa16_paged_splitk_tc(
                            static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                            sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot, 64,
                            B, n_head_l, n_kv_l, cfg.head_dim, sw_win, swa_cap, attn_scale,
                            w.sm_major, w.sm_count, paged_ctx_hint, w.stream);
                    }
                }
                if (!paged_tc_ok) {
                    kernels::launch_gqa_paged_batched_decode(
                        lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                        sids_dev(r), spos_dev(r), w.d_page_tables, max_pages_per_slot, 64,
                        B, n_head_l, n_kv_l, cfg.head_dim,
                        sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);
                }
                if (pr_attn >= 0) g_phase_prof.end(pr_attn, w.stream);
                int pr_wo = (r == 0 && is_batched_decode) ? g_phase_prof.begin(2, w.stream) : -1;
                if (pipe1_ok) {
                    glimmer_quantize_q8_1(w.attn_out, w.q8_1, lw.wo.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    bool ok0 = false, ok1 = false;
                    if (const void* rp = r4_tiled_ptr(lw.wo); rp != nullptr) {
                        ok0 = tiled86::launch_r4_tiled_tc_subrange(
                            lw.wo.repack_mode, rp, w.q8_1, w.pipe_tmp[0], lw.wo.n_in, pipe_cols, 0,
                            w.kv_part_o, w.kv_part_o_floats, B, w.stream);
                        if (ok0) {
                            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h0.get(), w.stream));
                            ok1 = tiled86::launch_r4_tiled_tc_subrange(
                                lw.wo.repack_mode, rp, w.q8_1, w.pipe_tmp[1], lw.wo.n_in, pipe_cols, pipe_cols,
                                w.kv_part_o, w.kv_part_o_floats, B, w.stream);
                            if (ok1) GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h1.get(), w.stream));
                        }
                    } else {
                        ok0 = tiled86::launch_tiled_tc_subrange(
                            lw.wo.sm86_tiled_kind, lw.wo.d_ptr, w.q8_1, w.pipe_tmp[0], lw.wo.n_in, pipe_cols, 0,
                            w.kv_part_o, w.kv_part_o_floats, B, w.stream);
                        if (ok0) {
                            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h0.get(), w.stream));
                            ok1 = tiled86::launch_tiled_tc_subrange(
                                lw.wo.sm86_tiled_kind, lw.wo.d_ptr, w.q8_1, w.pipe_tmp[1], lw.wo.n_in, pipe_cols, pipe_cols,
                                w.kv_part_o, w.kv_part_o_floats, B, w.stream);
                            if (ok1) GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_pipe_h1.get(), w.stream));
                        }
                    }
                    if (!(ok0 && ok1)) {
                        throw std::runtime_error("TP2 pipelined Wo subrange launch failed on layer " + std::to_string(l));
                    }
                } else {
                    project(w, lw.wo, w.attn_out, w.branch, B, false, is_batched_decode);
                }
                if (pr_wo >= 0) g_phase_prof.end(pr_wo, w.stream);
            }
            if (pipe1_ok) schedule_pipe_ar(pipe_cols, pipe_cols);
            else tp_allreduce_paged_rows(B, gpu_ar_decode);

            // Phase 2: residual post-attn norm + local FFN slice partial.
            auto down_pipe_ready = [&](DeviceWorkspace& w, const GlimmerLayerWeights& lw) -> bool {
                if (!pipe_global || no_pipe_dn || !allow_tc16(w) || !flags.fuse_q8_epi) return false;
                if (B < 4 || B > 16 || w.ffn_q8_1 == nullptr || !will_use_q8_1_proj(w, lw.wffn_down, B, is_batched_decode)) return false;
                if (r4_tiled_ptr(lw.wffn_gate) == nullptr || r4_tiled_ptr(lw.wffn_up) == nullptr) return false;
                if (lw.wffn_gate.n_out != ff_l || lw.wffn_up.n_out != ff_l) return false;
                if (is_float_qtype(lw.wffn_down.qtype) || lw.wffn_down.nvfp4_scale != 1.0f) return false;
                if ((ff_l & 255) != 0) return false;
                const void* rp = r4_tiled_ptr(lw.wffn_down);
                if (rp == nullptr || lw.wffn_down.repack_mode < 0) return false;
                if (lw.wffn_down.n_out != H || (lw.wffn_down.n_out & 127) != 0) return false;
                return !w.sm120_w2.supports_decode(lw.wffn_gate.qtype, B, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr);
            };
            const bool pipe2_ok = down_pipe_ready(ws[0], model.layers[l]) &&
                                  down_pipe_ready(ws[1], model.tp_peer_layers[l]);
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                int pr_w1 = (r == 0 && is_batched_decode) ? g_phase_prof.begin(3, w.stream) : -1;
                if (pipe1_ok) {
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_pipe_done.get(), 0));
                }
                if (r == 0) g_phase_prof.end(pr_w1, w.stream);
                int pr_p2 = (r == 0 && is_batched_decode) ? g_phase_prof.begin(4, w.stream) : -1;
                const bool ffn_in_q8 = will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
                if (ffn_in_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                w.pipe_down_req = pipe2_ok;
                w.pipe_down_done = false;
                run_gpu_ffn_slice(w, l, lw, B, ff_l, is_batched_decode);
                w.pipe_down_req = false;
                if (pr_p2 >= 0) g_phase_prof.end(pr_p2, w.stream);
            }
            const bool pipe2_done = pipe2_ok && ws[0].pipe_down_done && ws[1].pipe_down_done;
            const int dn0 = ((H * 3 / 4) / 64) * 64;
            const int dn1 = H - dn0;
            if (pipe2_done) schedule_pipe_ar(dn0, dn1);
            else tp_allreduce_paged_rows(B, gpu_ar_decode);

            // Phase 3: post-FFN residual norm + next attention norm (rank 0 owns output/logits).
            for (int r = 0; r < 2; ++r) {
                if (last_layer && r == 1 && !split_lm_head_step) {
                    if (pipe2_done) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[r].stream, ws[r].ev_pipe_done.get(), 0));
                    }
                    continue;
                }
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                int pr_w2 = (r == 0 && is_batched_decode) ? g_phase_prof.begin(5, w.stream) : -1;
                if (pipe2_done) {
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_pipe_done.get(), 0));
                }
                if (r == 0) g_phase_prof.end(pr_w2, w.stream);
                int pr_n2 = (r == 0 && is_batched_decode) ? g_phase_prof.begin(6, w.stream) : -1;
                const float* next_w = last_layer
                    ? ((r == 0) ? model.output_norm.d_ptr : output_norm_peer)
                    : ((r == 0) ? model.layers[l + 1].attn_norm.d_ptr : model.tp_peer_layers[l + 1].attn_norm.d_ptr);
                const bool emit_next_q8 = last_layer
                    ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                    : will_use_q8_1_proj(w, (r == 0) ? model.layers[l + 1].wq : model.tp_peer_layers[l + 1].wq,
                                         B, is_batched_decode);
                if (emit_next_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (pr_n2 >= 0) g_phase_prof.end(pr_n2, w.stream);
            }

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                auto& r0 = ws[0];
                if (model.draft_device == 0) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        r0.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                        cudaMemcpyDeviceToDevice, r0.stream));
                    if (draft_tp2_enabled) {
                        auto& r1 = ws[1];
                        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                            r1.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                            5ULL * static_cast<size_t>(H) * sizeof(float),
                            r1.res, static_cast<size_t>(H) * sizeof(float),
                            static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                            cudaMemcpyDeviceToDevice, r1.stream));
                        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    }
                } else {
                    const size_t t_bytes = static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), r0.res, t_bytes,
                                                       cudaMemcpyDeviceToHost, r0.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[0].get(), r0.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[0].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                        cudaMemcpyHostToDevice, tw.stream));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            int pr_lg = is_batched_decode ? g_phase_prof.begin(7, ws[0].stream) : -1;
            emit_target_logits(ws[0], B, logit_mode, is_batched_decode);
            g_phase_prof.end(pr_lg, ws[0].stream);
        }
        if (is_batched_decode) g_phase_prof.flush();
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    }

    // Core paged forward body used for BOTH paged prefill (T tokens of 1 slot) and batched decode (B slots).
    void forward_paged_body(int B, const int32_t* d_sids, const int32_t* d_spos,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode) {
        if (tp_active) {
            forward_paged_body_tp2(B, d_sids, d_spos, logit_mode, capture_taps, is_batched_decode);
            return;
        }
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (w.sm120_w2.has(sm120w2::kPdlGlue) && (B == 4 || B == 8) &&
            w.sm120_w2.rmsnorm_q8(w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                                  B, H, cfg.rms_eps, w.stream, pdl::is_enabled())) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else if (will_use_q8_1_proj(w, model.layers[0].wq, B, is_batched_decode)) {
            kernels::launch_rmsnorm_q8_1(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        } else {
            kernels::launch_rmsnorm(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                    project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                break;
            }

            // Q, K+V, Gate projections.
            const bool reuse_in_q8 = w.q8_1_valid;
            const float* kv_buf = w.k;
            if (allow_tc16(w) && B >= 4 && B <= 64 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tiled86::launch_q4k_tiled_multi_tc(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                } else {
                    if (!tiled86::launch_q4k_tiled_multi_tc(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (B >= 1 && B <= 3 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tiled86::launch_q4k_tiled_multi_gemv(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                } else {
                    if (!tiled86::launch_q4k_tiled_multi_gemv(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (allow_tc16(w) && B >= 4 && B <= 32 &&
                lw.wq.sm86_tiled_kind == tiled86::kNone && lw.wgate.sm86_tiled_kind == tiled86::kNone &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kNone && lw.wkv.qtype == 12) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kNone && lw.wv.sm86_tiled_kind == tiled86::kNone && lw.wk.qtype == 12 && lw.wv.qtype == 12)) &&
                lw.wq.qtype == 12 && lw.wgate.qtype == 12) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tc16::launch_tc16_q4k_multi(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                } else {
                    if (!tc16::launch_tc16_q4k_multi(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (kv_stacked && B >= 1 && B <= 3 &&
                !d_ptr_is_tiled(lw.wq) && !d_ptr_is_tiled(lw.wkv) && !d_ptr_is_tiled(lw.wgate) &&
                !lw.wq.packed && !lw.wkv.packed && !lw.wgate.packed &&
                !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, B, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
            } else {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                       256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }

            // QK-norm + RoPE + paged/per-slot-ring KV write.
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

            // Paged/SWA batched GQA attention WITH fused attn_gate sigmoid multiplication!
            bool paged_tc_ok = false;
            if (ada_attn::available(w.sm_major, w.sm_minor)) {
                paged_tc_ok = ada_attn::launch_ada_attn_batched_decode_sm89(
                    static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sw_win, swa_cap, attn_scale, w.sm_major, w.sm_minor, w.stream);
            } else {
                const size_t part_ml_cap = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.n_head) *
                                           static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                const bool tc_eligible =
                    (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128 && B >= 2 &&
                     w.kv_part_o != nullptr && fatc::available(w.sm_major, w.sm_minor) &&
                     fatc::supports_kv_fmt(static_cast<int>(lfmt)));
                if (tc_eligible && paged_multirow_ok) {
                    paged_tc_ok = fatc::launch_gqa16_paged_splitk_tc_multirow(
                        static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                        d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                        B, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale,
                        w.sm_major, w.sm_count, parallel_slots, paged_n_groups, paged_ctx_hint, w.stream);
                }
                if (tc_eligible && !paged_tc_ok) {
                    paged_tc_ok = fatc::launch_gqa16_paged_splitk_tc(
                        static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                        d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                        B, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale,
                        w.sm_major, w.sm_count, paged_ctx_hint, w.stream);
                }
            }
            if (!paged_tc_ok) {
                kernels::launch_gqa_paged_batched_decode(
                    lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);
            }

            // Output projection + post-attn residual norm (1e-8f) + FFN pre-norm (1e-5f) + fused Q8_1!
            project(w, lw.wo, w.attn_out, w.branch, B, false, is_batched_decode);
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
            const bool ffn_is_w2 = !lw.host_ffn.active() && r4_tiled_ptr(lw.wffn_gate) == nullptr &&
                w.sm120_w2.supports_decode(lw.wffn_gate.qtype, B, lw.wffn_gate.n_out, lw.wffn_gate.n_in, lw.wffn_gate.d_ptr);
            if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (B == 4 || B == 8) &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                            B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }

            // FFN + post-FFN residual norm (1e-8f) + fused Q8_1!
            const float* next_w = last_layer ? model.output_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr;
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                           : will_use_q8_1_proj(w, model.layers[l + 1].wq, B, is_batched_decode);
            run_ffn_and_post_norm(w, l, lw, B, next_w, is_batched_decode, emit_next_q8);

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    w.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    w.res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                    cudaMemcpyDeviceToDevice, w.stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            emit_target_logits(w, B, logit_mode, is_batched_decode);
        }
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        const int H = model.cfg.n_embd;
        wait_h_emb();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        const int n_dev = tp_active ? 2 : 1;
        for (int d = 0; d < n_dev; ++d) {
            auto& wd = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.d_prefill_slot_ids, h_prefill_slot_ids.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, wd.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.d_prefill_slot_pos, h_prefill_slot_pos.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, wd.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, wd.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(wd.ev_emb_h2d.get(), wd.stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb_busy = true;
        h_emb_busy_dev = tp_active ? -1 : 0;

        paged_ctx_hint = pos0 + T;
        paged_multirow_ok = false;
        paged_prefill_slot = slot;
        forward_paged_body(T, ws[0].d_prefill_slot_ids, ws[0].d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        summarize_bounds_slot(slot, pos0 + T);
        return true;
    }

    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        const int H = model.cfg.n_embd;
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        const int n_dev = tp_active ? 2 : 1;
        for (int d = 0; d < n_dev; ++d) {
            auto& wd = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.d_prefill_slot_ids, h_prefill_slot_ids.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, wd.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.d_prefill_slot_pos, h_prefill_slot_pos.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, wd.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                wd.res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, wd.stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        paged_ctx_hint = pos0 + T;
        paged_multirow_ok = false;
        paged_prefill_slot = slot;
        forward_paged_body(T, ws[0].d_prefill_slot_ids, ws[0].d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        summarize_bounds_slot(slot, pos0 + T);
        return true;
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        kv_pool.release_from(0, 0, batch_fence);
        sync_all_devices();
        kv_pool.complete_release(batch_fence);
        if (!batch_slots_state.empty()) {
            batch_slots_state[0].all_tokens.clear();
            batch_slots_state[0].pos = 0;
            batch_slots_state[0].swa_oldest = 0;
            batch_slots_state[0].bounds_done_pages = 0;
            batch_slots_state[0].active = false;
        }
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    // ---- Batching Public API Implementations ----

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) {
            if (s.active) ++n;
        }
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.pen_hist.clear();
        st.suffix.reset();
        st.draft_ready = false;
        st.draft_valid_lo = 0;
        st.bounds_done_pages = 0;
        if (paged_batch_active) {
            if (slot == 0) invalidate_cache();
            // Defer physical page release until post-sync fence so in-flight GPU ops never race.
            kv_pool.release_from(slot, 0, batch_fence);
            sync_all_devices();
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
            st.swa_oldest = 0;
            st.pos = 0;
            st.generated = 0;
        } else {
            invalidate_cache();
            st.all_tokens.clear();
            st.pos = 0;
            st.generated = 0;
        }
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err,
                          const std::function<void(int done, int total)>& on_prefill_chunk = nullptr) {
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) {
            out_err = "slot out of range";
            return false;
        }
        if (prompt_ids.empty() || max_tokens < 1) {
            out_err = "empty prompt or invalid max_tokens";
            return false;
        }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) {
            out_err = "prompt exceeds max_context";
            return false;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) {
                out_err = "prompt token id out of vocab range";
                return false;
            }
        }
        if (opts.penalties_active()) {
            validate_penalties(opts);
        }

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);
        st.draft_ready = false;
        st.draft_valid_lo = 0;
        st.bounds_done_pages = 0;
        if (use_batch_dflash) {
            st.draft_archive.reset();
            st.staged_hash = 0;
            st.staged_count = 0;
            st.staged_anchor = -1;
            st.stage_attempted = false;
        }
        if (slot == 0) invalidate_cache();

        // Solo C1 fallback when paged_batch_active == false (parallel_slots == 1).
        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            ensure_kv_mapped(std::min(max_ctx, n_prompt + max_tokens));

            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
            for (int off = 0; off < n_prompt; off += kMaxChunk) {
                const int chunk = std::min(kMaxChunk, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                             : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
            }
            st.opts = opts;
            st.rng.seed(opts.seed ? opts.seed : 42ULL);
            st.ze_seed = opts.seed ? opts.seed : 42ULL;
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());

            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
            }
            if (pen_on) st.pen_hist.push_back(tok);

            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        // Paged multi-request C2..C64 admission with CoW prefix sharing + intact-SWA verification!
        if (kv_pool.pending_release_pages > 0) {
            sync_all_devices();
            kv_pool.complete_release(batch_fence);
        }

        int reused = 0;
        int best_src_slot = -1;
        // With batch DFlash, the persistent draft cache must contain target taps for the tail of the
        // new prompt's sliding window.  A reused prefix longer than Lcopy needs those entries copied
        // from the source slot; otherwise we cap reuse at Lcopy and recompute taps for the rest.
        const int64_t bdf_Lcopy = use_batch_dflash
            ? std::max<int64_t>(0, static_cast<int64_t>(n_prompt) + draft_block_m - draft_sw_win)
            : 0;
        // Search active/retained slots for longest prefix with BOTH valid global pages and intact SWA ring.
        const int max_share_lim = n_prompt - 1; // Always run at least the final prompt token to emit exact logits.
        for (int s = 0; s < parallel_slots; ++s) {
            if (s == slot) continue;
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim <= reused) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= reused) continue;
            // Destination only needs the last sliding-window tokens before m from the source SWA ring.
            {
                const int64_t swa_start = std::max<int64_t>(0, static_cast<int64_t>(m) - target_sw_win);
                if (cand.swa_oldest > swa_start) continue;
                if (static_cast<int64_t>(cand.pos) - 1 >= swa_start + static_cast<int64_t>(batch_swa_cap)) continue;
            }
            if (use_batch_dflash && m > bdf_Lcopy) {
                const bool can_copy = cand.draft_ready && cand.draft_valid_lo <= bdf_Lcopy &&
                                      static_cast<int64_t>(m) <= static_cast<int64_t>(cand.pos);
                if (!can_copy) m = static_cast<int>(std::min<int64_t>(m, bdf_Lcopy));
                if (m <= reused) continue;
            }
            // Verify source slot has mapped global pages for the matched prefix.
            const int64_t need_pages = (m + 63) / 64;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < need_pages) continue;
            reused = m;
            best_src_slot = s;
        }

        int64_t draft_lo_after = n_prompt;
        if (reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                if (best_src_slot != slot) {
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                    if (use_batch_dflash && reused > bdf_Lcopy) {
                        copy_slot_draft_cache(best_src_slot, slot);
                        draft_lo_after = batch_slots_state[static_cast<size_t>(best_src_slot)].draft_valid_lo;
                    }
                    if (draft_archive_enabled) {
                        const auto& src_ar = batch_slots_state[static_cast<size_t>(best_src_slot)].draft_archive;
                        if (src_ar) {
                            if (src_ar->any_at_or_after(reused)) {
                                st.draft_archive = std::make_shared<DraftArchive>(*src_ar);
                                st.draft_archive->erase_from(reused);
                            } else {
                                st.draft_archive = src_ar;
                            }
                        }
                    }
                }
                out_reused_tokens = reused;
            } else {
                reused = 0;
            }
        }
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            sync_all_devices();
            kv_pool.complete_release(batch_fence);
        }

        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
        // Split [reused .. n_prompt-2] (prefill chunks) and [n_prompt-1] (T=1) so Slot 0 and
        // prefix-reusing Slots 1..N evaluate the final prompt token through the exact same T=1 path.
        // E7: When live slots are actively decoding, bound chunk size to <= 256 tokens and invoke
        // on_prefill_chunk between chunks so active streams emit tokens every ~25-30 ms!
        const int64_t tap_start_pos = use_batch_dflash
            ? std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - draft_sw_win)
            : 0;
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        for (int off = reused; off < prefix_end; ) {
            const bool interleave_now = (on_prefill_chunk && batch_active_count_impl() > 0);
            const int step_cap = interleave_now ? std::min(batch_prefill_chunk, 256) : batch_prefill_chunk;
            const int chunk = std::min(step_cap, prefix_end - off);
            const bool in_draft_window = use_batch_dflash &&
                (static_cast<int64_t>(off) + chunk > tap_start_pos);
            const bool capture_taps = use_batch_dflash &&
                (in_draft_window || draft_archive_enabled);
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, capture_taps, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                sync_all_devices();
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                st.draft_ready = false;
                st.draft_valid_lo = 0;
                return false;
            }
            if (in_draft_window) {
                ingest_draft_taps_slot(slot, 0, chunk, off);
                draft_lo_after = std::min<int64_t>(draft_lo_after, off);
            }
            if (draft_archive_enabled) {
                ingest_draft_archive_samples_slot(slot, 0, chunk, off);
            }
            off += chunk;
            if (interleave_now && off < prefix_end) {
                on_prefill_chunk(off, n_prompt);
            }
        }
        {
            const LogitMode lm = greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw;
            const bool capture_last_taps = use_batch_dflash;
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1, lm, capture_last_taps, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                sync_all_devices();
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                st.draft_ready = false;
                st.draft_valid_lo = 0;
                return false;
            }
            if (capture_last_taps) {
                ingest_draft_taps_slot(slot, 0, 1, n_prompt - 1);
                draft_lo_after = std::min<int64_t>(draft_lo_after, static_cast<int64_t>(n_prompt - 1));
            }
            if (draft_archive_enabled) {
                ingest_draft_archive_samples_slot(slot, 0, 1, n_prompt - 1);
            }
        }
        if (use_batch_dflash) {
            int64_t lo = draft_lo_after;
            if (draft_kv_ring_cap > 0) {
                lo = std::max<int64_t>(lo, static_cast<int64_t>(n_prompt) - draft_kv_ring_cap);
            }
            st.draft_valid_lo = lo;
            st.draft_ready = true;
        }

        st.opts = opts;
        st.rng.seed(opts.seed ? opts.seed : 42ULL);
        st.ze_seed = opts.seed ? opts.seed : 42ULL;
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) {
            tok = read_argmax_one();
        } else {
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        // Publish immutable full prompt pages into Radix prefix cache.
        if (n_prompt >= 64) {
            kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);
        }

        st.all_tokens = prompt_ids;
        {
            const int64_t copied_oldest = (reused > 0 && target_sw_win > 0)
                ? std::max<int64_t>(0, static_cast<int64_t>(reused) - target_sw_win) : 0;
            st.swa_oldest = std::max(copied_oldest,
                                     std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap));
        }
        out_first_token = tok;
        out_prompt_ms = (now_sec() - t0) * 1000.0;

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        if (!out_done) {
            st.active = true;
            st.pos = n_prompt;
            st.generated = 1;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
            if (use_suffix) {
                st.suffix = std::make_unique<SuffixDrafter>();
                st.suffix->set_max_tokens(prompt_ids.size() + static_cast<size_t>(std::max(1, max_tokens)) + 64u);
                st.suffix->reset(prompt_ids, tok);
            }
        } else {
            st.active = false;
            st.suffix.reset();
            st.draft_ready = false;
            st.draft_valid_lo = 0;
            kv_pool.release_from(slot, 0, batch_fence);
            sync_all_devices();
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
        }
        return true;
    }

    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        // Solo C1 fallback when !paged_batch_active.
        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos,
                           greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        // Paged multi-request batched decode (B in 1..64) with optional per-slot suffix speculation.
        auto& w = ws[0];
        const bool gpu_emb = can_gpu_embed() && !tp_active;
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();

        bool all_greedy_no_pen = true;
        bool all_sampled = true;
        bool any_pen = false;
        for (int s : active) {
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) all_greedy_no_pen = false;
            if (st.opts.temperature <= 0.0f) all_sampled = false;
            if (st.opts.penalties_active()) any_pen = true;
        }
        const bool spec_mode_ok = !any_pen && (all_greedy_no_pen || (use_ze_spec && all_sampled));

        struct RowPlan {
            int slot = 0;
            int row_off = 0;
            int n_rows = 1;
            std::vector<int32_t> toks;
            SuffixPeekResult sp;
            bool from_suffix = false;
            bool from_dflash = false;
            std::vector<DraftQ16> q_steps;
        };
        const bool bdf_spec = use_batch_dflash && spec_mode_ok;
        std::vector<int> bdf_slots;
        if (bdf_spec) {
            for (int s : active) {
                const auto& st = batch_slots_state[static_cast<size_t>(s)];
                const int remaining = st.max_tokens - st.generated;
                if (remaining >= 2 && st.pos + 2 <= max_ctx) bdf_slots.push_back(s);
            }
        }
        static const bool bdf_prof = []() {
            const char* e = std::getenv("GLIMMER_BATCH_PROFILE");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (bdf_prof && !bdf_slots.empty()) ++bdf_prof_steps;
        const bool suffix_ok_mode = all_greedy_no_pen || use_sample_reject;
        std::vector<std::vector<int32_t>> chain_by_slot(static_cast<size_t>(parallel_slots));
        std::vector<std::vector<DraftQ16>> q_by_slot(static_cast<size_t>(parallel_slots));
        std::vector<SuffixPeekResult> sp_by_slot(static_cast<size_t>(parallel_slots));
        std::vector<uint8_t> suf_by_slot(static_cast<size_t>(parallel_slots), 0);
        static const int suffix_batch_max_rows = []() {
            const char* e = std::getenv("GLIMMER_SUFFIX_MAX_ROWS");
            int v = e ? std::atoi(e) : 16;
            return std::max(2, std::min(16, v));
        }();
        static const int suffix_batch_min_match = []() {
            const char* e = std::getenv("GLIMMER_SUFFIX_MIN_MATCH");
            int v = e ? std::atoi(e) : 4;
            return std::max(2, std::min(64, v));
        }();
        if (bdf_spec && use_suffix && suffix_ok_mode && suffix_batch_max_rows >= 2) {
            for (int s : bdf_slots) {
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (!st.suffix || st.suffix->miss_cooldown() > 0) continue;
                if (!(all_greedy_no_pen || st.opts.temperature > 0.0f)) continue;
                const int remaining = st.max_tokens - st.generated;
                if (remaining < 2 || st.pos + 2 > max_ctx) continue;
                const SuffixPeekResult sp = st.suffix->peek_result(st.last_token, suffix_batch_max_rows);
                const bool high_conf = sp.has_draft() &&
                    (sp.from_cursor || sp.matched_ctx_len >= suffix_batch_min_match ||
                     (sp.from_gen && sp.draft_len >= 7));
                if (!high_conf) continue;
                int slen = std::min<int>(sp.draft_len, std::min(suffix_batch_max_rows - 1, remaining - 1));
                slen = std::min(slen, std::max(0, max_ctx - st.pos - 1));
                if (slen < 1) continue;
                auto& ch = chain_by_slot[static_cast<size_t>(s)];
                ch.reserve(static_cast<size_t>(slen + 1));
                ch.push_back(st.last_token);
                for (int i = 0; i < slen; ++i) ch.push_back(sp.draft_tokens[static_cast<size_t>(i)]);
                sp_by_slot[static_cast<size_t>(s)] = sp;
                suf_by_slot[static_cast<size_t>(s)] = 1;
            }
        }
        std::vector<int> draft_slots;
        draft_slots.reserve(bdf_slots.size());
        for (int s : bdf_slots) {
            if (!suf_by_slot[static_cast<size_t>(s)]) draft_slots.push_back(s);
        }
        if (!draft_slots.empty()) {
            const double td0 = bdf_prof ? now_sec() : 0.0;
            std::vector<std::vector<int32_t>> dchains = draft_propose_batch(draft_slots);
            if (bdf_prof) {
                bdf_prof_draft_s += now_sec() - td0;
            }
            for (size_t i = 0; i < draft_slots.size(); ++i) {
                const int sl = draft_slots[i];
                chain_by_slot[static_cast<size_t>(sl)] = std::move(dchains[i]);
                if (i < bdf_last_q.size()) q_by_slot[static_cast<size_t>(sl)] = bdf_last_q[i];
            }
        } else if (!bdf_slots.empty()) {
            if (bdf_prof) ++bdf_prof_draft_skips;
        }
        std::vector<int> alloc_rows(static_cast<size_t>(parallel_slots), 1);
        if (bdf_spec) {
            auto avail_extra = [&](int s) -> int {
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                auto& chain = chain_by_slot[static_cast<size_t>(s)];
                if (chain.size() < 2 || chain[0] != st.last_token) return 0;
                const int remaining = st.max_tokens - st.generated;
                const int pos_room = std::max(0, max_ctx - st.pos);
                int avail = static_cast<int>(chain.size()) - 1;
                avail = std::min(avail, std::max(0, std::min(remaining, pos_room) - 1));
                if (suf_by_slot[static_cast<size_t>(s)]) avail = std::min(avail, suffix_batch_max_rows - 1);
                else avail = std::min(avail, 3);
                return std::max(0, avail);
            };
            for (int s : active) {
                alloc_rows[static_cast<size_t>(s)] = 1 + avail_extra(s);
            }
        }
        std::vector<RowPlan> plans;
        plans.reserve(active.size());
        for (int s : active) {
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            RowPlan p;
            p.slot = s;
            p.toks.push_back(st.last_token);
            if (bdf_spec) {
                auto& chain = chain_by_slot[static_cast<size_t>(s)];
                if (chain.size() >= 2 && chain[0] == st.last_token) {
                    const int remaining = st.max_tokens - st.generated;
                    int allowed = alloc_rows[static_cast<size_t>(s)];
                    allowed = std::min(allowed, static_cast<int>(chain.size()));
                    allowed = std::min(allowed, std::max(1, remaining));
                    allowed = std::min(allowed, std::max(1, max_ctx - st.pos));
                    if (allowed > 1) {
                        p.toks.assign(chain.begin(), chain.begin() + allowed);
                        p.n_rows = allowed;
                        p.from_dflash = true;
                        if (suf_by_slot[static_cast<size_t>(s)]) {
                            p.from_suffix = true;
                            p.sp = sp_by_slot[static_cast<size_t>(s)];
                            p.q_steps.clear();
                            p.q_steps.resize(static_cast<size_t>(allowed - 1));
                            for (int j = 0; j < allowed - 1; ++j) {
                                DraftQ16 dq{};
                                for (int c = 0; c < 16; ++c) { dq.ids[c] = -1; dq.probs[c] = 0.0f; }
                                dq.ids[0] = p.toks[static_cast<size_t>(j + 1)];
                                dq.probs[0] = 1.0f;
                                p.q_steps[static_cast<size_t>(j)] = dq;
                            }
                            if (bdf_prof) ++bdf_prof_suffix_slots;
                        } else {
                            auto& qs = q_by_slot[static_cast<size_t>(s)];
                            const int qn = std::min<int>(allowed - 1, static_cast<int>(qs.size()));
                            p.q_steps.assign(qs.begin(), qs.begin() + qn);
                        }
                    }
                }
            }
            plans.push_back(std::move(p));
        }
        // Optional suffix speculation: rows per window stay inside one bucket (<=8 for 3-4 slots).
        if (use_suffix && !use_batch_dflash && spec_mode_ok && max_logit_rows >= 8) {
            const int row_cap = (parallel_slots <= 2) ? 4 : 8;
            int budget = row_cap - static_cast<int>(plans.size());
            for (int pass = 0; pass < 2 && budget > 0; ++pass) {
                for (auto& p : plans) {
                    if (budget <= 0) break;
                    auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                    if (!st.suffix) continue;
                    const int remaining = st.max_tokens - st.generated;
                    if (remaining <= p.n_rows) continue;
                    if (st.pos + p.n_rows + 1 > max_ctx) continue;
                    if (p.sp.draft_tokens.empty()) {
                        p.sp = st.suffix->peek_result(st.last_token, 4);
                    }
                    if (!p.sp.has_draft()) continue;
                    const bool high_conf = p.sp.from_cursor || p.sp.matched_ctx_len >= 4 ||
                                           (p.sp.from_gen && p.sp.draft_len >= 7);
                    if (!high_conf) continue;
                    const int have_drafts = p.n_rows - 1;
                    const int want_max = std::min(2, p.sp.draft_len);
                    if (have_drafts >= want_max) continue;
                    p.toks.push_back(p.sp.draft_tokens[static_cast<size_t>(have_drafts)]);
                    p.n_rows += 1;
                    p.from_suffix = true;
                    --budget;
                }
            }
        }

        // Prepare pages for every planned row (fall back to 1 row per slot when the pool is tight).
        std::vector<RowPlan> live;
        live.reserve(plans.size());
        for (auto& p : plans) {
            auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
            std::string perr;
            bool ok = prepare_slot_pages(p.slot, st.pos, p.n_rows, perr);
            if (!ok && p.n_rows > 1) {
                p.toks.resize(1);
                p.n_rows = 1;
                p.from_suffix = false;
                p.from_dflash = false;
                p.sp = SuffixPeekResult{};
                ok = prepare_slot_pages(p.slot, st.pos, 1, perr);
            }
            if (!ok) {
                BatchSlotStep step;
                step.slot = p.slot;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(p.slot);
                continue;
            }
            live.push_back(std::move(p));
        }
        int B_run = 0;
        for (auto& p : live) {
            p.row_off = B_run;
            auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
            for (int j = 0; j < p.n_rows; ++j) {
                const int idx = B_run++;
                h_slot_ids.get()[idx] = p.slot;
                h_slot_pos.get()[idx] = st.pos + j;
                const int32_t tok = p.toks[static_cast<size_t>(j)];
                if (gpu_emb) {
                    h_tok_ids.get()[idx] = tok;
                } else {
                    model.dequant_embeddings_to_f32(&tok, 1,
                                                    h_emb.get() + static_cast<size_t>(idx) * static_cast<size_t>(H));
                }
            }
        }
        if (B_run == 0) return !out_steps.empty();
        {
            int max_end = 0;
            int max_rows_slot = 0;
            for (const auto& p : live) {
                const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                max_end = std::max(max_end, st.pos + p.n_rows);
                max_rows_slot = std::max(max_rows_slot, p.n_rows);
            }
            paged_ctx_hint = max_end;
            static const bool no_multirow = std::getenv("GLIMMER_NO_MULTIROW") != nullptr &&
                                             std::atoi(std::getenv("GLIMMER_NO_MULTIROW")) != 0;
            paged_multirow_ok = (parallel_slots <= 8 && B_run >= 2 && max_rows_slot <= 16 && !no_multirow);
            paged_n_groups = std::min(4, std::max(1, (max_rows_slot + 3) / 4));
        }
        if (sparse_ready) {
            for (const auto& p : live) {
                const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                summarize_bounds_slot(p.slot, st.pos);
            }
        }

        const int B_exec = batch_bucket(B_run);
        const int exec_bidx = batch_bucket_idx(B_exec);
        for (int i = B_run; i < B_exec; ++i) {
            h_slot_ids.get()[i] = -1;
            h_slot_pos.get()[i] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[i] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(i) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }

        {
            const int n_dev = tp_active ? 2 : 1;
            for (int d = 0; d < n_dev; ++d) {
                auto& wd = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    wd.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, wd.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    wd.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, wd.stream));
                if (gpu_emb) {
                    if (d == 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            wd.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, wd.stream));
                        GLIMMER_CUDA_CHECK(cudaEventRecord(wd.ev_tok_h2d.get(), wd.stream));
                    }
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        wd.res, h_emb.get(), static_cast<size_t>(B_exec) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyHostToDevice, wd.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(wd.ev_emb_h2d.get(), wd.stream));
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (gpu_emb) {
                h_tok_busy = true;
            } else {
                h_emb_busy = true;
                h_emb_busy_dev = tp_active ? -1 : 0;
            }
        }

        // 2. Execute body (CUDA graphs only on single-GPU non-speculative windows).
        bool use_spec_round = false;
        for (const auto& p : live) {
            if ((p.from_suffix || p.from_dflash) && p.n_rows > 1) use_spec_round = true;
        }
        const bool ze_batch = !all_greedy_no_pen && use_ze_spec && all_sampled && !any_pen;
        bool reject_batch = use_sample_reject && ze_batch;
        if (reject_batch) {
            for (const auto& p : live) {
                if (p.n_rows > 1 &&
                    (!p.from_dflash || static_cast<int>(p.q_steps.size()) < p.n_rows - 1)) {
                    reject_batch = false;
                    break;
                }
            }
        }
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        const bool capture_taps = use_batch_dflash;
        const bool fast_topk = reject_batch && !all_greedy_no_pen &&
            kernels::fast_target_topk64_ok(B_run, cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap) &&
            w.topk_cand != nullptr;
        static const bool no_target_split = [](){ const char* e=std::getenv("GLIMMER_NO_TARGET_SPLIT"); return e && std::atoi(e)!=0; }();
        split_lm_head_step = !no_target_split && fast_topk && output_head_split_ready &&
            ws[1].logits != nullptr && ws[1].topk_out != nullptr && ws[1].q8_1 != nullptr &&
            model.output_weight_lo.d_ptr != nullptr && model.output_weight_hi.d_ptr != nullptr &&
            model.output_weight_lo.n_out + model.output_weight_hi.n_out == cfg.vocab_size &&
            model.output_weight_lo.n_out == model.output_weight_hi.n_out &&
            output_norm_peer != nullptr && h_topk_half[0].get() != nullptr && h_topk_half[1].get() != nullptr;
        const bool split_head_step = split_lm_head_step;
        defer_lm_softcap = fast_topk;
        const double bdf_t_target0 = bdf_prof ? now_sec() : 0.0;
        int fwd_rows = B_exec;
        auto run_body = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(w, w.d_tok_ids, w.res, fwd_rows, /*rms_norm=*/true);
            }
            forward_paged_body(fwd_rows, w.d_slot_ids, w.d_slot_pos, lm, capture_taps, /*is_batched_decode=*/true);
        };
        if (!tp_active && !use_spec_round && !use_batch_dflash && !prof_ops_active && !has_cpu_ffn && exec_bidx >= 0) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_greedy[exec_bidx] : graph_batch_raw[exec_bidx];
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_greedy_state[exec_bidx] : graph_batch_raw_state[exec_bidx];
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/(B_exec >= 16))) {
                run_body();
            }
        } else {
            fwd_rows = B_run;
            run_body();
        }
        defer_lm_softcap = false;
        split_lm_head_step = false;
        if (draft_archive_enabled && sparse_ready) {
            auto& dw = ws[model.draft_device];
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            const size_t npages = static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_sparse_pages.get(), dw.sparse_pages,
                                               npages * sizeof(int32_t), cudaMemcpyDeviceToHost, dw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_sparse_counts.get(), dw.sparse_counts,
                                               static_cast<size_t>(parallel_slots) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, dw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        }

        // 3. Harvest row tokens.
        std::vector<int32_t> row_toks(static_cast<size_t>(B_run), 0);
        std::vector<int32_t> row_acc(static_cast<size_t>(B_run), 0);
        if (all_greedy_no_pen) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.d_batch_argmax,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (tp_active) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            }
            for (int i = 0; i < B_run; ++i) row_toks[static_cast<size_t>(i)] = h_batch_tokens.get()[i];
        } else if (ze_batch && reject_batch) {
            // Sampled speculative verification (exact rejection sampling against DFlash proposal q).
            const int vocab = cfg.vocab_size;
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            std::vector<int32_t> h_tids(static_cast<size_t>(B_run) * 64u);
            std::vector<float> h_tprobs(static_cast<size_t>(B_run) * 64u);
            kernels::TargetTopkBatchParams tbp{};
            for (const auto& p : live) {
                const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                const float inv_temp = 1.0f / std::max(1e-5f, st.opts.temperature);
                for (int j = 0; j < p.n_rows; ++j) {
                    auto& rp = tbp.row[p.row_off + j];
                    rp.inv_temp = inv_temp;
                    rp.top_k = st.opts.top_k;
                    rp.top_p = st.opts.top_p;
                    rp.min_p = st.opts.min_p;
                }
            }
            if (split_head_step) {
                const int v0 = model.output_weight_lo.n_out;
                const int v1 = vocab - v0;
                for (int d = 0; d < 2; ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    auto& wd = ws[d];
                    kernels::launch_target_topk64_half(
                        wd.logits, B_run, (d == 0) ? v0 : v1, cfg.logit_scale, cfg.logit_softcap,
                        wd.topk_bin, wd.topk_cnt, wd.topk_ovf, wd.topk_cand, wd.topk_out, wd.stream);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_topk_half[d].get(), wd.topk_out,
                        static_cast<size_t>(B_run) * 64u * sizeof(kernels::DraftCand),
                        cudaMemcpyDeviceToHost, wd.stream));
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                cpu_finalize_target_topk_split(
                    h_topk_half[0].get(), h_topk_half[1].get(), B_run, v0, v1, vocab,
                    tbp, h_tids.data(), h_tprobs.data());
                static const bool split_dbg = [](){ const char* e=std::getenv("GLIMMER_SPLIT_DEBUG"); return e && std::atoi(e)!=0; }();
                if (split_dbg) {
                    const float sp405 = ws[0].logits[(size_t)2 * v0 + 405u];
                    const float sp2991 = ws[0].logits[(size_t)2 * v0 + 2991u];
                    // Compare split top64 vs single-GPU full-projection top64 for first 4 rows (debug only).
                    project(w, model.output_weight, w.x_norm, w.logits, B_run, false, true);
                    for (const auto& p : live) {
                        const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                        const float inv_temp = 1.0f / std::max(1e-5f, st.opts.temperature);
                        kernels::launch_target_topk64_probs(
                            w.logits + static_cast<size_t>(p.row_off) * static_cast<size_t>(vocab),
                            p.n_rows, vocab, inv_temp, st.opts.top_k, st.opts.top_p, st.opts.min_p,
                            w.topk_ids + static_cast<size_t>(p.row_off) * 64u,
                            w.topk_probs + static_cast<size_t>(p.row_off) * 64u, w.stream);
                    }
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    std::vector<int32_t> fids(static_cast<size_t>(B_run) * 64u);
                    std::vector<float> fprobs(static_cast<size_t>(B_run) * 64u);
                    GLIMMER_CUDA_CHECK(cudaMemcpy(fids.data(), w.topk_ids, fids.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
                    GLIMMER_CUDA_CHECK(cudaMemcpy(fprobs.data(), w.topk_probs, fprobs.size()*sizeof(float), cudaMemcpyDeviceToHost));
                    std::fprintf(stderr, "[split-dbg] raw row2 tok405 split=%.6f full=%.6f | tok2991 split=%.6f full=%.6f\n",
                                 sp405, w.logits[(size_t)2 * vocab + 405u], sp2991, w.logits[(size_t)2 * vocab + 2991u]);
                    for (int rr = 0; rr < std::min(B_run, 4); ++rr) {
                        int mis = 0;
                        for (int k = 0; k < 64; ++k) if (fids[(size_t)rr*64+k] != h_tids[(size_t)rr*64+k]) ++mis;
                        std::fprintf(stderr, "[split-dbg] row%d mismatch=%d full=[%d %.5f, %d %.5f, %d %.5f] split=[%d %.5f, %d %.5f, %d %.5f]\n",
                                     rr, mis,
                                     fids[(size_t)rr*64+0], fprobs[(size_t)rr*64+0],
                                     fids[(size_t)rr*64+1], fprobs[(size_t)rr*64+1],
                                     fids[(size_t)rr*64+2], fprobs[(size_t)rr*64+2],
                                     h_tids[(size_t)rr*64+0], h_tprobs[(size_t)rr*64+0],
                                     h_tids[(size_t)rr*64+1], h_tprobs[(size_t)rr*64+1],
                                     h_tids[(size_t)rr*64+2], h_tprobs[(size_t)rr*64+2]);
                    }
                    std::fprintf(stderr, "[split-dbg] draft toks row0: [%d %d %d %d]\n",
                                 live[0].toks.size()>0?live[0].toks[0]:-1,
                                 live[0].toks.size()>1?live[0].toks[1]:-1,
                                 live[0].toks.size()>2?live[0].toks[2]:-1,
                                 live[0].toks.size()>3?live[0].toks[3]:-1);
                }
            } else {
                if (fast_topk) {
                    kernels::launch_target_topk64_probs_fast(
                        w.logits, B_run, vocab, cfg.logit_scale, cfg.logit_softcap, tbp,
                        w.topk_bin, w.topk_cnt, w.topk_ovf, w.topk_cand,
                        w.topk_ids, w.topk_probs, w.stream);
                } else {
                    for (const auto& p : live) {
                        const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                        const float inv_temp = 1.0f / std::max(1e-5f, st.opts.temperature);
                        kernels::launch_target_topk64_probs(
                            w.logits + static_cast<size_t>(p.row_off) * static_cast<size_t>(vocab),
                            p.n_rows, vocab, inv_temp, st.opts.top_k, st.opts.top_p, st.opts.min_p,
                            w.topk_ids + static_cast<size_t>(p.row_off) * 64u,
                            w.topk_probs + static_cast<size_t>(p.row_off) * 64u, w.stream);
                    }
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_tids.data(), w.topk_ids, h_tids.size() * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_tprobs.data(), w.topk_probs, h_tprobs.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                if (tp_active) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                }
            }
            auto row_probs = [&](int abs_row) -> const float* {
                return h_tprobs.data() + static_cast<size_t>(abs_row) * 64u;
            };
            auto row_ids = [&](int abs_row) -> const int32_t* {
                return h_tids.data() + static_cast<size_t>(abs_row) * 64u;
            };
            auto sample_cdf = [&](const int32_t* ids, const float* probs, double u) -> int32_t {
                double total = 0.0;
                for (int j = 0; j < 64; ++j) if (ids[j] >= 0) total += static_cast<double>(probs[j]);
                if (!(total > 0.0)) return (ids[0] >= 0) ? ids[0] : 0;
                double acc = 0.0;
                const double target = u * total;
                int32_t last = ids[0] >= 0 ? ids[0] : 0;
                for (int j = 0; j < 64; ++j) {
                    if (ids[j] < 0) continue;
                    last = ids[j];
                    acc += static_cast<double>(probs[j]);
                    if (acc >= target) return ids[j];
                }
                return last;
            };
            double dbg_pd = 0.0, dbg_qd = 0.0, dbg_acc = 0.0, dbg_mass16 = 0.0;
            int dbg_n = 0, dbg_rows = 0;
            for (const auto& p : live) {
                const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                if (p.n_rows <= 1 || !p.from_dflash) {
                    for (int j = 0; j < p.n_rows; ++j) {
                        const int abs_row = p.row_off + j;
                        const uint64_t pos = static_cast<uint64_t>(st.pos + j);
                        const double u = draft_uniform01(st.ze_seed, pos, 0x5A17E001ULL);
                        row_toks[static_cast<size_t>(abs_row)] =
                            sample_cdf(row_ids(abs_row), row_probs(abs_row), u);
                    }
                    continue;
                }
                bool all_accepted = true;
                for (int j = 0; j < p.n_rows - 1; ++j) {
                    const int abs_row = p.row_off + j;
                    const int32_t draft_tok = p.toks[static_cast<size_t>(j + 1)];
                    const DraftQ16& q = p.q_steps[static_cast<size_t>(j)];
                    const int32_t* ids = row_ids(abs_row);
                    const float* probs = row_probs(abs_row);
                    double p_d = 0.0;
                    for (int k = 0; k < 64; ++k) {
                        if (ids[k] == draft_tok) { p_d += static_cast<double>(probs[k]); break; }
                    }
                    double q_d = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        if (q.ids[k] == draft_tok) q_d += static_cast<double>(q.probs[k]);
                    }
                    if (reject_debug) {
                        double m16 = 0.0;
                        for (int k = 0; k < 16; ++k) if (ids[k] >= 0) m16 += static_cast<double>(probs[k]);
                        dbg_pd += p_d; dbg_qd += q_d; dbg_mass16 += m16; ++dbg_n;
                    }
                    bool accept = false;
                    if (q_d > 0.0) {
                        if (p_d >= q_d) {
                            accept = true;
                        } else {
                            const double u = draft_uniform01(
                                st.ze_seed, static_cast<uint64_t>(st.pos + j), 0xA11CE001ULL);
                            accept = (u * q_d < p_d);
                        }
                    }
                    if (accept) {
                        row_acc[static_cast<size_t>(abs_row)] = 1;
                        if (reject_debug) dbg_acc += 1.0;
                        continue;
                    }
                    row_acc[static_cast<size_t>(abs_row)] = 0;
                    // Residual distribution r(y) ~ max(0, p(y) - q(y)); support is target top-k.
                    double wsum = 0.0;
                    double rw[64];
                    for (int k = 0; k < 64; ++k) {
                        if (ids[k] < 0) { rw[k] = 0.0; continue; }
                        double qv = 0.0;
                        for (int c = 0; c < 16; ++c) {
                            if (q.ids[c] == ids[k]) qv += static_cast<double>(q.probs[c]);
                        }
                        const double r = static_cast<double>(probs[k]) - qv;
                        rw[k] = (r > 0.0) ? r : 0.0;
                        wsum += rw[k];
                    }
                    int32_t chosen = -1;
                    if (wsum > 0.0) {
                        const double u = draft_uniform01(
                            st.ze_seed, static_cast<uint64_t>(st.pos + j), 0x5A17E002ULL);
                        double acc = 0.0;
                        const double target = u * wsum;
                        for (int k = 0; k < 64; ++k) {
                            if (rw[k] <= 0.0) continue;
                            chosen = ids[k];
                            acc += rw[k];
                            if (acc >= target) break;
                        }
                        if (chosen < 0) {
                            for (int k = 0; k < 64; ++k) if (rw[k] > 0.0) { chosen = ids[k]; break; }
                        }
                    } else {
                        const double u = draft_uniform01(
                            st.ze_seed, static_cast<uint64_t>(st.pos + j), 0x5A17E003ULL);
                        chosen = sample_cdf(ids, probs, u);
                    }
                    row_toks[static_cast<size_t>(abs_row)] = chosen;
                    all_accepted = false;
                    break;
                }
                if (all_accepted) {
                    const int abs_row = p.row_off + p.n_rows - 1;
                    const double u = draft_uniform01(
                        st.ze_seed, static_cast<uint64_t>(st.pos + p.n_rows - 1), 0x5A17E004ULL);
                    row_toks[static_cast<size_t>(abs_row)] =
                        sample_cdf(row_ids(abs_row), row_probs(abs_row), u);
                }
            }
            if (reject_debug && dbg_n > 0) {
                std::fprintf(stderr,
                    "[reject-dbg] n=%d avg_pd=%.4f avg_qd=%.4f acc=%.3f avg_top16mass=%.3f\n",
                    dbg_n, dbg_pd / dbg_n, dbg_qd / dbg_n, dbg_acc / dbg_n, dbg_mass16 / dbg_n);
            }
        } else if (ze_batch) {
            // Zero-Entropy Speculation: one launch per slot keeps per-slot absolute positions, then exact
            // exponential-race acceptance vs the suffix candidate.
            std::vector<int32_t> g_tokens(static_cast<size_t>(B_run));
            for (const auto& p : live) {
                for (int j = 0; j < p.n_rows; ++j) {
                    g_tokens[static_cast<size_t>(p.row_off + j)] = p.toks[static_cast<size_t>(j)];
                }
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_batch_draft, g_tokens.data(), static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            const int vocab = cfg.vocab_size;
            for (const auto& p : live) {
                const auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                const float inv_temp = 1.0f / std::max(1e-5f, st.opts.temperature);
                const int32_t* d_draft = ((p.from_suffix || p.from_dflash) && p.n_rows > 1) ? (w.d_batch_draft + p.row_off) : nullptr;
                kernels::k_verify_exp_race<<<static_cast<unsigned>(p.n_rows), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(p.row_off) * static_cast<size_t>(vocab),
                    d_draft,
                    w.argmax_ids + p.row_off,
                    w.d_batch_accept + p.row_off,
                    vocab, inv_temp, st.opts.top_k, st.opts.top_p, st.opts.min_p,
                    st.ze_seed, static_cast<uint64_t>(st.pos));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.argmax_ids,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_out_acc.get(), w.d_batch_accept,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (tp_active) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            }
            for (int i = 0; i < B_run; ++i) {
                row_toks[static_cast<size_t>(i)] = h_batch_tokens.get()[i];
                row_acc[static_cast<size_t>(i)] = h_out_acc.get()[i];
            }
        } else {
            for (const auto& p : live) {
                auto& st = batch_slots_state[static_cast<size_t>(p.slot)];
                if (st.opts.temperature <= 0.0f && st.opts.penalties_active()) {
                    apply_penalties_gpu(p.row_off, 1, st.pen_hist, nullptr, st.opts);
                } else if (st.opts.penalties_active()) {
                    apply_penalties_gpu(p.row_off, 1, st.pen_hist, nullptr, st.opts);
                }
                row_toks[static_cast<size_t>(p.row_off)] = next_token(p.row_off, st.opts, st.rng);
            }
        }

        if (bdf_prof) bdf_prof_target_s += now_sec() - bdf_t_target0;

        // 4. Advance slot state, emit one BatchSlotStep per committed token, and defer-release finished slots.
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);
        std::vector<DfIngestRow> bdf_ingest;
        if (use_batch_dflash) bdf_ingest.reserve(live.size());

        for (auto& p : live) {
            const int s = p.slot;
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            int accepted = 0;
            if ((p.from_suffix || p.from_dflash) && p.n_rows > 1) {
                for (int j = 0; j < p.n_rows - 1; ++j) {
                    const bool ok = all_greedy_no_pen
                        ? (row_toks[static_cast<size_t>(p.row_off + j)] == p.toks[static_cast<size_t>(j + 1)])
                        : (row_acc[static_cast<size_t>(p.row_off + j)] != 0);
                    if (!ok) break;
                    ++accepted;
                }
            }
            const int32_t final_tok = row_toks[static_cast<size_t>(p.row_off + accepted)];
            std::vector<int32_t> committed;
            committed.reserve(static_cast<size_t>(accepted + 1));
            for (int j = 0; j < accepted; ++j) committed.push_back(p.toks[static_cast<size_t>(j + 1)]);
            committed.push_back(final_tok);
            const int commit_n = accepted + 1;
            if (bdf_prof) {
                bdf_prof_committed += commit_n;
                bdf_prof_accepted += accepted;
                if (p.from_dflash && p.n_rows > 1) bdf_prof_offered += p.n_rows - 1;
                if (p.from_suffix) bdf_prof_suffix_accepted += accepted;
            }

            const int old_pos = st.pos;
            if (use_batch_dflash) {
                bdf_ingest.push_back({s, p.row_off, commit_n, old_pos});
            }
            st.pos += commit_n;
            if (use_batch_dflash) {
                if (draft_kv_ring_cap > 0) {
                    st.draft_valid_lo = std::max<int64_t>(
                        st.draft_valid_lo, static_cast<int64_t>(st.pos) - draft_kv_ring_cap);
                }
            }
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.last_token = final_tok;
            if (p.from_suffix && st.suffix) {
                const int next_cur = (accepted >= 1 && p.sp.tentative_cursor >= 0)
                                         ? (p.sp.tentative_cursor + commit_n) : -1;
                st.suffix->commit(commit_n, committed.data(), next_cur);
                st.suffix->note_suffix_outcome(accepted);
            } else if (st.suffix) {
                st.suffix->commit(commit_n, committed.data(), -1);
                st.suffix->tick_dflash_round();
            }
            if (st.opts.penalties_active()) {
                for (int32_t t : committed) st.pen_hist.push_back(t);
            }

            bool finished = false;
            for (int j = 0; j < commit_n; ++j) {
                const int32_t tok = committed[static_cast<size_t>(j)];
                st.generated += 1;
                st.all_tokens.push_back(tok);
                const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
                const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
                BatchSlotStep step;
                step.slot = s;
                step.token_id = tok;
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                if (hit_eos || hit_len) {
                    step.finished = true;
                    step.finish_reason = hit_eos ? "stop" : "length";
                    finished = true;
                }
                out_steps.push_back(std::move(step));
                if (finished) break;
            }
            if (finished) {
                st.active = false;
                st.suffix.reset();
                st.draft_ready = false;
                st.draft_valid_lo = 0;
                kv_pool.release_from(s, 0, batch_fence);
                st.all_tokens.clear();
                st.pen_hist.clear();
            }
        }
        if (use_batch_dflash && !bdf_ingest.empty()) {
            const double ti0 = bdf_prof ? now_sec() : 0.0;
            ingest_draft_taps_batch(bdf_ingest);
            if (bdf_prof) {
                if (draft_tp2_enabled) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                bdf_prof_ingest_s += now_sec() - ti0;
            }
        }
        if (draft_archive_enabled && sparse_ready) bdf_stage_draft_history();
        return true;
    }

    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = 0.0;
        out_decode_s = 0.0;
        out_agg_tok_s = 0.0;
        out_p95_step_ms = 0.0;
        bdf_prof_draft_s = 0.0;
        bdf_prof_target_s = 0.0;
        bdf_prof_ingest_s = 0.0;
        bdf_prof_steps = 0;
        bdf_prof_committed = 0;
        bdf_prof_offered = 0;
        bdf_prof_accepted = 0;
        bdf_prof_stage_sel = 0;
        bdf_prof_stage_up = 0;
        bdf_prof_stage_rows = 0;
        bdf_prof_suffix_slots = 0;
        bdf_prof_suffix_accepted = 0;
        bdf_prof_draft_skips = 0;

        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        // Clear any leftover active slots.
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }

        out_generations.resize(static_cast<size_t>(C));
        static const bool bench_distinct_seeds = []() {
            const char* e = std::getenv("GLIMMER_BENCH_SEEDS");
            return e != nullptr && std::atoi(e) != 0;
        }();
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            SampleOptions slot_opts = opts;
            if (bench_distinct_seeds) {
                slot_opts.seed = (opts.seed ? opts.seed : 42ULL) + 1000003ULL * static_cast<uint64_t>(s + 1);
            }
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, slot_opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer] run_batch_benchmark admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_times_ms;
        step_times_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const double t_dec0 = now_sec();
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            const double ts1 = now_sec();
            step_times_ms.push_back((ts1 - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        out_decode_s = now_sec() - t_dec0;
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0)
                            ? (static_cast<double>(decode_toks) / out_decode_s)
                            : 0.0;
        if (!step_times_ms.empty()) {
            std::sort(step_times_ms.begin(), step_times_ms.end());
            const size_t idx = std::min(step_times_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_times_ms.size()))) - 1);
            out_p95_step_ms = step_times_ms[idx];
        }
        if (bdf_prof_steps > 0) {
            const double n = static_cast<double>(bdf_prof_steps);
            std::fprintf(stderr,
                         "[bdf-profile] steps=%lld avg_draft=%.2fms avg_target=%.2fms avg_ingest=%.2fms "
                         "tokens/step=%.2f accept=%.3f (acc=%lld offered=%lld committed=%lld) "
                         "stage_sel=%lld stage_up=%lld stage_rows=%lld "
                         "suf_slots=%lld suf_acc=%lld draft_skips=%lld\n",
                         static_cast<long long>(bdf_prof_steps),
                         bdf_prof_draft_s * 1000.0 / n,
                         bdf_prof_target_s * 1000.0 / n,
                         bdf_prof_ingest_s * 1000.0 / n,
                         static_cast<double>(bdf_prof_committed) / n,
                         bdf_prof_offered > 0
                             ? static_cast<double>(bdf_prof_accepted) / static_cast<double>(bdf_prof_offered)
                             : 0.0,
                         static_cast<long long>(bdf_prof_accepted),
                         static_cast<long long>(bdf_prof_offered),
                         static_cast<long long>(bdf_prof_committed),
                         static_cast<long long>(bdf_prof_stage_sel),
                         static_cast<long long>(bdf_prof_stage_up),
                         static_cast<long long>(bdf_prof_stage_rows),
                         static_cast<long long>(bdf_prof_suffix_slots),
                         static_cast<long long>(bdf_prof_suffix_accepted),
                         static_cast<long long>(bdf_prof_draft_skips));
            g_phase_prof.dump(n);
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }
};

// ============================================================================
// Public GlimmerEngine API Definitions
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
}

int GlimmerEngine::match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                       const std::function<int(int)>& clamp_fn) const {
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted && reuse_prefix, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && reuse_prefix && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->can_restore_swa_checkpoint(raw)) {
            matched = raw;
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    return matched;
}

int GlimmerEngine::prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                         const std::function<int(int)>& clamp_fn) {
    if (!reuse_prefix) return 0;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
            matched = raw;
        }
    }
    // #12314: Multimodal prompts must also check & restore from HostSlotCache (and park the live
    // conversation on a cold miss before prefill_tokens(0) overwrites GPU KV!).
    if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
        int parked_matched = 0;
        const auto* parked = impl_->slot_cache.find_best_match(
            expanded_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched, clamp_fn);
        if (parked != nullptr && parked_matched > matched) {
            if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
                impl_->park_live_solo_slot(parked);
            }
            if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                matched = parked_matched;
            }
        } else if (matched == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
            impl_->park_live_solo_slot();
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    if (matched == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty()) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        std::fprintf(stderr,
                     "[glimmer] prefix_cache miss (multimodal): raw_matched=%d/%zu kv_len=%d swa_oldest=%lld sw_win=%d slot_cache_entries=%zu\n",
                     raw, impl_->cached_prompt.size(), impl_->kv_valid_end,
                     static_cast<long long>(impl_->target_swa_oldest), impl_->target_sw_win,
                     impl_->slot_cache.entry_count());
    }
    return matched;
}

bool GlimmerEngine::prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                                  std::vector<uint16_t>* out_bf16, std::string& err,
                                  const std::function<bool()>& should_cancel) {
    out_hash = 0;
    out_tokens = 0;
    if (out_bf16) out_bf16->clear();
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::vector<uint8_t> file_bytes;
    if (!read_file_bytes(image_path, file_bytes, err)) return false;
    const uint64_t raw_hash = hash_image_bytes(file_bytes.data(), file_bytes.size());
    const uint64_t cfg_hash = mix_vision_config_hash(
        raw_hash, impl_->vision->image_size(), impl_->vision->patch_size(),
        impl_->vision->merge_size(), impl_->vision->proj_dim());
    const int dim = impl_->vision->proj_dim();
    const int dh0 = impl_->image_cache.disk_hits;
    if (const auto* hit = impl_->image_cache.get(raw_hash)) {
        if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
            hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
            const bool from_disk = (impl_->image_cache.disk_hits > dh0);
            std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                         from_disk ? "disk" : "ram",
                         static_cast<unsigned long long>(raw_hash), hit->tokens);
            out_hash = cfg_hash;
            out_tokens = hit->tokens;
            if (out_bf16) *out_bf16 = hit->bf16;
            return true;
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_bytes(file_bytes.data(), file_bytes.size(), res, err, should_cancel)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (res.n_tokens <= 0 || res.emb.size() != static_cast<size_t>(res.n_tokens) * static_cast<size_t>(res.proj_dim)) {
        err = "vision encoder produced empty embeddings";
        return false;
    }
    std::vector<uint16_t> bf16 = pack_f32_to_bf16_rne(res.emb);
    impl_->image_cache.put(raw_hash, bf16, res.n_tokens, true);
    out_hash = cfg_hash;
    out_tokens = res.n_tokens;
    if (out_bf16) *out_bf16 = std::move(bf16);
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (const char* ce = validate_explicit_continuation(
            pos0, pos0, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    uint64_t hash = 0;
    std::vector<uint16_t> bf16;
    if (!prepare_image(image_path, hash, out_tokens, &bf16, err, should_cancel)) return false;
    std::vector<float> emb = unpack_bf16_to_f32(bf16);
    ingest_embeddings(emb.data(), out_tokens, pos0, on_chunk);
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            impl_->check_tp_ar_ok();
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            impl_->check_tp_ar_ok();
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

// ---- Golden-36 Exact Teacher-Forcing Evaluator ----

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->tail_device();
    auto& tw = impl_->ws[td];

    // Min-heap comparator: worst candidate (smaller logit, or equal logit & larger id) at top.
    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(), tw.logits,
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    // Position 0: prefill prompt_ids, compute raw softcapped logits on the final prompt token (row L-1).
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
    }
    record_pos(0);

    // Positions 1..tf_count-1: teacher-forced 1-token decode steps with cont_ids[0..tf_count-2].
    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }

    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

// ---- Solo Generation (DFlash-2 + Decoupled Standalone Adaptive Suffix Lookahead + Hybrid CPU/GPU FFN) ----

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    return generate_with_prefix_cache(
        prompt_ids, max_tokens, opts, reuse_prefix, stats, on_delta,
        pos0_override, on_prefill, penalty_prompt_override, nullptr);
}

std::vector<int32_t> GlimmerEngine::generate_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override,
    const std::vector<int32_t>* cache_prefix_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 ||
        static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_prompt) + static_cast<int64_t>(max_tokens) > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (pos0_override > 0) {
        if (const char* ce = validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
            throw std::runtime_error(ce);
        }
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }

    const bool use_dflash = impl_->model.df_cfg.enabled;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    impl_->ensure_kv_mapped(start_pos + n_prompt + max_tokens + (use_dflash ? impl_->model.df_cfg.block_size : 0));

    int cached = 0;
    if (pos0_override < 0 && reuse_prefix) {
        cached = match_target_prefix_ids(
            impl_->cached_prompt, prompt_ids, !impl_->kv_corrupted, nullptr,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
        if (cached == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
                cached = raw;
            }
        }
        // #11341/#11286: Host-RAM conversation slot cache (`--slot-cache-mib`).
        // If a parked conversation has a strictly longer match than live GPU KV, park the live
        // conversation first and restore the parked conversation's exact KV state into GPU VRAM!
        if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
            int parked_matched = 0;
            const auto* parked = impl_->slot_cache.find_best_match(
                prompt_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched);
            if (parked != nullptr && parked_matched > cached) {
                if (!impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
                    impl_->park_live_solo_slot(parked);
                }
                if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                    cached = parked_matched;
                }
            } else if (cached == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty() && impl_->kv_valid_end > 0) {
                impl_->park_live_solo_slot();
            }
        }
        if (cached == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty()) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            std::fprintf(stderr,
                         "[glimmer] prefix_cache miss: raw_matched=%d/%zu kv_len=%d swa_oldest=%lld sw_win=%d slot_cache_entries=%zu\n",
                         raw, impl_->cached_prompt.size(), impl_->kv_valid_end,
                         static_cast<long long>(impl_->target_swa_oldest), impl_->target_sw_win,
                         impl_->slot_cache.entry_count());
        }
    }
    if (cached == 0 && start_pos == 0) {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        const int resume_pos = (pos0_override >= 0) ? pos0_override : cached;
        if (impl_->paged_batch_active && resume_pos > 0) {
            const int64_t keep_pages = (static_cast<int64_t>(resume_pos) + 63) / 64;
            if (impl_->kv_pool.active_pages[0] > keep_pages) {
                impl_->kv_pool.release_from(0, keep_pages, impl_->batch_fence);
                impl_->sync_all_devices();
                impl_->kv_pool.complete_release(impl_->batch_fence);
            }
        }
        if (use_dflash && resume_pos > 0) {
            // Never wipe target prefix cache due to draft KV ring eviction; clamp draft attention instead (#11186).
            const int64_t df_resume = compute_draft_resume_floor(
                resume_pos, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    // Prefill remaining prompt tokens in chunks of kMaxChunk (always computing logits only on final token!).
    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win)
        : 0;

    int chunk_cap = impl_->solo_prefill_chunk_cap();
    if (impl_->model.num_gpus == 2 && !impl_->paged_batch_active &&
        impl_->ws[0].sm_major == 8 && impl_->ws[0].sm_minor == 6) {
        // Pipeline-parallel 2x GPU overlap: micro-chunk at 1024 when >= 2048 prompt tokens remain.
        constexpr int kPp2MicroChunk = 1024;
        const int rem_prompt = n_prompt - (pos0_override >= 0 ? 0 : cached);
        if (rem_prompt >= 2 * kPp2MicroChunk) {
            chunk_cap = std::min(chunk_cap, kPp2MicroChunk);
        }
    }
    bool prefill_argmax_ready = false;
    int32_t prefill_argmax_tok = 0;
    // #11431: With --gpus 2 in serve mode (on_prefill set), avoid draining GPU 1 after every micro-chunk.
    // Instead pipeline with a 2-event ring on the tail GPU: wait on the PREVIOUS chunk's event while GPU 0
    // is already running the CURRENT chunk, keeping 2x GPU pipeline overlap (~850 vs 546 tok/s) AND live
    // per-chunk progress / cancellation.
    const bool pp2_async_progress = (on_prefill && impl_->model.num_gpus > 1 && !impl_->tp_active && !prof);
    CudaEventGuard pp_ev[2];
    if (pp2_async_progress) {
        const int td = impl_->tail_device();
        pp_ev[0].create(td, cudaEventDisableTiming);
        pp_ev[1].create(td, cudaEventDisableTiming);
    }
    int pp_chunk_idx = 0;
    int pp_pending_slot = -1;
    int pp_pending_done = 0;
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += chunk_cap, ++pp_chunk_idx) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) {
            const int td = impl_->tail_device();
            cudaSetDevice(td);
            cudaStreamSynchronize(impl_->ws[td].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (on_prefill) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            if (pp2_async_progress && !is_last && !(need_taps && impl_->model.draft_device != td)) {
                const int cur_slot = pp_chunk_idx & 1;
                GLIMMER_CUDA_CHECK(cudaEventRecord(pp_ev[cur_slot].get(), impl_->ws[td].stream));
                if (pp_pending_slot >= 0) {
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(pp_ev[pp_pending_slot].get()));
                    const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                    if (!on_prefill(pp_pending_done, n_prompt, elapsed_ms)) {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                        stats.pp_s = now_sec() - t_setup_done;
                        stats.wall_s = now_sec() - t_start;
                        return {};
                    }
                }
                pp_pending_slot = cur_slot;
                pp_pending_done = off + chunk;
            } else {
                if (is_last && greedy_fast) {
                    // Piggyback the 4-byte argmax D2H onto the final chunk sync so we avoid a second WDDM round-trip.
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        impl_->h_out_ids.get(), impl_->ws[td].argmax_ids,
                        sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->ws[td].stream));
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                pp_pending_slot = -1;
                if (is_last && greedy_fast) {
                    prefill_argmax_tok = impl_->h_out_ids.get()[0];
                    prefill_argmax_ready = true;
                }
                if (need_taps && impl_->model.draft_device != td && !is_last) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
                }
                const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
        }
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
    // #11615/#12314: Capture & roll host-RAM SWA tail checkpoints at prompt end (before generation can overwrite the SWA ring).
    if (impl_->swa_ckpt_allowed && !impl_->paged_batch_active && pos >= impl_->target_sw_win && impl_->target_sw_win > 0) {
        if ((cached == 0 && start_pos == 0) || !impl_->swa_ckpt[0].range.valid()) {
            impl_->save_swa_checkpoint(0, pos);
            impl_->swa_ckpt[1].clear();
        } else {
            if (impl_->swa_ckpt[1].range.valid() &&
                pos - impl_->swa_ckpt[0].range.anchor_pos >= impl_->target_sw_win) {
                impl_->swa_ckpt[0] = std::move(impl_->swa_ckpt[1]);
                impl_->swa_ckpt[1].clear();
            }
            if (!impl_->swa_ckpt[0].covers(pos, impl_->target_sw_win) || pos != impl_->swa_ckpt[0].range.anchor_pos) {
                impl_->save_swa_checkpoint(1, pos);
            }
        }
    }
    if (use_dflash) {
        const int dd = impl_->model.draft_device;
        const int df_min = static_cast<int>(std::max<int64_t>(
            0, std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from)));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
        kernels::k_set_int<<<1, 1, 0, impl_->ws[dd].stream>>>(impl_->ws[dd].df_d_min_pos, df_min);
    }

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
            pen_hist = *penalty_prompt_override;
        } else if (!prompt_ids.empty()) {
            pen_hist.push_back(prompt_ids.back());
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    int32_t tok = 0;
    if (greedy_fast) {
        tok = prefill_argmax_ready ? prefill_argmax_tok : impl_->read_argmax_one();
    } else {
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        if (impl_->use_ze_spec && opts.temperature > 0.0f) {
            const int td = impl_->tail_device();
            auto& w = impl_->ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                w.logits, nullptr, w.argmax_ids, nullptr,
                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                ze_seed, static_cast<uint64_t>(pos - 1));
            tok = impl_->read_argmax_one();
        } else {
            tok = impl_->next_token(0, opts, rng);
        }
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (cache_prefix_override != nullptr) {
            impl_->cached_prompt = *cache_prefix_override;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else {
            impl_->release_solo_paged_slot0();
            impl_->cached_prompt.clear();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
            impl_->kv_valid_end = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    // Decoupled Suffix Lookahead: runs cleanly standalone (NO DFlash-2 required) AND chained ahead of DFlash-2!
    const bool suffix_active = impl_->use_suffix && (opts.temperature <= 0.0f || impl_->use_ze_spec);
    if (suffix_active) {
        const auto& suf_seed = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                                   ? *penalty_prompt_override
                                   : prompt_ids;
        impl_->suffix.reset(suf_seed, tok);
    }

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos,
                              greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                              capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = impl_->read_argmax_one();
        } else {
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            if (impl_->use_ze_spec && opts.temperature > 0.0f) {
                const int td = impl_->tail_device();
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos));
                next_tok = impl_->read_argmax_one();
            } else {
                next_tok = impl_->next_token(0, opts, rng);
            }
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    const int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        const bool can_cond_loop =
            condloop::available() && greedy_fast && !impl_->has_cpu_ffn &&
            !impl_->model.selector_on_host && impl_->can_gpu_embed() && impl_->model.num_gpus == 1 &&
            !impl_->paged_batch_active && !impl_->kv_headmajor_fp16 && df_verify_w == condloop::kBlockSize &&
            !prof && !impl_->prof_ops_active &&
            condloop::draft_ring_cap_valid(impl_->draft_kv_ring_cap, impl_->draft_sw_win, impl_->max_ctx);
        int suffix_miss_streak = 0;

        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            // Clean width-1 tail when fewer than df_verify_w slots remain before max_ctx (or 1 token left).
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(/*capture_taps=*/true)) break;
                continue;
            }

            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            if (suffix_active && max_allowed_width >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            if (sp.can_wide64() && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int copy_n = std::min(63, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                // Wide-32 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int copy_n = std::min(31, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                // E9: Wide-24 lossless suffix verify burst alongside DFlash-2 for 14..23 token copy matches.
                draft_ids.resize(24u);
                draft_ids[0] = tok;
                const int copy_n = std::min(23, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 23; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(
                    1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                const bool high_conf = sp.from_cursor || sp.matched_ctx_len >= 4 || (sp.from_gen && sp.draft_len >= 7);
                if (w_suf >= 4 && high_conf) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) {
                        draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    }
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }

            // CUDA 12.4+/13.0 Conditional Graph Speculative Loop: when SuffixDrafter has no high-confidence hit,
            // launch the device-side While loop directly (zero per-round host launch overhead!) in adaptive bursts
            // so SuffixDrafter still catches emergent generated repetition every 4..12 rounds.
            if (!from_suffix && can_cond_loop && rem_gen >= 16 &&
                (impl_->cond_loop.ready() ||
                 (impl_->graph_draft_state >= 1 &&
                  impl_->graph_greedy_taps_state[width_to_graph_idx(condloop::kBlockSize)] >= 1))) {
                if (!impl_->cond_loop_tried) {
                    impl_->cond_loop_tried = true;
                    auto& tw = impl_->ws[0];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.d_pos, pos);
                    impl_->ingest_draft_taps_body(condloop::kBlockSize);
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

                    condloop::CondLoopCaptureBindings cb{};
                    cb.device = 0;
                    cb.d_pos = tw.d_pos;
                    cb.d_tap_pos = tw.d_pos;
                    cb.d_df_kv_len = tw.df_d_kv_len;
                    cb.d_anchor_id = tw.df_anchor;
                    cb.d_df_ids = tw.df_ids;
                    cb.d_tok_ids = tw.d_tok_ids;
                    cb.d_argmax_ids = tw.argmax_ids;
                    cb.draft_kv_ring_cap = impl_->draft_kv_ring_cap;
                    cb.draft_sw_win = impl_->draft_sw_win;
                    cb.max_ctx = impl_->max_ctx;

                    auto emit_draft = [&]() {
                        impl_->draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
                    };
                    auto emit_verify = [&]() {
                        impl_->target_verify16_body_gpu();
                    };
                    auto emit_tap_ingest = [&]() {
                        impl_->ingest_draft_taps_body(condloop::kBlockSize);
                    };

                    const bool prev_pdl = strata::glimmer::pdl::is_enabled();
                    bool used_pdl = prev_pdl;
                    std::string cerr;
                    bool ok = impl_->cond_loop.build_from_capture(
                        cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr);
                    if (!ok && prev_pdl) {
                        strata::glimmer::pdl::set_enabled(false);
                        std::string cerr2;
                        ok = impl_->cond_loop.build_from_capture(
                            cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr2);
                        strata::glimmer::pdl::set_enabled(prev_pdl);
                        if (ok) {
                            used_pdl = false;
                        } else {
                            cerr += " | retry(pdl=0): " + cerr2;
                        }
                    }
                    if (ok) {
                        std::fprintf(stderr, "[glimmer] cond_loop ready (pdl=%d)\n", used_pdl ? 1 : 0);
                    } else {
                        std::fprintf(stderr, "[glimmer] cond_loop build skipped: %s\n", cerr.c_str());
                    }
                }
                if (impl_->cond_loop.ready()) {
                    impl_->ensure_kv_mapped(std::min(impl_->max_ctx, pos + rem_gen + condloop::kBlockSize));
                    condloop::CondLoopState cs{};
                    cs.pos = pos;
                    cs.df_pos = pos;
                    cs.anchor_id = tok;
                    cs.remaining = rem_gen;
                    cs.eos_id = cfg.eos_id;
                    cs.eot_id = cfg.eot_id;
                    cs.max_ctx = impl_->max_ctx;
                    cs.kv_mapped_limit = impl_->elastic ? impl_->kv_mapped_tokens : impl_->max_ctx;
                    cs.sw_win = impl_->draft_sw_win;
                    cs.min_remaining_round = 2;
                    cs.max_rounds = suffix_active ? ((suffix_miss_streak >= 2) ? 12 : 4) : 0;
                    bool user_cancelled = false;
                    std::vector<int32_t> burst_toks;
                    if (suffix_active) burst_toks.reserve(192u);
                    std::string rerr;
                    const bool ran = impl_->cond_loop.run(
                        cs, impl_->ws[0].stream,
                        [&](int32_t t) -> bool {
                            generated.push_back(t);
                            if (suffix_active) burst_toks.push_back(t);
                            tok = t;
                            if (on_delta && !on_delta({t})) {
                                user_cancelled = true;
                                return false;
                            }
                            return true;
                        },
                        [&]() -> bool { return user_cancelled; },
                        &rerr);
                    if (ran && cs.produced > 0) {
                        impl_->note_target_kv_write(pos, cs.pos - pos + condloop::kBlockSize);
                        impl_->note_draft_kv_write(pos, cs.df_pos - pos + condloop::kBlockSize);
                        pos = cs.pos;
                        stats.rounds += cs.rounds;
                        stats.drafts_accepted += cs.accepted_total;
                        stats.drafts_offered += cs.offered_total;
                        if (suffix_active && !burst_toks.empty()) {
                            impl_->suffix.commit(static_cast<int>(burst_toks.size()), burst_toks.data(), -1);
                            impl_->suffix.tick_dflash_round();
                            ++suffix_miss_streak;
                        }
                        if (user_cancelled || cs.stopped) break;
                        continue;
                    }
                }
            }
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos);
                if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                    draft_ids.resize(static_cast<size_t>(df_verify_w));
                }
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = prof ? now_sec() : 0.0;

            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/true);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else if (impl_->use_ze_spec) {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                } else {
                    verified = impl_->verify_tokens_leviathan(W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            if (W == Impl::kMaxDraft && commit_n <= Impl::kMaxDraft &&
                impl_->model.num_gpus == 1 && !impl_->prof_ops_active && !impl_->has_cpu_ffn &&
                ada_sm89::is_ada_sm89(impl_->ws[0].sm_major, impl_->ws[0].sm_minor) &&
                condloop::draft_ring_cap_valid(impl_->draft_kv_ring_cap, impl_->draft_sw_win, impl_->max_ctx)) {
                impl_->ingest_draft_taps_16_graph(pos);
            } else {
                impl_->ingest_draft_taps(commit_n, pos);
            }
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
                if (from_suffix) {
                    impl_->suffix.note_suffix_outcome(accepted);
                    if (accepted >= 1) suffix_miss_streak = 0;
                    else ++suffix_miss_streak;
                } else {
                    impl_->suffix.tick_dflash_round();
                    ++suffix_miss_streak;
                }
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (W in {1, 2, 4, 8, 16, 32, 64}, ZERO DFlash-2 required!).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            SuffixPeekResult sp{};
            if (max_allowed_width >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                W = 64;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                W = 32;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                W = 24;
            } else if (sp.has_draft()) {
                W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_width, 16));
            }
            if (W < 2) {
                impl_->suffix.tick_dflash_round();
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int copy_n = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < copy_n; ++i) {
                draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            }
            const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
            for (int i = copy_n; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                }
            }

            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0)
                                     ? (sp.tentative_cursor + commit_n)
                                     : -1;
            if (!step_tokens.empty()) {
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
                impl_->suffix.note_suffix_outcome(accepted);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        // Plain autoregressive T=1 decode (with fused logits epilogue + CUDA Graph).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(/*capture_taps=*/false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_qt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.qtype);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    if (cache_prefix_override != nullptr) {
        impl_->cached_prompt = *cache_prefix_override;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else {
        impl_->release_solo_paged_slot0();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens,
                                   out_err, on_prefill_chunk);
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::batch_cancel(int slot) {
    impl_->batch_cancel_impl(slot);
}

int GlimmerEngine::batch_active_count() const {
    return impl_->batch_active_count_impl();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

} // namespace strata::glimmer
