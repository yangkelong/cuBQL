// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file mulStreamTest.cu
    
    Benchmark: build 16,000 small BVHs (each ~5,000 primitives) using
    different strategies to measure the effect of cudaMalloc/cudaFree
    synchronization on multi-stream parallelism.
    
    Modes tested:
    1. Sequential single stream (baseline)
    2. Multi-stream with cudaMalloc inside loop (forces sync)
    3. Multi-stream with pre-allocated pool (zero malloc in loop)
    4. Multi-stream with cudaMallocAsync (stream-local malloc)
    5. Multi-thread, each thread has its own stream
    6. 每个线程创建一个流，使用这个流，不要用默认流
*/

#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include "cuBQL/bvh.h"
#include "cuBQL/builder/cuda.h"
#include "samples/common/Generator.h"
#include <fmt/core.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <vector>
#include <thread>
#include <chrono>
#include <cmath>

using cuBQL::box3f;
using cuBQL::bvh3f;
using cuBQL::BinaryBVH;
using cuBQL::BuildConfig;
using cuBQL::divRoundUp;

// ------------------------------------------------------------------
// Timing helper
// ------------------------------------------------------------------
struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point t0;
    void start() { t0 = Clock::now(); }
    double elapsedMs() const {
        auto t1 = Clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

// ------------------------------------------------------------------
// Generate random boxes on device
// ------------------------------------------------------------------
__global__ void genRandomBoxes(box3f* out, int n, unsigned seed) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;
    
    // Simple LCG RNG
    unsigned s = seed + tid * 12345u;
    auto next = [&s]() { s = s * 1103515245u + 12345u; return s; };
    auto uf = [&next]() { return float(next() & 0x7fffffff) / float(0x7fffffff); };
    
    cuBQL::vec3f a(uf()*1000.f, uf()*1000.f, uf()*1000.f);
    cuBQL::vec3f b(a.x + uf()*10.f, a.y + uf()*10.f, a.z + uf()*10.f);
    
    out[tid].lower = a;
    out[tid].upper = b;
}

struct BvhTask {
    int numPrims;
    box3f* d_boxes;       // device boxes (allocated once)
    bvh3f bvh;
    bool valid = false;
};

// ------------------------------------------------------------------
// Mode 1: Sequential single stream (baseline)
// ------------------------------------------------------------------
double runSequential(std::vector<BvhTask>& tasks, cudaStream_t stream) {
    Timer tm;
    tm.start();
    
    cuBQL::DeviceMemoryResource memResource;
    for (auto& t : tasks) {
        cuBQL::gpuBuilder(t.bvh, t.d_boxes, t.numPrims, BuildConfig(), stream, memResource);
    }
    cudaStreamSynchronize(stream);
    
    return tm.elapsedMs();
}

// ------------------------------------------------------------------
// Mode 2: Multi-stream with cudaMalloc inside loop
// (simulates user's original pattern: allocate temp memory per task)
// ------------------------------------------------------------------
double runMultiStreamWithMalloc(std::vector<BvhTask>& tasks, int nStreams) {
    std::vector<cudaStream_t> streams(nStreams);
    for (int i = 0; i < nStreams; ++i) cudaStreamCreate(&streams[i]);
    
    Timer tm;
    tm.start();
    
    for (size_t idx = 0; idx < tasks.size(); ++idx) {
        int sid = idx % nStreams;
        auto& t = tasks[idx];
        
        // ❌ cudaMalloc inside loop forces device-wide sync
        box3f* d_temp;
        cudaMalloc((void**)&d_temp, t.numPrims * sizeof(box3f));
        cudaMemcpyAsync(d_temp, t.d_boxes, t.numPrims * sizeof(box3f),
                        cudaMemcpyDeviceToDevice, streams[sid]);
        
        cuBQL::DeviceMemoryResource memResource;
        cuBQL::gpuBuilder(t.bvh, d_temp, t.numPrims, BuildConfig(), streams[sid], memResource);
        
        cudaFree(d_temp);  // ❌ also forces sync
    }
    
    for (auto s : streams) cudaStreamSynchronize(s);
    for (auto s : streams) cudaStreamDestroy(s);
    
    return tm.elapsedMs();
}

// ------------------------------------------------------------------
// Mode 3: Multi-stream with pre-allocated pool
// (no cudaMalloc inside loop)
// ------------------------------------------------------------------
double runMultiStreamPrealloc(std::vector<BvhTask>& tasks, int nStreams) {
    std::vector<cudaStream_t> streams(nStreams);
    for (int i = 0; i < nStreams; ++i) cudaStreamCreate(&streams[i]);
    
    // Pre-allocate temp buffers (one per stream)
    int maxPrims = 0;
    for (auto& t : tasks) maxPrims = std::max(maxPrims, t.numPrims);
    
    std::vector<box3f*> d_temp(nStreams, nullptr);
    for (int i = 0; i < nStreams; ++i) {
        cudaMalloc((void**)&d_temp[i], maxPrims * sizeof(box3f));
    }
    
    Timer tm;
    tm.start();
    
    for (size_t idx = 0; idx < tasks.size(); ++idx) {
        int sid = idx % nStreams;
        auto& t = tasks[idx];
        
        // Copy to pre-allocated temp buffer (no malloc!)
        cudaMemcpyAsync(d_temp[sid], t.d_boxes, t.numPrims * sizeof(box3f),
                        cudaMemcpyDeviceToDevice, streams[sid]);
        
        cuBQL::DeviceMemoryResource memResource;
        cuBQL::gpuBuilder(t.bvh, d_temp[sid], t.numPrims, BuildConfig(), streams[sid], memResource);
    }
    
    for (auto s : streams) cudaStreamSynchronize(s);
    double ms = tm.elapsedMs();
    
    for (auto p : d_temp) cudaFree(p);
    for (auto s : streams) cudaStreamDestroy(s);
    
    return ms;
}

// ------------------------------------------------------------------
// Mode 4: Multi-stream with cudaMallocAsync (CUDA >= 11.2)
// ------------------------------------------------------------------
#if CUDART_VERSION >= 11020
double runMultiStreamAsyncMalloc(std::vector<BvhTask>& tasks, int nStreams) {
    std::vector<cudaStream_t> streams(nStreams);
    for (int i = 0; i < nStreams; ++i) cudaStreamCreate(&streams[i]);
    
    Timer tm;
    tm.start();
    
    for (size_t idx = 0; idx < tasks.size(); ++idx) {
        int sid = idx % nStreams;
        auto& t = tasks[idx];
        
        // ✅ cudaMallocAsync is stream-local
        box3f* d_temp;
        cudaMallocAsync((void**)&d_temp, t.numPrims * sizeof(box3f), streams[sid]);
        cudaMemcpyAsync(d_temp, t.d_boxes, t.numPrims * sizeof(box3f),
                        cudaMemcpyDeviceToDevice, streams[sid]);
        
        cuBQL::AsyncGpuMemoryResource memResource;
        cuBQL::gpuBuilder(t.bvh, d_temp, t.numPrims, BuildConfig(), streams[sid], memResource);
        
        cudaFreeAsync(d_temp, streams[sid]);  // ✅ stream-local free
    }
    
    for (auto s : streams) cudaStreamSynchronize(s);
    for (auto s : streams) cudaStreamDestroy(s);
    
    return tm.elapsedMs();
}
#else
double runMultiStreamAsyncMalloc(std::vector<BvhTask>&, int) {
    return -1.0;  // not supported
}
#endif

// ------------------------------------------------------------------
// Mode 5: Multi-thread
// ------------------------------------------------------------------
double runMultiThread(std::vector<BvhTask>& tasks, int nThreads) {
    std::atomic<size_t> taskIdx{0};
    Timer tm;
    tm.start();
    
    std::vector<std::thread> threads;
    for (int t = 0; t < nThreads; ++t) {
        threads.emplace_back([&]() {
            // cudaStream_t stream;
            // cudaStreamCreate(&stream);
            cuBQL::AsyncGpuMemoryResource memResource;
            
            while (true) {
                size_t idx = taskIdx.fetch_add(1);
                if (idx >= tasks.size()) break;
                
                auto& task = tasks[idx];
                cuBQL::gpuBuilder(task.bvh, task.d_boxes, task.numPrims,
                                  BuildConfig(), 0, memResource);
            }
            // cudaStreamSynchronize(stream);
            // cudaStreamDestroy(stream);
        });
    }
    
    for (auto& t : threads) t.join();
    
    return tm.elapsedMs();
}

// ------------------------------------------------------------------
// Mode 6: 每个线程创建一个流，使用这个流，不要用默认流
// (每个线程处理固定分块，显式创建并只使用该 stream)
// ------------------------------------------------------------------
double runMultiThreadOwnStream(std::vector<BvhTask>& tasks, int nThreads) {
    Timer tm;
    tm.start();
    
    std::vector<std::thread> threads;
    size_t chunk = (tasks.size() + nThreads - 1) / nThreads;
    
    for (int t = 0; t < nThreads; ++t) {
        size_t begin = t * chunk;
        size_t end = std::min(begin + chunk, tasks.size());
        if (begin >= end) continue;
        
        threads.emplace_back([&, begin, end]() {
            // 每个线程显式创建自己的 stream，绝不使用默认流
            cudaStream_t stream;
            cudaStreamCreate(&stream);
            cuBQL::AsyncGpuMemoryResource memResource;
            
            for (size_t idx = begin; idx < end; ++idx) {
                auto& task = tasks[idx];
                // 所有 CUDA 操作都绑定到这个 stream
                cuBQL::gpuBuilder(task.bvh, task.d_boxes, task.numPrims,
                                  BuildConfig(), stream, memResource);
            }
            
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        });
    }
    
    for (auto& t : threads) t.join();
    
    return tm.elapsedMs();
}

// ------------------------------------------------------------------
// Main
// ------------------------------------------------------------------
int main(int, char**) {
    const int numBVHs = 16000;
    const int numPrimsPerBVH = 5000;
    const int nStreams = 8;
    const int nThreads = 8;
    
    fmt::print("========================================\n");
    fmt::print("cuBQL Multi-Stream BVH Build Benchmark\n");
    fmt::print("========================================\n");
    fmt::print("BVHs:        {}\n", numBVHs);
    fmt::print("Prims/BVH:   {}\n", numPrimsPerBVH);
    fmt::print("Total prims: {}M\n", (numBVHs * numPrimsPerBVH) / 1000000);
    fmt::print("CUDA:        {}\n", CUDART_VERSION >= 11020 ? ">= 11.2 (Async malloc supported)" : "< 11.2");
    fmt::print("\n");
    
    // ------------------------------------------------------------------
    // Generate boxes on device
    // ------------------------------------------------------------------
    fmt::print("Generating {} random box arrays on device...\n", numBVHs);
    std::vector<BvhTask> tasks(numBVHs);
    for (int i = 0; i < numBVHs; ++i) {
        tasks[i].numPrims = numPrimsPerBVH;
        cudaMalloc((void**)&tasks[i].d_boxes, numPrimsPerBVH * sizeof(box3f));
        genRandomBoxes<<<divRoundUp(numPrimsPerBVH, 256), 256>>>(
            tasks[i].d_boxes, numPrimsPerBVH, i * 1234567u);
    }
    cudaDeviceSynchronize();
    fmt::print("Done.\n\n");
    
    // ------------------------------------------------------------------
    // Run benchmarks
    // ------------------------------------------------------------------
    std::vector<std::pair<std::string, double>> results;
    
    // Warmup
    fmt::print("Warming up...\n");
    {
        cudaStream_t s;
        cudaStreamCreate(&s);
        cuBQL::DeviceMemoryResource mem;
        bvh3f tmp;
        cuBQL::gpuBuilder(tmp, tasks[0].d_boxes, tasks[0].numPrims, BuildConfig(), s, mem);
        cudaStreamSynchronize(s);
        cuBQL::cuda::free(tmp, s, mem);
        cudaStreamDestroy(s);
    }
    fmt::print("Done.\n\n");
    
    // ------------------------------------------------------------------
    // Detailed Single-BVH Profiling
    // ------------------------------------------------------------------
    fmt::print("========================================\n");
    fmt::print("Detailed Single-BVH Build Profiling\n");
    fmt::print("========================================\n");
    {
        cudaStream_t s;
        cudaStreamCreate(&s);
        cuBQL::AsyncGpuMemoryResource mem;
        
        // --- 1. Total GPU time via CUDA events ---
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        const int numRuns = 100;
        float totalGpuTime = 0;
        float maxTime = 0, minTime = 1e10f;
        
        for (int i = 0; i < numRuns; ++i) {
            if (tasks[0].bvh.nodes) cuBQL::cuda::free(tasks[0].bvh);
            tasks[0].bvh = {};
            
            cudaEventRecord(start, s);
            cuBQL::gpuBuilder(tasks[0].bvh, tasks[0].d_boxes, tasks[0].numPrims,
                              BuildConfig(), s, mem);
            cudaEventRecord(stop, s);
            cudaEventSynchronize(stop);
            
            float ms = 0;
            cudaEventElapsedTime(&ms, start, stop);
            totalGpuTime += ms;
            maxTime = std::max(maxTime, ms);
            minTime = std::min(minTime, ms);
        }
        
        fmt::print("CUDA Event Timing ({} runs):\n", numRuns);
        fmt::print("  Average: {:.3f} ms\n", totalGpuTime / numRuns);
        fmt::print("  Min:     {:.3f} ms\n", minTime);
        fmt::print("  Max:     {:.3f} ms\n", maxTime);
        fmt::print("  Total:   {:.2f} ms\n", totalGpuTime);
        fmt::print("  Per-prim: {:.3f} us\n\n",
                   (totalGpuTime / numRuns * 1000.0f) / numPrimsPerBVH);
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        // --- 2. Breakdown: init + loop iterations + sort + write ---
        // We can estimate iteration count from the resulting tree
        fmt::print("BVH Statistics (last build):\n");
        fmt::print("  Num nodes: {}\n", tasks[0].bvh.numNodes);
        fmt::print("  Num prims: {}\n", tasks[0].bvh.numPrims);
        fmt::print("  Avg leaf size: {:.1f}\n",
                   float(tasks[0].bvh.numPrims) / float(tasks[0].bvh.numNodes));
        
        // Estimate tree depth from node count
        // For a binary tree: numNodes ≈ 2*numLeafNodes - 1, depth ≈ log2(numNodes)
        float estimatedDepth = std::log2(float(tasks[0].bvh.numNodes));
        fmt::print("  Est. tree depth: {:.1f}\n", estimatedDepth);
        fmt::print("  Iterations in build loop: ~{}\n", (int)(estimatedDepth + 0.5f));
        
        // Time per iteration (very rough estimate)
        float avgTime = totalGpuTime / numRuns;
        fmt::print("  Avg time per iteration: ~{:.3f} ms\n\n",
                   avgTime / estimatedDepth);
        
        // --- 3. CPU vs GPU time comparison ---
        Timer cpuTm;
        cpuTm.start();
        for (int i = 0; i < numRuns; ++i) {
            if (tasks[0].bvh.nodes) cuBQL::cuda::free(tasks[0].bvh);
            tasks[0].bvh = {};
            cuBQL::gpuBuilder(tasks[0].bvh, tasks[0].d_boxes, tasks[0].numPrims,
                              BuildConfig(), s, mem);
        }
        cudaStreamSynchronize(s);
        double cpuMs = cpuTm.elapsedMs();
        
        fmt::print("CPU Wall Time vs GPU Time:\n");
        fmt::print("  CPU wall ({} runs): {:.2f} ms\n", numRuns, cpuMs);
        fmt::print("  GPU event ({} runs): {:.2f} ms\n", numRuns, totalGpuTime);
        fmt::print("  Overhead ratio: {:.2f}x\n\n", cpuMs / totalGpuTime);
        
        if (tasks[0].bvh.nodes) cuBQL::cuda::free(tasks[0].bvh);
        tasks[0].bvh = {};
        cudaStreamDestroy(s);
    }
    fmt::print("========================================\n\n");
    
    // Mode 1: Sequential
    fmt::print("[1/7] Sequential single stream...\n");
    nvtxRangePushA("Mode1_Sequential");
    {
        // Reset BVHs
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        cudaStream_t s;
        cudaStreamCreate(&s);
        double ms = runSequential(tasks, s);
        results.emplace_back("Mode1: Sequential (1 stream)", ms);
        fmt::print("      Time: {:.2f} ms\n\n", ms);
        cudaStreamDestroy(s);
    }
    nvtxRangePop();
    
    // Mode 2: Multi-stream with cudaMalloc inside loop
    fmt::print("[2/7] Multi-stream + cudaMalloc inside loop...\n");
    nvtxRangePushA("Mode2_MultiStreamMalloc");
    {
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        double ms = runMultiStreamWithMalloc(tasks, nStreams);
        results.emplace_back(fmt::format("Mode2: Multi-stream + cudaMalloc ({} streams)", nStreams), ms);
        fmt::print("      Time: {:.2f} ms\n\n", ms);
    }
    nvtxRangePop();
    
    // Mode 3: Multi-stream with pre-allocated pool
    fmt::print("[3/7] Multi-stream + pre-allocated pool...\n");
    nvtxRangePushA("Mode3_MultiStreamPrealloc");
    {
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        double ms = runMultiStreamPrealloc(tasks, nStreams);
        results.emplace_back(fmt::format("Mode3: Multi-stream + prealloc ({} streams)", nStreams), ms);
        fmt::print("      Time: {:.2f} ms\n\n", ms);
    }
    nvtxRangePop();
    
    // Mode 4: Multi-stream with cudaMallocAsync
    fmt::print("[4/7] Multi-stream + cudaMallocAsync...\n");
    nvtxRangePushA("Mode4_MultiStreamAsyncMalloc");
    {
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        double ms = runMultiStreamAsyncMalloc(tasks, nStreams);
        if (ms < 0) {
            fmt::print("      Skipped (CUDA < 11.2)\n\n");
            results.emplace_back(fmt::format("Mode4: Multi-stream + asyncMalloc ({} streams)", nStreams), 0.0);
        } else {
            results.emplace_back(fmt::format("Mode4: Multi-stream + asyncMalloc ({} streams)", nStreams), ms);
            fmt::print("      Time: {:.2f} ms\n\n", ms);
        }
    }
    nvtxRangePop();
    
    // Mode 5: Multi-thread
    fmt::print("[5/7] Multi-thread ({} threads, each with stream)...\n", nThreads);
    nvtxRangePushA("Mode5_MultiThread");
    {
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        double ms = runMultiThread(tasks, nThreads);
        results.emplace_back(fmt::format("Mode5: Multi-thread ({} threads)", nThreads), ms);
        fmt::print("      Time: {:.2f} ms\n\n", ms);
    }
    nvtxRangePop();
    
    // Mode 6: 每个线程创建一个流，使用这个流，不要用默认流
    fmt::print("[6/7] Multi-thread ({} threads, each creates its own stream)...\n", nThreads);
    nvtxRangePushA("Mode6_MultiThreadOwnStream");
    {
        for (auto& t : tasks) {
            if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
            t.bvh = {};
        }
        double ms = runMultiThreadOwnStream(tasks, nThreads);
        results.emplace_back(fmt::format("Mode6: Multi-thread own stream ({} threads)", nThreads), ms);
        fmt::print("      Time: {:.2f} ms\n\n", ms);
    }
    nvtxRangePop();
    
    // ------------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------------
    fmt::print("========================================\n");
    fmt::print("Summary (sorted by speed)\n");
    fmt::print("========================================\n");
    
    // Sort by time ascending
    std::sort(results.begin(), results.end(),
              [](auto& a, auto& b) { return a.second < b.second && a.second > 0; });
    
    double baseline = -1;
    for (auto& [name, ms] : results) {
        if (baseline < 0) baseline = ms;
        if (ms <= 0) {
            fmt::print("{:50s}  --\n", name);
        } else {
            double speedup = baseline / ms;
            fmt::print("{:50s}  {:8.2f} ms  ({:.2f}x)\n", name, ms, speedup);
        }
    }
    fmt::print("========================================\n");
    
    // Cleanup
    for (auto& t : tasks) {
        if (t.bvh.nodes) cuBQL::cuda::free(t.bvh);
        if (t.d_boxes) cudaFree(t.d_boxes);
    }
    
    return 0;
}
