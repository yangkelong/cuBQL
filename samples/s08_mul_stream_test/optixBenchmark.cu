// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <utility>
#include <thread>
#include <atomic>

// Simple box structure
struct box3f {
    float lower[3];
    float upper[3];
};

#define OPTIX_CHECK(call)                                                      \
    do {                                                                       \
        OptixResult result = call;                                             \
        if (result != OPTIX_SUCCESS) {                                         \
            std::cerr << "OptiX error " << result << " at " << __FILE__ << ":" \
                      << __LINE__ << std::endl;                                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

inline int divRoundUp(int a, int b) { return (a + b - 1) / b; }

__global__ void genRandomBoxes(box3f* boxes, int numBoxes, unsigned int seed)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numBoxes) return;

    unsigned int s = seed + idx * 1234567u;
    s = s * 1103515245u + 12345u;
    float cx = (s & 0xFFFF) / 65535.0f * 1000.0f;
    s = s * 1103515245u + 12345u;
    float cy = (s & 0xFFFF) / 65535.0f * 1000.0f;
    s = s * 1103515245u + 12345u;
    float cz = (s & 0xFFFF) / 65535.0f * 1000.0f;
    s = s * 1103515245u + 12345u;
    float ex = (s & 0xFFFF) / 65535.0f * 10.0f;
    s = s * 1103515245u + 12345u;
    float ey = (s & 0xFFFF) / 65535.0f * 10.0f;
    s = s * 1103515245u + 12345u;
    float ez = (s & 0xFFFF) / 65535.0f * 10.0f;

    boxes[idx].lower[0] = cx - ex * 0.5f;
    boxes[idx].lower[1] = cy - ey * 0.5f;
    boxes[idx].lower[2] = cz - ez * 0.5f;
    boxes[idx].upper[0] = cx + ex * 0.5f;
    boxes[idx].upper[1] = cy + ey * 0.5f;
    boxes[idx].upper[2] = cz + ez * 0.5f;
}

__global__ void convertToOptixAabb(const box3f* boxes, OptixAabb* aabbs, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    aabbs[i].minX = boxes[i].lower[0];
    aabbs[i].minY = boxes[i].lower[1];
    aabbs[i].minZ = boxes[i].lower[2];
    aabbs[i].maxX = boxes[i].upper[0];
    aabbs[i].maxY = boxes[i].upper[1];
    aabbs[i].maxZ = boxes[i].upper[2];
}

int main(int, char**)
{
    // ======================================================================
    // 1. Setup
    // ======================================================================
    const int numGASes = 16000;
    const int numPrimsPerGAS = 5000;

    std::cout << "========================================\n";
    std::cout << "OptiX GAS Build Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "GASes:       " << numGASes << "\n";
    std::cout << "Prims/GAS:   " << numPrimsPerGAS << "\n";
    std::cout << "Total prims: " << (numGASes * numPrimsPerGAS) / 1000000 << "M\n\n";

    // ======================================================================
    // 2. Generate test data (same as cuBQL sample)
    // ======================================================================
    std::cout << "Generating " << numGASes << " random box arrays on device...\n";
    struct Task { box3f* d_boxes; int numPrims; };
    std::vector<Task> tasks(numGASes);
    for (int i = 0; i < numGASes; ++i) {
        tasks[i].numPrims = numPrimsPerGAS;
        cudaMalloc((void**)&tasks[i].d_boxes, numPrimsPerGAS * sizeof(box3f));
        genRandomBoxes<<<divRoundUp(numPrimsPerGAS, 256), 256>>>(
            tasks[i].d_boxes, numPrimsPerGAS, i * 1234567u);
    }
    cudaDeviceSynchronize();
    std::cout << "Done.\n\n";

    // Convert all to OptixAabb
    std::vector<OptixAabb*> d_aabbs(numGASes);
    for (int i = 0; i < numGASes; ++i) {
        cudaMalloc((void**)&d_aabbs[i], numPrimsPerGAS * sizeof(OptixAabb));
        convertToOptixAabb<<<divRoundUp(numPrimsPerGAS, 256), 256>>>(
            tasks[i].d_boxes, d_aabbs[i], numPrimsPerGAS);
    }
    cudaDeviceSynchronize();

    // ======================================================================
    // 3. Initialize OptiX and create context
    // ======================================================================
    cudaFree(0);  // Initialize CUDA runtime before OptiX
    OPTIX_CHECK(optixInit());

    CUcontext cuCtx;
    cuCtxGetCurrent(&cuCtx);

    OptixDeviceContextOptions ctxOptions = {};
    OptixDeviceContext context;
    OPTIX_CHECK(optixDeviceContextCreate(cuCtx, &ctxOptions, &context));

    // ======================================================================
    // 4. Warmup: build 1 GAS to estimate memory
    // ======================================================================
    std::cout << "Warmup...\n";
    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_NONE;
    accel_options.operation  = OPTIX_BUILD_OPERATION_BUILD;

    uint32_t geom_flags = OPTIX_GEOMETRY_FLAG_NONE;
    OptixBuildInput warmup_input = {};
    warmup_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    warmup_input.customPrimitiveArray.aabbBuffers   = (const CUdeviceptr*)&d_aabbs[0];
    warmup_input.customPrimitiveArray.numPrimitives = numPrimsPerGAS;
    warmup_input.customPrimitiveArray.flags         = &geom_flags;
    warmup_input.customPrimitiveArray.numSbtRecords = 1;

    OptixAccelBufferSizes warmup_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context, &accel_options, &warmup_input, 1, &warmup_sizes));

    std::cout << "  Single GAS tempSize:   " << warmup_sizes.tempSizeInBytes << " bytes\n";
    std::cout << "  Single GAS outputSize: " << warmup_sizes.outputSizeInBytes << " bytes\n";
    float totalOutputGB = (float)warmup_sizes.outputSizeInBytes * numGASes / 1e9f;
    std::cout << "  16000 GAS total output: " << totalOutputGB << " GB\n";

    // Actually build the warmup GAS
    CUdeviceptr d_temp, d_output;
    cudaMalloc((void**)&d_temp, warmup_sizes.tempSizeInBytes);
    cudaMalloc((void**)&d_output, warmup_sizes.outputSizeInBytes);
    OptixTraversableHandle warmup_handle;
    OPTIX_CHECK(optixAccelBuild(context, 0, &accel_options, &warmup_input, 1,
                                d_temp, warmup_sizes.tempSizeInBytes,
                                d_output, warmup_sizes.outputSizeInBytes,
                                &warmup_handle, nullptr, 0));
    cudaDeviceSynchronize();
    cudaFree((void*)d_temp);
    // Keep d_output alive (we said we'd retain them)
    std::cout << "Done.\n\n";

    // ======================================================================
    // 5. Precompute sizes for all GASes
    // ======================================================================
    std::cout << "Precompute sizes for all GASes...\n";
    std::vector<OptixBuildInput> buildInputs(numGASes);
    std::vector<OptixAccelBufferSizes> bufferSizes(numGASes);
    for (int i = 0; i < numGASes; ++i) {
        buildInputs[i].type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        buildInputs[i].customPrimitiveArray.aabbBuffers   = (const CUdeviceptr*)&d_aabbs[i];
        buildInputs[i].customPrimitiveArray.numPrimitives = numPrimsPerGAS;
        buildInputs[i].customPrimitiveArray.flags         = &geom_flags;
        buildInputs[i].customPrimitiveArray.numSbtRecords = 1;
        optixAccelComputeMemoryUsage(context, &accel_options, &buildInputs[i], 1, &bufferSizes[i]);
    }
    std::cout << "Done.\n\n";

    // ======================================================================
    // 6. Mode 1: Serial build (one-by-one, independent alloc)
    // ======================================================================
    std::cout << "[Mode 1] Serial build (one-by-one)...\n";
    std::vector<OptixTraversableHandle> handles(numGASes);
    std::vector<CUdeviceptr> d_outputs(numGASes, 0);
    std::vector<CUdeviceptr> d_temps(numGASes, 0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, stream);
    for (int i = 0; i < numGASes; ++i) {
        cudaMallocAsync((void**)&d_temps[i], bufferSizes[i].tempSizeInBytes, stream);
        cudaMallocAsync((void**)&d_outputs[i], bufferSizes[i].outputSizeInBytes, stream);
        optixAccelBuild(context, stream, &accel_options, &buildInputs[i], 1,
                        d_temps[i], bufferSizes[i].tempSizeInBytes,
                        d_outputs[i], bufferSizes[i].outputSizeInBytes,
                        &handles[i], nullptr, 0);
    }
    cudaEventRecord(stop, stream);
    cudaStreamSynchronize(stream);

    float serialMs = 0.0f;
    cudaEventElapsedTime(&serialMs, start, stop);

    size_t totalOutputBytes = 0;
    for (auto& s : bufferSizes) totalOutputBytes += s.outputSizeInBytes;

    std::cout << "  Total time: " << serialMs << " ms\n";
    std::cout << "  Per GAS:    " << (serialMs / numGASes) << " ms\n";
    std::cout << "  Per prim:   " << (serialMs * 1000.0f / numGASes / numPrimsPerGAS) << " us\n";

    // ======================================================================
    // 7. Mode 2: Batch build (Scene::buildMeshAccels style)
    // ======================================================================
    std::cout << "\n[Mode 2] Batch build (Scene::buildMeshAccels style)...\n";

    // Free previous temp buffers but keep output
    for (int i = 0; i < numGASes; ++i) {
        if (d_temps[i]) cudaFreeAsync((void*)d_temps[i], stream);
        d_temps[i] = 0;
    }
    cudaStreamSynchronize(stream);

    // Create sorted list (index, outputSize) - largest first
    std::vector<std::pair<size_t, int>> sorted;
    sorted.reserve(numGASes);
    for (int i = 0; i < numGASes; ++i)
        sorted.emplace_back(bufferSizes[i].outputSizeInBytes, i);
    std::sort(sorted.begin(), sorted.end(), 
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Batch parameters
    const float compactionRatio = 0.7f;
    const size_t additionalAvailableMemory = 2ULL * 1024 * 1024 * 1024; // 2GB extra
    size_t totalTempOutputSize = 0;
    for (auto& s : bufferSizes) totalTempOutputSize += s.outputSizeInBytes;

    std::vector<OptixTraversableHandle> batchHandles(numGASes);
    std::vector<CUdeviceptr> batchOutputs(numGASes, 0);
    std::vector<CUdeviceptr> batchTemps(numGASes, 0);

    cudaEventRecord(start, stream);

    size_t processed = 0;
    int batchCount = 0;
    while (processed < numGASes) {
        size_t remainingEstimatedTotalOutputSize =
            (size_t)((totalTempOutputSize - processed * bufferSizes[sorted[0].second].outputSizeInBytes) * compactionRatio);
        size_t availableMemPoolSize = remainingEstimatedTotalOutputSize + additionalAvailableMemory;

        // Select GASes for this batch
        size_t batchBuildOutputRequirement = 0;
        size_t batchBuildMaxTempRequirement = 0;
        size_t batchBuildCompactedRequirement = 0;
        size_t batchNGASes = 0;

        for (size_t idx = processed; idx < numGASes; ++idx) {
            int gasIdx = sorted[idx].second;
            batchBuildOutputRequirement += bufferSizes[gasIdx].outputSizeInBytes;
            batchBuildCompactedRequirement += (size_t)(bufferSizes[gasIdx].outputSizeInBytes * compactionRatio);
            batchBuildOutputRequirement += 8ULL;
            batchBuildOutputRequirement = ((batchBuildOutputRequirement + 255) / 256) * 256;
            batchBuildMaxTempRequirement = std::max(batchBuildMaxTempRequirement, bufferSizes[gasIdx].tempSizeInBytes);
            batchNGASes++;
            if ((batchBuildOutputRequirement + batchBuildMaxTempRequirement + batchBuildCompactedRequirement) > availableMemPoolSize)
                break;
        }

        if (batchNGASes == 0) batchNGASes = 1; // Ensure forward progress

        // Allocate shared temp buffer for this batch
        CUdeviceptr d_batchTemp;
        cudaMallocAsync((void**)&d_batchTemp, batchBuildMaxTempRequirement, stream);

        // Build all GASes in this batch
        for (size_t idx = processed; idx < processed + batchNGASes; ++idx) {
            int gasIdx = sorted[idx].second;
            cudaMallocAsync((void**)&batchOutputs[gasIdx], bufferSizes[gasIdx].outputSizeInBytes, stream);
            cudaMallocAsync((void**)&batchTemps[gasIdx], bufferSizes[gasIdx].tempSizeInBytes, stream);
            optixAccelBuild(context, stream, &accel_options, &buildInputs[gasIdx], 1,
                            d_batchTemp, bufferSizes[gasIdx].tempSizeInBytes,
                            batchOutputs[gasIdx], bufferSizes[gasIdx].outputSizeInBytes,
                            &batchHandles[gasIdx], nullptr, 0);
        }

        // Free shared temp buffer
        cudaFreeAsync((void*)d_batchTemp, stream);

        processed += batchNGASes;
        batchCount++;
    }

    cudaEventRecord(stop, stream);
    cudaStreamSynchronize(stream);

    float batchMs = 0.0f;
    cudaEventElapsedTime(&batchMs, start, stop);

    std::cout << "  Batches:    " << batchCount << "\n";
    std::cout << "  Total time: " << batchMs << " ms\n";
    std::cout << "  Per GAS:    " << (batchMs / numGASes) << " ms\n";
    std::cout << "  Per prim:   " << (batchMs * 1000.0f / numGASes / numPrimsPerGAS) << " us\n";
    std::cout << "  Speedup vs serial: " << (serialMs / batchMs) << "x\n";

    // ======================================================================
    // Mode 3: Multi-thread (8 threads, each with own stream)
    // ======================================================================
    std::cout << "\n[Mode 3] Multi-thread (8 threads, each with stream)...\n";

    const int nThreads = 8;
    std::vector<std::thread> threads;
    std::vector<cudaStream_t> threadStreams(nThreads);
    for (int t = 0; t < nThreads; ++t) cudaStreamCreate(&threadStreams[t]);

    std::vector<OptixTraversableHandle> mtHandles(numGASes);
    std::vector<CUdeviceptr> mtOutputs(numGASes, 0);
    std::vector<CUdeviceptr> mtTemps(numGASes, 0);

    cudaEventRecord(start, 0);

    size_t chunk = (numGASes + nThreads - 1) / nThreads;
    for (int t = 0; t < nThreads; ++t) {
        size_t begin = t * chunk;
        size_t end = std::min(begin + chunk, (size_t)numGASes);
        if (begin >= end) continue;

        threads.emplace_back([&, begin, end, t]() {
            cudaStream_t s = threadStreams[t];
            for (size_t i = begin; i < end; ++i) {
                cudaMallocAsync((void**)&mtTemps[i], bufferSizes[i].tempSizeInBytes, s);
                cudaMallocAsync((void**)&mtOutputs[i], bufferSizes[i].outputSizeInBytes, s);
                optixAccelBuild(context, s, &accel_options, &buildInputs[i], 1,
                                mtTemps[i], bufferSizes[i].tempSizeInBytes,
                                mtOutputs[i], bufferSizes[i].outputSizeInBytes,
                                &mtHandles[i], nullptr, 0);
            }
            cudaStreamSynchronize(s);
        });
    }

    for (auto& th : threads) th.join();

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float mtMs = 0.0f;
    cudaEventElapsedTime(&mtMs, start, stop);

    std::cout << "  Total time: " << mtMs << " ms\n";
    std::cout << "  Per GAS:    " << (mtMs / numGASes) << " ms\n";
    std::cout << "  Per prim:   " << (mtMs * 1000.0f / numGASes / numPrimsPerGAS) << " us\n";
    std::cout << "  Speedup vs serial: " << (serialMs / mtMs) << "x\n";

    // ======================================================================
    // Summary
    // ======================================================================
    std::cout << "\n========================================\n";
    std::cout << "OptiX GAS Build Results\n";
    std::cout << "========================================\n";
    std::cout << "Mode 1 (Serial):     " << serialMs << " ms\n";
    std::cout << "Mode 2 (Batch):      " << batchMs  << " ms\n";
    std::cout << "Mode 3 (Multi-thrd): " << mtMs     << " ms\n";
    std::cout << "Speedup (vs serial): " << (serialMs / mtMs) << "x\n";
    std::cout << "Total retained:      " << (float)totalOutputBytes / 1e9f << " GB\n";
    std::cout << "========================================\n";

    // ======================================================================
    // 7. Cleanup
    // ======================================================================
    for (int i = 0; i < numGASes; ++i) {
        if (d_temps[i]) cudaFreeAsync((void*)d_temps[i], stream);
        if (mtTemps[i]) cudaFreeAsync((void*)mtTemps[i], stream);
    }
    cudaStreamSynchronize(stream);
    for (int t = 0; t < nThreads; ++t) cudaStreamSynchronize(threadStreams[t]);

    for (int i = 0; i < numGASes; ++i) {
        if (d_outputs[i]) cudaFree((void*)d_outputs[i]);
        if (batchOutputs[i]) cudaFree((void*)batchOutputs[i]);
        if (mtOutputs[i]) cudaFree((void*)mtOutputs[i]);
        if (d_aabbs[i]) cudaFree((void*)d_aabbs[i]);
        if (tasks[i].d_boxes) cudaFree((void*)tasks[i].d_boxes);
    }

    optixDeviceContextDestroy(context);
    cudaStreamDestroy(stream);
    for (int t = 0; t < nThreads; ++t) cudaStreamDestroy(threadStreams[t]);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
