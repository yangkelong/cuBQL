# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(fmt REQUIRED)

# cuBQL benchmark
add_executable(sample08_mulStreamTest
  mulStreamTest.cu
  )
target_compile_options(sample08_mulStreamTest
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
  )
target_link_libraries(sample08_mulStreamTest
  cuBQL_cuda_float3
  cuBQL_samples_common
  fmt::fmt
  nvToolsExt
  )

# OptiX benchmark (optional, requires OptiX SDK)
set(OptiX_ROOT "/home/yangkl/workspace/CUDA/optix-sdk-8.0.0")
if(EXISTS ${OptiX_ROOT}/include/optix.h)
  add_executable(sample08_optixTest
    optixBenchmark.cu
    )
  target_include_directories(sample08_optixTest
    PRIVATE
    ${OptiX_ROOT}/include
    )
  target_link_libraries(sample08_optixTest
    PRIVATE
    cuda
    /usr/lib/x86_64-linux-gnu/libnvoptix.so.1
    )
  target_compile_options(sample08_optixTest
    PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
    )
  message(STATUS "OptiX benchmark enabled: ${OptiX_ROOT}")
else()
  message(WARNING "OptiX SDK not found at ${OptiX_ROOT}, skipping optix benchmark")
endif()
