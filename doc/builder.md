# cuBQL Builder 模块详解

本文档介绍 cuBQL 的 BVH 构建（builder）模块，涵盖 CUDA GPU、CPU 串行和 OpenMP 三种构建后端。

---

## 目录结构

```
cuBQL/builder/
├── cpu.h              # CPU builder 入口
├── cpu/               # CPU builder 实现
│   ├── instantiate_builders.cpp
│   └── spatialMedian.h
├── cuda.h             # CUDA builder 入口 + 内存资源定义
├── cuda/              # CUDA builder 实现
│   ├── builder_common.h      # 公共宏、原子操作、编码函数
│   ├── elh_builder.h         # Edge-Length Heuristic builder
│   ├── gpu_builder.h         # gpuBuilder() 主入口
│   ├── instantiate_builders.cu   # 显式实例化文件
│   ├── profiling_helper.h
│   ├── radix.h               # Radix sort 相关
│   ├── rebinMortonBuilder.h  # Rebinning Morton builder
│   ├── refit.h / refit_aggregate.h  # BVH refit
│   ├── sah_builder.h         # SAH builder
│   ├── sm_builder.h          # Spatial Median builder
│   └── wide_gpu_builder.h    # Wide BVH builder
├── omp.h              # OpenMP builder 入口
└── omp/               # OpenMP builder 实现
    ├── AtomicBox.h
    ├── common.h
    ├── refit.h
    ├── sort.h
    └── spatialMedian.h
```

---

## 1. 构建方法（BuildConfig）

`BuildConfig` 结构体控制构建行为，位于 `cuBQL/bvh.h`：

```cpp
struct BuildConfig {
    enum BuildMethod {
        SPATIAL_MEDIAN = 0,   // 默认：自适应空间二分
        SAH,                  // 表面积启发式（质量高、构建慢）
        ELH                   // 边长启发式（实验性）
    };
    
    int maxAllowedLeafSize = 1 << 15;   // 叶子最大 primitive 数
    int makeLeafThreshold = 0;           // 强制成叶的阈值（0=自动）
    BuildMethod buildMethod = SPATIAL_MEDIAN;
};
```

### 三种构建方法对比

| 方法 | 速度 | BVH 质量 | 适用场景 |
|------|------|----------|----------|
| **Spatial Median** | 最快 | 一般 | 大规模数据、快速预览 |
| **SAH** | 慢 5-10x | 最优 | 光线追踪、性能敏感遍历 |
| **ELH** | 中等 | 中等 | kNN 查询、非光线追踪场景 |

---

## 2. CUDA GPU Builder

### 2.1 主入口：`gpuBuilder()`

```cpp
// cuBQL/builder/cuda/gpu_builder.h
template<typename T, int D>
void gpuBuilder(BinaryBVH<T,D>    &bvh,
                const box_t<T,D>  *boxes,
                uint32_t           numBoxes,
                BuildConfig        buildConfig,
                cudaStream_t       s,
                GpuMemoryResource &memResource);
```

**参数说明：**
- `bvh`：输出 BVH 结构（内部 nodes + primIDs 由 builder 分配）
- `boxes`：device 上的 bounding box 数组
- `numBoxes`：primitive 数量
- `buildConfig`：构建配置
- `s`：CUDA stream（可传入非默认流实现多流并行）
- `memResource`：内存资源分配器（见 2.2 节）

**注意：** `gpuBuilder` 内部会先调用 `GetDevice(&devID)` 获取当前设备，因此传入的 stream 必须已绑定到正确 GPU。

### 2.2 内存资源（Memory Resource）

`cuBQL/builder/cuda.h` 定义了三种内存资源：

#### `DeviceMemoryResource`（默认，同步分配）

```cpp
cuBQL::DeviceMemoryResource mem;
cuBQL::gpuBuilder(bvh, boxes, n, config, stream, mem);
```

- 内部使用 `cudaMalloc` / `cudaFree`
- **每次 alloc/free 都会隐式触发 `cudaDeviceSynchronize`**
- 多 stream 并行时，一个 stream 的分配会阻塞所有其他 stream

#### `AsyncGpuMemoryResource`（推荐，异步分配）

```cpp
cuBQL::AsyncGpuMemoryResource mem;
cuBQL::gpuBuilder(bvh, boxes, n, config, stream, mem);
```

- 内部使用 `cudaMallocAsync` / `cudaFreeAsync`（CUDA >= 11.2）
- **stream-local 分配，不阻塞其他 stream**
- 多 stream 并行构建大量小 BVH 时必需
- ⚠️ **陷阱**：内存分配到传入的 stream 关联的 GPU，不是 `cudaSetDevice` 设置的设备

#### `ManagedMemMemoryResource`（统一内存）

```cpp
cuBQL::ManagedMemMemoryResource mem;
```

- 使用 `cudaMallocManaged`
- 适合 CPU/GPU 共享访问场景
- 每次 alloc/free 前后都会 `cudaStreamSynchronize`

### 2.3 构建流程

`gpuBuilder` 内部执行以下阶段（以 Spatial Median 为例）：

1. **Morton 码计算**：每个 primitive 计算 3D Morton code
2. **Radix Sort**：按 Morton code 排序 primitive
3. **层次构建**：自顶向下递归分割，生成 BVH 节点
4. **Refit**：自下而上重新计算每个节点的 bounding box

内部 kernel 发射次数（近似）：
- Spatial Median：~7 次 alloc + ~7 次 free + 12-15 个 kernel
- SAH：更多中间步骤，kernel 数量翻倍

> **说明**：下面逐行解读的是 **Spatial Median builder** 的 `build()` 函数，位于
> `cuBQL/builder/cuda/sm_builder.h:415`
> （SAH builder 和 ELH builder 的内部流程不同，入口都在 `gpu_builder.h`，但实现分别在 `sah_builder.h` 和 `elh_builder.h`）

#### `build()` 函数详细流程

```cpp
// 文件：cuBQL/builder/cuda/sm_builder.h:415
template<typename T, int D>
void build(BinaryBVH<T,D>    &bvh,
           const box_t<T,D>  *boxes,
           int                numPrims,
           BuildConfig        buildConfig,
           cudaStream_t       s,
           GpuMemoryResource &memResource)
```

该函数实现 **LBVH (Linear BVH)** 风格的构建，核心思想是：先按 Morton code 排序，再在排序后的序列上自顶向下构建层次结构。

**阶段 1：临时内存分配（4 次 alloc）**

```cpp
_ALLOC(tempNodes,  2*numPrims, s, memResource);   // 临时节点数组
_ALLOC(nodeStates, 2*numPrims, s, memResource);   // 节点状态数组
_ALLOC(primStates, numPrims,   s, memResource);   // primitive 状态数组
_ALLOC(buildState, 1,          s, memResource);   // 全局构建状态
```

- `tempNodes`：每个 BVH 节点一个 `TempNode`，包含边界框、子节点索引、primitive 偏移/数量
- `nodeStates`：每个节点的当前状态（`OPEN_BRANCH` / `OPEN_NODE` / `DONE_NODE`）
- `primStates`：每个 primitive 的状态，编码为 `uint64_t`（高 32 位 = 节点 ID，低 32 位 = Morton code）
- `buildState`：全局计数器（当前节点数、下一个空闲节点索引）

**阶段 2：初始化（2 个 kernel）**

- `initState`：初始化 `buildState`（`numNodes=1`，即只有根节点），将根节点标记为 `OPEN_BRANCH`
- `initPrims`：遍历所有 primitive，计算每个 box 的 centroid，映射到单位立方体，生成 30-bit Morton code，写入 `primStates`

> Morton code 生成：将 3D 空间坐标 interleave，使得空间相近的 primitive 在排序后相邻

**阶段 3：迭代构建（主循环）**

```
while (numNodes != numDone) {
    // 1. Host 下载 numNodes，判断是否完成
    cudaMemcpyAsync(&numNodes, &buildState->numNodes, ...);
    if (numNodes == numDone) break;
    cudaEventSynchronize(...);
    
    // 2. selectSplits kernel：为每个新节点选择分割维度
    selectSplits<<<...>>>(buildState, nodeStates, tempNodes, numNodes, buildConfig);
    
    // 3. updatePrims kernel：将 primitive 分配到新的子节点
    updatePrims<<<...>>>(nodeStates, tempNodes, primStates, boxes, numPrims, numDone);
    
    numDone = numNodes;
}
```

**`selectSplits` 做了什么：**
- 遍历所有状态为 `OPEN_BRANCH` 的节点
- 计算该节点内所有 primitive 的 centroid bounding box
- 选择最长轴（x/y/z）作为分割维度
- 如果节点内 primitive 数 ≤ `makeLeafThreshold`，标记为 `DONE_NODE`（叶子）
- 否则，在 `tempNodes` 中分配两个子节点，标记当前节点为 `OPEN_NODE`（内部节点），子节点为 `OPEN_BRANCH`
- 原子递增 `buildState->numNodes`

**`updatePrims` 做了什么：**
- 每个线程处理一个 primitive
- 根据该 primitive 的 centroid，判断它属于当前节点的左子节点还是右子节点
- 更新 `primStates` 中该 primitive 的节点 ID（高 32 位）
- 更新节点的 bounding box（原子 min/max）

**循环内的同步：`cudaEventRecord` + `cudaEventSynchronize`**

主循环中有两行关键同步：

```cpp
cudaEventRecord(stateDownloadedEvent, s);      // 在 stream s 上记录事件
cudaEventSynchronize(stateDownloadedEvent);     // CPU 阻塞等待该事件完成
```

**作用**：`cudaMemcpyAsync(&numNodes, ...)` 是异步拷贝，CPU 必须确保拷贝完成后才能读取 `numNodes`。事件同步就是为此存在的——先记录事件，再等待事件，保证 `numNodes` 里已经是 GPU 更新后的最新值。

**影响：性能瓶颈。**

这是 **CPU-GPU 交互延迟的主要来源**：
- 每轮迭代都有一次 `cudaEventSynchronize` → CPU 阻塞等待 GPU 完成当前轮的所有 kernel
- 12 轮迭代 = CPU 空闲等待 12 次
- 这就是单线程顺序提交（Mode 4）比多线程（Mode 5/6）慢的核心原因之一——单线程时 CPU 只能串行等 12 次，而 8 个线程各自独立等自己的 12 次，互不干扰

**为什么必须同步？**

LBVH 构建是数据依赖的迭代过程，轮数不确定（取决于数据分布导致节点何时不再分裂）。CPU 必须拿到最新的 `numNodes` 才能：
1. 判断是否结束循环（`numNodes == numDone`）
2. 为下一轮 `selectSplits` 和 `updatePrims` 提供正确的节点数量参数

> **能否消除？** 很难。除非预分配最大节点数并固定轮数（浪费内存），或使用条件 CUDA Graph（需 SM 90+，4090 不支持）。因此多线程方案（每线程独立构建）是 4090 上的最优解。

**迭代次数**：通常为 `O(log N)` 次，对于 5000 prims 约 10-15 轮。每轮处理当前层所有节点，本质是 **level-by-level BFS 构建**。

**阶段 4：Radix Sort（2 次 CUB 调用）**

```cpp
// 第一次：探测所需临时内存大小
cub::DeviceRadixSort::SortKeys(..., temp_storage_bytes, ...);
_ALLOC(d_temp_storage, temp_storage_bytes, s, memResource);

// 第二次：实际排序
cub::DeviceRadixSort::SortKeys(..., d_temp_storage, ...);
_FREE(d_temp_storage, s, memResource);
```

- 按 `primStates`（高 32 位 = 节点 ID，低 32 位 = Morton code）排序
- 排序后，同一节点的 primitive 在内存中连续存放

**阶段 5：写入 BVH 数据（2 个 kernel）**

- `writePrimsAndLeafOffsets`：
  - 遍历排序后的 `primStates`，将 Morton code 对应的原始 primitive ID 写入 `bvh.primIDs`
  - 为每个叶子节点写入 `offset`（在 `primIDs` 数组中的起始位置）和 `count`（primitive 数量）
  
- `writeNodes`：
  - 将 `tempNodes` 转换为最终的 `BinaryBVH::Node` 格式
  - 内部节点：写入左子节点索引（`offset`）和右子节点索引（`offset+1`）
  - 叶子节点：写入 `primIDs` 偏移和数量

**阶段 6：清理（5 次 free）**

```cpp
_FREE(sortedPrimStates, s, memResource);
_FREE(tempNodes,        s, memResource);
_FREE(nodeStates,       s, memResource);
_FREE(primStates,       s, memResource);
_FREE(buildState,       s, memResource);
```

**总结：一次 `build()` 的完整调用链**

| 步骤 | 操作 | 次数 |
|------|------|------|
| 内存分配 | `_ALLOC` | 4 + 2（sort 临时内存）= 6 |
| 初始化 kernel | `initState`, `initPrims` | 2 |
| 迭代循环 | `selectSplits` + `updatePrims` | ~10-15 轮 × 2 = ~25 |
| Radix Sort | CUB SortKeys | 2 |
| 写入 kernel | `writePrimsAndLeafOffsets`, `writeNodes` | 2 |
| 内存释放 | `_FREE` | 5 + 1（sort 临时内存）= 6 |
| **合计** | | **~6 alloc + ~6 free + ~31 kernel** |

这就是多 stream 并行时，使用 `DeviceMemoryResource` 会严重拖慢的原因：每棵 BVH 的 6 次 `cudaMalloc`/`cudaFree` 都会触发全局同步，阻塞其他 stream。

### 2.4 释放 BVH

```cpp
cuBQL::cuda::free(bvh, stream, memResource);
```

**注意：** `free` 内部会调用 `cudaStreamSynchronize(stream)` 两次（free 前 + free 后），确保 GPU 不再访问该内存。

---

## 3. CPU Builder

### 3.1 入口

```cpp
// cuBQL/builder/cpu.h
template<typename T, int D>
void cpuBuilder(BinaryBVH<T,D>   &bvh,
                const box_t<T,D> *boxes,
                uint32_t          numPrims,
                BuildConfig       buildConfig);
```

当前 CPU 端仅实现 **Spatial Median** 方法，无 SAH/ELH。

### 3.2 释放

```cpp
cuBQL::cpu::freeBVH(bvh);
```

使用 `delete[]` 释放内存（host 内存）。

---

## 4. OpenMP Builder

### 4.1 入口

```cpp
// cuBQL/builder/omp.h
namespace cuBQL::omp {
    template<typename T, int D>
    void spatialMedian(BinaryBVH<T,D>   &bvh,
                       const box_t<T,D> *boxes,
                       uint32_t          numPrims,
                       BuildConfig       buildConfig,
                       Context          *ctx);
}
```

需要传入 `Context` 对象管理 OpenMP 线程资源和临时内存。

### 4.2 与 CPU builder 的区别

| 特性 | CPU builder | OpenMP builder |
|------|-------------|----------------|
| 并行方式 | 单线程 | 多线程（OpenMP）|
| 内存分配 | `new[]` | Context 内部分配 |
| 构建方法 | 仅 Spatial Median | 仅 Spatial Median |
| 适用场景 | 小型数据调试 | 中等规模数据、无 GPU |

---

## 5. 显式实例化（Explicit Instantiation）

cuBQL 支持所有 `{float,int,double,longlong} x {2,3,4}` 的组合。

### 头文件模式（推荐）

在恰好一个 `.cu` 或 `.cpp` 文件中：

```cpp
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include "cuBQL/bvh.h"
```

这会触发 `builder/cuda/instantiate_builders.cu` 中的显式实例化，生成所有组合的代码。

### 预编译库模式

不要定义 `CUBQL_GPU_BUILDER_IMPLEMENTATION`，直接链接 CMake 目标：

```cmake
target_link_libraries(my_target cuBQL_cuda_float3)
```

可用目标列表：
- `cuBQL_cuda_float3`
- `cuBQL_cuda_float2` / `cuBQL_cuda_float4`
- `cuBQL_cuda_double3`
- `cuBQL_cpu_float3`（仅 host builder）

---

## 6. 关键实现文件详解

### `cuda/builder_common.h`

- 定义 `_ALLOC` / `_FREE` 宏，封装 `GpuMemoryResource` 调用
- `encode()` 函数：将 float/double 编码为可排序整数（用于 Morton code）
- `NodeState` 枚举：`OPEN_BRANCH`, `OPEN_NODE`, `DONE_NODE`

### `cuda/sm_builder.h`

Spatial Median builder 核心实现，基于 Morton code + Radix sort：

1. 计算所有 primitive 的 centroid
2. 将 centroid 映射到 unit cube，计算 30-bit Morton code
3. 使用 CUB 的 `DeviceRadixSort` 排序
4. 自顶向下构建：找到分割点，生成左右子节点

### `cuda/sah_builder.h`

SAH builder 实现：

- 使用 binning 策略估计最佳分割平面
- 计算每个候选分割的 SAH 代价 = left_area * left_count + right_area * right_count
- 选择代价最小的分割
- 比 Spatial Median 慢但生成更高质量的树

### `cuda/radix.h`

封装 CUB 的 Radix Sort，支持 key-value 排序（key = Morton code, value = primID）。

---

## 7. 使用示例

### 单流构建

```cpp
#include "cuBQL/bvh.h"
#include "cuBQL/builder/cuda.h"

cuBQL::bvh3f bvh;
cuBQL::BuildConfig config;
config.makeLeafThreshold = 8;   // 少于 8 个 prim 时成叶

cuBQL::AsyncGpuMemoryResource mem;
cudaStream_t stream;
cudaStreamCreate(&stream);

cuBQL::gpuBuilder(bvh, d_boxes, numBoxes, config, stream, mem);
cudaStreamSynchronize(stream);

// 使用 bvh 进行遍历...

cuBQL::cuda::free(bvh, stream, mem);
cudaStreamDestroy(stream);
```

### 多流并行构建

```cpp
const int nStreams = 8;
std::vector<cudaStream_t> streams(nStreams);
for (auto& s : streams) cudaStreamCreate(&s);

cuBQL::AsyncGpuMemoryResource mem;

for (int i = 0; i < numBVHs; ++i) {
    int sid = i % nStreams;
    cuBQL::gpuBuilder(bvhs[i], d_boxes[i], numPrims, 
                      config, streams[sid], mem);
}

for (auto s : streams) cudaStreamSynchronize(s);
```

---

## 8. 常见陷阱

1. **默认流阻塞**：传入 `stream=0`（默认流）时，`AsyncGpuMemoryResource` 的分配总是在 device 0 上执行
2. **DeviceMemoryResource 同步**：多 stream 并行时，使用 `DeviceMemoryResource` 会导致所有 stream 被 `cudaMalloc` 隐式同步
3. **忘记 free**：`gpuBuilder` 分配的 nodes/primIDs 必须通过 `cuBQL::cuda::free()` 释放，不能直接用 `cudaFree`
4. **SAH 类型限制**：SAH builder 目前仅支持 `float3`（`BinaryBVH<float,3>`），其他类型会抛异常

---

## 参考

- `cuBQL/bvh.h`：BVH 结构体、BuildConfig 定义
- `cuBQL/builder/cuda.h`：GpuMemoryResource 接口
- `samples/`：实际使用示例
- `doc/CMakeLists详解.md`：构建系统说明
