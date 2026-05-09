# cuBQL - 一个 CUDA "BVH 构建与查询（Build-and-Query）" 库

构建状态：
[![Windows](https://github.com/NVIDIA/cuBQL/actions/workflows/Windows.yml/badge.svg)](https://github.com/NVIDIA/cuBQL/actions/workflows/Windows.yml) 
[![Ubuntu](https://github.com/NVIDIA/cuBQL/actions/workflows/Ubuntu.yml/badge.svg)](https://github.com/NVIDIA/cuBQL/actions/workflows/Ubuntu.yml)


CuBQL（发音："cubicle"，立方体）是一个（大部分）仅头文件的 CUDA/C++ 库，用于轻松高效地在 GPU 上构建和遍历层次包围盒（Bounding Volume Hierarchy，BVH），最终目标是提供工具和基础设施，以实现对各种几何图元（primitive）的广泛（GPU 加速）空间查询（spatial query）。

CuBQL 很大程度上受到两个库的启发：标准模板库（Standard Template Library，`STL`）和 `cub`。与这两个库一样，CuBQL 主要依赖仅头文件的 CUDA/C++ 代码，以及模板（template）和 lambda 函数的使用，以确保某些关键操作（如遍历 BVH）可以适用于不同的图元（primitive）、不同的数据类型和维度（例如 `float3` 与 `int2`），以及多种不同但相似的几何查询（例如 `find closest point（最近点查找）` 与 `k-nearest neighbor (kNN，k 近邻)` 与 `signed distance functions (SDF，符号距离函数)` 等）。

贯穿 CuBQL 的主要驱动目标是鲁棒性、通用性和易用性：每种 BVH 类型的每个 builder 都应该始终适用于所有输入类型和维度，甚至适用于数值上具有挑战性的输入数据。

# cuBQL 功能概览

CuBQL 提供四个独立的功能层：

- `抽象 BVH 类型（Abstract BVH Type）` 层：定义不同种类 BVH 的基本（GPU 友好）类型。特别地，cuBQL 的 BVH 类型是基于 BVH 要构建的几何空间进行模板化（templated）的；也就是说，你不仅可以实现基于 `float3` 数据的 BVH，还可以实现基于 `int4`、`double2` 等的 BVH（cuBQL 覆盖了整个 {int,float,double,long}×{2,3,4,N} 空间）。

- `BVH builder` 层：提供一组主要基于 GPU（但也包含一些简单的 host 端）的 builder，用于构建底层的 BVH 类型。这一层提供了多种不同的 builder，具有不同的速度/质量权衡（尽管默认的 `gpuBuilder` 在大多数情况下应该表现良好）。

- `BVH traversal template` 层：虽然不同类型的几何查询在概念上往往*相似*，但它们在细节上常常*略有不同*。与其仅提供一组固定的非常具体的几何查询，CuBQL 专注于提供一组遍历模板（traversal template），通过 lambda 函数可以轻松修改其细节。例如，kNN 和 find closest point 查询都基于相同的 `shrinking radius query（收缩半径查询）`，只是在处理遍历过程中遇到的候选图元（candidate primitive）的方式不同。

- `各种具体的几何查询（Various Specific Geometric Queries）`，通过底层功能层实现。cuBQL 更多地是将这些查询作为*示例（sample）*提供，充分假设许多用户的需求是现有示例无法涵盖的——但这些示例对 traversal template 的使用应该展示了如何实现这些查询。

# 支持的 BVH 类型

该库的主要 BVH 类型是二叉 BVH（binary BVH），其中每个节点包含该节点的包围盒（bounding box），以及两个整数 `count` 和 `offset`。

```
  template<typename /*标量类型*/T, 
           int /*维度*/D>
  struct BinaryBVH {
    struct CUBQL_ALIGN(16) Node {
      box_t<T,D> bounds;
      uint64_t   offset : 48;
      uint64_t   count  : 16;
    };

    Node     *nodes;
    uint32_t  numNodes;
    uint32_t *primIDs;
    uint32_t  numPrims;
  };
```

`count` 值对于内部节点（inner node）为 0，对于叶节点（leaf node）则指定该叶中的图元（primitive）数量。对于内部节点，`offset` 索引到 `BinaryBVH::nodes[]` 数组中（当前节点的两个子节点分别位于 `nodes[offset]` 和 `nodes[offset+1]`）；对于叶节点，它指向 `BinaryBVH::primIDs[]` 数组（即该叶包含 `primID[offset+0]`、`primID[offset+1]` 等）。

还支持 `WideBVH<N>` 类型（基于 BVH 宽度模板化）。WideBVH 始终具有固定的分支因子（branching factor）N（即每个内部节点固定有 `N` 个子节点）；然而，其中一些可能是 'null'（标记为无效）。请注意，大多数 builder 仅适用于 binary BVH；这些 binary BVH 随后可以"折叠（collapsed）"成 Wide-BVH。

尽管该库中的大多数算法和数据类型绝对可以基于维度和底层数据类型进行模板化（即基于 `double4` 数据而非 `float3` 的 BVH），但出于可读性考虑，在这个特定实现中尚未这样做（还没有？）。如果你需要这个功能，请告诉我。

# （GPU 上）BVH 构建

该库的主力是一个 CUDA 加速的"设备端（on device）"并行 BVH builder（使用 spatial median splits，空间中值分割）。BVH builder 的主要特点是其简单性；也就是说，它仍然"相当快"，但比其他变体简单得多。尽管性能会因数据类型、数据分布等而异...目前这个 builder 可以在不到 13 毫秒的时间内构建一个包含 1000 万个均匀分布随机点的 binary BVH；这不是我拥有的最快的 builder，但在我看来，对于大多数应用来说已经相当合理了。除了 `cuBQL::gpuBuilder()` 之外，还有各种其他 builder，包括常规的 morton/radix builder、Wide GPU builder（用于分支因子大于 2 的 BVH）、surface-area-heuristic (SAH) builder，以及一个改进的 morton/radix builder，对于数值上具有挑战性的输入，它比常规 morton/radix builder 明显更鲁棒。

对于所有 builder，整体构建过程始终相同：创建一个包围盒数组（每个 primitive 一个 box），并用指向该数组的指针和 primitive 数量调用 builder。对于 GPU 端 builder，此数组必须位于 device（或 managed）内存中；对于 host 端构建，它必须位于 host 内存中。显然，device 端 builder 将在 device 内存中创建节点和 primitive ID 数组，host builder 将在 host 内存中创建这些数组。

给定这样的数组，builder（此处以 `float3` 数据为例）的调用方式如下：

```
#include "cuBQL/bvh.h"
...
box3f *d_boxes  = 0;
int    numBoxes = 0;
userCodeForGeneratingPrims(&d_boxes,&numBoxes, ...);
...
cuBQL::BinaryBVH<float,3> bvh;
cuBQL::BuildConfig buildParams;
cuBQL::gpuBuilder(bvh,d_boxes,numBoxes,buildParams);
...
```

其他数据类型（例如 `<int,4>` 或 `<double,2>`）的构建方式完全相同（当然，box 的标量类型和维度必须与 BVH 的相同）。

builder 不会修改 `d_boxes[]` 数组；构建完成后，`bvh.primIDs[]` 数组包含引用此数组中索引的整数。该 builder 将正确处理"无效 primitive"和"空 box"：不应包含在 BVH 中的 primitive 可以简单地使用 `lower.x > upper.x` 的 box；这样的 primitive 将在构建过程中被检测到，并简单地被排除在构建过程之外——也就是说，它们不会出现在任何 leaf 中，但也不会影响任何（有效的）bounding box。然而，NaN、denorms 等行为未定义。零体积 primitive（即 `box.lower == box.upper` 的那些）被视为有效 primitive，并将被包含在 BVH 中。

`BuildConfig` 类可用于影响诸如 BVH 是否应使用 surface area heuristic (SAH) 成本度量（构建更昂贵，但某些类型的输入和查询操作更快），或 BVH 应该构建得粗还是细（即在哪个点生成 leaf）等事情。

一些注意事项：

- 对于 GPU builder，如果需要，还可以选择传递 `cudaStream_t`。所有操作、同步和内存分配都应该在该 stream 中进行。

- 默认情况下，GPU 端 builder 将分配 device 内存；但也可以通过向 builder 传递适当的 `cuBQL::GpuMemoryResource` 来使其使用 managed memory 或 async device memory。

- 遵循与其他库（如 tinyOBJ 或 STB）相同的模式，该库*可以*以仅头文件的形式使用：默认情况下，包含的头文件将仅引入类型和函数*声明（declaration）*，但将 `CUBQL_GPU_BUILDER_IMPLEMENTATION` 指定为 1 还将引入实现（implementation），因此在用户的某个源文件中使用它允许用户使用他或她想要的任何命令行标志、CUDA 架构等进行编译。*或者*（纯粹可选），当使用 `cmake` 时，还可以链接到一个（或多个）特定的预定义目标，例如 `cuBQL_cuda_float3` 或 `cuBQL_host_int4`，这些目标将构建该特定设备和类型特定的 builder。

# Traversal Templates

CuBQL 是第四个旨在提供快速 GPU 加速几何查询的库。在这些前身库中，一个反复出现的主题是，无论库提供了什么确切的实现，用户通常需要的东西虽然相似，但往往只是略有不同。例如，点数据上的"find closest point" kernel 与"find closest *surface* point"（在一组三角形上）非常相似，但实际点到 primitive 的测试却有所不同。同样，k-nearest-neighbor (kNN) query 可能想要排除某些点（例如，基于 photon mapping 的表面法线），或者"find all points that overlap this box" kernel 可能实际上只需要点的*数量*，而另一个用例可能需要实际的 primitive ID 等。

基于这一经验，`cuBQL` 决定不仅提供一组非常具体的几何 kernel，而且*还*提供一组它称之为 `traversal templates` 的东西，可以使用 lambda 函数轻松生成查询的不同变体。例如，kNN（有或没有基于表面法线的 culling）和 find closest point query（在点上*或*在三角形上）原则上以相同的方式工作，通过执行一个 ball-shaped query，该查询的半径在遍历过程中*收缩*，基于已经找到的 primitive。query 到底想对遍历遇到的给定 primitive 做什么取决于实际的 query 代码，但只要遍历知道在处理完给定 primitive 后需要查找什么范围，它实际上就不需要知道该 query 需要做什么具体操作。

在 cuBQL 中，这种模式通过我们称之为 "shrinking radius query" 来实现：在此查询中，用户提供 query point（作为该查询的原点）、（初始）最大搜索半径，以及一个 lambda 函数（即"回调（callback）"），该函数将在遍历遇到的任何"候选（candidate）"primitive 时被调用。然后，这个 lambda 可以做该类型 query 需要对该 primitive 做的任何事情，并且还可以返回一个新的最大查询半径，遍历随后可以在后续遍历步骤中使用它。为此，用户只需定义一个实现特定 per-primitive callback 代码的 lambda 函数，并将其传递给 `cuBQL::shrinkingRadiusQuery::forEachPrim(...)` traversal template：

```
inline __device__ 
void myQuery(bvh3f myBVH, 
             MyPrim *myPrims, 
             vec3f myQueryPoint,
             ...) 
{
  auto myQueryLambda = [...](int primID) > float {
   ...
  };
  cuBQL::shrinkingRadiusQuery::forEachPrim
     (myQueryLambda,myQueryPoint,myBVH, ...);
}
```

例如，可以通过让 lambda callback 简单地跟踪当前最近的点来实现 `find closest point` kernel：

```
void findClosestPoint(...)
{
   float closestDist = INFINITY;
   int   closestID   = -1;
   auto myQueryLambda = [&closestDist,&closestID,...](int primID) > float {
      float dist = distance(queryPoint,myPrims[primID]);
      if (dist < closestDist) 
         { closestDist = dist; closestID = primID; }
      return closestDist;
   };
}
```
请注意，这个相同的模式既适用于 point-to-point 数据，也适用于 point-to-triangular-surface 数据！而且，完全相同的模式既适用于 `float3` 数据，也适用于 `int2` 等。

# 具体几何查询（Specific Geometric Queries）

如上所述，cuBQL 的主要关注点是 BVH builder 和 traversal template，使用户能够编写自己的特定 query。此外，cuBQL 还包含一个（很小的！）非常具体的查询集，例如 float3 点中的最近点查找、三角形网格表面上的最近表面点查找、k-nearest (float3 point) neighbor 等。这些应该更多地被视为"示例（sample）"（展示如何使用 builder 和 traversal template），但当然也可以直接用于需要该确切 kernel 的人。

# 代码组织结构：

- 所有 cuBQL*库*都在 `~/cuBQL/` 下
  - `~/cuBQL/bvh.h` 定义了各种 BVH 类型
  - `~/cuBQL/builder/cuda.h` 和 `~/cuBQL/builder/host.h` 提供了各种 builder 的（仅头文件）源代码
  - `~/cuBQL/traversal/...` 提供了 traversal template
- 各种具体查询在 `~/cuBQL/queries/` 下（也都是仅头文件）
- 一些具体示例代码在 `~/samples/` 下，一些用于更全面测试的工具在 `~/testing/` 下

大多数用户应该只需要 `~/cuBQL/` 下的内容，事实上大多数用户应该只需要 builder，可能还需要 traversal template。其他所有内容都应该主要被视为如何使用这些内容的示例。


# 依赖项

要使用 `cuBQL`，你需要：

- CUDA，版本 12 及以上。理论上某些 CUDA 11 版本也应该可以工作，但强烈建议使用 12.2 及以上版本。
- `cmake`


# 构建

由于 cuBQL 的所有 BVH builder 和 traverser*可以*以仅头文件的形式使用，cuBQL 可以在任何编译器和构建系统中使用，只需提供适当的包含路径并根据需要包含 `cuBQL/bvh.h` 或其他头文件即可。

然而，我们强烈建议使用 `cmake`，将 cuBQL 作为 cmake 的 `add_subdirectory(...)` 引入，然后使用 `target_link_libraries(...)` 链接到所需的 cuBQL cmake 目标。

Note: 可以以两种方式构建你的代码
方式 A：头文件模式（显式实例化）
// 仅在 1 个 .cu 文件中写这一行
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include <cuBQL/bvh.h>
// 然后链接 cuBQL（INTERFACE 目标）

方式 B：预定义目标模式
// 所有 .cu 都不定义宏 CUBQL_GPU_BUILDER_IMPLEMENTATION
#include <cuBQL/bvh.h>
// 链接 cuBQL_cuda_float3（已经预编译好实现的目标）

## 方式 A, 以仅头文件（显式实例化）模式构建：

- 在你自己的 CUDA 源文件（例如 `userMain.cu`）中：
``` 
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include <cuBQL/bvh.h>
...
void foo(...) {
	cuBQL::gpuBuilder(...)
}
```

- 在你自己的 `CMakeLists.txt` 中：
```
add_subdirectory(<pathTo>/cuBQL)
	
add_executable(userExec ... 
    userMain.cu ...)
	
target_link_libraries(userExec ...
    cuBQL)
```

在这种情况下，我们链接到的 'cuBQL' 目标只是 cmake 的 `INTERFACE` 目标，它仅设置正确的包含路径，但不构建任何实际的库。

## 方式 B, 使用预定义目标构建（例如，用于 float3 数据）

- 在你自己的 CUDA 源文件（例如 `userMain.cu`）中：
```
// 不要定义 CUBQL_GPU_BUILDER_IMPLEMENTATION 
#include <cuBQL/bvh.h>
...
void foo(...) {
   cuBQL::gpuBuilder(...)
}
```

- 在你自己的 `CMakeLists.txt` 中：
```
add_subdirectory(<pathTo>/cuBQL)
	
add_executable(userExec ... 
   userMain.cu ...)
	
target_link_libraries(userExec ...
   cuBQL_cuda_float3)
```