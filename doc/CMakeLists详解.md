# cuBQL CMake 构建系统详解

## 概述

cuBQL 使用 CMake 作为构建系统，版本要求 >= 3.16。项目采用分层结构，包含三个主要的 `CMakeLists.txt`：
- **根目录** `CMakeLists.txt`：项目级配置、CUDA 检测、架构设置
- **`cuBQL/CMakeLists.txt`**：核心库目标定义（含大量类型/维度特定目标）
- **`samples/CMakeLists.txt`**：示例程序构建规则

---

## 1. 根目录 `CMakeLists.txt`

### 1.1 版本与语言设置
```cmake
cmake_minimum_required(VERSION 3.16)
project(cuBQL VERSION 1.3.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE_INIT "Release")  # 默认 Release 模式
```

### 1.2 CUDA 检测逻辑
```cmake
if (CUBQL_DISABLE_CUDA OR CUBQL_OMP)
  # 用户显式禁用 CUDA → 仅构建 host 库
  set(CUBQL_HAVE_CUDA OFF)
else()
  # 自动检测 CUDA 编译器
  if (CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CUBQL_HAVE_CUDA ON)
  else()
    set(CUBQL_HAVE_CUDA OFF)
  endif()
endif()
```
- **`CUBQL_HAVE_CUDA`** 是内部变量，根据编译器自动设置，**不要手动修改**

### 1.3 子项目 vs 独立构建检测
```cmake
if (NOT (${CMAKE_CURRENT_SOURCE_DIR} STREQUAL ${CMAKE_SOURCE_DIR}))
  set(CUBQL_IS_SUBPROJECT ON)
else()
  set(CUBQL_IS_SUBPROJECT OFF)
endif()
```

### 1.4 CUDA 架构要求（关键！）

#### 作为子项目时（被 `add_subdirectory` 引入）
**必须**在 `add_subdirectory(cuBQL)` 之前设置 `CMAKE_CUDA_ARCHITECTURES`，否则 CMake 会直接报错（FATAL_ERROR）：
```cmake
# 父项目的 CMakeLists.txt
set(CMAKE_CUDA_ARCHITECTURES "native")  # CMake >= 3.24
add_subdirectory(third_party/cuBQL)
```
推荐值：
- `"native"`（CMake >= 3.24，自动检测本机 GPU）
- `"all-major"`（支持所有主要架构）
- 显式列表如 `"70;80;90"`

#### 独立构建时
- CMake >= 3.24：默认 `"native"`
- CMake < 3.24：默认 `"70;80"`

### 1.5 输出目录（仅独立构建）
```cmake
SET(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})  # 可执行文件
SET(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})  # 共享库
SET(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})  # 静态库
```
**注意**：作为子项目时，cuBQL 不覆盖输出目录，由父项目控制。

### 1.6 包含的子目录
```cmake
add_subdirectory(cuBQL)           # 核心库（始终构建）
if (NOT CUBQL_IS_SUBPROJECT)
  add_subdirectory(samples)       # 示例程序（仅独立构建时）
endif()
# add_subdirectory(testing)       # testing 目录不存在，已注释掉
```

---

## 2. `cuBQL/CMakeLists.txt` — 核心库目标

### 2.1 `cuBQL` INTERFACE 目标
这是库的主要入口，**仅包含头文件**，不生成二进制文件：
```cmake
add_library(cuBQL INTERFACE)
target_sources(cuBQL INTERFACE
  bvh.h
  math/*.h
  traversal/*.h
  builder/cpu/*.h
  builder/cuda/*.h
)
target_include_directories(cuBQL INTERFACE ${PROJECT_SOURCE_DIR})
```

**使用方式**：
```cmake
target_link_libraries(my_app PRIVATE cuBQL)
```
然后在 **恰好一个** `.cu`/`.cpp` 源文件中：
```cpp
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include <cuBQL/bvh.h>
```

### 2.2 类型/维度特定目标（自动批量生成）

CMake 通过 `foreach` 循环为每种组合自动生成目标：

| 类型 (T) | 维度 (D) | 设备 | 生成的目标名示例 |
|---------|---------|------|----------------|
| float   | 2,3,4   | cpu  | `cuBQL_cpu_float3` |
| int     | 2,3,4   | cpu  | `cuBQL_cpu_int2` |
| double  | 2,3,4   | cpu  | `cuBQL_cpu_double4` |
| longlong| 2,3,4   | cpu  | `cuBQL_cpu_longlong3` |
| float   | 2,3,4   | cuda | `cuBQL_cuda_float3` |
| int     | 2,3,4   | cuda | `cuBQL_cuda_int2` |
| ...     | ...     | ...  | ... |

**总计**：CPU 端 12 个目标（4 类型 × 3 维度），CUDA 端再增加 12 个（如果检测到 CUDA）。每个又有 **SHARED** 和 **STATIC** 两个变体，所以最多可达 48 个库目标。

#### 目标属性
```cmake
add_library(cuBQL_cuda_float3 SHARED EXCLUDE_FROM_ALL ...)
add_library(cuBQL_cuda_float3_static STATIC EXCLUDE_FROM_ALL ...)
```
- **`EXCLUDE_FROM_ALL`**：这些目标**不会**在运行 `cmake --build .` 时自动构建
- 只有当其他目标（如示例程序）显式 `target_link_libraries(... cuBQL_cuda_float3)` 时才会被编译

#### 编译定义
- 每个具体目标内部定义：`-DCUBQL_INSTANTIATE_T=float -DCUBQL_INSTANTIATE_D=3`
- CUDA 目标额外定义：`-DCUBQL_HAVE_CUDA=1`

### 2.3 `cuBQL_queries` INTERFACE 目标
```cmake
add_library(cuBQL_queries INTERFACE)
```
包含查询相关的头文件（如 `knn.h`、`findClosest.h`），同样是纯头文件库。

---

## 3. `samples/CMakeLists.txt` — 示例程序

### 3.1 公共组件
```cmake
add_subdirectory(common)              # cuBQL_samples_common 库
add_subdirectory(3rdParty/stb_image)  # stb_image 库（如不存在）
```

### 3.2 示例程序列表

| 目标名 | 源文件 | 依赖 | 说明 |
|--------|--------|------|------|
| `cuBQL_sample01_points_closestPoint_cpu` | `closestPoint.cpp` | `cuBQL_cpu_float3` | CPU 端最近点查询 |
| `cuBQL_sample01_points_closestPoint_gpu` | `closestPoint.cu` | `cuBQL_cuda_float3` | GPU 端最近点查询 |
| `sample02_distanceToTriangleMesh` | `distanceToTriangleMesh.cu` | `cuBQL_cuda_float3` | 三角形网格距离查询 |
| `sample03_insideOutside` | `insideOutside.cu` | `cuBQL_cuda_float3` | 封闭网格内外测试 |
| `sample04_boxOverlapsOrInsideSurfaceMesh` | `boxOverlapsOrInsideSurfaceMesh.cu` | `cuBQL_cuda_float3` | 包围盒与表面网格相交测试 |
| `sample05_lineOfSight` | `lineOfSight.cu` | `cuBQL_cuda_float3`, `stb_image` | 视线/射线追踪 |
| `sample06_anyTriangleWithinRadius` | `anyTriangleWithinRadius.cu` | `cuBQL_cuda_float3`, `stb_image` | 半径内三角形检测 |
| `sample07_aggregateNBody` | `aggregateNBody.cu` | `cuBQL_cuda_float3`, `stb_image` | 聚合 N-body 模拟 |

**注意**：所有 `sample02`~`sample07` 都包裹在 `if (CUBQL_HAVE_CUDA)` 中，如果没有 CUDA 则不会生成这些目标。

### 3.3 `CUBQL_USER_DIM` 缓存变量
在 `samples/common/CMakeLists.txt` 中定义：
```cmake
set(CUBQL_USER_DIM "" CACHE STRING "user-specified dim for tests w/ dim!=2,3,4")
```
允许用户指定非标准维度（如 5）用于测试。设置方式：
```bash
cmake .. -DCUBQL_USER_DIM=5
```

---

## 4. 编译后生成的文件

### 4.1 目录结构（以 `build/` 为例）

```
build/
├── cmake_install.cmake          # CMake 安装规则
├── CMakeCache.txt               # CMake 缓存
├── CMakeFiles/                  # 编译中间文件
│   ├── CMakeOutput.log
│   └── ...
├── Makefile                     # (Unix Makefiles 生成器)
├── cuBQL/
│   ├── CMakeFiles/
│   ├── cmake_install.cmake
│   └── Makefile
├── samples/
│   ├── CMakeFiles/
│   ├── common/
│   │   ├── libcuBQL_samples_common.a    # 示例公共库（静态）
│   │   └── ...
│   ├── s01_closestPoint_points_cpu/
│   │   └── cuBQL_sample01_points_closestPoint_cpu  # 可执行文件
│   ├── s01_closestPoint_points_gpu/
│   │   └── ...
│   ├── sample02_distanceToTriangleMesh
│   │   └── ...
│   └── ...
├── libcuBQL_cuda_float3.so*     # SHARED 库（Linux）
├── libcuBQL_cuda_float3_static.a # STATIC 库
├── libcuBQL_cpu_float3.so*      # CPU SHARED 库
├── libcuBQL_cpu_float3_static.a  # CPU STATIC 库
└── ...（其他类型/维度的库文件）
```

### 4.2 库文件命名规则

| 平台 | SHARED 库 | STATIC 库 |
|------|-----------|-----------|
| Linux | `libcuBQL_cuda_float3.so` | `libcuBQL_cuda_float3_static.a` |
| Windows | `cuBQL_cuda_float3.dll` + `.lib` (import) | `cuBQL_cuda_float3_static.lib` |

### 4.3 为什么不是所有库都会生成？

由于所有具体目标都标记了 `EXCLUDE_FROM_ALL`，**只有被显式链接的目标才会编译**：

```bash
# 默认构建：只构建被 samples 引用的目标
cmake --build .
# 生成：libcuBQL_cuda_float3.so、libcuBQL_cpu_float3.so 等
# 不会生成：libcuBQL_cuda_int2.so、libcuBQL_cpu_double4.so 等

# 强制构建特定目标
cmake --build . --target cuBQL_cuda_int2
cmake --build . --target cuBQL_cpu_double4_static
```

### 4.4 安装产物

运行 `cmake --install . --prefix /path/to/install` 后：
```
/path/to/install/
├── include/
│   └── cuBQL/              # 所有头文件
│       ├── bvh.h
│       ├── builder/
│       ├── traversal/
│       ├── queries/
│       └── math/
└── lib/
    ├── libcuBQL_cuda_float3.so*     # 已编译的库
    └── ...
```

---

## 5. 关键 CMake 变量速查表

| 变量名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `CMAKE_CUDA_ARCHITECTURES` | STRING | 见上文 | **关键**：CUDA 架构列表 |
| `CUBQL_DISABLE_CUDA` | BOOL | OFF | 禁用 CUDA，仅构建 host 库 |
| `CUBQL_OMP` | BOOL | OFF | 等同于 `CUBQL_DISABLE_CUDA` |
| `CUBQL_HAVE_CUDA` | BOOL | 自动检测 | 内部变量，**不要手动设置** |
| `CUBQL_IS_SUBPROJECT` | BOOL | 自动检测 | 是否为子项目 |
| `CUBQL_USER_DIM` | STRING | "" | 用户自定义维度（仅示例） |
| `CMAKE_BUILD_TYPE` | STRING | Release | Debug 或 Release |

---

## 6. 典型构建命令

### 6.1 完整构建（含示例）
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

### 6.2 仅构建库（不含示例）—— 作为子项目
```cmake
# 父项目 CMakeLists.txt
set(CMAKE_CUDA_ARCHITECTURES "native")
add_subdirectory(cuBQL)
target_link_libraries(my_app PRIVATE cuBQL)  # 头文件模式
# 或
target_link_libraries(my_app PRIVATE cuBQL_cuda_float3)  # 预编译库模式
```

### 6.3 仅构建特定目标
```bash
cmake --build . --target cuBQL_cuda_float3
cmake --build . --target cuBQL_sample01_points_closestPoint_cpu
```

### 6.4 禁用 CUDA 构建
```bash
cmake .. -DCUBQL_DISABLE_CUDA=ON
cmake --build .
```

### 6.5 自定义维度测试
```bash
cmake .. -DCUBQL_USER_DIM=5
cmake --build . --target cuBQL_sample01_points_closestPoint_cpu
```

---

## 7. 目标依赖关系图

```
cuBQL (INTERFACE)
    ├── cuBQL_queries (INTERFACE)
    │       └── cuBQL
    ├── cuBQL_cpu_float3 (SHARED/STATIC, EXCLUDE_FROM_ALL)
    │       └── cuBQL
    ├── cuBQL_cuda_float3 (SHARED/STATIC, EXCLUDE_FROM_ALL)
    │       └── cuBQL
    ├── cuBQL_cpu_int2 (SHARED/STATIC, EXCLUDE_FROM_ALL)
    │       └── cuBQL
    └── ... (其他 40+ 个类型特定目标)

cuBQL_samples_common (STATIC)
        └── cuBQL

sample02_distanceToTriangleMesh (EXECUTABLE)
        ├── cuBQL_cuda_float3
        └── cuBQL_samples_common
```

**核心原则**：`cuBQL` 是纯头文件接口；所有具体库都按需构建（`EXCLUDE_FROM_ALL`）。
