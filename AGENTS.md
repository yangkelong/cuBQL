# cuBQL 智能体指南

## 这是什么仓库
一个 CUDA/C++ 的（大部分）头文件库，用于 GPU 上 BVH 的构建与遍历。核心代码以模板和 lambda 为主；实际的构建器实现仅在显式请求时才编译。

## 构建系统
- CMake 3.16+，C++17。强烈推荐 CUDA 12+（某些 CUDA 11 版本可能也能用）。
- 默认构建类型为 `Release`。

### 两种使用方式
1. **头文件模式（显式实例化）：** 在恰好一个 `.cu`/`.cpp` 文件中，定义 `CUBQL_GPU_BUILDER_IMPLEMENTATION 1`（或 `CUBQL_CPU_BUILDER_IMPLEMENTATION 1`），然后包含 `cuBQL/bvh.h`，并链接目标 `cuBQL`（纯 INTERFACE 目标）。
2. **预定义目标模式：** **不要** 定义实现宏。直接链接具体的目标，例如 `cuBQL_cuda_float3` 或 `cuBQL_cpu_float3`。这些目标都标记了 `EXCLUDE_FROM_ALL`；只有被实际使用的目标才会被编译。

### 作为子项目
如果通过 `add_subdirectory` 引入，在添加 cuBQL 之前**必须**设置 `CMAKE_CUDA_ARCHITECTURES`，否则 CMake 会直接报错。
建议：`set(CMAKE_CUDA_ARCHITECTURES "native")`（CMake >= 3.24）或显式指定架构列表。

### 独立构建
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```
对于独立本地构建，架构默认值为 `native`（CMake >= 3.24）或 `70;80`（较旧 CMake）。

### 禁用 CUDA
传递 `-DCUBQL_DISABLE_CUDA=ON`（或 `-DCUBQL_OMP=ON`）可仅构建主机端库。

## 仓库结构
- `cuBQL/` — 库头文件：`bvh.h`、`builder/`、`traversal/`、`queries/`、`math/`
- `samples/` — 可执行示例（仅在 cuBQL 是顶层项目时才会构建）
- `testing/` — 文档中提到，但仓库中**不存在**；根目录 `CMakeLists.txt` 中已将其注释掉

## 关键规范
- 所有源文件必须以 SPDX 许可证头开头。新增文件请保留此格式。
- 贡献代码需要 DCO 签署（`git commit -s`）。
- 支持的类型/维度：`{float,int,double,longlong} x {2,3,4}`。CPU 和 CUDA 构建器均会为所有组合生成实例化，详见 `cuBQL/CMakeLists.txt`。
- `CUBQL_USER_DIM` CMake 缓存变量允许在示例中覆盖维度，用于测试非标准维度。

## CI
- GitHub Actions 在 Ubuntu（22.04、24.04）和 Windows（2022、2025）上构建，使用 CUDA 12.x/13.x。
- CI 仅执行配置、构建和安装；其中**没有测试步骤**。

## 验证
没有测试套件，也没有 `ctest` 目标。唯一的验证方式是构建示例或特定目标：
```bash
cmake --build . --target cuBQL_sample01_points_closestPoint_cpu
cmake --build . --target sample02_distanceToTriangleMesh
```

## 常见陷阱
- `cuBQL_cuda_float3` 等目标是 `SHARED`/`STATIC` 目标，并标记了 `EXCLUDE_FROM_ALL`。除非有目标链接它们，否则不会自动构建。
- `CUBQL_HAVE_CUDA` 是根据编译器检测自动设置的；不要手动设置。
- 使用 `ManagedMemMemoryResource` 或 `DeviceMemoryResource` 时，内存分配行为不同（同步 vs 异步）；如果更改资源，请参考 `builder/cuda.h`。
