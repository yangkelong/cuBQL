# samples/common 目录说明

`samples/common` 是 cuBQL 示例程序的公共基础设施，提供数据生成、文件 I/O、命令行解析等通用功能。该目录下的所有文件被编译为 `cuBQL_samples_common` 静态库，供各个 sample 链接使用。

---

## 目录结构

```
samples/common/
├── CMakeLists.txt          # 构建配置
├── CmdLine.h               # 命令行参数解析器
├── IO.h                    # 二进制数据读写工具
├── Generator.h/.cpp        # 数据生成器（点、包围盒、三角形等）
├── loadOBJ.h/.cpp          # OBJ 模型加载
├── loadBinMesh.h/.cpp      # 二进制网格加载
└── tiny_obj_loader.h       # 第三方 tinyobjloader 单头文件库
```

---

## 1. CMakeLists.txt

构建 `cuBQL_samples_common` 静态库，包含所有公共源文件。

```cmake
add_library(cuBQL_samples_common
  Generator.h Generator.cpp
  tiny_obj_loader.h
  loadOBJ.h loadOBJ.cpp
  loadBinMesh.h loadBinMesh.cpp
)
target_link_libraries(cuBQL_samples_common PUBLIC cuBQL)
```

**特殊配置：**
- `CUBQL_USER_DIM`：用户可通过 `-DCUBQL_USER_DIM=5` 自定义维度（默认 2/3/4），部分支持非标准维度的测试场景。

---

## 2. CmdLine.h

简单的命令行参数顺序读取工具。

```cpp
namespace cuBQL::samples {
  struct CmdLine {
    CmdLine(int ac, char **av);
    bool consumed() const;           // 是否所有参数已消费完
    std::string getString();         // 读取下一个字符串参数
    int    getInt();                 // 读取下一个并转为 int
    float  getFloat();               // 读取下一个并转为 float
    float2 get2f();                  // 读取 float2
    float3 get3f();                  // 读取 float3
  };
}
```

**特点：**
- 按顺序消费参数（从 `argv[1]` 开始）
- 参数不足时抛出 `std::runtime_error`

---

## 3. IO.h

二进制数据的序列化/反序列化工具。

| 函数 | 功能 |
|------|------|
| `loadBinary<T>(fileName)` | 从二进制文件加载 `std::vector<T>`，文件头为 `size_t` 元素个数 |
| `saveBinary<T>(fileName, data)` | 将 `std::vector<T>` 写入二进制文件，带元素个数头 |
| `convert<T, D>(in)` | 将 `vec_t<double, D>` 数组转换为 `vec_t<T, D>` |

**文件格式：**
```
[ size_t: 元素个数 N ]
[ N × sizeof(T) 字节原始数据 ]
```

---

## 4. Generator.h / Generator.cpp

用于生成测试数据的各类生成器，支持通过字符串描述创建。

### 4.1 PointGenerator（点生成器）

| 生成器 | 字符串标识 | 说明 |
|--------|-----------|------|
| `UniformPointGenerator` | `uniform` | 在 `[lower, upper]` 范围内均匀分布 |
| `ClusteredPointGenerator` | `clustered` | 生成聚集分布的点 |
| `NRooksPointGenerator` | `nrooks` | N-rooks 模式：~√N 个簇，每簇 ~√N 个点 |
| `RemapPointGenerator` | `remap` | 将另一生成器的输出重映射到指定域 |
| `TrianglesPointGenerator` | `triangles` | 从三角形网格按面积比例采样点（仅 float3） |
| `MixturePointGenerator` | `mixture` | 按概率混合两种分布 |

### 4.2 BoxGenerator（包围盒生成器）

| 生成器 | 字符串标识 | 说明 |
|--------|-----------|------|
| `UniformBoxGenerator` | `uniform` | 均匀分布的包围盒 |
| `ClusteredBoxGenerator` | `clustered` | 聚集分布的包围盒（支持高斯/均匀尺寸控制） |
| `NRooksBoxGenerator` | `nrooks` | N-rooks 模式排列的包围盒 |
| `RemapBoxGenerator` | `remap` | 重映射域 |
| `TrianglesBoxGenerator` | `triangles` | 从三角形网格生成包围盒（每个三角形一个盒，仅 float3） |
| `MixtureBoxGenerator` | `mixture` | 混合两种分布 |

### 4.3 使用方式

```cpp
// 通过字符串创建
auto gen = PointGenerator<3>::createFromString("uniform");
auto points = gen->generate(100000, 42);  // 生成 10 万个点，种子 42

// 复杂组合
auto gen2 = PointGenerator<3>::createFromString("remap [0 0 0] [1 1 1] nrooks");
auto gen3 = BoxGenerator<3>::createFromString("triangles obj bunny.obj");
```

**默认域大小：** `[-100000, +100000]^D`

---

## 5. loadOBJ.h / loadOBJ.cpp

基于 tinyobjloader 的 OBJ 模型加载器。

```cpp
namespace cuBQL::samples {
  // 加载为 Triangle 数组
  std::vector<Triangle> loadOBJ(const std::string& fileName);
  
  // 加载为索引 + 顶点数组
  void loadOBJ(std::vector<vec3i>& indices,
               std::vector<vec3f>& vertices,
               const std::string& fileName);
}
```

**特点：**
- 自动三角化（`triangulate = true`）
- 合并所有 shape 的三角面
- 忽略材质信息
- 依赖 `tiny_obj_loader.h`（单头文件库，在 `loadOBJ.cpp` 中定义 `TINYOBJLOADER_IMPLEMENTATION`）

---

## 6. loadBinMesh.h / loadBinMesh.cpp

二进制网格格式加载器（cuBQL 自定义格式）。

```cpp
namespace cuBQL::samples {
  // 加载为 Triangle 数组
  std::vector<Triangle> loadBinMesh(const std::string& fileName);
  
  // 加载为索引 + 顶点数组
  void loadBinMesh(std::vector<vec3i>& indices,
                   std::vector<vec3f>& vertices,
                   const std::string& fileName);
}
```

**二进制文件格式：**
```
[ size_t: 顶点数 N ]
[ N × vec3f ]
[ size_t: 三角形数 M ]
[ M × vec3i ]
```

---

## 7. tiny_obj_loader.h

第三方单头文件库（tinyobjloader），用于解析 Wavefront OBJ 格式。在 `loadOBJ.cpp` 中通过 `#define TINYOBJLOADER_IMPLEMENTATION` 启用实现。

**不直接包含使用**，由 `loadOBJ.cpp` 内部封装。

---

## 依赖关系

```
cuBQL_samples_common
    ├── cuBQL (INTERFACE, 头文件库)
    │       └── bvh.h, math/*.h, traversal/*.h, builder/*.h
    ├── loadOBJ.cpp → tiny_obj_loader.h
    ├── Generator.cpp → cuBQL/math/random.h
    └── IO.h → 标准库 <fstream>, <vector>
```

**被 samples 链接方式：**
```cmake
target_link_libraries(sample02_distanceToTriangleMesh
    cuBQL_cuda_float3
    cuBQL_samples_common
)
```
