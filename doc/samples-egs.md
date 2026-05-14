### 3.2 示例程序列表

**注意**：所有 `sample02`~`sample07` 都包裹在 `if (CUBQL_HAVE_CUDA)` 中，如果没有 CUDA 则不会生成这些目标。

---

#### `cuBQL_sample01_points_closestPoint_cpu`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s01_closestPoint_points_cpu/closestPoint.cpp` |
| **依赖** | `cuBQL_cpu_float3` |
| **设备** | CPU（host 端） |

**功能：** 演示在 CPU 上构建 BVH 并执行最近点查询。

1. 生成 10,000 个均匀分布的 `float3` 数据点
2. 生成 20 个随机查询点
3. 使用 `cuBQL::cpuBuilder()` 在 host 内存中构建 BVH
4. 对每个查询点调用 `cuBQL::points::findClosest()` 查找最近的数据点
5. 打印查询结果（查询点坐标 + 最近点索引 + 最近点坐标）

**关键 API：**
- `cuBQL::cpuBuilder()` — CPU 端 BVH 构建器
- `cuBQL::points::findClosest()` — 点云最近点查询

---

#### `cuBQL_sample01_points_closestPoint_gpu`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s01_closestPoint_points_gpu/closestPoint.cu` |
| **依赖** | `cuBQL_cuda_float3` |
| **设备** | GPU（CUDA） |

**功能：** 与 CPU 版本功能相同，但全部在 GPU 上执行。

1. 生成数据点和查询点，上传到 device 内存
2. CUDA kernel `computeBoxes` 为每个数据点生成包围盒
3. 使用 `cuBQL::gpuBuilder()` 在 device 上构建 BVH
4. CUDA kernel `runQueries` 并行执行 `cuBQL::points::findClosest()`
5. 每个线程处理一个查询点

**关键 API：**
- `cuBQL::gpuBuilder()` — GPU 端 BVH 构建器
- `cuBQL::points::findClosest()` — 在 device kernel 内直接调用

---

#### `sample02_distanceToTriangleMesh`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s02_distanceToTriangleMesh/distanceToTriangleMesh.cu` |
| **依赖** | `cuBQL_cuda_float3` |
| **设备** | GPU（CUDA） |

**功能：** 加载三角形网格（OBJ 格式），构建 BVH，然后对每个查询点查找网格表面上最近的点。

1. 从命令行读取 OBJ 文件（默认 `bunny.obj`）
2. 使用 `cuBQL::samples::loadOBJ()` 加载三角形数据
3. CUDA kernel `generateBoxes` 为每个三角形生成包围盒
4. 使用 `cuBQL::gpuBuilder()` 构建 BVH
5. 在场景对角线上生成大量查询点（默认 2M 个）
6. CUDA kernel `runQueries` 对每个查询点调用 `cuBQL::triangles::CPAT::runQuery()`
7. 统计并输出 BVH 构建时间和查询时间

**关键 API：**
- `cuBQL::triangles::CPAT` — closest-point-on-any-triangle 查询
- `cuBQL::samples::loadOBJ()` — OBJ 模型加载

**使用方式：**
```bash
./sample02_distanceToTriangleMesh [obj文件路径] [查询数量]
```

---

#### `sample03_insideOutside`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s03_insideOutsideOfClosedMesh/insideOutside.cu` |
| **依赖** | `cuBQL_cuda_float3` |
| **设备** | GPU（CUDA） |

**功能：** 判断一个 3D 体积网格中的每个单元是在封闭三角形网格的内部还是外部。

1. 加载 OBJ 封闭网格（要求无孔洞、法向朝外）
2. 在网格包围盒内生成 N×N×N 的体积网格
3. 对每个网格单元中心点，沿 6 个坐标轴方向发射射线
4. 使用 `cuBQL::triangles::pointIsInsideSurface()` 进行穿越计数
5. 将结果写入 volume 数组（0=外部，1=内部）

**关键 API：**
- `cuBQL::triangles::pointIsInsideSurface()` — 基于射线穿越计数的点内外判断
- `cuBQL::triangles::signedCrossingCount()` — 带符号的射线-三角形穿越计数

**使用方式：**
```bash
./sample03_insideOutside [obj文件路径]
```

---

#### `sample04_boxOverlapsOrInsideSurfaceMesh`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s04_boxOverlapsOrInsideSurfaceMesh/boxOverlapsOrInsideSurfaceMesh.cu` |
| **依赖** | `cuBQL_cuda_float3` |
| **设备** | GPU（CUDA） |

**功能：** 对体积网格中的每个单元格，判断其与表面网格的关系：完全在内部、完全在外部，或与表面相交。

1. 加载 OBJ 表面网格
2. 在包围盒内生成 N×N×N 的单元格网格
3. 对每个单元格构造查询包围盒 `queryBox`
4. 调用 `cuBQL::triangles::boxInsideOutsideIntersects::queryVsActualTriangles()` 进行精确测试
   - 或 `queryVsTriangleBoundingBoxes()` 进行保守快速测试（通过 `checkOnlyBoundingBoxes` 参数切换）
5. 输出结果：0=外部，1=相交，2=内部

**关键 API：**
- `cuBQL::triangles::boxInsideOutsideIntersects::queryVsActualTriangles()` — 精确盒-三角形相交测试
- `cuBQL::triangles::boxInsideOutsideIntersects::queryVsTriangleBoundingBoxes()` — 保守快速测试

---

#### `sample05_lineOfSight`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s05_lineOfSight/lineOfSight.cu` |
| **依赖** | `cuBQL_cuda_float3`, `stb_image` |
| **设备** | GPU（CUDA） |

**功能：** 模拟"X 光"效果——从相机位置向场景对角线方向发射射线，判断每条射线是否被三角形网格遮挡，然后生成一张黑白图像。

1. 加载 OBJ 网格
2. 在图像平面上生成 M×N 个像素
3. 对每个像素，构造从相机位置（场景中心前方）到场景对侧的一条射线
4. 调用 `cuBQL::triangles::pointsMutuallyVisible()` 判断射线是否与任何三角形相交
5. 未被遮挡的像素为黑色（`0xff000000`），被遮挡的为白色（`0xffffffff`）
6. 使用 `stb_image` 将结果保存为 PNG 图像

**关键 API：**
- `cuBQL::triangles::pointsMutuallyVisible()` — 两点间视线检测
- `cuBQL::fixedRayQuery::forEachPrim()` — 固定射线遍历

**输出：** 当前目录下生成 `lineOfSight.png`

---

#### `sample06_anyTriangleWithinRadius`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s06_anyTriangleWithinRadius/anyTriangleWithinRadius.cu` |
| **依赖** | `cuBQL_cuda_float3`, `stb_image` |
| **设备** | GPU（CUDA） |

**功能：** 生成一个 3D 体积场，标记每个网格单元中心是否在给定半径内有三角形。

1. 加载 OBJ 网格
2. 在包围盒内生成 N×N×N 的体积网格
3. 查询半径设为场景直径的 5%
4. 对每个网格单元中心点调用 `cuBQL::triangles::anyWithinRadius()`
5. 结果写入 volume 数组（1=半径内有三角形，0=没有）
6. 可选：使用 `stb_image` 保存为图像

**关键 API：**
- `cuBQL::triangles::anyWithinRadius()` — 半径内三角形存在性检测
- `cuBQL::triangles::numWithinRadius()` — 半径内三角形计数

---

#### `sample07_aggregateNBody`

| 属性 | 内容 |
|------|------|
| **源文件** | `samples/s07_aggregateNBody/aggregateNBody.cu` |
| **依赖** | `cuBQL_cuda_float3`, `stb_image` |
| **设备** | GPU（CUDA） |
| **特殊配置** | `CUDA_SEPARABLE_COMPILATION ON`（需要设备链接） |

**功能：** 演示 cuBQL 的**近似聚合遍历（aggregate approximate traversal）**模式，用于加速 N-body 风格的模拟。

1. 生成大量随机分布的 3D 点（代表天体/粒子）
2. 使用 `cuBQL::gpuBuilder()` 构建 BVH
3. 通过 `cuBQL::cuda::aggregate_refit()` 为每个 BVH 节点计算聚合数据（此示例中是子树中的粒子数量）
4. 使用 `cuBQL::aggregateApproximate::traverse()` 执行近似遍历：
   - **近似测试**：如果查询点到某子树包围盒的距离足够远，直接用该子树的聚合数据（粒子数）近似计算，不再遍历子树内部
   - **逐粒子处理**：只有当遍历到达叶节点且未被近似跳过时，才逐个粒子精确计算
5. 这展示了如何用 BVH 加速长程力计算（如引力、库仑力），远处粒子群用质心近似，近处逐粒子精确计算

**关键 API：**
- `cuBQL::cuda::aggregate_refit()` — 为 BVH 节点计算聚合数据
- `cuBQL::aggregateApproximate::traverse()` — 近似聚合遍历模板

**设计特点：**
- 需要 `CUDA_SEPARABLE_COMPILATION ON` 因为包含跨翻译单元的设备代码
- 聚合数据类型完全由用户自定义（此例为 `int numBodiesInSubtree`）
- 近似策略完全由用户 lambda 控制（距离阈值、聚合方式等）
