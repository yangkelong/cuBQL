# cuBQL 仓库中 float 硬编码问题汇总

本文档汇总了 cuBQL 仓库中所有**不应硬编码为 `float`、但实际写死为 `float`** 的位置。这些问题导致库在 `T=double`、`T=int`、`T=long long` 等非 float 类型时会出现**精度丢失**、**类型不匹配**甚至**内存越界**。

> **注意：** 本文档只列出"应该模板化但实际写死"的问题。像 `using vec3f = vec_t<float,3>`、`using bvh3f = BinaryBVH<float,3>` 这类类型别名属于预期设计，不在此列。

---

## 严重程度分级

- 🔴 **Critical**：会导致内存布局不匹配、越界访问、编译失败或运行时崩溃
- 🟡 **Major**：会导致精度丢失或类型不匹配，功能异常但可能不立即崩溃
- 🟢 **Minor**：局部变量或常量硬编码，影响范围有限

---

## 一、traversal/ 目录（遍历模板层）

### 1.1 shrinkingRadiusQuery.h — 收缩半径查询

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 61, 102, 124, 166, 196, 218, 249 | `sqrMaxSearchRadius` 参数硬编码为 `float`。模板参数为 `T`，但最大搜索距离用 `float` |
| 🟡 | 251, 256, 284, 285, 302, 315, 317 | 局部变量 `sqrCullDist`、`dist`、`d0`、`d1`、`farChildDist`、`leafResult` 全部硬编码 `float` |
| 🟡 | 342-343 | `__int_as_float` / `__float_as_int` 辅助函数硬编码 `float`，WideBVH 的 `ChildOrder` 排序使用 `float` 编码距离 |
| 🔴 | **413** | **模板参数为 `T, D, W`，但节点类型直接写死 `WideBVH<float,3,W>::Node`。传入 `WideBVH<double,3,W>` 会导致内存布局错误和越界访问** |
| 🟡 | 420, 454 | 局部变量 `dist2`、`maxSquareRadiusFromLeaf` 硬编码 `float` |
| 🟡 | 493-558 | 带 NodeLambda 的重载版本中，所有距离计算变量均为 `float` |
| 🟡 | 612-724 | `forEachPrim` 所有重载的 lambda 返回类型和距离参数均为 `float` |

### 1.2 fixedRadiusQuery.h — 固定半径查询

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 143-144 | `float d0` / `float d1` = `fSqrDistance_rd(...)`。`fSqrDistance_rd` 返回 `float`，但 `queryBallRadiusSquare` 是模板类型 `T` |
| 🟢 | 225 | lambda 返回类型 `->float`，虽然实际返回 `int`（TERMINATE/CONTINUE），但签名写错 |

### 1.3 fixedBoxQuery.h — 固定包围盒查询

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **31, 38, 45, 52** | `queryBox` 参数硬编码为 `box3f`（即 `box_t<float,3>`）。传入 `BinaryBVH<double,3>` 时，查询框类型不匹配 |
| 🔴 | **69-70** | **模板参数为 `T, D`，但遍历栈使用 `bvh3f::node_t::Admin`。传入 `BinaryBVH<double,3>` 或 `BinaryBVH<int,2>` 时内存布局完全不同，会导致越界访问** |
| 🔴 | **90-91** | `bvh3f::node_t n0` / `n1`。同上，节点类型硬编码为 float |

### 1.4 rayQueries.h — 射线查询

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 59, 75 | `fixedRayQuery::forEachLeaf/Prim` 的 axis-aligned ray 重载中，`bvh` 参数硬编码为 `bvh3f` |
| 🟡 | 91, 101 | `shrinkingRayQuery::forEachLeaf` 返回类型硬编码为 `float`。模板参数为 `T`，应返回 `T` |
| 🟡 | 241-243 | `fixedRayQuery::forEachLeaf` (axis-aligned) 中，`vec3f A/B`、`box3f rayAsBox` 硬编码 float。`ray_t<double>` 会丢失精度 |
| 🟡 | 350 | `ChildOrder::set(int i, float dist, uint32_t payload)` 硬编码 `float` |
| 🟡 | 485, 584 | `shrinkingRayQuery::forEachLeaf` (BinaryBVH/WideBVH 版本) 返回类型硬编码 `float` |

### 1.5 aggregateApproximate.h — 近似聚合遍历

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **137-138** | **模板参数为 `T, D`，但遍历栈使用 `bvh3f::node_t::Admin`。内存布局错误** |
| 🔴 | **157-158** | `bvh3f::node_t n0` / `n1`。同上，节点类型硬编码为 float |

---

## 二、math/ 目录（数学基础设施层）

### 2.1 conservativeDistances.h — 保守距离计算

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 24-45 | `toFloat_pos_rd` 等辅助函数**设计为返回 `float`**。虽然这是保守距离估计，但对于 `double` BVH 仍会导致精度丢失 |
| 🟡 | 48-107 | `fSquare_rd`、`fSqrLength_rd`、`fSqrDistance_rd` 通用模板版本**返回类型硬编码 `float`** |
| 🟡 | 116-248 | `fSqrDistance_rd` 的显式特化版本（`vec2f`/`box2f`、`vec3d`/`box3d` 等）**全部返回 `float`**。即使输入是 `double`，输出也是 `float` |

> **设计意图：** 作者有意让保守距离用 `float` 计算（更快，且保证保守性）。但对于 `double` 类型 BVH，这意味着距离比较时会发生 `float`→`double` 的隐式转换，保守性仍然保持，但精度降低。

### 2.2 Ray.h — 射线类型

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **35-36** | **`AxisAlignedRay` 构造函数参数硬编码 `vec3f` 和 `float`** |
| 🔴 | **38-39** | **`AxisAlignedRay` 成员变量：`vec3f origin`、`float tMin`、`float tMax` 全部硬编码** |
| 🟡 | 41 | `direction()` 返回 `vec3f` |
| 🟡 | 80-86 | `direction()` 实现中常量 `+1.f`、`-1.f`、`0.f` 硬编码 |
| 🟡 | 90 | `makeRay()` 返回 `ray_t<float>` |

> **影响：** `AxisAlignedRay` 是模板类（`axis, sign` 是模板参数），但坐标类型完全写死。这是 `crossingCount.h`、`pointInsideOutside.h` 等查询无法支持 `double` 的根本原因。

### 2.3 box.h — 包围盒

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 165-170 | `lerp` 函数参数和返回值硬编码为 `vec_t<float,D>`。对于 `box_t<double,D>` 或 `box_t<int,D>`，插值权重类型不匹配 |
| 🟡 | 194-200 | `surfaceArea(box3f box)` 只定义了 `float` 版本。`box3d` 没有重载 |

### 2.4 vec.h — 向量

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 805-806 | `distance` 函数内部使用 `sqrtf`（`float` 版本）。对于 `double` 类型应使用 `sqrt` |

### 2.5 math.h — 通用数学函数

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 26 | `CUBQL_INF` 定义为 `std::numeric_limits<float>::infinity()` |
| 🟢 | 37, 48, 52, 59 | `squareOf(float)`、`sqr(float)`、`rcp(float)`、`saturate(float)` 只定义了 `float` 版本，没有模板重载 |

---

## 三、queries/triangleData/ 目录（三角形查询层）

> **本目录是整个仓库中 float 硬编码最严重的区域。** 几乎所有查询都完全写死为 `float`，不支持任何模板类型。

### 3.1 Triangle.h — 三角形基础类型

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 30 | `sample(float u, float v)` 参数硬编码 `float`。`triangle_t<double>::sample` 仍接受 `float` 参数 |
| 🔴 | **38** | **`using Triangle = triangle_t<float>;`。整个 `triangleData` 目录都依赖这个别名** |
| 🔴 | **51, 56** | **`TriangleMesh` 中 `vertices` 硬编码 `vec3f*`，`indices` 硬编码 `vec3i*`** |
| 🟡 | 84 | `area(triangle_t<T> tri)` 返回 `float`。对于 `triangle_t<double>` 应返回 `T` |
| 🟢 | 91 | `sample()` 实现中 `1.f` 硬编码 |

### 3.2 closestPointOnAnyTriangle.h（CPAT）

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **20-48** | **整个 `CPAT` 结构体完全硬编码：`vec3f`、`bvh3f`、`Triangle`（`triangle_t<float>`）、`float`** |
| 🔴 | **34-48** | `runQuery` 所有重载的参数类型全部硬编码为 float 类型 |
| 🟢 | 81-82 | `maxQueryRadiusDistance` 局部变量 `float` |

### 3.3 anyWithinRadius.h — 半径内检测

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 29-44 | `numWithinRadius` / `anyWithinRadius` 所有参数硬编码：`bvh3f`、`vec3f`、`float` |

### 3.4 boxInsideOutsideIntersects.h — 包围盒内外判断

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 25-33 | `queryVsActualTriangles` / `queryVsTriangleBoundingBoxes` 参数硬编码：`bvh3f`、`box3f` |

### 3.5 pointInsideOutside.h — 点内外判断

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 29-32 | `pointIsInsideSurface` 参数硬编码：`bvh3f`、`vec3f` |

### 3.6 crossingCount.h — 穿越计数

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 52-54 | `signedCrossingCount` 参数硬编码：`bvh3f` |
| 🔴 | 87-115 | `CrossingCount::runQuery` 重载硬编码：`bvh3f`、`TriangleMesh`、`Ray`（`ray_t<float>`） |
| 🟢 | 148 | `dot(...) > 0.f` 硬编码常量 |

### 3.7 lineOfSight.h — 视线检测

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 27-30, 38-41 | `pointsMutuallyVisible` 参数硬编码：`bvh3f`、`vec3f`、`Ray` |
| 🟢 | 44 | `Ray queryRay(..., 0.f, 1.f)` 常量硬编码 |

### 3.8 trianglesInBox.h — 盒内三角形计数

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 41-58 | `countTrianglesIntersectingQueryBox` / `countTrianglesWhoseBoundsOverlapQueryBox` 参数硬编码：`bvh3f`、`box3f` |

### 3.9 math/pointToTriangleDistance.h — 点到三角形距离

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **16-21** | **`PointToTriangleTestResult` 核心结构体：`sqrDist` 硬编码 `float`，`P` 硬编码 `vec3f`** |
| 🔴 | 26-46 | `computeClosestPoint` 所有重载使用 `Triangle`（`triangle_t<float>`）和 `vec3f` |
| 🔴 | 56-69 | `Edge` 结构体完全硬编码 `vec3f` |
| 🟡 | 77-90 | `Edge::closestPoint` 局部变量 `float t`、`float sqrDist`、`vec3f cp` |
| 🟡 | 99-128 | `computeOneIntersection` 全部使用 `vec3f`、`float` |
| 🟢 | 110-113 | `>= 0.f` 常量硬编码 |

### 3.10 math/boxTriangleIntersections.h — 包围盒-三角形相交

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | 20-39 | 所有函数签名硬编码：`box3f`、`vec3f`、`Triangle` |
| 🟡 | 56-62, 106-110, 136-148, 197-239 | 实现中大量局部变量硬编码 `float` 和 `vec3f` |
| 🟢 | 142-147 | `vec3f front/back` 构造硬编码 |
| 🟢 | 160-161 | `float p_front/p_back` 局部变量 |
| 🟢 | 183-190 | `min3/max3` lambda 参数硬编码 `float` |

### 3.11 math/rayTriangleIntersections.h — 射线-三角形相交

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **26** | **`using RayTriangleIntersection = RayTriangleIntersection_t<float>;`** |
| 🔴 | 122-184, 187-251 | `rayIntersectsTriangle` 所有重载硬编码：`vec3f`、`float`、`Triangle`（`triangle_t<float>`）、`Ray`（`ray_t<float>`） |

---

## 四、builder/ 目录（构建器层）

### 4.1 cuda/sah_builder.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 66-100 | `evaluateSAH` 中 `bestCost`、`rAreas[]`、`leafCost`、`cost` 等局部变量硬编码 `float` |
| 🟢 | 181 | `1e-20f` 常量用于 `double` 类型的计算 |
| 🟡 | 399 | 错误信息说明 SAH builder 只支持 float3（但实际有 double 特化） |

### 4.2 cuda/sm_builder.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 40 | `TempNode::openNode.pos` 硬编码 `float` |
| 🟡 | 139-155, 219-236 | `selectSplits` 中分裂平面位置计算全部使用 `float`。模板参数是 `T`，但分裂位置用 `float` |
| 🟢 | 306-307, 362-363 | `center` 局部变量 `float` |

### 4.3 cuda/radix.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🔴 | **220** | **`finishBuildState` 内核中硬编码 `BuildState<float,D>`。模板参数是 `T`，但这里写死 `float`** |
| 🔴 | **567** | **`writeFinalNodes` 中节点硬编码为 `bvh3f::Node`** |
| 🟢 | 39, 78-79 | `vec_t(1e-20f)` 常量用于 `double` Quantizer |

### 4.4 cuda/elh_builder.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 55-78 | `edgeLengths` 返回 `float`。对于 `double` BVH 应返回 `T` |
| 🟡 | 86-121 | `evaluateELH` 中 `bestCost`、`cost` 等全部 `float` |
| 🟡 | 196-205, 330-338 | `binPrims` / `updatePrims` 中 `lo`、`hi`、`rel` 等全部硬编码 `float` |

### 4.5 cuda/gpu_builder.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 38 | SAH builder 调用时强转为 `BinaryBVH<float,3>` |

### 4.6 omp/spatialMedian.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 42 | `TempNode::openNode.pos` 硬编码 `float` |
| 🟡 | 157-167 | 分裂平面计算全部 `float` |
| 🟢 | 231 | `center` 局部变量 `float` |

---

## 五、queries/pointData/ 和 queries/common/ 目录（点查询层）

### 5.1 queries/pointData/findClosest.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 49, 80, 98, 115, 131, 146, 161, 182, 230, 280, 309, 336, 363, 390, 411, 431 | 所有 `findClosest` 重载的 `squareOfMaxQueryDistance` 参数硬编码 `float`。模板参数是 `T`，但最大查询距离用 `float` |
| 🟡 | 185, 233 | `closestSqrDist` 局部变量 `float` |
| 🟡 | 197, 245 | `sqrDist = fSqrDistance_rd(...)`。`fSqrDistance_rd` 返回 `float` |

### 5.2 queries/pointData/knn.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 55, 81 | `squareOfMaxQueryDistance` 参数 `float` |
| 🟡 | 91 | `sqrDist = fSqrDistance_rd(...)` 返回 `float` |

### 5.3 queries/common/knn.h

| 严重程度 | 行号 | 问题描述 |
|---------|------|---------|
| 🟡 | 32 | `Result::sqrDistMax` 硬编码 `float` |
| 🟡 | 41 | `Candidate::sqrDist` 硬编码 `float` |

---

## 六、最严重问题 Top 5

| 排名 | 文件 | 行号 | 严重程度 | 影响 |
|------|------|------|---------|------|
| 1 | `traversal/fixedBoxQuery.h` | 69-91 | 🔴 | 传入 `BinaryBVH<double,3>` 或 `BinaryBVH<int,2>` 时，内部使用 `bvh3f::node_t`，**内存布局完全不同，导致越界访问** |
| 2 | `traversal/shrinkingRadiusQuery.h` | 413 | 🔴 | `WideBVH<T,D,W>` 版本查询中，节点类型硬编码 `WideBVH<float,3,W>::Node`，**内存访问错误** |
| 3 | `traversal/aggregateApproximate.h` | 137-158 | 🔴 | 同样的问题，模板参数 `T,D` 但内部使用 `bvh3f::node_t` |
| 4 | `builder/cuda/radix.h` | 220, 567 | 🔴 | `BuildState<float,D>` 和 `bvh3f::Node` 硬编码。传入 `T=double` 时构建状态用 float，节点也是 float |
| 5 | `queries/triangleData/` 整个目录 | 全部 | 🔴 | 所有三角形查询（CPAT、内外判断、视线、穿越计数等）完全写死为 `float`，**完全不支持 `double`** |

---

## 修复优先级建议

### 第一阶段（Critical，必须修复）
1. `traversal/fixedBoxQuery.h` — 将 `bvh3f::node_t` 改为 `typename BinaryBVH<T,D>::Node`
2. `traversal/shrinkingRadiusQuery.h` — 将 `WideBVH<float,3,W>::Node` 改为模板类型
3. `traversal/aggregateApproximate.h` — 同上，节点类型模板化
4. `builder/cuda/radix.h` — `BuildState<T,D>` 和节点类型模板化

### 第二阶段（Major，影响 double 精度）
5. `math/Ray.h` — 将 `AxisAlignedRay` 改为 `template<typename T, int axis, int sign>`
6. `math/conservativeDistances.h` — 考虑将 `fSqrDistance_rd` 改为返回 `T`（或新增模板版本）
7. `queries/triangleData/Triangle.h` — 将 `Triangle` 改为模板别名 `template<typename T> using Triangle_t = triangle_t<T>`
8. `queries/triangleData/math/pointToTriangleDistance.h` — `PointToTriangleTestResult<T>` 模板化

### 第三阶段（Major，功能扩展）
9. `queries/triangleData/` 所有查询文件 — 全部模板化
10. `queries/pointData/` — `squareOfMaxQueryDistance` 改为 `T`
11. `queries/common/knn.h` — `sqrDistMax` / `sqrDist` 改为 `T`

### 第四阶段（Minor，代码清理）
12. `math/math.h` — `CUBQL_INF` 考虑改为模板或根据上下文推导
13. 所有局部变量 `float` → `T` 的机械性替换
