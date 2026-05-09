# queries/triangleData — 三角形数据查询

该目录提供基于 BVH 的三角形网格几何查询，包括最近表面点、内外判断、视线检测、穿越计数等功能。所有查询当前硬编码为 `float3`（即 `bvh3f`、`vec3f`、`Triangle = triangle_t<float>`）。

---

## 文件列表

| 文件 | 说明 |
|------|------|
| `Triangle.h` | 三角形类型定义和基础操作 |
| `anyWithinRadius.h` | 半径内三角形检测 |
| `boxInsideOutsideIntersects.h` | 包围盒与网格的内外/相交判断 |
| `closestPointOnAnyTriangle.h` | 最近表面点查询（CPAT） |
| `crossingCount.h` | 射线-三角形穿越计数 |
| `lineOfSight.h` | 两点间视线是否被遮挡 |
| `pointInsideOutside.h` | 点是否在封闭网格内部 |
| `trianglesInBox.h` | 查询与包围盒相交的三角形 |
| `math/boxTriangleIntersections.h` | 包围盒-三角形相交测试 |
| `math/pointToTriangleDistance.h` | 点到三角形距离计算 |
| `math/rayTriangleIntersections.h` | 射线-三角形相交测试 |

---

## Triangle.h

三角形的基础类型定义。

```cpp
template<typename T>
struct triangle_t {
  using vec3 = vec_t<T,3>;
  using box3 = box_t<T,3>;

  vec3 a, b, c;                     // 三个顶点
  inline __cubql_both box3 bounds() const;
  inline __cubql_both vec3 normal() const;
  inline __cubql_both vec3 sample(float u, float v) const;
};

using Triangle = triangle_t<float>;  // 当前默认 float 类型

struct TriangleMesh {
  vec3f *vertices;   // 顶点数组
  vec3i *indices;    // 索引数组
  int numVertices, numIndices;
  inline __cubql_both Triangle getTriangle(int i) const;
};
```

---

## closestPointOnAnyTriangle.h（CPAT）

**最近表面点查询** — 找到离查询点最近的三角形表面点。

```cpp
struct CPAT : public PointToTriangleTestResult {
  int triangleIdx = -1;  // 最近三角形索引，-1 表示未找到

  void runQuery(const Triangle *triangles,
                const bvh3f     bvh,
                const vec3f     queryPoint,
                float maxQueryRadius = CUBQL_INF);

  void runQuery(const vec3f *mesh_vertices,
                const vec3i *mesh_indices,
                const bvh3f  bvh,
                const vec3f  queryPoint,
                float maxQueryRadius = CUBQL_INF);
```

**两种输入模式：**
1. **Triangle 数组**：直接传入 `Triangle` 数组（如 `loadOBJ` 返回的格式）
2. **顶点+索引**：传入分离的顶点和索引数组（如 `TriangleMesh` 格式）

**实现原理：** 基于 `shrinkingRadiusQuery::forEachPrim`，对每个候选三角形调用 `computeClosestPoint` 计算最近点，动态收缩搜索半径。

---

## anyWithinRadius.h

**半径内三角形检测** — 检查查询点附近是否存在三角形。

```cpp
template<typename GetTriangleLambda>
int numWithinRadius(bvh3f bvh,
                    GetTriangleLambda getTriangle,
                    vec3f queryBallCenter,
                    float queryBallRadius,
                    int maxNumToLookFor = INT_MAX);

template<typename GetTriangleLambda>
bool anyWithinRadius(bvh3f bvh,
                     GetTriangleLambda getTriangle,
                     vec3f queryBallCenter,
                     float queryBallRadius);
```

- `numWithinRadius`：返回半径内找到的三角形数量（支持提前退出）
- `anyWithinRadius`：只要找到至少一个就返回 `true`

**实现原理：** 基于 `fixedRadiusQuery::forEachPrim`。

---

## crossingCount.h

**射线-三角形穿越计数** — 沿坐标轴发射射线，统计与三角形的带符号穿越次数。

```cpp
template<int axis, int sign, typename GetTriangleLambda>
int signedCrossingCount(bvh3f bvh,
                        GetTriangleLambda getTriangle,
                        AxisAlignedRay<axis,sign> ray);

struct CrossingCount {
  // 提供 device-side compute() 方法
};
```

**原理：**
- 射线击中三角形正面（法线与射线同向）：计数 -1（穿出）
- 射线击中三角形背面：计数 +1（穿入）
- 对于正确封闭且法向朝外的网格，内部点穿越计数为 +1，外部为 0

**用途：** 是 `pointInsideOutside.h` 实现点内外判断的基础。

---

## pointInsideOutside.h

**点内外判断** — 判断查询点是否在封闭三角形网格内部。

```cpp
template<typename GetTriangleLambda>
bool pointIsInsideSurface(bvh3f bvh,
                          GetTriangleLambda getTriangle,
                          vec3f queryPoint,
                          bool dbg = false);
```

**原理：** 沿 6 个坐标轴方向（±X, ±Y, ±Z）发射射线，调用 `signedCrossingCount`，取多数投票（majority vote）结果。这是为了应对射线恰好穿过边或顶点导致的计数歧义。

---

## boxInsideOutsideIntersects.h

**包围盒与网格关系判断** — 判断查询盒相对于网格的位置。

```cpp
typedef enum { INSIDE=0, OUTSIDE, INTERSECTS } result_t;

template<typename GetTriangleLambda>
result_t queryVsActualTriangles(bvh3f bvh, GetTriangleLambda getTriangle, box3f queryBox);

template<typename GetTriangleLambda>
result_t queryVsTriangleBoundingBoxes(bvh3f bvh, GetTriangleLambda getTriangle, box3f queryBox);
```

- `queryVsActualTriangles`：精确测试（检查三角形是否与盒真正相交）
- `queryVsTriangleBoundingBoxes`：保守快速测试（只检查三角形包围盒是否重叠）

**原理：** 先检查是否有三角形与盒相交（`INTERSECTS`）；若无，则取盒中心做 `pointIsInsideSurface` 判断（`INSIDE` 或 `OUTSIDE`）。

---

## lineOfSight.h

**视线检测** — 判断两点之间是否有三角形遮挡。

```cpp
template<typename GetTriangleLambda>
bool pointsMutuallyVisible(bvh3f bvh,
                           GetTriangleLambda getTriangle,
                           vec3f pointA,
                           vec3f pointB);
```

**原理：** 从 `pointA` 向 `pointB` 发射射线，遍历 BVH 检测是否与任何三角形相交。一旦发现相交立即终止遍历。

---

## trianglesInBox.h

**与包围盒相交的三角形计数**。

```cpp
template<typename GetTrianglesLambda>
int countTrianglesIntersectingQueryBox(bvh3f bvh, GetTrianglesLambda getTriangle,
                                       box3f queryBox, int maxIntersectionsToLookFor = INT_MAX);

template<typename GetTrianglesLambda>
int countTrianglesWhoseBoundsOverlapQueryBox(bvh3f bvh, GetTrianglesLambda getTriangle,
                                             box3f queryBox, int maxIntersectionsToLookFor = INT_MAX);
```

- `countTrianglesIntersectingQueryBox`：精确相交测试（三角形与盒的实际几何相交）
- `countTrianglesWhoseBoundsOverlapQueryBox`：保守测试（仅检查三角形包围盒是否与查询盒重叠）

**用途：** 常用于 `boxInsideOutsideIntersects.h` 的预处理。

---

## math/ 子目录

| 文件 | 说明 |
|------|------|
| `pointToTriangleDistance.h` | 计算点到三角形的最近点及距离，支持多种退化情况（投影在内部、边上、顶点） |
| `rayTriangleIntersections.h` | Moller-Trumbore 风格的射线-三角形相交测试 |
| `boxTriangleIntersections.h` | 包围盒-三角形相交测试（Separating Axis Theorem） |

---

## 设计特点

- **Lambda 驱动**：几乎所有查询都接受 `getTriangle(primID) -> Triangle` lambda，允许灵活的数据布局
- **硬编码 float3**：当前版本 `bvh3f`、`vec3f`、`Triangle` 均为 float 类型，不支持 double
- **遍历模板复用**：分别基于 `shrinkingRadiusQuery`、`fixedRadiusQuery`、`fixedRayQuery`、`fixedBoxQuery`
- **设备端可调用**：所有查询标记 `__cubql_both`，可在 kernel 内直接调用
