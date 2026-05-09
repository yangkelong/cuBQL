# queries/pointData — 点数据查询

该目录提供基于 BVH 的点数据几何查询，支持在点云上执行最近点查找和 k 近邻搜索。

---

## 文件列表

| 文件 | 说明 |
|------|------|
| `findClosest.h` | 最近点查询（find closest point） |
| `knn.h` | k 近邻查询（k-nearest neighbor） |

---

## findClosest.h

在点云上执行**最近点查询**。

### 核心函数

```cpp
template<typename T, int D>
inline __cubql_both
int findClosest(BinaryBVH<T,D>    bvhOverPoints,
                const vec_t<T,D> *points,
                vec_t<T,D>        queryPoint,
                float squareOfMaxQueryDistance = PosInfTy());
```

**功能：** 返回离 `queryPoint` 最近的点的索引，如果在 `squareOfMaxQueryDistance` 范围内找不到则返回 `-1`。

**重载版本：**
- `BinaryBVH<T,D>` 版本：适用于二叉 BVH
- `WideBVH<T,D,W>` 版本：适用于宽 BVH（Wide BVH）

**实现原理：** 基于 `shrinkingRadiusQuery::forEachPrim` 遍历模板，查询半径随着找到更近的点而动态收缩。

**注意事项：**
- 当有多个点距离相同时，不保证返回哪一个（但对同一 BVH 的连续查询结果一致）
- `squareOfMaxQueryDistance` 是**平方距离**，不是原始距离

---

## knn.h

在点云上执行 **k 近邻查询**。

### 核心函数

```cpp
template<typename T, int D>
inline __cubql_both
knn::Result findKNN(knn::Candidate *foundCandidates,
                    int             maxN,
                    BinaryBVH<T,D>  bvhOverPoints,
                    const vec_t<T,D> *points,
                    vec_t<T,D>      queryPoint,
                    float squareOfMaxQueryDistance = PosInfTy());
```

**功能：** 找到离 `queryPoint` 最近的 `maxN` 个点，结果写入 `foundCandidates` 数组。

**参数：**
- `foundCandidates`：调用者预分配的数组，长度至少为 `maxN`
- `maxN`：要找的邻居数量（kNN 中的 k）
- `squareOfMaxQueryDistance`：最大搜索范围的平方距离（默认无穷大）

**返回值：** `knn::Result` 包含实际找到的候选数和最远候选的平方距离。

**实现原理：** 同样基于 `shrinkingRadiusQuery`，使用 `queries/common/knn.h` 中的 `insert_linear` 维护候选列表。

---

## 设计特点

- **模板化**：支持任意标量类型 `T` 和维度 `D`
- **双平台**：`__cubql_both` 标记，可在 host 和 device 上调用
- **统一遍历**：均基于 `shrinkingRadiusQuery` 遍历模板实现
- **输入假设**：BVH 必须构建在 `points[]` 数组上，primID 对应点的索引
