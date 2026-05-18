# traversal/ — BVH 遍历模板

## 快速理解遍历流程（先看这个）

在 cuBQL 里，典型用法是：**用户先写一个 CUDA 核函数**，然后在核函数内部调用某个查询模板的 `::forEachPrim(...)`（例如 `fixedRadiusQuery::forEachPrim`、`fixedBoxQuery::forEachPrim`、`rayQuery::forEachPrim`）。

可把过程理解为 4 步：

1. 每个线程准备自己的查询参数（例如 query 点、query 半径、query box、ray）。
2. 线程调用 `::forEachPrim(...)`，把 BVH、查询参数、以及用户 lambda 传进去。
3. 遍历模板负责走 BVH：做节点裁剪、压栈/出栈、定位命中的叶节点。
4. 对叶节点中的候选图元逐个回调你的 lambda；lambda 返回 `CUBQL_CONTINUE_TRAVERSAL` 或 `CUBQL_TERMINATE_TRAVERSAL` 来控制是否继续。

最小调用形态（示意）：

```cpp
__global__ void queryKernel(/* ... */)
{
  // 1) 构造当前线程的查询参数
  // 2) 调用遍历模板
  QueryNamespace::forEachPrim(
    [&](uint32_t primID) -> int {
      // 3) 用户自定义 per-prim 逻辑
      //    返回 CONTINUE 或 TERMINATE
      return CUBQL_CONTINUE_TRAVERSAL;
    },
    bvh,
    queryArg0, queryArg1 /* ... */);
}
```

换句话说：`forEachPrim` 是对“BVH 遍历细节”的封装层，你只需要实现“每命中一个图元要做什么”。

该目录提供 BVH 的通用遍历模板（traversal template），是 cuBQL 查询系统的核心基础设施。所有遍历模板都采用**回调驱动（callback-driven）**设计：用户提供一个 lambda 函数，遍历模板负责遍历 BVH 并在遇到候选图元/叶节点时调用该 lambda。

---

## 目录结构

```
traversal/
├── fixedAnyShapeQuery.h      # 通用宏定义和基础设施
├── shrinkingRadiusQuery.h    # 收缩半径查询（最近点、kNN）
├── fixedRadiusQuery.h        # 固定半径查询（球内图元）
├── fixedBoxQuery.h           # 固定包围盒查询（盒内/重叠图元）
├── rayQueries.h              # 射线查询（光线追踪、穿越计数）
└── aggregateApproximate.h    # 近似聚合遍历（N-body、力计算）
```

---

## 1. fixedAnyShapeQuery.h

**通用基础设施**，为所有固定形状查询提供公共定义。

```cpp
#define CUBQL_TERMINATE_TRAVERSAL 1  // 终止遍历
#define CUBQL_CONTINUE_TRAVERSAL  0  // 继续遍历
```

所有固定形状查询的 lambda 回调都应返回这两个值之一。

---

## 2. shrinkingRadiusQuery.h

**收缩半径查询** — 查询半径在遍历过程中可以动态缩小的查询模式。

### 核心函数

```cpp
namespace cuBQL::shrinkingRadiusQuery {
  template<typename T, int D, typename Lambda>
  void forEachPrim(Lambda lambda, bvh_t<T,D> bvh, vec_t<T,D> queryPoint,
                   float sqrMaxSearchRadius = CUBQL_INF);

  template<typename T, int D, int W, typename Lambda>
  void forEachPrim(Lambda lambda, WideBVH<T,D,W> bvh, vec_t<T,D> queryPoint,
                   float sqrMaxSearchRadius = CUBQL_INF);
}
```

### Lambda 签名

```cpp
float perPrimLambda(uint32_t primID);
```

**返回值：** 新的最大搜索半径的**平方**（返回更大的值会被忽略）

**特殊返回值：**
- `< 0`：立即终止遍历

### 适用场景

| 查询类型 | 说明 |
|---------|------|
| **最近点查找** | 找到更近的点后缩小搜索半径 |
| **kNN 查询** | 维护 k 个最近候选，半径逐渐缩小 |
| **最近表面点** | CPAT（closest-point-on-any-triangle）查询 |

**特点：** 遍历顺序是**无序的**（unordered），不保证 front-to-back；但会利用保守距离测试跳过不可能包含更近点的子树。

---

## 3. fixedRadiusQuery.h

**固定半径查询** — 在固定大小的查询球内查找所有候选图元/叶节点。

### 核心函数

```cpp
namespace cuBQL::fixedRadiusQuery {
  // 逐图元遍历
  template<typename T, int D, typename PerPrimLambda>
  void forEachPrim(PerPrimLambda lambda, bvh_t<T,D> bvh,
                   vec_t<T,D> queryBallCenter, T queryBallRadiusSquare, bool dbg=false);

  // 逐叶遍历（lambda 接收整个叶节点的 primID 数组）
  template<typename T, int D, typename PerLeafLambda>
  void forEachLeaf(PerLeafLambda lambda, bvh_t<T,D> bvh,
                   vec_t<T,D> queryBallCenter, T queryBallRadiusSquare, bool dbg=false);
}
```

### Lambda 签名

```cpp
// forEachPrim 版本
int perPrimLambda(int primID);  // 返回 TERMINATE/CONTINUE

// forEachLeaf 版本
int perLeafLambda(const uint32_t *primIDs, size_t numPrims);  // 返回 TERMINATE/CONTINUE
```

### 适用场景

| 查询类型 | 说明 |
|---------|------|
| **半径内检测** | 检查查询点周围是否存在图元 |
| **范围查询** | 统计/收集球内所有图元 |

**注意：** `queryBallRadiusSquare` 是**平方半径**，不是原始半径。

---

## 4. fixedBoxQuery.h

**固定包围盒查询** — 查找与给定轴对齐包围盒（AABB）重叠或包含的所有图元/叶节点。

### 核心函数

```cpp
namespace cuBQL::fixedBoxQuery {
  template<typename T, int D, typename Lambda>
  void forEachPrim(Lambda lambda, const BinaryBVH<T,D> bvh,
                   const box_t<T,D> queryBox, bool dbg=false);

  template<typename T, int D, typename Lambda>
  void forEachLeaf(Lambda lambda, const BinaryBVH<T,D> bvh,
                   const box_t<T,D> queryBox, bool dbg=false);

  // WideBVH 重载版本（同上，支持 WideBVH<T,D,W>）
}
```

### Lambda 签名

```cpp
int perPrimLambda(int primID);     // 返回 TERMINATE/CONTINUE
int perLeafLambda(const uint32_t *primIDs, size_t numPrims);  // 返回 TERMINATE/CONTINUE
```

### 适用场景

| 查询类型 | 说明 |
|---------|------|
| **盒-图元相交** | 统计与查询盒相交的三角形数量 |
| **空间范围查询** | 收集某个区域内的所有图元 |
| **网格单元测试** | 判断网格单元与表面的内外/相交关系 |

---

## 5. fixedPointQuery.h

**固定点查询** — 查找包含给定空间点的所有图元/叶节点。

### 核心函数

```cpp
namespace cuBQL::fixedPointQuery {
  template<typename T, int D, typename Lambda>
  void forEachPrim(Lambda lambda, const BinaryBVH<T,D> bvh,
                   const vec_t<T,D> queryPoint, bool dbg=false);

  template<typename T, int D, typename Lambda>
  void forEachLeaf(Lambda lambda, const BinaryBVH<T,D> bvh,
                   const vec_t<T,D> queryPoint, bool dbg=false);

  // WideBVH 重载版本（同上，支持 WideBVH<T,D,W>）
}
```

### 与 fixedBoxQuery 的区别

| 特性 | fixedBoxQuery | fixedPointQuery |
|------|---------------|-----------------|
| **查询对象** | `box_t<T,D>`（包围盒） | `vec_t<T,D>`（点） |
| **判断条件** | `queryBox.overlaps(node.bounds)` | `contains(node.bounds, queryPoint)` |
| **语义** | 盒与节点有交集 | 点落在节点内部 |

### 适用场景

| 查询类型 | 说明 |
|---------|------|
| **点包含检测** | 判断某点位于哪些图元内部 |
| **空间采样** | 沿网格采样点，收集所在图元 |
| **碰撞检测** | 检测粒子/点是否进入某区域 |

---

## 6. rayQueries.h

**射线查询** — 沿射线遍历 BVH，检测与射线路径相交的图元/叶节点。

### 命名空间结构

```cpp
cuBQL::fixedRayQuery      // 固定射线（ray.tMax 不变）
cuBQL::shrinkingRayQuery  // 收缩射线（ray.tMax 可缩短）
cuBQL::shrinkingRayQuery::twoLevel  // 两级 BVH（TLAS/BLAS）
```

### fixedRayQuery（固定射线）

```cpp
namespace cuBQL::fixedRayQuery {
  template<typename Lambda, typename T>
  void forEachLeaf(Lambda lambda, BinaryBVH<T,3> bvh, ray_t<T> ray, bool dbg=false);

  template<typename Lambda, typename T, int W>
  void forEachLeaf(Lambda lambda, WideBVH<T,3,W> bvh, ray_t<T> ray, bool dbg=false);

  template<typename Lambda, typename bvh_t, typename T>
  void forEachPrim(Lambda lambda, bvh_t bvh, ray_t<T> ray, bool dbg=false);

  // 轴对齐射线（硬编码 float）
  template<int axis, int sign, typename Lambda>
  void forEachLeaf(Lambda lambda, bvh3f bvh, AxisAlignedRay<axis,sign> ray);

  template<int axis, int sign, typename Lambda>
  void forEachPrim(Lambda lambda, bvh3f bvh, AxisAlignedRay<axis,sign> ray);
}
```

### shrinkingRayQuery（收缩射线）

```cpp
namespace cuBQL::shrinkingRayQuery {
  template<typename Lambda, typename T>
  float forEachLeaf(Lambda lambda, BinaryBVH<T,3> bvh, ray_t<T> ray, bool dbg=false);

  template<typename Lambda, typename T, int W>
  float forEachLeaf(Lambda lambda, WideBVH<T,3,W> bvh, ray_t<T> ray, bool dbg=false);

  template<typename Lambda, typename bvh_t, typename T>
  void forEachPrim(Lambda lambda, bvh_t bvh, ray_t<T> &ray, bool dbg=false);
}
```

**返回值：** 收缩后的 `ray.tMax`（最近相交距离）

### Lambda 签名

```cpp
// fixedRayQuery::forEachPrim
int perPrimLambda(uint32_t primID);  // 返回 TERMINATE/CONTINUE

// shrinkingRayQuery::forEachPrim
// 用户直接修改传入的 ray.tMax，不需要返回值
```

### 适用场景

| 查询类型 | 命名空间 | 说明 |
|---------|---------|------|
| **视线检测** | `fixedRayQuery` | 两点之间是否被遮挡 |
| **穿越计数** | `fixedRayQuery` | 统计射线与三角形交叉次数 |
| **光线追踪（最近击中）** | `shrinkingRayQuery` | 找到最近交点，缩小 tMax 跳过远处子树 |
| **两级 BVH 光线追踪** | `shrinkingRayQuery::twoLevel` | TLAS+BLAS 场景（如实例化网格） |

---

## 6. aggregateApproximate.h

**近似聚合遍历** — 用于 N-body 风格问题，允许用子树的聚合数据近似替代逐图元计算。

### 核心思想

用户提供三类回调：
1. **聚合数据**：每个 BVH 节点预计算的汇总信息（如子树中所有物体的质量和质心）
2. **近似测试**：判断当前子树是否可以用聚合数据近似求解，返回 `true` 则跳过该子树
3. **逐图元处理**：当遍历到达叶节点且未被近似跳过时调用

### 核心函数

```cpp
namespace cuBQL::aggregateApproximate {
  template<typename T, int D,
           typename aggregateNodeData_t,
           typename primitive_t,
           typename result_t,
           typename query_t,
           typename approximateSubtreeFct_t,
           typename perPrimFct_t>
  void traverse(BinaryBVH<T,D> bvh,
                aggregateNodeData_t aggregateNodeData[],
                const primitive_t primitives[],
                result_t &result,
                const query_t &queryPoint,
                approximateSubtreeFct_t approximateSubtree,
                perPrimFct_t perPrim);
}
```

### Lambda 签名

```cpp
// 近似测试
bool approximateSubtree(bvh_t bvh, aggregateNodeData_t aggData[],
                        int nodeID, result_t &result, query_t query);

// 逐图元处理
void perPrim(result_t &result, const query_t &queryPoint,
             int primID, const primitive_t prims[]);
```

### 适用场景

| 查询类型 | 说明 |
|---------|------|
| **N-body 力计算** | 远处物体组用质心近似，近处逐物体精确计算 |
| **聚合统计** | 在足够粗的层次上提前汇总数据 |

---

## 遍历模板对比表

| 模板 | 查询形状 | BVH 类型 | 遍历特性 | 典型用途 |
|------|---------|---------|---------|---------|
| `shrinkingRadiusQuery` | 球（半径可变） | Binary/Wide | 无序，半径收缩 | 最近点、kNN、CPAT |
| `fixedRadiusQuery` | 球（半径固定） | Binary/Wide | 无序 | 半径内检测、范围查询 |
| `fixedBoxQuery` | AABB | Binary/Wide | 无序 | 盒相交、空间范围查询 |
| `fixedRayQuery` | 射线 | Binary/Wide | 无序 | 视线检测、穿越计数 |
| `shrinkingRayQuery` | 射线（tMax 可变） | Binary/Wide | front-to-back | 光线追踪（最近击中） |
| `aggregateApproximate` | 用户自定义 | Binary | 无序，支持近似跳过 | N-body、聚合计算 |

---

## 设计特点

- **模板化**：支持任意标量类型 `T` 和维度 `D`（但部分遍历如射线查询限制为 `D=3`）
- **Lambda 驱动**：用户通过回调函数控制查询的具体行为
- **双平台**：`__cubql_both` 标记，可在 host 和 device 上调用
- **BVH 类型无关**：同时支持 `BinaryBVH` 和 `WideBVH`
- **返回值语义**：
  - `shrinkingRadiusQuery`：返回新的**平方**半径
  - `fixed*` 查询：返回 `TERMINATE/CONTINUE`
  - `shrinkingRayQuery`：修改 `ray.tMax` 本身
