# queries/common — 通用查询辅助工具

该目录包含各类查询共享的基础设施，与具体数据类型（点或三角形）无关。

---

## 文件列表

| 文件 | 说明 |
|------|------|
| `knn.h` | k 近邻（kNN）查询的通用候选管理工具 |

---

## knn.h

提供 kNN 查询所需的**候选列表管理**功能，独立于具体的距离计算和 BVH 遍历方式。

### 核心类型

```cpp
namespace cuBQL::knn {
  struct Result {
    int   numFound;      // 已找到的候选数量
    float sqrDistMax;    // 最远候选的平方距离（或 INFINITY）
  };

  struct Candidate {
    int   primID;        // 候选图元索引
    float sqrDist;       // 到该候选的平方距离
  };
}
```

### 核心函数

```cpp
void insert_linear(Candidate *candidates,
                   int        maxCandidates,
                   Candidate  newCandidate,
                   Result    &result);
```

**功能：** 将新候选按距离插入已排序的候选数组中。

- 如果 `numFound < maxCandidates`：直接插入并保持升序
- 如果已满：只有当新候选比当前最远的更近时才替换
- 始终维护 `sqrDistMax` 为当前最远候选的距离

**使用场景：** 任何需要维护 kNN 候选列表的查询都会调用此函数（如 `queries/pointData/knn.h`）。

---

## 设计原则

- **数据无关**：不依赖具体是点数据还是三角形数据
- **距离无关**：只操作已经计算好的平方距离 `sqrDist`
- **头文件实现**：`__cubql_both` 标记，可在 host 和 device 上调用
