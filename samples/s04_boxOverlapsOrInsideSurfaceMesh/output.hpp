#pragma once

#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include "cuBQL/bvh.h"
#include "../common/loadOBJ.h"
#include "stl.h"

#ifdef CUBQL_HAVE_TECIO
#include "TECIO.h"
#endif

/*!
 * @brief 将顶点/索引数据输出为二进制 STL 文件
 * 
 * 直接接收内存中的顶点和索引数组，通过 OpenSTL 库输出为二进制 STL 格式。
 * 自动计算每个三角形的法向量。
 * 
 * @param vertices    顶点坐标数组（vec3f）
 * @param indices     三角形索引数组（vec3i），每个元素是三个顶点索引
 * @param outFileName 输出 STL 文件路径（二进制格式）
 */
inline void outputStl(const std::vector<cuBQL::vec3f> &vertices,
                      const std::vector<cuBQL::vec3i> &indices,
                      const std::string &outFileName){
    std::vector<openstl::Triangle> stlTriangles;
    stlTriangles.reserve(indices.size());
    
    for (const auto &idx : indices) {
        openstl::Triangle tri;
        
        // 获取三个顶点
        cuBQL::vec3f v0 = vertices[idx.x];
        cuBQL::vec3f v1 = vertices[idx.y];
        cuBQL::vec3f v2 = vertices[idx.z];
        
        // 填充顶点数据（cuBQL::vec3f -> openstl::Vec3）
        tri.v0 = {v0.x, v0.y, v0.z};
        tri.v1 = {v1.x, v1.y, v1.z};
        tri.v2 = {v2.x, v2.y, v2.z};
        
        // 计算法向量：normalize(cross(v1-v0, v2-v0))
        cuBQL::vec3f e1 = v1 - v0;
        cuBQL::vec3f e2 = v2 - v0;
        cuBQL::vec3f n  = cuBQL::cross(e1, e2);
        float len = cuBQL::length(n);
        if (len > 0.0f) {
            n = n * (1.0f / len);
        }
        tri.normal = {n.x, n.y, n.z};
        
        tri.attribute_byte_count = 0;
        stlTriangles.push_back(tri);
    }
    
    // 序列化为二进制 STL 文件
    openstl::serialize(stlTriangles, outFileName, openstl::StlFormat::Binary);
    std::cout << "[outputStl] Saved " << stlTriangles.size() 
              << " triangles to " << outFileName << std::endl;
}

/*!
 * @brief 将 OBJ 文件转换为二进制 STL 文件
 * 
 * 使用 cuBQL 的 loadOBJ 加载 OBJ 模型，然后通过 OpenSTL 库输出为二进制 STL 格式。
 * 自动计算每个三角形的法向量。
 * 
 * @param inFileName  输入 OBJ 文件路径
 * @param outFileName 输出 STL 文件路径（二进制格式）
 */
inline void obj2stl(const std::string &inFileName, const std::string &outFileName){
    std::vector<cuBQL::vec3f> vertices;
    std::vector<cuBQL::vec3i> indices;
    cuBQL::samples::loadOBJ(indices, vertices, inFileName);
    outputStl(vertices, indices, outFileName);
}

/*!
 * @brief 将体素计算结果输出为 Tecplot 二进制 .plt 文件
 * 
 * 使用 Tecplot 官方 TECIO 库（TECINI142 / TECZNE142 / TECDAT142 / TECEND142）
 * 生成标准二进制 .plt 文件，可直接在 Tecplot 360 中打开。
 * 
 * 需要 CMake 定义 CUBQL_HAVE_TECIO=1 并链接 libtecio.so。
 * 
 * @param worldBounds   世界空间包围盒
 * @param dims          体素网格分辨率 (nx, ny, nz)
 * @param result        计算结果数组，长度为 dims.x*dims.y*dims.z
 * @param outFileName   输出文件路径（建议扩展名 .plt）
 */
inline void outputResToBinPlt(cuBQL::box3f worldBounds, 
                              const cuBQL::vec3i &dims, 
                              const std::vector<float> &result,
                              const std::string &outFileName){
#if !defined(CUBQL_HAVE_TECIO)
    std::cerr << "[outputResToBinPlt] TECIO library not available; "
              << "rebuild with -DCUBQL_HAVE_TECIO=1 and link libtecio" << std::endl;
    return;
#else
    int ni = dims.x;
    int nj = dims.y;
    int nk = dims.z;
    int n_cell = ni * nj * nk;                      // 格心数量 = iblank 数量
    int n_vert = (ni + 1) * (nj + 1) * (nk + 1);    // 格点数量 = X/Y/Z 数量
    
    // 准备数据：X/Y/Z 是格点坐标（顶点），iblank 是格心值
    std::vector<float> data(n_vert * 3 + n_cell);
    // 1) 格点坐标 X, Y, Z
    for (int iz = 0; iz <= nk; ++iz) {
        for (int iy = 0; iy <= nj; ++iy) {
            for (int ix = 0; ix <= ni; ++ix) {
                int idx = ix + iy * (ni+1) + iz * (ni+1) * (nj+1);
                cuBQL::vec3f f = cuBQL::vec3f((float)ix / (float)ni,
                                              (float)iy / (float)nj,
                                              (float)iz / (float)nk);
                cuBQL::vec3f pos = worldBounds.lerp(f);
                data[idx]            = pos.x;
                data[idx + n_vert]   = pos.y;
                data[idx + 2*n_vert] = pos.z;
            }
        }
    }
    // 2) 格心值 iblank
    for (int i = 0; i < n_cell; ++i) {
        data[3*n_vert + i] = result[i];
    }
    
    // --- TECIO 写入流程 ---
    INTEGER4 Debug     = 0;
    INTEGER4 VIsDouble = 0;  // 0: float
    INTEGER4 FileType  = 0;  // 0=Full (grid + solution)
    INTEGER4 fileFormat = 0; // 0 == PLT, 1 == SZPLT
    // 1. 初始化文件
    (void)TECINI142((char*)"Box Inside/Outside/Intersects Result",
                  (char*)"X Y Z iblank",
                  const_cast<char*>(outFileName.c_str()),
                  (char*)".",
                  &fileFormat,
                  &FileType,
                  &Debug,
                  &VIsDouble);
    
    // Zone 参数
    constexpr INTEGER4 ICellMax                 = 0;
    constexpr INTEGER4 JCellMax                 = 0;
    constexpr INTEGER4 KCellMax                 = 0;
    constexpr INTEGER4 DIsDouble                = 0;
    constexpr double   SolTime                  = 0.0;
    constexpr INTEGER4 StrandID                 = 0;
    constexpr INTEGER4 ParentZn                 = 0;
    constexpr INTEGER4 IsBlock                  = 1;
    constexpr INTEGER4 NFConns                  = 0;
    constexpr INTEGER4 FNMode                   = 0;
    constexpr INTEGER4 TotalNumFaceNodes        = 1;
    constexpr INTEGER4 TotalNumBndryFaces       = 1;
    constexpr INTEGER4 TotalNumBndryConnections = 1;
    // X,Y,Z 在格点(1)，iblank 在格心(0)
    constexpr INTEGER4 ValueLocationArray[5]    = {1, 1, 1, 0};
    constexpr INTEGER4 ShrConn                  = 0;
    
    // 2. 创建 Ordered Zone
    // I,J,K 是顶点维度 = 体素维度 + 1
    INTEGER4 ZoneType = ZONETYPE_ORDERED;
    INTEGER4 IMax = ni + 1;
    INTEGER4 JMax = nj + 1;
    INTEGER4 KMax = nk + 1;
    
    char zone_name[] = "zone1";
    (void)TECZNE142(zone_name,
                  &ZoneType,
                  &IMax, &JMax, &KMax,
                  &ICellMax, &JCellMax, &KCellMax,
                  &SolTime, &StrandID, &ParentZn,
                  &IsBlock, &NFConns, &FNMode,
                  &TotalNumFaceNodes, &TotalNumBndryFaces, &TotalNumBndryConnections,
                  NULL,
                  ValueLocationArray,
                  NULL,
                  &ShrConn);
    
    // 3. 写入数据：X, Y, Z（格点）, iblank（格心）
    INTEGER4 III = n_vert;
    (void)TECDAT142(&III, data.data(),             &DIsDouble); // X
    (void)TECDAT142(&III, data.data() + n_vert,    &DIsDouble); // Y
    (void)TECDAT142(&III, data.data() + 2*n_vert,  &DIsDouble); // Z
    // iblank 在格心，数量 = n_cell
    III = n_cell;
    (void)TECDAT142(&III, data.data() + 3*n_vert,  &DIsDouble); // iblank
    
    // 4. 结束
    (void)TECEND142();
    
    std::cout << "[outputResToBinPlt] Saved Tecplot binary .plt to " << outFileName 
              << " (dims=" << ni << "x" << nj << "x" << nk << ")" << std::endl;
#endif
}

/*!
 * @brief 将体素计算结果输出为 Tecplot ASCII 格式文件（BLOCK 格式）
 * 
 * 输出结构化网格，I,J,K 为顶点（格点）维度：
 *   - dims=(ni,nj,nk) 是体素（cell）数量
 *   - 顶点维度 = (ni+1, nj+1, nk+1)
 *   - X,Y,Z 为格点坐标（node-centered，默认）
 *   - iblank 为格心值（cell-centered）
 * 
 * 参考格式：
 *   Title="xxx"
 *   VARIABLES = "X", "Y", "Z", "iblank"
 *   Zone T="zone1", I=ni+1, J=nj+1, K=nk+1, DATAPACKING=BLOCK, VARLOCATION=([4]=CELLCENTERED)
 *   <所有 X 值，共 (ni+1)(nj+1)(nk+1) 个>
 *   <所有 Y 值>
 *   <所有 Z 值>
 *   <所有 iblank 值，共 ni*nj*nk 个>
 * 
 * @param worldBounds   世界空间包围盒
 * @param dims          体素网格分辨率 (nx, ny, nz)
 * @param result        计算结果数组，长度为 dims.x*dims.y*dims.z
 * @param outFileName   输出文件路径（建议扩展名 .dat 或 .plt）
 */
inline void outputResToAsciiPlt(cuBQL::box3f worldBounds, 
                                const cuBQL::vec3i &dims, 
                                const std::vector<float> &result, 
                                const std::string &outFileName){
    std::ofstream out(outFileName);
    if (!out) {
        std::cerr << "[outputResToAsciiPlt] Failed to open " << outFileName << " for writing" << std::endl;
        return;
    }
    
    int ni = dims.x;
    int nj = dims.y;
    int nk = dims.z;
    int n_cell = ni * nj * nk;                        // 格心数量 = iblank 数量
    int n_vert = (ni + 1) * (nj + 1) * (nk + 1);      // 格点数量 = X/Y/Z 数量
    
    // 准备格点坐标数据（顶点）
    std::vector<float> X(n_vert), Y(n_vert), Z(n_vert);
    for (int iz = 0; iz <= nk; ++iz) {
        for (int iy = 0; iy <= nj; ++iy) {
            for (int ix = 0; ix <= ni; ++ix) {
                int idx = ix + iy * (ni+1) + iz * (ni+1) * (nj+1);
                cuBQL::vec3f f = cuBQL::vec3f((float)ix / (float)ni,
                                              (float)iy / (float)nj,
                                              (float)iz / (float)nk);
                cuBQL::vec3f pos = worldBounds.lerp(f);
                X[idx] = pos.x;
                Y[idx] = pos.y;
                Z[idx] = pos.z;
            }
        }
    }
    
    // Tecplot 文件头
    // I,J,K = 顶点维度; iblank 位于格心
    out << "Title=\"Box Inside/Outside/Intersects Result\"\n";
    out << "VARIABLES = \"X\", \"Y\", \"Z\", \"iblank\"\n";
    out << "Zone T=\"zone1\", I=" << (ni+1) << ", J=" << (nj+1) << ", K=" << (nk+1) 
        << ", DATAPACKING=BLOCK, VARLOCATION=([4]=CELLCENTERED)\n";
    
    // BLOCK 格式：按变量顺序输出
    // 变量1: X（格点）
    for (int i = 0; i < n_vert; ++i) {
        out << X[i];
        if ((i + 1) % (ni+1) == 0) out << "\n";
        else out << " ";
    }
    
    // 变量2: Y（格点）
    for (int i = 0; i < n_vert; ++i) {
        out << Y[i];
        if ((i + 1) % (ni+1) == 0) out << "\n";
        else out << " ";
    }
    
    // 变量3: Z（格点）
    for (int i = 0; i < n_vert; ++i) {
        out << Z[i];
        if ((i + 1) % (ni+1) == 0) out << "\n";
        else out << " ";
    }
    
    // 变量4: iblank（格心）
    for (int i = 0; i < n_cell; ++i) {
        out << result[i];
        if ((i + 1) % ni == 0) out << "\n";
        else out << " ";
    }
    
    out.close();
    std::cout << "[outputResToAsciiPlt] Saved Tecplot ASCII (BLOCK, cell-centered) to " 
              << outFileName << std::endl;
}