// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuBQL/queries/triangleData/boxInsideOutsideIntersects.h"
#include "cuBQL/builder/cuda.h"
#include <fstream>
#include "../common/loadOBJ.h"
#include "output.hpp"

using cuBQL::Triangle;
using cuBQL::vec3i;
using cuBQL::vec3f;
using cuBQL::box3f;
using cuBQL::bvh3f;
using cuBQL::divRoundUp;

__global__
void d_computeVolume(float   *d_result,
                     vec3i    dims,
                     vec3i   *d_indices,
                     vec3f   *d_vertices,
                     box3f    worldBounds,
                     bvh3f    bvh,
                     /*! if true, we only check the bounding boxes of
                       triangles, not actual box-triangle tests */ 
                     bool     checkOnlyBoundingBoxes)
{
  int ix = threadIdx.x+blockIdx.x*blockDim.x; if (ix >= dims.x) return;
  int iy = threadIdx.y+blockIdx.y*blockDim.y; if (iy >= dims.y) return;
  int iz = threadIdx.z+blockIdx.z*blockDim.z; if (iz >= dims.z) return;
/*
  整个 worldBounds 切成 dims.x * dims.y * dims.z 个小方块，然后线程 (ix,iy,iz) 负责其中第 (ix,iy,iz) 块
  f0 和 f1 是 (ix,iy,iz) 块在 worldBounds 中的相对坐标（0-1 之间），queryBox 是 (ix,iy,iz) 块在 worldBounds 中的实际坐标范围
*/
  vec3f f0 = (vec3f(ix,iy,iz)) / vec3f(dims);
  vec3f f1 = (vec3f(ix,iy,iz)+vec3f(1.f)) / vec3f(dims);
  box3f queryBox { worldBounds.lerp(f0), worldBounds.lerp(f1) };
  auto getTriangle = [d_indices,d_vertices](uint32_t primID)
  {
    vec3i idx = d_indices[primID];
    return Triangle{d_vertices[idx.x],d_vertices[idx.y],d_vertices[idx.z]};
  };

  using namespace cuBQL::triangles;
  boxInsideOutsideIntersects::result_t result
    = checkOnlyBoundingBoxes
    ? boxInsideOutsideIntersects::queryVsTriangleBoundingBoxes(bvh,getTriangle,queryBox)
    : boxInsideOutsideIntersects::queryVsActualTriangles(bvh,getTriangle,queryBox);

  // iblank 映射：
  //   OUTSIDE    -> OUT = 1
  //   INTERSECTS -> INTERSECTS = 0
  //   INSIDE     -> INSIDE = -1
  int iblank;
  switch (result) {
  case boxInsideOutsideIntersects::OUTSIDE:    iblank =  1; break;
  case boxInsideOutsideIntersects::INTERSECTS: iblank =  0; break;
  case boxInsideOutsideIntersects::INSIDE:     iblank = -1; break;
  };
  d_result[ix+iy*dims.x+iz*dims.x*dims.y] = (float)iblank;
}

template<typename T>
T *upload(const std::vector<T> &vec)
{
  T *d_vec = 0;
  cudaMalloc((void**)&d_vec,vec.size()*sizeof(T));
  cudaMemcpy(d_vec,vec.data(),vec.size()*sizeof(T),cudaMemcpyDefault);
  return d_vec;
}
 
__global__ void fillBounds(box3f *d_bounds,
                           int numTriangles,
                           const vec3i *d_indices,
                           const vec3f *d_vertices)
{
  int tid = threadIdx.x+blockIdx.x*blockDim.x;
  if (tid >= numTriangles) return;
  vec3i idx = d_indices[tid];
  d_bounds[tid] = box3f()
    .extend(d_vertices[idx.x])
    .extend(d_vertices[idx.y])
    .extend(d_vertices[idx.z]);
}

cuBQL::bvh3f buildBVH(int numTriangles,
                      const vec3i *d_indices,
                      const vec3f *d_vertices)
{
  box3f *d_boxes;
  cudaMalloc((void**)&d_boxes,numTriangles*sizeof(box3f));
  fillBounds<<<divRoundUp(numTriangles,1024),1024>>>
    (d_boxes,numTriangles,d_indices,d_vertices);

  std::cout << "building bvh" << std::endl;
  bvh3f bvh;
  ::cuBQL::gpuBuilder(bvh,d_boxes,numTriangles);
  std::cout << " ... done." << std::endl;
  cudaFree(d_boxes);
  return bvh;
}
  
std::vector<float> computeVolume(const std::vector<vec3i> &indices,
                                 const std::vector<vec3f> &vertices,
                                 vec3i dims,
                                 box3f worldBounds,
                                 bool  checkOnlyBoundingBoxes)
{
  int numCells = dims.x*dims.y*dims.z;
  std::vector<float> result(numCells);
  float *d_result = 0;
  cudaMalloc((void **)&d_result,numCells*sizeof(float));

  vec3f *d_vertices = upload(vertices);
  vec3i *d_indices  = upload(indices);
  
  bvh3f bvh = buildBVH(indices.size(),d_indices,d_vertices);

  vec3i bs(8);
  vec3i nb = divRoundUp(dims,bs);
  // 启动 CUDA 内核计算体素与三角形的关系（内部、外部、相交）
  d_computeVolume<<<(dim3)nb,(dim3)bs>>>(d_result,dims,d_indices,d_vertices,
                             worldBounds,
                             bvh,checkOnlyBoundingBoxes);
  
  cuBQL::cuda::free(bvh);
  
  cudaMemcpy(result.data(),d_result,numCells*sizeof(float),cudaMemcpyDefault);
  cudaFree(d_result);
  cudaFree(d_indices);
  cudaFree(d_vertices);
  return result;
}

void usage(const std::string &error)
{
  std::cerr << "Error : " << error << "\n\n";
  std::cout << "Usage: ./insideOutside inFile.obj -o outFilePrefix [-n maxRes]" << std::endl;
  exit(0);
}

int main(int ac, char **av)
{
  std::string inFileName = "";
  std::string outFilePrefix = "";
  bool checkOnlyBoundingBoxes = false;
  int n = 256;
  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg[0] != '-')
      inFileName = arg;
    else if (arg == "-o")
      outFilePrefix = av[++i];
    else if (arg == "-bo" || arg == "--boxes-only") 
      checkOnlyBoundingBoxes = true;
    else if (arg == "-n") 
      n = std::stoi(av[++i]);
    else
      usage("unknown cmdline arg '"+arg+"'");
  }

  if (inFileName.empty()) usage("no input obj file name specified");
  if (outFilePrefix.empty()) usage("no output volume file prefix specified");

  std::vector<vec3f> vertices;  // 顶点数组（vec3f，每个元素是一个顶点的坐标）
  std::vector<vec3i> indices;  // 三角形索引数组（vec3i，每个元素是三个顶点索引）
  std::cout << "loading obj file " << inFileName << std::endl;
  cuBQL::samples::loadOBJ(indices,vertices,inFileName);
  std::cout << "done, got " << indices.size() << " triangles" << std::endl;
  for (auto &v : vertices) v = v * 1000.f;
  box3f bb;  // 模型的 AABB
  for (auto v : vertices)
    bb.extend(v);
  PRINT(bb);
  vec3f size = bb.size();  // 模型的尺寸（宽度、高度、深度）
  float max_size = reduce_max(size);  // 模型的最大尺寸（宽度、高度、深度中的最大值）
  // size/max_size: 按最大长边归一化;  *vec3f(n): 按最大长边归一化后乘以 n，得到每个维度的分辨率 最长边分辨率为 n
  vec3i dims = min(vec3i(n),vec3i(size/max_size*vec3f(n)+1.f));  //
  std::cout << "using volume dims of " << dims << ", cell_num: "<< dims.x*dims.y*dims.z << std::endl;

  std::vector<float> result = computeVolume(indices,vertices,dims,bb,checkOnlyBoundingBoxes);
  const std::string outFileName =
    outFilePrefix
    +"_"+std::to_string(dims.x)
    +"x"+std::to_string(dims.y)
    +"x"+std::to_string(dims.z)
    +"_float.raw";
  std::ofstream out(outFileName, std::ios::binary);
  out.write((const char *)result.data(), dims.x*dims.y*dims.z*sizeof(float));

  // 将顶点/索引数据输出为二进制 STL 文件
  outputStl(vertices, indices, outFilePrefix + ".stl");
  
  // 将体素计算结果输出为 Tecplot 二进制格式，方便可视化
  // outputResToAsciiPlt(bb, dims, result, outFilePrefix + "-ascii.plt");
  outputResToBinPlt(bb, dims, result, outFilePrefix + "-bin.plt");

  std::cout << "done. volume saved to " << outFileName << std::endl;
}
