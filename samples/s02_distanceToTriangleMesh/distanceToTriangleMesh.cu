// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file samples/closestPointOnTrianglesSurface Simple example of
    building bvhes over, and quering closest points on, sets of 3D
    triangles

    This example will, in successive steps:

    1) load a cmdline-specified OBJ file of triangles

    2) build BVH over those triangles

    3) run some sample find-closst-point queries: generate a grid of
    512x512x512 cells (stretched over the bounding box of the model),
    then for each cell center, perform a bvh fcp closest-point query
    on those line segmetns.
*/

// cuBQL:
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#define CUBQL_TRIANGLE_CPAT_IMPLEMENTATION 1
#include "cuBQL/bvh.h"
#include "cuBQL/queries/triangleData/math/pointToTriangleDistance.h"
#include "cuBQL/queries/triangleData/closestPointOnAnyTriangle.h"
#include "samples/common/loadOBJ.h"

// fmt:
#include <fmt/core.h>

// std:
#include <random>
#include <fstream>

using scalar = float;
using Vec3   = cuBQL::vec_t<scalar,3>;
using Box3   = cuBQL::box_t<scalar,3>;
using Bvh3   = cuBQL::BinaryBVH<scalar,3>;
using Triangle = cuBQL::triangle_t<scalar>;

using cuBQL::vec3i;
using cuBQL::divRoundUp;
using cuBQL::prettyNumber;
using cuBQL::prettyDouble;
using cuBQL::getCurrentTime;

/*! helper function that allocates managed memory, and cheks for errors */
template<typename T>
T *allocManaged(int N)
{
  T *ptr = 0;
  CUBQL_CUDA_CALL(MallocManaged((void **)&ptr,N*sizeof(T)));
  return ptr;
}

/*! generate boxes (required for bvh builder) from prim type 'index line triangles' */
__global__ void generateBoxes(Box3 *boxForBuilder,
                              const Triangle *triangles,
                              int numTriangles)
{
  int tid = threadIdx.x+blockIdx.x*blockDim.x;
  if (tid >= numTriangles) return;

  auto triangle = triangles[tid];
  boxForBuilder[tid] = triangle.bounds();
}


/*! the actual sample query: generates points in a gridDim^3 grid of points, then for each such grid point perform a query */
__global__
void runQueries(Bvh3            trianglesBVH,
                const Triangle *triangles,
                Box3            worldBounds,
                int             numQueries)
{
  int tid = threadIdx.x+blockIdx.x*blockDim.x;
  if (tid >= numQueries) return;

  // compute a point on the diagonal of the world bounding box
  scalar t = scalar(tid) / scalar(numQueries - 1);
  t = scalar(-0.2) + t * scalar(1.4);

  Vec3 queryPoint = worldBounds.lerp(Vec3(t));

  cuBQL::triangles::CPAT cpat;

  cpat.runQuery(triangles,
                trianglesBVH,
                queryPoint);
  return;
  printf("[%i] closest surface point to point (%f %f %f) is on triangle %i, at (%f %f %f), and %f units away\n",
         tid,
         queryPoint.x,
         queryPoint.y,
         queryPoint.z,
         cpat.triangleIdx,
         cpat.P.x,
         cpat.P.y,
         cpat.P.z,
         sqrt(cpat.sqrDist));
}


int main(int ac, const char **av)
{
  const char *inFileName = "../samples/bunny.obj";
  int numQueries = 1<<21;  // 1<<20 1M 查询

  if (ac != 1){
    inFileName = av[1];
    if(ac == 3)
    numQueries = atoi(av[2]);
  }

  // ------------------------------------------------------------------
  // step 1: load triangle mesh
  // ------------------------------------------------------------------
  std::cout << "loading triangles from " << inFileName << std::endl;
  std::vector<Triangle> h_triangles
    = cuBQL::samples::loadOBJ(inFileName);
  int numTriangles = (int)h_triangles.size();
  std::cout << "loaded OBJ file, got " << prettyNumber(numTriangles)
            << " triangles" << std::endl;
  Box3 worldBounds;
  for (auto tri : h_triangles)
    worldBounds.extend(tri.bounds());
  std::cout << "world bounding box of triangles is " << worldBounds
            << std::endl;

  // upload to the device:
  Triangle *d_triangles = 0;
  CUBQL_CUDA_CALL(Malloc((void**)&d_triangles,numTriangles*sizeof(Triangle)));
  CUBQL_CUDA_CALL(Memcpy(d_triangles,h_triangles.data(),
                         numTriangles*sizeof(Triangle),cudaMemcpyDefault));

  // ------------------------------------------------------------------
  // step 2) build BVH over those triangles, so we can do queries on
  // them
  // ------------------------------------------------------------------

  Bvh3 trianglesBVH;
  float buildTimeMs = 0.f;
  {
    cudaEvent_t buildStart, buildStop;
    CUBQL_CUDA_CALL(EventCreate(&buildStart));
    CUBQL_CUDA_CALL(EventCreate(&buildStop));
    CUBQL_CUDA_CALL(EventRecord(buildStart));

    // allocate memory for bounding boxes (to build BVH over)
    Box3 *d_boxes = 0;
    CUBQL_CUDA_CALL(Malloc((void**)&d_boxes,numTriangles*sizeof(Box3)));

    // run cuda kernel that generates a bounding box for each point
    generateBoxes<<<divRoundUp(numTriangles,1024),1024>>>
      (d_boxes,d_triangles,numTriangles);

    // ... aaaand build the BVH
    cuBQL::gpuBuilder(trianglesBVH,d_boxes,numTriangles,cuBQL::BuildConfig());
    CUBQL_CUDA_CALL(EventRecord(buildStop));
    CUBQL_CUDA_CALL(EventSynchronize(buildStop));
    CUBQL_CUDA_CALL(EventElapsedTime(&buildTimeMs,buildStart,buildStop));
    CUBQL_CUDA_CALL(EventDestroy(buildStart));
    CUBQL_CUDA_CALL(EventDestroy(buildStop));

    // free the boxes - we could actually re-use that memory below, but
    // let's just do this cleanly here.
    CUBQL_CUDA_CALL(Free(d_boxes));
    std::cout << "done building BVH over " << prettyNumber(numTriangles)
              << " triangles" << std::endl;
    fmt::print("BVH build time: {:.3f} ms\n", buildTimeMs);
  }

  // ------------------------------------------------------------------
  // step 3: run some sample query - this query will generate query
  // points on the diagonal, and just print the results on the terminal
  // 第 3 步：运行一个示例查询 - 该查询会在对角线上生成查询点，然后将结果直接打印到终端上
  // ------------------------------------------------------------------

  scalar *sqrDist = allocManaged<scalar>(numQueries);

  cudaEvent_t queryStart, queryStop;
  CUBQL_CUDA_CALL(EventCreate(&queryStart));
  CUBQL_CUDA_CALL(EventCreate(&queryStop));
  CUBQL_CUDA_CALL(EventRecord(queryStart));
  runQueries<<<divRoundUp(numQueries,128),128>>>
    (trianglesBVH,d_triangles,worldBounds,numQueries);
  CUBQL_CUDA_CALL(EventRecord(queryStop));
  CUBQL_CUDA_CALL(EventSynchronize(queryStop));
  float queryTimeMs = 0.f;
  CUBQL_CUDA_CALL(EventElapsedTime(&queryTimeMs,queryStart,queryStop));
  CUBQL_CUDA_CALL(EventDestroy(queryStart));
  CUBQL_CUDA_CALL(EventDestroy(queryStop));
  CUBQL_CUDA_SYNC_CHECK();

  fmt::print("Query time ({} queries): {:.3f} ms\n", numQueries, queryTimeMs);

  CUBQL_CUDA_CALL(Free(d_triangles));
  cuBQL::cuda::free(trianglesBVH);

  return 0;
}
