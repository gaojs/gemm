#include "common.cuh"

cublasHandle_t benchmark_cublas_handle;

void launch_sgemm_cublas(int m, int n, int k, const float *a, const float *b, float *c) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(benchmark_cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
    n, m, k, &alpha, b, n, a, k, &beta, c, n));
}
