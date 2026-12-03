#include "common.cuh"

#include <cmath>
#include <cstring>
#include <vector>

void fill_matrix(float *x, int count, unsigned int seed) {
  for (int i = 0; i < count; ++i) {
    seed = 1664525u * seed + 1013904223u;
    x[i] = (float)(((double)(seed & 0xffffu) / 32767.5) - 1.0);
  }
}

double max_diff(const float *x, const float *y, int count) {
  double result = 0.0;
  for (int i = 0; i < count; ++i) {
    result = fmax(result, (double)fabs((double)(x[i] - y[i])));
  }
  return result;
}

void print_result_header(const char *version) {
  printf("version = '%s';\nMY_MMult = [\n", version);
}

void print_result_row(int n, double gflops, double error) {
  printf("%d %le %le\n", n, gflops, error);
  fflush(stdout);
}

void print_result_footer() {
  printf("];\n");
}

double elapsed_seconds(const std::chrono::steady_clock::time_point &start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void run_gpu_version(const GpuVersion &version, int min_size, int max_size) {
  print_result_header(version.name);
  for (int n = min_size; n <= max_size; n += 64) {
    size_t bytes = (size_t)n * n * sizeof(float);
    std::vector<float> a((size_t)n * n), b((size_t)n * n), ref((size_t)n * n), out((size_t)n * n);
    fill_matrix(a.data(), n * n, 17u + n);
    fill_matrix(b.data(), n * n, 31u + n);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));
    CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    version.launch(n, n, n, da, db, dc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dc, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));

    double total = 0.0;
    for (int repeat = 0; repeat < 5; ++repeat) {
      da = db = dc = nullptr;
      auto start = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaMalloc(&da, bytes));
      CUDA_CHECK(cudaMalloc(&db, bytes));
      CUDA_CHECK(cudaMalloc(&dc, bytes));
      CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
      version.launch(n, n, n, da, db, dc);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(out.data(), dc, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(da));
      CUDA_CHECK(cudaFree(db));
      CUDA_CHECK(cudaFree(dc));
      total += elapsed_seconds(start);
    }
    double seconds = total / 5.0;
    gemm(n, n, n, a.data(), b.data(), ref.data());
    print_result_row(n, 2.0 * n * n * n / seconds * 1.0e-9, max_diff(ref.data(), out.data(), n * n));
  }
  print_result_footer();
}
