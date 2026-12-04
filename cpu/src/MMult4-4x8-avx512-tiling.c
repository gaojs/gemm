#include <stdlib.h>
#include <stddef.h>
#include <immintrin.h>

#define A(i,j) a[ (i)*lda + (j) ]
#define B(i,j) b[ (i)*ldb + (j) ]
#define C(i,j) c[ (i)*ldc + (j) ]

#define MC 16
#define NC 16
#define KC 16

#define min( i, j ) ( (i)<(j) ? (i): (j) )

void MY_MMult( int m, int n, int k, float *a, int lda,
                                    float *b, int ldb,
                                    float *c, int ldc )
{
  for (int i = 0; i < m; i += MC) {
    int mb = min(m - i, MC);
    for (int j = 0; j < n; j += NC) {
      int nb = min(n - j, NC);

      for (int ii = i; ii < i + mb; ii += 4) {
        for (int jj = j; jj < j + nb; jj += 8) {
          __m128
            c03, c13, c23, c33,
            c47, c57, c67, c77,
            b03, b47,
            a0, a1, a2, a3;

          c03 = _mm_loadu_ps(&C(ii+0, jj+0));
          c13 = _mm_loadu_ps(&C(ii+1, jj+0));
          c23 = _mm_loadu_ps(&C(ii+2, jj+0));
          c33 = _mm_loadu_ps(&C(ii+3, jj+0));
          c47 = _mm_loadu_ps(&C(ii+0, jj+4));
          c57 = _mm_loadu_ps(&C(ii+1, jj+4));
          c67 = _mm_loadu_ps(&C(ii+2, jj+4));
          c77 = _mm_loadu_ps(&C(ii+3, jj+4));

          for (int p = 0; p < k; p += KC) {
            int kb = min(k - p, KC);

            for (int p2 = p; p2 < p + kb; p2++) {
              b03 = _mm_loadu_ps(&B(p2, jj+0));
              b47 = _mm_loadu_ps(&B(p2, jj+4));

              a0 = _mm_set1_ps(A(ii+0, p2));
              a1 = _mm_set1_ps(A(ii+1, p2));
              a2 = _mm_set1_ps(A(ii+2, p2));
              a3 = _mm_set1_ps(A(ii+3, p2));

              c03 = _mm_fmadd_ps(a0, b03, c03);
              c13 = _mm_fmadd_ps(a1, b03, c13);
              c23 = _mm_fmadd_ps(a2, b03, c23);
              c33 = _mm_fmadd_ps(a3, b03, c33);

              c47 = _mm_fmadd_ps(a0, b47, c47);
              c57 = _mm_fmadd_ps(a1, b47, c57);
              c67 = _mm_fmadd_ps(a2, b47, c67);
              c77 = _mm_fmadd_ps(a3, b47, c77);
            }
          }

          _mm_storeu_ps(&C(ii+0, jj+0), c03);
          _mm_storeu_ps(&C(ii+1, jj+0), c13);
          _mm_storeu_ps(&C(ii+2, jj+0), c23);
          _mm_storeu_ps(&C(ii+3, jj+0), c33);
          _mm_storeu_ps(&C(ii+0, jj+4), c47);
          _mm_storeu_ps(&C(ii+1, jj+4), c57);
          _mm_storeu_ps(&C(ii+2, jj+4), c67);
          _mm_storeu_ps(&C(ii+3, jj+4), c77);
        }
      }
    }
  }
}