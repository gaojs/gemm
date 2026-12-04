#include <stdio.h>

#define A( i, j ) a[ (i)*lda + (j) ]

void print_matrix( int m, int n, float *a, int lda )
{
  for ( int i=0; i<m; i++ ) {
    for ( int j=0; j<n; j++ ) {
      // e：exponent，科学计数法（指数形式），输出小写 e
      // a 是 float，printf 的可变参数会自动提升为 double，因此用 %e 即可
      printf("%e ", A( i,j ) ); // 输出：5.000000e-01
    }
    printf("\n");
  }
  printf("\n");
}

