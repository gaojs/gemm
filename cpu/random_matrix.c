#include <stdlib.h>

void random_matrix( int m, int n, float *a, int lda )
{
  for ( int i=0; i<m; i++ ) {
    for ( int j=0; j<n; j++ ) {
      a[ i*lda + j ] = 2.0f * (float)drand48() - 1.0f;
    }
  }
}
