/*
 * MMult4-8x8-avx2.c — FP32 SGEMM 8×8 micro-kernel (Zen 2 AVX2)
 *
 * 设计：8 行 × 8 列 J tile
 *   - 8 cols = 1 × __m256 (8 floats)
 *   - 8 accumulator YMM registers (8 rows × 1 block of 8 cols)
 *   - k-inner loop: 1×loadu_ps(B) + 8×set1_ps(A) + 8×fmadd_ps
 *   - FMA:broadcast = 8:8 = 1:1（与原版 4×8 同比例，Zen 2 broadcast 瓶颈）
 *
 * 目的：对比不同 micro-kernel 尺寸的 cache 行为和 pipeline 利用
 * 理论 peak 取决于 broadcast throughput (1/cycle on FP1 pipe)
 */
#include <stdlib.h>
#include <stddef.h>

#define A(i,j) a[ (i)*lda + (j) ]
#define B(i,j) b[ (i)*ldb + (j) ]
#define C(i,j) c[ (i)*ldc + (j) ]

#define nc 128
#define kc 256
#define ma 2048

#define min( i, j ) ( (i)<(j) ? (i): (j) )

void AddDot8x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot8x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void InnerKernel( int m, int n, int k, float *a, int lda,
    float *b, int ldb, float *c, int ldc, int first_time );
void PackMatrixA8( int, float *, int, float * );
void PackMatrixB( int, float *, int, float * );
void PackMatrixB4( int, float *, int, float * );

void MY_MMult( int m, int n, int k, float *a, int lda,
                                    float *b, int ldb,
                                    float *c, int ldc )
{
  for (int p=0; p<k; p+=kc ){
    int kb = min( k-p, kc );
    for (int j=0; j<n; j+=nc ){
      int nb = min( n-j, nc );
      InnerKernel( m, nb, kb, &A( 0, p), lda, &B( p, j ), ldb, &C( 0, j ), ldc, j==0 );
    }
  }
}

void InnerKernel( int m, int n, int k, float *a, int lda,
                                       float *b, int ldb,
                                       float *c, int ldc, int first_time )
{
  static float *packedA = NULL;
  static size_t packedA_capacity = 0;
  static float *packedB = NULL;
  static size_t packedB_capacity = 0;

  size_t packedA_needed = (size_t)m * (size_t)k * sizeof(float);
  size_t packedB_needed = (size_t)k * (size_t)n * sizeof(float);

  if (first_time) {
    if (packedA == NULL || packedA_needed > packedA_capacity) {
      free(packedA);
      packedA = (float *)aligned_alloc(64, (packedA_needed + 63) & ~((size_t)63));
      packedA_capacity = (packedA_needed + 63) & ~((size_t)63);
    }
  }

  if (packedB == NULL || packedB_needed > packedB_capacity) {
    free(packedB);
    packedB = (float *)aligned_alloc(64, (packedB_needed + 63) & ~((size_t)63));
    packedB_capacity = (packedB_needed + 63) & ~((size_t)63);
  }

  for (int i=0; i<m; i+=8 ){
    if(first_time)
      PackMatrixA8( k, &A( i, 0 ), lda, &packedA[ i*k ] );
    for (int j=0; j<n; j+=8 ){
      int nb = min( n-j, 8 );
      if (nb == 8) {
        if(i==0)
          PackMatrixB( k, &B( 0, j ), ldb, &packedB[ j*k ] );
        AddDot8x8( k, &packedA[ i*k ], k , &packedB[ j*k ], 8, &C( i, j ), ldc );
      } else {
        float packedB4[ k * 4 ];
        PackMatrixB4( k, &B( 0, j ), ldb, packedB4 );
        AddDot8x4( k, &packedA[ i*k ], k , packedB4, 4, &C( i, j ), ldc );
      }
    }
  }
}

void PackMatrixA8( int k, float *a, int lda, float *a_to )
{
  float
    *a_0i_pntr = &A( 0, 0 ), *a_1i_pntr = &A( 1, 0 ),
    *a_2i_pntr = &A( 2, 0 ), *a_3i_pntr = &A( 3, 0 ),
    *a_4i_pntr = &A( 4, 0 ), *a_5i_pntr = &A( 5, 0 ),
    *a_6i_pntr = &A( 6, 0 ), *a_7i_pntr = &A( 7, 0 );

  for(int j=0; j<k; j++){
    *a_to++ = *a_0i_pntr++;
    *a_to++ = *a_1i_pntr++;
    *a_to++ = *a_2i_pntr++;
    *a_to++ = *a_3i_pntr++;
    *a_to++ = *a_4i_pntr++;
    *a_to++ = *a_5i_pntr++;
    *a_to++ = *a_6i_pntr++;
    *a_to++ = *a_7i_pntr++;
  }
}

void PackMatrixB( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){
    float *b_ji_pntr = &B( i, 0 );
    *b_to++ = *b_ji_pntr;
    *b_to++ = *(b_ji_pntr+1);
    *b_to++ = *(b_ji_pntr+2);
    *b_to++ = *(b_ji_pntr+3);
    *b_to++ = *(b_ji_pntr+4);
    *b_to++ = *(b_ji_pntr+5);
    *b_to++ = *(b_ji_pntr+6);
    *b_to++ = *(b_ji_pntr+7);
  }
}

void PackMatrixB4( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){
    float *b_ji_pntr = &B( i, 0 );
    *b_to++ = *b_ji_pntr;
    *b_to++ = *(b_ji_pntr+1);
    *b_to++ = *(b_ji_pntr+2);
    *b_to++ = *(b_ji_pntr+3);
  }
}

#include <immintrin.h>

typedef union
{
  __m256 v;
  float d[8];
} v8sf_t;

// AddDot8x8: 8 rows × 8 cols, 8 accumulator YMMs
void AddDot8x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c_00, c_10, c_20, c_30,
    c_40, c_50, c_60, c_70,
    b_vreg,
    a_0p, a_1p, a_2p, a_3p,
    a_4p, a_5p, a_6p, a_7p;

  c_00.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c_10.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c_20.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c_30.v = _mm256_loadu_ps( &C( 3, 0 ) );
  c_40.v = _mm256_loadu_ps( &C( 4, 0 ) );
  c_50.v = _mm256_loadu_ps( &C( 5, 0 ) );
  c_60.v = _mm256_loadu_ps( &C( 6, 0 ) );
  c_70.v = _mm256_loadu_ps( &C( 7, 0 ) );

  for (int p=0; p<k; p++ ){
    b_vreg.v = _mm256_loadu_ps( (float *) b );
    b += 8;

    a_0p.v = _mm256_set1_ps( *(float *) a );
    a_1p.v = _mm256_set1_ps( *(float *) (a+1) );
    a_2p.v = _mm256_set1_ps( *(float *) (a+2) );
    a_3p.v = _mm256_set1_ps( *(float *) (a+3) );
    a_4p.v = _mm256_set1_ps( *(float *) (a+4) );
    a_5p.v = _mm256_set1_ps( *(float *) (a+5) );
    a_6p.v = _mm256_set1_ps( *(float *) (a+6) );
    a_7p.v = _mm256_set1_ps( *(float *) (a+7) );
    a += 8;

    c_00.v = _mm256_fmadd_ps( a_0p.v, b_vreg.v, c_00.v );
    c_10.v = _mm256_fmadd_ps( a_1p.v, b_vreg.v, c_10.v );
    c_20.v = _mm256_fmadd_ps( a_2p.v, b_vreg.v, c_20.v );
    c_30.v = _mm256_fmadd_ps( a_3p.v, b_vreg.v, c_30.v );
    c_40.v = _mm256_fmadd_ps( a_4p.v, b_vreg.v, c_40.v );
    c_50.v = _mm256_fmadd_ps( a_5p.v, b_vreg.v, c_50.v );
    c_60.v = _mm256_fmadd_ps( a_6p.v, b_vreg.v, c_60.v );
    c_70.v = _mm256_fmadd_ps( a_7p.v, b_vreg.v, c_70.v );
  }

  _mm256_storeu_ps( &C( 0, 0 ), c_00.v );
  _mm256_storeu_ps( &C( 1, 0 ), c_10.v );
  _mm256_storeu_ps( &C( 2, 0 ), c_20.v );
  _mm256_storeu_ps( &C( 3, 0 ), c_30.v );
  _mm256_storeu_ps( &C( 4, 0 ), c_40.v );
  _mm256_storeu_ps( &C( 5, 0 ), c_50.v );
  _mm256_storeu_ps( &C( 6, 0 ), c_60.v );
  _mm256_storeu_ps( &C( 7, 0 ), c_70.v );
}

// AddDot8x4: 8 rows × 4 cols fallback
void AddDot8x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c_00, c_10, c_20, c_30,
    c_40, c_50, c_60, c_70,
    b_vreg,
    a_0p, a_1p, a_2p, a_3p,
    a_4p, a_5p, a_6p, a_7p;

  c_00.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c_10.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c_20.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c_30.v = _mm256_loadu_ps( &C( 3, 0 ) );
  c_40.v = _mm256_loadu_ps( &C( 4, 0 ) );
  c_50.v = _mm256_loadu_ps( &C( 5, 0 ) );
  c_60.v = _mm256_loadu_ps( &C( 6, 0 ) );
  c_70.v = _mm256_loadu_ps( &C( 7, 0 ) );

  for (int p=0; p<k; p++ ){
    b_vreg.v = _mm256_set1_ps( *(float *) b );
    b += 4;

    a_0p.v = _mm256_set1_ps( *(float *) a );
    a_1p.v = _mm256_set1_ps( *(float *) (a+1) );
    a_2p.v = _mm256_set1_ps( *(float *) (a+2) );
    a_3p.v = _mm256_set1_ps( *(float *) (a+3) );
    a_4p.v = _mm256_set1_ps( *(float *) (a+4) );
    a_5p.v = _mm256_set1_ps( *(float *) (a+5) );
    a_6p.v = _mm256_set1_ps( *(float *) (a+6) );
    a_7p.v = _mm256_set1_ps( *(float *) (a+7) );
    a += 8;

    c_00.v = _mm256_fmadd_ps( a_0p.v, b_vreg.v, c_00.v );
    c_10.v = _mm256_fmadd_ps( a_1p.v, b_vreg.v, c_10.v );
    c_20.v = _mm256_fmadd_ps( a_2p.v, b_vreg.v, c_20.v );
    c_30.v = _mm256_fmadd_ps( a_3p.v, b_vreg.v, c_30.v );
    c_40.v = _mm256_fmadd_ps( a_4p.v, b_vreg.v, c_40.v );
    c_50.v = _mm256_fmadd_ps( a_5p.v, b_vreg.v, c_50.v );
    c_60.v = _mm256_fmadd_ps( a_6p.v, b_vreg.v, c_60.v );
    c_70.v = _mm256_fmadd_ps( a_7p.v, b_vreg.v, c_70.v );
  }

  _mm256_storeu_ps( &C( 0, 0 ), c_00.v );
  _mm256_storeu_ps( &C( 1, 0 ), c_10.v );
  _mm256_storeu_ps( &C( 2, 0 ), c_20.v );
  _mm256_storeu_ps( &C( 3, 0 ), c_30.v );
  _mm256_storeu_ps( &C( 4, 0 ), c_40.v );
  _mm256_storeu_ps( &C( 5, 0 ), c_50.v );
  _mm256_storeu_ps( &C( 6, 0 ), c_60.v );
  _mm256_storeu_ps( &C( 7, 0 ), c_70.v );
}
