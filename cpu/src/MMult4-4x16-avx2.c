/*
 * MMult4-4x16-avx2.c — FP32 SGEMM 4×16 micro-kernel (Zen 2 AVX2)
 *
 * 设计：4 行 × 16 列 J tile
 *   - 16 cols = 2 × __m256 (各 8 floats) → 2 YMM blocks
 *   - 8 accumulator YMM registers (4 rows × 2 blocks)
 *   - k-inner loop: 2×loadu_ps + 4×set1_ps + 8×fmadd_ps
 *   - FMA:broadcast = 8:4 = 2:1 → 对齐 Zen 2 pipeline
 *
 * 原版 FP64: 8 cols = 2 × __m256 (4 doubles)  → 2 YMM blocks → 8 FMAs ✓
 * 直接转 FP32: 8 cols = 1 × __m256 (8 floats) → 1 YMM block  → 4 FMAs ✗
 * 扩到 16 cols: 16 cols = 2 × __m256 (8 floats) → 2 YMM blocks → 8 FMAs ✓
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

void AddDot4x16( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x12( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void InnerKernel( int m, int n, int k, float *a, int lda,
    float *b, int ldb, float *c, int ldc, int first_time );
void PackMatrixA( int, float *, int, float * );
void PackMatrixB16( int, float *, int, float * );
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

  for (int i=0; i<m; i+=4 ){
    if(first_time)
      PackMatrixA( k, &A( i, 0 ), lda, &packedA[ i*k ] );
    for (int j=0; j<n; j+=16 ){
      int nb = min( n-j, 16 );
      if (nb == 16) {
        if(i==0)
          PackMatrixB16( k, &B( 0, j ), ldb, &packedB[ j*k ] );
        AddDot4x16( k, &packedA[ i*k ], k , &packedB[ j*k ], 16, &C( i, j ), ldc );
      } else if (nb >= 8) {
        // 12 cols or 8 cols: 用 2 YMM blocks
        if(i==0) {
          PackMatrixB16( k, &B( 0, j ), ldb, &packedB[ j*k ] );
        }
        AddDot4x8( k, &packedA[ i*k ], k , &packedB[ j*k ], 16, &C( i, j ), ldc );
        // 处理剩余
        if (nb > 8) {
          PackMatrixB16( k, &B( 0, j+8 ), ldb, &packedB[ (j+8)*k ] );
          AddDot4x4( k, &packedA[ i*k ], k , &packedB[ (j+8)*k ], 16, &C( i, j+8 ), ldc );
        }
      } else {
        // 4 cols fallback
        float packedB4[ k * 4 ];
        PackMatrixB4( k, &B( 0, j ), ldb, packedB4 );
        AddDot4x4( k, &packedA[ i*k ], k , packedB4, 4, &C( i, j ), ldc );
      }
    }
  }
}

void PackMatrixA( int k, float *a, int lda, float *a_to )
{
  float
    *a_0i_pntr = &A( 0, 0 ), *a_1i_pntr = &A( 1, 0 ),
    *a_2i_pntr = &A( 2, 0 ), *a_3i_pntr = &A( 3, 0 );

  for(int j=0; j<k; j++){
    *a_to++ = *a_0i_pntr++;
    *a_to++ = *a_1i_pntr++;
    *a_to++ = *a_2i_pntr++;
    *a_to++ = *a_3i_pntr++;
  }
}

void PackMatrixB16( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){
    float *b_ji_pntr = &B( i, 0 );
    for (int c=0; c<16; c++)
      *b_to++ = *(b_ji_pntr + c);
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

// AddDot4x16: 4 rows × 16 cols, 8 accumulator YMMs, 2 B-loads per k-iter
void AddDot4x16( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c_00_blk0, c_10_blk0, c_20_blk0, c_30_blk0,
    c_00_blk1, c_10_blk1, c_20_blk1, c_30_blk1,
    b_blk0, b_blk1,
    a_0p_vreg, a_1p_vreg, a_2p_vreg, a_3p_vreg;

  c_00_blk0.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c_10_blk0.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c_20_blk0.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c_30_blk0.v = _mm256_loadu_ps( &C( 3, 0 ) );
  c_00_blk1.v = _mm256_loadu_ps( &C( 0, 8 ) );
  c_10_blk1.v = _mm256_loadu_ps( &C( 1, 8 ) );
  c_20_blk1.v = _mm256_loadu_ps( &C( 2, 8 ) );
  c_30_blk1.v = _mm256_loadu_ps( &C( 3, 8 ) );

  for (int p=0; p<k; p++ ){
    b_blk0.v = _mm256_loadu_ps( (float *) b );
    b_blk1.v = _mm256_loadu_ps( (float *) (b+8) );
    b += 16;

    a_0p_vreg.v = _mm256_set1_ps( *(float *) a );
    a_1p_vreg.v = _mm256_set1_ps( *(float *) (a+1) );
    a_2p_vreg.v = _mm256_set1_ps( *(float *) (a+2) );
    a_3p_vreg.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;

    c_00_blk0.v = _mm256_fmadd_ps( a_0p_vreg.v, b_blk0.v, c_00_blk0.v );
    c_10_blk0.v = _mm256_fmadd_ps( a_1p_vreg.v, b_blk0.v, c_10_blk0.v );
    c_20_blk0.v = _mm256_fmadd_ps( a_2p_vreg.v, b_blk0.v, c_20_blk0.v );
    c_30_blk0.v = _mm256_fmadd_ps( a_3p_vreg.v, b_blk0.v, c_30_blk0.v );

    c_00_blk1.v = _mm256_fmadd_ps( a_0p_vreg.v, b_blk1.v, c_00_blk1.v );
    c_10_blk1.v = _mm256_fmadd_ps( a_1p_vreg.v, b_blk1.v, c_10_blk1.v );
    c_20_blk1.v = _mm256_fmadd_ps( a_2p_vreg.v, b_blk1.v, c_20_blk1.v );
    c_30_blk1.v = _mm256_fmadd_ps( a_3p_vreg.v, b_blk1.v, c_30_blk1.v );
  }

  _mm256_storeu_ps( &C( 0, 0 ), c_00_blk0.v );
  _mm256_storeu_ps( &C( 1, 0 ), c_10_blk0.v );
  _mm256_storeu_ps( &C( 2, 0 ), c_20_blk0.v );
  _mm256_storeu_ps( &C( 3, 0 ), c_30_blk0.v );
  _mm256_storeu_ps( &C( 0, 8 ), c_00_blk1.v );
  _mm256_storeu_ps( &C( 1, 8 ), c_10_blk1.v );
  _mm256_storeu_ps( &C( 2, 8 ), c_20_blk1.v );
  _mm256_storeu_ps( &C( 3, 8 ), c_30_blk1.v );
}

// AddDot4x8: 4 rows × 8 cols (remainder fallback)
void AddDot4x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c_00_c_07, c_10_c_17, c_20_c_27, c_30_c_37,
    b_vreg,
    a_0p_vreg, a_1p_vreg, a_2p_vreg, a_3p_vreg;

  c_00_c_07.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c_10_c_17.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c_20_c_27.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c_30_c_37.v = _mm256_loadu_ps( &C( 3, 0 ) );

  for (int p=0; p<k; p++ ){
    b_vreg.v = _mm256_loadu_ps( (float *) b );
    b += 16;  // packed stride

    a_0p_vreg.v = _mm256_set1_ps( *(float *) a );
    a_1p_vreg.v = _mm256_set1_ps( *(float *) (a+1) );
    a_2p_vreg.v = _mm256_set1_ps( *(float *) (a+2) );
    a_3p_vreg.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;

    c_00_c_07.v = _mm256_fmadd_ps( a_0p_vreg.v, b_vreg.v, c_00_c_07.v );
    c_10_c_17.v = _mm256_fmadd_ps( a_1p_vreg.v, b_vreg.v, c_10_c_17.v );
    c_20_c_27.v = _mm256_fmadd_ps( a_2p_vreg.v, b_vreg.v, c_20_c_27.v );
    c_30_c_37.v = _mm256_fmadd_ps( a_3p_vreg.v, b_vreg.v, c_30_c_37.v );
  }

  _mm256_storeu_ps( &C( 0, 0 ), c_00_c_07.v );
  _mm256_storeu_ps( &C( 1, 0 ), c_10_c_17.v );
  _mm256_storeu_ps( &C( 2, 0 ), c_20_c_27.v );
  _mm256_storeu_ps( &C( 3, 0 ), c_30_c_37.v );
}

// AddDot4x4: 4 rows × 4 cols (remainder fallback)
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c_00, c_10, c_20, c_30,
    b_vreg,
    a_0p_vreg, a_1p_vreg, a_2p_vreg, a_3p_vreg;

  c_00.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c_10.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c_20.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c_30.v = _mm256_loadu_ps( &C( 3, 0 ) );

  for (int p=0; p<k; p++ ){
    b_vreg.v = _mm256_set1_ps( *(float *) b );
    b += 4;

    a_0p_vreg.v = _mm256_set1_ps( *(float *) a );
    a_1p_vreg.v = _mm256_set1_ps( *(float *) (a+1) );
    a_2p_vreg.v = _mm256_set1_ps( *(float *) (a+2) );
    a_3p_vreg.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;

    c_00.v = _mm256_fmadd_ps( a_0p_vreg.v, b_vreg.v, c_00.v );
    c_10.v = _mm256_fmadd_ps( a_1p_vreg.v, b_vreg.v, c_10.v );
    c_20.v = _mm256_fmadd_ps( a_2p_vreg.v, b_vreg.v, c_20.v );
    c_30.v = _mm256_fmadd_ps( a_3p_vreg.v, b_vreg.v, c_30.v );
  }

  _mm256_storeu_ps( &C( 0, 0 ), c_00.v );
  _mm256_storeu_ps( &C( 1, 0 ), c_10.v );
  _mm256_storeu_ps( &C( 2, 0 ), c_20.v );
  _mm256_storeu_ps( &C( 3, 0 ), c_30.v );
}
