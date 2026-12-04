/*
 * MMult4-4x32-avx2.c — FP32 SGEMM 4×32 micro-kernel (Zen 2 AVX2)
 *
 * 4 行 × 32 列 J tile = 4 × __m256（每 8 floats）
 * 16 个累加器 YMM + 4 个 B YMM + 4 个广播 = 24 > 16 → 预期寄存器溢出
 * FMA:broadcast = 16:4 = 4:1（理论算术密度更高，但受 16 个 YMM 限制）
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

void AddDot4x32( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x16( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void InnerKernel( int m, int n, int k, float *a, int lda,
    float *b, int ldb, float *c, int ldc, int first_time );
void PackMatrixA( int, float *, int, float * );
void PackMatrixB32( int, float *, int, float * );
void PackMatrixB16( int, float *, int, float * );
void PackMatrixB8( int, float *, int, float * );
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
    for (int j=0; j<n; j+=32 ){
      int nb = min( n-j, 32 );
      if (nb == 32) {
        if(i==0)
          PackMatrixB32( k, &B( 0, j ), ldb, &packedB[ j*k ] );
        AddDot4x32( k, &packedA[ i*k ], k , &packedB[ j*k ], 32, &C( i, j ), ldc );
      } else {
        int off = 0;
        if (nb >= 16) {
          if (i==0) PackMatrixB16( k, &B( 0, j ), ldb, &packedB[ j*k ] );
          AddDot4x16( k, &packedA[ i*k ], k , &packedB[ j*k ], 16, &C( i, j ), ldc );
          off = 16;
        }
        while (nb - off >= 8) {
          float pb8[ k * 8 ];
          PackMatrixB8( k, &B( 0, j+off ), ldb, pb8 );
          AddDot4x8( k, &packedA[ i*k ], k , pb8, 8, &C( i, j+off ), ldc );
          off += 8;
        }
        while (nb - off >= 4) {
          float pb4[ k * 4 ];
          PackMatrixB4( k, &B( 0, j+off ), ldb, pb4 );
          AddDot4x4( k, &packedA[ i*k ], k , pb4, 4, &C( i, j+off ), ldc );
          off += 4;
        }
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

void PackMatrixB32( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){
    float *b_ji_pntr = &B( i, 0 );
    for (int c=0; c<32; c++)
      *b_to++ = *(b_ji_pntr + c);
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

void PackMatrixB8( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){
    float *b_ji_pntr = &B( i, 0 );
    for (int c=0; c<8; c++)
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

// AddDot4x32: 4 rows × 32 cols, 16 accumulator YMMs, 4 B-loads per k-iter
void AddDot4x32( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t
    c00[4], c10[4], c20[4], c30[4],
    bv[4], a0, a1, a2, a3;

  for (int l=0; l<4; l++) {
    c00[l].v = _mm256_loadu_ps( &C( 0, l*8 ) );
    c10[l].v = _mm256_loadu_ps( &C( 1, l*8 ) );
    c20[l].v = _mm256_loadu_ps( &C( 2, l*8 ) );
    c30[l].v = _mm256_loadu_ps( &C( 3, l*8 ) );
  }

  for (int p=0; p<k; p++ ){
    for (int l=0; l<4; l++)
      bv[l].v = _mm256_loadu_ps( (float *) (b + l*8) );
    b += 32;

    a0.v = _mm256_set1_ps( *(float *) a );
    a1.v = _mm256_set1_ps( *(float *) (a+1) );
    a2.v = _mm256_set1_ps( *(float *) (a+2) );
    a3.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;

    for (int l=0; l<4; l++) {
      c00[l].v = _mm256_fmadd_ps( a0.v, bv[l].v, c00[l].v );
      c10[l].v = _mm256_fmadd_ps( a1.v, bv[l].v, c10[l].v );
      c20[l].v = _mm256_fmadd_ps( a2.v, bv[l].v, c20[l].v );
      c30[l].v = _mm256_fmadd_ps( a3.v, bv[l].v, c30[l].v );
    }
  }

  for (int l=0; l<4; l++) {
    _mm256_storeu_ps( &C( 0, l*8 ), c00[l].v );
    _mm256_storeu_ps( &C( 1, l*8 ), c10[l].v );
    _mm256_storeu_ps( &C( 2, l*8 ), c20[l].v );
    _mm256_storeu_ps( &C( 3, l*8 ), c30[l].v );
  }
}

// 4×16 fallback
void AddDot4x16( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t c00[2], c10[2], c20[2], c30[2], bv[2], a0, a1, a2, a3;

  for (int l=0; l<2; l++) {
    c00[l].v = _mm256_loadu_ps( &C( 0, l*8 ) );
    c10[l].v = _mm256_loadu_ps( &C( 1, l*8 ) );
    c20[l].v = _mm256_loadu_ps( &C( 2, l*8 ) );
    c30[l].v = _mm256_loadu_ps( &C( 3, l*8 ) );
  }
  for (int p=0; p<k; p++ ){
    for (int l=0; l<2; l++) bv[l].v = _mm256_loadu_ps( (float *) (b + l*8) );
    b += 16;
    a0.v = _mm256_set1_ps( *(float *) a );
    a1.v = _mm256_set1_ps( *(float *) (a+1) );
    a2.v = _mm256_set1_ps( *(float *) (a+2) );
    a3.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;
    for (int l=0; l<2; l++) {
      c00[l].v = _mm256_fmadd_ps( a0.v, bv[l].v, c00[l].v );
      c10[l].v = _mm256_fmadd_ps( a1.v, bv[l].v, c10[l].v );
      c20[l].v = _mm256_fmadd_ps( a2.v, bv[l].v, c20[l].v );
      c30[l].v = _mm256_fmadd_ps( a3.v, bv[l].v, c30[l].v );
    }
  }
  for (int l=0; l<2; l++) {
    _mm256_storeu_ps( &C( 0, l*8 ), c00[l].v );
    _mm256_storeu_ps( &C( 1, l*8 ), c10[l].v );
    _mm256_storeu_ps( &C( 2, l*8 ), c20[l].v );
    _mm256_storeu_ps( &C( 3, l*8 ), c30[l].v );
  }
}

// 4×8 fallback (packed stride ldb)
void AddDot4x8( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t c00, c10, c20, c30, bv, a0, a1, a2, a3;

  c00.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c10.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c20.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c30.v = _mm256_loadu_ps( &C( 3, 0 ) );
  for (int p=0; p<k; p++ ){
    bv.v = _mm256_loadu_ps( (float *) b );
    b += ldb;
    a0.v = _mm256_set1_ps( *(float *) a );
    a1.v = _mm256_set1_ps( *(float *) (a+1) );
    a2.v = _mm256_set1_ps( *(float *) (a+2) );
    a3.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;
    c00.v = _mm256_fmadd_ps( a0.v, bv.v, c00.v );
    c10.v = _mm256_fmadd_ps( a1.v, bv.v, c10.v );
    c20.v = _mm256_fmadd_ps( a2.v, bv.v, c20.v );
    c30.v = _mm256_fmadd_ps( a3.v, bv.v, c30.v );
  }
  _mm256_storeu_ps( &C( 0, 0 ), c00.v );
  _mm256_storeu_ps( &C( 1, 0 ), c10.v );
  _mm256_storeu_ps( &C( 2, 0 ), c20.v );
  _mm256_storeu_ps( &C( 3, 0 ), c30.v );
}

// 4×4 fallback
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  v8sf_t c00, c10, c20, c30, bv, a0, a1, a2, a3;

  c00.v = _mm256_loadu_ps( &C( 0, 0 ) );
  c10.v = _mm256_loadu_ps( &C( 1, 0 ) );
  c20.v = _mm256_loadu_ps( &C( 2, 0 ) );
  c30.v = _mm256_loadu_ps( &C( 3, 0 ) );
  for (int p=0; p<k; p++ ){
    bv.v = _mm256_set1_ps( *(float *) b );
    b += 4;
    a0.v = _mm256_set1_ps( *(float *) a );
    a1.v = _mm256_set1_ps( *(float *) (a+1) );
    a2.v = _mm256_set1_ps( *(float *) (a+2) );
    a3.v = _mm256_set1_ps( *(float *) (a+3) );
    a += 4;
    c00.v = _mm256_fmadd_ps( a0.v, bv.v, c00.v );
    c10.v = _mm256_fmadd_ps( a1.v, bv.v, c10.v );
    c20.v = _mm256_fmadd_ps( a2.v, bv.v, c20.v );
    c30.v = _mm256_fmadd_ps( a3.v, bv.v, c30.v );
  }
  _mm256_storeu_ps( &C( 0, 0 ), c00.v );
  _mm256_storeu_ps( &C( 1, 0 ), c10.v );
  _mm256_storeu_ps( &C( 2, 0 ), c20.v );
  _mm256_storeu_ps( &C( 3, 0 ), c30.v );
}
