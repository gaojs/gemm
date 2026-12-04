/* Create macros so that the matrices are stored in row-major order */
#define A(i,j) a[ (i)*lda + (j) ]
#define B(i,j) b[ (i)*ldb + (j) ]
#define C(i,j) c[ (i)*ldc + (j) ]

/* Block sizes */
#define nc 128
#define kc 256
#define ma 2048

#define min( i, j ) ( (i)<(j) ? (i): (j) )

/* Routine for computing C = A * B + C */
void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc );
void InnerKernel( int m, int n, int k, float *a, int lda, 
    float *b, int ldb, float *c, int ldc, int first_time );
void PackMatrixA( int, float *, int, float * );
void PackMatrixB( int, float *, int, float * );

void MY_MMult( int m, int n, int k, float *a, int lda, 
                                    float *b, int ldb,
                                    float *c, int ldc )
{
  /* This time, we compute a m x nc block of C by a call to the InnerKernel */
  for (int p=0; p<k; p+=kc ){
    int kb = min( k-p, kc );
    for (int j=0; j<n; j+=nc ){
      int nb = min( n-j, nc );
      InnerKernel( m, nb, kb, &A( 0, p), lda, &B(p, j ), ldb, &C( 0,j ), ldc, j==0);
    }
  }
}

void InnerKernel( int m, int n, int k, float *a, int lda, 
                                       float *b, int ldb,
                                       float *c, int ldc, int first_time )
{
  static float packedA[ ma * kc ];
  float packedB[ k * n ];
  for (int i=0; i<m; i+=4 ){ /* Loop over the rows of C */  
    if(first_time)
      PackMatrixA( k, &A( i, 0 ), lda, &packedA[ i*k ] );
    for (int j=0; j<n; j+=4 ){ /* Loop over the columns of C*/
      /* Update C( i,j ), C( i,j+1 ), C( i,j+2 ), and C( i,j+3 ) in
	 one routine (four inner products) */
      if(i==0)
      PackMatrixB( k, &B( 0, j ), ldb, &packedB[ j*k ] );
      AddDot4x4( k, &packedA[ i*k ], k , &packedB[j*k], 4, &C( i,j ), ldc );
    }
  }
}

void PackMatrixA( int k, float *a, int lda, float *a_to )
{
  float
    *a_0i_pntr = &A( 0, 0 ), *a_1i_pntr = &A( 1, 0 ),
    *a_2i_pntr = &A( 2, 0 ), *a_3i_pntr = &A( 3, 0 );

  for(int j=0; j<k; j++){ /* loop over columns of A */
    *a_to++ = *a_0i_pntr++;
    *a_to++ = *a_1i_pntr++;
    *a_to++ = *a_2i_pntr++;
    *a_to++ = *a_3i_pntr++;
  }
}

void PackMatrixB( int k, float *b, int ldb, float *b_to )
{
  for(int i=0; i<k; i++){  /* loop over rows of B */
    float *b_ji_pntr = &B( i, 0 );

    *b_to     = *b_ji_pntr;
    *(b_to+1) = *(b_ji_pntr+1);
    *(b_to+2) = *(b_ji_pntr+2);
    *(b_to+3) = *(b_ji_pntr+3);

    b_to += 4;
  }
}

#include <immintrin.h>

void AddDot4x4( int k, float *a, int lda,  float *b, int ldb, float *c, int ldc )
{
  __m128
    c_00_c_03_vreg, c_10_c_13_vreg, c_20_c_23_vreg, c_30_c_33_vreg,
    b_p0_b_p3_vreg,
    a_0p_vreg, a_1p_vreg, a_2p_vreg, a_3p_vreg;

  c_00_c_03_vreg = _mm_loadu_ps( &C( 0, 0 ) );
  c_10_c_13_vreg = _mm_loadu_ps( &C( 1, 0 ) );
  c_20_c_23_vreg = _mm_loadu_ps( &C( 2, 0 ) );
  c_30_c_33_vreg = _mm_loadu_ps( &C( 3, 0 ) );

  for (int p=0; p<k; p++ ){
    b_p0_b_p3_vreg = _mm_loadu_ps( (float *) b );
    b+=4;

    a_0p_vreg = _mm_set1_ps(*(float *)a );   /* load and duplicate */
    a_1p_vreg = _mm_set1_ps(*(float *)(a+1));   /* load and duplicate */
    a_2p_vreg = _mm_set1_ps(*(float *)(a+2) );   /* load and duplicate */
    a_3p_vreg = _mm_set1_ps(*(float *)(a+3) );   /* load and duplicate */
    a+=4;

    c_00_c_03_vreg = _mm_fmadd_ps( a_0p_vreg, b_p0_b_p3_vreg, c_00_c_03_vreg );
    c_10_c_13_vreg = _mm_fmadd_ps( a_1p_vreg, b_p0_b_p3_vreg, c_10_c_13_vreg );
    c_20_c_23_vreg = _mm_fmadd_ps( a_2p_vreg, b_p0_b_p3_vreg, c_20_c_23_vreg );
    c_30_c_33_vreg = _mm_fmadd_ps( a_3p_vreg, b_p0_b_p3_vreg, c_30_c_33_vreg );
  }

  _mm_storeu_ps( &C( 0, 0 ), c_00_c_03_vreg );
  _mm_storeu_ps( &C( 1, 0 ), c_10_c_13_vreg );
  _mm_storeu_ps( &C( 2, 0 ), c_20_c_23_vreg );
  _mm_storeu_ps( &C( 3, 0 ), c_30_c_33_vreg );
}
