#ifndef __SUPERLU_BATCH_WRAPPERS_H__
#define __SUPERLU_BATCH_WRAPPERS_H__

#include "superlu_sdefs.h"
#include "superlu_ddefs.h"
#include "superlu_zdefs.h"
#ifdef SLU_HAVE_SCOMPLEX /* library built with enable_scomplex=ON */
#include "superlu_cdefs.h"
#endif

#ifdef HAVE_MAGMA
#include "magma.h"
#define BatchDim_t magma_int_t

inline void convertType(magmaDoubleComplex& a, doublecomplex& b)
{ a.x = b.r; a.y = b.i; }
#ifdef SLU_HAVE_SCOMPLEX
inline void convertType(magmaFloatComplex& a, complex& b)
{ a.x = b.r; a.y = b.i; }
#endif

////////////////////////////////////////////////////////////////////////////////////
// MAGMA TRSM external defs
////////////////////////////////////////////////////////////////////////////////////
extern "C" void
magmablas_strsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    float alpha,
    float** dA_array,    magma_int_t* ldda,
    float** dB_array,    magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue);

extern "C" void
magmablas_dtrsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    double alpha,
    double** dA_array,    magma_int_t* ldda,
    double** dB_array,    magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue);
    
extern "C" void
magmablas_ztrsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    magmaDoubleComplex alpha,
    magmaDoubleComplex **dA_array, magma_int_t* ldda,
    magmaDoubleComplex **dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue );

extern "C" void
magmablas_ctrsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    magmaFloatComplex alpha,
    magmaFloatComplex **dA_array, magma_int_t* ldda,
    magmaFloatComplex **dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue );

////////////////////////////////////////////////////////////////////////////////////
// MAGMA TRSM wrappers
////////////////////////////////////////////////////////////////////////////////////
inline void magmablas_trsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    float alpha,
    float** dA_array,    magma_int_t* ldda,
    float** dB_array,    magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{ 
    magmablas_strsm_vbatched_nocheck(side, uplo, transA, diag, m, n, alpha, dA_array, ldda, dB_array, lddb, batchCount, queue); 
}

inline void magmablas_trsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    double alpha,
    double** dA_array,    magma_int_t* ldda,
    double** dB_array,    magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{ 
    magmablas_dtrsm_vbatched_nocheck(side, uplo, transA, diag, m, n, alpha, dA_array, ldda, dB_array, lddb, batchCount, queue); 
}

inline void magmablas_trsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    doublecomplex alpha,
    doublecomplex **dA_array, magma_int_t* ldda,
    doublecomplex **dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmaDoubleComplex magma_alpha;
    convertType(magma_alpha, alpha);
    
    magmablas_ztrsm_vbatched_nocheck(
        side, uplo, transA, diag, m, n, magma_alpha, (magmaDoubleComplex**)dA_array, ldda, 
        (magmaDoubleComplex**)dB_array, lddb, batchCount, queue
    ); 
}

#ifdef SLU_HAVE_SCOMPLEX
inline void magmablas_trsm_vbatched_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t* m, magma_int_t* n,
    complex alpha,
    complex **dA_array, magma_int_t* ldda,
    complex **dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmaFloatComplex magma_alpha;
    convertType(magma_alpha, alpha);
    
    magmablas_ctrsm_vbatched_nocheck(
        side, uplo, transA, diag, m, n, magma_alpha, (magmaFloatComplex**)dA_array, ldda, 
        (magmaFloatComplex**)dB_array, lddb, batchCount, queue
    ); 
}
#endif /* SLU_HAVE_SCOMPLEX */

/* _max_nocheck entry points: the caller supplies the per-batch maxima, so
   MAGMA does no device reduction, no host synchronization and no workspace
   allocation of its own (the plain entry points do all three on every call). */
inline void magmablas_trsm_vbatched_max_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t max_m, magma_int_t max_n, magma_int_t* m, magma_int_t* n,
    float alpha, float** dA_array, magma_int_t* ldda, float** dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{ magmablas_strsm_vbatched_max_nocheck(side, uplo, transA, diag, max_m, max_n, m, n, alpha, dA_array, ldda, dB_array, lddb, batchCount, queue); }

inline void magmablas_trsm_vbatched_max_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t max_m, magma_int_t max_n, magma_int_t* m, magma_int_t* n,
    double alpha, double** dA_array, magma_int_t* ldda, double** dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{ magmablas_dtrsm_vbatched_max_nocheck(side, uplo, transA, diag, max_m, max_n, m, n, alpha, dA_array, ldda, dB_array, lddb, batchCount, queue); }

inline void magmablas_trsm_vbatched_max_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t max_m, magma_int_t max_n, magma_int_t* m, magma_int_t* n,
    doublecomplex alpha, doublecomplex** dA_array, magma_int_t* ldda, doublecomplex** dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{
    magmaDoubleComplex magma_alpha;
    convertType(magma_alpha, alpha);
    magmablas_ztrsm_vbatched_max_nocheck(side, uplo, transA, diag, max_m, max_n, m, n, magma_alpha,
        (magmaDoubleComplex**)dA_array, ldda, (magmaDoubleComplex**)dB_array, lddb, batchCount, queue);
}

#ifdef SLU_HAVE_SCOMPLEX
inline void magmablas_trsm_vbatched_max_nocheck(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t max_m, magma_int_t max_n, magma_int_t* m, magma_int_t* n,
    complex alpha, complex** dA_array, magma_int_t* ldda, complex** dB_array, magma_int_t* lddb,
    magma_int_t batchCount, magma_queue_t queue)
{
    magmaFloatComplex magma_alpha;
    convertType(magma_alpha, alpha);
    magmablas_ctrsm_vbatched_max_nocheck(side, uplo, transA, diag, max_m, max_n, m, n, magma_alpha,
        (magmaFloatComplex**)dA_array, ldda, (magmaFloatComplex**)dB_array, lddb, batchCount, queue);
}
#endif /* SLU_HAVE_SCOMPLEX */

inline magma_int_t magma_getrf_nopiv_vbatched_max_nocheck(
    magma_int_t* m, magma_int_t* n, magma_int_t* minmn,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_minmn, magma_int_t max_mxn, magma_int_t nb, magma_int_t recnb,
    float **dA_array, magma_int_t *ldda, double eps, magma_int_t *info_array, magma_int_t batchCount, magma_queue_t queue)
{ return magma_sgetrf_nopiv_vbatched_max_nocheck(m, n, minmn, max_m, max_n, max_minmn, max_mxn, nb, recnb, dA_array, ldda, NULL, (float) eps, info_array, batchCount, queue); }

inline magma_int_t magma_getrf_nopiv_vbatched_max_nocheck(
    magma_int_t* m, magma_int_t* n, magma_int_t* minmn,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_minmn, magma_int_t max_mxn, magma_int_t nb, magma_int_t recnb,
    double **dA_array, magma_int_t *ldda, double eps, magma_int_t *info_array, magma_int_t batchCount, magma_queue_t queue)
{ return magma_dgetrf_nopiv_vbatched_max_nocheck(m, n, minmn, max_m, max_n, max_minmn, max_mxn, nb, recnb, dA_array, ldda, NULL, eps, info_array, batchCount, queue); }

inline magma_int_t magma_getrf_nopiv_vbatched_max_nocheck(
    magma_int_t* m, magma_int_t* n, magma_int_t* minmn,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_minmn, magma_int_t max_mxn, magma_int_t nb, magma_int_t recnb,
    doublecomplex **dA_array, magma_int_t *ldda, double eps, magma_int_t *info_array, magma_int_t batchCount, magma_queue_t queue)
{ return magma_zgetrf_nopiv_vbatched_max_nocheck(m, n, minmn, max_m, max_n, max_minmn, max_mxn, nb, recnb, (magmaDoubleComplex **)dA_array, ldda, NULL, eps, info_array, batchCount, queue); }

#ifdef SLU_HAVE_SCOMPLEX
inline magma_int_t magma_getrf_nopiv_vbatched_max_nocheck(
    magma_int_t* m, magma_int_t* n, magma_int_t* minmn,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_minmn, magma_int_t max_mxn, magma_int_t nb, magma_int_t recnb,
    complex **dA_array, magma_int_t *ldda, double eps, magma_int_t *info_array, magma_int_t batchCount, magma_queue_t queue)
{ return magma_cgetrf_nopiv_vbatched_max_nocheck(m, n, minmn, max_m, max_n, max_minmn, max_mxn, nb, recnb, (magmaFloatComplex **)dA_array, ldda, NULL, (float) eps, info_array, batchCount, queue); }
#endif /* SLU_HAVE_SCOMPLEX */

////////////////////////////////////////////////////////////////////////////////////
// MAGMA GETRF wrappers
////////////////////////////////////////////////////////////////////////////////////
inline magma_int_t
magma_getrf_nopiv_vbatched(
    magma_int_t* m, magma_int_t* n,
    float **dA_array, magma_int_t *ldda,
    float *dtol_array, double eps, magma_int_t *info_array,
    magma_int_t batchCount, magma_queue_t queue)
{
    return magma_sgetrf_nopiv_expert_vbatched(m, n, dA_array, ldda, dtol_array, eps, info_array, batchCount, queue); 
}

inline magma_int_t
magma_getrf_nopiv_vbatched(
    magma_int_t* m, magma_int_t* n,
    double **dA_array, magma_int_t *ldda,
    double *dtol_array, double eps, magma_int_t *info_array,
    magma_int_t batchCount, magma_queue_t queue)
{ 
    return magma_dgetrf_nopiv_expert_vbatched(m, n, dA_array, ldda, dtol_array, eps, info_array, batchCount, queue); 
}

inline magma_int_t
magma_getrf_nopiv_vbatched(
    magma_int_t* m, magma_int_t* n,
    doublecomplex **dA_array, magma_int_t *ldda,
    double *dtol_array, double eps, magma_int_t *info_array,
    magma_int_t batchCount, magma_queue_t queue)
{ 
    return magma_zgetrf_nopiv_expert_vbatched(m, n, (magmaDoubleComplex **)dA_array, ldda, dtol_array, eps, info_array, batchCount, queue);
}

#ifdef SLU_HAVE_SCOMPLEX
inline magma_int_t
magma_getrf_nopiv_vbatched(
    magma_int_t* m, magma_int_t* n,
    complex **dA_array, magma_int_t *ldda,
    float *dtol_array, double eps, magma_int_t *info_array,
    magma_int_t batchCount, magma_queue_t queue)
{ 
    return magma_cgetrf_nopiv_expert_vbatched(m, n, (magmaFloatComplex **)dA_array, ldda, dtol_array, eps, info_array, batchCount, queue);
}
#endif /* SLU_HAVE_SCOMPLEX */

////////////////////////////////////////////////////////////////////////////////////
// MAGMA GEMM wrappers
////////////////////////////////////////////////////////////////////////////////////
inline void
magmablas_gemm_vbatched_max_nocheck(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t* m, magma_int_t* n, magma_int_t* k,
    float alpha,
    float const * const * dA_array, magma_int_t* ldda,
    float const * const * dB_array, magma_int_t* lddb,
    float beta,
    float **dC_array, magma_int_t* lddc,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_k,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmablas_sgemm_vbatched_max_nocheck(
        transA, transB, m, n, k, alpha, dA_array, ldda, dB_array, lddb, beta, 
        dC_array, lddc, max_m, max_n, max_k, batchCount, queue
    ); 
}

inline void
magmablas_gemm_vbatched_max_nocheck(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t* m, magma_int_t* n, magma_int_t* k,
    double alpha,
    double const * const * dA_array, magma_int_t* ldda,
    double const * const * dB_array, magma_int_t* lddb,
    double beta,
    double **dC_array, magma_int_t* lddc,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_k,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmablas_dgemm_vbatched_max_nocheck(
        transA, transB, m, n, k, alpha, dA_array, ldda, dB_array, lddb, beta, 
        dC_array, lddc, max_m, max_n, max_k, batchCount, queue
    ); 
}

inline void
magmablas_gemm_vbatched_max_nocheck(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t* m, magma_int_t* n, magma_int_t* k,
    doublecomplex alpha,
    doublecomplex const * const * dA_array, magma_int_t* ldda,
    doublecomplex const * const * dB_array, magma_int_t* lddb,
    doublecomplex beta,
    doublecomplex **dC_array, magma_int_t* lddc,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_k,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmaDoubleComplex magma_alpha, magma_beta;
    convertType(magma_alpha, alpha);
    convertType(magma_beta, beta);

    magmablas_zgemm_vbatched_max_nocheck(
        transA, transB, m, n, k, magma_alpha, (magmaDoubleComplex const * const * )dA_array, ldda, 
        (magmaDoubleComplex const * const * )dB_array, lddb, magma_beta, 
        (magmaDoubleComplex **)dC_array, lddc, max_m, max_n, max_k, batchCount, queue
    ); 
}

#ifdef SLU_HAVE_SCOMPLEX
inline void
magmablas_gemm_vbatched_max_nocheck(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t* m, magma_int_t* n, magma_int_t* k,
    complex alpha,
    complex const * const * dA_array, magma_int_t* ldda,
    complex const * const * dB_array, magma_int_t* lddb,
    complex beta,
    complex **dC_array, magma_int_t* lddc,
    magma_int_t max_m, magma_int_t max_n, magma_int_t max_k,
    magma_int_t batchCount, magma_queue_t queue )
{ 
    magmaFloatComplex magma_alpha, magma_beta;
    convertType(magma_alpha, alpha);
    convertType(magma_beta, beta);

    magmablas_cgemm_vbatched_max_nocheck(
        transA, transB, m, n, k, magma_alpha, (magmaFloatComplex const * const * )dA_array, ldda, 
        (magmaFloatComplex const * const * )dB_array, lddb, magma_beta, 
        (magmaFloatComplex **)dC_array, lddc, max_m, max_n, max_k, batchCount, queue
    ); 
}
#endif /* SLU_HAVE_SCOMPLEX */

#else 
// Can define batched functions to be for loops over standard library calls when magma is not used
#define BatchDim_t int_t
#endif

inline void pconvert_flatten_skyline2UROWDATA(superlu_dist_options_t *options, gridinfo_t *grid, sLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ psconvert_flatten_skyline2UROWDATA(options, grid, LUstruct, stat, n); }
inline void pconvert_flatten_skyline2UROWDATA(superlu_dist_options_t *options, gridinfo_t *grid, dLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pdconvert_flatten_skyline2UROWDATA(options, grid, LUstruct, stat, n); }
inline void pconvert_flatten_skyline2UROWDATA(superlu_dist_options_t *options, gridinfo_t *grid, zLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pzconvert_flatten_skyline2UROWDATA(options, grid, LUstruct, stat, n); }
#ifdef SLU_HAVE_SCOMPLEX
inline void pconvert_flatten_skyline2UROWDATA(superlu_dist_options_t *options, gridinfo_t *grid, cLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pcconvert_flatten_skyline2UROWDATA(options, grid, LUstruct, stat, n); }
#endif

inline void pconvertUROWDATA2skyline(superlu_dist_options_t *options, gridinfo_t *grid, sLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ psconvertUROWDATA2skyline(options, grid, LUstruct, stat, n); }
inline void pconvertUROWDATA2skyline(superlu_dist_options_t *options, gridinfo_t *grid, dLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pdconvertUROWDATA2skyline(options, grid, LUstruct, stat, n); }
inline void pconvertUROWDATA2skyline(superlu_dist_options_t *options, gridinfo_t *grid, zLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pzconvertUROWDATA2skyline(options, grid, LUstruct, stat, n); }
#ifdef SLU_HAVE_SCOMPLEX
inline void pconvertUROWDATA2skyline(superlu_dist_options_t *options, gridinfo_t *grid, cLUstruct_t *LUstruct, SuperLUStat_t *stat, int n)
{ pcconvertUROWDATA2skyline(options, grid, LUstruct, stat, n); }
#endif

#endif 
