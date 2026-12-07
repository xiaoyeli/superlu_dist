#pragma once

#include "superlu_ddefs.h"
#include "superlu_zdefs.h"
#include "superlu_sdefs.h"
/* The single complex interface below is declared only when superlu_cdefs.h
   has been included before this header (see SUPERLU_CDEFS_H). */

// int_t pdgstrf3d_v100(superlu_dist_options_t *options, int m, int n, double anorm,
//                      dtrf3Dpartition_t *trf3Dpartition, SCT_t *SCT,
//                      dLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
//                      SuperLUStat_t *stat, int *info);

#ifdef __cplusplus
extern "C"
{
#endif

    struct dLUstruct_v1;
    typedef struct dLUstruct_v1 *dLUgpu_Handle;

    dLUgpu_Handle dCreateLUgpuHandle(int_t nsupers, int_t ldt_, dtrf3Dpartition_t *trf3Dpartition, dLUstruct_t *LUstruct, gridinfo3d_t *grid3d, SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat, double thresh_, int *info_);

    void dDestroyLUgpuHandle(dLUgpu_Handle LuH);

    int dGatherFactoredLU3Dto2D(dLUgpu_Handle LuH);

    int dCopyLUGPU2Host(dLUgpu_Handle LuH, dLUstruct_t *LUstruct);

    int pdgstrf3d_LUv1(dLUgpu_Handle LUHand);

    // Forward declaration of structs 
    // Forward declarations
// struct strf3Dpartition_t;
// typedef struct strf3Dpartition_t strf3Dpartition_t;
// struct sLUstruct_t;
// typedef struct sLUstruct_t sLUstruct_t;
// ctrf3Dpartition_t and cLUstruct_t cannot be forward-declared here: they are
// typedefs of unnamed structs in superlu_cdefs.h, so a second typedef clashes.
// struct ztrf3Dpartition_t;
// typedef struct ztrf3Dpartition_t ztrf3Dpartition_t;
// struct zLUstruct_t;
// typedef struct zLUstruct_t zLUstruct_t;

//  Define the single precision real interface
    struct sLUstruct_v1;
    typedef struct sLUstruct_v1 *sLUgpu_Handle;

    // extern sLUgpu_Handle sCreateLUgpuHandle(int_t nsupers, int_t ldt_, 
    // strf3Dpartition_t *trf3Dpartition,
    //                                        sLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
    //                                        SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
    //                                        double thresh_, int *info_);
    extern sLUgpu_Handle sCreateLUgpuHandle(int_t nsupers, int_t ldt_, strf3Dpartition_t *trf3Dpartition,
                                     sLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                     SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                     float thresh_, int *info_);

    void sDestroyLUgpuHandle(sLUgpu_Handle LuH);

    extern int sgatherFactoredLU3Dto2D(sLUgpu_Handle LuH);

    int sCopyLUGPU2Host(sLUgpu_Handle LuH, sLUstruct_t *LUstruct);
    int psgstrf3d_LUv1(sLUgpu_Handle LUHand);

    extern int psgstrf3d_LUpackedInterface(sLUgpu_Handle LUHand);

#ifdef SUPERLU_CDEFS_H
//  Define the single precision complex interface
    struct cLUstruct_v1;
    typedef struct cLUstruct_v1 *cLUgpu_Handle;

    extern cLUgpu_Handle cCreateLUgpuHandle(int_t nsupers, int_t ldt_, ctrf3Dpartition_t *trf3Dpartition,
                                           cLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                           SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                           float thresh_, int *info_);

    void cDestroyLUgpuHandle(cLUgpu_Handle LuH);

    extern int cgatherFactoredLU3Dto2D(cLUgpu_Handle LuH);

    int cCopyLUGPU2Host(cLUgpu_Handle LuH, cLUstruct_t *LUstruct);
    int pcgstrf3d_LUv1(cLUgpu_Handle LUHand);
    extern int pcgstrf3d_LUpackedInterface(cLUgpu_Handle LUHand);
#endif /* SUPERLU_CDEFS_H */

    struct zLUstruct_v1;
    typedef struct zLUstruct_v1 *zLUgpu_Handle;

    extern zLUgpu_Handle zCreateLUgpuHandle(int_t nsupers, int_t ldt_, ztrf3Dpartition_t *trf3Dpartition,
                                           zLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                           SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                           double thresh_, int *info_);

    void zDestroyLUgpuHandle(zLUgpu_Handle LuH);

    extern int zgatherFactoredLU3Dto2D(zLUgpu_Handle LuH);

    int zCopyLUGPU2Host(zLUgpu_Handle LuH, zLUstruct_t *LUstruct);
    int pzgstrf3d_LUv1(zLUgpu_Handle LUHand);
    extern int pzgstrf3d_LUpackedInterface(zLUgpu_Handle LUHand);

    // Forward declaration for batched interface
    // Single 
    struct sBatchFactorizeWorkspace;
    typedef struct sBatchFactorizeWorkspace* sBatchFactorize_Handle;

    extern int ssparseTreeFactorBatchGPU(sBatchFactorize_Handle ws, sForest_t *sforest);

    extern sBatchFactorize_Handle sgetBatchFactorizeWorkspace(
        int_t nsupers, int_t ldt, strf3Dpartition_t *trf3Dpartition, sLUstruct_t *LUstruct, 
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
    );

    extern void scopyGPULUDataToHost(
        sBatchFactorize_Handle ws, sLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
        SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
    );

    extern void sfreeBatchFactorizeWorkspace(sBatchFactorize_Handle ws);

    /* Device-resident batch factorization (pattern-reuse steps keep the GPU
       workspace and refill the device L/U directly from the values of A). */
    extern sBatchFactorize_Handle sgetBatchFactorizeWorkspaceEx(
        int_t nsupers, int_t ldt, strf3Dpartition_t *trf3Dpartition, sLUstruct_t *LUstruct,
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info,
        int convertU
    );
    extern int sbatchDevResSetup(sBatchFactorize_Handle ws, sLUstruct_t *LUstruct,
                                 float *avals, int_t nnz, const int64_t *map_host);
    extern int sbatchDevResRefill(sBatchFactorize_Handle ws, const float *avals, int_t nnz);
    extern void sbatchDevResFree(sBatchFactorize_Handle ws);
    /* Stage 3: feed the GPU triangular solve from the device factors. */
    extern int sbatchDevResSolveSetup(sBatchFactorize_Handle ws, const int64_t *umap_host, int64_t ucnt);
    extern int sbatchDevResSolveReady(sBatchFactorize_Handle ws);
    extern int sbatchDevResSolveRefresh(sBatchFactorize_Handle ws, sLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol);
    /* The device-resident A/RHS/solution path, as in double; with svbatch_ctx_t.wide the caller's arrays are double. */
    extern int  sbatchDevResSetupA(sBatchFactorize_Handle ws, int nsys, int_t nnz2, const int64_t *posmap,
                                   const double *scale2, const int *ent_sys, const int *ent_idx, double anorm);
    extern int  sbatchDevResRefillA(sBatchFactorize_Handle ws, int from_device, float **Aptrs, const int *nnzd);
    extern int  sbatchDevResRescaleA(sBatchFactorize_Handle ws, const double *scale2, int_t nnz2);
    extern int  sbatchDevResGatherA(sBatchFactorize_Handle ws, int from_device, float **Aptrs, float **host_cat);
    extern int  sbatchDevResAReady(sBatchFactorize_Handle ws);
    extern int  sbatchDevResAPrefilled(sBatchFactorize_Handle ws);   /* returns and clears the flag */
    extern double sbatchDevResAnorm(sBatchFactorize_Handle ws);
    /* GPU-resident RHS/solution for the batched interface (options->GPURES). */
    extern int  svbatch_gpures_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr,
                                     float **ReqPtr, float **CeqPtr, DiagScale_t *DiagScale);
    extern int  svbatch_gpures_stack(svbatch_ctx_t *ctx, int batchCount, float **RHSptr, int *ldRHS, int nrhs);
    extern int  svbatch_gpures_unstack(svbatch_ctx_t *ctx, int batchCount, float **Xptr, int *ldX, int nrhs);
    extern void svbatch_gpures_free(svbatch_ctx_t *ctx);
    extern int  svbatch_gpures_rescale(svbatch_ctx_t *ctx, int batchCount, int *m, float **ReqPtr, float **CeqPtr, DiagScale_t *DiagScale);
    extern int  svbatch_fast_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr, int nrhs,
                                   const int_t *fast_in, const int_t *fast_out, int_t xlen);
    extern int  svbatch_fast_send_ptrs(svbatch_ctx_t *ctx, int batchCount, float **RHSptr, int *ldRHS, float **Xptr, int *ldX);
    extern int  svbatch_fast_stack(svbatch_ctx_t *ctx, float *d_x, void *stream);
    extern int  svbatch_fast_unstack(svbatch_ctx_t *ctx, int nrhs, const float *d_x, void *stream);
    extern int  svbatch_graph_begin(void *stream);
    extern int  svbatch_graph_end(void *stream, void **exec);
    extern int  svbatch_graph_launch(void *exec, void *stream);
    extern void svbatch_graph_free(void **exec);
    extern void *sbatchDevResStream(sBatchFactorize_Handle ws);
    extern void sbatchDevResSetFlags(sBatchFactorize_Handle ws, int defer_info, int capturing);
    extern int  sbatchDevResInfoMax(sBatchFactorize_Handle ws);
    extern int  sbatchDevResSendAptrs(sBatchFactorize_Handle ws, float **Aptrs);
    /* Iterative refinement on the device for the batched fast path; svbatch_spmv is the batched SpMV. */
    extern int  svbatch_ir_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int *n, handle_t *SparseMatrix_handles,
                                 int **RpivPtr, int **CpivPtr);
    extern void svbatch_ir_free(svbatch_ctx_t *ctx);
    extern int  svbatch_spmv(svbatch_ctx_t *ctx, int nrhs, int resid, const double *d_xs, double *d_ys, void *stream);
    extern int  svbatch_ir_update(svbatch_ctx_t *ctx, int nrhs, int first, const float *d_x, void *stream);
    extern int  svbatch_ir_stack(svbatch_ctx_t *ctx, float *d_x, void *stream);
    extern int  svbatch_ir_fetch(svbatch_ctx_t *ctx, int nrhs, void *stream);
    extern void sbatchDevResSetWide(sBatchFactorize_Handle ws, int wide);   /* the caller's device values are double */

struct dBatchFactorizeWorkspace;

    // Double 
    typedef struct dBatchFactorizeWorkspace* dBatchFactorize_Handle;

    extern int dsparseTreeFactorBatchGPU(dBatchFactorize_Handle ws, sForest_t *sforest);

    extern dBatchFactorize_Handle dgetBatchFactorizeWorkspace(
        int_t nsupers, int_t ldt, dtrf3Dpartition_t *trf3Dpartition, dLUstruct_t *LUstruct, 
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
    );

    extern void dcopyGPULUDataToHost(
        dBatchFactorize_Handle ws, dLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
        SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
    );

    extern void dfreeBatchFactorizeWorkspace(dBatchFactorize_Handle ws);

    /* Device-resident batch factorization (pattern-reuse steps keep the GPU
       workspace and refill the device L/U directly from the values of A). */
    extern dBatchFactorize_Handle dgetBatchFactorizeWorkspaceEx(
        int_t nsupers, int_t ldt, dtrf3Dpartition_t *trf3Dpartition, dLUstruct_t *LUstruct,
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info,
        int convertU
    );
    extern int dbatchDevResSetup(dBatchFactorize_Handle ws, dLUstruct_t *LUstruct,
                                 double *avals, int_t nnz, const int64_t *map_host);
    extern int dbatchDevResRefill(dBatchFactorize_Handle ws, const double *avals, int_t nnz);
    extern void dbatchDevResFree(dBatchFactorize_Handle ws);
    /* Stage 3: feed the GPU triangular solve from the device factors. */
    extern int dbatchDevResSolveSetup(dBatchFactorize_Handle ws, const int64_t *umap_host, int64_t ucnt);
    extern int dbatchDevResSolveReady(dBatchFactorize_Handle ws);
    extern int dbatchDevResSolveRefresh(dBatchFactorize_Handle ws, dLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol);
    /* Stage 4: refill the device L/U straight from the caller's per-system values. */
    extern int  dbatchDevResSetupA(dBatchFactorize_Handle ws, int nsys, int_t nnz2, const int64_t *posmap,
                                   const double *scale2, const int *ent_sys, const int *ent_idx, double anorm);
    extern int  dbatchDevResRefillA(dBatchFactorize_Handle ws, int from_device, double **Aptrs, const int *nnzd);
    extern int  dbatchDevResRescaleA(dBatchFactorize_Handle ws, const double *scale2, int_t nnz2);
    extern int  dbatchDevResGatherA(dBatchFactorize_Handle ws, int from_device, double **Aptrs, double **host_cat);
    extern int  dbatchDevResAReady(dBatchFactorize_Handle ws);
    extern int  dbatchDevResAPrefilled(dBatchFactorize_Handle ws);   /* returns and clears the flag */
    extern double dbatchDevResAnorm(dBatchFactorize_Handle ws);
    /* GPU-resident RHS/solution for the batched interface (options->GPURES). */
    extern int  dvbatch_gpures_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr,
                                     double **ReqPtr, double **CeqPtr, DiagScale_t *DiagScale);
    extern int  dvbatch_gpures_stack(dvbatch_ctx_t *ctx, int batchCount, double **RHSptr, int *ldRHS, int nrhs);
    extern int  dvbatch_gpures_unstack(dvbatch_ctx_t *ctx, int batchCount, double **Xptr, int *ldX, int nrhs);
    extern void dvbatch_gpures_free(dvbatch_ctx_t *ctx);
    extern int  dvbatch_gpures_rescale(dvbatch_ctx_t *ctx, int batchCount, int *m, double **ReqPtr, double **CeqPtr, DiagScale_t *DiagScale);
    extern int  dvbatch_fast_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr, int nrhs,
                                   const int_t *fast_in, const int_t *fast_out, int_t xlen);
    extern int  dvbatch_fast_send_ptrs(dvbatch_ctx_t *ctx, int batchCount, double **RHSptr, int *ldRHS, double **Xptr, int *ldX);
    extern int  dvbatch_fast_stack(dvbatch_ctx_t *ctx, double *d_x, void *stream);
    extern int  dvbatch_fast_unstack(dvbatch_ctx_t *ctx, int nrhs, const double *d_x, void *stream);
    extern int  dvbatch_graph_begin(void *stream);
    extern int  dvbatch_graph_end(void *stream, void **exec);
    extern int  dvbatch_graph_launch(void *exec, void *stream);
    extern void dvbatch_graph_free(void **exec);
    extern void *dbatchDevResStream(dBatchFactorize_Handle ws);
    extern void dbatchDevResSetFlags(dBatchFactorize_Handle ws, int defer_info, int capturing);
    extern int  dbatchDevResInfoMax(dBatchFactorize_Handle ws);
    extern int  dbatchDevResSendAptrs(dBatchFactorize_Handle ws, double **Aptrs);
    /* Iterative refinement on the device for the batched fast path; dvbatch_spmv is the batched SpMV. */
    extern int  dvbatch_ir_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int *n, handle_t *SparseMatrix_handles,
                                 int **RpivPtr, int **CpivPtr);
    extern void dvbatch_ir_free(dvbatch_ctx_t *ctx);
    extern int  dvbatch_spmv(dvbatch_ctx_t *ctx, int nrhs, int resid, const double *d_xs, double *d_ys, void *stream);
    extern int  dvbatch_ir_update(dvbatch_ctx_t *ctx, int nrhs, int first, const double *d_x, void *stream);
    extern int  dvbatch_ir_stack(dvbatch_ctx_t *ctx, double *d_x, void *stream);
    extern int  dvbatch_ir_fetch(dvbatch_ctx_t *ctx, int nrhs, void *stream);

    // Double complex
    typedef struct zBatchFactorizeWorkspace* zBatchFactorize_Handle;

    extern int zsparseTreeFactorBatchGPU(zBatchFactorize_Handle ws, sForest_t *sforest);

    extern zBatchFactorize_Handle zgetBatchFactorizeWorkspace(
        int_t nsupers, int_t ldt, ztrf3Dpartition_t *trf3Dpartition, zLUstruct_t *LUstruct, 
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
    );

    extern void zcopyGPULUDataToHost(
        zBatchFactorize_Handle ws, zLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
        SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
    );

    extern void zfreeBatchFactorizeWorkspace(zBatchFactorize_Handle ws);

    /* Device-resident batch factorization (pattern-reuse steps keep the GPU
       workspace and refill the device L/U directly from the values of A). */
    extern zBatchFactorize_Handle zgetBatchFactorizeWorkspaceEx(
        int_t nsupers, int_t ldt, ztrf3Dpartition_t *trf3Dpartition, zLUstruct_t *LUstruct,
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info,
        int convertU
    );
    extern int zbatchDevResSetup(zBatchFactorize_Handle ws, zLUstruct_t *LUstruct,
                                 doublecomplex *avals, int_t nnz, const int64_t *map_host);
    extern int zbatchDevResRefill(zBatchFactorize_Handle ws, const doublecomplex *avals, int_t nnz);
    extern void zbatchDevResFree(zBatchFactorize_Handle ws);
    /* Stage 3: feed the GPU triangular solve from the device factors. */
    extern int zbatchDevResSolveSetup(zBatchFactorize_Handle ws, const int64_t *umap_host, int64_t ucnt);
    extern int zbatchDevResSolveReady(zBatchFactorize_Handle ws);
    extern int zbatchDevResSolveRefresh(zBatchFactorize_Handle ws, zLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol);

#ifdef SUPERLU_CDEFS_H
    // Single complex
    typedef struct cBatchFactorizeWorkspace* cBatchFactorize_Handle;

    extern int csparseTreeFactorBatchGPU(cBatchFactorize_Handle ws, sForest_t *sforest);

    extern cBatchFactorize_Handle cgetBatchFactorizeWorkspace(
        int_t nsupers, int_t ldt, ctrf3Dpartition_t *trf3Dpartition, cLUstruct_t *LUstruct, 
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
    );

    extern void ccopyGPULUDataToHost(
        cBatchFactorize_Handle ws, cLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
        SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
    );

    extern void cfreeBatchFactorizeWorkspace(cBatchFactorize_Handle ws);

    /* Device-resident batch factorization (pattern-reuse steps keep the GPU
       workspace and refill the device L/U directly from the values of A). */
    extern cBatchFactorize_Handle cgetBatchFactorizeWorkspaceEx(
        int_t nsupers, int_t ldt, ctrf3Dpartition_t *trf3Dpartition, cLUstruct_t *LUstruct,
        gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info,
        int convertU
    );
    extern int cbatchDevResSetup(cBatchFactorize_Handle ws, cLUstruct_t *LUstruct,
                                 complex *avals, int_t nnz, const int64_t *map_host);
    extern int cbatchDevResRefill(cBatchFactorize_Handle ws, const complex *avals, int_t nnz);
    extern void cbatchDevResFree(cBatchFactorize_Handle ws);
    /* Stage 3: feed the GPU triangular solve from the device factors. */
    extern int cbatchDevResSolveSetup(cBatchFactorize_Handle ws, const int64_t *umap_host, int64_t ucnt);
    extern int cbatchDevResSolveReady(cBatchFactorize_Handle ws);
    extern int cbatchDevResSolveRefresh(cBatchFactorize_Handle ws, cLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol);
#endif /* SUPERLU_CDEFS_H */
#ifdef __cplusplus
}
#endif
