#pragma once
#include <cassert>
#include <algorithm>
#include <cmath>
#include "superlu_defs.h"
#include "superlu_dist_config.h"
// Note: gpu_wrapper.h (with gpuMalloc, gpuMemcpy, etc.) is included via
// superlu_defs.h -> gpu_api_utils.h -> gpu_wrapper.h

#define EPSILON 1e-3
#include "luAuxStructTemplated.hpp"  // threshPivValType and other type helpers
#include "cublas_cusolver_wrappers.hpp"
#include "xgstrf2.hpp"   // type-generic diagonal block factorization (replaces dgstrf2)

// #include "lupanels.hpp"

#include <complex>

template<typename T>
int checkArr(const T *A, const T *B, int n)
{
    double nrmA = 0;
    for (int i = 0; i < n; i++) {
        // For complex numbers, std::norm gives the squared magnitude.
        nrmA += sqnorm(A[i]);
    }
    nrmA = std::sqrt(nrmA);

    for (int i = 0; i < n; i++) {
        // Use std::abs for both real and complex numbers to get the magnitude.
        // assert(std::abs(A[i] - B[i]) <= EPSILON * nrmA / n);
        assert(std::sqrt(sqnorm(A[i] - B[i])) <= EPSILON * nrmA / n);
    }

    return 0;
}

template <typename T>
xlpanelGPU_t<T> xlpanel_t<T>::copyToGPU()
{
    if (isEmpty())
        return gpuPanel;
    size_t idxSize = sizeof(int_t) * indexSize();
    size_t valSize = sizeof(T) * nzvalSize();

    gpuErrchk(gpuMalloc(&gpuPanel.index, idxSize));
    gpuErrchk(gpuMalloc(&gpuPanel.val, valSize));

    gpuErrchk(gpuMemcpy(gpuPanel.index, index, idxSize, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(gpuPanel.val, val, valSize, gpuMemcpyHostToDevice));

    return gpuPanel;
}

template <typename T>
xlpanelGPU_t<T> xlpanel_t<T>::copyToGPU(void* basePtr)
{
    if (isEmpty())
        return gpuPanel;
    size_t idxSize = sizeof(int_t) * indexSize();
    size_t valSize = sizeof(T) * nzvalSize();

    gpuPanel.index = (int_t*) basePtr;
    gpuErrchk(gpuMemcpy(gpuPanel.index, index, idxSize, gpuMemcpyHostToDevice));

    basePtr = (char *)basePtr+ idxSize;
    gpuPanel.val = (T *) basePtr;

    gpuErrchk(gpuMemcpy(gpuPanel.val, val, valSize, gpuMemcpyHostToDevice));

    return gpuPanel;
}

template <typename T>
int_t xlpanel_t<T>::copyFromGPU()
{
    if(isEmpty())
        return 0;
    size_t valSize = sizeof(T) * nzvalSize();
    gpuErrchk(gpuMemcpy(val, gpuPanel.val,  valSize, gpuMemcpyDeviceToHost));
    return 0;
}

template <typename T>
int_t xupanel_t<T>::copyFromGPU()
{
    if(isEmpty())
        return 0;
    size_t valSize = sizeof(T) * nzvalSize();
    gpuErrchk(gpuMemcpy(val, gpuPanel.val,  valSize, gpuMemcpyDeviceToHost));
    return 0;
}

template <typename T>
int xupanel_t<T>::copyBackToGPU()
{
    if(isEmpty())
        return 0;
    size_t valSize = sizeof(T) * nzvalSize();
    gpuErrchk(gpuMemcpy(gpuPanel.val, val,  valSize, gpuMemcpyHostToDevice));
}

template <typename T>
int xlpanel_t<T>::copyBackToGPU()
{
    if(isEmpty())
        return 0;
    size_t valSize = sizeof(T) * nzvalSize();
    gpuErrchk(gpuMemcpy(gpuPanel.val, val,  valSize, gpuMemcpyHostToDevice));
}

template <typename T>
xupanelGPU_t<T> xupanel_t<T>::copyToGPU()
{
    if (isEmpty())
        return gpuPanel;
    size_t idxSize = sizeof(int_t) * indexSize();
    size_t valSize = sizeof(T) * nzvalSize();

    gpuErrchk(gpuMalloc(&gpuPanel.index, idxSize));
    gpuErrchk(gpuMalloc(&gpuPanel.val, valSize));

    gpuErrchk(gpuMemcpy(gpuPanel.index, index, idxSize, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(gpuPanel.val, val, valSize, gpuMemcpyHostToDevice));
    return gpuPanel;
}


template <typename T>
xupanelGPU_t<T> xupanel_t<T>::copyToGPU(void* basePtr)
{
    if (isEmpty())
        return gpuPanel;
    size_t idxSize = sizeof(int_t) * indexSize();
    size_t valSize = sizeof(T) * nzvalSize();

    gpuPanel.index = (int_t*) basePtr;
    gpuErrchk(gpuMemcpy(gpuPanel.index, index, idxSize, gpuMemcpyHostToDevice));

    basePtr = (char *)basePtr+ idxSize;
    gpuPanel.val = (T *) basePtr;

    gpuErrchk(gpuMemcpy(gpuPanel.val, val, valSize, gpuMemcpyHostToDevice));

    return gpuPanel;
}

template <typename T>
int xlpanel_t<T>::checkGPU()
{
    assert(isEmpty() == gpuPanel.isEmpty());

    if (isEmpty())
        return 0;

    size_t valSize = sizeof(T) * nzvalSize();

    std::vector<T> tmpArr(nzvalSize());
    gpuErrchk(gpuMemcpy(tmpArr.data(), gpuPanel.val, valSize, gpuMemcpyDeviceToHost));

    int out = checkArr(tmpArr.data(), val, nzvalSize());

    return 0;
}

template <typename T>
int_t xlpanel_t<T>::panelSolveGPU(gpublasHandle_t handle, gpuStream_t cuStream,
                              int_t ksupsz,
                              T *DiagBlk, // device pointer
                              int_t LDD)
{
    if (isEmpty())
        return 0;
    T *lPanelStPtr = blkPtrGPU(0); // &val[blkPtrOffset(0)];
    int_t len = nzrows();
    if (haveDiag())
    {
        lPanelStPtr = blkPtrGPU(1); // &val[blkPtrOffset(1)];
        len -= nbrow(0);
    }

    T alpha = one<T>();

    gpublasSetStream(handle, cuStream);
    gpublasStatus_t cbstatus =
        myCublasTrsm<T>(handle,
                    GPUBLAS_SIDE_RIGHT, GPUBLAS_FILL_MODE_UPPER,
                    GPUBLAS_OP_N, GPUBLAS_DIAG_NON_UNIT,
                    len, ksupsz, &alpha, DiagBlk, LDD,
                    lPanelStPtr, LDA());

    return 0;
}

template <typename T>
int_t xlpanel_t<T>::diagFactorPackDiagBlockGPU(int_t k,
                                           T *UBlk, int_t LDU,     // CPU pointers
                                           T *DiagLBlk, int_t LDD, // CPU pointers
                                           threshPivValType<T> thresh, int_t *xsup,
                                           superlu_dist_options_t *options,
                                           SuperLUStat_t *stat, int *info)
{
    int kSupSize = SuperSize(k);
    size_t dpitch = LDD * sizeof(T);
    size_t spitch = LDA() * sizeof(T);
    size_t width = kSupSize * sizeof(T);
    size_t height = kSupSize;
    T *val = blkPtrGPU(0);

    /* Use a regular heap buffer for the D2H copy and xgstrf2 computation.
       On AMD ROCm, gpuMallocHost (hipHostMalloc) returns a pointer in the GPU
       virtual address space.  CPU random-access operations (like the inner loops
       of xgstrf2) on such Write-Combining pinned memory cause SIGBUS / crashes.
       We therefore copy from GPU into a plain std::vector on the CPU heap, run
       xgstrf2 there, then memcpy the result into DiagLBlk (which may be pinned
       by the caller) before doing the H2D DMA back to the GPU. */
    std::vector<T> localDiagBuf(kSupSize * LDD);

    gpuErrchk(gpuMemcpy2D(localDiagBuf.data(), dpitch, val, spitch,
                 width, height, gpuMemcpyDeviceToHost));

    // xgstrf2 writes each U row into BlockUfactor (UBlk) AND leaves U in
    // diagBlk's upper triangle (rows are never modified after being read).
    // So localDiagBuf ends up in standard LAPACK combined L/U format, which is
    // exactly what the downstream TRSM panel solves expect.
    // However xgstrf2 unconditionally dereferences BlockUfactor (reads pivot
    // from ujrow[0], writes U rows), so passing NULL causes a crash or silent
    // corruption.  Allocate a scratch buffer when the caller passed NULL.
    T *tmpUBlk = UBlk;
    bool tmpOwned = false;
    if (!tmpUBlk) {
        tmpUBlk = new T[kSupSize * kSupSize]();
        LDU = kSupSize;
        tmpOwned = true;
    }

    /* Use a local info variable for xgstrf2.  The CUDA path (diagFactorCuSolver)
       calls cusolverDnDgetrf with devIpiv=NULL and NEVER reads the GPU-side dInfo,
       so zero pivots detected inside the dense diagonal-block factorization do NOT
       propagate to the caller's *info.  Mirror that behaviour here: zero pivots
       recorded by xgstrf2 stay local and do not set the global factorisation status.
       Callers that need to know about local singularity can inspect local_info. */
    int local_info = 0;
    xgstrf2(k, localDiagBuf.data(), LDD, tmpUBlk, LDU,
            thresh, xsup, options, stat, &local_info);

    if (tmpOwned) { delete[] tmpUBlk; tmpUBlk = nullptr; }

    /* Copy xgstrf2 result into DiagLBlk so the caller can see the factored block.
       DiagLBlk may be pinned memory (gpuMallocHost), but a plain memcpy into it
       is fine — it is only the random-access CPU read/write pattern of xgstrf2
       that is unsafe on WC pinned pages. */
    memcpy(DiagLBlk, localDiagBuf.data(), (size_t)kSupSize * LDD * sizeof(T));

    /* Use row-by-row gpuMemcpy (1D) instead of gpuMemcpy2D H2D to avoid
       a hang in hipMemcpy2D HostToDevice on AMD CDNA (gfx908, ROCm 6.2.x).
       DiagLBlk is pinned (gpuMallocHost) for reliable DMA. */
    for (size_t row = 0; row < height; row++) {
        gpuErrchk(gpuMemcpy((char*)val + row * spitch,
                             (char*)DiagLBlk + row * dpitch,
                             width, gpuMemcpyHostToDevice));
    }

    return 0;
}

#if defined(HAVE_HIP) || defined(HAVE_CUDA)
/* Pivot status of the device diagonal-block factorizations, accumulated on the
   device so that no supernode pays for a read-back:
     acc[0]  number of replaced (tiny or zero) pivots,
     acc[1]  smallest 1-based global column with an exactly zero pivot that was
             not replaced on request (INT_MAX: none).
   xLUstruct_t::pdgstrf3d resets them on entry and folds them into
   stat->TinyPivots and *info on exit.  The two ints live for the life of the process. */
inline int *slu_pivotAcc()
{
    static int *acc = nullptr;
    if (!acc) gpuErrchk(gpuMalloc(&acc, 2 * sizeof(int)));
    return acc;
}
inline void slu_pivotAccReset()
{
    int h[2] = {0, 2147483647};
    gpuErrchk(gpuMemcpy(slu_pivotAcc(), h, 2 * sizeof(int), gpuMemcpyHostToDevice));
}
inline void slu_pivotAccFetch(int *tiny, int *zerocol)
{
    int h[2];
    gpuErrchk(gpuMemcpy(h, slu_pivotAcc(), 2 * sizeof(int), gpuMemcpyDeviceToHost));
    *tiny = h[0]; *zerocol = (h[1] == 2147483647) ? 0 : h[1];
}
template <typename T>
__global__ void pivotDiagCheck_kernel(const T *A, int n, int lda, int colBase, int *acc);
#endif

#ifdef HAVE_CUDA
template <typename T>
int_t xlpanel_t<T>::diagFactorCuSolver(int_t k,
                                     cusolverDnHandle_t cusolverH, cudaStream_t cuStream,
                                    T *dWork, int* dInfo,  // GPU pointers
                                    T *dDiagBuf, int_t LDD, // GPU pointers
                                    threshPivValType<T> thresh, int_t *xsup,
                                    superlu_dist_options_t *options,
                                    SuperLUStat_t *stat, int *info)
{
    // cudaStream_t stream = NULL;
    int kSupSize = SuperSize(k);
    size_t dpitch = LDD * sizeof(T);
    size_t spitch = LDA() * sizeof(T);
    size_t width = kSupSize * sizeof(T);
    size_t height = kSupSize;
    T *val = blkPtrGPU(0);

    gpuCusolverErrchk(cusolverDnSetStream(cusolverH, cuStream));
    gpuCusolverErrchk(myCusolverGetrf<T>(cusolverH, kSupSize, kSupSize, val, LDA(), dWork, NULL, dInfo));
    /* a zero pivot leaves Inf/NaN in the factors: report it as the CPU path does */
    pivotDiagCheck_kernel<T><<<1, 256, 0, cuStream>>>(val, kSupSize, (int)LDA(), (int)xsup[k], slu_pivotAcc());

    gpuErrchk(gpuMemcpy2DAsync(dDiagBuf, dpitch, val, spitch,
                 width, height, gpuMemcpyDeviceToDevice, cuStream));
    gpuErrchk(gpuStreamSynchronize(cuStream));
    return 0;
}
#endif /* HAVE_CUDA */

#if defined(HAVE_HIP) || defined(HAVE_CUDA)
/* Also built for CUDA: cusolverDn*getrf without pivoting does no tiny-pivot
   replacement and returns Inf/NaN on zero pivots, so the CUDA path uses this
   kernel whenever options->ReplaceTinyPivot == YES (see dDFactPSolveGPU). */
/* ---- device helpers for the diagonal-block LU kernel (self-contained) ---- */
template <typename T> __device__ inline double dgf_sqnorm(const T &v);
template <> __device__ inline double dgf_sqnorm<double>(const double &v) { return v * v; }
template <> __device__ inline double dgf_sqnorm<float>(const float &v) { return (double)v * (double)v; }
template <> __device__ inline double dgf_sqnorm<doublecomplex>(const doublecomplex &v) { return v.r * v.r + v.i * v.i; }

/* setDiagToThreshold equivalents, matching the host versions in
   luAuxStructTemplated.hpp (real: sign-preserving; complex: {thresh,0}). */
template <typename T> __device__ inline void dgf_setThresh(T *p, double thresh);
/* After a dense no-pivot getrf (which neither replaces nor reliably reports a
   zero pivot when called without a pivot array): the first diagonal entry of
   the factored block that is zero or not finite -> acc[1] (see slu_pivotAcc). */
template <typename T>
__global__ void pivotDiagCheck_kernel(const T *A, int n, int lda, int colBase, int *acc)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        double mag = dgf_sqnorm<T>(A[(size_t)i * lda + i]);
        if (!(mag > 0.0) || mag > 1.7e308) atomicMin(&acc[1], colBase + i + 1);
    }
}
template <> __device__ inline void dgf_setThresh<double>(double *p, double t) { *p = (*p < 0) ? -t : t; }
template <> __device__ inline void dgf_setThresh<float>(float *p, double t) { *p = (*p < 0) ? -(float)t : (float)t; }
template <> __device__ inline void dgf_setThresh<doublecomplex>(doublecomplex *p, double t) { p->r = t; p->i = 0.0; }

/* Single-thread-block, no-pivot LU of an n x n diagonal block (column-major,
   leading dimension lda), performed in place — the GPU-native equivalent of
   the CPU xgstrf2.  Replaces exactly-zero pivots (and, when replaceTiny is
   set, tiny pivots |d|<thresh) with a thresholded value, exactly like
   xgstrf2 / SuperLU's CPU diagonal factorization.  This is required because
   rocsolver_*getrf_npvt divides by zero pivots and yields NaN, whereas the
   CUDA cuSolver path tolerates them.  acc (device, may be NULL; see
   slu_pivotAcc) counts the replaced pivots and, with reportZero, records the
   column colBase+j+1 of a zero pivot met without ReplaceTinyPivot. */
template <typename T>
__global__ void diagBlkLU_kernel(T *A, int n, int lda, double thresh,
                                 int replaceTiny, int *acc, int colBase, int reportZero)
{
    int tid = threadIdx.x;
    int nt  = blockDim.x;
    for (int j = 0; j < n; ++j)
    {
        if (tid == 0)
        {
            T *pa = &A[(size_t)j * lda + j];
            double mag = dgf_sqnorm<T>(*pa);
            if (mag == 0.0 || (replaceTiny && sqrt(mag) < thresh))
            {
                dgf_setThresh<T>(pa, thresh);
                if (acc) {
                    atomicAdd(&acc[0], 1);
                    if (mag == 0.0 && !replaceTiny && reportZero) atomicMin(&acc[1], colBase + j + 1);
                }
            }
        }
        __syncthreads();

        T pivot = A[(size_t)j * lda + j];
        /* scale column j below the diagonal by 1/pivot */
        for (int i = j + 1 + tid; i < n; i += nt)
            A[(size_t)j * lda + i] = A[(size_t)j * lda + i] / pivot;
        __syncthreads();

        /* rank-1 update of trailing submatrix: A[i,l] -= A[i,j]*A[j,l] */
        int m = n - j - 1;
        for (int idx = tid; idx < m * m; idx += nt)
        {
            int ii = j + 1 + (idx % m);
            int ll = j + 1 + (idx / m);
            A[(size_t)ll * lda + ii] =
                A[(size_t)ll * lda + ii] - A[(size_t)j * lda + ii] * A[(size_t)ll * lda + j];
        }
        __syncthreads();
    }
}

/* HIP equivalent of diagFactorCuSolver.

   The diagonal block is factored entirely on the GPU by diagBlkLU_kernel
   (no-pivot LU with tiny/zero-pivot replacement, mirroring SuperLU's CPU
   xgstrf2).  We do NOT use rocsolver_*getrf_npvt here: although it is the
   direct analogue of cusolverDn*getrf, it divides by zero pivots and emits
   NaN for the (near-)singular diagonal blocks that arise from ill-conditioned
   matrices, whereas cuSolver tolerates them.  The custom kernel reproduces
   cuSolver/xgstrf2's tolerant behaviour while staying fully on-device.

   The factorization and the D2D copy into dDiagBuf both run on cuStream, so
   they are correctly ordered with the rest of the panel's GPU work. */
template <typename T>
int_t xlpanel_t<T>::diagFactorGPU(int_t k,
                                  gpuStream_t cuStream,
                                  T *dDiagBuf, int_t LDD, // GPU pointers
                                  threshPivValType<T> thresh, int_t *xsup,
                                  superlu_dist_options_t *options,
                                  SuperLUStat_t *stat, int *info)
{
    if (isEmpty()) return 0;

    int kSupSize = SuperSize(k);
    size_t dpitch = LDD * sizeof(T);
    size_t spitch = LDA() * sizeof(T);
    size_t width  = kSupSize * sizeof(T);
    size_t height = kSupSize;
    T *val = blkPtrGPU(0);

    int replaceTiny = (options->ReplaceTinyPivot == YES) ? 1 : 0;
    int nThreads = kSupSize < 32 ? (kSupSize > 0 ? kSupSize * 8 : 1) : 256;
    if (nThreads > 256) nThreads = 256;
    diagBlkLU_kernel<T><<<1, nThreads, 0, cuStream>>>(
        val, kSupSize, (int)LDA(), (double)thresh, replaceTiny, slu_pivotAcc(), (int)xsup[k],
#ifdef HAVE_CUDA
        1
#else
        0   /* HIP: zero pivots are replaced silently, as before */
#endif
        );

    /* D2D copy to dDiagBuf on the same stream — correctly ordered after the LU. */
    gpuErrchk(gpuMemcpy2DAsync(dDiagBuf, dpitch, val, spitch,
                               width, height, gpuMemcpyDeviceToDevice, cuStream));
    gpuErrchk(gpuStreamSynchronize(cuStream));
    return 0;
}
#endif /* HAVE_HIP || HAVE_CUDA */

template <typename T>
int_t xupanel_t<T>::panelSolveGPU(gpublasHandle_t handle, gpuStream_t cuStream,
                              int_t ksupsz, T *DiagBlk, int_t LDD)
{
    if (isEmpty())
        return 0;

    T alpha = one<T>();

    gpublasSetStream(handle, cuStream);
    gpublasStatus_t cbstatus =
        myCublasTrsm<T>(handle,
                    GPUBLAS_SIDE_LEFT, GPUBLAS_FILL_MODE_LOWER,
                    GPUBLAS_OP_N, GPUBLAS_DIAG_UNIT,
                    ksupsz, nzcols(), &alpha, DiagBlk, LDD,
                    blkPtrGPU(0), LDA());

    return 0;
}

template <typename T>
int xupanel_t<T>::checkGPU()
{
    assert(isEmpty() == gpuPanel.isEmpty());

    if (isEmpty())
        return 0;

    size_t valSize = sizeof(T) * nzvalSize();

    std::vector<T> tmpArr(nzvalSize());
    gpuErrchk(gpuMemcpy(tmpArr.data(), gpuPanel.val, valSize, gpuMemcpyDeviceToHost));

    int out = checkArr(tmpArr.data(), val, nzvalSize());

    return 0;
}
