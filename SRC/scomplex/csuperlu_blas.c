/*! \file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/


/*! @file
 * \brief Wrapper functions to call BLAS.
 *
 * <pre>
 * -- Distributed SuperLU routine (version 9.3.0) --
 * Lawrence Berkeley National Lab, Oak Ridge National Lab
 * December 6, 2020
 * Last update: September 23, 2026, v9.3.0
 * </pre>
 */

#include "superlu_cdefs.h"

#ifdef _CRAY
_fcd ftcs = _cptofcd("N", strlen("N"));
_fcd ftcs1 = _cptofcd("L", strlen("L"));
_fcd ftcs2 = _cptofcd("N", strlen("N"));
_fcd ftcs3 = _cptofcd("U", strlen("U"));
#endif

int superlu_cgemm(const char *transa, const char *transb,
                  int m, int n, int k, complex alpha, complex *a,
                  int lda, complex *b, int ldb, complex beta, complex *c, int ldc)
{
#ifdef _CRAY
    _fcd ftcs = _cptofcd(transa, strlen(transa));
    _fcd ftcs1 = _cptofcd(transb, strlen(transb));
    return CGEMM(ftcs, ftcs1, &m, &n, &k,
                 &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
#elif defined(USE_VENDOR_BLAS)
    cgemm_(transa, transb, &m, &n, &k,
           &alpha, a, &lda, b, &ldb, &beta, c, &ldc, 1, 1);
    return 0;
#else
    return cgemm_(transa, transb, &m, &n, &k,
                  &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
#endif
}

int superlu_ctrsm(const char *sideRL, const char *uplo,
                  const char *transa, const char *diag,
                  const int m, const int n,
                  const complex alpha, const complex *a,
                  const int lda, complex *b, const int ldb)

{
#if defined(USE_VENDOR_BLAS)
    ctrsm_(sideRL, uplo, transa, diag,
           &m, &n, &alpha, a, &lda, b, &ldb,
           1, 1, 1, 1);
    return 0;
#else
    return ctrsm_(sideRL, uplo, transa, diag,
                  &m, &n, &alpha, a, &lda, b, &ldb);
#endif
}

int superlu_cger(const int m, const int n, const complex alpha,
                 const complex *x, const int incx, const complex *y,
                 const int incy, complex *a, const int lda)
{
#ifdef _CRAY
    CGERU(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
#else
    cgeru_(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
#endif

    return 0;
}

int superlu_cscal(const int n, const complex alpha, complex *x, const int incx)
{
    cscal_(&n, &alpha, x, &incx);
    return 0;
}

int superlu_caxpy(const int n, const complex alpha,
    const complex *x, const int incx, complex *y, const int incy)
{
    caxpy_(&n, &alpha, x, &incx, y, &incy);
    return 0;
}

int superlu_cgemv(const char *trans, const int m,
                  const int n, const complex alpha, const complex *a,
                  const int lda, const complex *x, const int incx,
                  const complex beta, complex *y, const int incy)
{
#ifdef USE_VENDOR_BLAS
    cgemv_(trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy, 1);
#else
    cgemv_(trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
#endif

    return 0;
}

int superlu_ctrsv(char *uplo, char *trans, char *diag,
                  int n, complex *a, int lda, complex *x, int incx)
{
#ifdef _CRAY
    // _fcd ftcs = _cptofcd("N", strlen("N"));
    CTRSV(_cptofcd(uplo, strlen(uplo)), _cptofcd(trans, strlen(trans)), _cptofcd(diag, strlen(diag)),
         &n, a, &lda, x, &incx);
#elif defined (USE_VENDOR_BLAS)
    ctrsv_(uplo, trans, diag, &n, a, &lda, x, &incx, 1, 1, 1);
#else
    ctrsv_(uplo, trans, diag, &n, a, &lda, x, &incx);
#endif

    return 0;
}

