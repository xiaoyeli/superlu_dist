/*! \file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/


/*! @file
 * \brief Sparse BLAS 2, using some dense BLAS 2 operations
 *
 * <pre>
 * -- Distributed SuperLU routine (version 9.0) --
 * Lawrence Berkeley National Lab, Univ. of California Berkeley.
 * September 1, 1999
 * </pre>
 */

/*
 * File name:		csp_blas2_dist.c
 * Purpose:		Sparse BLAS 2, using some dense BLAS 2 operations.
 */

#include "superlu_cdefs.h"


/*
 * Function prototypes
 */
#ifndef USE_VENDOR_BLAS
extern void cusolve(int, int, complex*, complex*);
extern void clsolve(int, int, complex*, complex*);
extern void cmatvec(int, int, int, complex*, complex*, complex*);
#endif

/*! \brief
 *
 * <pre>
 *   Purpose
 *   =======
 *
 *   sp_ctrsv_dist() solves one of the systems of equations
 *       A*x = b,   or   A'*x = b,
 *   where b and x are n element vectors and A is a sparse unit , or
 *   non-unit, upper or lower triangular matrix.
 *   No test for singularity or near-singularity is included in this
 *   routine. Such tests must be performed before calling this routine.
 *
 *   Parameters
 *   ==========
 *
 *   uplo   - (input) char*
 *            On entry, uplo specifies whether the matrix is an upper or
 *             lower triangular matrix as follows:
 *                uplo = 'U' or 'u'   A is an upper triangular matrix.
 *                uplo = 'L' or 'l'   A is a lower triangular matrix.
 *
 *   trans  - (input) char*
 *             On entry, trans specifies the equations to be solved as
 *             follows:
 *                trans = 'N' or 'n'   A*x = b.
 *                trans = 'T' or 't'   A'*x = b.
 *                trans = 'C' or 'c'   A'*x = b.
 *
 *   diag   - (input) char*
 *             On entry, diag specifies whether or not A is unit
 *             triangular as follows:
 *                diag = 'U' or 'u'   A is assumed to be unit triangular.
 *                diag = 'N' or 'n'   A is not assumed to be unit
 *                                    triangular.
 *
 *   L       - (input) SuperMatrix*
 *	       The factor L from the factorization Pr*A*Pc=L*U. Use
 *             compressed row subscripts storage for supernodes, i.e.,
 *             L has types: Stype = SLU_SC, Dtype = SLU_C, Mtype = SLU_TRLU.
 *
 *   U       - (input) SuperMatrix*
 *	        The factor U from the factorization Pr*A*Pc=L*U.
 *	        U has types: Stype = SLU_NC, Dtype = SLU_C, Mtype = SLU_TRU.
 *
 *   x       - (input/output) complex*
 *             Before entry, the incremented array X must contain the n
 *             element right-hand side vector b. On exit, X is overwritten
 *             with the solution vector x.
 *
 *   info    - (output) int*
 *             If *info = -i, the i-th argument had an illegal value.
 * </pre>
 */
int
sp_ctrsv_dist(char *uplo, char *trans, char *diag, SuperMatrix *L,
	      SuperMatrix *U, complex *x, int *info)
{

#ifdef _CRAY
    _fcd ftcs1, ftcs2, ftcs3;
#endif
    SCformat *Lstore;
    NCformat *Ustore;
    complex   *Lval, *Uval;
    int incx = 1, incy = 1;
    complex alpha = {1.0, 0.0}, beta = {1.0, 0.0};
    complex comp_zero = {0.0, 0.0}, comp_temp;
    int nrow;
    int fsupc, nsupr, nsupc, luptr, istart, irow;
    int i, k, iptr, jcol;
    complex *work;
    flops_t solve_ops;

    /* Test the input parameters */
    *info = 0;
    if ( strncmp(uplo,"L",1) != 0 && strncmp(uplo, "U",1) !=0 ) *info = -1;
    else if ( strncmp(trans, "N",1) !=0 && strncmp(trans, "T", 1) !=0 )
	*info = -2;
    else if ( strncmp(diag, "U", 1) !=0 && strncmp(diag, "N", 1) != 0 )
	*info = -3;
    else if ( L->nrow != L->ncol || L->nrow < 0 ) *info = -4;
    else if ( U->nrow != U->ncol || U->nrow < 0 ) *info = -5;
    if ( *info ) {
	i = -(*info);
	xerr_dist("sp_ctrsv_dist", &i);
	return 0;
    }

    Lstore = (SCformat *) L->Store;
    Lval = (complex *) Lstore->nzval;
    Ustore = (NCformat *) U->Store;
    Uval = (complex *) Ustore->nzval;
    solve_ops = 0;

    if ( !(work = complexCalloc_dist(L->nrow)) )
	ABORT("Malloc fails for work in sp_dtrsv_dist().");

    if ( strncmp(trans, "N", 1)==0 ) {	/* Form x := inv(A)*x. */

	if ( strncmp(uplo, "L", 1)==0 ) {
	    /* Form x := inv(L)*x */
    	    if ( L->nrow == 0 ) return 0; /* Quick return */

	    for (k = 0; k <= Lstore->nsuper; k++) {
		fsupc = SuperLU_L_FST_SUPC(k);
		istart = SuperLU_L_SUB_START(fsupc);
		nsupr = SuperLU_L_SUB_START(fsupc+1) - istart;
		nsupc = SuperLU_L_FST_SUPC(k+1) - fsupc;
		luptr = SuperLU_L_NZ_START(fsupc);
		nrow = nsupr - nsupc;

	        solve_ops += 4 * nsupc * (nsupc - 1);
	        solve_ops += 8 * nrow * nsupc;

		if ( nsupc == 1 ) {
		    for (iptr=istart+1; iptr < SuperLU_L_SUB_START(fsupc+1); ++iptr) {
			irow = SuperLU_L_SUB(iptr);
			++luptr;
			cc_mult(&comp_temp, &x[fsupc], &Lval[luptr]);
			c_sub(&x[irow], &x[irow], &comp_temp);
		    }
		} else {
#ifdef USE_VENDOR_BLAS
#ifdef _CRAY
		    ftcs1 = _cptofcd("L", strlen("L"));
		    ftcs2 = _cptofcd("N", strlen("N"));
		    ftcs3 = _cptofcd("U", strlen("U"));
		    CTRSV(ftcs1, ftcs2, ftcs3, &nsupc, &Lval[luptr], &nsupr,
		       	&x[fsupc], &incx);

		    CGEMV(ftcs2, &nrow, &nsupc, &alpha, &Lval[luptr+nsupc],
		       	&nsupr, &x[fsupc], &incx, &beta, &work[0], &incy);
#else
		    ctrsv_("L", "N", "U", &nsupc, &Lval[luptr], &nsupr,
		       	&x[fsupc], &incx, 1, 1, 1);

		    cgemv_("N", &nrow, &nsupc, &alpha, &Lval[luptr+nsupc],
		       	&nsupr, &x[fsupc], &incx, &beta, &work[0], &incy, 1);
#endif /* _CRAY */
#else
		    clsolve (nsupr, nsupc, &Lval[luptr], &x[fsupc]);

		    cmatvec (nsupr, nsupr-nsupc, nsupc, &Lval[luptr+nsupc],
			&x[fsupc], &work[0] );
#endif

		    iptr = istart + nsupc;
		    for (i = 0; i < nrow; ++i, ++iptr) {
			irow = SuperLU_L_SUB(iptr);
			c_sub(&x[irow], &x[irow], &work[i]); /* Scatter */
			work[i] = comp_zero;
		    }
	 	}
	    } /* for k ... */

	} else {
	    /* Form x := inv(U)*x */

	    if ( U->nrow == 0 ) return 0; /* Quick return */

	    for (k = Lstore->nsuper; k >= 0; k--) {
	    	fsupc = SuperLU_L_FST_SUPC(k);
	    	nsupr = SuperLU_L_SUB_START(fsupc+1) - SuperLU_L_SUB_START(fsupc);
	    	nsupc = SuperLU_L_FST_SUPC(k+1) - fsupc;
	    	luptr = SuperLU_L_NZ_START(fsupc);

    	        solve_ops += 4 * nsupc * (nsupc + 1);

		if ( nsupc == 1 ) {
		    slud_c_div(&x[fsupc], &x[fsupc], &Lval[luptr]);
		    for (i = SuperLU_U_NZ_START(fsupc); i < SuperLU_U_NZ_START(fsupc+1); ++i) {
			irow = SuperLU_U_SUB(i);
			cc_mult(&comp_temp, &x[fsupc], &Uval[i]);
			c_sub(&x[irow], &x[irow], &comp_temp);
		    }
		} else {
#ifdef USE_VENDOR_BLAS
#ifdef _CRAY
		    ftcs1 = _cptofcd("U", strlen("U"));
		    ftcs2 = _cptofcd("N", strlen("N"));
		    CTRSV(ftcs1, ftcs2, ftcs2, &nsupc, &Lval[luptr], &nsupr,
		       &x[fsupc], &incx);
#else
		    ctrsv_("U", "N", "N", &nsupc, &Lval[luptr], &nsupr,
		       &x[fsupc], &incx, 1, 1, 1);
#endif
#else
		    cusolve ( nsupr, nsupc, &Lval[luptr], &x[fsupc] );
#endif

		    for (jcol = fsupc; jcol < SuperLU_L_FST_SUPC(k+1); jcol++) {
		        solve_ops += 8*(SuperLU_U_NZ_START(jcol+1) - SuperLU_U_NZ_START(jcol));
		    	for (i = SuperLU_U_NZ_START(jcol); i < SuperLU_U_NZ_START(jcol+1);
				i++) {
			    irow = SuperLU_U_SUB(i);
			    cc_mult(&comp_temp, &x[jcol], &Uval[i]);
			    c_sub(&x[irow], &x[irow], &comp_temp);
		    	}
                    }
		}
	    } /* for k ... */

	}
    } else { /* Form x := inv(A')*x */

	if ( strncmp(uplo, "L", 1)==0 ) {
	    /* Form x := inv(L')*x */
    	    if ( L->nrow == 0 ) return 0; /* Quick return */

	    for (k = Lstore->nsuper; k >= 0; --k) {
	    	fsupc = SuperLU_L_FST_SUPC(k);
	    	istart = SuperLU_L_SUB_START(fsupc);
	    	nsupr = SuperLU_L_SUB_START(fsupc+1) - istart;
	    	nsupc = SuperLU_L_FST_SUPC(k+1) - fsupc;
	    	luptr = SuperLU_L_NZ_START(fsupc);

		solve_ops += 8 * (nsupr - nsupc) * nsupc;

		for (jcol = fsupc; jcol < SuperLU_L_FST_SUPC(k+1); jcol++) {
		    iptr = istart + nsupc;
		    for (i = SuperLU_L_NZ_START(jcol) + nsupc;
				i < SuperLU_L_NZ_START(jcol+1); i++) {
			irow = SuperLU_L_SUB(iptr);
			cc_mult(&comp_temp, &x[irow], &Lval[i]);
		    	c_sub(&x[jcol], &x[jcol], &comp_temp);
			iptr++;
		    }
		}

		if ( nsupc > 1 ) {
		    solve_ops += 4 * nsupc * (nsupc - 1);

#ifdef USE_VENDOR_BLAS
#ifdef _CRAY
                    ftcs1 = _cptofcd("L", strlen("L"));
                    ftcs2 = _cptofcd("T", strlen("T"));
                    ftcs3 = _cptofcd("U", strlen("U"));
		    CTRSV(ftcs1, ftcs2, ftcs3, &nsupc, &Lval[luptr], &nsupr,
			&x[fsupc], &incx);
#else
		    ctrsv_("L", "T", "U", &nsupc, &Lval[luptr], &nsupr,
			&x[fsupc], &incx, 1, 1, 1);
#endif
#else
		    ctrsv_("L", "T", "U", &nsupc, &Lval[luptr], &nsupr,
			&x[fsupc], &incx);
#endif
		}
	    }
	} else {
	    /* Form x := inv(U')*x */
	    if ( U->nrow == 0 ) return 0; /* Quick return */

	    for (k = 0; k <= Lstore->nsuper; k++) {
	    	fsupc = SuperLU_L_FST_SUPC(k);
	    	nsupr = SuperLU_L_SUB_START(fsupc+1) - SuperLU_L_SUB_START(fsupc);
	    	nsupc = SuperLU_L_FST_SUPC(k+1) - fsupc;
	    	luptr = SuperLU_L_NZ_START(fsupc);

		for (jcol = fsupc; jcol < SuperLU_L_FST_SUPC(k+1); jcol++) {
		    solve_ops += 8*(SuperLU_U_NZ_START(jcol+1) - SuperLU_U_NZ_START(jcol));
		    for (i = SuperLU_U_NZ_START(jcol); i < SuperLU_U_NZ_START(jcol+1); i++) {
			irow = SuperLU_U_SUB(i);
			cc_mult(&comp_temp, &x[irow], &Uval[i]);
		    	c_sub(&x[jcol], &x[jcol], &comp_temp);
		    }
		}

		solve_ops += 4 * nsupc * (nsupc + 1);
		if ( nsupc == 1 ) {
		    slud_c_div(&x[fsupc], &x[fsupc], &Lval[luptr]);
		} else {
#ifdef USE_VENDOR_BLAS
#ifdef _CRAY
                    ftcs1 = _cptofcd("U", strlen("U"));
                    ftcs2 = _cptofcd("T", strlen("T"));
                    ftcs3 = _cptofcd("N", strlen("N"));
		    CTRSV( ftcs1, ftcs2, ftcs3, &nsupc, &Lval[luptr], &nsupr,
			    &x[fsupc], &incx);
#else
		    ctrsv_("U", "T", "N", &nsupc, &Lval[luptr], &nsupr,
			    &x[fsupc], &incx, 1, 1, 1);
#endif
#else
		    ctrsv_("U", "T", "N", &nsupc, &Lval[luptr], &nsupr,
			    &x[fsupc], &incx);
#endif
		}
	    } /* for k ... */
	}
    }

    /*SuperLUStat.ops[SOLVE] += solve_ops;*/
    SUPERLU_FREE(work);
    return 0;
} /* sp_ctrsv_dist */


/*! \brief SpGEMV
<pre>
  Purpose
    =======

    sp_cgemv_dist()  performs one of the matrix-vector operations
       y := alpha*A*x + beta*y,   or   y := alpha*A'*x + beta*y,
    where alpha and beta are scalars, x and y are vectors and A is a
    sparse A->nrow by A->ncol matrix.

    Parameters
    ==========

    TRANS  - (input) char*
             On entry, TRANS specifies the operation to be performed as
             follows:
                TRANS = 'N' or 'n'   y := alpha*A*x + beta*y.
                TRANS = 'T' or 't'   y := alpha*A'*x + beta*y.
                TRANS = 'C' or 'c'   y := alpha*A'*x + beta*y.

    ALPHA  - (input) double
             On entry, ALPHA specifies the scalar alpha.

    A      - (input) SuperMatrix*
             Matrix A with a sparse format, of dimension (A->nrow, A->ncol).
             Currently, the type of A can be:
                 Stype = SLU_NC or SLU_NCP; Dtype = SLU_C; Mtype = SLU_GE.
             In the future, more general A can be handled.

    X      - (input) complex*, array of DIMENSION at least
             ( 1 + ( n - 1 )*abs( INCX ) ) when TRANS = 'N' or 'n'
             and at least
             ( 1 + ( m - 1 )*abs( INCX ) ) otherwise.
             Before entry, the incremented array X must contain the
             vector x.

    INCX   - (input) int
             On entry, INCX specifies the increment for the elements of
             X. INCX must not be zero.

    BETA   - (input) complex
             On entry, BETA specifies the scalar beta. When BETA is
             supplied as zero then Y need not be set on input.

    Y      - (output) complex*,  array of DIMENSION at least
             ( 1 + ( m - 1 )*abs( INCY ) ) when TRANS = 'N' or 'n'
             and at least
             ( 1 + ( n - 1 )*abs( INCY ) ) otherwise.
             Before entry with BETA non-zero, the incremented array Y
             must contain the vector y. On exit, Y is overwritten by the
             updated vector y.

    INCY   - (input) int
             On entry, INCY specifies the increment for the elements of
             Y. INCY must not be zero.

    ==== Sparse Level 2 Blas routine.
</pre>
*/
int
sp_cgemv_dist(char *trans, complex alpha, SuperMatrix *A, complex *x,
	      int incx, complex beta, complex *y, int incy)
{

    /* Local variables */
    NCformat *Astore;
    complex   *Aval;
    int info;
    complex temp, temp1;
    int lenx, leny, j, irow;
    int_t i;
    int iy, jx, jy, kx, ky;
    int notran;
    complex zero = {0.0, 0.0};
    complex one = {1.0, 0.0};

    notran = (strncmp(trans, "N", 1)==0);
    Astore = (NCformat *) A->Store;
    Aval = (complex *) Astore->nzval;

    /* Test the input parameters */
    info = 0;
    if ( !notran && strncmp(trans, "T", 1) !=0 && strncmp(trans, "C", 1) != 0)
	info = 1;
    else if ( A->nrow < 0 || A->ncol < 0 ) info = 3;
    else if (incx == 0) info = 5;
    else if (incy == 0)	info = 8;
    if (info != 0) {
	xerr_dist("sp_cgemv_dist ", &info);
	return 0;
    }

    /* Quick return if possible. */
    if (A->nrow == 0 || A->ncol == 0 ||
	(c_eq(&alpha, &zero) && c_eq(&beta, &one)) )
	return 0;

    /* Set  LENX  and  LENY, the lengths of the vectors x and y, and set
       up the start points in  X  and  Y. */
    if ( strncmp(trans, "N", 1)==0 ) {
	lenx = A->ncol;
	leny = A->nrow;
    } else {
	lenx = A->nrow;
	leny = A->ncol;
    }
    if (incx > 0) kx = 0;
    else kx =  - (lenx - 1) * incx;
    if (incy > 0) ky = 0;
    else ky =  - (leny - 1) * incy;

    /* Start the operations. In this version the elements of A are
       accessed sequentially with one pass through A. */
    /* First form  y := beta*y. */
    if ( !c_eq(&beta, &one) ) {
	if (incy == 1) {
	    if ( c_eq(&beta, &zero) )
		for (i = 0; i < leny; ++i) y[i] = zero;
	    else
		for (i = 0; i < leny; ++i) cc_mult(&y[i], &beta, &y[i]);
	} else {
	    iy = ky;
	    if ( c_eq(&beta, &zero) )
		for (i = 0; i < leny; ++i) {
		    y[iy] = zero;
		    iy += incy;
		}
	    else
		for (i = 0; i < leny; ++i) {
		    cc_mult(&y[iy], &beta, &y[iy]);
		    iy += incy;
		}
	}
    }

    if ( c_eq(&alpha, &zero) ) return 0;

    if ( notran ) {
	/* Form  y := alpha*A*x + y. */
	jx = kx;
	if (incy == 1) {
	    for (j = 0; j < A->ncol; ++j) {
		if ( !c_eq(&x[jx], &zero) ) {
		    cc_mult(&temp, &alpha, &x[jx]);
		    for (i = Astore->colptr[j]; i < Astore->colptr[j+1]; ++i) {
			irow = Astore->rowind[i];
			cc_mult(&temp1, &temp,  &Aval[i]);
			c_add(&y[irow], &y[irow], &temp1);
		    }
		}
		jx += incx;
	    }
	} else {
	    ABORT("Not implemented.");
	}
    } else {
	/* Form  y := alpha*A'*x + y. */
	jy = ky;
	if (incx == 1) {
	    for (j = 0; j < A->ncol; ++j) {
		temp = zero;
		for (i = Astore->colptr[j]; i < Astore->colptr[j+1]; ++i) {
		    irow = Astore->rowind[i];
		    cc_mult(&temp1, &Aval[i], &x[irow]);
		    c_add(&temp, &temp, &temp1);
		}
		cc_mult(&temp1, &alpha, &temp);
		c_add(&y[jy], &y[jy], &temp1);
		jy += incy;
	    }
	} else {
	    ABORT("Not implemented.");
	}
    }
    return 0;
} /* sp_cgemv_dist */
