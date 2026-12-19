/*! @file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/



/*
 * -- Distributed SuperLU routine (version 9.3.0) --
 * Lawrence Berkeley National Lab
 * November 5, 2023
 * Last update: September 23, 2026, v9.3.0
 */
#include "superlu_cdefs.h"
#ifdef _OPENMP
#include <omp.h>
static int vbatch_prep_threads(void)
{
    static int nt = -1;
    if (nt < 0) { const char *e = getenv("SLU_BATCH_THREADS"); nt = e ? atoi(e) : omp_get_num_procs(); if (nt < 1) nt = 1; }
    return nt;
}
#endif

/*! \brief Equilibrate the systems using the LAPACK-style algorithm
 *
 * @param[in]      options solver options
 * @param[in]      batchCount number of matrices in the batch
 * @param[in]      m pointer to the row dimensions of the matrices in the batch
 * @param[in]      n pointer to the column dimensions of the matrices in the batch
 * @param[in, out] SparseMatrix_handles pointers to the matrices in the batch, each pointing to the actual stoage in CSC format
 *     On entry, the original matrices
 *     On exit, each matrix may be overwritten by diag(R)*A*diag(C)
 * @param[out]     ReqPtr pointers to row scaling vectors (allocated internally)
 * @param[out]     CeqPtr pointers to column scaling vectors (allocated internally)
 * @param[in, out] DiagScale arrays indicating how each system is equilibrated: {ROW, COL, BOTH}
 * @param[in, out] info pointer to the equilibration success indicator of each system
 *
 * Return value:
 *     0,  success
 *     k, indicates that the k-th matrix is the first one in the batch encountering error, can check info[k]
 * </pre>
 */
int
cequil_vbatch(
    superlu_dist_options_t *options, /* options for algorithm choices and algorithm parameters */
    int batchCount, /* number of matrices in the batch */
    int *m, /* array of matrix row dimension, of size 'batchCount' */
    int *n, /* array of matrix column dimension, of size 'batchCount' */
    handle_t  *SparseMatrix_handles, /* array of sparse matrix handles, of size 'batchCount',
				      * each pointing to the actual storage
				      */
    float **ReqPtr, /* array of pointers to diagonal row scaling vectors, of size 'batchCount',
			size of the kth one is m[k]   */
    float **CeqPtr, /* array of pointers to diagonal column scaling vectors, of size 'batchCount',
			size of the kth one is n[k]    */
    DiagScale_t *DiagScale, /* How equilibration is done for each matrix. */
    //    DeviceContext context /* device context including queues, events, dependencies */
	int *info /* Equilibration success indicator of each system, of size 'batchCount'
			= 0: successful exit
			> 0: indicates the first matrix in the batch has zero row or column
				if i <= m: the i-th row of A is exactly zero
				if i > m: the (i-m)-th column of A is exactly zero
			< 0: the ith place has an illegal argument */
		  )
{
    int i, j, irow, icol, rinfo = 0;
    fact_t Fact = options->Fact;
    int factored = (Fact == FACTORED);
    int Equil = (!factored && options->Equil == YES);
    int notran = (options->Trans == NOTRANS);

#if (DEBUGlevel >= 1)
    CHECK_MALLOC(0, "Enter cequil_batch()");
#endif
    /* Decipher the input matrices */
    SuperMatrix **A = SUPERLU_MALLOC(batchCount * sizeof(SuperMatrix *));
    for (i = 0; i < batchCount; ++i) {
	A[i] = (SuperMatrix *) SparseMatrix_handles[i];
	info[i] = 0;
    }

    /* Loop through each matrix in the batch; the matrices are independent */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(vbatch_prep_threads()) private(i, j, irow, icol)
#endif
    for (int k = 0; k < batchCount; ++k) {

	NCformat *Astore = (NCformat *) A[k]->Store;
	complex *a = (complex *) Astore->nzval;
	int_t *colptr = Astore->colptr;
	int_t *rowind = Astore->rowind;

	/* Assuming each matrix is in CSC format
	 * Otherwise, convert to CSC first -- use the code in dvpivot_batch.c
	 * ...
	 */

	/* The following arrays are replicated on all processes. */
	float *R = ReqPtr[k];
	float *C = CeqPtr[k];

	/* Allocate stoage if not factored & ask for equilibration */
	if (Equil && Fact != SamePattern_SameRowPerm) {
	    /* Allocate storage if not done so before. */
	    //switch (ScalePermstruct->DiagScale)
	    switch ( DiagScale[k] ) {
		case NOEQUIL:
		    if (!(R = (float *)floatMalloc_dist(m[k]))) ABORT("Malloc fails for R[].");
		    if (!(C = (float *)floatMalloc_dist(n[k]))) ABORT("Malloc fails for C[].");
		    ReqPtr[k] = R;
		    CeqPtr[k] = C;
		    break;
		case ROW: /* R[] was already allocated before */
		    if (!(C = (float *)floatMalloc_dist(n[k]))) ABORT("Malloc fails for C[].");
		    CeqPtr[k] = C;
		    break;
		case COL: /* C[] was already allocated before */
		    if (!(R = (float *)floatMalloc_dist(m[k]))) ABORT("Malloc fails for R[].");
		    ReqPtr[k] = R;
		    break;
		default:
		    break;
		}
	}

	/* ------------------------------------------------------------
	   Diagonal scaling to equilibrate the matrix.
	   ------------------------------------------------------------ */
	if ( Equil ) {
	    if (Fact == SamePattern_SameRowPerm) {
		/* Reuse R and C. */
		switch ( DiagScale[k] ) {
		    case NOEQUIL: break;
		    case ROW:
			for (j = 0; j < n[k]; ++j) {
			    for (i = colptr[j]; i < colptr[j + 1]; ++i) {
				irow = rowind[i];
	                        cs_mult(&a[i], &a[i], R[irow]);
			    }
			}
			break;
		    case COL:
			for (j = 0; j < n[k]; ++j) {
			    float cj = C[j];
			    for (i = colptr[j]; i < colptr[j+1]; ++i) {
	                        cs_mult(&a[i], &a[i], cj);
			    }
			}
			break;
		    case BOTH:
			for (j = 0; j < n[k]; ++j) {
			    float cj = C[j];
			    for (i = colptr[j]; i < colptr[j + 1]; ++i) {
				irow = rowind[i];
                                cs_mult(&a[i], &a[i], R[irow]);
			        cs_mult(&a[i], &a[i], cj);
			    }
			}
			break;
		} /* end switch DiagScale[k] ... */

	    } else { /* Compute R[] & C[] from scratch */

		int iinfo;
		char equed[1];
		float amax, anorm, colcnd, rowcnd;

		/* Compute the row and column scalings. */

		cgsequ_dist(A[k], R, C, &rowcnd, &colcnd, &amax, &iinfo);
		info[k] = iinfo;

		if (iinfo > 0) {
		    if (iinfo <= m[k]) {
#if (PRNTlevel >= 1)
			fprintf(stderr, "Matrix %d: the %d-th row of A is exactly zero\n", k, (int)iinfo);
#endif
		    } else {
#if (PRNTlevel >= 1)
			fprintf(stderr, "Matrix %d: the %d-th column of A is exactly zero\n", k, (int)iinfo - n[k]);
#endif
		    }
		}

		if (iinfo != 0) {
#ifdef _OPENMP
#pragma omp critical
#endif
		    if (rinfo == 0) rinfo = k+1;
		}

		/* Now iinfo == 0 */

		/* Equilibrate matrix A if it is badly-scaled.
		   A <-- diag(R)*A*diag(C)                     */
		claqgs_dist(A[k], R, C, rowcnd, colcnd, amax, equed);

		if (strncmp(equed, "R", 1) == 0) {
		    DiagScale[k] = ROW;
		} else if (strncmp(equed, "C", 1) == 0) {
		    DiagScale[k] = COL;
		} else if (strncmp(equed, "B", 1) == 0)	{
		    DiagScale[k] = BOTH;
		} else {
		    DiagScale[k] = NOEQUIL;
		}
#if (PRNTlevel >= 1)
		printf(".. equilibrated? *equed = %c, DiagScale[k] %d\n", *equed, DiagScale[k]);
		fflush(stdout);
#endif
	    } /* end if-else Fact ... */

	} /* end if Equil ... LAPACK style, not involving MC64 */

    } /* end for k ... batchCount */

#if (DEBUGlevel >= 1)
    CHECK_MALLOC(0, "Exit cequil_batch()");
#endif
    return rinfo;
} /* end cequil_batch */
