/*! \file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/



/*! @file
 * \brief Solves a system of linear equations A*X=B using 3D process grid.
 *
 * <pre>
 * -- Distributed SuperLU routine (version 9.3.0) --
 * Lawrence Berkeley National Lab, Georgia Institute of Technology,
 * Oak Ridge National Lab
 * Last update: November 8, 2021,   v7.2.0
 *              September 23, 2026, v9.3.0
 * </pre>
 */

/*
 Solve-only setup
  turn off: equil, rowperm, colperm,
  options->ilu_level = 0;
   1. DOFACT -> distribution
   2. FACTORED -> solve
*/

#include "superlu_sdefs.h"
//#include "TRF3dV100/superlu_summit.h"
#include "superlu_upacked.h"

/* Device-resident batch factorization for pattern-reuse steps.  On by
   default for batchCount > 0; SLU_BATCH_DEVRES=0 restores the single-shot
   path (host redistribution + full L/U round trip every call). */
static int sbatch_devres_enabled(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("SLU_BATCH_DEVRES"); on = e ? (atoi(e) != 0) : 1; }
    return on;
}

/* Map every nonzero of the (permuted) A to its slot in the flat L or U value
   arrays, by one host redistribution with marker values: entry p is scattered
   as the value p+1, and the slots are read back.  Call it after the DOFACT
   distribution; it leaves A's values untouched and the host U in the
   row-block layout (allocated by psconvert_flatten_skyline2UROWDATA). */
static int64_t *sbatch_build_slot_map(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
                                      sScalePermstruct_t *ScalePermstruct, sLUstruct_t *LUstruct,
                                      gridinfo3d_t *grid3d, SuperLUStat_t *stat)
{
    NRformat_loc *Astore = (NRformat_loc *) A->Store;
    int_t nnz = Astore->nnz_loc;
    float *a = (float *) Astore->nzval;
    float *save = floatMalloc_dist(nnz);
    int64_t *map = (int64_t *) SUPERLU_MALLOC(nnz * sizeof(int64_t));
    if ( !save || !map ) ABORT("Malloc fails for the batch slot map");
    memcpy(save, a, nnz * sizeof(float));
    for (int_t p = 0; p < nnz; ++p) a[p] = (float) (p + 1);

    superlu_dist_options_t opt = *options;
    opt.Fact = SamePattern_SameRowPerm;
    psdistribute3d(&opt, n, A, ScalePermstruct, NULL, LUstruct, grid3d);
    psconvert_flatten_skyline2UROWDATA(&opt, &(grid3d->grid2d), LUstruct, stat, n);

    sLocalLU_t *Llu = LUstruct->Llu;
    int64_t Lcnt = Llu->Lnzval_bc_cnt, Ucnt = Llu->Unzval_br_new_cnt, nmiss = 0;
    for (int_t p = 0; p < nnz; ++p) map[p] = -1;
    for (int64_t i = 0; i < Lcnt; ++i) {
        int64_t m = (int64_t) (Llu->Lnzval_bc_dat[i] + 0.5);
        if (m > 0 && m <= nnz) map[m - 1] = i;
    }
    for (int64_t j = 0; j < Ucnt; ++j) {
        int64_t m = (int64_t) (Llu->Unzval_br_new_dat[j] + 0.5);
        if (m > 0 && m <= nnz) map[m - 1] = Lcnt + j;
    }
    for (int_t p = 0; p < nnz; ++p) if (map[p] < 0) ++nmiss;
    memcpy(a, save, nnz * sizeof(float));
    SUPERLU_FREE(save);
    printf("[devres] slot map: nnz(A) %lld -> L slots %lld, U slots %lld, unmapped %lld\n",
           (long long) nnz, (long long) Lcnt, (long long) Ucnt, (long long) nmiss);
    return map;
}

#if defined(GPU_ACC) && defined(HAVE_MAGMA)
/* Map every entry of the solve's column-wise U values (Unzval_bc_dat, which
   psconvertU rebuilds from the skyline U and uploads) to its source in the
   row-wise U the batch factorization works on (Unzval_br_new_dat).  One
   marker pass: the row-wise values are replaced by their index+1, converted
   to skyline, run through psconvertU, and read back from the device.  The
   caller runs the real psconvertU afterwards.  Returns the map and its length. */
static int64_t *sbatch_build_umap(superlu_dist_options_t *options, int_t n, sLUstruct_t *LUstruct,
                                  gridinfo_t *grid, SuperLUStat_t *stat, int64_t *ucnt_out)
{
    sLocalLU_t *Llu = LUstruct->Llu;
    int64_t bcnt = Llu->Unzval_br_new_cnt;
    float *save = floatMalloc_dist(bcnt);
    if ( !save ) ABORT("Malloc fails for the U map pass");
    memcpy(save, Llu->Unzval_br_new_dat, bcnt * sizeof(float));
    for (int64_t j = 0; j < bcnt; ++j) Llu->Unzval_br_new_dat[j] = (float) (j + 1);
    psconvertUROWDATA2skyline(options, grid, LUstruct, stat, n);
    psconvertU(options, grid, LUstruct, stat, n);       /* markers now in d_Unzval_bc_dat */

    int64_t ucnt = Llu->Unzval_bc_cnt, nmiss = 0;
    float *mk = floatMalloc_dist(ucnt);
    int64_t *umap = (int64_t *) SUPERLU_MALLOC(ucnt * sizeof(int64_t));
    if ( !mk || !umap ) ABORT("Malloc fails for the U map");
    checkGPU(gpuMemcpy(mk, Llu->d_Unzval_bc_dat, ucnt * sizeof(float), gpuMemcpyDeviceToHost));
    for (int64_t j = 0; j < ucnt; ++j) {
        int64_t m = (int64_t) (mk[j] + 0.5);
        umap[j] = (m > 0 && m <= bcnt) ? m - 1 : -1;
        if (umap[j] < 0 && mk[j] != 0.0) ++nmiss;
    }
    SUPERLU_FREE(mk);

    /* psconvertU re-created the row-wise host arrays; restore the true values
       into whichever array Llu points to now, and rebuild the skyline. */
    if ( Llu->Unzval_br_new_cnt != bcnt ) ABORT("U row-wise layout changed in the map pass");
    memcpy(Llu->Unzval_br_new_dat, save, bcnt * sizeof(float));
    SUPERLU_FREE(save);
    psconvertUROWDATA2skyline(options, grid, LUstruct, stat, n);
    printf("[devres] U map: %lld column-wise entries from %lld row-wise, unexpected %lld\n",
           (long long) ucnt, (long long) bcnt, (long long) nmiss);
    *ucnt_out = ucnt;
    return umap;
}

/* Fast GPU-resident solve for the batched interface: with one process and
   per-level launches, the solve needs no host work at all, and the chain
   stacked b -> copy -> scale -> permute into the solver's layout -> solve ->
   permute back -> unscale -> copy -> unstacked x collapses into one gather
   before the solve kernels and one after.  The two maps are found by a
   marker pass through the regular routines, so whatever permutation they
   apply is reproduced exactly.  Done once per pattern, after the first
   solve; only for an unequilibrated stacked system (the batched interface
   scales per system). */
static void sbatch_build_fast_solve_maps(superlu_dist_options_t *options, int_t n, int_t m_loc, int_t fst_row,
                                         int nrhs, sLUstruct_t *LUstruct, sScalePermstruct_t *ScalePermstruct,
                                         sSOLVEstruct_t *SOLVEstruct, gridinfo_t *grid, float *X, int_t ldx)
{
    sLocalLU_t *Llu = LUstruct->Llu;
    Glu_persist_t *Glu_persist = LUstruct->Glu_persist;
    int_t nsupers = Glu_persist->supno[n - 1] + 1;
    int_t nlb = CEILING(nsupers, grid->nprow);
    int_t xlen = Llu->ldalsum * nrhs + nlb * XK_H;
    int_t mr = m_loc * nrhs;
    /* The maps are found with integer markers held in the value type, exact
       only up to 2^24 in single precision: a larger stacked system keeps the
       regular solve path. */
    if ( (int64_t) xlen > ((int64_t) 1 << 24) || (int64_t) mr > ((int64_t) 1 << 24) ) {
	printf("[fast solve] off: %lld solver positions / %lld rhs entries exceed the exact range of single precision markers\n",
	       (long long) xlen, (long long) mr);
	SOLVEstruct->fast_xlen = -1;
	return;
    }
    float *hb = floatMalloc_dist(mr), *hx = floatMalloc_dist(xlen), *dB = NULL;
    if ( !hb || !hx ) ABORT("Malloc fails for the fast-solve maps");
    checkGPU(gpuMalloc((void**)&dB, mr * sizeof(float)));
    if ( SOLVEstruct->fast_in ) SUPERLU_FREE(SOLVEstruct->fast_in);
    if ( SOLVEstruct->fast_out ) SUPERLU_FREE(SOLVEstruct->fast_out);
    SOLVEstruct->fast_in = intMalloc_dist(xlen);
    SOLVEstruct->fast_out = intMalloc_dist(mr);
    SOLVEstruct->fast_xlen = 0;

    /* in: stacked entry q = row + rhs*m -> solver position */
    for (int_t q = 0; q < mr; ++q) hb[q] = (float) (q + 1);
    checkGPU(gpuMemcpy(dB, hb, mr * sizeof(float), gpuMemcpyHostToDevice));
    sscale_and_copy_rhs_wrap(dB, m_loc, X, ldx, m_loc, nrhs, fst_row, 1, 0, 0, ScalePermstruct);
    checkGPU(gpuMemset(SOLVEstruct->d_x, 0, xlen * sizeof(float)));
    psReDistribute_B_to_X_gpu_wrap(X, m_loc, n, nrhs, ldx, fst_row, SOLVEstruct->d_x, ScalePermstruct, SOLVEstruct,
                                   Glu_persist, grid, Llu->d_grid, Llu->d_ilsum, Llu->d_xsup, Llu->d_supno);
    checkGPU(gpuMemcpy(hx, SOLVEstruct->d_x, xlen * sizeof(float), gpuMemcpyDeviceToHost));
    /* decode only the value slots of the x blocks: each block lk starts with
       XK_H header words (the block number, which looks like a marker) and
       the arrays may hold padding beyond the last block */
    int_t *ilsum = Llu->ilsum, *xsup = Glu_persist->xsup;
    int_t nin = 0, ndup = 0;
    char *seen = (char *) SUPERLU_MALLOC(mr);
    if ( !seen ) ABORT("Malloc fails for the fast-solve maps");
    memset(seen, 0, mr);
    for (int_t s = 0; s < xlen; ++s) SOLVEstruct->fast_in[s] = -1;
    for (int_t lk = 0; lk < nlb; ++lk) {
	int_t k = lk * grid->nprow + grid->iam / grid->npcol;   /* one process: k = lk */
	if ( k >= nsupers ) break;
	int_t knsupc = SuperSize(k), base = X_BLK(lk);
	for (int j = 0; j < nrhs; ++j)
	    for (int_t i = 0; i < knsupc; ++i) {
		int_t s = base + i + j * knsupc;
		int_t v = (int_t) (hx[s] + 0.5);
		if ( v > 0 && v <= mr ) {
		    SOLVEstruct->fast_in[s] = v - 1; ++nin;
		    if ( seen[v - 1] ) ++ndup; seen[v - 1] = 1;
		}
	    }
    }
    SUPERLU_FREE(seen);

    /* out: solver position -> stacked entry */
    for (int_t s = 0; s < xlen; ++s) hx[s] = (float) (s + 1);
    checkGPU(gpuMemcpy(SOLVEstruct->d_x, hx, xlen * sizeof(float), gpuMemcpyHostToDevice));
    psReDistribute_X_to_B_gpu_wrap(X, m_loc, n, nrhs, ldx, fst_row, nsupers, SOLVEstruct->d_x, ScalePermstruct, SOLVEstruct,
                                   Glu_persist, grid, Llu->d_grid, Llu->d_ilsum, Llu->d_xsup, Llu->d_supno);
    psPermute_Dense_Matrix_gpu_wrap(fst_row, m_loc, n, X, ldx, dB, m_loc, nrhs, grid, SOLVEstruct);
    checkGPU(gpuMemcpy(hb, dB, mr * sizeof(float), gpuMemcpyDeviceToHost));
    int_t nbad = 0;
    for (int_t q = 0; q < mr; ++q) {
	int_t v = (int_t) (hb[q] + 0.5);
	SOLVEstruct->fast_out[q] = (v > 0 && v <= xlen) ? v - 1 : -1;
	if ( !(v > 0 && v <= xlen) ) ++nbad;
    }
    checkGPU(gpuFree(dB)); SUPERLU_FREE(hb); SUPERLU_FREE(hx);

    if ( nin != mr || ndup || nbad ) {
	printf("[fast solve] maps not usable (%lld of %lld rhs entries placed, %lld twice, %lld outputs unmapped): regular solve path kept\n",
	       (long long) nin, (long long) mr, (long long) ndup, (long long) nbad);
	SUPERLU_FREE(SOLVEstruct->fast_in); SUPERLU_FREE(SOLVEstruct->fast_out);
	SOLVEstruct->fast_in = SOLVEstruct->fast_out = NULL;
	SOLVEstruct->fast_xlen = -1;   /* tried; do not repeat the marker pass on every call */
	return;
    }
    SOLVEstruct->fast_xlen = xlen; SOLVEstruct->fast_m = m_loc; SOLVEstruct->fast_nrhs = nrhs;
    printf("[fast solve] maps built: %lld solver positions, %lld rhs entries\n", (long long) xlen, (long long) mr);
}
#endif

// #include "psdistribute3d.h"

// #include "sssvx3dAux.c"

// int_t sgatherAllFactoredLU3d( strf3Dpartition_t*  trf3Dpartition,
// 			   sLUstruct_t* LUstruct, gridinfo3d_t* grid3d, SCT_t* SCT );
#include <stdbool.h>

/*! \brief
 *
 * <pre>
 * Purpose
 * =======
 *
 * PSGSSVX3D solves a system of linear equations A*X=B,
 * by using Gaussian elimination with "static pivoting" to
 * compute the LU factorization of A.
 *
 * Static pivoting is a technique that combines the numerical stability
 * of partial pivoting with the scalability of Cholesky (no pivoting),
 * to run accurately and efficiently on large numbers of processors.
 * See our paper at http://www.nersc.gov/~xiaoye/SuperLU/ for a detailed
 * description of the parallel algorithms.
 *
 * The input matrices A and B are distributed by block rows.
 * Here is a graphical illustration (0-based indexing):
 *
 *                        A                B
 *               0 ---------------       ------
 *                   |           |        |  |
 *                   |           |   P0   |  |
 *                   |           |        |  |
 *                 ---------------       ------
 *        - fst_row->|           |        |  |
 *        |          |           |        |  |
 *       m_loc       |           |   P1   |  |
 *        |          |           |        |  |
 *        -          |           |        |  |
 *                 ---------------       ------
 *                   |    .      |        |. |
 *                   |    .      |        |. |
 *                   |    .      |        |. |
 *                 ---------------       ------
 *
 * where, fst_row is the row number of the first row,
 *        m_loc is the number of rows local to this processor
 * These are defined in the 'SuperMatrix' structure, see supermatrix.h.
 *
 *
 * Here are the options for using this code:
 *
 *   1. Independent of all the other options specified below, the
 *      user must supply
 *
 *      -  B, the matrix of right-hand sides, distributed by block rows,
 *            and its dimensions ldb (local) and nrhs (global)
 *      -  grid, a structure describing the 2D processor mesh
 *      -  options->IterRefine, which determines whether or not to
 *            improve the accuracy of the computed solution using
 *            iterative refinement
 *
 *      On output, B is overwritten with the solution X.
 *
 *   2. Depending on options->Fact, the user has four options
 *      for solving A*X=B. The standard option is for factoring
 *      A "from scratch". (The other options, described below,
 *      are used when A is sufficiently similar to a previously
 *      solved problem to save time by reusing part or all of
 *      the previous factorization.)
 *
 *      -  options->Fact = DOFACT: A is factored "from scratch"
 *
 *      In this case the user must also supply
 *
 *        o  A, the input matrix
 *
 *        as well as the following options to determine what matrix to
 *        factorize.
 *
 *        o  options->Equil,   to specify how to scale the rows and columns
 *                             of A to "equilibrate" it (to try to reduce its
 *                             condition number and so improve the
 *                             accuracy of the computed solution)
 *
 *        o  options->RowPerm, to specify how to permute the rows of A
 *                             (typically to control numerical stability)
 *
 *        o  options->ColPerm, to specify how to permute the columns of A
 *                             (typically to control fill-in and enhance
 *                             parallelism during factorization)
 *
 *        o  options->ReplaceTinyPivot, to specify how to deal with tiny
 *                             pivots encountered during factorization
 *                             (to control numerical stability)
 *
 *      The outputs returned include
 *
 *        o  ScalePermstruct,  modified to describe how the input matrix A
 *                             was equilibrated and permuted:
 *          .  ScalePermstruct->DiagScale, indicates whether the rows and/or
 *                                         columns of A were scaled
 *          .  ScalePermstruct->R, array of row scale factors
 *          .  ScalePermstruct->C, array of column scale factors
 *          .  ScalePermstruct->perm_r, row permutation vector
 *          .  ScalePermstruct->perm_c, column permutation vector
 *
 *          (part of ScalePermstruct may also need to be supplied on input,
 *           depending on options->RowPerm and options->ColPerm as described
 *           later).
 *
 *        o  A, the input matrix A overwritten by the scaled and permuted
 *              matrix diag(R)*A*diag(C)*Pc^T, where
 *              Pc is the row permutation matrix determined by
 *                  ScalePermstruct->perm_c
 *              diag(R) and diag(C) are diagonal scaling matrices determined
 *                  by ScalePermstruct->DiagScale, ScalePermstruct->R and
 *                  ScalePermstruct->C
 *
 *        o  LUstruct, which contains the L and U factorization of A1 where
 *
 *                A1 = Pc*Pr*diag(R)*A*diag(C)*Pc^T = L*U
 *
 *               (Note that A1 = Pc*Pr*Aout, where Aout is the matrix stored
 *                in A on output.)
 *
 *   3. The second value of options->Fact assumes that a matrix with the same
 *      sparsity pattern as A has already been factored:
 *
 *      -  options->Fact = SamePattern: A is factored, assuming that it has
 *            the same nonzero pattern as a previously factored matrix. In
 *            this case the algorithm saves time by reusing the previously
 *            computed column permutation vector stored in
 *            ScalePermstruct->perm_c and the "elimination tree" of A
 *            stored in LUstruct->etree
 *
 *      In this case the user must still specify the following options
 *      as before:
 *
 *        o  options->Equil
 *        o  options->RowPerm
 *        o  options->ReplaceTinyPivot
 *
 *      but not options->ColPerm, whose value is ignored. This is because the
 *      previous column permutation from ScalePermstruct->perm_c is used as
 *      input. The user must also supply
 *
 *        o  A, the input matrix
 *        o  ScalePermstruct->perm_c, the column permutation
 *        o  LUstruct->etree, the elimination tree
 *
 *      The outputs returned include
 *
 *        o  A, the input matrix A overwritten by the scaled and permuted
 *              matrix as described above
 *        o  ScalePermstruct, modified to describe how the input matrix A was
 *                            equilibrated and row permuted
 *        o  LUstruct, modified to contain the new L and U factors
 *
 *   4. The third value of options->Fact assumes that a matrix B with the same
 *      sparsity pattern as A has already been factored, and where the
 *      row permutation of B can be reused for A. This is useful when A and B
 *      have similar numerical values, so that the same row permutation
 *      will make both factorizations numerically stable. This lets us reuse
 *      all of the previously computed structure of L and U.
 *
 *      -  options->Fact = SamePattern_SameRowPerm: A is factored,
 *            assuming not only the same nonzero pattern as the previously
 *            factored matrix B, but reusing B's row permutation.
 *
 *      In this case the user must still specify the following options
 *      as before:
 *
 *        o  options->Equil
 *        o  options->ReplaceTinyPivot
 *
 *      but not options->RowPerm or options->ColPerm, whose values are
 *      ignored. This is because the permutations from ScalePermstruct->perm_r
 *      and ScalePermstruct->perm_c are used as input.
 *
 *      The user must also supply
 *
 *        o  A, the input matrix
 *        o  ScalePermstruct->DiagScale, how the previous matrix was row
 *                                       and/or column scaled
 *        o  ScalePermstruct->R, the row scalings of the previous matrix,
 *                               if any
 *        o  ScalePermstruct->C, the columns scalings of the previous matrix,
 *                               if any
 *        o  ScalePermstruct->perm_r, the row permutation of the previous
 *                                    matrix
 *        o  ScalePermstruct->perm_c, the column permutation of the previous
 *                                    matrix
 *        o  all of LUstruct, the previously computed information about
 *                            L and U (the actual numerical values of L and U
 *                            stored in LUstruct->Llu are ignored)
 *
 *      The outputs returned include
 *
 *        o  A, the input matrix A overwritten by the scaled and permuted
 *              matrix as described above
 *        o  ScalePermstruct,  modified to describe how the input matrix A was
 *                             equilibrated (thus ScalePermstruct->DiagScale,
 *                             R and C may be modified)
 *        o  LUstruct, modified to contain the new L and U factors
 *
 *   5. The fourth and last value of options->Fact assumes that A is
 *      identical to a matrix that has already been factored on a previous
 *      call, and reuses its entire LU factorization
 *
 *      -  options->Fact = Factored: A is identical to a previously
 *            factorized matrix, so the entire previous factorization
 *            can be reused.
 *
 *      In this case all the other options mentioned above are ignored
 *      (options->Equil, options->RowPerm, options->ColPerm,
 *       options->ReplaceTinyPivot)
 *
 *      The user must also supply
 *
 *        o  A, the unfactored matrix, only in the case that iterative
 *              refinment is to be done (specifically A must be the output
 *              A from the previous call, so that it has been scaled and permuted)
 *        o  all of ScalePermstruct
 *        o  all of LUstruct, including the actual numerical values of
 *           L and U
 *
 *      all of which are unmodified on output.
 *
 * Arguments
 * =========
 *
 * options (input) superlu_dist_options_t* (global)
 *         The structure defines the input parameters to control
 *         how the LU decomposition will be performed.
 *         The following fields should be defined for this structure:
 *
 *         o Fact (fact_t)
 *           Specifies whether or not the factored form of the matrix
 *           A is supplied on entry, and if not, how the matrix A should
 *           be factorized based on the previous history.
 *
 *           = DOFACT: The matrix A will be factorized from scratch.
 *                 Inputs:  A
 *                          options->Equil, RowPerm, ColPerm, ReplaceTinyPivot
 *                 Outputs: modified A
 *                             (possibly row and/or column scaled and/or
 *                              permuted)
 *                          all of ScalePermstruct
 *                          all of LUstruct
 *
 *           = SamePattern: the matrix A will be factorized assuming
 *             that a factorization of a matrix with the same sparsity
 *             pattern was performed prior to this one. Therefore, this
 *             factorization will reuse column permutation vector
 *             ScalePermstruct->perm_c and the elimination tree
 *             LUstruct->etree
 *                 Inputs:  A
 *                          options->Equil, RowPerm, ReplaceTinyPivot
 *                          ScalePermstruct->perm_c
 *                          LUstruct->etree
 *                 Outputs: modified A
 *                             (possibly row and/or column scaled and/or
 *                              permuted)
 *                          rest of ScalePermstruct (DiagScale, R, C, perm_r)
 *                          rest of LUstruct (GLU_persist, Llu)
 *
 *           = SamePattern_SameRowPerm: the matrix A will be factorized
 *             assuming that a factorization of a matrix with the same
 *             sparsity	pattern and similar numerical values was performed
 *             prior to this one. Therefore, this factorization will reuse
 *             both row and column scaling factors R and C, and the
 *             both row and column permutation vectors perm_r and perm_c,
 *             distributed data structure set up from the previous symbolic
 *             factorization.
 *                 Inputs:  A
 *                          options->Equil, ReplaceTinyPivot
 *                          all of ScalePermstruct
 *                          all of LUstruct
 *                 Outputs: modified A
 *                             (possibly row and/or column scaled and/or
 *                              permuted)
 *                          modified LUstruct->Llu
 *           = FACTORED: the matrix A is already factored.
 *                 Inputs:  all of ScalePermstruct
 *                          all of LUstruct
 *
 *         o Equil (yes_no_t)
 *           Specifies whether to equilibrate the system.
 *           = NO:  no equilibration.
 *           = YES: scaling factors are computed to equilibrate the system:
 *                      diag(R)*A*diag(C)*inv(diag(C))*X = diag(R)*B.
 *                  Whether or not the system will be equilibrated depends
 *                  on the scaling of the matrix A, but if equilibration is
 *                  used, A is overwritten by diag(R)*A*diag(C) and B by
 *                  diag(R)*B.
 *
 *         o RowPerm (rowperm_t)
 *           Specifies how to permute rows of the matrix A.
 *           = NATURAL:   use the natural ordering.
 *           = LargeDiag_MC64: use the Duff/Koster algorithm to permute rows of
 *                        the original matrix to make the diagonal large
 *                        relative to the off-diagonal.
 *           = LargeDiag_HPWM: use the parallel approximate-weight perfect
 *                        matching to permute rows of the original matrix
 *                        to make the diagonal large relative to the
 *                        off-diagonal.
 *           = MY_PERMR:  use the ordering given in ScalePermstruct->perm_r
 *                        input by the user.
 *
 *         o ColPerm (colperm_t)
 *           Specifies what type of column permutation to use to reduce fill.
 *           = NATURAL:       natural ordering.
 *           = MMD_AT_PLUS_A: minimum degree ordering on structure of A'+A.
 *           = MMD_ATA:       minimum degree ordering on structure of A'*A.
 *           = MY_PERMC:      the ordering given in ScalePermstruct->perm_c.
 *
 *         o ReplaceTinyPivot (yes_no_t)
 *           = NO:  do not modify pivots
 *           = YES: replace tiny pivots by sqrt(epsilon)*norm(A) during
 *                  LU factorization.
 *
 *         o IterRefine (IterRefine_t)
 *           Specifies how to perform iterative refinement.
 *           = NO:     no iterative refinement.
 *           = SLU_DOUBLE: accumulate residual in double precision.
 *           = SLU_EXTRA:  accumulate residual in extra precision.
 *
 *         NOTE: all options must be indentical on all processes when
 *               calling this routine.
 *
 * A (input) SuperMatrix* (local); A resides on all 3D processes.
 *         On entry, matrix A in A*X=B, of dimension (A->nrow, A->ncol).
 *           The number of linear equations is A->nrow. The type of A must be:
 *           Stype = SLU_NR_loc; Dtype = SLU_S; Mtype = SLU_GE.
 *           That is, A is stored in distributed compressed row format.
 *           See supermatrix.h for the definition of 'SuperMatrix'.
 *           This routine only handles square A, however, the LU factorization
 *           routine PSGSTRF can factorize rectangular matrices.
 *
 *	   Internally, A is gathered on 2D processs grid-0, call it A2d.
 *         On exit, A2d may be overwtirren by diag(R)*A*diag(C)*Pc^T,
 *           depending on ScalePermstruct->DiagScale and options->ColPerm:
 *             if ScalePermstruct->DiagScale != NOEQUIL, A2d is overwritten by
 *                diag(R)*A*diag(C).
 *             if options->ColPerm != NATURAL, A2d is further overwritten by
 *                diag(R)*A*diag(C)*Pc^T.
 *           If all the above condition are true, the LU decomposition is
 *           performed on the matrix Pc*Pr*diag(R)*A*diag(C)*Pc^T.
 *
 * ScalePermstruct (input/output) sScalePermstruct_t* (global)
 *         The data structure to store the scaling and permutation vectors
 *         describing the transformations performed to the matrix A.
 *         It contains the following fields:
 *
 *         o DiagScale (DiagScale_t)
 *           Specifies the form of equilibration that was done.
 *           = NOEQUIL: no equilibration.
 *           = ROW:     row equilibration, i.e., A was premultiplied by
 *                      diag(R).
 *           = COL:     Column equilibration, i.e., A was postmultiplied
 *                      by diag(C).
 *           = BOTH:    both row and column equilibration, i.e., A was
 *                      replaced by diag(R)*A*diag(C).
 *           If options->Fact = FACTORED or SamePattern_SameRowPerm,
 *           DiagScale is an input argument; otherwise it is an output
 *           argument.
 *
 *         o perm_r (int*)
 *           Row permutation vector, which defines the permutation matrix Pr;
 *           perm_r[i] = j means row i of A is in position j in Pr*A.
 *           If options->RowPerm = MY_PERMR, or
 *           options->Fact = SamePattern_SameRowPerm, perm_r is an
 *           input argument; otherwise it is an output argument.
 *
 *         o perm_c (int*)
 *           Column permutation vector, which defines the
 *           permutation matrix Pc; perm_c[i] = j means column i of A is
 *           in position j in A*Pc.
 *           If options->ColPerm = MY_PERMC or options->Fact = SamePattern
 *           or options->Fact = SamePattern_SameRowPerm, perm_c is an
 *           input argument; otherwise, it is an output argument.
 *           On exit, perm_c may be overwritten by the product of the input
 *           perm_c and a permutation that postorders the elimination tree
 *           of Pc*A'*A*Pc'; perm_c is not changed if the elimination tree
 *           is already in postorder.
 *
 *         o R (float *) dimension (A->nrow)
 *           The row scale factors for A.
 *           If DiagScale = ROW or BOTH, A is multiplied on the left by
 *                          diag(R).
 *           If DiagScale = NOEQUIL or COL, R is not defined.
 *           If options->Fact = FACTORED or SamePattern_SameRowPerm, R is
 *           an input argument; otherwise, R is an output argument.
 *
 *         o C (float *) dimension (A->ncol)
 *           The column scale factors for A.
 *           If DiagScale = COL or BOTH, A is multiplied on the right by
 *                          diag(C).
 *           If DiagScale = NOEQUIL or ROW, C is not defined.
 *           If options->Fact = FACTORED or SamePattern_SameRowPerm, C is
 *           an input argument; otherwise, C is an output argument.
 *
 * B       (input/output) float* (local)
 *         On entry, the right-hand side matrix of dimension (m_loc, nrhs),
 *           where, m_loc is the number of rows stored locally on my
 *           process and is defined in the data structure of matrix A.
 *         On exit, the solution matrix if info = 0;
 *
 * ldb     (input) int (local)
 *         The leading dimension of matrix B.
 *
 * nrhs    (input) int (global)
 *         The number of right-hand sides.
 *         If nrhs = 0, only LU decomposition is performed, the forward
 *         and back substitutions are skipped.
 *
 * grid    (input) gridinfo_t* (global)
 *         The 2D process mesh. It contains the MPI communicator, the number
 *         of process rows (NPROW), the number of process columns (NPCOL),
 *         and my process rank. It is an input argument to all the
 *         parallel routines.
 *         Grid can be initialized by subroutine SUPERLU_GRIDINIT.
 *         See superlu_sdefs.h for the definition of 'gridinfo_t'.
 *
 * LUstruct (input/output) sLUstruct_t*
 *         The data structures to store the distributed L and U factors.
 *         It contains the following fields:
 *
 *         o etree (int*) dimension (A->ncol) (global)
 *           Elimination tree of Pc*(A'+A)*Pc' or Pc*A'*A*Pc'.
 *           It is computed in sp_colorder() during the first factorization,
 *           and is reused in the subsequent factorizations of the matrices
 *           with the same nonzero pattern.
 *           On exit of sp_colorder(), the columns of A are permuted so that
 *           the etree is in a certain postorder. This postorder is reflected
 *           in ScalePermstruct->perm_c.
 *           NOTE:
 *           Etree is a vector of parent pointers for a forest whose vertices
 *           are the integers 0 to A->ncol-1; etree[root]==A->ncol.
 *
 *         o Glu_persist (Glu_persist_t*) (global)
 *           Global data structure (xsup, supno) replicated on all processes,
 *           describing the supernode partition in the factored matrices
 *           L and U:
 *	       xsup[s] is the leading column of the s-th supernode,
 *             supno[i] is the supernode number to which column i belongs.
 *
 *         o Llu (sLocalLU_t*) (local)
 *           The distributed data structures to store L and U factors.
 *           See superlu_ddefs.h for the definition of 'dLocalLU_t'.
 *
 * SOLVEstruct (input/output) sSOLVEstruct_t*
 *         The data structure to hold the communication pattern used
 *         in the phases of triangular solution and iterative refinement.
 *         This pattern should be intialized only once for repeated solutions.
 *         If options->SolveInitialized = YES, it is an input argument.
 *         If options->SolveInitialized = NO and nrhs != 0, it is an output
 *         argument. See superlu_sdefs.h for the definition of 'sSOLVEstruct_t'.
 *
 * berr    (output) float*, dimension (nrhs) (global)
 *         The componentwise relative backward error of each solution
 *         vector X(j) (i.e., the smallest relative change in
 *         any element of A or B that makes X(j) an exact solution).
 *
 * stat   (output) SuperLUStat_t*
 *        Record the statistics on runtime and floating-point operation count.
 *        See util_dist.h for the definition of 'SuperLUStat_t'.
 *
 * info    (output) int*
 *         = 0: successful exit
 *         < 0: if info = -i, the i-th argument had an illegal value
 *         > 0: if info = i, and i is
 *             <= A->ncol: U(i,i) is exactly zero. The factorization has
 *                been completed, but the factor U is exactly singular,
 *                so the solution could not be computed.
 *             > A->ncol: number of bytes allocated when memory allocation
 *                failure occurred, plus A->ncol.
 *
 * See superlu_sdefs.h for the definitions of varioous data types.
 * </pre>
 */

void psgssvx3d(superlu_dist_options_t *options, SuperMatrix *A,
			   sScalePermstruct_t *ScalePermstruct,
			   float B[], int ldb, int nrhs, gridinfo3d_t *grid3d,
			   sLUstruct_t *LUstruct, sSOLVEstruct_t *SOLVEstruct,
			   float *berr, SuperLUStat_t *stat, int *info)
{
    NRformat_loc *Astore = A->Store;
    SuperMatrix GA = {0}; /* Global A in NC format, when one is required. */
    NCformat *GAstore;
    float *a_GA;

    Glu_persist_t *Glu_persist = LUstruct->Glu_persist;
    Glu_freeable_t *Glu_freeable = NULL;
	/* The nonzero structures of L and U factors, which are
	   replicated on all processrs.
	   (lsub, xlsub) contains the compressed subscript of
	   supernodes in L.
	   (usub, xusub) contains the compressed subscript of
	   nonzero segments in U.
	   If options->Fact != SamePattern_SameRowPerm, they are
	   computed by SYMBFACT routine, and then used by PDDISTRIBUTE
	   routine. They will be freed after PDDISTRIBUTE routine.
	   If options->Fact == SamePattern_SameRowPerm, these
	   structures are not used.                                  */
    yes_no_t parSymbFact = options->ParSymbFact;
    fact_t Fact;
    float *a;
    int_t *colptr, *rowind;
    int *perm_r;	/* row permutations from partial pivoting */
    int *perm_c;	/* column permutation vector */
    int_t *etree;	/* elimination tree */
    int_t *rowptr, *colind; /* Local A in NR */
    int colequ, Equil, factored, job, notran, rowequ, need_value;
    int_t i, j, irow, m, n, nnz;
    int_t nnz_loc, m_loc, fst_row, icol;
    int iam, iinfo, permc_spec;
    int ldx; /* LDA for matrix X (local). */
    char equed[1], norm[1];
    float *C, *R, *C1, *R1, amax, anorm, colcnd, rowcnd;
    float *X, *b_col, *b_work, *x_col;
    double t;
    float GA_mem_use;	/* memory usage by global A */
    float dist_mem_use; /* memory usage during distribution */
    superlu_dist_mem_usage_t num_mem_usage, symb_mem_usage;
    float flinfo; /* track memory usage of parallel symbolic factorization */
    int_t symb_linfo = 0; /* return code of serial symbolic factorization,
			      computed on 2D grid layer 0 and broadcast to
			      the other Z-layers of the 3D grid below */
    bool Solve3D = true;
    int_t nsupers;
#if (PRNTlevel >= 2)
    double dmin, dsum, dprod;
#endif

    strf3Dpartition_t *trf3Dpartition=LUstruct->trf3Dpart;
    int gpu3dVersion = sp_ienv_dist(12, options);

    LUstruct->dt = 's';

    // get the 2d grid
    gridinfo_t *grid = &(grid3d->grid2d);
    iam = grid->iam;

    /* Test the options choices. */
    *info = 0;

    if ( options->SolveOnly == YES && options->Fact != FACTORED) {
	options->Fact = DOFACT;       // this is set to enable distribution
	options->Equil = NO;
	options->RowPerm = NOROWPERM;
	options->ColPerm = NATURAL;
	options->ILU_level = 0;
    }

    Fact = options->Fact;

    validateInput_psgssvx3d(options, A, ldb, nrhs, grid3d, info);
    if (*info) return; /* invalid input, reported by pxerr_dist() */

    /* The 3D parallel symbolic factorization covers a fresh factorization
       only.  Reject the rest on every rank before entering layer-specific
       collectives. */
    if (parSymbFact == YES && Fact != DOFACT && Fact != FACTORED) {
        ABORT("The 3D ParSymbFact path does not yet support symbolic-pattern reuse.");
    }
    if (parSymbFact == YES && Fact == DOFACT &&
        options->ColPerm != NATURAL && options->ColPerm != MY_PERMC &&
        options->ColPerm != PARMETIS) {
        ABORT("The 3D ParSymbFact path requires ColPerm=NATURAL, MY_PERMC, or PARMETIS.");
    }
#ifndef HAVE_PARMETIS
    if (Fact == DOFACT &&
        (parSymbFact == YES || options->ColPerm == PARMETIS)) {
        ABORT("ColPerm=PARMETIS and ParSymbFact=YES require a build configured with ParMETIS support.");
    }
#endif

    /* Initialization. */

    /* definition of factored seen by each process layer */
    factored = (Fact == FACTORED);

    /* Save the inputs: ldb -> ldb3d, and B -> B3d, Astore -> Astore3d,
       so that the names {ldb, B, and Astore} can be used internally.
       B3d and Astore3d will be assigned back to B and Astore on return.*/
    int ldb3d = ldb;
    NRformat_loc *Astore3d = (NRformat_loc *)A->Store;
    NRformat_loc3d *A3d = SOLVEstruct->A3d;

    /* B3d is aliased to B;
       B2d is allocated;
       B is then aliased to B2d for the following 2D solve;
    */
    double tph_in = SuperLU_timer_();
    /* Batched pattern-reuse step whose device L/U the wrapper has already
       filled from the caller's values: A (the stacked host copy) is stale
       and must not be read, so only B is gathered (as for a FACTORED call). */
    int fastA = 0;
#if defined(GPU_ACC) && defined(HAVE_MAGMA)
    /* Not with refinement: it reads A on the host, so the caller keeps the
       stacked matrix current and the regular path is taken. */
    fastA = (Fact == SamePattern_SameRowPerm && LUstruct->batch_dev != NULL &&
             options->IterRefine == NOREFINE &&
             sbatchDevResAReady((sBatchFactorize_Handle) LUstruct->batch_dev));
#endif
    sGatherNRformat_loc3d_allgrid(options, fastA ? FACTORED : Fact, (NRformat_loc *)A->Store,
				     B, ldb, nrhs, grid3d, &A3d);

    B = (float *)A3d->B2d; /* B is now pointing to B2d,
			   allocated in sGatherNRformat_loc3d.  */
    // PrintDouble5("after gather B=B2d", ldb, B);

    SOLVEstruct->A3d = A3d; /* This structure need to be persistent across
				   multiple calls of psgssvx3d()   */

    NRformat_loc *Astore0 = A3d->A_nfmt; // on all grids
    NRformat_loc *A_orig = A->Store;
//////

#if (DEBUGlevel >= 1)
    CHECK_MALLOC(iam, "Enter psgssvx3d()");
#endif

    /* Perform preprocessing steps on process layer zero, including:
       gather 3D matrices {A, B} onto 2D grid-0, preprocessing steps:
	   - equilibration,
	   - ordering,
	   - symbolic factorization,
	   - distribution of L & U                                      */

    m = A->nrow;
    n = A->ncol;
    // checkNRFMT(Astore0, (NRformat_loc *) A->Store);

    // On input, A->Store is on 3D, now A->Store is re-assigned to 2D store
    A->Store = Astore0; // on all grids
    ldb = Astore0->m_loc;

    /* The following code now works on all grids */
    Astore = (NRformat_loc *)A->Store;
    double tph[8]; for (int ii = 0; ii < 8; ++ii) tph[ii] = 0.0; tph[0] = SuperLU_timer_();
    nnz_loc = Astore->nnz_loc;
    m_loc = Astore->m_loc;
    fst_row = Astore->fst_row;
    a = (float *)Astore->nzval;
    rowptr = Astore->rowptr;
    colind = Astore->colind;

    /* Structures needed for parallel symbolic factorization */
    int_t *sizes, *fstVtxSep;
    int noDomains, nprocs_num;
    MPI_Comm symb_comm; /* communicator for symbolic factorization */
    int col, key;		/* parameters for creating a new communicator */
    Pslu_freeable_t Pslu_freeable;
    /* Parallel symbolic factorization: compact L/U structures and the
       supernodal dependency tree, built on layer 0 and sent to the others */
    int_t *dist_xlsub = NULL, *dist_lsub = NULL;
    int_t *dist_xusub = NULL, *dist_usub = NULL;
    int_t *dist_setree = NULL;
    float dist_symb_mem = 0.0;

    sizes = NULL;
    fstVtxSep = NULL;
    symb_comm = MPI_COMM_NULL;

    Equil = (!factored && options->Equil == YES);
    notran = (options->Trans == NOTRANS);
    iam = grid->iam;

    if (grid3d->zscp.Iam == 0) { /* on 2D grid-0 */
	/* The following code now works on 2D grid-0 */

	job = 5;
	/* Extract equilibration status from a previous factorization */
	if (factored || (Fact == SamePattern_SameRowPerm && Equil)) {
	   rowequ = (ScalePermstruct->DiagScale == ROW) ||
			 (ScalePermstruct->DiagScale == BOTH);
	   colequ = (ScalePermstruct->DiagScale == COL) ||
			 (ScalePermstruct->DiagScale == BOTH);
	} else {
	   rowequ = colequ = FALSE;
	}

	/* Not factored & ask for equilibration, then alloc R & C */
	if (Equil && Fact != SamePattern_SameRowPerm)
	     sallocScalePermstruct_RC(ScalePermstruct, m, n);

	/* The following arrays are replicated on all processes. */
	perm_r = ScalePermstruct->perm_r;
	perm_c = ScalePermstruct->perm_c;
	etree = LUstruct->etree;
	R = ScalePermstruct->R;
	C = ScalePermstruct->C;

	/* ------------------------------------------------------------
	   Diagonal scaling to equilibrate the matrix.
	   ------------------------------------------------------------ */
	if (Equil) {
	    sscaleMatrixDiagonally(Fact, ScalePermstruct,
				  A, stat, grid, &rowequ, &colequ, &iinfo);
	    if (iinfo < 0) {
    		*info = -20 - iinfo;
		return;
	    }

	} /* end if Equil ... LAPACK style, not involving MC64 */

	if (!factored) { /* Skip this if already factored. */
	    /*
	     * Gather A from the distributed compressed row format to
	     * global A in compressed column format.
	     * Numerical values are gathered only when a row permutation
	     * for large diagonal is sought after.
	     */
	    if (Fact != SamePattern_SameRowPerm &&
			(parSymbFact == NO || options->RowPerm != NO))
	    {
		int need_value = (options->RowPerm == LargeDiag_MC64);
		psCompRow_loc_to_CompCol_global(need_value, A, grid, &GA);
		GAstore = (NCformat *)GA.Store;
		nnz = GAstore->nnz;
		GA_mem_use = (nnz + n + 1) * sizeof(int_t) + need_value * nnz * sizeof(float);
		if (!need_value)
		    assert(GAstore->nzval == NULL);
	    }

	    /* ------------------------------------------------------------
	       Find the row permutation for A.
	       ------------------------------------------------------------ */
	    sperform_row_permutation(options, Fact, ScalePermstruct, LUstruct,
				m, n, grid, A, &GA, stat, job, Equil,
				&rowequ, &colequ, &iinfo);

	} /* end if (!factored) */

	/* Compute norm(A), which will be used to adjust small diagonal. */
#if defined(GPU_ACC) && defined(HAVE_MAGMA)
	if (fastA)
	    anorm = sbatchDevResAnorm((sBatchFactorize_Handle) LUstruct->batch_dev);
	else
#endif
	if (!factored || options->IterRefine)
	    anorm = scomputeA_Norm(notran, A, grid);

	/* ------------------------------------------------------------
	   Perform ordering and symbolic factorization
	   ------------------------------------------------------------ */
	if (!factored) {
	    t = SuperLU_timer_();
	    /*
	     * Get column permutation vector perm_c[], according to permc_spec:
	     *   permc_spec = NATURAL:  natural ordering
	     *   permc_spec = MMD_AT_PLUS_A: minimum degree on structure of A'+A
	     *   permc_spec = MMD_ATA:  minimum degree on structure of A'*A
	     *   permc_spec = METIS_AT_PLUS_A: METIS on structure of A'+A
	     *   permc_spec = PARMETIS: parallel METIS on structure of A'+A
	     *   permc_spec = MY_PERMC: the ordering already supplied in perm_c[]
	     */
	    permc_spec = options->ColPerm;

	    if (parSymbFact == YES || permc_spec == PARMETIS) {
		nprocs_num = grid->nprow * grid->npcol;
		noDomains = (int)(pow(2, ((int)LOG2(nprocs_num))));

		/* create a new communicator for the first noDomains
		   processes in grid->comm */
		key = iam;
		if (iam < noDomains)
			col = 0;
		else
			col = MPI_UNDEFINED;
		MPI_Comm_split(grid->comm, col, key, &symb_comm);

		/* With Fact == SamePattern (but not SamePattern_SameRowPerm),
		   perm_c[] is reused from the previous call and
		   get_perm_c_parmetis() below is skipped, so no separator tree
		   is computed for ColPerm == PARMETIS either. Without this
		   branch, sizes[]/fstVtxSep[] would stay NULL (initialized at
		   the top of this routine) and symbfact_dist() would
		   dereference them. Fall back to a single trivial top
		   separator containing all rows, exactly as already done for
		   NATURAL/MY_PERMC. */
		if (permc_spec == NATURAL || permc_spec == MY_PERMC
		    || (permc_spec == PARMETIS && Fact != DOFACT)) {
		    if (permc_spec == NATURAL) {
			for (j = 0; j < n; ++j)	perm_c[j] = j;
		    }
		    if (!(sizes = intMalloc_dist(2 * noDomains)))
			ABORT("SUPERLU_MALLOC fails for sizes.");
		    if (!(fstVtxSep = intMalloc_dist(2 * noDomains)))
			ABORT("SUPERLU_MALLOC fails for fstVtxSep.");
		    /* Trivial separator tree: all the rows in the first leaf
		       domain, every separator empty.  One domain needs no
		       separator property, so this is valid for any perm_c[].
		       (All the rows in the top separator makes symbfact_dist()
		       return a wrong structure on more than one process.) */
		    for (i = 0; i < 2 * noDomains - 1; ++i) {
			sizes[i] = 0;
			fstVtxSep[i] = m;
		    }
		    sizes[0] = m;
		    fstVtxSep[0] = 0;
		} else if (permc_spec != PARMETIS) {
		    /* same as before */
		    printf("{%4d,%4d}: psgssvx3d: invalid ColPerm option when ParSymbfact is used\n",
				  (int)MYROW(grid->iam, grid), (int)MYCOL(grid->iam, grid));
		}
	    } /* end ... use parmetis */

	    if (permc_spec != MY_PERMC && Fact == DOFACT) {
		if (permc_spec == PARMETIS) {
		/* Get column permutation vector in perm_c.                   *
		 * This routine takes as input the distributed input matrix A *
		 * and does not modify it.  It also allocates memory for      *
		 * sizes[] and fstVtxSep[] arrays, that contain information   *
		 * on the separator tree computed by ParMETIS.                */
		    flinfo = get_perm_c_parmetis(A, perm_r, perm_c, nprocs_num,
						 noDomains, &sizes, &fstVtxSep,
						 grid, &symb_comm);
		    if (flinfo > 0)
			ABORT("ERROR in get perm_c parmetis.");
		} else if (!(parSymbFact == YES && permc_spec == NATURAL)) {
		    /* get_perm_c_dist() calls a serial ordering library (MMD,
		       COLAMD, or METIS) that is not guaranteed to return the
		       same permutation on every process -- e.g. when linked
		       against Scotch's METIS compatibility layer with threads
		       enabled. Compute it once on process 0 and broadcast,
		       instead of relying on every process to redundantly
		       recompute the identical answer. */
		    if (!iam) get_perm_c_dist(iam, permc_spec, &GA, perm_c);
		    MPI_Bcast(perm_c, n, MPI_INT, 0, grid->comm);
		}
	    }

	    stat->utime[COLPERM] = SuperLU_timer_() - t;

	    /* Compute the elimination tree of Pc*(A'+A)*Pc' or Pc*A'*A*Pc'
	       (a.k.a. column etree), depending on the choice of ColPerm.
	       Adjust perm_c[] to be consistent with a postorder of etree.
	       Permute columns of A to form A*Pc'. */
	    if (Fact != SamePattern_SameRowPerm) {
		if (parSymbFact == NO)
		{
		    /* Allocating Glu_freeable used by symbfact */
		    if (!(Glu_freeable = (Glu_freeable_t *)
			  SUPERLU_MALLOC(sizeof(Glu_freeable_t))))
				ABORT("Malloc fails for Glu_freeable.");

		    /* compute symbolic LU or ILU */
		    symb_linfo = permCol_SymbolicFact3d(options, n, &GA, perm_c, etree,
					   Glu_persist, Glu_freeable, stat,
					   &symb_mem_usage,
					   grid3d);

		} /* end serial symbolic factorization */
		else { /* parallel symbolic factorization */
		    t = SuperLU_timer_();
		    flinfo = symbfact_dist(options, nprocs_num, noDomains,
					  A, perm_c, perm_r,
					  sizes, fstVtxSep, &Pslu_freeable,
					  &(grid->comm), &symb_comm,
					  &symb_mem_usage);
		    stat->utime[SYMBFAC] = SuperLU_timer_() - t;
		    if (flinfo > 0)
		        ABORT("Insufficient memory for parallel symbolic factorization.");

		    /* Convert the process-local parallel-symbolic output once on
		       layer zero.  The compact 2D structures are subsequently
		       replicated down each z-line and assembled independently on
		       every process layer. */
		    dist_symb_mem = sdist_symbLU(options, n, &Pslu_freeable,
						 Glu_persist, &dist_xlsub,
						 &dist_lsub, &dist_xusub,
						 &dist_usub, grid);
		    if (dist_symb_mem > 0)
			ABORT("Insufficient memory while redistributing parallel symbolic data.");

		    nsupers = getNsupers(n, Glu_persist);
		    dist_setree = sdist_build_supno_tree(
			n, nsupers, sizes, fstVtxSep, noDomains,
			dist_xlsub, dist_lsub, dist_xusub, dist_usub,
			Glu_persist, grid);

		    /* Install a scalar etree consistent with the supernodal tree.
		       The direct 3D partition initializer consumes dist_setree, but
		       later common code still carries LUstruct->etree. */
		    for (j = 0; j < nsupers; ++j) {
			int_t col_first = Glu_persist->xsup[j];
			int_t col_last = Glu_persist->xsup[j + 1] - 1;
			for (i = col_first; i < col_last; ++i)
			    etree[i] = i + 1;
			etree[col_last] = (dist_setree[j] == nsupers)
			    ? n : Glu_persist->xsup[dist_setree[j]];
		    }
		}

		/* Destroy GA */
		if (parSymbFact == NO || options->RowPerm != NO)
		    Destroy_CompCol_Matrix_dist(&GA);

	    } /* end if Fact not SamePattern_SameRowPerm */
	} /* end if not Factored */
    } /* end 2D process layer 0 */

    /* permCol_SymbolicFact3d() above (serial symbolic factorization) runs
       only on 2D grid layer 0; symb_linfo > 0 means it found the matrix
       singular or ran out of memory. Every process of every Z-layer
       reaches this MPI_Bcast uniformly (whether or not it took the branch
       above), so broadcast the result here and have the whole 3D grid
       return info > 0 to the application together, like the 2D drivers.
       Returning only on grid layer 0 instead would hang the other
       Z-layers, which wait on later collectives over grid3d->comm that
       grid layer 0 would never reach. */
    MPI_Bcast(&symb_linfo, 1, mpi_int_t, 0, grid3d->zscp.comm);
    if ( symb_linfo > 0 ) {
	*info = symb_linfo;
	return;
    }

    MPI_Bcast(&rowequ, 1, MPI_INT, 0, grid3d->zscp.comm);
    MPI_Bcast(&colequ, 1, MPI_INT, 0, grid3d->zscp.comm);

    /* With Fact == SamePattern_SameRowPerm, sbcastPermutedSparseA() below is
       skipped and every grid distributes its own copy of A into L and U: scale
       the copies of the other grids as grid 0 has scaled its copy above, with
       the R and C that sbcastPermutedSparseA() sent them before. */
    if (Fact == SamePattern_SameRowPerm && Equil && grid3d->zscp.Iam != 0)
	sscaleMatrixDiagonally(Fact, ScalePermstruct, A, stat, grid, &rowequ,
			       &colequ, &iinfo);

    /* Now all processes in 3D grid participate */

    /* Broadcast Permuted A and symbolic factorization data from 2d to 3d grid */
    /* Sherry Q: original input A, not permuted yet */

    if (Fact != SamePattern_SameRowPerm && !factored) // place the exact conditions later. All the grid must execute this
    {
	if (parSymbFact == NO) {
	    if (Glu_freeable == NULL)
	    {
	        if (!(Glu_freeable = (Glu_freeable_t *)
			SUPERLU_MALLOC(sizeof(Glu_freeable_t))))
		    ABORT("Malloc fails for Glu_freeable.");
	    }
	    sbcastPermutedSparseA(A, ScalePermstruct, Glu_freeable,
			     LUstruct, grid3d);
	} else {
	    sbcastDistSymbLU(A, ScalePermstruct, LUstruct,
			     &dist_xlsub, &dist_lsub,
			     &dist_xusub, &dist_usub,
			     &dist_symb_mem, &dist_setree,
			     grid3d);
	}
    }

	perm_r = ScalePermstruct->perm_r;
	perm_c = ScalePermstruct->perm_c;
	etree = LUstruct->etree;
	R = ScalePermstruct->R;
	C = ScalePermstruct->C;
	nsupers = getNsupers(n, LUstruct->Glu_persist);
	Astore = (NRformat_loc *)A->Store;
	a = (float *)Astore->nzval;
	rowptr = Astore->rowptr;
	colind = Astore->colind;
	Glu_persist = LUstruct->Glu_persist;

	// prepare the 3D distribution
	if (!factored)
	{
	    /* Apply column permutation to the original distributed A */
	    tph[1] = SuperLU_timer_();
	    if (!fastA)
	    for (j = 0; j < nnz_loc; ++j)
		colind[j] = perm_c[colind[j]];
	    tph[2] = SuperLU_timer_();
	    // free quauntities used in Parmetis
	    if (sizes)
		SUPERLU_FREE(sizes);
	    if (fstVtxSep)
		SUPERLU_FREE(fstVtxSep);
	    if (symb_comm != MPI_COMM_NULL)
		MPI_Comm_free(&symb_comm);
	    if ( Fact != SamePattern_SameRowPerm){
		LUstruct->trf3Dpart = (strf3Dpartition_t *)SUPERLU_MALLOC(sizeof(strf3Dpartition_t));
		// computes the new partition for 3D factorization here
		trf3Dpartition=LUstruct->trf3Dpart;
		if (parSymbFact == YES)
		    snewTrfPartitionInitFromSetree(nsupers, dist_setree,
						   LUstruct, grid3d);
		else
		    snewTrfPartitionInit(nsupers, LUstruct, grid3d);
		if (dist_setree != NULL) {
		    SUPERLU_FREE(dist_setree);
		    dist_setree = NULL;
		}
	    }
	}

	// perform the 3D distribution
	if (!factored)
	{ /* Skip this if already factored. */

	    if (parSymbFact == NO || Fact == SamePattern_SameRowPerm) {
		/* Distribute Pc*Pr*diag(R)*A*diag(C)*Pc' into L and U storage.
    		   NOTE: the row permutation Pc*Pr is applied internally in the
		         distribution routine. */
		t = SuperLU_timer_();

		if ( Fact == SamePattern_SameRowPerm && LUstruct->batch_dev != NULL ) {
		    /* Device-resident batch reuse: the GPU is refilled straight
		       from A, so the host L/U need not be refreshed here. */
		    dist_mem_use = 0;
		} else
		dist_mem_use = psdistribute3d(options, n, A, ScalePermstruct,
					    Glu_freeable, LUstruct, grid3d);
		stat->utime[DIST] = SuperLU_timer_() - t;

		/* Deallocate storage used in symbolic factorization. */
		if (Fact != SamePattern_SameRowPerm)
		{
		    iinfo = symbfact_SubFree(Glu_freeable);
		    SUPERLU_FREE(Glu_freeable);
		}
	    } else {
		/* Distribute Pc*Pr*diag(R)*A*diag(C)*Pc' into L and U storage.
		   NOTE: the row permutation Pc*Pr is applied internally in the
			distribution routine. */

		t = SuperLU_timer_();
		dist_mem_use = sdist_psymbtonum3d(
		    options, n, A, ScalePermstruct,
		    dist_xlsub, dist_lsub, dist_xusub, dist_usub,
		    dist_symb_mem, LUstruct, grid3d);
		if (dist_mem_use > 0)
		    ABORT("Not enough memory available for dist_psymbtonum\n");
		dist_xlsub = dist_lsub = NULL;
		dist_xusub = dist_usub = NULL;

		stat->utime[DIST] = SuperLU_timer_() - t;

	    }

	    // checkDist3DLUStruct(LUstruct, grid3d);
	    /* Zero out the supernodes that are not owned by this grid. Also needed
	       for SamePattern_SameRowPerm: the distribution routine above has
	       refilled L and U with the entries of A on all grids, and the
	       ancestor reduction of the 3D factorization sums the grids. */
	    sinit3DLUstructForest(trf3Dpartition->myTreeIdxs, trf3Dpartition->myZeroTrIdxs,
				    trf3Dpartition->sForests, LUstruct, grid3d);

	    if (Fact != SamePattern_SameRowPerm) {
		sLUValSubBuf_t *LUvsb = SUPERLU_MALLOC(sizeof(sLUValSubBuf_t));
		sLluBufInit(LUvsb, LUstruct);
		trf3Dpartition->LUvsb = LUvsb;
		trf3Dpartition->iperm_c_supno = create_iperm_c_supno(nsupers, n, options, LUstruct->Glu_persist, LUstruct->etree, LUstruct->Llu->Lrowind_bc_ptr, LUstruct->Llu->Ufstnz_br_ptr, grid3d);
	    }

	    /*if (!iam) printf ("\tDISTRIBUTE time  %8.2f\n", stat->utime[DIST]); */

	    MPI_Bcast(&anorm, 1, MPI_FLOAT, 0, grid3d->zscp.comm);

	    /* Perform numerical factorization in parallel on all process layers.*/

	    /* nvshmem related */ // TODO: Does this work in iterative refinement with rhs>1? Should we associate these data with SOLVEstruct?
#ifdef HAVE_NVSHMEM
		int nc = CEILING( nsupers, grid->npcol);
	    int nr = CEILING( nsupers, grid->nprow);
	    int flag_bc_size = RDMA_FLAG_SIZE * (nc+1);
	    int flag_rd_size = RDMA_FLAG_SIZE * nr * 2;
	    int my_flag_bc_size = RDMA_FLAG_SIZE * (nc+1);
	    int my_flag_rd_size = RDMA_FLAG_SIZE * nr * 2;
	    int maxrecvsz = sp_ienv_dist(3, options)* nrhs + SUPERLU_MAX( XK_H, LSUM_H );
	    int ready_x_size = maxrecvsz*nc;
	    int ready_lsum_size = 2*maxrecvsz*nr;
            if (get_acc_solve()){
			nv_init_wrapper(grid->comm);
	        sprepare_multiGPU_buffers(flag_bc_size,flag_rd_size,ready_x_size,ready_lsum_size,my_flag_bc_size,my_flag_rd_size);
	    }
#endif


	    SCT_t *SCT = (SCT_t *)SUPERLU_MALLOC(sizeof(SCT_t));
	    slu_SCT_init(SCT);

#if (PRNTlevel >= 1)
	    if (grid3d->iam == 0) {
		printf("after 3D initialization.\n");
		fflush(stdout);
	    }
#endif

		t = SuperLU_timer_();
		if ( options->SolveOnly != YES ) { // Now we need factorization

		/*factorize in grid 1*/
		// if(grid3d->zscp.Iam)
		// get environment variable TRF3DVERSION
#ifdef GPU_ACC
		if (gpu3dVersion == 1)
		{ /* this is the new C++ code in CplusplusFactor/ directory */
#if (PRNTlevel>=1)
		    if (!grid3d->iam)
			printf("Using psgstrf3d+gpu version 1\n");
#endif

		    int ldt = sp_ienv_dist(3, options); /* Size of maximum supernode */
		    double s_eps = smach_dist("Epsilon");
		    double thresh = s_eps * anorm;

		    if(options->batchCount == 0)
		    {
#if defined(HAVE_CUDA) || defined(HAVE_HIP)
                        sLUgpu_Handle sLUgpu = sCreateLUgpuHandle(nsupers, ldt, trf3Dpartition, LUstruct, grid3d,
					  SCT, options, stat, thresh, info);

			/* call psgstrf3d() in C++ code */
			psgstrf3d_LUv1(sLUgpu);


			sCopyLUGPU2Host(sLUgpu, LUstruct);
			sDestroyLUgpuHandle(sLUgpu);
#endif

       	      	     } else { /* batched version */

#ifdef HAVE_MAGMA
			double tic = SuperLU_timer_();
			int devres = sbatch_devres_enabled();
			/* The slot map is found with integer markers held in the value
			   type, exact only up to 2^24 in single precision: a larger
			   stacked system keeps the single-shot path. */
			if ( devres && LUstruct->batch_dev == NULL && (int64_t) nnz_loc > ((int64_t) 1 << 24) ) {
			    printf("[devres] off: nnz(A) %lld exceeds the exact range of single precision markers\n", (long long) nnz_loc);
			    devres = 0;
			}
			sBatchFactorize_Handle batch_ws = (sBatchFactorize_Handle) LUstruct->batch_dev;
			if ( !devres ) {
			    batch_ws = sgetBatchFactorizeWorkspace(
				nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info);
			} else if ( batch_ws == NULL ) {
			    /* First call: slot map + persistent workspace. */
			    int64_t *map = sbatch_build_slot_map(options, n, A, ScalePermstruct, LUstruct, grid3d, stat);
			    batch_ws = sgetBatchFactorizeWorkspaceEx(
				nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info, 0);
			    sbatchDevResSetup(batch_ws, LUstruct, a, nnz_loc, map);
			    SUPERLU_FREE(map);
			    LUstruct->batch_dev = (void *) batch_ws;
			    LUstruct->batch_anorm = anorm;   /* for the wrapper's A-side setup */
			}
			if ( devres && !sbatchDevResAPrefilled(batch_ws) ) sbatchDevResRefill(batch_ws, a, nnz_loc);

			double setup_time = SuperLU_timer_() - tic;

			int maxLvl = log2i(grid3d->zscp.Np) + 1;

			tic = SuperLU_timer_();
			for (int ilvl = 0; ilvl < maxLvl; ++ilvl) {
			    if (!trf3Dpartition->myZeroTrIdxs[ilvl]) {
				sForest_t *sforest = trf3Dpartition->sForests[trf3Dpartition->myTreeIdxs[ilvl]];
				if (sforest)
					ssparseTreeFactorBatchGPU(batch_ws, sforest);
			     }
			}
			double factor_time = SuperLU_timer_() - tic;

			tic = SuperLU_timer_();
			if ( !(devres && Fact == SamePattern_SameRowPerm && sbatchDevResSolveReady(batch_ws)) )
			    scopyGPULUDataToHost(batch_ws, LUstruct, grid3d, SCT, options, stat);
			if ( !devres ) sfreeBatchFactorizeWorkspace(batch_ws);
			double transfer_time = SuperLU_timer_() - tic;
			double total_time = transfer_time + factor_time + setup_time;
#if ( PRNTlevel >= 1 )
			printf("Batch Setup time = %.4f (%.2f %% of total)\n", setup_time, 100 * setup_time / total_time);
			printf("Batch Factorization time = %.4f (%.2f %% of total)\n", factor_time, 100 * factor_time / total_time);
			printf("Transfer time = %.4f (%.2f %% of total)\n", transfer_time, 100 * transfer_time / total_time);
			printf("Total time = %.4f\n", total_time);
#endif
#else // no MAGMA
			// TODO: How should we handle this?
			ABORT("Fatal error: Batched mode requires magma support!\n");
#endif
	      	    } /* end else batchCount ... */

		    // print other stuff
		    // if (!grid3d->zscp.Iam)
		    // 	SCT_printSummary(grid, SCT);
		    reduceStat(FACT, stat, grid3d);
		} else /* gpu3dVersion==0, this is the old C code, with less GPU offload */
#endif /* matching ifdef GPU_ACC */
		{
  		    psgstrf3d(options, m, n, anorm, trf3Dpartition, SCT, LUstruct,
				  grid3d, stat, info);

		    // sDumpLblocks3D(nsupers, grid3d, LUstruct->Glu_persist, LUstruct->Llu);
		}
	    } // matching if not SolveOnly ... end Factorization

	    /* Now proceed with the Solve setup */
	    if (get_new3dsolve()){
		sbroadcastAncestor3d(trf3Dpartition, LUstruct, grid3d, SCT);
	    }

	    stat->utime[FACT] = SuperLU_timer_() - t;
	    tph[3] = SuperLU_timer_();

	    /*factorize in grid 1*/
	    // if(grid3d->zscp.Iam)
	    double tgather = SuperLU_timer_();
	    if(Solve3D==false){
		sgatherAllFactoredLU(trf3Dpartition, LUstruct, grid3d, SCT);
	    }
	    SCT->gatherLUtimer += SuperLU_timer_() - tgather;
	    /*print stats for bottom grid*/

		// Write LU to file
		int writeLU = 0;
		if (getenv("WRITELU"))
		{
			writeLU = atoi(getenv("WRITELU"));
		}

		if (writeLU)
		{
			if (!grid3d->zscp.Iam)
				swriteLUtoDisk(nsupers, LUstruct->Glu_persist->xsup, LUstruct);
		}

		int checkLU = 0;
		if (getenv("CHECKLU"))
		{
			checkLU = atoi(getenv("CHECKLU"));
		}

		if (checkLU)
		{
			if (!grid3d->zscp.Iam)
				scheckLUFromDisk(nsupers, LUstruct->Glu_persist->xsup, LUstruct);
		}

#if (PRNTlevel >= 1)
		if (!grid3d->zscp.Iam)
		{
			slu_SCT_print(grid, SCT);
			slu_SCT_print3D(grid3d, SCT);
		}
		slu_SCT_printComm3D(grid3d, SCT);

		/*print memory usage*/
		s3D_printMemUse(trf3Dpartition, LUstruct, grid3d);

		SCT->gatherLUtimer += SuperLU_timer_() - tgather;
		/*print stats for bottom grid*/
		/*print forest weight and costs*/
		printForestWeightCost(trf3Dpartition->sForests, SCT, grid3d);
		/*reduces stat from all the layers*/
#endif

		slu_SCT_free(SCT);

        } /* end if not Factored ... factor on all process layers */

	tph[4] = SuperLU_timer_();
	if (grid3d->zscp.Iam == 0 ) { // only process layer 0 ... print Factor stats
            if (!factored)
	    {
		if (options->PrintStat)
		{
		    int_t TinyPivots;
		    float for_lu, total, avg, loc_max;
		    float mem_stage[3];
		    struct { float val; int rank; } local_struct, global_struct;

		    MPI_Reduce( &stat->TinyPivots, &TinyPivots, 1, mpi_int_t,
		                MPI_SUM, 0, grid->comm );
		    stat->TinyPivots = TinyPivots;

		    /*-- Compute high watermark of all stages --*/
		    if (parSymbFact == TRUE)
		    {
			/* The memory used in the redistribution routine
			   includes the memory used for storing the symbolic
			   structure and the memory allocated for numerical
			   factorization */
			mem_stage[0] = (-flinfo); /* symbfact step */
			mem_stage[1] = (-dist_mem_use);      /* distribution step */
			loc_max = SUPERLU_MAX( mem_stage[0], mem_stage[1]);
			if (options->RowPerm != NO )
			    loc_max = SUPERLU_MAX(loc_max, GA_mem_use);
		    } else {
			mem_stage[0] = symb_mem_usage.total + GA_mem_use; /* symbfact step */
			mem_stage[1] = symb_mem_usage.for_lu + dist_mem_use + num_mem_usage.for_lu; /* distribution step */
			loc_max = SUPERLU_MAX(mem_stage[0], mem_stage[1] );
	            }

		    sQuerySpace_dist(n, LUstruct, grid, stat, &num_mem_usage);
		    mem_stage[2] = num_mem_usage.total;  /* numerical factorization step */

		    loc_max = SUPERLU_MAX(loc_max, mem_stage[2] ); /* local max of 3 stages */

		    local_struct.val = loc_max;
		    local_struct.rank = grid->iam;
		    MPI_Reduce( &local_struct, &global_struct, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, grid->comm );
		    int all_highmark_rank = global_struct.rank;
		    float all_highmark_mem = global_struct.val * 1e-6;

		    MPI_Reduce( &loc_max, &avg,
				   1, MPI_FLOAT, MPI_SUM, 0, grid->comm );
		    MPI_Reduce( &num_mem_usage.for_lu, &for_lu,
				   1, MPI_FLOAT, MPI_SUM, 0, grid->comm );
		    MPI_Reduce( &num_mem_usage.total, &total,
				   1, MPI_FLOAT, MPI_SUM, 0, grid->comm );

		    /*-- Compute memory usage of numerical factorization --*/
		    local_struct.val = num_mem_usage.for_lu;
		    MPI_Reduce(&local_struct, &global_struct, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, grid->comm);
		    int lu_max_rank = global_struct.rank;
		    float lu_max_mem = global_struct.val * 1e-6;

		    local_struct.val = stat->peak_buffer;
		    MPI_Reduce( &local_struct, &global_struct, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, grid->comm );
	            int buffer_peak_rank = global_struct.rank;
	            float buffer_peak = global_struct.val*1e-6;
		    if (iam == 0)
		    {
			printf("\n** Memory Usage **********************************\n");
			printf("** Total highmark (MB):\n"
			   "    Sum-of-all : %8.2f | Avg : %8.2f  | Max : %8.2f\n",
				   avg * 1e-6,
				   avg / grid->nprow / grid->npcol * 1e-6,
				   all_highmark_mem);
			printf("    Max at rank %d, different stages (MB):\n"
				   "\t. symbfact        %8.2f\n"
				   "\t. distribution    %8.2f\n"
				   "\t. numfact         %8.2f\n",
				   all_highmark_rank, mem_stage[0] * 1e-6, mem_stage[1] * 1e-6, mem_stage[2] * 1e-6);
			printf("** NUMfact space (MB): (sum-of-all-processes)\n"
				   "    L\\U :        %8.2f |  Total : %8.2f\n",
				for_lu * 1e-6, total * 1e-6);
			printf("\t. max at rank %d, max L+U memory (MB): %8.2f\n"
				   "\t. max at rank %d, peak buffer (MB):    %8.2f\n",
				   lu_max_rank, lu_max_mem,
				   buffer_peak_rank, buffer_peak);
			printf("**************************************************\n\n");
			printf("** number of Tiny Pivots: %8d\n\n", stat->TinyPivots);
			fflush(stdout);
		    }
		} /* end printing stats */

	    } /* end if !factored */
        } /* end if grid-0 ... print Factor stats */
	tph[5] = SuperLU_timer_();

	if(Solve3D){

            if ( options->Fact == DOFACT || options->Fact == SamePattern ) {
		/* Need to reset the solve's communication pattern,
	  	   because perm_r[] and/or perm_c[] is changed.    */
		if ( options->SolveInitialized == YES ) { /* Initialized before */
			sSolveFinalize(options, SOLVEstruct); /* Clean up structure */
			if (get_acc_solve()) psgstrs_delete_device_lsum_x(SOLVEstruct);
		}
	    }

	    if (get_new3dsolve()){

		if (options->DiagInv == YES && (Fact != FACTORED))
		{
#if defined(GPU_ACC) && defined(HAVE_MAGMA)
		    sBatchFactorize_Handle devres_ws = (sBatchFactorize_Handle) LUstruct->batch_dev;
		    int devres_solve = (devres_ws != NULL && get_acc_solve());
		    if ( devres_solve && Fact == SamePattern_SameRowPerm && sbatchDevResSolveReady(devres_ws) ) {
			/* Reuse step: factors are already on the device. */
			sbatchDevResSolveRefresh(devres_ws, LUstruct, getNsupers(n, LUstruct->Glu_persist),
						 grid->npcol, MYCOL(grid->iam, grid));
		    } else {
#endif
 		    psCompute_Diag_Inv(n, LUstruct, grid, stat, info);

		    // The following #ifdef GPU_ACC block frees and reallocates GPU data for trisolve. The data seems to be overwritten by psgstrf3d.
		    int_t nsupers = getNsupers(n, LUstruct->Glu_persist);
#if defined(GPU_ACC)
#if defined(HAVE_MAGMA)
		    if ( devres_solve && !sbatchDevResSolveReady(devres_ws) ) {
#ifdef U_BLOCK_PER_ROW_ROWDATA
			sbatchDevResSolveSetup(devres_ws, NULL, 0);   /* row-data U: device copy, no map */
#else
			/* Same marker limit as the slot map: with more U entries than
			   single precision counts exactly, the solve keeps the host path. */
			if ( LUstruct->Llu->Unzval_br_new_cnt <= ((int64_t) 1 << 24) ) {
			int64_t ucnt = 0;
			int64_t *umap = sbatch_build_umap(options, n, LUstruct, grid, stat, &ucnt);
			sbatchDevResSolveSetup(devres_ws, umap, ucnt);
			SUPERLU_FREE(umap);
			}
#endif
		    }
#endif

		    psconvertU(options, grid, LUstruct, stat, n);

		    // checkGPU(gpuFree(LUstruct->Llu->d_xsup));
		    // checkGPU(gpuFree(LUstruct->Llu->d_bcols_masked));
		    // checkGPU(gpuFree(LUstruct->Llu->d_LRtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_LBtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_URtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_UBtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lrowind_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lindval_loc_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lrowind_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lindval_loc_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lnzval_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Linv_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Uinv_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_ilsum));
		    // checkGPU(gpuFree(LUstruct->Llu->d_grid));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lnzval_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Linv_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Uinv_bc_dat));

		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_xsup, (n + 1) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_xsup, LUstruct->Glu_persist->xsup, (n + 1) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc( (void**)&LUstruct->Llu->d_bcols_masked, LUstruct->Llu->nbcol_masked * sizeof(int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_bcols_masked, LUstruct->Llu->bcols_masked, LUstruct->Llu->nbcol_masked * sizeof(int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_LRtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_LBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_URtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_UBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_LRtree_ptr, LUstruct->Llu->LRtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_LBtree_ptr, LUstruct->Llu->LBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_URtree_ptr, LUstruct->Llu->URtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_UBtree_ptr, LUstruct->Llu->UBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lrowind_bc_dat, (LUstruct->Llu->Lrowind_bc_cnt) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lrowind_bc_dat, LUstruct->Llu->Lrowind_bc_dat, (LUstruct->Llu->Lrowind_bc_cnt) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lindval_loc_bc_dat, (LUstruct->Llu->Lindval_loc_bc_cnt) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lindval_loc_bc_dat, LUstruct->Llu->Lindval_loc_bc_dat, (LUstruct->Llu->Lindval_loc_bc_cnt) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lrowind_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lrowind_bc_offset, LUstruct->Llu->Lrowind_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lindval_loc_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lindval_loc_bc_offset, LUstruct->Llu->Lindval_loc_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lnzval_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lnzval_bc_offset, LUstruct->Llu->Lnzval_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Linv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Linv_bc_offset, LUstruct->Llu->Linv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Uinv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Uinv_bc_offset, LUstruct->Llu->Uinv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_ilsum, (CEILING(nsupers, grid->nprow) + 1) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_ilsum, LUstruct->Llu->ilsum, (CEILING(nsupers, grid->nprow) + 1) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lnzval_bc_dat, (LUstruct->Llu->Lnzval_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Linv_bc_dat, (LUstruct->Llu->Linv_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Uinv_bc_dat, (LUstruct->Llu->Uinv_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc( (void**)&LUstruct->Llu->d_grid, sizeof(gridinfo_t)));
    		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_grid, grid, sizeof(gridinfo_t),                    gpuMemcpyHostToDevice));
#endif

                   if (get_acc_solve()){
#ifdef GPU_ACC
			checkGPU(gpuMemcpy(LUstruct->Llu->d_Linv_bc_dat, LUstruct->Llu->Linv_bc_dat,
			   (LUstruct->Llu->Linv_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
			checkGPU(gpuMemcpy(LUstruct->Llu->d_Uinv_bc_dat, LUstruct->Llu->Uinv_bc_dat,
			   (LUstruct->Llu->Uinv_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
			checkGPU(gpuMemcpy(LUstruct->Llu->d_Lnzval_bc_dat, LUstruct->Llu->Lnzval_bc_dat,
			   (LUstruct->Llu->Lnzval_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
#endif
                   }
#if defined(GPU_ACC) && defined(HAVE_MAGMA)
		    } /* end else: host path */
#endif
		}
	    } /* end if (get_new3dsolve()) */
	} else { /* else if(Solve3D) */

	    if (grid3d->zscp.Iam == 0){  /* on 2D grid-0 */

		if ( options->Fact == DOFACT || options->Fact == SamePattern ) {
	  	    /* Need to reset the solve's communication pattern,
		       because perm_r[] and/or perm_c[] is changed.    */
		    if ( options->SolveInitialized == YES ) { /* Initialized before */
			sSolveFinalize(options, SOLVEstruct); /* Clean up structure */
			if (get_acc_solve()) psgstrs_delete_device_lsum_x(SOLVEstruct);
		    }
		}

#if (defined(GPU_ACC))
		if (options->DiagInv == NO && get_acc_solve())
		{
		    if (iam == 0)
		    {
			printf("!!WARNING: GPU trisolve requires setting options->DiagInv==YES\n");
			printf("           otherwise, use CPU trisolve\n");
			fflush(stdout);
		    }
		    // exit(0);  // Sherry: need to return an error flag
		}
#endif

		if (options->DiagInv == YES && (Fact != FACTORED))
		{
		    psCompute_Diag_Inv(n, LUstruct, grid, stat, info);

		    // The following #ifdef GPU_ACC block frees and reallocates GPU data for trisolve. The data seems to be overwritten by psgstrf3d.
		    int_t nsupers = getNsupers(n, LUstruct->Glu_persist);
#ifdef GPU_ACC

		    psconvertU(options, grid, LUstruct, stat, n);

		    // checkGPU(gpuFree(LUstruct->Llu->d_xsup));
		    // checkGPU(gpuFree(LUstruct->Llu->d_bcols_masked));
		    // checkGPU(gpuFree(LUstruct->Llu->d_LRtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_LBtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_URtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_UBtree_ptr));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lrowind_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lindval_loc_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lrowind_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lindval_loc_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lnzval_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Linv_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Uinv_bc_offset));
		    // checkGPU(gpuFree(LUstruct->Llu->d_ilsum));
		    // checkGPU(gpuFree(LUstruct->Llu->d_grid));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Lnzval_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Linv_bc_dat));
		    // checkGPU(gpuFree(LUstruct->Llu->d_Uinv_bc_dat));

		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_xsup, (n + 1) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_xsup, LUstruct->Glu_persist->xsup, (n + 1) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc( (void**)&LUstruct->Llu->d_bcols_masked, LUstruct->Llu->nbcol_masked * sizeof(int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_bcols_masked, LUstruct->Llu->bcols_masked, LUstruct->Llu->nbcol_masked * sizeof(int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_LRtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_LBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_URtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_UBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_LRtree_ptr, LUstruct->Llu->LRtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_LBtree_ptr, LUstruct->Llu->LBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_URtree_ptr, LUstruct->Llu->URtree_ptr, CEILING(nsupers, grid->nprow) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_UBtree_ptr, LUstruct->Llu->UBtree_ptr, CEILING(nsupers, grid->npcol) * sizeof(C_Tree), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lrowind_bc_dat, (LUstruct->Llu->Lrowind_bc_cnt) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lrowind_bc_dat, LUstruct->Llu->Lrowind_bc_dat, (LUstruct->Llu->Lrowind_bc_cnt) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lindval_loc_bc_dat, (LUstruct->Llu->Lindval_loc_bc_cnt) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lindval_loc_bc_dat, LUstruct->Llu->Lindval_loc_bc_dat, (LUstruct->Llu->Lindval_loc_bc_cnt) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lrowind_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lrowind_bc_offset, LUstruct->Llu->Lrowind_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lindval_loc_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lindval_loc_bc_offset, LUstruct->Llu->Lindval_loc_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lnzval_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Lnzval_bc_offset, LUstruct->Llu->Lnzval_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Linv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Linv_bc_offset, LUstruct->Llu->Linv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Uinv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_Uinv_bc_offset, LUstruct->Llu->Uinv_bc_offset, CEILING(nsupers, grid->npcol) * sizeof(long int), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_ilsum, (CEILING(nsupers, grid->nprow) + 1) * sizeof(int_t)));
		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_ilsum, LUstruct->Llu->ilsum, (CEILING(nsupers, grid->nprow) + 1) * sizeof(int_t), gpuMemcpyHostToDevice));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Lnzval_bc_dat, (LUstruct->Llu->Lnzval_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Linv_bc_dat, (LUstruct->Llu->Linv_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc((void **)&LUstruct->Llu->d_Uinv_bc_dat, (LUstruct->Llu->Uinv_bc_cnt) * sizeof(float)));
		    // checkGPU(gpuMalloc( (void**)&LUstruct->Llu->d_grid, sizeof(gridinfo_t)));
    		    // checkGPU(gpuMemcpy(LUstruct->Llu->d_grid, grid, sizeof(gridinfo_t),                    gpuMemcpyHostToDevice));
#endif

                    if (get_acc_solve()){
#ifdef GPU_ACC
		        checkGPU(gpuMemcpy(LUstruct->Llu->d_Linv_bc_dat, LUstruct->Llu->Linv_bc_dat,
				   (LUstruct->Llu->Linv_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
			checkGPU(gpuMemcpy(LUstruct->Llu->d_Uinv_bc_dat, LUstruct->Llu->Uinv_bc_dat,
				   (LUstruct->Llu->Uinv_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
			checkGPU(gpuMemcpy(LUstruct->Llu->d_Lnzval_bc_dat, LUstruct->Llu->Lnzval_bc_dat,
				   (LUstruct->Llu->Lnzval_bc_cnt) * sizeof(float), gpuMemcpyHostToDevice));
#endif
                    }
		}
	    } /* end 2D grid-0 */
	} /* end else not (Solve3D) */

	/* ------------------------------------------------------------
	   Compute the solution matrix X.
	   ------------------------------------------------------------ */
	tph[6] = SuperLU_timer_();
	if ((nrhs > 0) && (*info == 0))
	{
	    if (options->GPURES == YES &&
		(!Solve3D || !get_new3dsolve() || !get_new3dsolvetreecomm() ||
		 options->IterRefine)) {
		ABORT("GPURES psgssvx3d path currently assumes Solve3D, NEW3DSOLVE=1, NEW3DSOLVETREECOMM=1, and NOREFINE.");
	    }
	    if (options->SolveInitialized == NO){
	        if (get_acc_solve()){
	            if (get_new3dsolve() && Solve3D==true){
		        psgstrs_init_device_lsum_x(options, n, m_loc, nrhs, grid,LUstruct, SOLVEstruct,trf3Dpartition->supernodeMask);
	            }else{
		        int* supernodeMask = int32Malloc_dist(nsupers);
		        for(int ii=0; ii<nsupers; ii++)
			supernodeMask[ii]=1;
		        psgstrs_init_device_lsum_x(options, n, m_loc, nrhs, grid,LUstruct, SOLVEstruct,supernodeMask);
		        SUPERLU_FREE(supernodeMask);
	            }
	        }
            }

	    stat->utime[SOLVE] = 0.0;
	    if(Solve3D){

		// if (!(b_work = floatMalloc_dist(n)))
		// 	ABORT("Malloc fails for b_work[]");
		if (options->GPURES == YES) {
#ifdef GPU_ACC
		    ldx = ldb;
		    {   /* device X kept across solves */
			size_t need = (size_t)ldx * (size_t)nrhs;
			if ( SOLVEstruct->d_Xgpures == NULL || SOLVEstruct->d_Xgpures_len < need ) {
			    if ( SOLVEstruct->d_Xgpures ) checkGPU(gpuFree(SOLVEstruct->d_Xgpures));
			    checkGPU(gpuMalloc((void**)&SOLVEstruct->d_Xgpures, sizeof(float) * need));
			    SOLVEstruct->d_Xgpures_len = need;
			}
			X = SOLVEstruct->d_Xgpures;
		    }
		    sscale_and_copy_rhs_wrap(B, ldb, X, ldx, m_loc, nrhs,
					     fst_row, notran, rowequ, colequ,
					     ScalePermstruct);
#else
		    ABORT("GPURES requires GPU_ACC in psgssvx3d().");
#endif
		} else {
		/* ------------------------------------------------------
		   Scale the right-hand side if equilibration was performed
		   ------------------------------------------------------*/
		if (notran)
		{
		    if (rowequ)
		    {
		        b_col = B;
				for (j = 0; j < nrhs; ++j)
				{
					irow = fst_row;
					for (i = 0; i < m_loc; ++i)
					{
					b_col[i] *= R[irow];
					++irow;
					}
					b_col += ldb;
				}
		    }
		}
		else if (colequ)
		{
		    b_col = B;
		    for (j = 0; j < nrhs; ++j)
		    {
			irow = fst_row;
			for (i = 0; i < m_loc; ++i)
			{
			    b_col[i] *= C[irow];
			    ++irow;
			}
			b_col += ldb;
		    }
		}

		/* Save a copy of the right-hand side. */
		ldx = ldb;
		if (!(X = floatMalloc_dist(((size_t)ldx) * nrhs)))
			ABORT("Malloc fails for X[]");
		x_col = X;
		b_col = B;
		for (j = 0; j < nrhs; ++j)
		{
		    for (i = 0; i < m_loc; ++i)
			x_col[i] = b_col[i];
		    x_col += ldx;
		    b_col += ldb;
		}
		}

		/* ------------------------------------------------------
		   Solve the linear system.
		   ------------------------------------------------------*/

		if (options->SolveInitialized == NO)
		    /* First time */
		    /* Inside this routine, SolveInitialized is set to YES.
		       For repeated call to psgssvx3d(), no need to re-initialilze
		       the Solve data & communication structures, unless a new
		       factorization with Fact == DOFACT or SamePattern is asked for. */
		{
		    sSolveInit(options, A, perm_r, perm_c, nrhs, n, LUstruct,
					grid, SOLVEstruct, ScalePermstruct);
		}
		if (get_new3dsolve()){
		    psgstrs3d_newsolve (options, n, LUstruct,ScalePermstruct, trf3Dpartition, grid3d, X,
				m_loc, fst_row, ldb, nrhs,SOLVEstruct, stat, info);
		}else{
		    psgstrs3d (options, n, LUstruct,ScalePermstruct, trf3Dpartition, grid3d, X,
				m_loc, fst_row, ldb, nrhs,SOLVEstruct, stat, info);
		}

		if (options->IterRefine)
		{
		    /* Improve the solution by iterative refinement. */
		    int_t *it, *colind_gsmv = SOLVEstruct->A_colind_gsmv;
		    sSOLVEstruct_t *SOLVEstruct1; /* Used by refinement */

		    t = SuperLU_timer_ ();
		    if (options->RefineInitialized == NO || Fact == DOFACT) {
			/* All these cases need to re-initialize gsmv structure */
			if (options->RefineInitialized)
			    psgsmv_finalize (SOLVEstruct->gsmv_comm);
			psgsmv_init (A, SOLVEstruct->row_to_proc, grid,
					SOLVEstruct->gsmv_comm);

			/* Save a copy of the transformed local col indices
			   in colind_gsmv[]. */
			if (colind_gsmv) SUPERLU_FREE (colind_gsmv);
			if (!(it = intMalloc_dist (nnz_loc)))
				ABORT ("Malloc fails for colind_gsmv[]");
			colind_gsmv = SOLVEstruct->A_colind_gsmv = it;
			for (i = 0; i < nnz_loc; ++i) colind_gsmv[i] = colind[i];
			options->RefineInitialized = YES;
		    }
		    else if (Fact == SamePattern || Fact == SamePattern_SameRowPerm) {
		        float at;
			int_t k, jcol, p;
			/* Swap to beginning the part of A corresponding to the
		   	   local part of X, as was done in psgsmv_init() */
			for (i = 0; i < m_loc; ++i) { /* Loop through each row */
			    k = rowptr[i];
			    for (j = rowptr[i]; j < rowptr[i + 1]; ++j)
			    {
				jcol = colind[j];
				p = SOLVEstruct->row_to_proc[jcol];
				if (p == iam)
				{	/* Local */
				    at = a[k];
				    a[k] = a[j];
				    a[j] = at;
				    ++k;
				}
			    }
			}

			/* Re-use the local col indices of A obtained from the
			   previous call to psgsmv_init() */
			    for (i = 0; i < nnz_loc; ++i)
				colind[i] = colind_gsmv[i];
		    } /* end else if */

		    if (nrhs == 1)
		    {	/* Use the existing solve structure */
			SOLVEstruct1 = SOLVEstruct;
		    }
		    else {
			/* For nrhs > 1, since refinement is performed for RHS
			   one at a time, the communication structure for psgstrs
			   is different than the solve with nrhs RHS.
			   So we use SOLVEstruct1 for the refinement step.
			*/
			if (!(SOLVEstruct1 = (sSOLVEstruct_t *)
			   		   SUPERLU_MALLOC(sizeof(sSOLVEstruct_t))))
			    ABORT ("Malloc fails for SOLVEstruct1");
  			/* Copy the same stuff */
			SOLVEstruct1->row_to_proc = SOLVEstruct->row_to_proc;
			SOLVEstruct1->inv_perm_c = SOLVEstruct->inv_perm_c;
			SOLVEstruct1->num_diag_procs = SOLVEstruct->num_diag_procs;
			SOLVEstruct1->diag_procs = SOLVEstruct->diag_procs;
			SOLVEstruct1->diag_len = SOLVEstruct->diag_len;
			SOLVEstruct1->gsmv_comm = SOLVEstruct->gsmv_comm;
			SOLVEstruct1->A_colind_gsmv = SOLVEstruct->A_colind_gsmv;

			/* Initialize the *gstrs_comm for 1 RHS. */
			if (!(SOLVEstruct1->gstrs_comm = (pxgstrs_comm_t *)
			           SUPERLU_MALLOC (sizeof (pxgstrs_comm_t))))
			    ABORT ("Malloc fails for gstrs_comm[]");
			psgstrs_init (n, m_loc, 1, fst_row, perm_r, perm_c, grid,
					LUstruct->Glu_persist, SOLVEstruct1);
			if (get_acc_solve()){
			    int_t nsupers = getNsupers(n, LUstruct->Glu_persist);
			    psgstrs_init_device_lsum_x(options, n, m_loc, 1, grid,LUstruct, SOLVEstruct1,trf3Dpartition->supernodeMask);
			}
		    }

		    psgsrfs3d (options, n, A, anorm, LUstruct, ScalePermstruct, grid3d, trf3Dpartition,
				B, ldb, X, ldx, nrhs, SOLVEstruct1, berr, stat, info);

		    /* Deallocate the storage associated with SOLVEstruct1 */
		    if (nrhs > 1)
		    {
			if (get_acc_solve()) psgstrs_delete_device_lsum_x(SOLVEstruct1);
			pxgstrs_finalize (SOLVEstruct1->gstrs_comm);
			SUPERLU_FREE (SOLVEstruct1);
		    }

		    stat->utime[REFINE] = SuperLU_timer_ () - t;
		} /* end IterRefine */
	    }else{ /* not Solve3D */

		if (grid3d->zscp.Iam == 0){  /* on 2D grid-0 */

		/* ------------------------------------------------------
		   Scale the right-hand side if equilibration was performed
		   ------------------------------------------------------*/
		if (notran)
		{
		    if (rowequ)
		    {
				b_col = B;
				for (j = 0; j < nrhs; ++j)
				{
					irow = fst_row;
					for (i = 0; i < m_loc; ++i)
					{
					b_col[i] *= R[irow];
					++irow;
					}
					b_col += ldb;
				}
		    }
		}
		else if (colequ)
		{
		    b_col = B;
		    for (j = 0; j < nrhs; ++j)
		    {
			irow = fst_row;
			for (i = 0; i < m_loc; ++i)
			{
		   	    b_col[i] *= C[irow];
			    ++irow;
			}
			b_col += ldb;
		    }
		}

		/* Save a copy of the right-hand side. */
		ldx = ldb;
		if (!(X = floatMalloc_dist(((size_t)ldx) * nrhs)))
			ABORT("Malloc fails for X[]");
		x_col = X;
		b_col = B;
		for (j = 0; j < nrhs; ++j)
		{
		    for (i = 0; i < m_loc; ++i)
			x_col[i] = b_col[i];
		    x_col += ldx;
		    b_col += ldb;
		}

		/* ------------------------------------------------------
		   Solve the linear system.
		   ------------------------------------------------------*/
		if (options->SolveInitialized == NO)
		    /* First time */
		    /* Inside this routine, SolveInitialized is set to YES.
			For repeated call to psgssvx3d(), no need to re-initialilze
			the Solve data & communication structures, unless a new
			factorization with Fact == DOFACT or SamePattern is asked for. */
		{
		    sSolveInit(options, A, perm_r, perm_c, nrhs, n, LUstruct,
					grid, SOLVEstruct,ScalePermstruct);
		}
		psgstrs(options, n, LUstruct, ScalePermstruct, grid, X, m_loc,
			fst_row, ldb, nrhs, SOLVEstruct, stat, info);

		/* ------------------------------------------------------------
		   Use iterative refinement to improve the computed solution and
		   compute error bounds and backward error estimates for it.
		------------------------------------------------------------ */
		if (options->IterRefine)
		{
		    /* Improve the solution by iterative refinement. */
		    int_t *it, *colind_gsmv = SOLVEstruct->A_colind_gsmv;
		    sSOLVEstruct_t *SOLVEstruct1; /* Used by refinement */

		    t = SuperLU_timer_ ();
		    if (options->RefineInitialized == NO || Fact == DOFACT) {
			/* All these cases need to re-initialize gsmv structure */
			if (options->RefineInitialized)
			    psgsmv_finalize (SOLVEstruct->gsmv_comm);
			psgsmv_init (A, SOLVEstruct->row_to_proc, grid,
					SOLVEstruct->gsmv_comm);

			/* Save a copy of the transformed local col indices
			   in colind_gsmv[]. */
			if (colind_gsmv) SUPERLU_FREE (colind_gsmv);
			if (!(it = intMalloc_dist (nnz_loc)))
			    ABORT ("Malloc fails for colind_gsmv[]");
			colind_gsmv = SOLVEstruct->A_colind_gsmv = it;
			for (i = 0; i < nnz_loc; ++i) colind_gsmv[i] = colind[i];
			options->RefineInitialized = YES;
		    }
		    else if (Fact == SamePattern || Fact == SamePattern_SameRowPerm) {
			float at;
			int_t k, jcol, p;

			/* Swap to beginning the part of A corresponding to the
			   local part of X, as was done in psgsmv_init() */
			for (i = 0; i < m_loc; ++i) { /* Loop through each row */
			    k = rowptr[i];
			    for (j = rowptr[i]; j < rowptr[i + 1]; ++j)
			    {
				jcol = colind[j];
				p = SOLVEstruct->row_to_proc[jcol];
				if (p == iam)
				{	/* Local */
			    	    at = a[k];
				    a[k] = a[j];
				    a[j] = at;
				    ++k;
				}
			    }
			}

			/* Re-use the local col indices of A obtained from the
			   previous call to psgsmv_init() */
			for (i = 0; i < nnz_loc; ++i)
				colind[i] = colind_gsmv[i];
		    } /* end else */

		    if (nrhs == 1)
		    {	/* Use the existing solve structure */
			SOLVEstruct1 = SOLVEstruct;
		    }
		    else {
			/* For nrhs > 1, since refinement is performed for RHS
			   one at a time, the communication structure for psgstrs
			   is different than the solve with nrhs RHS.
			   So we use SOLVEstruct1 for the refinement step.
			*/
			if (!(SOLVEstruct1 = (sSOLVEstruct_t *)
					   SUPERLU_MALLOC(sizeof(sSOLVEstruct_t))))
				ABORT ("Malloc fails for SOLVEstruct1");
			/* Copy the same stuff */
			SOLVEstruct1->row_to_proc = SOLVEstruct->row_to_proc;
			SOLVEstruct1->inv_perm_c = SOLVEstruct->inv_perm_c;
			SOLVEstruct1->num_diag_procs = SOLVEstruct->num_diag_procs;
			SOLVEstruct1->diag_procs = SOLVEstruct->diag_procs;
			SOLVEstruct1->diag_len = SOLVEstruct->diag_len;
			SOLVEstruct1->gsmv_comm = SOLVEstruct->gsmv_comm;
			SOLVEstruct1->A_colind_gsmv = SOLVEstruct->A_colind_gsmv;

			/* Initialize the *gstrs_comm for 1 RHS. */
			if (!(SOLVEstruct1->gstrs_comm = (pxgstrs_comm_t *)
					SUPERLU_MALLOC (sizeof (pxgstrs_comm_t))))
				ABORT ("Malloc fails for gstrs_comm[]");
			psgstrs_init (n, m_loc, 1, fst_row, perm_r, perm_c, grid,
					LUstruct->Glu_persist, SOLVEstruct1);
			if (get_acc_solve()){
			    int_t nsupers = getNsupers(n, LUstruct->Glu_persist);
			    int* supernodeMask = int32Malloc_dist(nsupers);
			    for(int ii=0; ii<nsupers; ii++)
				supernodeMask[ii]=1;
			    psgstrs_init_device_lsum_x(options, n, m_loc, 1, grid,LUstruct, SOLVEstruct1,supernodeMask);
			    SUPERLU_FREE(supernodeMask);
			}
		    } /* end else */

		    psgsrfs (options, n, A, anorm, LUstruct, ScalePermstruct, grid,
				B, ldb, X, ldx, nrhs, SOLVEstruct1, berr, stat, info);

		    /* Deallocate the storage associated with SOLVEstruct1 */
		    if (nrhs > 1)
		    {
			if (get_acc_solve()) psgstrs_delete_device_lsum_x(SOLVEstruct1);
			pxgstrs_finalize (SOLVEstruct1->gstrs_comm);
			SUPERLU_FREE (SOLVEstruct1);
		    }

		    stat->utime[REFINE] = SuperLU_timer_ () - t;
		} /* end IterRefine */
	    } /* end on 2D grid-0 */
	} /* end 2D solve */

	if (grid3d->zscp.Iam == 0)  /* on 2D grid-0 */
	{
	    /* Permute the solution matrix B <= Pc'*X. */
	    if (options->GPURES == YES) {
#ifdef GPU_ACC
		psPermute_Dense_Matrix_gpu_wrap(fst_row, m_loc, n,
						 X, ldx, B, ldb, nrhs,
						 grid, SOLVEstruct);
		sundo_equilibration_rhs_wrap(B, ldb, m_loc, nrhs, fst_row,
					     notran, rowequ, colequ,
					     ScalePermstruct);
#else
		ABORT("GPURES requires GPU_ACC in psgssvx3d().");
#endif
	    } else {
			psPermute_Dense_Matrix (fst_row, m_loc, SOLVEstruct->row_to_proc,
					SOLVEstruct->inv_perm_c,
					X, ldx, B, ldb, nrhs, grid);
	#if ( DEBUGlevel>=2 )
			printf ("\n (%d) .. After psPermute_Dense_Matrix(): b =\n", iam);
			for (i = 0; i < m_loc; ++i)
				printf ("\t(%d)\t%4d\t%.10f\n", iam, i + fst_row, B[i]);
	#endif
			/* Transform the solution matrix X to a solution of the original
			system before the equilibration. */
			if (notran)
			{
				if (colequ)
				{
					b_col = B;
					for (j = 0; j < nrhs; ++j)
					{
					irow = fst_row;
					for (i = 0; i < m_loc; ++i)
					{
						b_col[i] *= C[irow];
						++irow;
					}
					b_col += ldb;
					}
				}
			}
			else if (rowequ)
			{
			b_col = B;
			for (j = 0; j < nrhs; ++j)
				{
				irow = fst_row;
				for (i = 0; i < m_loc; ++i)
				{
				b_col[i] *= R[irow];
				++irow;
				}
				b_col += ldb;
			}
			}
	    }

	    // SUPERLU_FREE (b_work);
	}

	if (grid3d->zscp.Iam == 0 || Solve3D) {
	    if (options->GPURES == YES) {
#ifdef GPU_ACC
		/* X is SOLVEstruct->d_Xgpures, released with the solve structure */
#else
		ABORT("GPURES requires GPU_ACC in psgssvx3d().");
#endif
	    } else {
		SUPERLU_FREE (X);
	    }
	}

    } /* end if nrhs > 0 and factor successful */

#if ( PRNTlevel>=1 )
	if (!grid3d->iam) {
	    printf (".. DiagScale = %d\n", ScalePermstruct->DiagScale);
        }
#endif


	if ( grid3d->zscp.Iam == 0 ) { // only process layer 0
	    /* Deallocate R and/or C if it was not used. */
	    if (Equil && Fact != SamePattern_SameRowPerm)
	    {
		switch (ScalePermstruct->DiagScale) {
		    case NOEQUIL:
			SUPERLU_FREE (R);
			SUPERLU_FREE (C);
#ifdef GPU_ACC
			if (get_acc_solve()) {
			    checkGPU(gpuFree(ScalePermstruct->d_R));
			    checkGPU(gpuFree(ScalePermstruct->d_C));
			}
#endif
			break;
		    case ROW:
			SUPERLU_FREE (C);
#ifdef GPU_ACC
			if (get_acc_solve())
			    checkGPU(gpuFree(ScalePermstruct->d_C));
#endif
			break;
		    case COL:
			SUPERLU_FREE (R);
#ifdef GPU_ACC
			if (get_acc_solve())
			    checkGPU(gpuFree(ScalePermstruct->d_R));
#endif
			break;
	            default: break;
		}
	    }

#if 0
	    if (!factored && Fact != SamePattern_SameRowPerm && !parSymbFact)
	        Destroy_CompCol_Permuted_dist (&GAC);
#endif

	} /* process layer 0 done solve */

	/* Scatter the solution from 2D grid-0 to 3D grid */
	if (nrhs > 0)
		sScatter_B3d(options, A3d, grid3d);

#if defined(GPU_ACC) && defined(HAVE_MAGMA)
	/* batched interface, GPU-resident, one process, per-level launches: the
	   maps of the fast solve path (built once per pattern, after the first
	   solve; X and the solver's x are free to be clobbered here) */
	if ( nrhs > 0 && *info == 0 && options->GPURES == YES && LUstruct->batch_dev != NULL &&
	     SOLVEstruct->fast_xlen == 0 && options->IterRefine == NOREFINE &&
	     grid3d->npdep == 1 && grid->nprow * grid->npcol == 1 && Solve3D &&
	     get_new3dsolve() && get_acc_solve() && get_solve_levels() && LUstruct->Llu->nlevels > 0 &&
	     ScalePermstruct->DiagScale == NOEQUIL )
	    sbatch_build_fast_solve_maps(options, n, m_loc, fst_row, nrhs, LUstruct, ScalePermstruct, SOLVEstruct, grid, X, ldx);
#endif

	B = A3d->B3d;		 // B is now assigned back to B3d on return
	A->Store = Astore3d; // restore Astore to 3D

    tph[7] = SuperLU_timer_();
    /* Phase times of this call, on process 0 with PrintStat only.  A phase
       that the call skipped (FACTORED, nrhs = 0) has no mark: give it the
       previous one, i.e. a zero time. */
    for (int ii = 1; ii < 7; ++ii) if (tph[ii] == 0.0) tph[ii] = tph[ii-1];
    if ( options->PrintStat == YES && grid3d->iam == 0 )
    printf("[psgssvx3d] phases ms: gather %.2f  entry->colperm %.2f  colind-perm %.2f  dist+factor %.2f  stats-print %.2f  solve-setup %.2f  solve-block %.2f  total %.2f\n",
           1e3*(tph[0]-tph_in), 1e3*(tph[1]-tph[0]), 1e3*(tph[2]-tph[1]), 1e3*(tph[3]-tph[2]), 1e3*(tph[5]-tph[4]), 1e3*(tph[6]-tph[5]), 1e3*(tph[7]-tph[6]), 1e3*(tph[7]-tph_in));
#if (DEBUGlevel >= 1)
	CHECK_MALLOC(iam, "Exit psgssvx3d()");
#endif
}
