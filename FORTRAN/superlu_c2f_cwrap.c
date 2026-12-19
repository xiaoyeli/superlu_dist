/*! @file 
 * \brief C interface functions for the Fortran90 wrapper.
 *
 * <pre>
 * -- Distributed SuperLU routine (version 9.0) --
 * Lawrence Berkeley National Lab, Univ. of California Berkeley.
 * October 2012
 * April 5, 2015
 * May 12, 2021
 */

#include "superlu_cdefs.h"
#include "superlu_FCnames.h"


/* kind of integer to hold a pointer.
   Be sure to be consistent with that in superlupara.f90 */
#if 0
typedef int fptr;  /* 32-bit */
#else
typedef long long int fptr;  /* 64-bit */
#endif

/* functions that create memory for a struct and return a handle */

void f_ccreate_ScalePerm_handle(fptr *handle)
{
   *handle = (fptr) SUPERLU_MALLOC(sizeof(cScalePermstruct_t));
}

void f_ccreate_LUstruct_handle(fptr *handle)
{
   *handle = (fptr) SUPERLU_MALLOC(sizeof(cLUstruct_t));
}

void f_ccreate_SOLVEstruct_handle(fptr *handle)
{
   *handle = (fptr) SUPERLU_MALLOC(sizeof(cSOLVEstruct_t));
}

/* wrappers for SuperLU functions */

void f_cScalePermstructInit(int *m, int *n, fptr *ScalePermstruct)
{
   cScalePermstructInit(*m, *n, (cScalePermstruct_t *) *ScalePermstruct);
}

void f_cScalePermstructFree(fptr *ScalePermstruct)
{
   cScalePermstructFree((cScalePermstruct_t *) *ScalePermstruct);
}

void f_cLUstructInit(int *m, int *n, fptr *LUstruct)
{
   extern void cLUstructInit(const int_t, cLUstruct_t *);

   cLUstructInit(*m, (cLUstruct_t *) *LUstruct);
}

void f_cLUstructFree(fptr *LUstruct)
{
   extern void cLUstructFree(cLUstruct_t *);

   cLUstructFree((cLUstruct_t *) *LUstruct);
}

void f_cDestroy_LU_SOLVE_struct(fptr *options, int *n, fptr *grid,
                               fptr *LUstruct, fptr *SOLVEstruct)
{
    superlu_dist_options_t *opt = (superlu_dist_options_t *) *options;
    cDestroy_LU(*n, (gridinfo_t *) *grid, (cLUstruct_t *) *LUstruct);
    cLUstructFree((cLUstruct_t *) *LUstruct);
    if ( opt->SolveInitialized ) {
        cSolveFinalize(opt, (cSOLVEstruct_t *) *SOLVEstruct);
    }
}

void f_cDestroy_LU_SOLVE_struct_3d(fptr *options, int *n, fptr *grid,
		                  fptr *LUstruct, fptr *SOLVEstruct)
{
    gridinfo3d_t *grid3d = (gridinfo3d_t *) *grid;
    superlu_dist_options_t *opt = (superlu_dist_options_t *) *options;
    cLUstruct_t *LUstruct_ptr = (cLUstruct_t *) *LUstruct;
    
    if ( grid3d->zscp.Iam == 0 ) { // process layer 0
	cDestroy_LU(*n, &(grid3d->grid2d), LUstruct_ptr);
    	cSolveFinalize(opt, (cSOLVEstruct_t *) *SOLVEstruct);
    } else { // process layers not equal 0
        cDeAllocLlu_3d(*n, LUstruct_ptr, grid3d);
        cDeAllocGlu_3d(LUstruct_ptr);
    }
    
    cLUstructFree(LUstruct_ptr);
}

void f_cDestroy_A3d_gathered_on_2d(fptr *SOLVEstruct, fptr *grid3d)
{
    cDestroy_A3d_gathered_on_2d((cSOLVEstruct_t *) *SOLVEstruct,
                                      (gridinfo3d_t *) *grid3d);
}


void f_cCreate_CompRowLoc_Mat_dist(fptr *A, int *m, int *n, int *nnz_loc,
				   int *m_loc, int *fst_row, complex *nzval,
				   int_t *colind, int_t *rowptr, int *stype,
				   int *dtype, int *mtype)
{
#if 1
    complex *C_nzval = nzval;
    int_t *C_colind = colind;
    int_t *C_rowptr = rowptr;
#else
    /* make a copy of matrix A that is internal to the C side */
    complex *C_nzval = complexMalloc_dist(*nnz_loc);
    int_t *C_colind = intMalloc_dist(*nnz_loc);
    int_t *C_rowptr = intMalloc_dist(*m_loc + 1);
    int i;
    
    for (i = 0; i < *nnz_loc; ++i) {
        C_nzval[i] = nzval[i];
        C_colind[i] = colind[i];
    }
    for (i = 0; i <= *m_loc; ++i) {
        C_rowptr[i] = rowptr[i];
    }
#endif

    cCreate_CompRowLoc_Matrix_dist((SuperMatrix *) *A, *m, *n, *nnz_loc, *m_loc,
                                  *fst_row, C_nzval, C_colind, C_rowptr,
                                  (Stype_t) *stype, (Dtype_t) *dtype,
                                  (Mtype_t) *mtype);
}

void f_cSolveFinalize(fptr *options, fptr *SOLVEstruct)
{
   cSolveFinalize((superlu_dist_options_t *) *options,
                  (cSOLVEstruct_t *) *SOLVEstruct);
}

void f_pcgssvx(fptr *options, fptr *A, fptr *ScalePermstruct, complex *B,
               int *ldb, int *nrhs, fptr *grid, fptr *LUstruct,
               fptr *SOLVEstruct, float *berr, fptr *stat, int *info)
{
    pcgssvx((superlu_dist_options_t *) *options, (SuperMatrix *) *A,
	    (cScalePermstruct_t *) *ScalePermstruct, B, *ldb, *nrhs,
	    (gridinfo_t *) *grid, (cLUstruct_t *) *LUstruct,
	    (cSOLVEstruct_t *) *SOLVEstruct, berr,
	    (SuperLUStat_t *) *stat, info);

    PStatPrint((superlu_dist_options_t *) *options, (SuperLUStat_t *) *stat,
	       (gridinfo_t *) *grid);
}

void f_pcgssvx3d(fptr *options, fptr *A, fptr *ScalePermstruct,
                 complex *B, int *ldb, int *nrhs,
                 fptr *grid, fptr *LUstruct, fptr *SOLVEstruct,
                 float *berr, fptr *stat, int *info)
{
    gridinfo3d_t *grid3d = (gridinfo3d_t *) *grid;
    pcgssvx3d((superlu_dist_options_t *) *options, (SuperMatrix *) *A,
	      (cScalePermstruct_t *) *ScalePermstruct, B, *ldb, *nrhs,
	      grid3d, (cLUstruct_t *) *LUstruct,
	      (cSOLVEstruct_t *) *SOLVEstruct, berr,
	      (SuperLUStat_t *) *stat, info);

    if ( grid3d->zscp.Iam == 0 ) {
	PStatPrint((superlu_dist_options_t *) *options,
		   (SuperLUStat_t *) *stat, &(grid3d->grid2d));
    }
}

/* Create the distributed matrix */

void f_ccreate_matrix_x_b(char *fname, fptr *A, int *m, int *n, int_t *nnz,
		           int *nrhs, complex *b, int *ldb,
		           complex *xtrue, int *ldx, fptr *grid)
{
    extern int c2f_ccreate_matrix_x_b(char *fname, int nrhs, int nprocs,
    	                   MPI_Comm, SuperMatrix *A, int *m_g, int *n_g,
			   int_t *nnz_g, complex *rhs, int *ldb,
			   complex *x, int *ldx);
    extern void f_get_gridinfo(fptr *grid, int *iam, int *nprow, int *npcol);

    int iam, nprocs;
    int nprow, npcol;
    MPI_Comm slucomm = ((gridinfo_t *) *grid)->comm;
    f_get_gridinfo(grid, &iam, &nprow, &npcol);
    nprocs = nprow * npcol;
			   
    c2f_ccreate_matrix_x_b(fname, *nrhs, nprocs, slucomm,
    	                   (SuperMatrix *) *A, m, n, nnz, b, ldb, xtrue, ldx);
}

void f_ccreate_matrix_x_b_3d(char *fname, fptr *A, int *m, int *n, int_t *nnz,
		           int *nrhs, complex *b, int *ldb,
		           complex *xtrue, int *ldx, fptr *grid)
{
    extern int c2f_ccreate_matrix_x_b(char *fname, int nrhs, int nprocs,
    	                   MPI_Comm, SuperMatrix *A, int *m_g, int *n_g,
			   int_t *nnz_g, complex *rhs, int *ldb,
			   complex *x, int *ldx);
    extern void f_get_gridinfo3d(fptr *grid, int *iam,
                                 int *nprow, int *npcol, int *npdep);

    int iam, nprocs;
    int nprow, npcol, npdep;
    MPI_Comm slucomm = ((gridinfo3d_t *) *grid)->comm;
    f_get_gridinfo3d(grid, &iam, &nprow, &npcol, &npdep);
    nprocs = nprow * npcol * npdep;
			   
    c2f_ccreate_matrix_x_b(fname, *nrhs, nprocs, slucomm,
    	                   (SuperMatrix *) *A, m, n, nnz, b, ldb, xtrue, ldx);
}

