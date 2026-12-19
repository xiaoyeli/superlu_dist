/*! \file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/




/*! @file
 * \brief  Distributed SuperLU data types and function prototypes
 *
 * <pre>
 * -- Distributed SuperLU routine (version 9.0) --
 * Lawrence Berkeley National Lab, Univ. of California Berkeley,
 * Georgia Institute of Technology
 * November 1, 2007
 * April 5, 2015
 * September 18, 2018  version 6.0
 * February 8, 2019  version 6.1.1
 * May 10, 2019 version 7.0.0
 * </pre>
 */

#ifndef SUPERLU_CDEFS_H /* allow multiple inclusions */
#define SUPERLU_CDEFS_H

/*
 * File name:	superlu_cdefs.h
 * Purpose:     Distributed SuperLU data types and function prototypes
 * History:
 */

#include "superlu_defs.h"
#include "scomplex.h"

/*
 *-- The structure used to store matrix A of the linear system and
 *   several vectors describing the transformations done to matrix A.
 *
 * A      (SuperMatrix*)
 *        Matrix A in A*X=B, of dimension (A->nrow, A->ncol).
 *        The number of linear equations is A->nrow. The type of A can be:
 *        Stype = SLU_NC; Dtype = SLU_D; Mtype = SLU_GE.
 *
 * DiagScale  (DiagScale_t)
 *        Specifies the form of equilibration that was done.
 *        = NOEQUIL: No equilibration.
 *        = ROW:  Row equilibration, i.e., A was premultiplied by diag(R).
 *        = COL:  Column equilibration, i.e., A was postmultiplied by diag(C).
 *        = BOTH: Both row and column equilibration, i.e., A was replaced
 *                 by diag(R)*A*diag(C).
 *
 * R      float*, dimension (A->nrow)
 *        The row scale factors for A.
 *        If DiagScale = ROW or BOTH, A is multiplied on the left by diag(R).
 *        If DiagScale = NOEQUIL or COL, R is not defined.
 *
 * C      float*, dimension (A->ncol)
 *        The column scale factors for A.
 *        If DiagScale = COL or BOTH, A is multiplied on the right by diag(C).
 *        If DiagScale = NOEQUIL or ROW, C is not defined.
 *
 * perm_r (int*) dimension (A->nrow)
 *        Row permutation vector which defines the permutation matrix Pr,
 *        perm_r[i] = j means row i of A is in position j in Pr*A.
 *
 * perm_c (int*) dimension (A->ncol)
 *	  Column permutation vector, which defines the
 *        permutation matrix Pc; perm_c[i] = j means column i of A is
 *        in position j in A*Pc.
 *
 */
typedef struct {
    DiagScale_t DiagScale;
    float *R;
    float *C;
    int  *perm_r;
    int  *perm_c;
#ifdef GPU_ACC
    int  *d_perm_r ;
    int  *d_perm_c ;
    float *d_R;
    float *d_C;
#endif
} cScalePermstruct_t;

#if 0 // Sherry: move to superlu_defs.h
/*-- Auxiliary data type used in PxGSTRS/PxGSTRS1. */
typedef struct {
    int_t lbnum;  /* Row block number (local).      */
    int_t indpos; /* Starting position in Uindex[]. */
} Ucb_indptr_t;
#endif

/*
 * On each processor, the blocks in L are stored in compressed block
 * column format, the blocks in U are stored in compressed block row format.
 */
#define MAX_LOOKAHEADS 50
typedef struct {
    int_t   **Lrowind_bc_ptr; /* size ceil(NSUPERS/Pc);
    	                         free'd in ctrs_compute_communication_structure routinies */
    int_t *Lrowind_bc_dat;  /* size sum of sizes of Lrowind_bc_ptr[lk]) */
    long int *Lrowind_bc_offset;  /* size ceil(NSUPERS/Pc)              */
    long int Lrowind_bc_cnt;

    complex **Lnzval_bc_ptr;  /* size ceil(NSUPERS/Pc);
    	                         free'd in ctrs_compute_communication_structure routinies */
    complex *Lnzval_bc_dat;  /* size sum of sizes of Lnzval_bc_ptr[lk])  */
    long int *Lnzval_bc_offset;  /* size ceil(NSUPERS/Pc)                */
    long int Lnzval_bc_cnt;

    complex **Linv_bc_ptr;    /* size ceil(NSUPERS/Pc);
    	                         free'd in ctrs_compute_communication_structure routinies */
    complex *Linv_bc_dat;  /* size sum of sizes of Linv_bc_ptr[lk])  */
    long int *Linv_bc_offset;  /* size ceil(NSUPERS/Pc)              */
    long int Linv_bc_cnt;

    int_t   **Lindval_loc_bc_ptr; /* size ceil(NSUPERS/Pc);
                                     pointers to locations in Lrowind_bc_ptr and Lnzval_bc_ptr;
    	                             free'd in ctrs_compute_communication_structure routinies */

    int_t *Lindval_loc_bc_dat;  /* size: sum of sizes of Lindval_loc_bc_ptr[lk]) */
    long int *Lindval_loc_bc_offset;  /* size ceil(NSUPERS/Pc)  */
    long int Lindval_loc_bc_cnt;

    /* for new U format -> */
    int_t   **Ucolind_bc_ptr; /* size ceil(NSUPERS/Pc)                 */
    int_t *Ucolind_bc_dat;  /* size: sum of sizes of Ucolind_bc_ptr[lk])    */
    int64_t *Ucolind_bc_offset;  /* size ceil(NSUPERS/Pc)                 */
    int64_t Ucolind_bc_cnt;

    complex **Unzval_bc_ptr;  /* size ceil(NSUPERS/Pc)                 */
    complex *Unzval_bc_dat;  /* size: sum of sizes of Unzval_bc_ptr[lk])  */
    int64_t *Unzval_bc_offset;  /* size ceil(NSUPERS/Pc)                */
    int64_t Unzval_bc_cnt;

    int_t   **Uindval_loc_bc_ptr; /* size ceil(NSUPERS/Pc)  pointers to locations in Ucolind_bc_ptr and Unzval_bc_ptr */
    int_t *Uindval_loc_bc_dat; /* size: sum of sizes of Uindval_loc_bc_ptr[lk]) */
    int64_t *Uindval_loc_bc_offset;  /* size ceil(NSUPERS/Pc)   */
    int64_t Uindval_loc_bc_cnt;

    int_t   **Uind_br_ptr; /* size ceil(NSUPERS/Pr) pointers to locations in Ucolind_bc_ptr for each block row */
    int_t *Uind_br_dat;  /* size: sum of sizes of Uind_br_ptr[lk])    */
    int64_t *Uind_br_offset;  /* size ceil(NSUPERS/Pr)                 */
    int64_t Uind_br_cnt;

    int_t   **Ucolind_br_ptr; /* size ceil(NSUPERS/Pr)                 */
    int_t *Ucolind_br_dat;  /* size: sum of sizes of Ucolind_br_ptr[lk])    */
    int64_t *Ucolind_br_offset;  /* size ceil(NSUPERS/Pr)                 */
    int64_t Ucolind_br_cnt;

    complex **Unzval_br_new_ptr;  /* size ceil(NSUPERS/Pr)                 */
    complex *Unzval_br_new_dat;  /* size: sum of sizes of Unzval_br_ptr[lk])  */
    int64_t *Unzval_br_new_offset;  /* size ceil(NSUPERS/Pr)                */
    int64_t Unzval_br_new_cnt;

    /* end for new U format <- */

    int_t   *Unnz; /* number of nonzeros per block column in U*/
    int_t   **Lrowind_bc_2_lsum; /* size ceil(NSUPERS/Pc)  map indices of Lrowind_bc_ptr to indices of lsum  */
    complex **Uinv_bc_ptr;  /* size ceil(NSUPERS/Pc)     	*/
    complex *Uinv_bc_dat;  /* size sum of sizes of Linv_bc_ptr[lk])                 */
    long int *Uinv_bc_offset;  /* size ceil(NSUPERS/Pc)                 */
    long int Uinv_bc_cnt;

    int_t   **Ufstnz_br_ptr;  /* size ceil(NSUPERS/Pr)                 */
    int_t   *Ufstnz_br_dat;  /* size sum of sizes of Ufstnz_br_ptr[lk])                 */
    long int *Ufstnz_br_offset;  /* size ceil(NSUPERS/Pr)    */
    long int Ufstnz_br_cnt;

    complex  **Unzval_br_ptr;  /* size ceil(NSUPERS/Pr)                  */
    complex  *Unzval_br_dat;   /* size sum of sizes of Unzval_br_ptr[lk]) */
    long int *Unzval_br_offset;  /* size ceil(NSUPERS/Pr)    */
    long int Unzval_br_cnt;

        /*-- Data structures used for broadcast and reduction trees. --*/
    C_Tree  *LBtree_ptr;       /* size ceil(NSUPERS/Pc)                */
    C_Tree  *LRtree_ptr;       /* size ceil(NSUPERS/Pr)                */
    C_Tree  *UBtree_ptr;       /* size ceil(NSUPERS/Pc)                */
    C_Tree  *URtree_ptr;       /* size ceil(NSUPERS/Pr)			*/
#if 0
    int_t   *Lsub_buf;        /* Buffer for the remote subscripts of L */
    complex  *Lval_buf;        /* Buffer for the remote nonzeros of L   */
    int_t   *Usub_buf;        /* Buffer for the remote subscripts of U */
    complex  *Uval_buf;        /* Buffer for the remote nonzeros of U   */
#endif
    int_t   *Lsub_buf_2[MAX_LOOKAHEADS];   /* Buffers for the remote subscripts of L*/
    complex  *Lval_buf_2[MAX_LOOKAHEADS];   /* Buffers for the remote nonzeros of L  */
    int_t   *Usub_buf_2[MAX_LOOKAHEADS];   /* Buffer for the remote subscripts of U */
    complex  *Uval_buf_2[MAX_LOOKAHEADS];   /* Buffer for the remote nonzeros of U   */
    complex  *ujrow;           /* used in panel factorization.          */
    int_t   bufmax[NBUFFERS]; /* Maximum buffer size across all MPI ranks:
			       *  0 : maximum size of Lsub_buf[]
			       *  1 : maximum size of Lval_buf[]
			       *  2 : maximum size of Usub_buf[]
			       *  3 : maximum size of Uval_buf[]
			       *  4 : maximum size of tempv[LDA]
			       */

    /*-- Record communication schedule for factorization. --*/
    int   *ToRecv;          /* Recv from no one (0), left (1), and up (2).*/
    int   *ToSendD;         /* Whether need to send down block row.       */
    int   **ToSendR;        /* List of processes to send right block col. */

    /*-- Record communication schedule for forward/back solves. --*/
    /* 1/15/22 Sherry: changed int_t to int type */
    int   *fmod;            /* Modification count for L-solve            */
    int   **fsendx_plist;   /* Column process list to send down Xk       */
    int   *frecv;           /* Modifications to be recv'd in proc row    */
    int   nfrecvx;          /* Number of Xk I will receive in L-solve    */
    int   nfsendx;          /* Number of Xk I will send in L-solve       */
    int   *bmod;            /* Modification count for U-solve            */
    int   **bsendx_plist;   /* Column process list to send down Xk       */
    int   *brecv;           /* Modifications to be recv'd in proc row    */
    int   nbrecvx;          /* Number of Xk I will receive in U-solve    */
    int   nbsendx;          /* Number of Xk I will send in U-solve       */
    int   *mod_bit;         /* Flag contribution from each row blocks    */
    int   nleaf;
    int   nroot;
    /*-- Auxiliary arrays used for forward/back solves. --*/
    int_t   *ilsum;           /* Starting position of each supernode in lsum
				 (local)  */
    int_t   ldalsum;          /* LDA of lsum (local) */
    int_t   SolveMsgSent;     /* Number of actual messages sent in LU-solve */
    int_t   SolveMsgVol;      /* Volume of messages sent in the solve phase */
    int   *bcols_masked;      /* Local block column IDs in my 2D grid */

    /*********************/
    /* The following variables are used in the hybrid solver */

    /*-- Counts to be used in U^{-T} triangular solve. -- */
    int_t UT_SOLVE;
    int_t L_SOLVE;
    int_t FRECV;
    int_t ut_ldalsum;        /* LDA of lsum (local) */
    int_t *ut_ilsum;         /* ilsum in column-wise                        */
    int_t *utmod;            /* Modification count for Ut-solve.            */
    int_t **ut_sendx_plist;  /* Row process list to send down Xk            */
    int_t *utrecv;           /* Modifications to be recev'd in proc column. */
    int_t n_utsendx;         /* Number of Xk I will receive                 */
    int_t n_utrecvx;         /* Number of Xk I will send                    */
    int_t n_utrecvmod;
    int_t *ut_modbit;
    int_t *Urbs;
    Ucb_indptr_t **Ucb_indptr;/* Vertical linked list pointing to Uindex[] */
    Ucb_indptr_t *Ucb_inddat;
    long int *Ucb_indoffset;
    long int Ucb_indcnt;

    int_t  **Ucb_valptr;      /* Vertical linked list pointing to Unzval[] */
    int_t  *Ucb_valdat;
    long int *Ucb_valoffset;
    long int Ucb_valcnt;

    /* some additional counters for L solve */
    int_t n;
    int_t nfrecvmod;
    int_t inv; /* whether the diagonal block is inverted*/
    int nbcol_masked; /*number of local block columns in my 2D grid*/
    /* Level-synchronous single-process GPU triangular solve: supernodes in
       elimination-tree level order (device), level boundaries (host). */
    int   *d_levlist;
    int_t *levlims;
    int    nlevels;
    int   *levwarp;      /* per level: 1 = warp-per-supernode kernel (nrhs == 1) */
    int   *d_bcorder;    /* multi-process GPU solve: local block columns in graph-level order (device) */
    double acc_solve_flops[2];   /* L/U solve flop counts of this pattern, for the stats */
    int    acc_solve_flops_nrhs; /* nrhs they were computed for (-1: not yet) */

#ifdef GPU_ACC
    /* The following variables are used in GPU trisolve */

    int_t *d_Lrowind_bc_dat;
    long int *d_Lrowind_bc_offset;
    complex *d_Lnzval_bc_dat;
    long int *d_Lnzval_bc_offset;
    int_t *d_Ucolind_bc_dat;
    int64_t *d_Ucolind_bc_offset;
    int_t *d_Uind_br_dat;
    int64_t *d_Uind_br_offset;
    complex *d_Unzval_bc_dat;
    long int *d_Unzval_bc_offset;
    int_t *d_Ucolind_br_dat;  /* size: sum of sizes of Ucolind_br_ptr[lk])    */
    int64_t *d_Ucolind_br_offset;  /* size ceil(NSUPERS/Pr)                 */
    complex *d_Unzval_br_new_dat;  /* size: sum of sizes of Unzval_br_ptr[lk])  */
    int64_t *d_Unzval_br_new_offset;  /* size ceil(NSUPERS/Pr)                */

    complex *d_Linv_bc_dat ;
    complex *d_Uinv_bc_dat ;
    long int *d_Linv_bc_offset ;
    long int *d_Uinv_bc_offset ;
    int_t *d_Lindval_loc_bc_dat ;
    int64_t *d_Lindval_loc_bc_offset ;
    int_t *d_Uindval_loc_bc_dat ;
    int64_t *d_Uindval_loc_bc_offset ;
    int   *d_bcols_masked;      /* Local block column IDs in my 2D grid */

    //    long int *d_Lindval_loc_bc_offset ;
    //    int_t *d_Urbs;
    //    int_t   *d_Ufstnz_br_dat;
    //    long int *d_Ufstnz_br_offset;
    //    complex *d_Unzval_br_dat;
    //    long int *d_Unzval_br_offset;
    //    int_t  *d_Ucb_valdat;
    //    long int *d_Ucb_valoffset;
    //    Ucb_indptr_t *d_Ucb_inddat;
    //    long int *d_Ucb_indoffset;

    int_t  *d_ilsum ;
    int_t *d_xsup ;
    int_t *d_supno ;
    C_Tree  *d_LBtree_ptr ;
    C_Tree  *d_LRtree_ptr ;
    C_Tree  *d_UBtree_ptr ;
    C_Tree  *d_URtree_ptr ;
    gridinfo_t *d_grid;
#endif

} cLocalLU_t;

typedef struct
{
    int_t * Lsub_buf ;
    complex * Lval_buf ;
    int_t * Usub_buf ;
    complex * Uval_buf ;
} cLUValSubBuf_t;

typedef struct
{
    int_t nsupers;
    gEtreeInfo_t gEtreeInfo;
    int_t* iperm_c_supno;
    int_t* myNodeCount;
    int_t* myTreeIdxs;
    int_t* myZeroTrIdxs;
    int_t** treePerm;
    sForest_t** sForests;
    int_t* supernode2treeMap;
    int* supernodeMask;
    cLUValSubBuf_t  *LUvsb;
    SupernodeToGridMap_t* superGridMap;
#ifdef GPU_ACC
    SupernodeToGridMap_t *d_superGridMap;
#endif
    int maxLvl; // YL: store this to avoid the use of grid3d

    /* Sherry added the following 3 for variable size batch. 2/17/23 */
    int mxLeafNode; /* number of leaf nodes. */
    int *diagDims;  /* dimensions of the diagonal blocks at any level of the tree */
    int *gemmCsizes; /* sizes of the C matrices at any level of the tree. */
} ctrf3Dpartition_t;


typedef struct {
    int_t *etree;
    Glu_persist_t *Glu_persist;
    cLocalLU_t *Llu;
    ctrf3Dpartition_t *trf3Dpart;
    char dt;
    void *batch_dev;   /* device-resident batch factorization state (see
                          cbatchDevRes* in batch_factorize.cu); NULL if unused */
    float batch_anorm; /* norm(A) of the first factorization, reused on fast steps */
} cLUstruct_t;


/*-- Data structure for communication during matrix-vector multiplication. */
typedef struct {
    int_t *extern_start;
    int_t *ind_tosend;    /* X indeices to be sent to other processes */
    int_t *ind_torecv;    /* X indeices to be received from other processes */
    int_t *ptr_ind_tosend;/* Printers to ind_tosend[] (Size procs)
			     (also point to val_torecv) */
    int_t *ptr_ind_torecv;/* Printers to ind_torecv[] (Size procs)
			     (also point to val_tosend) */
    int   *SendCounts;    /* Numbers of X indices to be sent
			     (also numbers of X values to be received) */
    int   *RecvCounts;    /* Numbers of X indices to be received
			     (also numbers of X values to be sent) */
    void  *val_tosend;   /* X values to be sent to other processes */
    void  *val_torecv;   /* X values to be received from other processes */
    int_t TotalIndSend;   /* Total number of indices to be sent
			     (also total number of values to be received) */
    int_t TotalValSend;   /* Total number of values to be sent.
			     (also total number of indices to be received) */
} pcgsmv_comm_t;

/*-- Data structure holding the information for the solution phase --*/
typedef struct {
    int_t *row_to_proc;
    int *inv_perm_c;
    int_t num_diag_procs, *diag_procs, *diag_len;
    pcgsmv_comm_t *gsmv_comm; /* communication metadata for SpMV,
         	       		      required by IterRefine.          */
    pxgstrs_comm_t *gstrs_comm;  /* communication metadata for SpTRSV. */
    int_t *A_colind_gsmv; /* After pcgsmv_init(), the global column
                             indices of A are translated into the relative
                             positions in the gathered x-vector.
                             This is re-used in repeated calls to pcgsmv() */
    int_t *xrow_to_proc; /* used by PDSLin */
    NRformat_loc3d* A3d; /* Point to 3D {A, B} gathered on 2D layer 0.
                            This needs to be peresistent between
			    3D factorization and solve.  */
    #ifdef GPU_ACC
    complex *d_lsum, *d_lsum_save;      /* used for device lsum*/
    complex *d_x;         /* used for device solution vector*/
    complex *d_Xgpures;   /* GPURES: scaled RHS / permuted solution, kept across solves */
    size_t d_Xgpures_len;
    /* Fast GPU-resident solve of the batched interface (one process,
       per-level launches): maps built once per pattern by a marker pass
       through the regular path.  fast_in[s]: for position s of the solver's
       x vector, the stacked entry (row + rhs*m) it is loaded from, or -1;
       fast_out[row + rhs*m]: the position s holding that entry's solution.
       fast_xlen == 0: not available. */
    int_t fast_xlen, fast_m, fast_nrhs;
    int_t *fast_in, *fast_out;
    int  *d_fmod_save, *d_fmod;         /* used for device fmod vector*/
    int  *d_bmod_save, *d_bmod;         /* used for device bmod vector*/

    /* Match the CPU int permutations and MPI communication cursors. */
    int *d_ptr_to_idbuf_X2B, *d_ptr_to_idbuf_X2B_save;
    int *d_ptr_to_idbuf_B2X, *d_ptr_to_idbuf_B2X_save ;
    int *d_inv_perm_c ;
    int *d_ptr_to_idbuf_PermuteC, *d_ptr_to_idbuf_PermuteC_save;
    int_t *d_row_to_proc;
    int_t *d_diag_procs;
    complex *d_send_idbuf_B2X, *d_send_idbuf_X2B, *d_send_idbuf_PermuteC;
    complex *d_recv_idbuf_B2X, *d_recv_idbuf_X2B, *d_recv_idbuf_PermuteC;

    #endif
} cSOLVEstruct_t;

/*! \brief Persistent state for repeated batch solves that share one sparsity
 *  pattern.  Callers hold it only as the opaque handle F[0], see
 *  pcgssvx3d_csc_vbatch().
 *
 * Everything here is built on the Fact = DOFACT call and reused on every
 * subsequent SamePattern_SameRowPerm call: the internal 1x1x1 grid, the
 * stacked block-diagonal matrix A_big and its CSR arrays, and the
 * factorization metadata (etree, perm_c of the big system, symbolic
 * factorization, and the distributed L/U structure).
 */
typedef struct {
    int       initialized;  /* 0 until the first factorization is stored */
    int       batchCount;   /* batch size the state was built for */
    int       nrhs;         /* number of RHS the state was built for */
    int       m_big;        /* row dimension of the stacked system */
    int       n_big;        /* column dimension of the stacked system */
    int       nnz_big;      /* nonzeros in the stacked system */
    int       gridalloc;    /* 1 if the internal grid needs superlu_gridexit3d */
    gridinfo3d_t grid;      /* internal 1x1x1 grid, created once */
    superlu_dist_options_t options_big; /* options used for the stacked solve */
    cScalePermstruct_t ScalePermstruct;
    cLUstruct_t        LUstruct;
    cSOLVEstruct_t     SOLVEstruct;
    SuperMatrix A_big;      /* NR_loc stacked matrix; values refreshed per call */
    complex   *a_big;        /* A_big values,  size nnz_big */
    int_t    *colind;       /* A_big colind,  size nnz_big */
    int_t    *rowptr;       /* A_big rowptr,  size m_big+1 */
    complex   *b;            /* stacked RHS / solution workspace, m_big*nrhs */
    float   *berr;         /* backward error of the stacked solve, size nrhs */
    /* GPU-resident RHS/solution (options->GPURES == YES: RHSptr[] and Xptr[]
       are device pointers).  Per stacked row g = (system d, local row i). */
    complex   *d_b;          /* stacked device RHS / solution, m_big*nrhs */
    int_t    *d_rowsys;     /* d */
    int_t    *d_rowloc;     /* i */
    int_t    *d_rhsdst;     /* offset_m[d] + perm_c[perm_r[i]]: where b_big takes row i */
    int_t    *d_xsrc;       /* offset_m[d] + perm_c[i]: where x_d[i] is read from */
    float   *d_rscale;     /* R[i] or 1 */
    float   *d_cscale;     /* C[i] or 1 */
    complex  **d_RHSptrs;    /* device copies of the per-system pointer arrays */
    complex  **d_Xptrs;
    int      *d_ldRHS;
    int      *d_ldX;
    /* fast solve (cSOLVEstruct_t.fast_*, composed with the per-system maps) */
    int_t    *d_fin_g;      /* solver position s -> stacked row g (system/row via d_rowsys/d_rowloc), -1 */
    int      *d_fin_j;      /* solver position s -> rhs index */
    int_t    *d_fout_s;     /* g + j*m_big -> solver position s */
    int_t     fast_xlen;    /* 0: not available */
    complex  **h_RHSptrs;    /* last pointer arrays sent to the device (skip the copy when unchanged) */
    complex  **h_Xptrs;
    int      *h_ldRHS, *h_ldX;
    /* CUDA graph of the device work of a fast reuse call: captured on the
       first such call after a check against the eager run, replayed after */
    void     *graph_exec;
    int       graph_state;  /* 0 none yet, 1 ready, -1 off (capture failed or replay differed) */
    int       graph_nrhs, graph_batch;
} cvbatch_ctx_t;

/*==== For 3D code ====*/

// new structures for pcgstrf_4_8

#if 0  // Sherry: moved to superlu_defs.h
typedef struct
{
    int_t nub;
    int_t klst;
    int_t ldu;
    int_t* usub;
    complex* uval;
} uPanelInfo_t;

typedef struct
{
    int_t *lsub;
    complex *lusup;
    int_t luptr0;
    int_t nlb;  //number of l blocks
    int_t nsupr;
} lPanelInfo_t;

/* HyP_t is the data structure to assist HALO offload of Schur-complement. */
typedef struct
{
    Remain_info_t *lookAhead_info, *Remain_info;
    Ublock_info_t *Ublock_info, *Ublock_info_Phi;

    int_t first_l_block_acc , first_u_block_acc;
    int_t last_offload ;
    int_t *Lblock_dirty_bit, * Ublock_dirty_bit;
    complex *lookAhead_L_buff, *Remain_L_buff;
    int_t lookAheadBlk;  /* number of blocks in look-ahead window */
    int_t RemainBlk ;    /* number of blocks outside look-ahead window */
    int_t  num_look_aheads, nsupers;
    int_t ldu, ldu_Phi;
    int_t num_u_blks, num_u_blks_Phi;

    int_t jj_cpu;
    complex *bigU_Phi;
    complex *bigU_host;
    int_t Lnbrow;
    int_t Rnbrow;

    int_t buffer_size;
    int_t bigu_size;
    int offloadCondition;
    int superlu_acc_offload;
    int nGPUStreams;
} HyP_t;

#endif  // Above are moved to superlu_defs.h


int_t scuStatUpdate(
    int_t knsupc,
    HyP_t* HyP,
    SCT_t* SCT,
    SuperLUStat_t *stat
    );



typedef struct
{
    complex *bigU;
    complex *bigV;
} cscuBufs_t;

typedef struct
{
    complex* BlockLFactor;
    complex* BlockUFactor;
} cdiagFactBufs_t;


typedef struct cxT_struct
{
	complex* xT;
	int_t ldaspaT;
	int_t* ilsumT;
} cxT_struct;

typedef struct clsumBmod_buff_t
{
    complex * tX;    // buffer for reordered X
    complex * tU;    // buffer for packedU
    int_t *indCols; //
}clsumBmod_buff_t;

/*=====================*/

/***********************************************************************
 * Function prototypes
 ***********************************************************************/

#ifdef __cplusplus
extern "C" {
#endif


/* Supernodal LU factor related */
extern void
cCreate_CompCol_Matrix_dist(SuperMatrix *, int_t, int_t, int_t, complex *,
			    int_t *, int_t *, Stype_t, Dtype_t, Mtype_t);
extern void
cCreate_CompRowLoc_Matrix_dist(SuperMatrix *, int_t, int_t, int_t, int_t,
			       int_t, complex *, int_t *, int_t *,
			       Stype_t, Dtype_t, Mtype_t);
extern void
cCompRow_to_CompCol_dist(int_t, int_t, int_t, complex *, int_t *, int_t *,
                         complex **, int_t **, int_t **);
extern void
cCompCol_to_CompRow_dist(int_t m, int_t n, int_t nnz,
                         complex *a, int_t *colptr, int_t *rowind,
                         complex **at, int_t **rowptr, int_t **colind);
extern int
pcCompRow_loc_to_CompCol_global(int_t, SuperMatrix *, gridinfo_t *,
	 		        SuperMatrix *);
extern void
cCopy_CompCol_Matrix_dist(SuperMatrix *, SuperMatrix *);
extern void
cCreate_Dense_Matrix_dist(SuperMatrix *, int_t, int_t, complex *, int_t,
			  Stype_t, Dtype_t, Mtype_t);
extern void
cCreate_SuperNode_Matrix_dist(SuperMatrix *, int_t, int_t, int_t, complex *,
			      int_t *, int_t *, int_t *, int_t *, int_t *,
			      Stype_t, Dtype_t, Mtype_t);
extern void
cCopy_Dense_Matrix_dist(int_t, int_t, complex *, int_t,
                        complex *, int_t);

extern void    callocateA_dist (int_t, int_t, complex **, int_t **, int_t **);
extern void    cGenXtrue_dist (int_t, int_t, complex *, int_t);
extern void    cFillRHS_dist (char *, int_t, complex *, int_t,
                              SuperMatrix *, complex *, int_t);
extern int     ccreate_matrix(SuperMatrix *, int, complex **, int *,
			      complex **, int *, FILE *, gridinfo_t *);
extern int     ccreate_matrix_rb(SuperMatrix *, int, complex **, int *,
			      complex **, int *, FILE *, gridinfo_t *);
extern int     ccreate_matrix_dat(SuperMatrix *, int, complex **, int *,
			      complex **, int *, FILE *, gridinfo_t *);
extern int ccreate_matrix_postfix(SuperMatrix *, int, complex **, int *,
				  complex **, int *, FILE *, char *, gridinfo_t *);

extern void   cScalePermstructInit(const int_t, const int_t,
                                      cScalePermstruct_t *);
extern void   cScalePermstructFree(cScalePermstruct_t *);

/* Driver related */
extern void    cgsequ_dist (SuperMatrix *, float *, float *, float *,
			    float *, float *, int *);
extern float  clangs_dist (char *, SuperMatrix *);
extern void    claqgs_dist (SuperMatrix *, float *, float *, float,
			    float, float, char *);
extern void    pcgsequ (SuperMatrix *, float *, float *, float *,
			float *, float *, int *, gridinfo_t *);
extern float  pclangs (char *, SuperMatrix *, gridinfo_t *);
extern void    pclaqgs (SuperMatrix *, float *, float *, float,
			float, float, char *);
extern int     pcPermute_Dense_Matrix(int_t, int_t, int_t [], int perm[],
				      complex [], int, complex [], int, int,
				      gridinfo_t *);
extern int pcPermute_Dense_Matrix_gpu_wrap(int_t fst_row,
                                    int_t m_loc,
                                    int_t n,
                                    complex *d_X,
                                    int_t ldx,
                                    complex *d_B,
                                    int_t ldb,
                                    int nrhs,
                                    gridinfo_t *grid, cSOLVEstruct_t *SOLVEstruct);


extern void cundo_equilibration_rhs_wrap(complex *B, int_t ldb, int_t m_loc, int nrhs,
    int_t fst_row, int notran,int rowequ, int colequ,
    cScalePermstruct_t *ScalePermstruct);

extern void cscale_and_copy_rhs_wrap(complex *B, int_t ldb, complex *X, int_t ldx, int_t m_loc, int nrhs,
    int_t fst_row, int notran,int rowequ, int colequ,
    cScalePermstruct_t *ScalePermstruct);

extern void cdevice_matcopy_wrap(int_t m, int nrhs, complex *dst, int_t lddst,
    const complex *src, int_t ldsrc);

extern void cdevice_add_to_vec_wrap(complex *dst, const complex *src, int_t n);

extern void ctrs_B_init3d_zero_inactive_gpu_wrap(complex *x, int nrhs,
    int_t nsupers, int_t nlb, const int_t *ilsum, const int_t *xsup,
    const SupernodeToGridMap_t *superGridMap, int nprow, int npcol,
    int myrow, int mycol);

extern void ctrs_X_gather3d_pack_gpu_wrap(complex *packbuf, const complex *x,
    const int_t *offsets, const int_t *lengths, const int_t *pack_offsets,
    int_t nblocks);

extern void ctrs_X_gather3d_unpack_gpu_wrap(complex *x, const complex *packbuf,
    const int_t *offsets, const int_t *lengths, const int_t *pack_offsets,
    int_t nblocks);

extern void ctrs_X_gather3d_pack_zero_gpu_wrap(complex *packbuf, complex *x,
    const int_t *offsets, const int_t *lengths, const int_t *pack_offsets,
    int_t nblocks);

extern void ctrs_X_gather3d_unpack_add_gpu_wrap(complex *x, const complex *packbuf,
    const int_t *offsets, const int_t *lengths, const int_t *pack_offsets,
    int_t nblocks);

extern int cSolveInit_nvshmem_gpures(superlu_dist_options_t *options, int_t fst_row, int_t m_loc,
    int_t nrhs, int_t n, gridinfo_t *grid,cSOLVEstruct_t *SOLVEstruct);

extern void cFree_nvshmem_gpures(superlu_dist_options_t *options,cSOLVEstruct_t *SOLVEstruct);

extern int     sp_ctrsv_dist (char *, char *, char *, SuperMatrix *,
			      SuperMatrix *, complex *, int *);
extern int     sp_cgemv_dist (char *, complex, SuperMatrix *, complex *,
			      int, complex, complex *, int);
extern int     sp_cgemm_dist (char *, int, complex, SuperMatrix *,
                        complex *, int, complex, complex *, int);

extern float cdistribute(superlu_dist_options_t *,
                         int_t, SuperMatrix *, Glu_freeable_t *,
			 cLUstruct_t *, gridinfo_t *);
extern void  pcgssvx_ABglobal(superlu_dist_options_t *, SuperMatrix *,
			      cScalePermstruct_t *, complex *,
			      int, int, gridinfo_t *, cLUstruct_t *, float *,
			      SuperLUStat_t *, int *);
extern float pcdistribute(superlu_dist_options_t *, int_t, SuperMatrix *,
			 cScalePermstruct_t *, Glu_freeable_t *,
			 cLUstruct_t *, gridinfo_t *);
extern float pcdistribute_allgrid(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
	     cScalePermstruct_t *ScalePermstruct,
	     Glu_freeable_t *Glu_freeable, cLUstruct_t *LUstruct,
	     gridinfo_t *grid, int* supernodeMask);

extern float pcdistribute_allgrid_index_only(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
	     cScalePermstruct_t *ScalePermstruct,
	     Glu_freeable_t *Glu_freeable, cLUstruct_t *LUstruct,
	     gridinfo_t *grid, int* supernodeMask);
extern void  pcgssvx(superlu_dist_options_t *, SuperMatrix *,
		     cScalePermstruct_t *, complex *,
		     int, int, gridinfo_t *, cLUstruct_t *,
		     cSOLVEstruct_t *, float *, SuperLUStat_t *, int *);
extern void  pcCompute_Diag_Inv(int_t, cLUstruct_t *,gridinfo_t *, SuperLUStat_t *, int *);
extern int  cSolveInit(superlu_dist_options_t *, SuperMatrix *,
                       int perm_r[], int perm_c[],
		       int_t, int_t, cLUstruct_t *, gridinfo_t *, cSOLVEstruct_t *, cScalePermstruct_t *);
extern void cSolveFinalize(superlu_dist_options_t *, cSOLVEstruct_t *);
extern void cDestroy_A3d_gathered_on_2d(cSOLVEstruct_t *, gridinfo3d_t *);
extern int_t pcgstrs_init(int_t, int_t, int_t, int_t,
                          int perm_r[], int perm_c[], gridinfo_t *grid,
	                  Glu_persist_t *, cSOLVEstruct_t *);
extern int_t pcgstrs_init_device_lsum_x(superlu_dist_options_t *, int_t , int_t , int_t , gridinfo_t *,
	     cLUstruct_t *, cSOLVEstruct_t *, int*);
extern int_t pcgstrs_delete_device_lsum_x(cSOLVEstruct_t *);
extern void pxgstrs_finalize(pxgstrs_comm_t *);
extern int  cldperm_dist(int, int, int_t, int_t [], int_t [],
		    complex [], int *perm, float [], float []);
extern int  cstatic_schedule(superlu_dist_options_t *, int, int,
		            cLUstruct_t *, gridinfo_t *, SuperLUStat_t *,
			    int_t *, int_t *, int *);
extern void cLUstructInit(const int_t, cLUstruct_t *);
extern void cLUstructFree(cLUstruct_t *);
extern void cDestroy_LU(int_t, gridinfo_t *, cLUstruct_t *);
extern void cDestroy_Tree(int_t, gridinfo_t *, cLUstruct_t *);
extern void cscatter_l (int ib, int ljb, int nsupc, int_t iukp, int_t* xsup,
			int klst, int nbrow, int_t lptr, int temp_nbrow,
			int_t* usub, int_t* lsub, complex *tempv,
			int* indirect_thread, int* indirect2,
			int_t ** Lrowind_bc_ptr, complex **Lnzval_bc_ptr,
			gridinfo_t * grid);
extern void cscatter_u (int ib, int jb, int nsupc, int_t iukp, int_t * xsup,
                        int klst, int nbrow, int_t lptr, int temp_nbrow,
                        int_t* lsub, int_t* usub, complex* tempv,
                        int_t ** Ufstnz_br_ptr, complex **Unzval_br_ptr,
                        gridinfo_t * grid);
extern int_t pcgstrf(superlu_dist_options_t *, int, int, float anorm,
		    cLUstruct_t*, gridinfo_t*, SuperLUStat_t*, int*);

/* #define GPU_PROF
#define IPM_PROF */

/* Solve related */
extern void pcgstrs_Bglobal(superlu_dist_options_t *,
                             int_t, cLUstruct_t *, gridinfo_t *,
			     complex *, int_t, int, SuperLUStat_t *, int *);
extern void pcgstrs(superlu_dist_options_t *, int_t,
                    cLUstruct_t *, cScalePermstruct_t *, gridinfo_t *,
		    complex *, int_t, int_t, int_t, int, cSOLVEstruct_t *,
		    SuperLUStat_t *, int *);
extern void pcgstrf2_trsm(superlu_dist_options_t * options, int_t k0, int_t k,
			  double thresh, Glu_persist_t *, gridinfo_t *,
			  cLocalLU_t *, MPI_Request *, int tag_ub,
			  SuperLUStat_t *, int *info);
extern void pcgstrs2_omp(int_t k0, int_t k, Glu_persist_t *, gridinfo_t *,
			 cLocalLU_t *, Ublock_info_t *, SuperLUStat_t *);
extern int_t pcReDistribute_B_to_X(complex *B, int_t m_loc, int nrhs, int_t ldb,
				   int_t fst_row, int_t *ilsum, complex *x,
				   cScalePermstruct_t *, Glu_persist_t *,
				   gridinfo_t *, cSOLVEstruct_t *);
extern void clsum_fmod(complex *, complex *, complex *, complex *,
		       int, int, int_t , int *fmod, int_t, int_t, int_t,
		       int_t *, gridinfo_t *, cLocalLU_t *,
		       MPI_Request [], SuperLUStat_t *);
extern void clsum_bmod(complex *, complex *, complex *,
                       int, int_t, int *bmod, int_t *, Ucb_indptr_t **,
                       int_t **, int_t *, gridinfo_t *, cLocalLU_t *,
		       MPI_Request [], SuperLUStat_t *);

extern void clsum_fmod_inv(complex *, complex *, complex *, complex *,
		       int, int_t , int *fmod,
		       int_t *, gridinfo_t *, cLocalLU_t *,
		       SuperLUStat_t **, int_t *, int_t *, int_t, int_t, int_t, int_t, int, int);
extern void clsum_fmod_inv_master(complex *, complex *, complex *, complex *,
		       int, int, int_t , int *fmod, int_t,
		       int_t *, gridinfo_t *, cLocalLU_t *,
		       SuperLUStat_t **, int_t, int_t, int_t, int_t, int, int);
extern void clsum_bmod_inv(complex *, complex *, complex *, complex *,
                       int, int_t, int *bmod, int_t *, Ucb_indptr_t **,
                       int_t **, int_t *, gridinfo_t *, cLocalLU_t *,
		       SuperLUStat_t **, int_t *, int_t *, int_t, int_t, int, int);
extern void clsum_bmod_inv_master(complex *, complex *, complex *, complex *,
                       int, int_t, int *bmod, int_t *, Ucb_indptr_t **,
                       int_t **, int_t *, gridinfo_t *, cLocalLU_t *,
		       SuperLUStat_t **, int_t, int_t, int, int);

extern void cComputeLevelsets(int , int_t , gridinfo_t *,
		  Glu_persist_t *, cLocalLU_t *, int_t *);

#ifdef GPU_ACC
extern void pcconvertU(superlu_dist_options_t *, gridinfo_t *, cLUstruct_t *, SuperLUStat_t *, int);

extern void clsum_set_solve_levels(int *d_levlist, int_t *levlims, int nlev, int *levwarp);
extern void clsum_set_solve_stream(void *stream);
extern void clsum_set_solve_order(int *d_bcorder);
extern int csolve_gemmflag(int nrhs);
extern void pcgstrs3d_gpu_fast_solve(superlu_dist_options_t *, int_t, cLUstruct_t *, cSOLVEstruct_t *, gridinfo3d_t *, int, void *stream);
extern void clsum_fmod_inv_gpu_wrap(int, int, int, int, complex *, complex *, int, int, int_t , int *fmod, C_Tree  *, C_Tree  *, int_t *, int_t *, int64_t *, complex *, int64_t *, complex *, int64_t *, int_t *, int64_t *, int_t *, int *, gridinfo_t *,
int_t , uint64_t* ,uint64_t* ,complex* ,complex* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int* ,int);

extern void clsum_bmod_inv_gpu_wrap(superlu_dist_options_t *, int, int, int, int, complex *, complex *,int,int, int_t , int *, C_Tree  *, C_Tree  *, int_t *, int_t *, int64_t *,int_t *, int64_t *, int_t *, int64_t *, complex *, int64_t *, complex *, int64_t *, complex  *, int64_t *, int_t *, int64_t *, int_t *,gridinfo_t *,
                                    int_t, uint64_t*, uint64_t*, complex*, complex*,
                                    int*, int*, int*, int*,
                                    int*, int*, int*, int*, int*,
                                    int*, int*, int*, int*, int*, int*,
                                    int*, int*, int*, int); //int*); //int*, complex*);

extern void pcReDistribute_B_to_X_gpu_wrap(complex *, int_t, int_t, int, int_t, int_t, complex *, cScalePermstruct_t *, cSOLVEstruct_t *, Glu_persist_t *, gridinfo_t *, gridinfo_t *, int_t *, int_t *, int_t *);

extern void pcReDistribute_X_to_B_gpu_wrap(complex *, int_t, int_t, int, int_t, int_t, int_t, complex *, cScalePermstruct_t *, cSOLVEstruct_t *, Glu_persist_t *, gridinfo_t *, gridinfo_t *, int_t *, int_t *, int_t *);
#endif

extern void pcgsrfs(superlu_dist_options_t *, int_t,
                    SuperMatrix *, float, cLUstruct_t *,
		    cScalePermstruct_t *, gridinfo_t *,
		    complex [], int_t, complex [], int_t, int,
		    cSOLVEstruct_t *, float *, SuperLUStat_t *, int *);

extern void pcgsrfs3d(superlu_dist_options_t *, int_t,
            SuperMatrix *, float, cLUstruct_t *,
	        cScalePermstruct_t *, gridinfo3d_t *,
	        ctrf3Dpartition_t*  , complex *, int_t, complex *, int_t, int,
	        cSOLVEstruct_t *, float *, SuperLUStat_t *, int *);


/* GMRES inner-solve kernels for iterative refinement (IterRefine==SLU_GMRES).
   Each solves A d = r (r in/out via the X argument; d returned) with the LU
   factors as left preconditioner. */
extern void pcgmres(superlu_dist_options_t *, int_t, SuperMatrix *,
                    cLUstruct_t *, cScalePermstruct_t *, gridinfo_t *,
                    pcgsmv_comm_t *, complex *X, int_t m_loc, int_t fst_row,
                    int restart, int maxit, double rtol, double atol, int gs,
                    cSOLVEstruct_t *, int *totit, SuperLUStat_t *, int *);

extern void pcgmres3d(superlu_dist_options_t *, int_t, SuperMatrix *,
                    cLUstruct_t *, cScalePermstruct_t *, gridinfo3d_t *,
                    ctrf3Dpartition_t *, pcgsmv_comm_t *,
                    complex *X, int_t m_loc, int_t fst_row,
                    int restart, int maxit, double rtol, double atol, int gs,
                    cSOLVEstruct_t *, int *totit, SuperLUStat_t *, int *);

extern void pcgsrfs_ABXglobal(superlu_dist_options_t *, int_t,
                  SuperMatrix *, float, cLUstruct_t *,
		  gridinfo_t *, complex *, int_t, complex *, int_t,
		  int, float *, SuperLUStat_t *, int *);
extern int   pcgsmv_AXglobal_setup(SuperMatrix *, Glu_persist_t *,
				   gridinfo_t *, int_t *, int_t *[],
				   complex *[], int_t *[], int_t []);
extern int  pcgsmv_AXglobal(int_t, int_t [], complex [], int_t [],
	                       complex [], complex []);
extern int  pcgsmv_AXglobal_abs(int_t, int_t [], complex [], int_t [],
				 complex [], float []);
extern void pcgsmv_init(SuperMatrix *, int_t *, gridinfo_t *,
			pcgsmv_comm_t *);
extern void pcgsmv(int_t, SuperMatrix *, gridinfo_t *, pcgsmv_comm_t *,
		   complex x[], complex ax[]);
extern void pcgsmv_finalize(pcgsmv_comm_t *);

extern int_t cinitLsumBmod_buff(int_t ns, int nrhs, clsumBmod_buff_t* lbmod_buf);
extern int_t cleafForestBackSolve3d(superlu_dist_options_t *options, int_t treeId, int_t n,  cLUstruct_t * LUstruct,
                            cScalePermstruct_t * ScalePermstruct,
                            ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                            complex * x, complex * lsum, complex * recvbuf,
                            MPI_Request * send_req,
                            int nrhs, clsumBmod_buff_t* lbmod_buf,
                            cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

extern int_t cnonLeafForestBackSolve3d( int_t treeId,  cLUstruct_t * LUstruct,
                                cScalePermstruct_t * ScalePermstruct,
                                ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                                 complex * x, complex * lsum, cxT_struct *xT_s,complex * recvbuf,
                                MPI_Request * send_req,
                                int nrhs, clsumBmod_buff_t* lbmod_buf,
                                cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

extern int_t clasum_bmod_Tree(int_t  pTree, int_t cTree, complex *lsum, complex *x,
                       cxT_struct *xT_s,
                       int    nrhs, clsumBmod_buff_t* lbmod_buf,
                       cLUstruct_t * LUstruct,
                       ctrf3Dpartition_t*  trf3Dpartition,
                       gridinfo3d_t* grid3d, SuperLUStat_t * stat);
extern int_t clsumForestBsolve(int_t k, int_t treeId,
                       complex *lsum, complex *x,  cxT_struct *xT_s,int    nrhs, clsumBmod_buff_t* lbmod_buf,
                       cLUstruct_t * LUstruct,
                       ctrf3Dpartition_t*  trf3Dpartition,
                       gridinfo3d_t* grid3d, SuperLUStat_t * stat);

extern int_t  cbCastXk2Pck  (int_t k, cxT_struct *xT_s, int nrhs,
                     cLUstruct_t * LUstruct, gridinfo_t * grid, xtrsTimer_t *xtrsTimer);

extern int_t  clsumReducePrK (int_t k, complex*x, complex* lsum, complex* recvbuf, int nrhs,
                      cLUstruct_t * LUstruct, gridinfo_t * grid, xtrsTimer_t *xtrsTimer);

extern int_t cnonLeafForestForwardSolve3d( int_t treeId,  cLUstruct_t * LUstruct,
                                   cScalePermstruct_t * ScalePermstruct,
                                   ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                                   complex * x, complex * lsum,
                                   cxT_struct *xT_s,
                                   complex * recvbuf, complex* rtemp,
                                   MPI_Request * send_req,
                                   int nrhs,
                                   cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);
extern int_t cleafForestForwardSolve3d(superlu_dist_options_t *options, int_t treeId, int_t n,  cLUstruct_t * LUstruct,
                               cScalePermstruct_t * ScalePermstruct,
                               ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                               complex * x, complex * lsum, complex * recvbuf, complex* rtemp,
                               MPI_Request * send_req,
                               int nrhs,
                               cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);


extern int ctrs_compute_communication_structure(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                           int* supernodeMask, gridinfo_t *grid);
extern int_t creduceSolvedX_newsolve(superlu_dist_options_t *options, int_t treeId, int_t sender, int_t receiver, complex* x, int nrhs,
                      ctrf3Dpartition_t*  trf3Dpartition, cLUstruct_t* LUstruct, gridinfo3d_t* grid3d, complex* recvbuf, xtrsTimer_t *xtrsTimer);

extern void clsum_fmod_leaf (
  int_t treeId,
  ctrf3Dpartition_t*  trf3Dpartition,
    complex *lsum,    /* Sum of local modifications.                        */
    complex *x,       /* X array (local)                                    */
    complex *xk,      /* X[k].                                              */
    complex *rtemp,   /* Result of full matrix-vector multiply.             */
    int   nrhs,      /* Number of right-hand sides.                        */
    int   knsupc,    /* Size of supernode k.                               */
    int_t k,         /* The k-th component of X.                           */
    int *fmod,     /* Modification count for L-solve.                    */
    int_t nlb,       /* Number of L blocks.                                */
    int_t lptr,      /* Starting position in lsub[*].                      */
    int_t luptr,     /* Starting position in lusup[*].                     */
    int_t *xsup,
    gridinfo_t *grid,
    cLocalLU_t *Llu,
    MPI_Request send_req[], /* input/output */
    SuperLUStat_t *stat, xtrsTimer_t *xtrsTimer);

extern void clsum_fmod_leaf_newsolve (
    ctrf3Dpartition_t*  trf3Dpartition,
    complex *lsum,    /* Sum of local modifications.                        */
    complex *x,       /* X array (local)                                    */
    complex *xk,      /* X[k].                                              */
    complex *rtemp,   /* Result of full matrix-vector multiply.             */
    int   nrhs,      /* Number of right-hand sides.                        */
    int   knsupc,    /* Size of supernode k.                               */
    int_t k,         /* The k-th component of X.                           */
    int *fmod,     /* Modification count for L-solve.                    */
    int_t nlb,       /* Number of L blocks.                                */
    int_t lptr,      /* Starting position in lsub[*].                      */
    int_t luptr,     /* Starting position in lusup[*].                     */
    int_t *xsup,
    gridinfo_t *grid,
    cLocalLU_t *Llu,
    MPI_Request send_req[], /* input/output */
    SuperLUStat_t *stat,xtrsTimer_t *xtrsTimer);


extern void clsum_bmod_GG
(
    complex *lsum,        /* Sum of local modifications.                    */
    complex *x,           /* X array (local).                               */
    complex *xk,          /* X[k].                                          */
    int    nrhs,          /* Number of right-hand sides.                    */
    clsumBmod_buff_t* lbmod_buf,
    int_t  k,            /* The k-th component of X.                       */
    int  *bmod,        /* Modification count for L-solve.                */
    int_t  *Urbs,        /* Number of row blocks in each block column of U.*/
    Ucb_indptr_t **Ucb_indptr,/* Vertical linked list pointing to Uindex[].*/
    int_t  **Ucb_valptr, /* Vertical linked list pointing to Unzval[].     */
    int_t  *xsup,
    gridinfo_t *grid,
    cLocalLU_t *Llu,
    MPI_Request send_req[], /* input/output */
    SuperLUStat_t *stat, xtrsTimer_t *xtrsTimer);

extern void clsum_bmod_GG_newsolve (
    ctrf3Dpartition_t*  trf3Dpartition,
    complex *lsum,        /* Sum of local modifications.                    */
    complex *x,           /* X array (local).                               */
    complex *xk,          /* X[k].                                          */
    int    nrhs,          /* Number of right-hand sides.                    */
    clsumBmod_buff_t* lbmod_buf,
    int_t  k,            /* The k-th component of X.                       */
    int  *bmod,        /* Modification count for L-solve.                */
    int_t  *Urbs,        /* Number of row blocks in each block column of U.*/
    Ucb_indptr_t **Ucb_indptr,/* Vertical linked list pointing to Uindex[].*/
    int_t  **Ucb_valptr, /* Vertical linked list pointing to Unzval[].     */
    int_t  *xsup,
    gridinfo_t *grid,
    cLocalLU_t *Llu,
    MPI_Request send_req[], /* input/output */
    SuperLUStat_t *stat
    , xtrsTimer_t *xtrsTimer);

extern int_t
pcReDistribute3d_B_to_X (complex *B, int_t m_loc, int nrhs, int_t ldb,
                       int_t fst_row, int_t * ilsum, complex *x,
                       cScalePermstruct_t * ScalePermstruct,
                       Glu_persist_t * Glu_persist,
                       gridinfo3d_t * grid3d, cSOLVEstruct_t * SOLVEstruct);


extern int_t
pcReDistribute3d_X_to_B (int_t n, complex *B, int_t m_loc, int_t ldb,
                       int_t fst_row, int nrhs, complex *x, int_t * ilsum,
                       cScalePermstruct_t * ScalePermstruct,
                       Glu_persist_t * Glu_persist, gridinfo3d_t * grid3d,
                       cSOLVEstruct_t * SOLVEstruct);

extern void
pcgstrs3d (superlu_dist_options_t *, int_t n, cLUstruct_t * LUstruct,
           cScalePermstruct_t * ScalePermstruct,
           ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d, complex *B,
           int_t m_loc, int_t fst_row, int_t ldb, int nrhs,
           cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, int *info);

extern void
pcgstrs3d_newsolve (superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
           cScalePermstruct_t * ScalePermstruct,
           ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d, complex *B,
           int_t m_loc, int_t fst_row, int_t ldb, int nrhs,
           cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, int *info);

extern int_t pcgsTrBackSolve3d(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                        cScalePermstruct_t * ScalePermstruct,
                        ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                        complex *x3d, complex *lsum3d,
                        cxT_struct *xT_s,
                        complex * recvbuf,
                        MPI_Request * send_req, int nrhs,
                        cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

extern int_t pcgsTrForwardSolve3d(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                           cScalePermstruct_t * ScalePermstruct,
                           ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                           complex *x3d, complex *lsum3d,
                           cxT_struct *xT_s,
                           complex * recvbuf,
                           MPI_Request * send_req, int nrhs,
                           cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

extern int_t pcgsTrForwardSolve3d_newsolve(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                           cScalePermstruct_t * ScalePermstruct,
                           ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                           complex *x3d, complex *lsum3d,
                           complex * recvbuf,
                           MPI_Request * send_req, int nrhs,
                           cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

extern int_t pcgsTrBackSolve3d_newsolve(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                        ctrf3Dpartition_t*  trf3Dpartition, gridinfo3d_t *grid3d,
                        complex *x3d, complex *lsum3d,
                        complex * recvbuf,
                        MPI_Request * send_req, int nrhs,
                        cSOLVEstruct_t * SOLVEstruct, SuperLUStat_t * stat, xtrsTimer_t *xtrsTimer);

int_t cbroadcastAncestor3d( ctrf3Dpartition_t*  trf3Dpartition,
			   cLUstruct_t* LUstruct, gridinfo3d_t* grid3d, SCT_t* SCT );

extern int_t clocalSolveXkYk( trtype_t trtype, int_t k, complex* x, int nrhs,
                      cLUstruct_t * LUstruct, gridinfo_t * grid,
                      SuperLUStat_t * stat);

extern int_t ciBcastXk2Pck(int_t k, complex* x, int nrhs,
                   int** sendList, MPI_Request *send_req,
                   cLUstruct_t * LUstruct, gridinfo_t * grid,xtrsTimer_t *xtrsTimer);

extern int_t ctrs_B_init3d(int_t nsupers, complex* x, int nrhs, cLUstruct_t * LUstruct, gridinfo3d_t *grid3d);
extern int_t ctrs_X_gather3d(superlu_dist_options_t *options, complex* x, int nrhs, ctrf3Dpartition_t*  trf3Dpartition,
	                     cLUstruct_t* LUstruct,
	                     gridinfo3d_t* grid3d, xtrsTimer_t *xtrsTimer);
extern int_t cfsolveReduceLsum3d(int_t treeId, int_t sender, int_t receiver, complex* lsum, complex* recvbuf, int nrhs,
                         ctrf3Dpartition_t*  trf3Dpartition, cLUstruct_t* LUstruct,
                          gridinfo3d_t* grid3d,xtrsTimer_t *xtrsTimer);

extern int_t cbsolve_Xt_bcast(int_t ilvl, cxT_struct *xT_s, int nrhs, ctrf3Dpartition_t*  trf3Dpartition,
                     cLUstruct_t * LUstruct,gridinfo3d_t* grid3d , xtrsTimer_t *xtrsTimer);

extern int_t cp2pSolvedX3d(int_t treeId, int_t sender, int_t receiver, complex* x, int nrhs,
                      ctrf3Dpartition_t*  trf3Dpartition, cLUstruct_t* LUstruct, gridinfo3d_t* grid3d, xtrsTimer_t *xtrsTimer);

/* Memory-related */
extern complex  *complexMalloc_dist(int_t);
extern complex  *complexCalloc_dist(int_t);
extern float  *floatMalloc_dist(int_t);
extern float  *floatCalloc_dist(int_t);
extern void  *cuser_malloc_dist (int_t, int_t);
extern void  cuser_free_dist (int_t, int_t);
extern int_t cQuerySpace_dist(int_t, cLUstruct_t *, gridinfo_t *,
			      SuperLUStat_t *, superlu_dist_mem_usage_t *);

/* Auxiliary routines */

extern void cClone_CompRowLoc_Matrix_dist(SuperMatrix *, SuperMatrix *);
extern void cCopy_CompRowLoc_Matrix_dist(SuperMatrix *, SuperMatrix *);
extern void cZero_CompRowLoc_Matrix_dist(SuperMatrix *);
extern void cScaleAddId_CompRowLoc_Matrix_dist(SuperMatrix *, complex);
extern void cScaleAdd_CompRowLoc_Matrix_dist(SuperMatrix *, SuperMatrix *, complex);
extern void cZeroLblocks(int, int, gridinfo_t *, cLUstruct_t *);
extern void cZeroUblocks(int iam, int n, gridinfo_t *, cLUstruct_t *);
extern float cMaxAbsLij(int iam, int n, Glu_persist_t *,
		 cLUstruct_t *, gridinfo_t *);
extern float cMaxAbsUij(int iam, int n, Glu_persist_t *,
		 cLUstruct_t *, gridinfo_t *);
extern void    cfill_dist (complex *, int_t, complex);
extern void    cinf_norm_error_dist (int_t, int_t, complex*, int_t,
                                     complex*, int_t, gridinfo_t*);
extern void    pcinf_norm_error(int, int_t, int_t, complex [], int_t,
				complex [], int_t , MPI_Comm);
extern void  creadhb_dist (int, FILE *, int_t *, int_t *, int_t *,
			   complex **, int_t **, int_t **);
extern void  creadtriple_dist(FILE *, int_t *, int_t *, int_t *,
			 complex **, int_t **, int_t **);
extern void  creadtriple_noheader(FILE *, int_t *, int_t *, int_t *,
			 complex **, int_t **, int_t **);
extern void  creadrb_dist(int, FILE *, int_t *, int_t *, int_t *,
		     complex **, int_t **, int_t **);
extern void  creadMM_dist(FILE *, int_t *, int_t *, int_t *,
	                  complex **, int_t **, int_t **);
extern int  cread_binary(FILE *, int_t *, int_t *, int_t *,
	                  complex **, int_t **, int_t **);
extern int
cwrite_binary_withname(int_t n, int_t nnz,
	      complex *values, int_t *rowind, int_t *colptr, char *newfile);
	      
extern void validateInput_pcgssvx3d(superlu_dist_options_t *, SuperMatrix *A,
       int ldb, int nrhs, gridinfo3d_t *, int *info);
extern void callocScalePermstruct_RC(cScalePermstruct_t *, int_t m, int_t n);
extern void cscaleMatrixDiagonally(fact_t Fact, cScalePermstruct_t *, SuperMatrix *,
       	    		SuperLUStat_t *, gridinfo_t *, int *rowequ, int *colequ, int *iinfo);
extern void cperform_row_permutation(superlu_dist_options_t *, fact_t Fact,
           cScalePermstruct_t *, cLUstruct_t *LUstruct, int_t m, int_t n,
	       gridinfo_t *, SuperMatrix *A, SuperMatrix *GA, SuperLUStat_t *,
	       int job, int Equil, int *rowequ, int *colequ, int *iinfo);
extern float ccomputeA_Norm(int notran, SuperMatrix *, gridinfo_t *);

/* Distribute the data for numerical factorization */
extern float cdist_psymbtonum(superlu_dist_options_t *, int_t, SuperMatrix *,
                                cScalePermstruct_t *, Pslu_freeable_t *,
                                cLUstruct_t *, gridinfo_t *);
extern void pcGetDiagU(int_t, cLUstruct_t *, gridinfo_t *, complex *);

extern int  c_c2cpp_GetHWPM(SuperMatrix *, gridinfo_t *, cScalePermstruct_t *);

/* Routines for debugging */
extern void  cPrintLblocks(int, int_t, gridinfo_t *, Glu_persist_t *,
		 	   cLocalLU_t *);
extern void  cPrintUblocks(int, int_t, gridinfo_t *, Glu_persist_t *,
			   cLocalLU_t *);
extern void  cPrint_CompCol_Matrix_dist(SuperMatrix *);
extern void  cPrint_CompCol_triplet(SuperMatrix *);
extern void  file_cPrint_NCPformat_triplet(FILE *, SuperMatrix *);
extern void  cPrint_Dense_Matrix_dist(SuperMatrix *);
extern int   cPrint_CompRowLoc_Matrix_dist(SuperMatrix *);
extern int   file_cPrint_CompRowLoc_Matrix_dist(FILE *fp, SuperMatrix *A);
extern void  PrintComplex(char *, int_t, complex *);
extern int   file_PrintComplex(FILE *fp, char *, int_t, complex *);

extern void cGenCOOLblocks(int, int_t, gridinfo_t*,
		  Glu_persist_t*, cLocalLU_t *, int_t** , int_t** , complex ** , int_t* , int_t* );
extern void cGenCSCLblocks(int, int_t, gridinfo_t*,
		  Glu_persist_t*, cLocalLU_t *, complex **, int_t **, int_t **, int_t*, int_t*);
extern void cGenCSRLblocks(int, int_t, gridinfo_t*,
		  Glu_persist_t*, cLocalLU_t *, complex **, int_t **, int_t **, int_t*, int_t*);

/* multi-GPU */
#ifdef GPU_ACC
// extern void create_nv_buffer(int* , int*, int* , int* );
extern void nv_init_wrapper(MPI_Comm);
// extern void nv_init_wrapper(int* c, char *v[], int* omp_mpi_level);
extern void cprepare_multiGPU_buffers(int,int,int,int,int,int);
extern void cdelete_multiGPU_buffers();
#endif

/* BLAS */

#ifdef USE_VENDOR_BLAS
extern void cgemm_(const char*, const char*, const int*, const int*, const int*,
                  const complex*, const complex*, const int*, const complex*,
                  const int*, const complex*, complex*, const int*, int, int);
extern void ctrsv_(char*, char*, char*, int*, complex*, int*,
                  complex*, int*, int, int, int);
extern void ctrsm_(const char*, const char*, const char*, const char*,
                  const int*, const int*, const complex*, const complex*, const int*,
		  complex*, const int*, int, int, int, int);
extern void cgemv_(const char *, const int *, const int *, const complex *,
                  const complex *a, const int *, const complex *, const int *,
		  const complex *, complex *, const int *, int);

#else
extern int cgemm_(const char*, const char*, const int*, const int*, const int*,
                   const complex*,  const complex*,  const int*,  const complex*,
                   const int*,  const complex*, complex*, const int*);
extern int ctrsv_(char*, char*, char*, int*, complex*, int*,
                  complex*, int*);
extern int ctrsm_(const char*, const char*, const char*, const char*,
                  const int*, const int*, const complex*, const complex*, const int*,
		  complex*, const int*);
extern void cgemv_(const char *, const int *, const int *, const complex *,
                  const complex *a, const int *, const complex *, const int *,
		  const complex *, complex *, const int *);
#endif

extern void cgeru_(const int*, const int*, const complex*,
                 const complex*, const int*, const complex*, const int*,
		 complex*, const int*);

extern int cscal_(const int *n, const complex *alpha, complex *dx, const int *incx);
extern int caxpy_(const int *n, const complex *alpha, const complex *x,
	               const int *incx, complex *y, const int *incy);

/* SuperLU BLAS interface: csuperlu_blas.c  */
extern int superlu_cgemm(const char *transa, const char *transb,
                  int m, int n, int k, complex alpha, complex *a,
                  int lda, complex *b, int ldb, complex beta, complex *c, int ldc);
extern int superlu_ctrsm(const char *sideRL, const char *uplo,
                  const char *transa, const char *diag, const int m, const int n,
                  const complex alpha, const complex *a,
                  const int lda, complex *b, const int ldb);
extern int superlu_cger(const int m, const int n, const complex alpha,
                 const complex *x, const int incx, const complex *y,
                 const int incy, complex *a, const int lda);
extern int superlu_cscal(const int n, const complex alpha, complex *x, const int incx);
extern int superlu_caxpy(const int n, const complex alpha,
    const complex *x, const int incx, complex *y, const int incy);
extern int superlu_cgemv(const char *trans, const int m,
                  const int n, const complex alpha, const complex *a,
                  const int lda, const complex *x, const int incx,
                  const complex beta, complex *y, const int incy);
extern int superlu_ctrsv(char *uplo, char *trans, char *diag,
                  int n, complex *a, int lda, complex *x, int incx);

#ifdef SLU_HAVE_LAPACK
extern void ctrtri_(char*, char*, int*, complex*, int*, int*);
#endif

/*==== For 3D code ====*/
extern int ccreate_matrix3d(SuperMatrix *A, int nrhs, complex **rhs,
                     int *ldb, complex **x, int *ldx,
                     FILE *fp, gridinfo3d_t *grid3d);
extern int ccreate_matrix_postfix3d(SuperMatrix *A, int nrhs, complex **rhs,
                           int *ldb, complex **x, int *ldx,
                           FILE *fp, char * postfix, gridinfo3d_t *grid3d);
extern int ccreate_block_diag_3d(SuperMatrix *A, int batchCount, int nrhs, complex **rhs,
				 int *ldb, complex **x, int *ldx,
				 FILE *fp, char * postfix, gridinfo3d_t *grid3d);
extern int ccreate_batch_systems(handle_t *SparseMatrix_handles, int batchCount,
				 int nrhs, complex **rhs, int *ldb, complex **x, int *ldx,
				 FILE *fp, char * postfix, gridinfo3d_t *grid3d);
extern int ccreate_batch_systems_multiple(handle_t *SparseMatrix_handles, int batchCount,
                 int nrhs, complex **RHSptr, int *ldRHS, complex **xtrue, int *ldX,
                 FILE **fp, char * postfix, gridinfo3d_t *grid3d);
/* One time step of a batch whose right-hand sides (and optionally the reference
   solutions) are read from their own files rather than generated. */
extern int ccreate_batch_systems_rhsfile(handle_t *SparseMatrix_handles, int batchCount,
                 int nrhs, complex **RHSptr, int *ldRHS, complex **xtrue, int *ldX,
                 FILE **fpA, FILE **fpB, FILE **fpX, char * postfix,
                 gridinfo3d_t *grid3d);
extern void cbatch_systems_free(handle_t *SparseMatrix_handles, int batchCount,
                 complex **RHSptr, complex **xtrue);

/* Matrix distributed in NRformat_loc in 3D process grid. It converts
   it to a NRformat_loc distributed in 2D grid in grid-0 */
extern void cGatherNRformat_loc3d(fact_t Fact, NRformat_loc *A, complex *B,
				   int ldb, int nrhs, gridinfo3d_t *grid3d,
				   NRformat_loc3d **);
extern void cGatherNRformat_loc3d_allgrid(superlu_dist_options_t *options,
				   fact_t Fact, NRformat_loc *A, complex *B,
				   int ldb, int nrhs, gridinfo3d_t *grid3d,
				   NRformat_loc3d **);
extern int cScatter_B3d(superlu_dist_options_t *options,
			NRformat_loc3d *A3d, gridinfo3d_t *grid3d);

extern void pcgssvx3d (superlu_dist_options_t *, SuperMatrix *,
		       cScalePermstruct_t *, complex B[], int ldb, int nrhs,
		       gridinfo3d_t *, cLUstruct_t *, cSOLVEstruct_t *,
		       float *berr, SuperLUStat_t *, int *info);
extern int_t pcgstrf3d(superlu_dist_options_t *, int m, int n, float anorm,
		       ctrf3Dpartition_t*, SCT_t *, cLUstruct_t *,
		       gridinfo3d_t *, SuperLUStat_t *, int *);
extern void cInit_HyP(superlu_dist_options_t *, HyP_t* HyP, cLocalLU_t *Llu, int_t mcb, int_t mrb);
extern void Free_HyP(HyP_t* HyP);
extern int updateDirtyBit(int_t k0, HyP_t* HyP, gridinfo_t* grid);

    /* from scatter.h */
extern void
cblock_gemm_scatter( int_t lb, int_t j, Ublock_info_t *Ublock_info,
                    Remain_info_t *Remain_info, complex *L_mat, int ldl,
                    complex *U_mat, int ldu,  complex *bigV,
                    // int_t jj0,
                    int_t knsupc,  int_t klst,
                    int_t *lsub, int_t *usub, int_t ldt,
                    int_t thread_id,
                    int *indirect, int *indirect2,
                    int_t **Lrowind_bc_ptr, complex **Lnzval_bc_ptr,
                    int_t **Ufstnz_br_ptr, complex **Unzval_br_ptr,
                    int_t *xsup, gridinfo_t *, SuperLUStat_t *
#ifdef SCATTER_PROFILE
                    , double *Host_TheadScatterMOP, double *Host_TheadScatterTimer
#endif
                  );

#ifdef _OPENMP
/*this version uses a lock to prevent multiple thread updating the same block*/
extern void
cblock_gemm_scatter_lock( int_t lb, int_t j, omp_lock_t* lock,
                         Ublock_info_t *Ublock_info,  Remain_info_t *Remain_info,
                         complex *L_mat, int_t ldl, complex *U_mat, int_t ldu,
                         complex *bigV,
                         // int_t jj0,
                         int_t knsupc,  int_t klst,
                         int_t *lsub, int_t *usub, int_t ldt,
                         int_t thread_id,
                         int *indirect, int *indirect2,
                         int_t **Lrowind_bc_ptr, complex **Lnzval_bc_ptr,
                         int_t **Ufstnz_br_ptr, complex **Unzval_br_ptr,
                         int_t *xsup, gridinfo_t *
#ifdef SCATTER_PROFILE
                         , double *Host_TheadScatterMOP, double *Host_TheadScatterTimer
#endif
                       );
#endif

extern int_t
cblock_gemm_scatterTopLeft( int_t lb,  int_t j, complex* bigV,
				 int_t knsupc,  int_t klst, int_t* lsub,
                                 int_t * usub, int_t ldt,
				 int* indirect, int* indirect2,
                                 HyP_t* HyP, cLUstruct_t *, gridinfo_t*,
                                 SCT_t*SCT, SuperLUStat_t *
                               );
extern int_t
cblock_gemm_scatterTopRight( int_t lb,  int_t j, complex* bigV,
				  int_t knsupc,  int_t klst, int_t* lsub,
                                  int_t * usub, int_t ldt,
				  int* indirect, int* indirect2,
                                  HyP_t* HyP, cLUstruct_t *, gridinfo_t*,
                                  SCT_t*SCT, SuperLUStat_t * );
extern int_t
cblock_gemm_scatterBottomLeft( int_t lb,  int_t j, complex* bigV,
				    int_t knsupc,  int_t klst, int_t* lsub,
                                    int_t * usub, int_t ldt,
				    int* indirect, int* indirect2,
                                    HyP_t* HyP, cLUstruct_t *, gridinfo_t*,
                                    SCT_t*SCT, SuperLUStat_t * );
extern int_t
cblock_gemm_scatterBottomRight( int_t lb,  int_t j, complex* bigV,
				     int_t knsupc,  int_t klst, int_t* lsub,
                                     int_t * usub, int_t ldt,
				     int* indirect, int* indirect2,
                                     HyP_t* HyP, cLUstruct_t *, gridinfo_t*,
                                     SCT_t*SCT, SuperLUStat_t * );

    /* from gather.h */
extern void cgather_u(int_t num_u_blks,
              Ublock_info_t *Ublock_info, int_t * usub,
              complex *uval,  complex *bigU,  int_t ldu,
              int_t *xsup, int_t klst                /* for SuperSize */
             );

extern void cgather_l( int_t num_LBlk, int_t knsupc,
               Remain_info_t *L_info,
               complex * lval, int_t LD_lval,
               complex * L_buff );

extern void cRgather_L(int_t k, int_t *lsub, complex *lusup, gEtreeInfo_t*,
		      Glu_persist_t *, gridinfo_t *, HyP_t *,
		      int_t *myIperm, int_t *iperm_c_supno );
extern void cRgather_U(int_t k, int_t jj0, int_t *usub, complex *uval,
		      complex *bigU, gEtreeInfo_t*, Glu_persist_t *,
		      gridinfo_t *, HyP_t *, int_t *myIperm,
		      int_t *iperm_c_supno, int_t *perm_u);

    /* from pxdistribute3d.h */
extern void cbcastPermutedSparseA(SuperMatrix *A,
                          cScalePermstruct_t *ScalePermstruct,
                          Glu_freeable_t *Glu_freeable,
                          cLUstruct_t *LUstruct, gridinfo3d_t *grid3d);

extern void cnewTrfPartitionInit(int_t nsupers,  cLUstruct_t *LUstruct, gridinfo3d_t *grid3d);
extern void cnewTrfPartitionInitFromSetree(int_t nsupers,
                                           const int_t *setree,
                                           cLUstruct_t *LUstruct,
                                           gridinfo3d_t *grid3d);
/* Parallel symbolic factorization in the 3D driver */
extern float cdist_symbLU(superlu_dist_options_t *, int_t,
                          Pslu_freeable_t *, Glu_persist_t *,
                          int_t **, int_t **, int_t **, int_t **,
                          gridinfo_t *);
extern int_t *cdist_build_supno_tree(int_t, int_t, const int_t *,
                                     const int_t *, int, const int_t *,
                                     const int_t *, const int_t *,
                                     const int_t *, Glu_persist_t *,
                                     gridinfo_t *);
extern float cdist_psymbtonum3d(superlu_dist_options_t *, int_t,
                                SuperMatrix *, cScalePermstruct_t *,
                                int_t *, int_t *, int_t *, int_t *, float,
                                cLUstruct_t *, gridinfo3d_t *);
extern void cbcastDistSymbLU(SuperMatrix *, cScalePermstruct_t *,
                             cLUstruct_t *, int_t **, int_t **,
                             int_t **, int_t **, float *, int_t **,
                             gridinfo3d_t *);


    /* from xtrf3Dpartition.h */
extern ctrf3Dpartition_t* cinitTrf3Dpartition(int_t nsupers,
					     superlu_dist_options_t *options,
					     cLUstruct_t *LUstruct, gridinfo3d_t * grid3d);
extern ctrf3Dpartition_t* cinitTrf3Dpartition_allgrid(int_t n,
					     superlu_dist_options_t *options,
					     cLUstruct_t *LUstruct, gridinfo3d_t * grid3d);
extern ctrf3Dpartition_t* cinitTrf3DpartitionLUstructgrid0(int_t n,
					     superlu_dist_options_t *options,
					     cLUstruct_t *LUstruct, gridinfo3d_t * grid3d);
extern void cDestroy_trf3Dpartition(ctrf3Dpartition_t *trf3Dpartition);

extern void c3D_printMemUse(ctrf3Dpartition_t*  trf3Dpartition,
			    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d);

//extern int* getLastDep(gridinfo_t *grid, SuperLUStat_t *stat,
//		       superlu_dist_options_t *options, cLocalLU_t *Llu,
//		       int_t* xsup, int_t num_look_aheads, int_t nsupers,
//		       int_t * iperm_c_supno);

extern void cinit3DLUstructForest( int_t* myTreeIdxs, int_t* myZeroTrIdxs,
				  sForest_t**  sForests, cLUstruct_t* LUstruct,
				  gridinfo3d_t* grid3d);

extern int_t cgatherAllFactoredLUFr(int_t* myZeroTrIdxs, sForest_t* sForests,
				   cLUstruct_t* LUstruct, gridinfo3d_t* grid3d,
				   SCT_t* SCT );

    /* The following are from pcgstrf2.h */
extern int_t cLpanelUpdate(int_t off0, int_t nsupc, complex* ublk_ptr,
			  int_t ld_ujrow, complex* lusup, int_t nsupr, SCT_t*);
extern void cgstrf2(int_t k, complex* diagBlk, int_t LDA, complex* BlockUfactor, int_t LDU,
            double thresh, int_t* xsup, superlu_dist_options_t *options,
            SuperLUStat_t *stat, int *info);
extern void Local_Cgstrf2(superlu_dist_options_t *options, int_t k,
			  double thresh, complex *BlockUFactor, Glu_persist_t *,
			  gridinfo_t *, cLocalLU_t *,
                          SuperLUStat_t *, int *info, SCT_t*);
extern int_t cTrs2_GatherU(int_t iukp, int_t rukp, int_t klst,
			  int_t nsupc, int_t ldu, int_t *usub,
			  complex* uval, complex *tempv);
extern int_t cTrs2_ScatterU(int_t iukp, int_t rukp, int_t klst,
			   int_t nsupc, int_t ldu, int_t *usub,
			   complex* uval, complex *tempv);
extern int_t cTrs2_GatherTrsmScatter(int_t klst, int_t iukp, int_t rukp,
                             int_t *usub, complex* uval, complex *tempv,
                             int_t knsupc, int nsupr, complex* lusup,
                             Glu_persist_t *Glu_persist)  ;
extern void pcgstrs2
#ifdef _CRAY
(
    int_t m, int_t k0, int_t k, Glu_persist_t *Glu_persist, gridinfo_t *grid,
    cLocalLU_t *Llu, SuperLUStat_t *stat, _fcd ftcs1, _fcd ftcs2, _fcd ftcs3
);
#else
(
    int_t m, int_t k0, int_t k, Glu_persist_t *Glu_persist, gridinfo_t *grid,
    cLocalLU_t *Llu, SuperLUStat_t *stat
);
#endif

extern void pcgstrf2(superlu_dist_options_t *, int_t nsupers, int_t k0,
		     int_t k, double thresh, Glu_persist_t *, gridinfo_t *,
		     cLocalLU_t *, MPI_Request *, int, SuperLUStat_t *, int *);

    /* from p3dcomm.h */
extern int_t cAllocLlu_3d(int_t nsupers, cLUstruct_t * LUstruct, gridinfo3d_t* grid3d);
extern int_t cp3dScatter(int_t n, cLUstruct_t * LUstruct, gridinfo3d_t* grid3d, int *supernodeMask);
extern int_t cscatter3dLPanels(int_t nsupers,
                       cLUstruct_t * LUstruct, gridinfo3d_t* grid3d, int *supernodeMask);
extern int_t cscatter3dUPanels(int_t nsupers,
                       cLUstruct_t * LUstruct, gridinfo3d_t* grid3d, int *supernodeMask);
extern int_t ccollect3dLpanels(int_t layer, int_t nsupers, cLUstruct_t * LUstruct, gridinfo3d_t* grid3d);
extern int_t ccollect3dUpanels(int_t layer, int_t nsupers, cLUstruct_t * LUstruct, gridinfo3d_t* grid3d);
extern int_t cp3dCollect(int_t layer, int_t n, cLUstruct_t * LUstruct, gridinfo3d_t* grid3d);
/*zero out LU non zero entries*/
extern int_t czeroSetLU(int_t nnodes, int_t* nodeList , cLUstruct_t *, gridinfo3d_t*);
extern int cAllocGlu_3d(int_t n, int_t nsupers, cLUstruct_t *);
extern int cDeAllocLlu_3d(int_t n, cLUstruct_t *, gridinfo3d_t*);
extern int cDeAllocGlu_3d(cLUstruct_t *);

/* Reduces L and U panels of nodes in the List nodeList (size=nnnodes)
receiver[L(nodelist)] =sender[L(nodelist)] +receiver[L(nodelist)]
receiver[U(nodelist)] =sender[U(nodelist)] +receiver[U(nodelist)]
*/
int_t creduceAncestors3d(int_t sender, int_t receiver,
                        int_t nnodes, int_t* nodeList,
                        complex* Lval_buf, complex* Uval_buf,
                        cLUstruct_t* LUstruct,  gridinfo3d_t* grid3d, SCT_t* SCT);
/*reduces all nodelists required in a level*/
extern int creduceAllAncestors3d(int_t ilvl, int_t* myNodeCount,
                           int_t** treePerm,
                           cLUValSubBuf_t* LUvsb,
                           cLUstruct_t* LUstruct,
                           gridinfo3d_t* grid3d,
                           SCT_t* SCT );
/*
	Copies factored L and U panels from sender grid to receiver grid
	receiver[L(nodelist)] <-- sender[L(nodelist)];
	receiver[U(nodelist)] <-- sender[U(nodelist)];
*/
int_t cgatherFactoredLU(int_t sender, int_t receiver,
                       int_t nnodes, int_t *nodeList, cLUValSubBuf_t*  LUvsb,
                       cLUstruct_t* LUstruct, gridinfo3d_t* grid3d,SCT_t* SCT );

/*Gathers all the L and U factors to grid 0 for solve stage
	By  repeatidly calling above function*/
int_t cgatherAllFactoredLU(ctrf3Dpartition_t*  trf3Dpartition, cLUstruct_t* LUstruct,
			   gridinfo3d_t* grid3d, SCT_t* SCT );

/*Distributes data in each layer and initilizes ancestors
 as zero in required nodes*/
int_t cinit3DLUstruct( int_t* myTreeIdxs, int_t* myZeroTrIdxs,
                      int_t* nodeCount, int_t** nodeList,
                      cLUstruct_t* LUstruct, gridinfo3d_t* grid3d);

int_t czSendLPanel(int_t k, int_t receiver,
		   cLUstruct_t* LUstruct,  gridinfo3d_t* grid3d, SCT_t* SCT);
int_t czRecvLPanel(int_t k, int_t sender, complex alpha,
                   complex beta, complex* Lval_buf,
		   cLUstruct_t* LUstruct,  gridinfo3d_t* grid3d, SCT_t* SCT);
int_t czSendUPanel(int_t k, int_t receiver,
		   cLUstruct_t* LUstruct,  gridinfo3d_t* grid3d, SCT_t* SCT);
int_t czRecvUPanel(int_t k, int_t sender, complex alpha,
                   complex beta, complex* Uval_buf,
		   cLUstruct_t* LUstruct,  gridinfo3d_t* grid3d, SCT_t* SCT);

    /* from communication_aux.h */
extern int_t cIBcast_LPanel (int_t k, int_t k0, int_t* lsub, complex* lusup,
			     gridinfo_t *, int* msgcnt, MPI_Request *,
			     int **ToSendR, int_t *xsup, int );
extern int_t cBcast_LPanel(int_t k, int_t k0, int_t* lsub, complex* lusup,
			   gridinfo_t *, int* msgcnt, int **ToSendR,
			   int_t *xsup , SCT_t*, int);
extern int_t cIBcast_UPanel(int_t k, int_t k0, int_t* usub, complex* uval,
			    gridinfo_t *, int* msgcnt, MPI_Request *,
			    int *ToSendD, int );
extern int_t cBcast_UPanel(int_t k, int_t k0, int_t* usub, complex* uval,
			   gridinfo_t *, int* msgcnt, int *ToSendD, SCT_t*, int);
extern int_t cIrecv_LPanel (int_t k, int_t k0,  int_t* Lsub_buf,
			    complex* Lval_buf, gridinfo_t *,
			    MPI_Request *, cLocalLU_t *, int);
extern int_t cIrecv_UPanel(int_t k, int_t k0, int_t* Usub_buf, complex*,
			   cLocalLU_t *, gridinfo_t*, MPI_Request *, int);
extern int_t cWait_URecv(MPI_Request *, int* msgcnt, SCT_t *);
extern int_t cWait_LRecv(MPI_Request*, int* msgcnt, int* msgcntsU,
			 gridinfo_t *, SCT_t*);
extern int_t cISend_UDiagBlock(int_t k0, complex *ublk_ptr, int_t size,
			       MPI_Request *, gridinfo_t *, int);
extern int_t cRecv_UDiagBlock(int_t k0, complex *ublk_ptr, int_t size,
			      int_t src, gridinfo_t *, SCT_t*, int);
extern int_t cPackLBlock(int_t k, complex* Dest, Glu_persist_t *,
			 gridinfo_t *, cLocalLU_t *);
extern int_t cISend_LDiagBlock(int_t k0, complex *lblk_ptr, int_t size,
			       MPI_Request *, gridinfo_t *, int);
extern int_t cIRecv_UDiagBlock(int_t k0, complex *ublk_ptr, int_t size,
			       int_t src, MPI_Request *, gridinfo_t *,
			       SCT_t*, int);
extern int_t cIRecv_LDiagBlock(int_t k0, complex *L_blk_ptr, int_t size,
			       int_t src, MPI_Request *, gridinfo_t*, SCT_t*, int);
extern int_t cUDiagBlockRecvWait( int_t k,  int* IrecvPlcd_D, int* factored_L,
				  MPI_Request *, gridinfo_t *, cLUstruct_t *, SCT_t *);

#if (MPI_VERSION>2)
extern int_t cIBcast_UDiagBlock(int_t k, complex *ublk_ptr, int_t size,
				MPI_Request *, gridinfo_t *);
extern int_t cIBcast_LDiagBlock(int_t k, complex *lblk_ptr, int_t size,
			       MPI_Request *, gridinfo_t *);
#endif

    /* from trfCommWrapper.h */
extern int_t cDiagFactIBCast(int_t k,  int_t k0,
			     complex *BlockUFactor, complex *BlockLFactor,
			     int* IrecvPlcd_D, MPI_Request *, MPI_Request *,
			     MPI_Request *, MPI_Request *, gridinfo_t *,
			     superlu_dist_options_t *, double thresh,
			     cLUstruct_t *LUstruct, SuperLUStat_t *, int *info,
			     SCT_t *, int tag_ub);
extern int_t cUPanelTrSolve( int_t k, complex* BlockLFactor, complex* bigV,
			     int_t ldt, Ublock_info_t*, gridinfo_t *,
			     cLUstruct_t *, SuperLUStat_t *, SCT_t *);
extern int_t cLPanelUpdate(int_t k,  int* IrecvPlcd_D, int* factored_L,
			   MPI_Request *, complex* BlockUFactor, gridinfo_t *,
			   cLUstruct_t *, SCT_t *);
extern int_t cUPanelUpdate(int_t k, int* factored_U, MPI_Request *,
			   complex* BlockLFactor, complex* bigV,
			   int_t ldt, Ublock_info_t*, gridinfo_t *,
			   cLUstruct_t *, SuperLUStat_t *, SCT_t *);
extern int_t cIBcastRecvLPanel(int_t k, int_t k0, int* msgcnt,
			       MPI_Request *, MPI_Request *,
			       int_t* Lsub_buf, complex* Lval_buf,
			      int * factored, gridinfo_t *, cLUstruct_t *,
			      SCT_t *, int tag_ub);
extern int_t cIBcastRecvUPanel(int_t k, int_t k0, int* msgcnt, MPI_Request *,
			       MPI_Request *, int_t* Usub_buf, complex* Uval_buf,
			       gridinfo_t *, cLUstruct_t *, SCT_t *, int tag_ub);
extern int_t cWaitL(int_t k, int* msgcnt, int* msgcntU, MPI_Request *,
		    MPI_Request *, gridinfo_t *, cLUstruct_t *, SCT_t *);
extern int_t cWaitU(int_t k, int* msgcnt, MPI_Request *, MPI_Request *,
		   gridinfo_t *, cLUstruct_t *, SCT_t *);
extern int_t cLPanelTrSolve(int_t k, int* factored_L, complex* BlockUFactor,
			    gridinfo_t *, cLUstruct_t *);

    /* from trfAux.h */
extern int getNsupers(int, Glu_persist_t *);
extern int_t initPackLUInfo(int_t nsupers, packLUInfo_t* packLUInfo);
extern int   freePackLUInfo(packLUInfo_t* packLUInfo);
extern int_t cSchurComplementSetup(int_t k, int *msgcnt, Ublock_info_t*,
				   Remain_info_t*, uPanelInfo_t *,
				   lPanelInfo_t *, int_t*, int_t *, int_t *,
				   complex *bigU, int_t* Lsub_buf,
				   complex* Lval_buf, int_t* Usub_buf,
				   complex* Uval_buf, gridinfo_t *, cLUstruct_t *);
extern int_t cSchurComplementSetupGPU(int_t k, msgs_t* msgs, packLUInfo_t*,
				      int_t*, int_t*, int_t*, gEtreeInfo_t*,
				      factNodelists_t*, cscuBufs_t*,
				      cLUValSubBuf_t* LUvsb, gridinfo_t *,
				      cLUstruct_t *, HyP_t*);
extern complex* cgetBigV(int_t, int_t);
extern complex* cgetBigU(superlu_dist_options_t *,
                           int_t, gridinfo_t *, cLUstruct_t *);
// permutation from superLU default

    /* from treeFactorization.h */
extern int_t cLluBufInit(cLUValSubBuf_t*, cLUstruct_t *);
extern int_t cinitScuBufs(superlu_dist_options_t *,
                          int_t ldt, int_t num_threads, int_t nsupers,
			  cscuBufs_t*, cLUstruct_t*, gridinfo_t *);
extern int cfreeScuBufs(cscuBufs_t* scuBufs);

#if 0 // NOT CALLED
// the generic tree factoring code
extern int_t treeFactor(
    int_t nnnodes,          // number of nodes in the tree
    int_t *perm_c_supno,    // list of nodes in the order of factorization
    commRequests_t *comReqs,    // lists of communication requests
    cscuBufs_t *scuBufs,   // contains buffers for schur complement update
    packLUInfo_t*packLUInfo,
    msgs_t*msgs,
    cLUValSubBuf_t* LUvsb,
    cdiagFactBufs_t *dFBuf,
    factStat_t *factStat,
    factNodelists_t  *fNlists,
    superlu_dist_options_t *options,
    int_t * gIperm_c_supno,
    int_t ldt,
    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d, SuperLUStat_t *stat,
    double thresh,  SCT_t *SCT,
    int *info
);
#endif

extern int_t csparseTreeFactor(
    int_t nnodes,          // number of nodes in the tree
    int_t *perm_c_supno,    // list of nodes in the order of factorization
    treeTopoInfo_t* treeTopoInfo,
    commRequests_t *comReqs,    // lists of communication requests
    cscuBufs_t *scuBufs,   // contains buffers for schur complement update
    packLUInfo_t*packLUInfo,
    msgs_t*msgs,
    cLUValSubBuf_t* LUvsb,
    cdiagFactBufs_t *dFBuf,
    factStat_t *factStat,
    factNodelists_t  *fNlists,
    superlu_dist_options_t *options,
    int_t * gIperm_c_supno,
    int_t ldt,
    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d, SuperLUStat_t *stat,
    double thresh,  SCT_t *SCT,
    int *info
);

extern int_t cdenseTreeFactor(
    int_t nnnodes,          // number of nodes in the tree
    int_t *perm_c_supno,    // list of nodes in the order of factorization
    commRequests_t *comReqs,    // lists of communication requests
    cscuBufs_t *scuBufs,   // contains buffers for schur complement update
    packLUInfo_t*packLUInfo,
    msgs_t*msgs,
    cLUValSubBuf_t* LUvsb,
    cdiagFactBufs_t *dFBuf,
    factStat_t *factStat,
    factNodelists_t  *fNlists,
    superlu_dist_options_t *options,
    int_t * gIperm_c_supno,
    int_t ldt,
    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d, SuperLUStat_t *stat,
    double thresh,  SCT_t *SCT, int tag_ub,
    int *info
);

extern int_t csparseTreeFactor_ASYNC(
    sForest_t* sforest,
    commRequests_t **comReqss,    // lists of communication requests // size maxEtree level
    cscuBufs_t *scuBufs,     // contains buffers for schur complement update
    packLUInfo_t*packLUInfo,
    msgs_t**msgss,                  // size=num Look ahead
    cLUValSubBuf_t** LUvsbs,          // size=num Look ahead
    cdiagFactBufs_t **dFBufs,         // size maxEtree level
    factStat_t *factStat,
    factNodelists_t  *fNlists,
    gEtreeInfo_t*   gEtreeInfo,        // global etree info
    superlu_dist_options_t *options,
    int_t * gIperm_c_supno,
    int_t ldt,
    HyP_t* HyP,
    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d, SuperLUStat_t *stat,
    double thresh,  SCT_t *SCT, int tag_ub,
    int *info
);
extern cLUValSubBuf_t** cLluBufInitArr(int_t numLA, cLUstruct_t *LUstruct);
extern int cLluBufFreeArr(int_t numLA, cLUValSubBuf_t **LUvsbs);
extern cdiagFactBufs_t** cinitDiagFactBufsArr(int mxLeafNode, int ldt, gridinfo_t* grid);
extern cdiagFactBufs_t** cinitDiagFactBufsArrMod(int mxLeafNode, int* ldts, gridinfo_t* grid);
extern int cfreeDiagFactBufsArr(int mxLeafNode, cdiagFactBufs_t** dFBufs);
extern int cinitDiagFactBufs(int ldt, cdiagFactBufs_t* dFBuf);
extern int_t checkRecvUDiag(int_t k, commRequests_t *comReqs,
			    gridinfo_t *grid, SCT_t *SCT);
extern int_t checkRecvLDiag(int_t k, commRequests_t *comReqs, gridinfo_t *, SCT_t *);


extern int pcflatten_LDATA(superlu_dist_options_t *options, int_t n, cLUstruct_t * LUstruct,
                           gridinfo_t *grid);
extern void pcconvert_flatten_skyline2UROWDATA(superlu_dist_options_t *, gridinfo_t *,
	                 cLUstruct_t *, SuperLUStat_t *, int n);
extern void pcconvertUROWDATA2skyline(superlu_dist_options_t *, gridinfo_t *,
       	    		cLUstruct_t *, SuperLUStat_t *, int n);

extern int_t
cReDistribute_A(SuperMatrix *A, cScalePermstruct_t *ScalePermstruct,
                Glu_freeable_t *Glu_freeable, int_t *xsup, int_t *supno,
                gridinfo_t *grid, int_t *colptr[], int_t *rowind[],
                complex *a[]);
extern float
pcdistribute3d(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
	     cScalePermstruct_t *ScalePermstruct,
	     Glu_freeable_t *Glu_freeable, cLUstruct_t *LUstruct,
	     gridinfo3d_t *grid3d);


#if 0 // NOT CALLED
/* from ancFactorization.h (not called) */
extern int_t ancestorFactor(
    int_t ilvl,             // level of factorization
    sForest_t* sforest,
    commRequests_t **comReqss,    // lists of communication requests // size maxEtree level
    cscuBufs_t *scuBufs,     // contains buffers for schur complement update
    packLUInfo_t*packLUInfo,
    msgs_t**msgss,                  // size=num Look ahead
    cLUValSubBuf_t** LUvsbs,          // size=num Look ahead
    cdiagFactBufs_t **dFBufs,         // size maxEtree level
    factStat_t *factStat,
    factNodelists_t  *fNlists,
    gEtreeInfo_t*   gEtreeInfo,        // global etree info
    superlu_dist_options_t *options,
    int_t * gIperm_c_supno,
    int_t ldt,
    HyP_t* HyP,
    cLUstruct_t *LUstruct, gridinfo3d_t * grid3d, SuperLUStat_t *stat,
    double thresh,  SCT_t *SCT, int tag_ub, int *info
);
#endif

    /* Batch interface */
extern int pcgssvx3d_csc_batch(
		superlu_dist_options_t *, int batchCount, int m, int n,	int nnz,
		int nrhs, handle_t *, complex **RHSptr, int *ldRHS,
		float **ReqPtr, float **CeqPtr,
		int **RpivPtr, int **CpivPtr, DiagScale_t *DiagScale,
		handle_t *F, complex **Xptr, int *ldX, float **Berrs,
		gridinfo3d_t *grid3d, SuperLUStat_t *stat, int *info
		//DeviceContext context /* device context including queues, events, dependencies */
		);
extern int cequil_batch(
    superlu_dist_options_t *, int batchCount, int m, int n, handle_t *,
    float **ReqPtr, float **CeqPtr, DiagScale_t *
    // DeviceContext context /* device context including queues, events, dependencies */
    );
extern int cpivot_batch(
    superlu_dist_options_t *, int batchCount, int m, int n, handle_t *,
    float **ReqPtr, float **CeqPtr, DiagScale_t *, int **RpivPtr
    // DeviceContext context /* device context including queues, events, dependencies */
    );
extern int pcgssvx3d_csc_vbatch(
        superlu_dist_options_t *, int batchCount, int *m, int *n, int *nnz,
        int nrhs, handle_t *, complex **RHSptr, int *ldRHS,
        float **ReqPtr, float **CeqPtr,
        int **RpivPtr, int **CpivPtr, DiagScale_t *DiagScale,
        handle_t *F, complex **Xptr, int *ldX, float **Berrs,
        gridinfo3d_t *grid3d, SuperLUStat_t *stat, int *info
        //DeviceContext context /* device context including queues, events, dependencies */
        );
/* Release the batch state held in F[0] by pcgssvx3d_csc_vbatch(). */
extern void cvbatch_free(handle_t *F);
extern int cequil_vbatch(
    superlu_dist_options_t *, int batchCount, int *m, int *n, handle_t *,
    float **ReqPtr, float **CeqPtr, DiagScale_t *, int *info
    //    DeviceContext context /* device context including queues, events, dependencies */
    );
extern int cpivot_vbatch(
    superlu_dist_options_t *, int batchCount, int *m, int *n, handle_t *,
    float **ReqPtr, float **CeqPtr, DiagScale_t *, int **RpivPtr, int *info
    //    DeviceContext context /* device context including queues, events, dependencies */
    );
extern int cwriteLUtoDisk(int nsupers, int_t *xsup, cLUstruct_t *LUstruct);
extern int ccheckArr(complex *A, complex *B, int n);
extern int ccheckLUFromDisk(int nsupers, int_t *xsup, cLUstruct_t *LUstruct);
extern void cDumpLblocks3D(int_t nsupers, gridinfo3d_t *grid3d,
			   Glu_persist_t *Glu_persist, cLocalLU_t *Llu);
extern void cDumpUblocks3D(int_t nsupers, gridinfo3d_t *grid3d,
			   Glu_persist_t *Glu_persist, cLocalLU_t *Llu);

/*== end 3D prototypes ===================*/

extern complex *cready_x;
extern complex *cready_lsum;

#ifdef __cplusplus
  }
#endif

#endif /* SUPERLU_CDEFS_H */
