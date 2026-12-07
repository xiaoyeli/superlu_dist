#include <thrust/device_ptr.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#ifdef HAVE_CUDA
#include <thrust/system/cuda/execution_policy.h>
#elif defined(HAVE_HIP)
#include <thrust/system/hip/execution_policy.h>
#endif
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>
#include <thrust/functional.h>
#include <thrust/logical.h>
#include <thrust/extrema.h>

#include "batch_factorize.h"
#include <cstdio>
#ifndef gpuMemsetAsync
#ifdef HAVE_CUDA
#define gpuMemsetAsync cudaMemsetAsync
#elif defined(HAVE_HIP)
#define gpuMemsetAsync hipMemsetAsync
#endif
#endif
#include <vector>
#include <cstring>
#include <climits>
#include <iostream>


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Marshalling routines for batched execution 
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<class T>
inline void marshallBatchedLUData(TBatchFactorizeWorkspace<T>* ws, int_t k_st, int_t k_end)
{
    TBatchLUMarshallData<T>& mdata = ws->marshall_data;
    LocalLU_type<T>& d_localLU = ws->d_localLU;

    mdata.batchsize = k_end - k_st;

    TMarshallLUFunc<T> func(
        k_st, mdata.dev_diag_ptrs, mdata.dev_diag_ld_array, mdata.dev_diag_dim_array, 
        d_localLU.Lnzval_bc_ptr, d_localLU.Lrowind_bc_ptr, ws->perm_c_supno, ws->xsup
    );

    thrust::for_each(
        gpu_thrust_par, thrust::counting_iterator<int_t>(0),
        thrust::counting_iterator<int_t>(mdata.batchsize), func
    );
}

template<class T>
inline void marshallBatchedTRSMUData(TBatchFactorizeWorkspace<T>* ws, int_t k_st, int_t k_end)
{
    TBatchLUMarshallData<T>& mdata = ws->marshall_data;
    LocalLU_type<T>& d_localLU = ws->d_localLU;

    mdata.batchsize = k_end - k_st;

    TMarshallTRSMUFunc<T> func(
        k_st, mdata.dev_diag_ptrs, mdata.dev_diag_ld_array, mdata.dev_diag_dim_array, 
        mdata.dev_panel_ptrs, mdata.dev_panel_ld_array, mdata.dev_panel_dim_array, 
        d_localLU.Unzval_br_new_ptr, d_localLU.Ucolind_br_ptr, d_localLU.Lnzval_bc_ptr, 
        d_localLU.Lrowind_bc_ptr, ws->perm_c_supno, ws->xsup
    );

    thrust::for_each(
        gpu_thrust_par, thrust::counting_iterator<int_t>(0),
        thrust::counting_iterator<int_t>(mdata.batchsize), func
    );
}

template<class T>
inline void marshallBatchedTRSMLData(TBatchFactorizeWorkspace<T>* ws, int_t k_st, int_t k_end)
{
    TBatchLUMarshallData<T>& mdata = ws->marshall_data;
    LocalLU_type<T>& d_localLU = ws->d_localLU;
    
    mdata.batchsize = k_end - k_st;

    TMarshallTRSMLFunc<T> func(
        k_st, mdata.dev_diag_ptrs, mdata.dev_diag_ld_array, mdata.dev_diag_dim_array, 
        mdata.dev_panel_ptrs, mdata.dev_panel_ld_array, mdata.dev_panel_dim_array,
        d_localLU.Lnzval_bc_ptr, d_localLU.Lrowind_bc_ptr, ws->perm_c_supno, ws->xsup
    );

    thrust::for_each(
        gpu_thrust_par, thrust::counting_iterator<int_t>(0),
        thrust::counting_iterator<int_t>(mdata.batchsize), func
    );
}

template<class T>
inline void marshallBatchedSCUData(TBatchFactorizeWorkspace<T>* ws, int_t k_st, int_t k_end)
{
    TBatchSCUMarshallData<T>& sc_mdata = ws->sc_marshall_data;
    LocalLU_type<T>& d_localLU = ws->d_localLU;

    sc_mdata.batchsize = k_end - k_st;
    
    thrust::counting_iterator<int_t> start(0), end(sc_mdata.batchsize);
    
    TMarshallSCUFunc<T> func(
        k_st, sc_mdata.dev_A_ptrs, sc_mdata.dev_lda_array, sc_mdata.dev_B_ptrs, sc_mdata.dev_ldb_array, 
        sc_mdata.dev_C_ptrs, sc_mdata.dev_ldc_array, sc_mdata.dev_m_array, sc_mdata.dev_n_array, sc_mdata.dev_k_array,
        sc_mdata.dev_ist, sc_mdata.dev_iend, sc_mdata.dev_jst, sc_mdata.dev_jend, d_localLU.Unzval_br_new_ptr, d_localLU.Ucolind_br_ptr, 
        d_localLU.Lnzval_bc_ptr, d_localLU.Lrowind_bc_ptr, ws->perm_c_supno, ws->xsup, ws->gemm_buff_ptrs
    );

    thrust::for_each(gpu_thrust_par, start, end, func);

    // Set the max dims in the marshalled data 
    sc_mdata.max_m = thrust::reduce(gpu_thrust_par, sc_mdata.dev_m_array, sc_mdata.dev_m_array + sc_mdata.batchsize, 0, thrust::maximum<BatchDim_t>());
    sc_mdata.max_n = thrust::reduce(gpu_thrust_par, sc_mdata.dev_n_array, sc_mdata.dev_n_array + sc_mdata.batchsize, 0, thrust::maximum<BatchDim_t>());
    sc_mdata.max_k = thrust::reduce(gpu_thrust_par, sc_mdata.dev_k_array, sc_mdata.dev_k_array + sc_mdata.batchsize, 0, thrust::maximum<BatchDim_t>());
    sc_mdata.max_ilen = thrust::transform_reduce(gpu_thrust_par, start, end, element_diff<BatchDim_t>(sc_mdata.dev_ist, sc_mdata.dev_iend), 0, thrust::maximum<BatchDim_t>());
    sc_mdata.max_jlen = thrust::transform_reduce(gpu_thrust_par, start, end, element_diff<BatchDim_t>(sc_mdata.dev_jst, sc_mdata.dev_jend), 0, thrust::maximum<BatchDim_t>());
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Utility routines
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
struct BatchLDataSizeAssign_Func {
    int_t** Lrowind_bc_ptr;
    int64_t *d_lblock_gid_offsets, *d_lblock_start_offsets;

    BatchLDataSizeAssign_Func(int_t** Lrowind_bc_ptr, int64_t* d_lblock_gid_offsets, int64_t* d_lblock_start_offsets)
    {
        this->Lrowind_bc_ptr = Lrowind_bc_ptr;
        this->d_lblock_gid_offsets = d_lblock_gid_offsets;
        this->d_lblock_start_offsets = d_lblock_start_offsets;
    }

    __device__ void operator()(const int_t &i) const
    {   
        if(i == 0)
            d_lblock_gid_offsets[i] = d_lblock_start_offsets[i] = 0;
        else
        {
            int_t *Lrowind_bc = Lrowind_bc_ptr[i - 1];
            d_lblock_gid_offsets[i] = (Lrowind_bc ? Lrowind_bc[0] : 0);
            d_lblock_start_offsets[i] = (Lrowind_bc ? Lrowind_bc[0] + 1 : 0);
        }
    }
};

struct BatchLDataAssign_Func {
    int_t **Lrowind_bc_ptr, **d_lblock_gid_ptrs, **d_lblock_start_ptrs;

    BatchLDataAssign_Func(int_t** Lrowind_bc_ptr, int_t** d_lblock_gid_ptrs, int_t** d_lblock_start_ptrs)
    {
        this->Lrowind_bc_ptr = Lrowind_bc_ptr;
        this->d_lblock_gid_ptrs = d_lblock_gid_ptrs;
        this->d_lblock_start_ptrs = d_lblock_start_ptrs;
    }

    __device__ void operator()(const int_t &i) const
    {   
        int_t *Lrowind_bc = Lrowind_bc_ptr[i];
        if(!Lrowind_bc)
            d_lblock_gid_ptrs[i] = d_lblock_start_ptrs[i] = NULL;
        else
        {   
            int_t *block_gids = d_lblock_gid_ptrs[i], *block_starts = d_lblock_start_ptrs[i];
            int_t nblocks = Lrowind_bc[0], Lptr = BC_HEADER, psum = 0;
            for(int_t b = 0; b < nblocks; b++)
            {
                block_gids[b] = Lrowind_bc[Lptr];
                int_t nrows = Lrowind_bc[Lptr + 1];
                block_starts[b] = psum;
                psum += nrows;
                Lptr += nrows + LB_DESCRIPTOR;
            }
            block_starts[nblocks] = psum;
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Device functions and kernels 
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__device__ inline int_t find_entry_index_flat(int_t *index_list, int_t index, int_t n)
{
    int threadId = threadIdx.x;
    __shared__ int_t idx;
    
    if (!threadId)    
        idx = -1;

    __syncthreads();

    int nThreads = blockDim.x;
    int blocksPerThreads = CEILING(n, nThreads);

    for (int_t blk = blocksPerThreads * threadIdx.x;
         blk < blocksPerThreads * (threadIdx.x + 1);
         blk++)
    {
        if (blk < n)
        {
            if(index == index_list[blk])
                idx = blk;
        }
    }
    __syncthreads();
    return idx;
}

__device__ inline int computeIndirectMapGPU_flat(int_t *rcS2D, int_t srcLen, int_t *srcVec, int_t src_first_index,
                                     int_t dstLen, int_t *dstVec, int_t dst_first_index, int_t *dstIdx)
{
    int threadId = threadIdx.x;
    if (dstVec == NULL) /*uncompressed dimension*/
    {
        if (threadId < srcLen)
            rcS2D[threadId] = srcVec[threadId] - src_first_index;
        __syncthreads();
        return 0;
    }

    if (threadId < dstLen)
        dstIdx[dstVec[threadId] - dst_first_index] = threadId;
    __syncthreads();

    if (threadId < srcLen)
        rcS2D[threadId] = dstIdx[srcVec[threadId] - src_first_index];
    __syncthreads();

    return 0;
}

template<class T>
__global__ void scatterGPU_batch_flat(
    int_t k_st, int_t maxSuperSize, T **gemmBuff_ptrs, BatchDim_t *LDgemmBuff_batch,
    T **Unzval_br_new_ptr, int_t** Ucolind_br_ptr, T** Lnzval_bc_ptr, 
    int_t** Lrowind_bc_ptr, int_t** lblock_gid_ptrs, int_t **lblock_start_ptrs, 
    int_t *dperm_c_supno, int_t *xsup
)
{
    int batch_index = blockIdx.z;
    int_t k = dperm_c_supno[k_st + batch_index];
    
    T* gemmBuff = gemmBuff_ptrs[batch_index];
    int_t *Ucolind_br = Ucolind_br_ptr[k];
    int_t *Lrowind_bc = Lrowind_bc_ptr[k];
    int_t *lblock_gid = lblock_gid_ptrs[k];
    int_t *lblock_start = lblock_start_ptrs[k];

    if(!Ucolind_br || !Lrowind_bc || !gemmBuff || !lblock_gid || !lblock_start)
        return;

    int_t L_blocks = Lrowind_bc[0];    
    int_t U_blocks = Ucolind_br[0];
    BatchDim_t LDgemmBuff = LDgemmBuff_batch[batch_index];

    int_t ii = 1 + blockIdx.x;
    int_t jj = blockIdx.y;

    if(ii >= L_blocks || jj >= U_blocks)
        return;

    // calculate gi, gj
    int threadId = threadIdx.x;

    int_t gi = lblock_gid[ii];
    int_t gj = Ucolind_br[UB_DESCRIPTOR_NEWUCPP + jj];
    
    T *Dst;
    int_t lddst;
    int_t dstRowLen, dstColLen;
    int_t *dstRowList;
    int_t *dstColList;
    int_t dst_row_first_index, dst_col_first_index;
    int_t li = 0, lj = 0;

    if (gj > gi) // its in upanel
    {
        int_t* U_index_i = Ucolind_br_ptr[gi];
        int_t nub = U_index_i[0];
        lddst = U_index_i[2];
        lj = find_entry_index_flat(U_index_i + UB_DESCRIPTOR_NEWUCPP, gj, nub);
        li = gi;
        int_t col_offset = U_index_i[UB_DESCRIPTOR_NEWUCPP + nub + lj];
        Dst = Unzval_br_new_ptr[gi] + lddst * col_offset;
        dstRowLen = lddst;
        dstRowList = NULL;
        dst_row_first_index = 0;
        dstColLen = U_index_i[UB_DESCRIPTOR_NEWUCPP + nub + lj + 1] - col_offset;
        dstColList = U_index_i + UB_DESCRIPTOR_NEWUCPP + 2 * nub + 1 + col_offset;
        dst_col_first_index = xsup[gj];
    }
    else
    {
        int_t* L_index_j = Lrowind_bc_ptr[gj], *ljblock_start = lblock_start_ptrs[gj];
        int_t nlb = L_index_j[0];
        lddst = L_index_j[1];
        li = find_entry_index_flat(lblock_gid_ptrs[gj], gi, nlb);
        lj = gj;
        int_t row_offset = ljblock_start[li];
        Dst = Lnzval_bc_ptr[gj] + row_offset;
        dstRowLen = ljblock_start[li + 1] - row_offset;
        dstRowList = L_index_j + BC_HEADER + (li + 1) * LB_DESCRIPTOR + row_offset;
        dst_row_first_index = xsup[gi];
        dstColLen = SuperSize(gj);
        dstColList = NULL;
        dst_col_first_index = 0;
    }

    // compute source row to dest row mapping
    extern __shared__ int_t baseSharedPtr[];
    int_t *rowS2D = baseSharedPtr;
    int_t *colS2D = &rowS2D[maxSuperSize];
    int_t *dstIdx = &colS2D[maxSuperSize];

    int_t ublock_start = Ucolind_br[UB_DESCRIPTOR_NEWUCPP + U_blocks + jj];
    int_t nrows = lblock_start[ii + 1] - lblock_start[ii];
    int_t ncols = Ucolind_br[UB_DESCRIPTOR_NEWUCPP + U_blocks + jj + 1] - ublock_start;

    int_t *lpanel_row_list = Lrowind_bc + BC_HEADER + (ii + 1) * LB_DESCRIPTOR + lblock_start[ii];
    int_t *upanel_col_list = Ucolind_br + UB_DESCRIPTOR_NEWUCPP + 2 * U_blocks + 1 + ublock_start;
    int_t lpanel_first_index = xsup[gi];
    int_t upanel_first_index = xsup[gj];

    computeIndirectMapGPU_flat(rowS2D, nrows, lpanel_row_list, lpanel_first_index,
                          dstRowLen, dstRowList, dst_row_first_index, dstIdx);

    // compute source col to dest col mapping
    computeIndirectMapGPU_flat(colS2D, ncols, upanel_col_list, upanel_first_index,
                          dstColLen, dstColList, dst_col_first_index, dstIdx);

    int nThreads = blockDim.x;
    int colsPerThreadBlock = nThreads / nrows;

    int_t rowOff = lblock_start[ii] - lblock_start[1];
    int_t colOff = ublock_start;

    T *Src = &gemmBuff[rowOff + colOff * LDgemmBuff];
    int_t ldsrc = LDgemmBuff;

    // TODO: this seems inefficient
    if (threadId < nrows * colsPerThreadBlock)
    {
        /* 1D threads are logically arranged in 2D shape. */
        int i = threadId % nrows;
        int j = threadId / nrows;

#pragma unroll 4
        while (j < ncols)
        {

#define ATOMIC_SCATTER
// Atomic Scatter is need if I want to perform multiple Schur Complement
//  update concurrently
#ifdef ATOMIC_SCATTER
             atomicAddT(&Dst[rowS2D[i] + lddst * colS2D[j]], -Src[i + ldsrc * j]);
#else
            Dst[rowS2D[i] + lddst * colS2D[j]] -= Src[i + ldsrc * j];
#endif
            j += colsPerThreadBlock;
        }
    }

    __syncthreads();
}

template<class T>
inline void scatterGPU_batchDriver_flat(
    int_t k_st, int_t maxSuperSize, T **gemmBuff_ptrs, BatchDim_t *LDgemmBuff_batch,
    T **Unzval_br_new_ptr, int_t** Ucolind_br_ptr, T** Lnzval_bc_ptr, 
    int_t** Lrowind_bc_ptr, int_t** lblock_gid_ptrs, int_t **lblock_start_ptrs, 
    int_t *dperm_c_supno, int_t *xsup, int_t ldt, BatchDim_t max_ilen, BatchDim_t max_jlen, 
    BatchDim_t batchCount, gpuStream_t cuStream
)
{
    const BatchDim_t op_increment = 65535;

    /* A tree level can contain only supernodes with no off-diagonal blocks, in
       which case marshallBatchedSCUData's transform_reduce returns 0 for
       max_ilen / max_jlen (its init value).  dim3(0, 0, n) is an illegal launch
       configuration, so cudaLaunchKernel fails with
       cudaErrorInvalidConfiguration; thrust then reports that sticky error on
       its next call as the misleading "parallel_for failed:
       cudaErrorInvalidDevice".  There is nothing to scatter in that case. */
    if (max_ilen == 0 || max_jlen == 0 || batchCount == 0)
        return;

    for(BatchDim_t op_start = 0; op_start < batchCount; op_start += op_increment)
	{
		BatchDim_t batch_size = std::min(op_increment, batchCount - op_start);
    
        dim3 dimBlock(ldt); // 1d thread
        dim3 dimGrid(max_ilen, max_jlen, batch_size);
        size_t sharedMemorySize = 3 * maxSuperSize * sizeof(int_t);

        /* The kernel indexes the marshalled GEMM buffers by blockIdx.z, which
           restarts at 0 in every chunk, so those arrays must be advanced by
           op_start just as k_st is.  Without this, a tree level wider than
           op_increment (65535, the gridDim.z limit) scatters the wrong
           Schur-complement blocks from the second chunk onwards -- silently,
           since the launch itself is valid. */
        scatterGPU_batch_flat<<<dimGrid, dimBlock, sharedMemorySize, cuStream>>>(
            k_st + op_start, maxSuperSize, gemmBuff_ptrs + op_start,
            LDgemmBuff_batch + op_start, Unzval_br_new_ptr,
            Ucolind_br_ptr, Lnzval_bc_ptr, Lrowind_bc_ptr, lblock_gid_ptrs, lblock_start_ptrs, 
            dperm_c_supno, xsup
        );
    }
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<class T>
void computeLBlockData(TBatchFactorizeWorkspace<T>* ws, int_t nsupers)
{
    LocalLU_type<T>& d_localLU = ws->d_localLU;

    // Allocate memory for the offsets and the pointers 
    gpuErrchk( gpuMalloc(&ws->d_lblock_gid_offsets, sizeof(int64_t) * (nsupers + 1)) );
    gpuErrchk( gpuMalloc(&ws->d_lblock_start_offsets, sizeof(int64_t) * (nsupers + 1)) );
    gpuErrchk( gpuMalloc(&ws->d_lblock_gid_ptrs, sizeof(int_t*) * nsupers) );
    gpuErrchk( gpuMalloc(&ws->d_lblock_start_ptrs, sizeof(int_t*) * nsupers) );

    // Initialize to the block counts for each panel
    thrust::for_each(
        gpu_thrust_par, thrust::counting_iterator<int_t>(0), 
        thrust::counting_iterator<int_t>(nsupers + 1), BatchLDataSizeAssign_Func(
            d_localLU.Lrowind_bc_ptr, ws->d_lblock_gid_offsets, ws->d_lblock_start_offsets
    ) );
    
    // Do an inclusive scan to compute offsets and get the total amount of blocks 
    ws->total_l_blocks = *(thrust::device_ptr<int64_t>(
        thrust::inclusive_scan(
            gpu_thrust_par, ws->d_lblock_gid_offsets + 1, 
            ws->d_lblock_gid_offsets + nsupers + 1, ws->d_lblock_gid_offsets + 1
    ) ) - 1);

    ws->total_start_size = *(thrust::device_ptr<int64_t>(
        thrust::inclusive_scan(
            gpu_thrust_par, ws->d_lblock_start_offsets + 1, 
            ws->d_lblock_start_offsets + nsupers + 1, ws->d_lblock_start_offsets + 1
    ) ) - 1);

    // Allocate the block data 
    gpuErrchk( gpuMalloc(&ws->d_lblock_gid_dat, sizeof(int_t) * ws->total_l_blocks) );
    gpuErrchk( gpuMalloc(&ws->d_lblock_start_dat, sizeof(int_t) * ws->total_start_size) );

    // Generate the pointers 
    generateOffsetPointers(ws->d_lblock_gid_dat, ws->d_lblock_gid_offsets, ws->d_lblock_gid_ptrs, nsupers);
    generateOffsetPointers(ws->d_lblock_start_dat, ws->d_lblock_start_offsets, ws->d_lblock_start_ptrs, nsupers);

    // Now copy the data over from d_localLU
    thrust::for_each(
        gpu_thrust_par, thrust::counting_iterator<int_t>(0), 
        thrust::counting_iterator<int_t>(nsupers), BatchLDataAssign_Func(
        d_localLU.Lrowind_bc_ptr, ws->d_lblock_gid_ptrs, ws->d_lblock_start_ptrs
    ) );
}

template<class T>
void batchAllocateGemmBuffers(
    TBatchFactorizeWorkspace<T>* ws, LUStruct_type<T> *LUstruct, trf3dpartitionType<T> *trf3Dpartition, 
    gridinfo3d_t *grid3d
)
{
    int_t mxLeafNode = trf3Dpartition->mxLeafNode;

    // TODO: is this necessary if this is being done on a single node?
    int_t maxLvl = log2i(grid3d->zscp.Np) + 1;

    std::vector<int64_t> gemmCsizes(mxLeafNode, 0);
	int_t mx_fsize = 0;
	
	for (int_t ilvl = 0; ilvl < maxLvl; ++ilvl) 
    {
	    int_t treeId = trf3Dpartition->myTreeIdxs[ilvl];
	    sForest_t* sforest = trf3Dpartition->sForests[treeId];
	    if (sforest)
        {
            int_t *perm_c_supno = sforest->nodeList;
            mx_fsize = max(mx_fsize, sforest->nNodes);

            int_t maxTopoLevel = sforest->topoInfo.numLvl;
            for (int_t topoLvl = 0; topoLvl < maxTopoLevel; ++topoLvl) 
            {
                int_t k_st = sforest->topoInfo.eTreeTopLims[topoLvl];
                int_t k_end = sforest->topoInfo.eTreeTopLims[topoLvl + 1];
            
                for (int_t k0 = k_st; k0 < k_end; ++k0) 
                {
                    int_t offset = k0 - k_st;
                    int_t k = perm_c_supno[k0];
                    int_t* L_data = LUstruct->Llu->Lrowind_bc_ptr[k];
                    int_t* U_data = LUstruct->Llu->Ucolind_br_ptr[k];
                    if(L_data && U_data)
                    {
                        int_t Csize = L_data[1] * U_data[1];
                        gemmCsizes[offset] = SUPERLU_MAX(gemmCsizes[offset], Csize);
                    }
                }
		    }
	    }
	}
    // Allocate the gemm buffers 
    gpuErrchk( gpuMalloc(&(ws->gemm_buff_ptrs), sizeof(T*) * mxLeafNode) );
    gpuErrchk( gpuMalloc(&(ws->gemm_buff_offsets), sizeof(int64_t) * (mxLeafNode + 1)) );

    // Copy the host offset to the device 
    gpuErrchk( gpuMemcpy( ws->gemm_buff_offsets + 1, gemmCsizes.data(), mxLeafNode * sizeof(int64_t), gpuMemcpyHostToDevice) );
    *(thrust::device_ptr<int64_t>(ws->gemm_buff_offsets)) = 0;

    int64_t total_entries = *(thrust::device_ptr<int64_t>(
        thrust::inclusive_scan(
            gpu_thrust_par, ws->gemm_buff_offsets + 1, 
            ws->gemm_buff_offsets + mxLeafNode + 1, ws->gemm_buff_offsets + 1
    ) ) - 1);

    // Allocate the base memory and generate the pointers on the device
    gpuErrchk(gpuMalloc(&(ws->gemm_buff_base), sizeof(T) * total_entries));
    generateOffsetPointers(ws->gemm_buff_base, ws->gemm_buff_offsets, ws->gemm_buff_ptrs, mxLeafNode);

    // Allocate GPU copy for the node list 
    gpuErrchk(gpuMalloc(&(ws->perm_c_supno), sizeof(int_t) * mx_fsize));
}

template<class T>
void copyHostLUDataToGPU(TBatchFactorizeWorkspace<T>* ws, LocalLU_type<T>* host_Llu, int_t nsupers)
{
    LocalLU_type<T>& d_localLU = ws->d_localLU;

    // Allocate data, offset and ptr arrays for the indices and lower triangular blocks 
    d_localLU.Lrowind_bc_cnt = host_Llu->Lrowind_bc_cnt;
    gpuErrchk( gpuMalloc(&(d_localLU.Lrowind_bc_dat), d_localLU.Lrowind_bc_cnt * sizeof(int_t)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Lrowind_bc_offset), nsupers * sizeof(long int)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Lrowind_bc_ptr), nsupers * sizeof(int_t*)) );

    d_localLU.Lnzval_bc_cnt = host_Llu->Lnzval_bc_cnt;
    gpuErrchk( gpuMalloc(&(d_localLU.Lnzval_bc_dat), d_localLU.Lnzval_bc_cnt * sizeof(T)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Lnzval_bc_offset), nsupers * sizeof(long int)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Lnzval_bc_ptr), nsupers * sizeof(T*)) );

    // Allocate data, offset and ptr arrays for the indices and upper triangular blocks 
    d_localLU.Ucolind_br_cnt = host_Llu->Ucolind_br_cnt;
    gpuErrchk( gpuMalloc(&(d_localLU.Ucolind_br_dat), d_localLU.Ucolind_br_cnt * sizeof(int_t)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Ucolind_br_offset), nsupers * sizeof(int64_t)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Ucolind_br_ptr), nsupers * sizeof(int_t*)) );

    d_localLU.Unzval_br_new_cnt = host_Llu->Unzval_br_new_cnt;
    gpuErrchk( gpuMalloc(&(d_localLU.Unzval_br_new_dat), d_localLU.Unzval_br_new_cnt * sizeof(T)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Unzval_br_new_offset), nsupers * sizeof(int64_t)) );
    gpuErrchk( gpuMalloc(&(d_localLU.Unzval_br_new_ptr), nsupers * sizeof(T*)) );

    // Copy the index and nzval data over to the GPU 
    gpuErrchk( gpuMemcpy(d_localLU.Lrowind_bc_dat, host_Llu->Lrowind_bc_dat, d_localLU.Lrowind_bc_cnt * sizeof(int_t), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Lrowind_bc_offset, host_Llu->Lrowind_bc_offset, nsupers * sizeof(long int), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Lnzval_bc_dat, host_Llu->Lnzval_bc_dat, d_localLU.Lnzval_bc_cnt * sizeof(T), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Lnzval_bc_offset, host_Llu->Lnzval_bc_offset, nsupers * sizeof(long int), gpuMemcpyHostToDevice) );
    
    gpuErrchk( gpuMemcpy(d_localLU.Ucolind_br_dat, host_Llu->Ucolind_br_dat, d_localLU.Ucolind_br_cnt * sizeof(int_t), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Ucolind_br_offset, host_Llu->Ucolind_br_offset, nsupers * sizeof(int64_t), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Unzval_br_new_dat, host_Llu->Unzval_br_new_dat, d_localLU.Unzval_br_new_cnt * sizeof(T), gpuMemcpyHostToDevice) );
    gpuErrchk( gpuMemcpy(d_localLU.Unzval_br_new_offset, host_Llu->Unzval_br_new_offset, nsupers * sizeof(int64_t), gpuMemcpyHostToDevice) );
    
    // Generate the pointers using the offsets 
    generateOffsetPointers(d_localLU.Lrowind_bc_dat, d_localLU.Lrowind_bc_offset, d_localLU.Lrowind_bc_ptr, nsupers);
    generateOffsetPointers(d_localLU.Lnzval_bc_dat, d_localLU.Lnzval_bc_offset, d_localLU.Lnzval_bc_ptr, nsupers);
    generateOffsetPointers(d_localLU.Ucolind_br_dat, d_localLU.Ucolind_br_offset, d_localLU.Ucolind_br_ptr, nsupers);
    generateOffsetPointers(d_localLU.Unzval_br_new_dat, d_localLU.Unzval_br_new_offset, d_localLU.Unzval_br_new_ptr, nsupers);

    // Copy the L data for global ids and block offsets into a more parallel friendly data structure 
    computeLBlockData(ws, nsupers);
}

/* EMT study instrumentation: SLU_BATCH_PROF=1 times every stage of every tree
   level with a device synchronization on both sides (so it perturbs the run;
   leave unset for production timings).  Stages: 0 marshal(all four), 1 getrf,
   2 info reduce, 3 trsm U, 4 trsm L, 5 gemm, 6 scatter. */
#define SLU_BPROF_NSTAGE 7
static int slu_bprof = -1;
static double slu_bprof_tot[SLU_BPROF_NSTAGE];
static inline int slu_bprof_on()
{
    if ( slu_bprof < 0 ) { const char *e = getenv("SLU_BATCH_PROF"); slu_bprof = e ? atoi(e) : 0; }
    return slu_bprof;
}
#define BPROF_TIC()  if (prof) { gpuErrchk(gpuDeviceSynchronize()); t0 = SuperLU_timer_(); }
#define BPROF_TOC(i) if (prof) { gpuErrchk(gpuDeviceSynchronize()); tp[i] += SuperLU_timer_() - t0; }

template<class T>
void freeLevelCacheT(TBatchFactorizeWorkspace<T>* ws)
{
    TBatchLevelCache<T>& c = ws->lcache;
    void **ptrs[] = { (void**)&c.diag_ptrs, (void**)&c.diagU_ptrs, (void**)&c.panelU_ptrs, (void**)&c.panelL_ptrs,
                      (void**)&c.A_ptrs, (void**)&c.B_ptrs, (void**)&c.C_ptrs,
                      (void**)&c.diag_ld, (void**)&c.diag_dim, (void**)&c.info,
                      (void**)&c.diagU_ld, (void**)&c.diagU_dim, (void**)&c.panelU_ld, (void**)&c.panelU_dim,
                      (void**)&c.panelL_ld, (void**)&c.panelL_dim,
                      (void**)&c.lda, (void**)&c.ldb, (void**)&c.ldc, (void**)&c.m, (void**)&c.n, (void**)&c.k };
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i)
        if (*ptrs[i]) { gpuErrchk(gpuFree(*ptrs[i])); *ptrs[i] = nullptr; }
    c.valid = 0; c.forest = nullptr; c.nnodes = 0; c.nlev = 0;
}

/* Marshal every level of the forest once, into the per-level cache. */
template<class T>
void buildLevelCacheT(TBatchFactorizeWorkspace<T>* ws, sForest_t *sforest)
{
    freeLevelCacheT<T>(ws);
    TBatchLevelCache<T>& c = ws->lcache;
    TBatchLUMarshallData<T>& mdata = ws->marshall_data;
    TBatchSCUMarshallData<T>& sc = ws->sc_marshall_data;
    int_t nnodes = sforest->nNodes;
    int_t nlev = sforest->topoInfo.numLvl;
    int_t *lims = sforest->topoInfo.eTreeTopLims;
    double t0 = SuperLU_timer_();

    c.forest = sforest; c.nnodes = nnodes; c.nlev = nlev;
    c.k_st.assign(nlev, 0); c.k_end.assign(nlev, 0);
    c.maxdiag.assign(nlev, 0); c.maxUdiag.assign(nlev, 0); c.maxUpanel.assign(nlev, 0); c.maxLpanel.assign(nlev, 0);
    c.scu_m.assign(nlev, 0); c.scu_n.assign(nlev, 0); c.scu_k.assign(nlev, 0); c.scu_ilen.assign(nlev, 0); c.scu_jlen.assign(nlev, 0);

    T ***parr[] = { &c.diag_ptrs, &c.diagU_ptrs, &c.panelU_ptrs, &c.panelL_ptrs, &c.A_ptrs, &c.B_ptrs, &c.C_ptrs };
    for (size_t i = 0; i < sizeof(parr) / sizeof(parr[0]); ++i) gpuErrchk(gpuMalloc(parr[i], sizeof(T*) * (nnodes + 1)));
    BatchDim_t **iarr[] = { &c.diag_ld, &c.diag_dim, &c.info, &c.diagU_ld, &c.diagU_dim, &c.panelU_ld, &c.panelU_dim,
                            &c.panelL_ld, &c.panelL_dim, &c.lda, &c.ldb, &c.ldc, &c.m, &c.n, &c.k };
    for (size_t i = 0; i < sizeof(iarr) / sizeof(iarr[0]); ++i) {
        gpuErrchk(gpuMalloc(iarr[i], sizeof(BatchDim_t) * (nnodes + 1)));
        gpuErrchk(gpuMemset(*iarr[i], 0, sizeof(BatchDim_t) * (nnodes + 1)));
    }

    // Host list of nodes in the order of factorization, copied to the GPU once
    gpuErrchk(gpuMemcpy(ws->perm_c_supno, sforest->nodeList, sizeof(int_t) * nnodes, gpuMemcpyHostToDevice));

    auto maxof = [](BatchDim_t *a, BatchDim_t n) -> BatchDim_t {
        return n > 0 ? thrust::reduce(gpu_thrust_par, a, a + n, (BatchDim_t) 0, thrust::maximum<BatchDim_t>()) : 0;
    };
    for (int_t l = 0; l < nlev; ++l) {
        int_t k_st = lims[l], k_end = lims[l + 1];
        BatchDim_t bs = (BatchDim_t) (k_end - k_st);
        c.k_st[l] = k_st; c.k_end[l] = k_end;
        if (bs <= 0) continue;
        size_t pb = sizeof(T*) * bs, ib = sizeof(BatchDim_t) * bs;

        marshallBatchedLUData<T>(ws, k_st, k_end);
        gpuErrchk(gpuMemcpy(c.diag_ptrs + k_st, mdata.dev_diag_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.diag_ld + k_st, mdata.dev_diag_ld_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.diag_dim + k_st, mdata.dev_diag_dim_array, ib, gpuMemcpyDeviceToDevice));
        c.maxdiag[l] = maxof(mdata.dev_diag_dim_array, bs);

        marshallBatchedTRSMUData<T>(ws, k_st, k_end);
        gpuErrchk(gpuMemcpy(c.diagU_ptrs + k_st, mdata.dev_diag_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.diagU_ld + k_st, mdata.dev_diag_ld_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.diagU_dim + k_st, mdata.dev_diag_dim_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.panelU_ptrs + k_st, mdata.dev_panel_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.panelU_ld + k_st, mdata.dev_panel_ld_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.panelU_dim + k_st, mdata.dev_panel_dim_array, ib, gpuMemcpyDeviceToDevice));
        c.maxUdiag[l] = maxof(mdata.dev_diag_dim_array, bs);
        c.maxUpanel[l] = maxof(mdata.dev_panel_dim_array, bs);

        /* the TRSML diagonal arrays equal the LU ones (same pointer, ld, dim, same mask) */
        marshallBatchedTRSMLData<T>(ws, k_st, k_end);
        gpuErrchk(gpuMemcpy(c.panelL_ptrs + k_st, mdata.dev_panel_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.panelL_ld + k_st, mdata.dev_panel_ld_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.panelL_dim + k_st, mdata.dev_panel_dim_array, ib, gpuMemcpyDeviceToDevice));
        c.maxLpanel[l] = maxof(mdata.dev_panel_dim_array, bs);

        marshallBatchedSCUData<T>(ws, k_st, k_end);
        gpuErrchk(gpuMemcpy(c.A_ptrs + k_st, sc.dev_A_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.B_ptrs + k_st, sc.dev_B_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.C_ptrs + k_st, sc.dev_C_ptrs, pb, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.lda + k_st, sc.dev_lda_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.ldb + k_st, sc.dev_ldb_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.ldc + k_st, sc.dev_ldc_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.m + k_st, sc.dev_m_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.n + k_st, sc.dev_n_array, ib, gpuMemcpyDeviceToDevice));
        gpuErrchk(gpuMemcpy(c.k + k_st, sc.dev_k_array, ib, gpuMemcpyDeviceToDevice));
        c.scu_m[l] = sc.max_m; c.scu_n[l] = sc.max_n; c.scu_k[l] = sc.max_k;
        c.scu_ilen[l] = sc.max_ilen; c.scu_jlen[l] = sc.max_jlen;
    }
    gpuErrchk(gpuDeviceSynchronize());
    if (!ws->d_info_max) {
        gpuErrchk(gpuMalloc(&ws->d_info_max, sizeof(BatchDim_t)));
#ifdef HAVE_CUDA
        if (cudaHostAlloc((void**)&ws->h_info_max, sizeof(BatchDim_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError(); ws->h_info_max = (BatchDim_t *) malloc(sizeof(BatchDim_t));
        }
#else
        ws->h_info_max = (BatchDim_t *) malloc(sizeof(BatchDim_t));
#endif
        *ws->h_info_max = 0;
    }
    c.valid = 1;
    printf("\tBatch level cache: %lld levels, %lld supernodes, built in %.4f s\n", (long long) nlev, (long long) nnodes, SuperLU_timer_() - t0);
}

/* One tree level, from the cache: four MAGMA calls and the scatter, no
   marshalling, no reductions, no host synchronization. */
template<class T>
void TFactBatchSolve(TBatchFactorizeWorkspace<T>* ws, int_t lvl)
{
#ifdef HAVE_MAGMA
    LocalLU_type<T>& d_localLU = ws->d_localLU;
    TBatchLevelCache<T>& c = ws->lcache;
    int_t k_st = c.k_st[lvl];
    BatchDim_t bs = (BatchDim_t) (c.k_end[lvl] - k_st);
    if (bs <= 0) return;

    const T t_one = one<T>(), t_zero = zeroT<T>();
    const int prof = slu_bprof_on();
    double tp[SLU_BPROF_NSTAGE] = {0.0}, t0 = 0.0;

    // TODO: This should be replaced by the user defined tolerances
    /* magma_*getrf_nopiv_vbatched (dtol_array == NULL) replaces every
       diagonal pivot with |pivot| < eps by sign(pivot)*eps and counts the
       replacements in info.  This is an absolute threshold, applied whatever
       options->ReplaceTinyPivot says.  SLU_BATCH_PIVTOL overrides it for
       experiments (0 disables replacement); the default is unchanged. */
    static double eps = -1.0;
    if ( eps < 0.0 ) {
        const char *e = getenv("SLU_BATCH_PIVTOL");
        eps = e ? atof(e) : 1e-6;
    }

    // Diagonal block batched LU decomposition (square blocks: minmn = m = n)
    BatchDim_t md = c.maxdiag[lvl];
    BatchDim_t nb = (md <= 192) ? 32 : (md <= 384) ? 64 : 128, recnb = 32;   /* magma_get_?getrf_vbatched_nbparam */
    BPROF_TIC();
    if (md > 0)
        magma_getrf_nopiv_vbatched_max_nocheck(
            c.diag_dim + k_st, c.diag_dim + k_st, c.diag_dim + k_st,
            md, md, md, md * md, nb, recnb,
            c.diag_ptrs + k_st, c.diag_ld + k_st, eps, c.info + k_st, bs, ws->magma_queue);
    BPROF_TOC(1);

    // Upper panel batched triangular solves
    BPROF_TIC();
    if (c.maxUdiag[lvl] > 0 && c.maxUpanel[lvl] > 0)
        magmablas_trsm_vbatched_max_nocheck(
            MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
            c.maxUdiag[lvl], c.maxUpanel[lvl], c.diagU_dim + k_st, c.panelU_dim + k_st, t_one,
            c.diagU_ptrs + k_st, c.diagU_ld + k_st, c.panelU_ptrs + k_st, c.panelU_ld + k_st,
            bs, ws->magma_queue);
    BPROF_TOC(3);

    // Lower panel batched triangular solves
    BPROF_TIC();
    if (c.maxLpanel[lvl] > 0 && md > 0)
        magmablas_trsm_vbatched_max_nocheck(
            MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
            c.maxLpanel[lvl], md, c.panelL_dim + k_st, c.diag_dim + k_st, t_one,
            c.diag_ptrs + k_st, c.diag_ld + k_st, c.panelL_ptrs + k_st, c.panelL_ld + k_st,
            bs, ws->magma_queue);
    BPROF_TOC(4);

    // Batched schur complement updates
    BPROF_TIC();
    if (c.scu_m[lvl] > 0 && c.scu_n[lvl] > 0 && c.scu_k[lvl] > 0)
        magmablas_gemm_vbatched_max_nocheck(
            MagmaNoTrans, MagmaNoTrans, c.m + k_st, c.n + k_st, c.k + k_st,
            t_one, c.A_ptrs + k_st, c.lda + k_st, c.B_ptrs + k_st, c.ldb + k_st,
            t_zero, c.C_ptrs + k_st, c.ldc + k_st, bs,
            c.scu_m[lvl], c.scu_n[lvl], c.scu_k[lvl], ws->magma_queue);
    BPROF_TOC(5);

    if (getenv("SLU_DEBUG_BATCH_SCU"))
    {
        printf("[scu] k_st %lld batchsize %lld  max_m %lld max_n %lld max_k %lld  max_ilen %lld max_jlen %lld%s\n",
               (long long)k_st, (long long)bs,
               (long long)c.scu_m[lvl], (long long)c.scu_n[lvl], (long long)c.scu_k[lvl],
               (long long)c.scu_ilen[lvl], (long long)c.scu_jlen[lvl],
               (c.scu_ilen[lvl] == 0 || c.scu_jlen[lvl] == 0) ? "   <-- ZERO GRID DIM (skipped)" : "");
        fflush(stdout);
    }

    BPROF_TIC();
    scatterGPU_batchDriver_flat<T>(
        k_st, ws->maxSuperSize, c.C_ptrs + k_st, c.ldc + k_st,
        d_localLU.Unzval_br_new_ptr, d_localLU.Ucolind_br_ptr, d_localLU.Lnzval_bc_ptr,
        d_localLU.Lrowind_bc_ptr, ws->d_lblock_gid_ptrs, ws->d_lblock_start_ptrs,
        ws->perm_c_supno, ws->xsup, ws->ldt, c.scu_ilen[lvl], c.scu_jlen[lvl],
        bs, ws->stream
    );
    BPROF_TOC(6);

    if (prof) {
        double tl = 0.0;
        for (int i = 0; i < SLU_BPROF_NSTAGE; ++i) { tl += tp[i]; slu_bprof_tot[i] += tp[i]; }
        printf("[bprof] level k_st %lld nsup %lld | maxdiag %lld maxLpanel %lld maxUpanel %lld gemm m/n/k %lld/%lld/%lld scatter grid %lldx%lldx%lld x%lld thr | ms: marshal %.3f getrf %.3f info %.3f trsmU %.3f trsmL %.3f gemm %.3f scatter %.3f | level %.3f\n",
               (long long)k_st, (long long)bs, (long long)md, (long long)c.maxLpanel[lvl], (long long)c.maxUpanel[lvl],
               (long long)c.scu_m[lvl], (long long)c.scu_n[lvl], (long long)c.scu_k[lvl],
               (long long)c.scu_ilen[lvl], (long long)c.scu_jlen[lvl], (long long)bs, (long long)ws->ldt,
               1e3*tp[0], 1e3*tp[1], 1e3*tp[2], 1e3*tp[3], 1e3*tp[4], 1e3*tp[5], 1e3*tp[6], 1e3*tl);
    }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/* Maximum of the per-supernode pivot-replacement counts, one block. */
__global__ void maxInfoKernel(const BatchDim_t* info, int_t n, BatchDim_t* out)
{
    __shared__ BatchDim_t sh[256];
    BatchDim_t m = 0;
    for (int_t i = threadIdx.x; i < n; i += blockDim.x) if (info[i] > m) m = info[i];
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x]) sh[threadIdx.x] = sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

template<class T>
int sparseTreeFactorBatchGPUT(TBatchFactorizeWorkspace<T>* ws, sForest_t *sforest)
{
    int_t nnodes = sforest->nNodes; 

    if(nnodes < 1)
        return 1;
    
    // Tree containing the supernode limits per level 
    treeTopoInfo_t *treeTopoInfo = &sforest->topoInfo;
    int_t maxTopoLevel = treeTopoInfo->numLvl;
    int_t *eTreeTopLims = treeTopoInfo->eTreeTopLims;

    /* Structure-only data of this forest (node list on the device, marshalled
       pointer/size arrays and per-level maxima): built once per workspace. */
    if (!ws->lcache.valid || ws->lcache.forest != (void *) sforest || ws->lcache.nnodes != nnodes)
        buildLevelCacheT<T>(ws, sforest);

    if (getenv("SLU_DEBUG_LEVELW")) {
        int_t leafw = eTreeTopLims[1] - eTreeTopLims[0], mx = 0, mxl = -1;
        for (int_t l = 0; l < maxTopoLevel; ++l) {
            int_t w = eTreeTopLims[l + 1] - eTreeTopLims[l];
            if (w > mx) { mx = w; mxl = l; }
        }
        printf("[levelw] forest: nodes %lld levels %lld leafWidth %lld widest %lld (level %lld)\n",
               (long long)nnodes, (long long)maxTopoLevel, (long long)leafw,
               (long long)mx, (long long)mxl);
        fflush(stdout);
    }

    if (slu_bprof_on()) for (int i = 0; i < SLU_BPROF_NSTAGE; ++i) slu_bprof_tot[i] = 0.0;
    double bprof_t0 = SuperLU_timer_();

    for(int_t topoLvl = 0; topoLvl < maxTopoLevel; topoLvl++)
        TFactBatchSolve<T>(ws, topoLvl);

    /* pivot replacements: one reduction over all levels, stream-ordered into
       pinned host memory; printed here after a synchronization, or by the
       caller after its own (defer_info: the fast path's one sync per call) */
    maxInfoKernel<<<1, 256, 0, ws->stream>>>(ws->lcache.info, nnodes, ws->d_info_max);
    gpuErrchk(gpuGetLastError());
    gpuErrchk(gpuMemcpyAsync(ws->h_info_max, ws->d_info_max, sizeof(BatchDim_t), gpuMemcpyDeviceToHost, ws->stream));
    if (!ws->defer_info && !ws->capturing) {
        gpuErrchk(gpuStreamSynchronize(ws->stream));
        printf("Factor info = 0 max_info = %d\n", (int) *ws->h_info_max);
    }

    /* The last scatter kernel is asynchronous; without this the caller's
       timer stops before the factorization has finished on the device. */
    const int want_sync = !ws->capturing && (getenv("SLU_BATCH_SYNC") || slu_bprof_on());
    if (want_sync) gpuErrchk(gpuDeviceSynchronize());
    if (want_sync)
        printf("[bsync] synchronized batch factorization wall %.3f ms\n", 1e3*(SuperLU_timer_() - bprof_t0));
    if (slu_bprof_on() && !ws->capturing) {
        double *t = slu_bprof_tot;
        printf("[bprof] TOTAL levels %lld nsup %lld | ms: marshal %.3f getrf %.3f info %.3f trsmU %.3f trsmL %.3f gemm %.3f scatter %.3f | sum %.3f\n",
               (long long)maxTopoLevel, (long long)nnodes, 1e3*t[0], 1e3*t[1], 1e3*t[2], 1e3*t[3], 1e3*t[4], 1e3*t[5], 1e3*t[6],
               1e3*(t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]));
        fflush(stdout);
    }

    return 0;
}

template<class T>
TBatchFactorizeWorkspace<T>* getBatchFactorizeWorkspaceT(
    int_t nsupers, int_t ldt, trf3dpartitionType<T> *trf3Dpartition, LUStruct_type<T> *LUstruct, 
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info,
    int convertU = 1
)
{
#ifdef HAVE_MAGMA
    TBatchFactorizeWorkspace<T>* ws = new TBatchFactorizeWorkspace<T>();
    
    int device_id;
    gpuErrchk( gpuGetDevice(&device_id) );

    int_t* xsup = LUstruct->Glu_persist->xsup;
    int_t n = xsup[nsupers];
    gridinfo_t *grid = &(grid3d->grid2d);

    double tic = SuperLU_timer_();

    /* convertU == 0: the caller already holds U in the row-block layout
       (device-resident reuse builds it once, with the slot map). */
    if (convertU) pconvert_flatten_skyline2UROWDATA(options, grid, LUstruct, stat, n);

    double convert_time = SuperLU_timer_() - tic;

    if (slu_bprof_on()) {
        /* supernode size / panel size statistics (host data, after the U conversion) */
        long long hist[10] = {0}, sumc = 0, maxc = 0, sumlr = 0, maxlr = 0, sumuc = 0, maxuc = 0, nnzLU = 0, nL = 0, nU = 0;
        for (int_t k = 0; k < nsupers; ++k) {
            long long c = xsup[k + 1] - xsup[k];
            int b = 0; while ((1LL << b) < c) ++b;   /* bins 1,2,3-4,5-8,... */
            hist[b > 9 ? 9 : b]++; sumc += c; if (c > maxc) maxc = c;
            int_t *Lidx = LUstruct->Llu->Lrowind_bc_ptr[k], *Uidx = LUstruct->Llu->Ucolind_br_ptr[k];
            if (Lidx) { long long r = Lidx[1]; sumlr += r; if (r > maxlr) maxlr = r; nnzLU += r * c; ++nL; }
            if (Uidx) { long long u = Uidx[1], ur = Uidx[2]; sumuc += u; if (u > maxuc) maxuc = u; nnzLU += u * ur; ++nU; }
        }
        printf("[bprof] supernodes %lld  cols avg %.2f max %lld | L rows avg %.2f max %lld | U cols avg %.2f max %lld (in %lld of them) | dense L+U entries %lld | ldt(maxsup) %lld\n",
               (long long)nsupers, (double)sumc / nsupers, maxc, nL ? (double)sumlr / nL : 0.0, maxlr,
               nU ? (double)sumuc / nU : 0.0, maxuc, nU, nnzLU, (long long)ldt);
        printf("[bprof] supernode size histogram  1:%lld 2:%lld 3-4:%lld 5-8:%lld 9-16:%lld 17-32:%lld 33-64:%lld 65-128:%lld 129-256:%lld >256:%lld\n",
               hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8], hist[9]);
    }

    // TODO: determine if ldt is supposed to be the same as maxSuperSize?
    ws->ldt = ws->maxSuperSize = ldt;
    ws->nsupers = nsupers;

    // Set up device handles 
    gpuErrchk( gpuStreamCreate(&ws->stream) );
    gpublasCreate( &ws->cuhandle );
#ifdef HAVE_CUDA
    magma_queue_create_from_cuda(device_id, ws->stream, ws->cuhandle, NULL, &ws->magma_queue);
#elif defined(HAVE_HIP)
    magma_queue_create_from_hip(device_id, ws->stream, ws->cuhandle, NULL, &ws->magma_queue);
#endif

    // Copy the xsup to the GPU 
    tic = SuperLU_timer_();
    gpuErrchk(gpuMalloc(&ws->xsup, (nsupers + 1) * sizeof(int_t)));
    gpuErrchk(gpuMemcpy(ws->xsup, xsup, (nsupers + 1) * sizeof(int_t), gpuMemcpyHostToDevice));

    // Copy the flattened LU data over to the GPU 
    // TODO: I currently have to make a GPU friendly copy of the globa ids of blocks within L
    // and compute block offsets. Can this be avoided with a change to the L index structure?
    copyHostLUDataToGPU<T>(ws, LUstruct->Llu, nsupers);

    double copy_time = SuperLU_timer_() - tic;

    // Allocate marhsalling workspace
    tic = SuperLU_timer_();
    if (getenv("SLU_DEBUG_LEVELW")) {
        printf("[levelw] marshall arrays sized to mxLeafNode = %lld\n",
               (long long) trf3Dpartition->mxLeafNode); fflush(stdout);
    }
    ws->marshall_data.setBatchSize(trf3Dpartition->mxLeafNode);
    ws->sc_marshall_data.setBatchSize(trf3Dpartition->mxLeafNode);

    // Determine buffer sizes for schur complement updates and supernode lists 
    batchAllocateGemmBuffers<T>(ws, LUstruct, trf3Dpartition, grid3d);
    double ws_time = SuperLU_timer_() - tic;
    
    printf("\tSky2UROWDATA Convert time = %.4f\n", convert_time);
    printf("\tH2D Copy time = %.4f\n", copy_time);
    printf("\tWorkspace alloc time = %.4f\n", ws_time);

    return ws;
#endif
}

template<class T>
void copyGPULUDataToHostT(
    TBatchFactorizeWorkspace<T>* ws, LUStruct_type<T> *LUstruct, gridinfo3d_t *grid3d,
    SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
)
{
    LocalLU_type<T>& d_localLU = ws->d_localLU;
    LocalLU_type<T>* host_Llu = LUstruct->Llu;

    double tic = SuperLU_timer_();
    
    // Only need to copy the nzval data arrays when moving from the GPU to the Host 
    gpuErrchk( gpuMemcpy(host_Llu->Lnzval_bc_dat, d_localLU.Lnzval_bc_dat, d_localLU.Lnzval_bc_cnt * sizeof(T), gpuMemcpyDeviceToHost) );
    gpuErrchk( gpuMemcpy(host_Llu->Unzval_br_new_dat, d_localLU.Unzval_br_new_dat, d_localLU.Unzval_br_new_cnt * sizeof(T), gpuMemcpyDeviceToHost) );
    
    double copy_time = SuperLU_timer_() - tic;

    // Convert the host data from block row to skyline 
    int_t* xsup = LUstruct->Glu_persist->xsup;
    int_t n = xsup[ws->nsupers];
    gridinfo_t *grid = &(grid3d->grid2d);

    tic = SuperLU_timer_();
    pconvertUROWDATA2skyline(options, grid, LUstruct, stat, n);
    double convert_time = SuperLU_timer_() - tic;

    printf("\tD2H Copy time = %.4f\n", copy_time);
    printf("\tConvert time = %.4f\n", convert_time);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Device-resident reuse: refill the device L/U values straight from A
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<class T>
__global__ void scatterAvalsKernel(const T* a, const int64_t* map, int_t nnz, int64_t Lcnt, T* L, T* U)
{
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nnz) return;
    int64_t m = map[p];
    if (m < 0) return;
    if (m < Lcnt) L[m] = a[p];
    else          U[m - Lcnt] = a[p];
}

/* One-time setup on the first (DOFACT) call: device copies of the slot map and
   of A's values, and pinned registration of the three host buffers that cross
   the bus every step (A values in, L and U values out). */
template<class T>
int batchDevResSetupT(TBatchFactorizeWorkspace<T>* ws, LUStruct_type<T> *LUstruct, T *avals, int_t nnz, const int64_t *map_host)
{
    LocalLU_type<T>* Llu = LUstruct->Llu;
    ws->nnz_a = nnz;
    gpuErrchk(gpuMalloc(&ws->d_avals, sizeof(T) * nnz));
    gpuErrchk(gpuMalloc(&ws->d_map, sizeof(int64_t) * nnz));
    gpuErrchk(gpuMemcpy(ws->d_map, map_host, sizeof(int64_t) * nnz, gpuMemcpyHostToDevice));
    ws->h_map = (int64_t *) malloc(sizeof(int64_t) * nnz);
    memcpy(ws->h_map, map_host, sizeof(int64_t) * nnz);
#ifdef HAVE_CUDA
    void  *ptrs[3]  = { avals, Llu->Lnzval_bc_dat, Llu->Unzval_br_new_dat };
    size_t sizes[3] = { sizeof(T) * (size_t) nnz, sizeof(T) * (size_t) Llu->Lnzval_bc_cnt, sizeof(T) * (size_t) Llu->Unzval_br_new_cnt };
    for (int i = 0; i < 3; ++i) {
        if (cudaHostRegister(ptrs[i], sizes[i], cudaHostRegisterDefault) == cudaSuccess) ws->pinned[i] = ptrs[i];
        else { cudaGetLastError(); printf("[devres] cudaHostRegister of buffer %d failed; using pageable copies\n", i); }
    }
#endif
    return 0;
}

/* Every call: upload A's values, zero the device factors, scatter. */
template<class T>
int batchDevResRefillT(TBatchFactorizeWorkspace<T>* ws, const T *avals, int_t nnz)
{
    LocalLU_type<T>& d = ws->d_localLU;
    if (nnz != ws->nnz_a) { fprintf(stderr, "batchDevResRefill: nnz changed (%lld -> %lld)\n", (long long) ws->nnz_a, (long long) nnz); return -1; }
    double t0 = SuperLU_timer_();
    gpuErrchk(gpuMemcpyAsync(ws->d_avals, avals, sizeof(T) * nnz, gpuMemcpyHostToDevice, ws->stream));
    gpuErrchk(gpuStreamSynchronize(ws->stream));
    double t1 = SuperLU_timer_();
    gpuErrchk(gpuMemsetAsync(d.Lnzval_bc_dat, 0, sizeof(T) * d.Lnzval_bc_cnt, ws->stream));
    gpuErrchk(gpuMemsetAsync(d.Unzval_br_new_dat, 0, sizeof(T) * d.Unzval_br_new_cnt, ws->stream));
    int nthreads = 256;
    int64_t nblocks = ((int64_t) nnz + nthreads - 1) / nthreads;
    scatterAvalsKernel<T><<<(unsigned) nblocks, nthreads, 0, ws->stream>>>(ws->d_avals, ws->d_map, nnz, (int64_t) d.Lnzval_bc_cnt, d.Lnzval_bc_dat, d.Unzval_br_new_dat);
    gpuErrchk(gpuGetLastError());
    gpuErrchk(gpuStreamSynchronize(ws->stream));
    double t2 = SuperLU_timer_();
    printf("\tDevRes refill time = %.4f (A upload %.4f, zero+scatter %.4f)\n", t2 - t0, t1 - t0, t2 - t1);
    return 0;
}

template<class T>
__global__ void gatherUvalsKernel(const T* src, const int64_t* map, int64_t n, T* dst)
{
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int64_t m = map[j];
    dst[j] = (m < 0) ? zeroT<T>() : src[m];
}

/* Inverse of every diagonal block, one thread block per local block column:
   Linv = inv(unit lower part), Uinv = inv(upper part), both knsupc x knsupc
   column-major, by column-wise substitution (what pdCompute_Diag_Inv gets
   from dtrtri).  Thread j owns column j of both inverses. */
template<class T>
__global__ void diagInvKernel(int_t nsupers, int npcol, int mycol, const int_t* xsup,
                              const long int* Lrowind_off, const int_t* Lrowind_dat,
                              const long int* Lnzval_off, const T* Lnzval,
                              const long int* Linv_off, T* Linv, const long int* Uinv_off, T* Uinv)
{
    int_t lk = blockIdx.x;
    int_t k = (int_t) lk * npcol + mycol;
    if (k >= nsupers) return;
    if (Lrowind_off[lk] < 0 || Linv_off[lk] < 0 || Uinv_off[lk] < 0 || Lnzval_off[lk] < 0) return;
    int n = (int)(xsup[k + 1] - xsup[k]);
    int nsupr = (int) Lrowind_dat[Lrowind_off[lk] + 1];
    const T* L = Lnzval + Lnzval_off[lk];
    T* Li = Linv + Linv_off[lk];
    T* Ui = Uinv + Uinv_off[lk];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        /* column j of inv(L), L unit lower */
        for (int i = 0; i < j; ++i) Li[j * n + i] = zeroT<T>();
        Li[j * n + j] = one<T>();
        for (int i = j + 1; i < n; ++i) {
            T s = zeroT<T>();
            for (int l = j; l < i; ++l) s += L[l * nsupr + i] * Li[j * n + l];
            Li[j * n + i] = -s;
        }
        /* column j of inv(U), U upper non-unit */
        for (int i = j + 1; i < n; ++i) Ui[j * n + i] = zeroT<T>();
        for (int i = j; i >= 0; --i) {
            T s = (i == j) ? one<T>() : zeroT<T>();
            for (int l = i + 1; l <= j; ++l) s -= L[l * nsupr + i] * Ui[j * n + l];
            Ui[j * n + i] = s / L[i * nsupr + i];
        }
    }
}

template<class T>
int batchDevResSolveSetupT(TBatchFactorizeWorkspace<T>* ws, const int64_t *umap_host, int64_t ucnt)
{
    ws->ucnt = ucnt;
    if (umap_host && ucnt > 0) {   /* column-wise U solve: gather map */
        gpuErrchk(gpuMalloc(&ws->d_umap, sizeof(int64_t) * ucnt));
        gpuErrchk(gpuMemcpy(ws->d_umap, umap_host, sizeof(int64_t) * ucnt, gpuMemcpyHostToDevice));
    }                              /* else: row-data U solve, same layout as the factorization's U */
    ws->solve_ready = 1;
    return 0;
}

/* Reuse step: hand the device factors to the GPU triangular solve without
   touching the host: L values by device copy, U values gathered into the
   solve's column-wise layout, diagonal inverses computed on the device. */
template<class T>
int batchDevResSolveRefreshT(TBatchFactorizeWorkspace<T>* ws, LUStruct_type<T> *LUstruct, int_t nsupers, int npcol, int mycol)
{
    LocalLU_type<T>* Llu = LUstruct->Llu;
    LocalLU_type<T>& d = ws->d_localLU;
    if (!ws->solve_ready) return -1;
    const int prof = slu_bprof_on();   /* syncs only for the timing print; the work is stream-ordered */
    double t0 = SuperLU_timer_();
    gpuErrchk(gpuMemcpyAsync(Llu->d_Lnzval_bc_dat, d.Lnzval_bc_dat, sizeof(T) * d.Lnzval_bc_cnt, gpuMemcpyDeviceToDevice, ws->stream));
    if (prof) gpuErrchk(gpuStreamSynchronize(ws->stream));
    double t1 = SuperLU_timer_();
    if (ws->d_umap) {
        int nthreads = 256;
        int64_t nblocks = (ws->ucnt + nthreads - 1) / nthreads;
        gatherUvalsKernel<T><<<(unsigned) nblocks, nthreads, 0, ws->stream>>>(d.Unzval_br_new_dat, ws->d_umap, ws->ucnt, Llu->d_Unzval_bc_dat);
        gpuErrchk(gpuGetLastError());
    } else {
        /* row-data U solve reads the same layout the factorization produced */
        if (Llu->d_Unzval_br_new_dat == NULL) { fprintf(stderr, "solve refresh: d_Unzval_br_new_dat not allocated\n"); return -1; }
        gpuErrchk(gpuMemcpyAsync(Llu->d_Unzval_br_new_dat, d.Unzval_br_new_dat, sizeof(T) * (size_t) d.Unzval_br_new_cnt, gpuMemcpyDeviceToDevice, ws->stream));
    }
    if (prof) gpuErrchk(gpuStreamSynchronize(ws->stream));
    double t2 = SuperLU_timer_();
    {
        int_t nsupers_j = (nsupers + npcol - 1) / npcol;
        diagInvKernel<T><<<(unsigned) nsupers_j, 32, 0, ws->stream>>>(nsupers, npcol, mycol, Llu->d_xsup,
            Llu->d_Lrowind_bc_offset, Llu->d_Lrowind_bc_dat, Llu->d_Lnzval_bc_offset, Llu->d_Lnzval_bc_dat,
            Llu->d_Linv_bc_offset, Llu->d_Linv_bc_dat, Llu->d_Uinv_bc_offset, Llu->d_Uinv_bc_dat);
        gpuErrchk(gpuGetLastError());
    }
    if (prof) {
        gpuErrchk(gpuStreamSynchronize(ws->stream));
        double t3 = SuperLU_timer_();
        printf("\tDevRes solve refresh time = %.4f (L copy %.4f, U gather %.4f, diag inv %.4f)\n", t3 - t0, t1 - t0, t2 - t1, t3 - t2);
    }
    return 0;
}

/* Stage 4 kernels: device L/U slot <- R[i]*C[j] * (caller's value), either
   from one contiguous staging array or through the per-system pointers. */
template<class T>
__global__ void scatterSysValsKernel(const T* vals, const int64_t* map2, const double* scale2, int_t nnz, int64_t Lcnt, T* L, T* U)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nnz) return;
    int64_t m = map2[q];
    if (m < 0) return;
    T v = scale2[q] * vals[q];
    if (m < Lcnt) L[m] = v; else U[m - Lcnt] = v;
}
template<class T, class V>
__global__ void scatterSysPtrsKernel(V* const* Aptrs, const int* ent_sys, const int* ent_idx, const int64_t* map2, const double* scale2,
                                     int_t nnz, int64_t Lcnt, T* L, T* U)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nnz) return;
    int64_t m = map2[q];
    if (m < 0) return;
    T v = (T)(scale2[q] * Aptrs[ent_sys[q]][ent_idx[q]]);
    if (m < Lcnt) L[m] = v; else U[m - Lcnt] = v;
}

template<class T>
int batchDevResSetupAT(TBatchFactorizeWorkspace<T>* ws, int nsys, int_t nnz2, const int64_t *posmap,
                       const double *scale2, const int *ent_sys, const int *ent_idx, double anorm)
{
    if (!ws->h_map) return -1;
    std::vector<int64_t> map2(nnz2);
    int64_t nmiss = 0;
    for (int_t q = 0; q < nnz2; ++q) {
        int64_t pos = posmap[q];
        map2[q] = (pos >= 0 && pos < ws->nnz_a) ? ws->h_map[pos] : -1;
        if (map2[q] < 0) ++nmiss;
    }
    ws->nnz2 = nnz2; ws->nsys = nsys; ws->anorm_cache = anorm;
    gpuErrchk(gpuMalloc(&ws->d_map2, sizeof(int64_t) * nnz2));
    gpuErrchk(gpuMalloc(&ws->d_scale2, sizeof(double) * nnz2));
    gpuErrchk(gpuMalloc(&ws->d_ent_sys, sizeof(int) * nnz2));
    gpuErrchk(gpuMalloc(&ws->d_ent_idx, sizeof(int) * nnz2));
    gpuErrchk(gpuMalloc(&ws->d_Aptrs, sizeof(double*) * nsys));
    gpuErrchk(gpuMemcpy(ws->d_map2, map2.data(), sizeof(int64_t) * nnz2, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ws->d_scale2, scale2, sizeof(double) * nnz2, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ws->d_ent_sys, ent_sys, sizeof(int) * nnz2, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ws->d_ent_idx, ent_idx, sizeof(int) * nnz2, gpuMemcpyHostToDevice));
#ifdef HAVE_CUDA
    if (cudaHostAlloc((void**)&ws->h_avals_cat, sizeof(T) * (size_t) nnz2, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError(); ws->h_avals_cat = (T*) malloc(sizeof(T) * (size_t) nnz2);
    }
#else
    ws->h_avals_cat = (T*) malloc(sizeof(T) * (size_t) nnz2);
#endif
    printf("[devres] A map: %lld entries from %d systems, unmapped %lld\n", (long long) nnz2, nsys, (long long) nmiss);
    return 0;
}

/* The values of all systems, concatenated in a pinned host buffer, for host
   work on them (the SamePattern check).  Device values are gathered on the
   device and come across the bus in one copy; host values the caller copies
   into the returned buffer itself.  The buffer is scratch: the next refill
   overwrites it. */
/* The per-system value pointers go to the device only when they changed
   (a synchronous copy of pageable memory): never while a graph is captured,
   so the caller sends them before the capture. */
template<class T>
int batchDevResSendAptrsT(TBatchFactorizeWorkspace<T>* ws, T **Aptrs)
{
    if (!ws->d_Aptrs) return -1;
    if (ws->h_Aptrs && memcmp(ws->h_Aptrs, Aptrs, sizeof(T*) * ws->nsys) == 0) return 0;
    if (!ws->h_Aptrs) ws->h_Aptrs = (T **) malloc(sizeof(T*) * ws->nsys);
    memcpy(ws->h_Aptrs, Aptrs, sizeof(T*) * ws->nsys);
    gpuErrchk(gpuMemcpy(ws->d_Aptrs, Aptrs, sizeof(T*) * ws->nsys, gpuMemcpyHostToDevice));
    return 1;
}

template<class T, class U>
__global__ void gatherSysPtrsKernel(U* const* Aptrs, const int* ent_sys, const int* ent_idx, int_t nnz, T* out)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nnz) return;
    out[q] = (T) Aptrs[ent_sys[q]][ent_idx[q]];
}

/* Launches of the two kernels above through the caller's pointers.  ws->a_wide: the caller's values are double while
   the factors are T (mixed precision, T = float only). */
template<class T>
void launchGatherSysPtrs(TBatchFactorizeWorkspace<T>* ws, unsigned nblocks, int nthreads)
{
    if (ws->a_wide) ABORT("device values wider than the factors: single precision factors only");
    gatherSysPtrsKernel<T, T><<<nblocks, nthreads, 0, ws->stream>>>((T* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->nnz2, ws->d_avals);
}
template<>
void launchGatherSysPtrs<float>(TBatchFactorizeWorkspace<float>* ws, unsigned nblocks, int nthreads)
{
    if (ws->a_wide)
        gatherSysPtrsKernel<float, double><<<nblocks, nthreads, 0, ws->stream>>>((double* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->nnz2, ws->d_avals);
    else
        gatherSysPtrsKernel<float, float><<<nblocks, nthreads, 0, ws->stream>>>((float* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->nnz2, ws->d_avals);
}
template<class T>
void launchScatterSysPtrs(TBatchFactorizeWorkspace<T>* ws, unsigned nblocks, int nthreads)
{
    LocalLU_type<T>& d = ws->d_localLU;
    if (ws->a_wide) ABORT("device values wider than the factors: single precision factors only");
    scatterSysPtrsKernel<T, T><<<nblocks, nthreads, 0, ws->stream>>>((T* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->d_map2, ws->d_scale2,
                                                                    ws->nnz2, (int64_t) d.Lnzval_bc_cnt, d.Lnzval_bc_dat, d.Unzval_br_new_dat);
}
template<>
void launchScatterSysPtrs<float>(TBatchFactorizeWorkspace<float>* ws, unsigned nblocks, int nthreads)
{
    LocalLU_type<float>& d = ws->d_localLU;
    if (ws->a_wide)
        scatterSysPtrsKernel<float, double><<<nblocks, nthreads, 0, ws->stream>>>((double* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->d_map2, ws->d_scale2,
                                                                                  ws->nnz2, (int64_t) d.Lnzval_bc_cnt, d.Lnzval_bc_dat, d.Unzval_br_new_dat);
    else
        scatterSysPtrsKernel<float, float><<<nblocks, nthreads, 0, ws->stream>>>((float* const*) ws->d_Aptrs, ws->d_ent_sys, ws->d_ent_idx, ws->d_map2, ws->d_scale2,
                                                                                ws->nnz2, (int64_t) d.Lnzval_bc_cnt, d.Lnzval_bc_dat, d.Unzval_br_new_dat);
}

template<class T>
int batchDevResGatherAT(TBatchFactorizeWorkspace<T>* ws, int from_device, T **Aptrs, T **host_cat)
{
    if (!ws->d_map2 || !ws->h_avals_cat) return -1;
    *host_cat = ws->h_avals_cat;
    if (!from_device) return 0;
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ws->nnz2 + nthreads - 1) / nthreads;
    if (!ws->capturing) batchDevResSendAptrsT<T>(ws, Aptrs);
    launchGatherSysPtrs<T>(ws, (unsigned) nblocks, nthreads);
    gpuErrchk(gpuGetLastError());
    gpuErrchk(gpuMemcpyAsync(ws->h_avals_cat, ws->d_avals, sizeof(T) * (size_t) ws->nnz2, gpuMemcpyDeviceToHost, ws->stream));
    gpuErrchk(gpuStreamSynchronize(ws->stream));
    return 0;
}

/* New equilibration on the same pattern and row permutations: only the
   per-entry scaling of the A-side map changes. */
template<class T>
int batchDevResRescaleAT(TBatchFactorizeWorkspace<T>* ws, const double *scale2, int_t nnz2)
{
    if (!ws->d_scale2 || nnz2 != ws->nnz2) return -1;
    gpuErrchk(gpuMemcpy(ws->d_scale2, scale2, sizeof(double) * nnz2, gpuMemcpyHostToDevice));
    return 0;
}

template<class T>
int batchDevResRefillAT(TBatchFactorizeWorkspace<T>* ws, int from_device, T **Aptrs, const int *nnzd)
{
    LocalLU_type<T>& d = ws->d_localLU;
    if (!ws->d_map2) return -1;
    double t0 = SuperLU_timer_(), t1;
    gpuErrchk(gpuMemsetAsync(d.Lnzval_bc_dat, 0, sizeof(T) * d.Lnzval_bc_cnt, ws->stream));
    gpuErrchk(gpuMemsetAsync(d.Unzval_br_new_dat, 0, sizeof(T) * d.Unzval_br_new_cnt, ws->stream));
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ws->nnz2 + nthreads - 1) / nthreads;
    if (from_device) {
        if (!ws->capturing) batchDevResSendAptrsT<T>(ws, Aptrs);
        t1 = SuperLU_timer_();
        launchScatterSysPtrs<T>(ws, (unsigned) nblocks, nthreads);
    } else {
        size_t off = 0;
        for (int s = 0; s < ws->nsys; ++s) { memcpy(ws->h_avals_cat + off, Aptrs[s], sizeof(T) * (size_t) nnzd[s]); off += nnzd[s]; }
        if ((int_t) off != ws->nnz2) { fprintf(stderr, "batchDevResRefillA: nnz changed (%lld -> %lld)\n", (long long) ws->nnz2, (long long) off); return -1; }
        gpuErrchk(gpuMemcpyAsync(ws->d_avals, ws->h_avals_cat, sizeof(T) * (size_t) ws->nnz2, gpuMemcpyHostToDevice, ws->stream));
        gpuErrchk(gpuStreamSynchronize(ws->stream));
        t1 = SuperLU_timer_();
        scatterSysValsKernel<T><<<(unsigned) nblocks, nthreads, 0, ws->stream>>>(ws->d_avals, ws->d_map2, ws->d_scale2,
                                                                                  ws->nnz2, (int64_t) d.Lnzval_bc_cnt, d.Lnzval_bc_dat, d.Unzval_br_new_dat);
    }
    gpuErrchk(gpuGetLastError());
    ws->a_prefilled = 1;
    if (slu_bprof_on()) {
        gpuErrchk(gpuStreamSynchronize(ws->stream));
        double t2 = SuperLU_timer_();
        printf("\tDevRes A refill time = %.4f (%s %.4f, zero+scatter %.4f)\n", t2 - t0, from_device ? "pointers" : "gather+upload", t1 - t0, t2 - t1);
    }
    return 0;
}

template<class T>
void batchDevResFreeT(TBatchFactorizeWorkspace<T>* ws)
{
    if (ws->h_map) { free(ws->h_map); ws->h_map = nullptr; }
    if (ws->h_Aptrs) { free(ws->h_Aptrs); ws->h_Aptrs = nullptr; }
    if (ws->d_map2)    { gpuErrchk(gpuFree(ws->d_map2));    ws->d_map2 = nullptr; }
    if (ws->d_scale2)  { gpuErrchk(gpuFree(ws->d_scale2));  ws->d_scale2 = nullptr; }
    if (ws->d_ent_sys) { gpuErrchk(gpuFree(ws->d_ent_sys)); ws->d_ent_sys = nullptr; }
    if (ws->d_ent_idx) { gpuErrchk(gpuFree(ws->d_ent_idx)); ws->d_ent_idx = nullptr; }
    if (ws->d_Aptrs)   { gpuErrchk(gpuFree(ws->d_Aptrs));   ws->d_Aptrs = nullptr; }
#ifdef HAVE_CUDA
    if (ws->h_avals_cat) { if (cudaFreeHost(ws->h_avals_cat) != cudaSuccess) { cudaGetLastError(); free(ws->h_avals_cat); } ws->h_avals_cat = nullptr; }
#else
    if (ws->h_avals_cat) { free(ws->h_avals_cat); ws->h_avals_cat = nullptr; }
#endif
#ifdef HAVE_CUDA
    for (int i = 0; i < 3; ++i) if (ws->pinned[i]) { cudaHostUnregister(ws->pinned[i]); ws->pinned[i] = nullptr; }
#endif
    if (ws->d_avals) { gpuErrchk(gpuFree(ws->d_avals)); ws->d_avals = nullptr; }
    if (ws->d_map)   { gpuErrchk(gpuFree(ws->d_map));   ws->d_map = nullptr; }
    if (ws->d_umap)  { gpuErrchk(gpuFree(ws->d_umap));  ws->d_umap = nullptr; }
}

template<class T>
void freeBatchFactorizeWorkspaceT(TBatchFactorizeWorkspace<T>* ws)
{
    batchDevResFreeT<T>(ws);
    gpuErrchk( gpuFree(ws->d_lblock_gid_dat) );
    gpuErrchk( gpuFree(ws->d_lblock_gid_offsets) );
    gpuErrchk( gpuFree(ws->d_lblock_gid_ptrs) );
    gpuErrchk( gpuFree(ws->d_lblock_start_dat) );
    gpuErrchk( gpuFree(ws->d_lblock_start_offsets) );
    gpuErrchk( gpuFree(ws->d_lblock_start_ptrs) );
    gpuErrchk( gpuFree(ws->gemm_buff_base) );
    gpuErrchk( gpuFree(ws->gemm_buff_offsets) );
    gpuErrchk( gpuFree(ws->gemm_buff_ptrs) );
    gpuErrchk( gpuFree(ws->perm_c_supno) );
    gpuErrchk( gpuFree(ws->xsup) );

    LocalLU_type<T>& d_localLU = ws->d_localLU;
    gpuErrchk( gpuFree(d_localLU.Lrowind_bc_dat) );
    gpuErrchk( gpuFree(d_localLU.Lrowind_bc_offset) );
    gpuErrchk( gpuFree(d_localLU.Lrowind_bc_ptr) );
    gpuErrchk( gpuFree(d_localLU.Lnzval_bc_dat) );
    gpuErrchk( gpuFree(d_localLU.Lnzval_bc_offset) );
    gpuErrchk( gpuFree(d_localLU.Lnzval_bc_ptr) );
    gpuErrchk( gpuFree(d_localLU.Ucolind_br_dat) );
    gpuErrchk( gpuFree(d_localLU.Ucolind_br_offset) );
    gpuErrchk( gpuFree(d_localLU.Ucolind_br_ptr) );
    gpuErrchk( gpuFree(d_localLU.Unzval_br_new_dat) );
    gpuErrchk( gpuFree(d_localLU.Unzval_br_new_offset) );
    gpuErrchk( gpuFree(d_localLU.Unzval_br_new_ptr) );
#ifdef HAVE_MAGMA
    magma_queue_destroy(ws->magma_queue);
#endif
    gpublasDestroy( ws->cuhandle );
    gpuErrchk( gpuStreamDestroy(ws->stream) );
    freeLevelCacheT<T>(ws);
    if (ws->d_info_max) { gpuErrchk(gpuFree(ws->d_info_max)); ws->d_info_max = nullptr; }
    if (ws->h_info_max) {
#ifdef HAVE_CUDA
        if (cudaFreeHost(ws->h_info_max) != cudaSuccess) { cudaGetLastError(); free(ws->h_info_max); }
#else
        free(ws->h_info_max);
#endif
        ws->h_info_max = nullptr;
    }
    //YL: not sure why the destructor TBatchLUMarshallData and TBatchSCUMarshallData are not called. Calling them explicitly here. 
    ws->marshall_data.DeleteTBatchLUMarshallData();
    ws->sc_marshall_data.DeleteTBatchSCUMarshallData();
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// GPU-resident RHS / solution for the batched interface
//
// T is the precision of the solver (factors, x vector, scalings), U the precision of the caller's device arrays
// (values, right-hand sides, solutions).  U == T in the plain interfaces; T = float with U = double is the
// mixed-precision one (psgssvx3d_csc_vbatch_d2: single factorization and solves on double data, refined in double).
// CTX is dvbatch_ctx_t or svbatch_ctx_t; the per-system pointer arrays are stored as T** there and cast here.
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static inline int vb_wide(const dvbatch_ctx_t *) { return 0; }
static inline int vb_wide(const svbatch_ctx_t *ctx) { return ctx->wide; }

template<class T, class U>
__global__ void vbatchStackRhsKernel(int_t m_big, int nrhs, const int_t* rowsys, const int_t* rowloc, const int_t* rhsdst,
                                     const T* rscale, U* const* RHSptrs, const int* ldRHS, T* b)
{
    int_t g = (int_t)((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= m_big) return;
    int_t d = rowsys[g], i = rowloc[g];
    const U* rhs = RHSptrs[d];
    for (int k = 0; k < nrhs; ++k)
        b[(int64_t)k * m_big + rhsdst[g]] = (T)(rscale[g] * rhs[(int64_t)k * ldRHS[d] + i]);
}

template<class T, class U>
__global__ void vbatchUnstackXKernel(int_t m_big, int nrhs, const int_t* rowsys, const int_t* rowloc, const int_t* xsrc,
                                     const T* cscale, U* const* Xptrs, const int* ldX, const T* b)
{
    int_t g = (int_t)((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= m_big) return;
    int_t d = rowsys[g], i = rowloc[g];
    U* x = Xptrs[d];
    for (int k = 0; k < nrhs; ++k)
        x[(int64_t)k * ldX[d] + i] = (U)(cscale[g] * b[(int64_t)k * m_big + xsrc[g]]);
}

template<class CTX> void vb_ir_free(CTX *ctx);

/* Build (once, on the DOFACT call) the row maps that fold the per-system
   equilibration and permutations of the RHS and solution into two gathers. */
template<class CTX, class T>
int vb_gpures_setup(CTX *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr,
                    T **ReqPtr, T **CeqPtr, DiagScale_t *DiagScale)
{
    int_t m_big = ctx->m_big;
    std::vector<int_t> rowsys(m_big), rowloc(m_big), rhsdst(m_big), xsrc(m_big);
    std::vector<T> rscale(m_big), cscale(m_big);
    int_t off = 0;
    for (int d = 0; d < batchCount; ++d) {
        int rowequ = (DiagScale[d] == ROW || DiagScale[d] == BOTH);
        int colequ = (DiagScale[d] == COL || DiagScale[d] == BOTH);
        for (int i = 0; i < m[d]; ++i) {
            int_t g = off + i;
            rowsys[g] = d; rowloc[g] = i;
            rhsdst[g] = off + CpivPtr[d][RpivPtr[d][i]];
            xsrc[g]   = off + CpivPtr[d][i];
            rscale[g] = rowequ ? ReqPtr[d][i] : (T) 1.0;
            cscale[g] = colequ ? CeqPtr[d][i] : (T) 1.0;
        }
        off += m[d];
    }
    gpuErrchk(gpuMalloc(&ctx->d_b, sizeof(T) * (size_t) m_big * ctx->nrhs));
    gpuErrchk(gpuMalloc(&ctx->d_rowsys, sizeof(int_t) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_rowloc, sizeof(int_t) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_rhsdst, sizeof(int_t) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_xsrc,   sizeof(int_t) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_rscale, sizeof(T) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_cscale, sizeof(T) * m_big));
    gpuErrchk(gpuMalloc(&ctx->d_RHSptrs, sizeof(void*) * batchCount));
    gpuErrchk(gpuMalloc(&ctx->d_Xptrs,   sizeof(void*) * batchCount));
    gpuErrchk(gpuMalloc(&ctx->d_ldRHS, sizeof(int) * batchCount));
    gpuErrchk(gpuMalloc(&ctx->d_ldX,   sizeof(int) * batchCount));
    gpuErrchk(gpuMemcpy(ctx->d_rowsys, rowsys.data(), sizeof(int_t) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_rowloc, rowloc.data(), sizeof(int_t) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_rhsdst, rhsdst.data(), sizeof(int_t) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_xsrc,   xsrc.data(),   sizeof(int_t) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_rscale, rscale.data(), sizeof(T) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_cscale, cscale.data(), sizeof(T) * m_big, gpuMemcpyHostToDevice));
    return 0;
}

/* The per-system pointer arrays only go to the device when they changed
   since the last call (a synchronous copy of pageable memory otherwise). */
static int vbatch_send_ptrs(void *d_ptrs, int *d_ld, void **h_ptrs, int **h_ld, const void *ptrs, int *ld, int n)
{
    if (*h_ptrs && memcmp(*h_ptrs, ptrs, sizeof(void*) * n) == 0 && memcmp(*h_ld, ld, sizeof(int) * n) == 0) return 0;
    if (!*h_ptrs) { *h_ptrs = malloc(sizeof(void*) * n); *h_ld = (int *) malloc(sizeof(int) * n); }
    memcpy(*h_ptrs, ptrs, sizeof(void*) * n); memcpy(*h_ld, ld, sizeof(int) * n);
    gpuErrchk(gpuMemcpy(d_ptrs, ptrs, sizeof(void*) * n, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(d_ld, ld, sizeof(int) * n, gpuMemcpyHostToDevice));
    return 1;
}

template<class CTX, class T, class U>
int vb_gpures_stack(CTX *ctx, int batchCount, T **RHSptr, int *ldRHS, int nrhs)
{
    double t0 = SuperLU_timer_();
    vbatch_send_ptrs(ctx->d_RHSptrs, ctx->d_ldRHS, (void**)&ctx->h_RHSptrs, &ctx->h_ldRHS, RHSptr, ldRHS, batchCount);
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->m_big + nthreads - 1) / nthreads;
    vbatchStackRhsKernel<T, U><<<(unsigned) nblocks, nthreads>>>(ctx->m_big, nrhs, ctx->d_rowsys, ctx->d_rowloc, ctx->d_rhsdst,
                                                                ctx->d_rscale, (U* const*) ctx->d_RHSptrs, ctx->d_ldRHS, ctx->d_b);
    gpuErrchk(gpuGetLastError());
    if (slu_bprof_on()) { gpuErrchk(gpuDeviceSynchronize()); printf("\tGPURES stack RHS time = %.4f\n", SuperLU_timer_() - t0); }
    return 0;
}

template<class CTX, class T, class U>
int vb_gpures_unstack(CTX *ctx, int batchCount, T **Xptr, int *ldX, int nrhs)
{
    double t0 = SuperLU_timer_();
    vbatch_send_ptrs(ctx->d_Xptrs, ctx->d_ldX, (void**)&ctx->h_Xptrs, &ctx->h_ldX, Xptr, ldX, batchCount);
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->m_big + nthreads - 1) / nthreads;
    vbatchUnstackXKernel<T, U><<<(unsigned) nblocks, nthreads>>>(ctx->m_big, nrhs, ctx->d_rowsys, ctx->d_rowloc, ctx->d_xsrc,
                                                                ctx->d_cscale, (U* const*) ctx->d_Xptrs, ctx->d_ldX, ctx->d_b);
    gpuErrchk(gpuGetLastError());
    gpuErrchk(gpuDeviceSynchronize());   /* end of the call: the caller's X is ready */
    if (slu_bprof_on()) printf("\tGPURES unstack X time = %.4f\n", SuperLU_timer_() - t0);
    return 0;
}

/* New equilibration, same permutations: refresh the per-row scalings of the
   RHS and solution gathers. */
template<class CTX, class T>
int vb_gpures_rescale(CTX *ctx, int batchCount, int *m, T **ReqPtr, T **CeqPtr, DiagScale_t *DiagScale)
{
    int_t m_big = ctx->m_big;
    std::vector<T> rscale(m_big), cscale(m_big);
    int_t off = 0;
    for (int d = 0; d < batchCount; ++d) {
        int rowequ = (DiagScale[d] == ROW || DiagScale[d] == BOTH);
        int colequ = (DiagScale[d] == COL || DiagScale[d] == BOTH);
        for (int i = 0; i < m[d]; ++i) {
            rscale[off + i] = rowequ ? ReqPtr[d][i] : (T) 1.0;
            cscale[off + i] = colequ ? CeqPtr[d][i] : (T) 1.0;
        }
        off += m[d];
    }
    gpuErrchk(gpuMemcpy(ctx->d_rscale, rscale.data(), sizeof(T) * m_big, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_cscale, cscale.data(), sizeof(T) * m_big, gpuMemcpyHostToDevice));
    return 0;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Fast solve path: the caller's RHS straight into the solver's x vector, and the solver's x straight into the
// caller's solution, through maps that fold the stacking, the per-system scalings and permutations, and the
// stacked system's own permutation into one gather each (see dSOLVEstruct_t.fast_*).
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<class T, class U>
__global__ void vbatchFastStackKernel(int_t xlen, const int_t* fin_g, const int* fin_j, const int_t* rowsys, const int_t* rowloc,
                                      const T* rscale, U* const* RHSptrs, const int* ldRHS, T* x)
{
    int_t s = (int_t)((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= xlen) return;
    int_t g = fin_g[s];
    if (g < 0) { x[s] = (T) 0.0; return; }
    int_t d = rowsys[g], i = rowloc[g];
    x[s] = (T)(rscale[g] * RHSptrs[d][(int64_t) fin_j[s] * ldRHS[d] + i]);
}

template<class T, class U>
__global__ void vbatchFastUnstackKernel(int_t m_big, int nrhs, const int_t* fout_s, const int_t* rowsys, const int_t* rowloc,
                                        const T* cscale, U* const* Xptrs, const int* ldX, const T* x)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (int64_t) m_big * nrhs) return;
    int_t g = (int_t)(q % m_big); int j = (int)(q / m_big);
    int_t d = rowsys[g], i = rowloc[g];
    Xptrs[d][(int64_t) j * ldX[d] + i] = (U)(cscale[g] * x[fout_s[q]]);
}

template<class CTX>
int vb_fast_setup(CTX *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr, int nrhs,
                  const int_t *fast_in, const int_t *fast_out, int_t xlen)
{
    int_t m_big = ctx->m_big;
    std::vector<int_t> inv(m_big, -1), xsrc(m_big);
    int_t off = 0;
    for (int d = 0; d < batchCount; ++d) {
        for (int i = 0; i < m[d]; ++i) { inv[off + CpivPtr[d][RpivPtr[d][i]]] = off + i; xsrc[off + i] = off + CpivPtr[d][i]; }
        off += m[d];
    }
    std::vector<int_t> fin_g(xlen), fout_s((size_t) m_big * nrhs);
    std::vector<int> fin_j(xlen);
    for (int_t s = 0; s < xlen; ++s) {
        int_t v = fast_in[s];
        if (v < 0) { fin_g[s] = -1; fin_j[s] = 0; continue; }
        fin_g[s] = inv[v % m_big]; fin_j[s] = (int)(v / m_big);
        if (fin_g[s] < 0) return -1;
    }
    for (int j = 0; j < nrhs; ++j)
        for (int_t g = 0; g < m_big; ++g) {
            int_t s = fast_out[xsrc[g] + (int_t) j * m_big];
            if (s < 0 || s >= xlen) return -1;
            fout_s[g + (int_t) j * m_big] = s;
        }
    if (ctx->d_fin_g) gpuErrchk(gpuFree(ctx->d_fin_g));
    if (ctx->d_fin_j) gpuErrchk(gpuFree(ctx->d_fin_j));
    if (ctx->d_fout_s) gpuErrchk(gpuFree(ctx->d_fout_s));
    gpuErrchk(gpuMalloc(&ctx->d_fin_g, sizeof(int_t) * xlen));
    gpuErrchk(gpuMalloc(&ctx->d_fin_j, sizeof(int) * xlen));
    gpuErrchk(gpuMalloc(&ctx->d_fout_s, sizeof(int_t) * (size_t) m_big * nrhs));
    gpuErrchk(gpuMemcpy(ctx->d_fin_g, fin_g.data(), sizeof(int_t) * xlen, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_fin_j, fin_j.data(), sizeof(int) * xlen, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_fout_s, fout_s.data(), sizeof(int_t) * (size_t) m_big * nrhs, gpuMemcpyHostToDevice));
    ctx->fast_xlen = xlen;
    return 0;
}

template<class CTX>
int vb_fast_send_ptrs(CTX *ctx, int batchCount, const void *RHSptr, int *ldRHS, const void *Xptr, int *ldX)
{
    vbatch_send_ptrs(ctx->d_RHSptrs, ctx->d_ldRHS, (void**)&ctx->h_RHSptrs, &ctx->h_ldRHS, RHSptr, ldRHS, batchCount);
    vbatch_send_ptrs(ctx->d_Xptrs, ctx->d_ldX, (void**)&ctx->h_Xptrs, &ctx->h_ldX, Xptr, ldX, batchCount);
    return 0;
}

template<class CTX, class T, class U>
int vb_fast_stack(CTX *ctx, T *d_x, void *stream)
{
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->fast_xlen + nthreads - 1) / nthreads;
    vbatchFastStackKernel<T, U><<<(unsigned) nblocks, nthreads, 0, (gpuStream_t) stream>>>(ctx->fast_xlen, ctx->d_fin_g, ctx->d_fin_j, ctx->d_rowsys, ctx->d_rowloc,
                                                                                          ctx->d_rscale, (U* const*) ctx->d_RHSptrs, ctx->d_ldRHS, d_x);
    gpuErrchk(gpuGetLastError());
    return 0;
}

template<class CTX, class T, class U>
int vb_fast_unstack(CTX *ctx, int nrhs, const T *d_x, void *stream)
{
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->m_big * nrhs + nthreads - 1) / nthreads;
    vbatchFastUnstackKernel<T, U><<<(unsigned) nblocks, nthreads, 0, (gpuStream_t) stream>>>(ctx->m_big, nrhs, ctx->d_fout_s, ctx->d_rowsys, ctx->d_rowloc,
                                                                                            ctx->d_cscale, (U* const*) ctx->d_Xptrs, ctx->d_ldX, d_x);
    gpuErrchk(gpuGetLastError());
    return 0;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// CUDA graph of a whole reuse call: everything issued on the stream between begin and end is recorded, not run; the
// instantiated graph replays it with one launch.
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static int vb_graph_begin(void *stream)
{
#ifdef HAVE_CUDA
    cudaError_t e = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeRelaxed);
    if (e != cudaSuccess) { printf("[graph] begin capture failed: %s\n", cudaGetErrorString(e)); (void) cudaGetLastError(); return -1; }
    return 0;
#else
    return -1;
#endif
}

static int vb_graph_end(void *stream, void **exec)
{
#ifdef HAVE_CUDA
    cudaGraph_t g = NULL; cudaGraphExec_t x = NULL;
    cudaError_t e = cudaStreamEndCapture((cudaStream_t) stream, &g);
    if (e != cudaSuccess || g == NULL) { printf("[graph] end capture failed: %s\n", cudaGetErrorString(e)); (void) cudaGetLastError(); return -1; }
    size_t nnodes = 0;
    cudaGraphGetNodes(g, NULL, &nnodes);
#if CUDART_VERSION >= 12000
    e = cudaGraphInstantiate(&x, g, 0);
#else
    e = cudaGraphInstantiate(&x, g, NULL, NULL, 0);
#endif
    cudaGraphDestroy(g);
    if (e != cudaSuccess) { printf("[graph] instantiate failed: %s\n", cudaGetErrorString(e)); (void) cudaGetLastError(); return -1; }
    *exec = (void *) x;
    printf("[graph] captured the reuse call: %zu nodes\n", nnodes);
    return 0;
#else
    return -1;
#endif
}

static int vb_graph_launch(void *exec, void *stream)
{
#ifdef HAVE_CUDA
    gpuErrchk(cudaGraphLaunch((cudaGraphExec_t) exec, (cudaStream_t) stream));
    gpuErrchk(cudaStreamSynchronize((cudaStream_t) stream));
    return 0;
#else
    return -1;
#endif
}

static void vb_graph_free(void **exec)
{
#ifdef HAVE_CUDA
    if (*exec) { cudaGraphExecDestroy((cudaGraphExec_t) *exec); *exec = NULL; }
#endif
}

template<class CTX>
void vb_gpures_free(CTX *ctx)
{
    void **p[] = { (void**)&ctx->d_b, (void**)&ctx->d_rowsys, (void**)&ctx->d_rowloc, (void**)&ctx->d_rhsdst, (void**)&ctx->d_xsrc,
                   (void**)&ctx->d_rscale, (void**)&ctx->d_cscale, (void**)&ctx->d_RHSptrs, (void**)&ctx->d_Xptrs,
                   (void**)&ctx->d_ldRHS, (void**)&ctx->d_ldX, (void**)&ctx->d_fin_g, (void**)&ctx->d_fin_j, (void**)&ctx->d_fout_s };
    for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); ++i) if (*p[i]) { gpuErrchk(gpuFree(*p[i])); *p[i] = NULL; }
    void **h[] = { (void**)&ctx->h_RHSptrs, (void**)&ctx->h_Xptrs, (void**)&ctx->h_ldRHS, (void**)&ctx->h_ldX };
    for (size_t i = 0; i < sizeof(h) / sizeof(h[0]); ++i) if (*h[i]) { free(*h[i]); *h[i] = NULL; }
    ctx->fast_xlen = 0;
    vb_graph_free(&ctx->graph_exec); ctx->graph_state = 0;
    vb_ir_free(ctx);
}

/* C entry points: double, and single with the caller's arrays in single (ctx->wide == 0) or double (ctx->wide). */
extern "C" {

int dvbatch_gpures_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr,
                         double **ReqPtr, double **CeqPtr, DiagScale_t *DiagScale)
{ return vb_gpures_setup<dvbatch_ctx_t, double>(ctx, batchCount, m, RpivPtr, CpivPtr, ReqPtr, CeqPtr, DiagScale); }
int dvbatch_gpures_stack(dvbatch_ctx_t *ctx, int batchCount, double **RHSptr, int *ldRHS, int nrhs)
{ return vb_gpures_stack<dvbatch_ctx_t, double, double>(ctx, batchCount, RHSptr, ldRHS, nrhs); }
int dvbatch_gpures_unstack(dvbatch_ctx_t *ctx, int batchCount, double **Xptr, int *ldX, int nrhs)
{ return vb_gpures_unstack<dvbatch_ctx_t, double, double>(ctx, batchCount, Xptr, ldX, nrhs); }
int dvbatch_gpures_rescale(dvbatch_ctx_t *ctx, int batchCount, int *m, double **ReqPtr, double **CeqPtr, DiagScale_t *DiagScale)
{ return vb_gpures_rescale<dvbatch_ctx_t, double>(ctx, batchCount, m, ReqPtr, CeqPtr, DiagScale); }
int dvbatch_fast_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr, int nrhs,
                       const int_t *fast_in, const int_t *fast_out, int_t xlen)
{ return vb_fast_setup(ctx, batchCount, m, RpivPtr, CpivPtr, nrhs, fast_in, fast_out, xlen); }
int dvbatch_fast_send_ptrs(dvbatch_ctx_t *ctx, int batchCount, double **RHSptr, int *ldRHS, double **Xptr, int *ldX)
{ return vb_fast_send_ptrs(ctx, batchCount, RHSptr, ldRHS, Xptr, ldX); }
int dvbatch_fast_stack(dvbatch_ctx_t *ctx, double *d_x, void *stream)
{ return vb_fast_stack<dvbatch_ctx_t, double, double>(ctx, d_x, stream); }
int dvbatch_fast_unstack(dvbatch_ctx_t *ctx, int nrhs, const double *d_x, void *stream)
{ return vb_fast_unstack<dvbatch_ctx_t, double, double>(ctx, nrhs, d_x, stream); }
int dvbatch_graph_begin(void *stream) { return vb_graph_begin(stream); }
int dvbatch_graph_end(void *stream, void **exec) { return vb_graph_end(stream, exec); }
int dvbatch_graph_launch(void *exec, void *stream) { return vb_graph_launch(exec, stream); }
void dvbatch_graph_free(void **exec) { vb_graph_free(exec); }
void dvbatch_gpures_free(dvbatch_ctx_t *ctx) { vb_gpures_free(ctx); }

int svbatch_gpures_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr,
                         float **ReqPtr, float **CeqPtr, DiagScale_t *DiagScale)
{ return vb_gpures_setup<svbatch_ctx_t, float>(ctx, batchCount, m, RpivPtr, CpivPtr, ReqPtr, CeqPtr, DiagScale); }
int svbatch_gpures_stack(svbatch_ctx_t *ctx, int batchCount, float **RHSptr, int *ldRHS, int nrhs)
{
    return ctx->wide ? vb_gpures_stack<svbatch_ctx_t, float, double>(ctx, batchCount, RHSptr, ldRHS, nrhs)
                     : vb_gpures_stack<svbatch_ctx_t, float, float>(ctx, batchCount, RHSptr, ldRHS, nrhs);
}
int svbatch_gpures_unstack(svbatch_ctx_t *ctx, int batchCount, float **Xptr, int *ldX, int nrhs)
{
    return ctx->wide ? vb_gpures_unstack<svbatch_ctx_t, float, double>(ctx, batchCount, Xptr, ldX, nrhs)
                     : vb_gpures_unstack<svbatch_ctx_t, float, float>(ctx, batchCount, Xptr, ldX, nrhs);
}
int svbatch_gpures_rescale(svbatch_ctx_t *ctx, int batchCount, int *m, float **ReqPtr, float **CeqPtr, DiagScale_t *DiagScale)
{ return vb_gpures_rescale<svbatch_ctx_t, float>(ctx, batchCount, m, ReqPtr, CeqPtr, DiagScale); }
int svbatch_fast_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int **RpivPtr, int **CpivPtr, int nrhs,
                       const int_t *fast_in, const int_t *fast_out, int_t xlen)
{ return vb_fast_setup(ctx, batchCount, m, RpivPtr, CpivPtr, nrhs, fast_in, fast_out, xlen); }
int svbatch_fast_send_ptrs(svbatch_ctx_t *ctx, int batchCount, float **RHSptr, int *ldRHS, float **Xptr, int *ldX)
{ return vb_fast_send_ptrs(ctx, batchCount, RHSptr, ldRHS, Xptr, ldX); }
int svbatch_fast_stack(svbatch_ctx_t *ctx, float *d_x, void *stream)
{
    return ctx->wide ? vb_fast_stack<svbatch_ctx_t, float, double>(ctx, d_x, stream)
                     : vb_fast_stack<svbatch_ctx_t, float, float>(ctx, d_x, stream);
}
int svbatch_fast_unstack(svbatch_ctx_t *ctx, int nrhs, const float *d_x, void *stream)
{
    return ctx->wide ? vb_fast_unstack<svbatch_ctx_t, float, double>(ctx, nrhs, d_x, stream)
                     : vb_fast_unstack<svbatch_ctx_t, float, float>(ctx, nrhs, d_x, stream);
}
int svbatch_graph_begin(void *stream) { return vb_graph_begin(stream); }
int svbatch_graph_end(void *stream, void **exec) { return vb_graph_end(stream, exec); }
int svbatch_graph_launch(void *exec, void *stream) { return vb_graph_launch(exec, stream); }
void svbatch_graph_free(void **exec) { vb_graph_free(exec); }
void svbatch_gpures_free(svbatch_ctx_t *ctx) { vb_gpures_free(ctx); }

} /* extern "C" */

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// C interface
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
typedef TBatchFactorizeWorkspace<float >        sBatchFactorizeWorkspace;
typedef TBatchFactorizeWorkspace<double>        dBatchFactorizeWorkspace;
typedef TBatchFactorizeWorkspace<doublecomplex> zBatchFactorizeWorkspace;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Iterative refinement on the device for the batched fast path (GPU-resident A, RHS and solution).
//
// One refinement step is one batched SpMV (the residual of every system of the batch, in the caller's original,
// unscaled and unpermuted ordering) and one triangular solve.  Nothing is synchronized and nothing is decided on
// the host: a correction is accepted per system and right-hand side on the device, when it lowers that system's
// backward error ||b - A x||_inf / ||b||_inf, so the whole sequence can be captured in the CUDA graph of the call.
//
// The residual, the candidate solution and the backward errors are always double, whatever the precision T of the
// solver and U of the caller's arrays: with T = float and U = double this is mixed-precision refinement (single
// factorization and solves, residual and solution in double).
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
#define VBATCH_IR_NT 128

/* Batched SpMV over the stacked rows of all systems, one thread per (row, right-hand side):
       resid != 0:  y = b - A x      (b through the caller's per-system pointers)
       resid == 0:  y = A x
   The structure is one CSR over the stacked rows (rowptr / col: stacked column / idx: position of the entry in its
   system's value array); the values are read where the caller keeps them, through the per-system pointers, so no
   copy of A is made per call.  x and y are stacked double vectors of m_big entries per right-hand side. */
template<class U>
__global__ void vbatchSpmvKernel(int_t m_big, int nrhs, int resid, const int* rowptr, const int* col, const int* idx,
                                 const int_t* rowsys, const int_t* rowloc, U* const* Aptrs,
                                 U* const* RHSptrs, const int* ldRHS, const double* x, double* y)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (int64_t) m_big * nrhs) return;
    int_t g = (int_t)(q % m_big); int j = (int)(q / m_big);
    int_t d = rowsys[g];
    const U* a = Aptrs[d];
    const double* xj = x + (int64_t) j * m_big;
    double s = 0.0;
    for (int p = rowptr[g]; p < rowptr[g + 1]; ++p) s += (double) a[idx[p]] * xj[col[p]];
    y[q] = resid ? (double) RHSptrs[d][(int64_t) j * ldRHS[d] + rowloc[g]] - s : s;
}

/* xn = (first ? 0 : X) + C * z: the solver's result z (a solution, or a correction) brought back to the caller's
   ordering and scaling, into a stacked candidate; the caller's X is not written here. */
template<class T, class U>
__global__ void vbatchIRUpdateKernel(int_t m_big, int nrhs, int first, const int_t* fout_s, const int_t* rowsys,
                                     const int_t* rowloc, const T* cscale, U* const* Xptrs, const int* ldX,
                                     const T* z, double* xn)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (int64_t) m_big * nrhs) return;
    int_t g = (int_t)(q % m_big); int j = (int)(q / m_big);
    double v = (double) cscale[g] * (double) z[fout_s[q]];
    if (!first) { int_t d = rowsys[g]; v += (double) Xptrs[d][(int64_t) j * ldX[d] + rowloc[g]]; }
    xn[q] = v;
}

__device__ inline double vbatch_nanmax(double a, double b) { return (b > a || b != b) ? b : a; }   /* NaN is kept */

/* One block per (system, right-hand side): backward error of the candidate, ||r2||_inf / ||b||_inf, and the decision.
   The first candidate (the plain solve) is always taken; a refined one only if it lowers the backward error. */
template<class U>
__global__ void vbatchIRNormKernel(int nsys, int_t m_big, int first, const int_t* sysrow, U* const* RHSptrs,
                                   const int* ldRHS, const double* r2, double* berr, int* acc)
{
    __shared__ double srn[VBATCH_IR_NT], sbn[VBATCH_IR_NT];
    int dj = blockIdx.x, d = dj % nsys, j = dj / nsys, t = threadIdx.x;
    int_t g0 = sysrow[d], md = sysrow[d + 1] - g0;
    const U* b = RHSptrs[d] + (int64_t) j * ldRHS[d];
    const double* r = r2 + (int64_t) j * m_big + g0;
    double rn = 0.0, bn = 0.0;
    for (int_t i = t; i < md; i += VBATCH_IR_NT) { rn = vbatch_nanmax(rn, fabs(r[i])); bn = vbatch_nanmax(bn, fabs((double) b[i])); }
    srn[t] = rn; sbn[t] = bn;
    __syncthreads();
    for (int h = VBATCH_IR_NT / 2; h > 0; h >>= 1) {
        if (t < h) { srn[t] = vbatch_nanmax(srn[t], srn[t + h]); sbn[t] = vbatch_nanmax(sbn[t], sbn[t + h]); }
        __syncthreads();
    }
    if (t == 0) {
        double e = (sbn[0] > 0.0) ? srn[0] / sbn[0] : srn[0];
        int a = first ? 1 : (e < berr[dj]);   /* NaN never lowers anything */
        if (a) berr[dj] = e;
        acc[dj] = a;
    }
}

/* Accepted candidates go to the caller's X, and their residual becomes the right-hand side of the next correction. */
template<class U>
__global__ void vbatchIRAcceptKernel(int_t m_big, int nrhs, int nsys, const int* acc, const int_t* rowsys, const int_t* rowloc,
                                     U* const* Xptrs, const int* ldX, const double* xn, const double* r2, double* r)
{
    int64_t q = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (int64_t) m_big * nrhs) return;
    int_t g = (int_t)(q % m_big); int j = (int)(q / m_big);
    int_t d = rowsys[g];
    if (!acc[d + (int64_t) j * nsys]) return;
    Xptrs[d][(int64_t) j * ldX[d] + rowloc[g]] = (U) xn[q];
    r[q] = r2[q];
}

/* The residual into the solver's x layout, as vbatchFastStackKernel does with the right-hand side.  A system whose
   last correction was rejected has stopped: its right-hand side is zero, so are its later corrections. */
template<class T>
__global__ void vbatchIRStackKernel(int_t xlen, int_t m_big, int nsys, const int_t* fin_g, const int* fin_j, const int_t* rowsys,
                                    const T* rscale, const int* acc, const double* r, T* x)
{
    int_t s = (int_t)((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= xlen) return;
    int_t g = fin_g[s];
    if (g < 0) { x[s] = (T) 0.0; return; }
    int j = fin_j[s];
    x[s] = acc[rowsys[g] + (int64_t) j * nsys] ? (T)((double) rscale[g] * r[g + (int64_t) j * m_big]) : (T) 0.0;
}

template<class CTX>
void vb_ir_free(CTX *ctx)
{
    void **p[] = { (void**)&ctx->d_ir_rowptr, (void**)&ctx->d_ir_col, (void**)&ctx->d_ir_idx, (void**)&ctx->d_ir_sysrow,
                   (void**)&ctx->d_ir_r, (void**)&ctx->d_ir_r2, (void**)&ctx->d_ir_xn, (void**)&ctx->d_ir_berr, (void**)&ctx->d_ir_acc };
    for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); ++i) if (*p[i]) { gpuErrchk(gpuFree(*p[i])); *p[i] = NULL; }
    if (ctx->h_ir_berr) {
#ifdef HAVE_CUDA
        if (cudaFreeHost(ctx->h_ir_berr) != cudaSuccess) { cudaGetLastError(); free(ctx->h_ir_berr); }
#else
        free(ctx->h_ir_berr);
#endif
        ctx->h_ir_berr = NULL;
    }
    ctx->ir_ready = 0;
}

/* Build (on the DOFACT call, after the factorization) the CSR structure of the batch in the caller's original
   ordering.  At that point the row indices of every handle carry perm_c[perm_r[.]] (the driver permutes them in
   place), which is undone here; the columns and the positions of the entries are the caller's. */
template<class CTX>
int vb_ir_setup(CTX *ctx, int batchCount, int *m, int *n, handle_t *SparseMatrix_handles,
                int **RpivPtr, int **CpivPtr)
{
    vb_ir_free(ctx);
    int_t m_big = ctx->m_big;
    int nrhs = ctx->nrhs;
    int64_t nnz_all = 0;
    for (int d = 0; d < batchCount; ++d) {
        if (m[d] != n[d]) return -1;
        nnz_all += ((NCformat *) ((SuperMatrix *) SparseMatrix_handles[d])->Store)->nnz;
    }
    if (nnz_all > (int64_t) INT_MAX || nrhs < 1) return -1;

    std::vector<int> rowptr((size_t) m_big + 1, 0), col((size_t) nnz_all), idx((size_t) nnz_all);
    std::vector<int_t> sysrow((size_t) batchCount + 1);
    std::vector<int> inv;
    int_t off = 0;
    for (int d = 0; d < batchCount; ++d) {      /* row counts */
        NCformat *As = (NCformat *) ((SuperMatrix *) SparseMatrix_handles[d])->Store;
        sysrow[d] = off;
        inv.assign(m[d], -1);
        for (int i = 0; i < m[d]; ++i) {
            int pr = RpivPtr[d][i];
            if (pr < 0 || pr >= m[d]) return -1;
            int pc = CpivPtr[d][pr];
            if (pc < 0 || pc >= m[d] || inv[pc] >= 0) return -1;
            inv[pc] = i;
        }
        for (int_t p = 0; p < As->nnz; ++p) {
            int_t ir = As->rowind[p];
            if (ir < 0 || ir >= m[d]) return -1;
            ++rowptr[off + inv[ir] + 1];
        }
        off += m[d];
    }
    sysrow[batchCount] = off;
    for (int_t g = 0; g < m_big; ++g) rowptr[g + 1] += rowptr[g];
    std::vector<int> next(rowptr.begin(), rowptr.end() - 1);
    off = 0;
    for (int d = 0; d < batchCount; ++d) {      /* fill, columns ascending within a row */
        NCformat *As = (NCformat *) ((SuperMatrix *) SparseMatrix_handles[d])->Store;
        inv.assign(m[d], -1);
        for (int i = 0; i < m[d]; ++i) inv[CpivPtr[d][RpivPtr[d][i]]] = i;
        for (int jc = 0; jc < n[d]; ++jc)
            for (int_t p = As->colptr[jc]; p < As->colptr[jc + 1]; ++p) {
                int k = next[off + inv[As->rowind[p]]]++;
                col[k] = (int) (off + jc);
                idx[k] = (int) p;
            }
        off += m[d];
    }

    size_t nv = (size_t) m_big * nrhs, ns = (size_t) batchCount * nrhs;
    gpuErrchk(gpuMalloc(&ctx->d_ir_rowptr, sizeof(int) * ((size_t) m_big + 1)));
    gpuErrchk(gpuMalloc(&ctx->d_ir_col, sizeof(int) * (size_t) SUPERLU_MAX(nnz_all, 1)));
    gpuErrchk(gpuMalloc(&ctx->d_ir_idx, sizeof(int) * (size_t) SUPERLU_MAX(nnz_all, 1)));
    gpuErrchk(gpuMalloc(&ctx->d_ir_sysrow, sizeof(int_t) * ((size_t) batchCount + 1)));
    gpuErrchk(gpuMalloc(&ctx->d_ir_r, sizeof(double) * nv));
    gpuErrchk(gpuMalloc(&ctx->d_ir_r2, sizeof(double) * nv));
    gpuErrchk(gpuMalloc(&ctx->d_ir_xn, sizeof(double) * nv));
    gpuErrchk(gpuMalloc(&ctx->d_ir_berr, sizeof(double) * ns));
    gpuErrchk(gpuMalloc(&ctx->d_ir_acc, sizeof(int) * ns));
    gpuErrchk(gpuMemcpy(ctx->d_ir_rowptr, rowptr.data(), sizeof(int) * ((size_t) m_big + 1), gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_ir_col, col.data(), sizeof(int) * (size_t) nnz_all, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_ir_idx, idx.data(), sizeof(int) * (size_t) nnz_all, gpuMemcpyHostToDevice));
    gpuErrchk(gpuMemcpy(ctx->d_ir_sysrow, sysrow.data(), sizeof(int_t) * ((size_t) batchCount + 1), gpuMemcpyHostToDevice));
#ifdef HAVE_CUDA
    if (cudaHostAlloc((void**)&ctx->h_ir_berr, sizeof(double) * ns, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError(); ctx->h_ir_berr = (double *) malloc(sizeof(double) * ns);
    }
#else
    ctx->h_ir_berr = (double *) malloc(sizeof(double) * ns);
#endif
    for (size_t i = 0; i < ns; ++i) ctx->h_ir_berr[i] = -1.0;
    ctx->ir_ready = 1;
    return 0;
}

/* Batched SpMV on the stream: y = b - A x (resid) or y = A x, x and y stacked double vectors (m_big per right-hand
   side), A and b where the caller keeps them (the per-system pointers must have been sent: [sd]batchDevResSendAptrs,
   [sd]vbatch_fast_send_ptrs). */
template<class CTX, class T, class U>
int vb_spmv(CTX *ctx, int nrhs, int resid, const double *d_xs, double *d_ys, void *stream)
{
    TBatchFactorizeWorkspace<T> *ws = (TBatchFactorizeWorkspace<T> *) ctx->LUstruct.batch_dev;
    if (!ctx->ir_ready || !ws || !ws->d_Aptrs) return -1;
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->m_big * nrhs + nthreads - 1) / nthreads;
    vbatchSpmvKernel<U><<<(unsigned) nblocks, nthreads, 0, (gpuStream_t) stream>>>(ctx->m_big, nrhs, resid, ctx->d_ir_rowptr, ctx->d_ir_col,
        ctx->d_ir_idx, ctx->d_rowsys, ctx->d_rowloc, (U* const*) ws->d_Aptrs, (U* const*) ctx->d_RHSptrs, ctx->d_ldRHS, d_xs, d_ys);
    gpuErrchk(gpuGetLastError());
    return 0;
}

/* After a solve (first != 0) or a correction solve: candidate x, its residual (the batched SpMV), its backward
   error and the per-system decision, then the accepted candidates into the caller's X. */
template<class CTX, class T, class U>
int vb_ir_update(CTX *ctx, int nrhs, int first, const T *d_x, void *stream)
{
    gpuStream_t st = (gpuStream_t) stream;
    int nthreads = 256, nsys = ctx->batchCount;
    int64_t nblocks = ((int64_t) ctx->m_big * nrhs + nthreads - 1) / nthreads;
    vbatchIRUpdateKernel<T, U><<<(unsigned) nblocks, nthreads, 0, st>>>(ctx->m_big, nrhs, first, ctx->d_fout_s, ctx->d_rowsys, ctx->d_rowloc,
        ctx->d_cscale, (U* const*) ctx->d_Xptrs, ctx->d_ldX, d_x, ctx->d_ir_xn);
    if (vb_spmv<CTX, T, U>(ctx, nrhs, 1, ctx->d_ir_xn, ctx->d_ir_r2, stream)) return -1;
    vbatchIRNormKernel<U><<<(unsigned) (nsys * nrhs), VBATCH_IR_NT, 0, st>>>(nsys, ctx->m_big, first, ctx->d_ir_sysrow, (U* const*) ctx->d_RHSptrs,
        ctx->d_ldRHS, ctx->d_ir_r2, ctx->d_ir_berr, ctx->d_ir_acc);
    vbatchIRAcceptKernel<U><<<(unsigned) nblocks, nthreads, 0, st>>>(ctx->m_big, nrhs, nsys, ctx->d_ir_acc, ctx->d_rowsys, ctx->d_rowloc,
        (U* const*) ctx->d_Xptrs, ctx->d_ldX, ctx->d_ir_xn, ctx->d_ir_r2, ctx->d_ir_r);
    gpuErrchk(gpuGetLastError());
    return 0;
}

/* The current residual as the right-hand side of the next correction solve. */
template<class CTX, class T>
int vb_ir_stack(CTX *ctx, T *d_x, void *stream)
{
    int nthreads = 256;
    int64_t nblocks = ((int64_t) ctx->fast_xlen + nthreads - 1) / nthreads;
    vbatchIRStackKernel<T><<<(unsigned) nblocks, nthreads, 0, (gpuStream_t) stream>>>(ctx->fast_xlen, ctx->m_big, ctx->batchCount, ctx->d_fin_g,
        ctx->d_fin_j, ctx->d_rowsys, ctx->d_rscale, ctx->d_ir_acc, ctx->d_ir_r, d_x);
    gpuErrchk(gpuGetLastError());
    return 0;
}

/* The backward errors to the pinned host array h_ir_berr[d + k*batchCount] (valid after the stream is synchronized). */
template<class CTX>
int vb_ir_fetch(CTX *ctx, int nrhs, void *stream)
{
    gpuErrchk(gpuMemcpyAsync(ctx->h_ir_berr, ctx->d_ir_berr, sizeof(double) * (size_t) ctx->batchCount * nrhs,
                             gpuMemcpyDeviceToHost, (gpuStream_t) stream));
    return 0;
}

extern "C" {

void dvbatch_ir_free(dvbatch_ctx_t *ctx) { vb_ir_free(ctx); }
int dvbatch_ir_setup(dvbatch_ctx_t *ctx, int batchCount, int *m, int *n, handle_t *SparseMatrix_handles, int **RpivPtr, int **CpivPtr)
{ return vb_ir_setup(ctx, batchCount, m, n, SparseMatrix_handles, RpivPtr, CpivPtr); }
int dvbatch_spmv(dvbatch_ctx_t *ctx, int nrhs, int resid, const double *d_xs, double *d_ys, void *stream)
{ return vb_spmv<dvbatch_ctx_t, double, double>(ctx, nrhs, resid, d_xs, d_ys, stream); }
int dvbatch_ir_update(dvbatch_ctx_t *ctx, int nrhs, int first, const double *d_x, void *stream)
{ return vb_ir_update<dvbatch_ctx_t, double, double>(ctx, nrhs, first, d_x, stream); }
int dvbatch_ir_stack(dvbatch_ctx_t *ctx, double *d_x, void *stream) { return vb_ir_stack<dvbatch_ctx_t, double>(ctx, d_x, stream); }
int dvbatch_ir_fetch(dvbatch_ctx_t *ctx, int nrhs, void *stream) { return vb_ir_fetch(ctx, nrhs, stream); }

void svbatch_ir_free(svbatch_ctx_t *ctx) { vb_ir_free(ctx); }
int svbatch_ir_setup(svbatch_ctx_t *ctx, int batchCount, int *m, int *n, handle_t *SparseMatrix_handles, int **RpivPtr, int **CpivPtr)
{ return vb_ir_setup(ctx, batchCount, m, n, SparseMatrix_handles, RpivPtr, CpivPtr); }
int svbatch_spmv(svbatch_ctx_t *ctx, int nrhs, int resid, const double *d_xs, double *d_ys, void *stream)
{
    return ctx->wide ? vb_spmv<svbatch_ctx_t, float, double>(ctx, nrhs, resid, d_xs, d_ys, stream)
                     : vb_spmv<svbatch_ctx_t, float, float>(ctx, nrhs, resid, d_xs, d_ys, stream);
}
int svbatch_ir_update(svbatch_ctx_t *ctx, int nrhs, int first, const float *d_x, void *stream)
{
    return ctx->wide ? vb_ir_update<svbatch_ctx_t, float, double>(ctx, nrhs, first, d_x, stream)
                     : vb_ir_update<svbatch_ctx_t, float, float>(ctx, nrhs, first, d_x, stream);
}
int svbatch_ir_stack(svbatch_ctx_t *ctx, float *d_x, void *stream) { return vb_ir_stack<svbatch_ctx_t, float>(ctx, d_x, stream); }
int svbatch_ir_fetch(svbatch_ctx_t *ctx, int nrhs, void *stream) { return vb_ir_fetch(ctx, nrhs, stream); }

} /* extern "C" */

extern "C" {
//single   
int ssparseTreeFactorBatchGPU(sBatchFactorizeWorkspace* ws, sForest_t *sforest)
{
    return sparseTreeFactorBatchGPUT<float>(ws, sforest);
}

sBatchFactorizeWorkspace* sgetBatchFactorizeWorkspace(
    int_t nsupers, int_t ldt, strf3Dpartition_t *trf3Dpartition, sLUstruct_t *LUstruct, 
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
)
{ 
    return getBatchFactorizeWorkspaceT<float>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info); 
}

void scopyGPULUDataToHost(
    sBatchFactorizeWorkspace* ws, sLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
    SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
)
{ 
    copyGPULUDataToHostT<float>(ws, LUstruct, grid3d, SCT_, options, stat); 
}

void sfreeBatchFactorizeWorkspace(sBatchFactorizeWorkspace* ws)
{
    freeBatchFactorizeWorkspaceT<float>(ws);
}

sBatchFactorizeWorkspace* sgetBatchFactorizeWorkspaceEx(
    int_t nsupers, int_t ldt, strf3Dpartition_t *trf3Dpartition, sLUstruct_t *LUstruct,
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info, int convertU
)
{
    return getBatchFactorizeWorkspaceT<float>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info, convertU);
}

int sbatchDevResSetup(sBatchFactorizeWorkspace* ws, sLUstruct_t *LUstruct, float *avals, int_t nnz, const int64_t *map_host)
{
    return batchDevResSetupT<float>(ws, LUstruct, avals, nnz, map_host);
}

int sbatchDevResRefill(sBatchFactorizeWorkspace* ws, const float *avals, int_t nnz)
{
    return batchDevResRefillT<float>(ws, avals, nnz);
}

void sbatchDevResFree(sBatchFactorizeWorkspace* ws)
{
    freeBatchFactorizeWorkspaceT<float>(ws);   /* unregisters the pinned host buffers first */
}

int sbatchDevResSolveSetup(sBatchFactorizeWorkspace* ws, const int64_t *umap_host, int64_t ucnt)
{
    return batchDevResSolveSetupT<float>(ws, umap_host, ucnt);
}

int sbatchDevResSolveReady(sBatchFactorizeWorkspace* ws)
{
    return ws && ws->solve_ready;
}

int sbatchDevResSolveRefresh(sBatchFactorizeWorkspace* ws, sLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol)
{
    return batchDevResSolveRefreshT<float>(ws, LUstruct, nsupers, npcol, mycol);
}

//double
int dsparseTreeFactorBatchGPU(dBatchFactorizeWorkspace* ws, sForest_t *sforest)
{
    return sparseTreeFactorBatchGPUT<double>(ws, sforest);
}

dBatchFactorizeWorkspace* dgetBatchFactorizeWorkspace(
    int_t nsupers, int_t ldt, dtrf3Dpartition_t *trf3Dpartition, dLUstruct_t *LUstruct, 
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
)
{ 
    return getBatchFactorizeWorkspaceT<double>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info); 
}

void dcopyGPULUDataToHost(
    dBatchFactorizeWorkspace* ws, dLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
    SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
)
{ 
    copyGPULUDataToHostT<double>(ws, LUstruct, grid3d, SCT_, options, stat); 
}

void dfreeBatchFactorizeWorkspace(dBatchFactorizeWorkspace* ws)
{ 
    freeBatchFactorizeWorkspaceT<double>(ws); 
}

dBatchFactorizeWorkspace* dgetBatchFactorizeWorkspaceEx(
    int_t nsupers, int_t ldt, dtrf3Dpartition_t *trf3Dpartition, dLUstruct_t *LUstruct, 
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info, int convertU
)
{ 
    return getBatchFactorizeWorkspaceT<double>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info, convertU); 
}

int dbatchDevResSetup(dBatchFactorizeWorkspace* ws, dLUstruct_t *LUstruct, double *avals, int_t nnz, const int64_t *map_host)
{ 
    return batchDevResSetupT<double>(ws, LUstruct, avals, nnz, map_host); 
}

int dbatchDevResRefill(dBatchFactorizeWorkspace* ws, const double *avals, int_t nnz)
{ 
    return batchDevResRefillT<double>(ws, avals, nnz); 
}

void dbatchDevResFree(dBatchFactorizeWorkspace* ws)
{ 
    freeBatchFactorizeWorkspaceT<double>(ws);   /* unregisters the pinned host buffers first */
}

int dbatchDevResSolveSetup(dBatchFactorizeWorkspace* ws, const int64_t *umap_host, int64_t ucnt)
{ 
    return batchDevResSolveSetupT<double>(ws, umap_host, ucnt); 
}

int dbatchDevResSetupA(dBatchFactorizeWorkspace* ws, int nsys, int_t nnz2, const int64_t *posmap,
                       const double *scale2, const int *ent_sys, const int *ent_idx, double anorm)
{ 
    return batchDevResSetupAT<double>(ws, nsys, nnz2, posmap, scale2, ent_sys, ent_idx, anorm); 
}

int dbatchDevResRefillA(dBatchFactorizeWorkspace* ws, int from_device, double **Aptrs, const int *nnzd)
{ 
    return batchDevResRefillAT<double>(ws, from_device, Aptrs, nnzd); 
}

int dbatchDevResRescaleA(dBatchFactorizeWorkspace* ws, const double *scale2, int_t nnz2)
{
    return batchDevResRescaleAT<double>(ws, scale2, nnz2);
}

int dbatchDevResGatherA(dBatchFactorizeWorkspace* ws, int from_device, double **Aptrs, double **host_cat)
{
    return batchDevResGatherAT<double>(ws, from_device, Aptrs, host_cat);
}

int dbatchDevResAReady(dBatchFactorizeWorkspace* ws)
{ 
    return ws && ws->d_map2 != nullptr; 
}

int dbatchDevResAPrefilled(dBatchFactorizeWorkspace* ws)
{ 
    int f = ws ? ws->a_prefilled : 0;
    if (ws) ws->a_prefilled = 0;
    return f;
}

double dbatchDevResAnorm(dBatchFactorizeWorkspace* ws)
{ 
    return ws ? ws->anorm_cache : 0.0; 
}

int dbatchDevResSolveReady(dBatchFactorizeWorkspace* ws)
{ 
    return ws && ws->solve_ready; 
}

int dbatchDevResSolveRefresh(dBatchFactorizeWorkspace* ws, dLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol)
{
    return batchDevResSolveRefreshT<double>(ws, LUstruct, nsupers, npcol, mycol);
}

/* single precision: the same A-side interface; with wide != 0 the caller's device values are double */
int sbatchDevResSetupA(sBatchFactorizeWorkspace* ws, int nsys, int_t nnz2, const int64_t *posmap,
                       const double *scale2, const int *ent_sys, const int *ent_idx, double anorm)
{
    return batchDevResSetupAT<float>(ws, nsys, nnz2, posmap, scale2, ent_sys, ent_idx, anorm);
}
void sbatchDevResSetWide(sBatchFactorizeWorkspace* ws, int wide) { if (ws) ws->a_wide = wide; }
int sbatchDevResRefillA(sBatchFactorizeWorkspace* ws, int from_device, float **Aptrs, const int *nnzd)
{
    return batchDevResRefillAT<float>(ws, from_device, Aptrs, nnzd);
}
int sbatchDevResRescaleA(sBatchFactorizeWorkspace* ws, const double *scale2, int_t nnz2)
{
    return batchDevResRescaleAT<float>(ws, scale2, nnz2);
}
int sbatchDevResGatherA(sBatchFactorizeWorkspace* ws, int from_device, float **Aptrs, float **host_cat)
{
    return batchDevResGatherAT<float>(ws, from_device, Aptrs, host_cat);
}
int sbatchDevResAReady(sBatchFactorizeWorkspace* ws) { return ws && ws->d_map2 != nullptr; }
int sbatchDevResAPrefilled(sBatchFactorizeWorkspace* ws)
{
    int f = ws ? ws->a_prefilled : 0;
    if (ws) ws->a_prefilled = 0;
    return f;
}
double sbatchDevResAnorm(sBatchFactorizeWorkspace* ws) { return ws ? ws->anorm_cache : 0.0; }
void *sbatchDevResStream(sBatchFactorizeWorkspace* ws) { return ws ? (void *) ws->stream : NULL; }
void sbatchDevResSetFlags(sBatchFactorizeWorkspace* ws, int defer_info, int capturing)
{
    if (ws) { ws->defer_info = defer_info; ws->capturing = capturing; }
}
int sbatchDevResInfoMax(sBatchFactorizeWorkspace* ws) { return (ws && ws->h_info_max) ? (int) *ws->h_info_max : 0; }
int sbatchDevResSendAptrs(sBatchFactorizeWorkspace* ws, float **Aptrs) { return batchDevResSendAptrsT<float>(ws, Aptrs); }

zBatchFactorizeWorkspace* zgetBatchFactorizeWorkspaceEx(
    int_t nsupers, int_t ldt, ztrf3Dpartition_t *trf3Dpartition, zLUstruct_t *LUstruct,
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info, int convertU
)
{
    return getBatchFactorizeWorkspaceT<doublecomplex>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info, convertU);
}

int zbatchDevResSetup(zBatchFactorizeWorkspace* ws, zLUstruct_t *LUstruct, doublecomplex *avals, int_t nnz, const int64_t *map_host)
{
    return batchDevResSetupT<doublecomplex>(ws, LUstruct, avals, nnz, map_host);
}

int zbatchDevResRefill(zBatchFactorizeWorkspace* ws, const doublecomplex *avals, int_t nnz)
{
    return batchDevResRefillT<doublecomplex>(ws, avals, nnz);
}

void zbatchDevResFree(zBatchFactorizeWorkspace* ws)
{
    freeBatchFactorizeWorkspaceT<doublecomplex>(ws);   /* unregisters the pinned host buffers first */
}

int zbatchDevResSolveSetup(zBatchFactorizeWorkspace* ws, const int64_t *umap_host, int64_t ucnt)
{
    return batchDevResSolveSetupT<doublecomplex>(ws, umap_host, ucnt);
}

int zbatchDevResSolveReady(zBatchFactorizeWorkspace* ws)
{
    return ws && ws->solve_ready;
}

int zbatchDevResSolveRefresh(zBatchFactorizeWorkspace* ws, zLUstruct_t *LUstruct, int_t nsupers, int npcol, int mycol)
{
    return batchDevResSolveRefreshT<doublecomplex>(ws, LUstruct, nsupers, npcol, mycol);
}

void *dbatchDevResStream(dBatchFactorizeWorkspace* ws)
{
    return ws ? (void *) ws->stream : NULL;
}

void dbatchDevResSetFlags(dBatchFactorizeWorkspace* ws, int defer_info, int capturing)
{
    if (ws) { ws->defer_info = defer_info; ws->capturing = capturing; }
}

int dbatchDevResInfoMax(dBatchFactorizeWorkspace* ws)
{
    return (ws && ws->h_info_max) ? (int) *ws->h_info_max : 0;
}

int dbatchDevResSendAptrs(dBatchFactorizeWorkspace* ws, double **Aptrs)
{
    return batchDevResSendAptrsT<double>(ws, Aptrs);
}

//doublecomplex 
int zsparseTreeFactorBatchGPU(zBatchFactorizeWorkspace* ws, sForest_t *sforest)
{
    return sparseTreeFactorBatchGPUT<doublecomplex>(ws, sforest);
}

zBatchFactorizeWorkspace* zgetBatchFactorizeWorkspace(
    int_t nsupers, int_t ldt, ztrf3Dpartition_t *trf3Dpartition, zLUstruct_t *LUstruct, 
    gridinfo3d_t *grid3d, superlu_dist_options_t *options, SuperLUStat_t *stat, int *info
)
{ 
    return getBatchFactorizeWorkspaceT<doublecomplex>(nsupers, ldt, trf3Dpartition, LUstruct, grid3d, options, stat, info); 
}

void zcopyGPULUDataToHost(
    zBatchFactorizeWorkspace* ws, zLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
    SCT_t *SCT_, superlu_dist_options_t *options, SuperLUStat_t *stat
)
{ 
    copyGPULUDataToHostT<doublecomplex>(ws, LUstruct, grid3d, SCT_, options, stat); 
}

void zfreeBatchFactorizeWorkspace(zBatchFactorizeWorkspace* ws)
{ 
    freeBatchFactorizeWorkspaceT<doublecomplex>(ws); 
}

}