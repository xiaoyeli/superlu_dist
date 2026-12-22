#!/bin/bash
# Build the QCD drivers with NVSHMEM on Perlmutter (multi-GPU triangular solve): pzdrive3d_qcd,
# pcdrive3d_qcd, and pddrive3d_qcd and psdrive3d_qcd, real copies of pzdrive3d_qcd (its test
# matrix has real values) for comparing the four precisions.
# Run it in an empty build directory, e.g. mkdir build_nvshmem && cd build_nvshmem && ../example_scripts/<this script>;
# run with ./batch_script_mpi_runit_perlmutter_3dsolve_gcc_nvshmem_complex_qcd.sh.
#
# NERSC's NVSHMEM 3.2.5 is built for CUDA 12.9, so this uses cudatoolkit/12.9 and the cray-mpich built for it
# (9.0.1; the default 9.1.0 needs CUDA 13). The nvshmem module is not loaded: its path is given directly below.
# MAGMA is off (it is only used by the batched interface).

module load PrgEnv-gnu
module load cmake
module load cudatoolkit/12.9
module load cray-mpich/9.0.1
module load cray-libsci

NVSHMEM_HOME=/global/common/software/nersc9/nvshmem/3.2.5-1-25.03
PARMETIS_ROOT=${PARMETIS_ROOT:-/global/cfs/cdirs/m2957/lib/lib/PrgEnv-gnu/parmetis-4.0.3}
PARMETIS_INCLUDE_DIRS=${PARMETIS_INCLUDE_DIRS:-"${PARMETIS_ROOT}/include;${PARMETIS_ROOT}/metis/include"}
PARMETIS_LIBRARIES=${PARMETIS_LIBRARIES:-"${PARMETIS_ROOT}/build/Linux-x86_64/libparmetis/libparmetis.so;${PARMETIS_ROOT}/build/Linux-x86_64/libmetis/libmetis.so"}

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O2 -std=c11 -DPRNTlevel=0 -DPROFlevel=0 -DDEBUGlevel=0 -DAdd_" \
  -DCMAKE_CXX_FLAGS="-O2 -std=c++17" \
  -DCMAKE_C_COMPILER=cc \
  -DCMAKE_CXX_COMPILER=CC \
  -DCMAKE_Fortran_COMPILER=ftn \
  -DXSDK_ENABLE_Fortran=OFF \
  -Denable_scomplex=ON \
  -DTPL_ENABLE_INTERNAL_BLASLIB=OFF \
  -DTPL_ENABLE_LAPACKLIB=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DTPL_ENABLE_CUDALIB=ON \
  -DCMAKE_CUDA_FLAGS="-I${NVSHMEM_HOME}/include -I${MPICH_DIR}/include -ccbin=CC" \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_STANDARD=17 \
  -DTPL_ENABLE_MAGMALIB=OFF \
  -DTPL_ENABLE_COMBBLASLIB=OFF \
  -DTPL_BLAS_LIBRARIES=$CRAY_LIBSCI_PREFIX/lib/libsci_gnu_mp.so \
  -DTPL_LAPACK_LIBRARIES=$CRAY_LIBSCI_PREFIX/lib/libsci_gnu_mp.so \
  -DTPL_PARMETIS_INCLUDE_DIRS="${PARMETIS_INCLUDE_DIRS}" \
  -DTPL_PARMETIS_LIBRARIES="${PARMETIS_LIBRARIES}" \
  -DTPL_ENABLE_NVSHMEM=ON \
  -DTPL_NVSHMEM_LIBRARIES="-L${CUDA_HOME}/lib64/stubs -lnvidia-ml -L/usr/lib64 -lgdrapi -lstdc++ -L/opt/cray/libfabric/2.3.1/lib64 -lfabric -L${NVSHMEM_HOME}/lib -lnvshmem" \
  -DMPIEXEC_NUMPROC_FLAG=-n \
  -DMPIEXEC_EXECUTABLE=/usr/bin/srun

make -j16 pzdrive3d_qcd pcdrive3d_qcd pddrive3d_qcd psdrive3d_qcd
