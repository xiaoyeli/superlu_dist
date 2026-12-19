#pragma once 
#include <mpi.h>
#include "superlu_defs.h"
#include "superlu_sdefs.h"
#include "superlu_ddefs.h"
#include "superlu_zdefs.h"
/* The single complex type 'complex' is supported only when the library is
   built with enable_scomplex=ON (SLU_HAVE_SCOMPLEX in superlu_dist_config.h). */
#ifdef SLU_HAVE_SCOMPLEX
#include "superlu_cdefs.h"
/* the single complex struct for Ftype = complex, else void */
#define SLU_CTYPE_OR_VOID(ctype) \
    typename std::conditional<std::is_same<Ftype, complex>::value, ctype, void>::type
#else
#define SLU_CTYPE_OR_VOID(ctype) void
#endif

template<typename Ftype>
struct diagFactBufs_t {
    Ftype* BlockLFactor;
    Ftype* BlockUFactor;
    // Add other members as needed
};
// struct complex; 
template <typename T>
inline MPI_Datatype get_mpi_type()
{
    throw std::runtime_error("Unsupported type");
}

template <>
inline MPI_Datatype get_mpi_type<int>()
{
    return MPI_INT;
}

template <>
inline MPI_Datatype get_mpi_type<float>()
{
    return MPI_FLOAT;
}

template <>
inline MPI_Datatype get_mpi_type<double>()
{
    return MPI_DOUBLE;
}

#ifdef SLU_HAVE_SCOMPLEX
template <>
inline MPI_Datatype get_mpi_type<complex>()
{
    return MPI_C_FLOAT_COMPLEX;
}
#endif

template <>
inline MPI_Datatype get_mpi_type<doublecomplex>()
{
    return MPI_C_DOUBLE_COMPLEX;
}

// AnormType<double> 

template <typename Ftype>
using AnormType = typename std::conditional<
    std::is_same<Ftype, float>::value,
    float,
    typename std::conditional<
        std::is_same<Ftype, double>::value || std::is_same<Ftype, doublecomplex>::value,
        double,
        float  // Default to float
    >::type 
>::type;

template <typename Ftype>
using threshPivValType = typename std::conditional<
    std::is_same<Ftype, float>::value,
    float,
    typename std::conditional<
        std::is_same<Ftype, double>::value || std::is_same<Ftype, doublecomplex>::value,
        double,
        float  // Default to float
    >::type 
>::type;

// template <typename Ftype>
// using trf3dpartitionType 
template <typename Ftype>
using trf3dpartitionType = typename std::conditional<
    std::is_same<Ftype, double>::value,
    dtrf3Dpartition_t,
    typename std::conditional<
        std::is_same<Ftype, float>::value,
        strf3Dpartition_t,
        typename std::conditional<
            std::is_same<Ftype, doublecomplex>::value,
            ztrf3Dpartition_t,
            SLU_CTYPE_OR_VOID(ctrf3Dpartition_t)
        >::type
    >::type
>::type;

template <typename Ftype>
using LUStruct_type = typename std::conditional<
    std::is_same<Ftype, double>::value,
    dLUstruct_t,
    typename std::conditional<
        std::is_same<Ftype, float>::value,
        sLUstruct_t,
        typename std::conditional<
            std::is_same<Ftype, doublecomplex>::value,
            zLUstruct_t,
            SLU_CTYPE_OR_VOID(cLUstruct_t)
        >::type
    >::type
>::type;

template <typename Ftype>
using LocalLU_type = typename std::conditional<
    std::is_same<Ftype, double>::value,
    dLocalLU_t,
    typename std::conditional<
        std::is_same<Ftype, float>::value,
        sLocalLU_t,
        typename std::conditional<
            std::is_same<Ftype, doublecomplex>::value,
            zLocalLU_t,
            SLU_CTYPE_OR_VOID(cLocalLU_t)
        >::type
    >::type
>::type;

template <typename Ftype>
using LUValSubBuf_type = typename std::conditional<
    std::is_same<Ftype, double>::value,
    dLUValSubBuf_t,
    typename std::conditional<
        std::is_same<Ftype, float>::value,
        sLUValSubBuf_t,
        typename std::conditional<
            std::is_same<Ftype, doublecomplex>::value,
            zLUValSubBuf_t,
            SLU_CTYPE_OR_VOID(cLUValSubBuf_t)
        >::type
    >::type
>::type;

template <typename Ftype>
using diagFactBufs_type = typename std::conditional<
    std::is_same<Ftype, double>::value,
    ddiagFactBufs_t,
    typename std::conditional<
        std::is_same<Ftype, float>::value,
        sdiagFactBufs_t,
        typename std::conditional<
            std::is_same<Ftype, doublecomplex>::value,
            zdiagFactBufs_t,
            SLU_CTYPE_OR_VOID(cdiagFactBufs_t)
        >::type
    >::type
>::type;

// Define one<T> for different types double(1.0), float(1.0f), doublecomplex(1.0, 0.0), complex(1.0f, 0.0f)
// Generic template for one
template<typename T>
__host__ __device__
inline T one();

// Specialization for double
template<>
__host__ __device__
inline double one<double>() {
    return 1.0;
}

// Specialization for float
template<>
__host__ __device__
inline float one<float>() {
    return 1.0f;
}

// Specialization for std::complex<double>
template<>
__host__ __device__
inline doublecomplex one<doublecomplex>() {
    doublecomplex z = {1.0, 0.0};
    return z;
}


template<typename T>
__host__ __device__
inline T zeroT();

// Specialization for double
template<>
__host__ __device__
inline double zeroT<double>() {
    return 0.0;
}

// Specialization for float
template<>
__host__ __device__
inline float zeroT<float>() {
    return 0.0f;
}

// Specialization for std::complex<double>
template<>
__host__ __device__
inline doublecomplex zeroT<doublecomplex>() {
    doublecomplex z = {0.0, 0.0};
    return z;
}

template <typename T>
__device__
inline T atomicAddT(T* address, T val);

// Specialization for double
template<>
__device__
inline double atomicAddT<double>(double* address, double val) {
    return atomicAdd(address, val);
}

// Specialization for float
template<>
__device__
inline float atomicAddT<float>(float* address, float val) {
    return atomicAdd(address, val);
}

// Specialization for std::complex<double>
template<>
__device__
inline doublecomplex atomicAddT<doublecomplex>(doublecomplex* address, doublecomplex val) {
    // doublecomplex out = *address;

    atomicAdd (&address->r, val.r);
    atomicAdd (&address->i, val.i);
    return *address;
}


// External Operator Overload for '-'
__host__ __device__
inline doublecomplex operator-(const doublecomplex& a, const doublecomplex& b) {
    return {a.r - b.r, a.i - b.i};
}

// External Operator Overload for '+'
__host__ __device__
inline doublecomplex operator+(const doublecomplex& a, const doublecomplex& b) {
    return {a.r + b.r, a.i + b.i};
}

// External Operator Overload for '=='
__host__ __device__
inline bool operator==(const doublecomplex& a, const doublecomplex& b) {
    return (a.r == b.r) && (a.i == b.i);
}

// External Operator Overload for '/'
__host__ __device__
inline doublecomplex operator/(const doublecomplex& a, const doublecomplex& b) {
    double denom = b.r * b.r + b.i * b.i;
    return {(a.r * b.r + a.i * b.i) / denom, (a.i * b.r - a.r * b.i) / denom};
}

// External Operator Overload for binary '*'
__host__ __device__
inline doublecomplex operator*(const doublecomplex& a, const doublecomplex& b) {
    return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}

__host__ __device__
inline doublecomplex operator-(const doublecomplex& a) {
    return {-a.r, -a.i};
}

// Note: The assignment operator '=' cannot be overloaded as an external operator.
// It must be a member function.

// External Operator Overload for '*='
__host__ __device__
inline doublecomplex& operator*=(doublecomplex& a, const doublecomplex& b) {
    double tr = a.r * b.r - a.i * b.i;
    double ti = a.r * b.i + a.i * b.r;
    a.r = tr;
    a.i = ti;
    return a;
}

// External Operator Overload for '-='
__host__ __device__
inline doublecomplex& operator-=(doublecomplex& a, const doublecomplex& b) {
    a.r -= b.r;
    a.i -= b.i;
    return a;
}

// External Operator Overload for '+='
__host__ __device__
inline doublecomplex& operator+=(doublecomplex& a, const doublecomplex& b) {
    a.r += b.r;
    a.i += b.i;
    return a;
}


// Template for general case (not yet defined)
// template<typename T>
// double sqnorm(T value);

// // Specialization for float
// template<>
inline double sqnorm(float value) {
    return (double) value * (double) value;
}

// Specialization for double
// template<>
inline double sqnorm(double value) {
    return value * value;
}

// Specialization for doublecomplex
// template<>
inline double sqnorm(doublecomplex value) {
    return value.r * value.r + value.i * value.i;
}


// template <typename Ftype>
// void setDiagToThreshold(Ftype* diagptr, threshPivValType<Ftype> thresh);


// template <>
inline void setDiagToThreshold(double* diagptr, double thresh) {
    if (*diagptr < 0)
        *diagptr = -thresh;
    else
        *diagptr = thresh; 
}

// template <>
inline void setDiagToThreshold(float* diagptr, float thresh) {
    if (*diagptr < 0)
        *diagptr = -thresh;
    else
        *diagptr = thresh; 
    // *diagptr = thresh;
}


inline void setDiagToThreshold(doublecomplex* diagptr, double thresh) {
    doublecomplex z = {thresh, 0.0};
    if (diagptr->r < 0)
        *diagptr = -z;
    else
        *diagptr = z; 
    
    *diagptr = z;
}


// ============================================================
// Single complex ('complex'): counterparts of the doublecomplex
// specializations, operators and overloads above.
// ============================================================
#ifdef SLU_HAVE_SCOMPLEX

template<>
__host__ __device__
inline complex one<complex>() {
    complex z = {1.0f, 0.0f};
    return z;
}

template<>
__host__ __device__
inline complex zeroT<complex>() {
    complex z = {0.0f, 0.0f};
    return z;
}

template<>
__device__
inline complex atomicAddT<complex>(complex* address, complex val) {
    atomicAdd (&address->r, val.r);
    atomicAdd (&address->i, val.i);
    return *address;
}

__host__ __device__
inline complex operator-(const complex& a, const complex& b) {
    return {a.r - b.r, a.i - b.i};
}

__host__ __device__
inline complex operator+(const complex& a, const complex& b) {
    return {a.r + b.r, a.i + b.i};
}

__host__ __device__
inline bool operator==(const complex& a, const complex& b) {
    return (a.r == b.r) && (a.i == b.i);
}

__host__ __device__
inline complex operator/(const complex& a, const complex& b) {
    float denom = b.r * b.r + b.i * b.i;
    return {(a.r * b.r + a.i * b.i) / denom, (a.i * b.r - a.r * b.i) / denom};
}

__host__ __device__
inline complex operator*(const complex& a, const complex& b) {
    return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}

__host__ __device__
inline complex operator-(const complex& a) {
    return {-a.r, -a.i};
}

__host__ __device__
inline complex& operator*=(complex& a, const complex& b) {
    float tr = a.r * b.r - a.i * b.i;
    float ti = a.r * b.i + a.i * b.r;
    a.r = tr;
    a.i = ti;
    return a;
}

__host__ __device__
inline complex& operator-=(complex& a, const complex& b) {
    a.r -= b.r;
    a.i -= b.i;
    return a;
}

__host__ __device__
inline complex& operator+=(complex& a, const complex& b) {
    a.r += b.r;
    a.i += b.i;
    return a;
}

inline double sqnorm(complex value) {
    return (double) value.r * (double) value.r + (double) value.i * (double) value.i;
}

/* As for doublecomplex, the replaced pivot is {thresh, 0}. */
inline void setDiagToThreshold(complex* diagptr, float thresh) {
    complex z = {thresh, 0.0f};
    *diagptr = z;
}

#endif /* SLU_HAVE_SCOMPLEX */
