/* gpu_narray_core_internal.h -- what the core's sources share. Not for
 * bindings: they include gpu_narray_core.h.
 *
 *   gpu_narray_core.c        creating arrays, their elements on the host,
 *                            arithmetic, copies, sums
 *   gpu_narray_complex.c     complex arithmetic, conj and abs
 *   gpu_narray_fft.c         the transforms, real, imag, magnitude, fftfreq
 *   gpu_narray_reduce.c      reductions along an axis, argmax, argmin,
 *                            unravel_index
 *   gpu_narray_npy_core.c    .npy save/load wrappers around npy.c
 *   gpu_narray_pipelines.c   the built-in pipelines and the element-wise ones
 */
#ifndef GPU_NARRAY_CORE_INTERNAL_H
#define GPU_NARRAY_CORE_INTERNAL_H

#include "gpu_narray_core.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Built-in pipelines (gpu_narray_pipelines.c) ----
 *
 * The four element-wise entries are one shader (shader/elementwise.comp)
 * built once per output dtype. They come first and in the order of
 * gpu_core_dtype, so the one that writes `dtype` is PIPE_ELEMENTWISE_F32 +
 * dtype. Each binds three buffers (a, b, c) and does c = a (op) b,
 * a (op) scalar, or a copy (cast, reshape, slicing). PIPE_COMPLEX follows
 * them (shader/complex.comp): the complex arithmetic that the float32
 * buffers of complex arrays do not give as they are, and conj and abs, with
 * the same three buffers, specialization constants and push constants.
 * PIPE_REDUCE (shader/reduce.comp) is made the same way, with two buffers
 * (the input and the output) and push constants of its own (ReducePush).
 *
 * These six are not pipelines themselves but the modules that the
 * element-wise pipelines are made from, one per ElementwiseVariant in use
 * (na_dispatch_elementwise). na_pipelines_init does not create them, and
 * na_dispatch does not take them.
 *
 * Two buffers (a, b): reduction, the FFT's copy into bit-reversed order, its
 * in-place butterfly passes, one or two in a dispatch (the work buffer and
 * the twiddle table), and complex -> magnitude.
 */
typedef enum {
  PIPE_ELEMENTWISE_F32 = 0,                    /* 3: writes float32 */
  PIPE_ELEMENTWISE_U8,                         /* 3: writes packed uint8  */
  PIPE_ELEMENTWISE_U16,                        /* 3: writes packed uint16 */
  PIPE_ELEMENTWISE_I32,                        /* 3: writes int32 */
  PIPE_COMPLEX,                                /* 3: complex arithmetic, conj, abs */
  PIPE_REDUCE,                                 /* 2: sum, mean, max, min, argmax, argmin along an axis */
  PIPE_COMPARE,                                /* 3: element-wise comparisons -> packed uint8 */
  PIPE_WHERE,                                  /* 4: ternary selection cond ? a : b */
  PIPE_SUM,                                    /* 2: float partial sums   */
  PIPE_SUM_INT,                                /* 2: 64-bit integer partial sums */
  PIPE_FFT_BITREV,                             /* 2: real or complex -> bit-reversed complex */
  PIPE_CMAG,                                   /* 2: complex -> magnitude / power */
  PIPE_FFT_STAGE,                              /* 2: in-place butterfly pass, and its twiddle table */
  PIPE_FFT_STAGE4,                             /* 2: two butterfly passes in one */
  PIPE_FFT_AXIS_BITREV,                        /* 2: arbitrary-axis bit-reversed copy */
  PIPE_FFT_AXIS_STAGE,                         /* 2: arbitrary-axis butterfly pass, and twiddle table */
  PIPE_FFTSHIFT,                               /* 2: circular shift along selected axes */
  PIPE_MATMUL,                                 /* 3: shared-memory tiled float32 matmul */
  PIPE_RNG,                                    /* 1: counter-based Philox-4x32-10 RNG */
  PIPE_SCAN,                                   /* 3: hierarchical inclusive prefix scan */
  PIPE_SORT,                                   /* 4: stable hybrid bitonic sort / argsort / median */
  PIPE_HISTOGRAM,                              /* 3: privatized GPU histogram */
  PIPE_COUNT
} PipeId;

/* The modules come first: PIPE_ELEMENTWISE_F32 to PIPE_WHERE. */
enum { PIPE_MODULE_COUNT = PIPE_WHERE + 1 };

/* What one element-wise pipeline does. Each field but `out` is a
 * specialization constant of elementwise.comp and complex.comp, with its
 * index here as its constant_id; `out` chooses the module: the element-wise
 * build that writes that dtype, ELEMENTWISE_OUT_COMPLEX for complex.comp,
 * ELEMENTWISE_OUT_REDUCE for reduce.comp, ELEMENTWISE_OUT_COMPARE for
 * compare.comp, or ELEMENTWISE_OUT_WHERE for where.comp. The shaders test
 * none of this while they run: see the comment at the top of elementwise.comp. */
enum {
  ELEMENTWISE_OP_COPY = 4,    /* after GPU_NA_ADD .. GPU_NA_DIV */
  ELEMENTWISE_OP_ABS  = 5,    /* real abs in elementwise.comp */
  ELEMENTWISE_OP_SIN  = 6,    /* elementwise.comp (OUT_F32) */
  ELEMENTWISE_OP_COS  = 7,
  ELEMENTWISE_OP_SQRT = 8,
  ELEMENTWISE_OP_EXP  = 9,
  ELEMENTWISE_OP_LOG  = 10
};
enum {
  ELEMENTWISE_OP_CONJ = 5,
  ELEMENTWISE_OP_COMPLEX_ABS = 6,
  ELEMENTWISE_OP_ANGLE = 7
};   /* complex.comp only */
enum { ELEMENTWISE_B_NONE = 0, ELEMENTWISE_B_SCALAR, ELEMENTWISE_B_ARRAY, ELEMENTWISE_B_LSCALAR };
enum { ELEMENTWISE_SPEC_COUNT = 6 };
/* The module of complex.comp, as `out`; and in complex.comp, the value of
 * adtype or bdtype that stands for a complex operand. */
enum { ELEMENTWISE_OUT_COMPLEX = PIPE_COMPLEX - PIPE_ELEMENTWISE_F32, ELEMENTWISE_DTYPE_COMPLEX = 4 };
/* The module of reduce.comp, compare.comp, and where.comp, as `out`. */
enum {
  ELEMENTWISE_OUT_REDUCE  = PIPE_REDUCE  - PIPE_ELEMENTWISE_F32,
  ELEMENTWISE_OUT_COMPARE = PIPE_COMPARE - PIPE_ELEMENTWISE_F32,
  ELEMENTWISE_OUT_WHERE   = PIPE_WHERE   - PIPE_ELEMENTWISE_F32
};
enum { WHERE_SCALAR = 4 };
typedef struct {
  uint32_t spec[ELEMENTWISE_SPEC_COUNT];   /* op, adtype, bdtype, bkind, rank, pow2 */
  uint32_t out;
} ElementwiseVariant;

/* The push-constant block of elementwise.comp, complex.comp, and compare.comp. */
typedef struct {
  uint32_t n, scalar, aoff, pad;
  uint32_t oshape[4], astr[4], bstr[4];
} ElementwisePush;

/* The push-constant block of where.comp (80 bytes). */
typedef struct {
  uint32_t n, ascalar, bscalar, pad;
  uint32_t oshape[4], cstr[4], astr[4], bstr[4];
} WherePush;

/* The push-constant block of reduce.comp (its comment says what a pass
 * does): M outputs, `len` elements along the axis, one every `inner`, up to
 * `chunk` of them for each of `total` invocations, and for mean the bits of
 * the float 1 / (the axis's length). */
typedef struct {
  uint32_t m, len, inner, chunk, total, rcp, pad0, pad1;
} ReducePush;

/* Start the device if needed, then create the built-in pipelines unless
 * they exist. A shader that the driver rejects is no failure here;
 * na_ensure_pipeline reports it. 0 or -1. */
long na_pipelines_init(void);

/* Give every pipeline back, and forget the failures. */
void na_pipelines_release(void);

/* 0 when the pipeline can be used. -1 when the device cannot start, or the
 * driver rejected the shader: the message says so, with the class of the
 * failure that the runtime gave. */
long na_ensure_pipeline(PipeId pipe);

/* Record one dispatch of a built-in pipeline. `label` names the operation
 * for GPU.profile and messages ("sum", "fft2", ...); NULL means the
 * pipeline's name. 0 or -1. */
long na_dispatch(PipeId pipe, const char *label, gpu_core_buffer **bufs, uint32_t count,
                 const void *push, uint32_t push_size,
                 uint32_t group_x, uint32_t group_y, uint32_t group_z);

/* Record one element-wise dispatch of the buffers its module binds (three,
 * or two for reduce.comp). The pipeline of `variant` is created the first
 * time it is asked for, and kept until na_pipelines_release. 0 or -1. */
long na_dispatch_elementwise(const ElementwiseVariant *variant, const char *label,
                             gpu_core_buffer **bufs, const void *push, uint32_t push_size,
                             uint32_t group_x);

/* ---- Arrays (gpu_narray_core.c) ---- */

/* An element count past what an array can hold. */
#define NA_TOO_MANY ((uint64_t)UINT32_MAX + 1)

/* "[480, 640]", for messages. Room for GPU_CORE_MAX_DIMS extents. */
enum { NA_SHAPE_TEXT = 64 };
const char *na_shape_text(char out[NA_SHAPE_TEXT], uint32_t ndim, const uint32_t *shape);

/* The buffer's shape into `shape`; returns its number of dimensions. */
uint32_t na_shape(const gpu_core_buffer *buf, uint32_t shape[GPU_CORE_MAX_DIMS]);

/* The element count into *n, or -1 for more than 2**32 - 1 (and *n is 0). */
long na_len(const gpu_core_buffer *buf, uint32_t *n);

/* A new array with undefined contents. Makes the built-in pipelines first,
 * as every operation has always done. */
gpu_core_buffer *na_create(long dtype, uint32_t ndim, const uint32_t *shape);

/* A copy of `a` as `dtype` in a new array of the shape given, converted on
 * the GPU. With `astr` NULL the elements are taken in order; otherwise
 * output element (i0, i1, ...) is a's element aoff + i0 * astr[0] + ... */
gpu_core_buffer *na_copy(gpu_core_buffer *a, long dtype, uint32_t ndim, const uint32_t *shape,
                         uint32_t aoff, const uint32_t *astr, const char *label);

/* The steps of an operand of shape `shape` broadcast to an output of `ndim`
 * dimensions: its row-major stride where it has the dimension, and 0 where
 * it is missing or has extent 1. */
void na_broadcast_strides(uint32_t ndim, uint32_t opnd_ndim, const uint32_t *shape,
                          uint32_t str[GPU_CORE_MAX_DIMS]);

/* The indexed part of the push constants, for an output of shape `shape` and
 * operands with the steps given (`bstr` NULL for none); the rank the shader
 * indexes with, 1 to 4, with dimensions dropped and merged where it can. */
uint32_t na_push_index(ElementwisePush *push, uint32_t ndim, const uint32_t *shape,
                       const uint32_t *astr, const uint32_t *bstr);

/* "shapes [2, 3] and [4] do not broadcast (add)": GPU_CORE_SHAPE for two
 * shapes as the caller sees them. Returns -1. */
long na_fail_broadcast(uint32_t an, const uint32_t *as, uint32_t bn, const uint32_t *bs,
                       const char *label);

/* GPU_CORE_SHAPE, -1, for a real operand of `ndim` dimensions next to a
 * complex array, which has at most GPU_CORE_MAX_DIMS - 1; else 0. */
long na_check_complex_partner(uint32_t ndim);

/* ---- Complex arithmetic (gpu_narray_complex.c) ----
 *
 * The operations of gpu_na_binop, _binop_int and _binop_float that the
 * float32 buffers of complex arrays do not give as they are: a (op) b where
 * one operand or both are complex, as NumPy computes it for complex64. The
 * caller has checked `op` and the dtypes. `scalar` holds the bits of a
 * float32. A new complex array, or NULL. */
gpu_core_buffer *na_complex_binop(long op, gpu_core_buffer *a, gpu_core_buffer *b, const char *label);
gpu_core_buffer *na_complex_scalar(long op, gpu_core_buffer *a, uint32_t scalar, const char *label);
gpu_core_buffer *na_complex_lscalar(long op, uint32_t scalar, gpu_core_buffer *a, const char *label);

/* Real element-wise abs (gpu_narray_core.c), called by gpu_na_abs for non-complex arrays. */
gpu_core_buffer *na_real_abs(gpu_core_buffer *a);

/* ---- Spectra (gpu_narray_fft.c) ---- */

/* Give back the table of FFT factors. */
void na_fft_release(void);

#endif
