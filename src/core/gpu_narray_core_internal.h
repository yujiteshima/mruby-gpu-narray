/* gpu_narray_core_internal.h -- what the core's sources share. Not for
 * bindings: they include gpu_narray_core.h.
 *
 *   gpu_narray_core.c        creating arrays, their elements on the host,
 *                            arithmetic, copies, sums
 *   gpu_narray_fft.c         the transforms, real, magnitude, fftfreq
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
 * a (op) scalar, or a copy (cast, reshape, slicing).
 *
 * These four are not pipelines themselves but the modules that the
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
  PIPE_SUM,                                    /* 2: float partial sums   */
  PIPE_SUM_INT,                                /* 2: 64-bit integer partial sums */
  PIPE_FFT_BITREV,                             /* 2: real or complex -> bit-reversed complex */
  PIPE_CMAG,                                   /* 2: complex -> magnitude / power */
  PIPE_FFT_STAGE,                              /* 2: in-place butterfly pass, and its twiddle table */
  PIPE_FFT_STAGE4,                             /* 2: two butterfly passes in one */
  PIPE_COUNT
} PipeId;

/* What one element-wise pipeline does. Each field but `out` is a
 * specialization constant of elementwise.comp, with its index here as its
 * constant_id; `out` (a dtype) chooses the module. The shader tests none of
 * this while it runs: see the comment at its top. */
enum { ELEMENTWISE_OP_COPY = 4 };   /* after GPU_NA_ADD .. GPU_NA_DIV */
enum { ELEMENTWISE_B_NONE = 0, ELEMENTWISE_B_SCALAR, ELEMENTWISE_B_ARRAY };
enum { ELEMENTWISE_SPEC_COUNT = 6 };
typedef struct {
  uint32_t spec[ELEMENTWISE_SPEC_COUNT];   /* op, adtype, bdtype, bkind, rank, pow2 */
  uint32_t out;
} ElementwiseVariant;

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

/* Record one element-wise dispatch of three buffers. The pipeline of
 * `variant` is created the first time it is asked for, and kept until
 * na_pipelines_release. 0 or -1. */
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

/* ---- Spectra (gpu_narray_fft.c) ---- */

/* Give back the table of FFT factors. */
void na_fft_release(void);

#endif
