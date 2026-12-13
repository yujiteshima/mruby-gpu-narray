/* narray_internal.h -- declarations shared by mruby-gpu-narray's sources.
 *
 * The Vulkan core (device and queue, buffers and memory, pipelines, and the
 * deferred batch) is mruby-gpu-runtime, and this gem reaches it through its
 * C API, gpu_runtime.h. What is declared here is narray's own: the table of
 * built-in pipelines and the shaders behind them.
 *
 * This header is not for other gems. A gem that works on GPU::NArray includes
 * gpu_runtime.h itself and reads an array with gpu_rt_buffer_get().
 */
#ifndef GPU_NARRAY_INTERNAL_H
#define GPU_NARRAY_INTERNAL_H

#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/string.h>
#include <mruby/variable.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* ---- Built-in pipelines ----
 *
 * The four element-wise entries are one shader (shader/elementwise.comp)
 * built once per output dtype. They come first and in the order of
 * gpu_rt_dtype, so the one that writes `dtype` is PIPE_ELEMENTWISE_F32 +
 * dtype. Each binds three buffers (a, b, c) and does c = a (op) b,
 * a (op) scalar, or a copy (cast, reshape, slicing).
 *
 * These four are not pipelines themselves but the modules that the
 * element-wise pipelines are made from, one per ElementwiseVariant in use
 * (dispatch_elementwise). narray_init does not create them, and
 * dispatch_compute does not take them.
 *
 * Two buffers (a, b): reduction, the FFT's copy into bit-reversed order, its
 *                     in-place butterfly passes, one or two in a dispatch
 *                     (the work buffer and the twiddle table), and
 *                     complex -> magnitude.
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

/* Whether a pipeline can be used. The SPIR-V is built into the binary, so it
 * is always there; what can still fail is the driver accepting it. */
typedef enum {
  PIPE_READY = 0,     /* created and usable                         */
  PIPE_CREATE_FAILED  /* the driver rejected it; see error[]         */
} PipeState;

/* The built-in pipelines, created together from the SPIR-V built into the
 * binary (src/shader/<name>_spv.h) the first time an operation needs the
 * GPU. */
typedef struct {
  gpu_rt_pipeline *pipelines[PIPE_COUNT];
  PipeState        state[PIPE_COUNT];
  gpu_rt_error     error[PIPE_COUNT];   /* filled when state is PIPE_CREATE_FAILED */
  int              loaded;
} NArrayPipelines;

/* What one element-wise pipeline does. Each field but `out` is a
 * specialization constant of elementwise.comp, with its index here as its
 * constant_id; `out` chooses the module. The shader tests none of this while
 * it runs: see the comment at its top. */
enum { ELEMENTWISE_B_NONE = 0, ELEMENTWISE_B_SCALAR, ELEMENTWISE_B_ARRAY };
enum { ELEMENTWISE_SPEC_COUNT = 6 };
typedef struct {
  uint32_t spec[ELEMENTWISE_SPEC_COUNT];   /* op, adtype, bdtype, bkind, rank, pow2 */
  gpu_rt_dtype out;
} ElementwiseVariant;

extern NArrayPipelines g_pipes;

/* ---- gpu_pipelines.c ---- */

/* Start the runtime's context if needed, then create the built-in pipelines
 * unless they already exist. A shader that the driver rejects does not raise
 * here; ensure_pipeline reports it when used. */
void narray_init(mrb_state *mrb);

/* Give the built-in pipelines back to the runtime. Called from the gem's
 * final, before the runtime's final tears the device down. */
void narray_destroy_pipelines(mrb_state *mrb);

const char *gpu_pipe_name(PipeId pipe_id);

/* Record one dispatch of a built-in pipeline into the runtime's batch.
 * `label` names the operation for GPU.profile and error messages ("add",
 * "cast", "slice", ...); NULL means the pipeline's name. */
void dispatch_compute(mrb_state *mrb, PipeId pipe_id, const char *label,
                      gpu_rt_buffer **bufs, int num_buffers,
                      const void *push_data, uint32_t push_size,
                      uint32_t group_x, uint32_t group_y, uint32_t group_z);


/* Record one element-wise dispatch. The pipeline of `variant` is created the
 * first time it is asked for, and kept until the gem's final. Raises the
 * runtime's error class if the driver rejects it, at every use. */
void dispatch_elementwise(mrb_state *mrb, const ElementwiseVariant *variant, const char *label,
                          gpu_rt_buffer **bufs, const void *push_data, uint32_t push_size,
                          uint32_t group_x);

/* ---- gpu_narray_npy.c ---- */

/* Define GPU::NArray#save_npy, GPU::NArray.load_npy and GPU::NpyError. */
void narray_npy_init(mrb_state *mrb, struct RClass *gpu, struct RClass *narray);

#endif
