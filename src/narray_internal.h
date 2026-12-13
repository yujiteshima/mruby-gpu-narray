/* narray_internal.h -- what the mruby binding's sources share.
 *
 * mruby-gpu-narray is a core in plain C (src/core/, gpu_narray_core.h),
 * which works on the runtime's core (gpu_core.h) and returns its errors as
 * values, and this binding for mruby, which reads Ruby arguments, chooses
 * the classes of results and raises the core's errors with
 * gpu_mrb_raise_last(). The runtime's C API (gpu_runtime.h) gives it the
 * objects: a GPU::NArray is a runtime buffer, which is the core's buffer.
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

#include "gpu_narray_core.h"

/* ---- gpu_narray_npy.c ---- */

/* Define GPU::NArray#save_npy, GPU::NArray.load_npy and GPU::NpyError. */
void narray_npy_init(mrb_state *mrb, struct RClass *gpu, struct RClass *narray);

#endif
