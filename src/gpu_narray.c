/* gpu_narray.c -- Numo-like N-dimensional array on top of the Vulkan core.
 *
 * Classes:
 *   GPU::NArray  -- abstract base (holds all shared methods)
 *   GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32
 *                -- one per dtype of the runtime, 1 to 4 dimensions
 *   GPU::SComplex -- complex float32, 1 to 3 dimensions: what #rfft and
 *                    #fft2 return. A float32 buffer with a last dimension
 *                    of 2 (re, im)
 *
 * The data always lives in a GPU buffer (a gpu_rt_buffer of mruby-gpu-runtime).
 * It is copied to the host only on #to_a / #head and friends. Arithmetic,
 * cast, reshape and slicing run as compute dispatches.
 *
 * GPU::NArray#save_npy and GPU::NArray.load_npy are in gpu_narray_npy.c.
 *
 * Buffers, pipelines, dispatch and the GPU module's device and batch functions
 * (GPU.info, GPU.sync, GPU.pending, GPU.sync_mode) come from
 * mruby-gpu-runtime, through its C API (gpu_runtime.h). This gem does not call
 * Vulkan itself.
 */
#include "narray_internal.h"
#include <mruby/numeric.h>
#include <mruby/range.h>
#include <math.h>

/* ---- lazy initialization ----
 * The first operation that needs the GPU starts it and creates the built-in
 * pipelines, from the SPIR-V built into the binary. */
static void ensure_initialized(mrb_state *mrb) {
  narray_init(mrb);
}

static void ensure_pipeline(mrb_state *mrb, PipeId pipe) {
  ensure_initialized(mrb);
  switch (g_pipes.state[pipe]) {
    case PIPE_READY:
      return;
    case PIPE_CREATE_FAILED:
      /* The SPIR-V is built into mruby, so there is no build step to point
       * the user at: the driver refused it. The runtime says which GPU::Error
       * it is: GPU::CompileError, unless the VkResult is about memory, the
       * device or a missing feature. */
      mrb_raisef(mrb, gpu_rt_error_class(mrb, g_pipes.error[pipe].kind),
        "the Vulkan driver rejected shader '%s': %s (VkResult %d). "
        "The shader is built into mruby, so this is a device or driver "
        "limitation, not a missing build step.",
        gpu_pipe_name(pipe), g_pipes.error[pipe].reason,
        (int)g_pipes.error[pipe].vk_result);
      break;
  }
}

/* =========================================================================
 * Dtypes, classes and shapes
 *
 * An array is a runtime buffer wrapped in the class of its dtype. Its dtype
 * and its shape are the buffer's (gpu_rt_buffer_dtype, gpu_rt_buffer_shape),
 * so nothing about an array is stored on the Ruby side, and a buffer that
 * another gem creates and wraps is a full array.
 * ========================================================================= */

static const char *const dtype_class_names[GPU_RT_DTYPE_COUNT] = {
  [GPU_RT_DTYPE_FLOAT32] = "SFloat",
  [GPU_RT_DTYPE_UINT8]   = "UInt8",
  [GPU_RT_DTYPE_UINT16]  = "UInt16",
  [GPU_RT_DTYPE_INT32]   = "Int32",
};

static struct RClass *gpu_class(mrb_state *mrb, const char *name) {
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), name);
}

static struct RClass *dtype_class(mrb_state *mrb, gpu_rt_dtype dtype) {
  return gpu_class(mrb, dtype_class_names[dtype]);
}

/* The dtype that a class creates: its own if it is one of the four dtype
 * classes, or that of the one it descends from. GPU::NArray and GPU::SComplex
 * create nothing. */
static gpu_rt_dtype class_dtype(mrb_state *mrb, struct RClass *klass) {
  for (int d = 0; d < GPU_RT_DTYPE_COUNT; d++) {
    struct RClass *dc = dtype_class(mrb, (gpu_rt_dtype)d);
    for (struct RClass *c = klass; c; c = c->super) {
      if (c == dc) return (gpu_rt_dtype)d;
    }
  }
  mrb_raisef(mrb, E_TYPE_ERROR,
    "%C has no dtype: use GPU::SFloat, GPU::UInt8, GPU::UInt16 or GPU::Int32", klass);
  return GPU_RT_DTYPE_FLOAT32; /* unreachable */
}

static mrb_bool is_scomplex(mrb_state *mrb, mrb_value obj) {
  return mrb_obj_is_kind_of(mrb, obj, gpu_class(mrb, "SComplex"));
}

static struct RClass *shape_error(mrb_state *mrb) {
  return gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE);
}

/* "[480, 640]", for messages. */
static mrb_value shape_str(mrb_state *mrb, uint32_t ndim, const uint32_t *shape) {
  mrb_value s = mrb_str_new_lit(mrb, "[");
  for (uint32_t d = 0; d < ndim; d++) {
    if (d > 0) mrb_str_cat_lit(mrb, s, ", ");
    mrb_str_concat(mrb, s, mrb_fixnum_value((mrb_int)shape[d]));
  }
  mrb_str_cat_lit(mrb, s, "]");
  return s;
}

static mrb_value buffer_shape_str(mrb_state *mrb, gpu_rt_buffer *buf) {
  uint32_t shape[GPU_RT_MAX_DIMS];
  gpu_rt_buffer_shape(mrb, buf, shape);
  return shape_str(mrb, gpu_rt_buffer_ndim(mrb, buf), shape);
}

/* Element count. Arrays are created through narray_create, which keeps the
 * count within uint32_t; a buffer from another gem is checked here. */
static uint32_t narray_len(mrb_state *mrb, gpu_rt_buffer *buf) {
  size_t n = gpu_rt_buffer_count(mrb, buf);
  if ((uint64_t)n > (uint64_t)UINT32_MAX) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "the array has more than 2**32 - 1 elements");
  }
  return (uint32_t)n;
}

/* The number of elements of a shape, leaving out dimension `skip` (-1 for
 * none): 0 if an extent is 0, whatever the others are and in whatever order,
 * as in the runtime; else the product, or TOO_MANY once it passes what an
 * array can hold. So the product never overflows. */
#define TOO_MANY ((uint64_t)UINT32_MAX + 1)
static uint64_t shape_count(uint32_t ndim, const uint32_t *shape, int skip) {
  uint64_t count = 1;
  for (uint32_t d = 0; d < ndim; d++) {
    if ((int)d != skip && shape[d] == 0) return 0;
  }
  for (uint32_t d = 0; d < ndim; d++) {
    if ((int)d == skip) continue;
    count *= shape[d];
    if (count > (uint64_t)UINT32_MAX) return TOO_MANY;
  }
  return count;
}

/* A new array of `klass`, with undefined contents. The buffer is wrapped
 * before this returns, so the GC owns it whatever raises next. */
static mrb_value narray_create(mrb_state *mrb, struct RClass *klass, gpu_rt_dtype dtype,
                               uint32_t ndim, const uint32_t *shape) {
  gpu_rt_buffer_desc desc = { .usage = GPU_RT_BUFFER_STORAGE, .dtype = dtype, .ndim = ndim };
  /* Element counts are uint32_t on the GPU side. An array with an extent of
   * 0 has no elements, however large its other extents are. */
  if (shape_count(ndim, shape, -1) == TOO_MANY) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "an array of shape %v exceeds the maximum of %i elements",
               shape_str(mrb, ndim, shape), (mrb_int)UINT32_MAX);
  }
  for (uint32_t d = 0; d < ndim; d++) desc.shape[d] = shape[d];
  ensure_initialized(mrb);
  gpu_rt_buffer *buf = gpu_rt_buffer_create(mrb, gpu_rt_context_get(mrb), &desc);
  return gpu_rt_buffer_wrap(mrb, klass, buf);
}

/* An Integer too large for mrb_int. With mruby-bigint (in the default
 * gembox) 2**64 is such an Integer, and mrb_integer_p() is false for it. The
 * rules for Integers hold for these too, so every place that takes a number
 * asks this as well. Without mruby-bigint there is no such object. */
static mrb_bool big_integer_p(mrb_state *mrb, mrb_value v) {
  return !mrb_integer_p(v) && !mrb_float_p(v) && mrb_obj_is_kind_of(mrb, v, mrb->integer_class);
}

/* A number as a double. A big Integer goes through its own to_f, since the
 * C API has no public way to read one. */
static double number_to_double(mrb_state *mrb, mrb_value v) {
  if (big_integer_p(mrb, v)) v = mrb_funcall_argv(mrb, v, mrb_intern_lit(mrb, "to_f"), 0, NULL);
  return (double)mrb_as_float(mrb, v);
}

/* The low 32 bits of a big Integer, as an Integer that mrb_int holds: what
 * wrapping around keeps. Taken 16 bits at a time with Ruby's % and /, which
 * round toward negative infinity, so a negative value gives its two's
 * complement, and so that 32-bit mrb_int builds work too. */
static mrb_value big_integer_low_bits(mrb_state *mrb, mrb_value v) {
  mrb_value k = mrb_fixnum_value(65536);
  mrb_value lo = mrb_funcall_argv(mrb, v, mrb_intern_lit(mrb, "%"), 1, &k);
  mrb_value hi = mrb_funcall_argv(mrb, v, mrb_intern_lit(mrb, "/"), 1, &k);
  hi = mrb_funcall_argv(mrb, hi, mrb_intern_lit(mrb, "%"), 1, &k);
  uint32_t bits = ((uint32_t)mrb_integer(hi) << 16) | (uint32_t)mrb_integer(lo);
  return mrb_int_value(mrb, (mrb_int)(int32_t)bits);
}

/* The value that a number has as an element of `dtype`, in a form that
 * elem_set can store without raising. Only a big Integer changes: it becomes
 * its low 32 bits in an integer array (an Integer wraps around), and a Float
 * in a float32 array. */
static mrb_value element_value(mrb_state *mrb, gpu_rt_dtype dtype, mrb_value v) {
  if (!big_integer_p(mrb, v)) return v;
  if (dtype == GPU_RT_DTYPE_FLOAT32) return mrb_float_value(mrb, (mrb_float)number_to_double(mrb, v));
  return big_integer_low_bits(mrb, v);
}

/* Read a shape from method arguments: Integers, or one Array of Integers.
 * `infer`, if not NULL, receives the index of the one extent given as nil or
 * -1 (reshape), or -1 when there is none. */
static uint32_t shape_from_args(mrb_state *mrb, const mrb_value *argv, mrb_int argc,
                                uint32_t shape[GPU_RT_MAX_DIMS], int *infer) {
  if (argc == 1 && mrb_array_p(argv[0])) {
    argc = RARRAY_LEN(argv[0]);
    argv = RARRAY_PTR(argv[0]);
  }
  if (argc < 1 || argc > GPU_RT_MAX_DIMS) {
    mrb_raisef(mrb, shape_error(mrb), "a shape has 1 to %d dimensions, got %i",
               GPU_RT_MAX_DIMS, argc);
  }
  if (infer) *infer = -1;
  for (mrb_int d = 0; d < argc; d++) {
    if (infer && (mrb_nil_p(argv[d]) || (mrb_integer_p(argv[d]) && mrb_integer(argv[d]) == -1))) {
      if (*infer >= 0) mrb_raise(mrb, shape_error(mrb), "only one extent of a shape can be inferred");
      *infer = (int)d;
      shape[d] = 0;
      continue;
    }
    if (big_integer_p(mrb, argv[d])) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "array size %v is outside 0 .. %i", argv[d], (mrb_int)UINT32_MAX);
    }
    if (!mrb_integer_p(argv[d])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "an extent must be an Integer, got %C", mrb_obj_class(mrb, argv[d]));
    }
    mrb_int e = mrb_integer(argv[d]);
    if (e < 0) mrb_raise(mrb, E_ARGUMENT_ERROR, "negative array size");
    if ((uint64_t)e > (uint64_t)UINT32_MAX) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "array size %i exceeds the maximum of %i",
                 e, (mrb_int)UINT32_MAX);
    }
    shape[d] = (uint32_t)e;
  }
  return (uint32_t)argc;
}

/* =========================================================================
 * Host values <-> elements
 *
 * Into an integer array, an Integer wraps around (the low bits are kept),
 * and a Float is truncated toward zero and saturated to the dtype's range,
 * with NaN as 0: the same rule as the cast shader.
 * ========================================================================= */

static void check_number(mrb_state *mrb, mrb_value v) {
  if (!mrb_integer_p(v) && !mrb_float_p(v) && !big_integer_p(mrb, v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "an element must be an Integer or a Float, got %C",
               mrb_obj_class(mrb, v));
  }
}

static int64_t double_to_int(double f, double lo, double hi) {
  if (f != f) return 0;
  if (f <= lo) return (int64_t)lo;
  if (f >= hi) return (int64_t)hi;
  return (int64_t)f;
}

/* Does not raise: `v` has passed check_number and element_value. */
static void elem_set(gpu_rt_dtype dtype, void *m, uint32_t i, mrb_value v) {
  mrb_bool is_int = mrb_integer_p(v);
  int64_t iv = is_int ? (int64_t)mrb_integer(v) : 0;
  double  fv = is_int ? (double)iv : (double)mrb_float(v);
  switch (dtype) {
    case GPU_RT_DTYPE_UINT8:
      ((uint8_t *)m)[i] = (uint8_t)(uint64_t)(is_int ? iv : double_to_int(fv, 0.0, 255.0));
      break;
    case GPU_RT_DTYPE_UINT16:
      ((uint16_t *)m)[i] = (uint16_t)(uint64_t)(is_int ? iv : double_to_int(fv, 0.0, 65535.0));
      break;
    case GPU_RT_DTYPE_INT32:
      ((uint32_t *)m)[i] = (uint32_t)(uint64_t)(is_int ? iv : double_to_int(fv, -2147483648.0, 2147483647.0));
      break;
    default:
      ((float *)m)[i] = (float)fv;
      break;
  }
}

static mrb_value elem_get(mrb_state *mrb, gpu_rt_dtype dtype, const void *m, uint32_t i) {
  switch (dtype) {
    case GPU_RT_DTYPE_UINT8:  return mrb_fixnum_value(((const uint8_t *)m)[i]);
    case GPU_RT_DTYPE_UINT16: return mrb_fixnum_value(((const uint16_t *)m)[i]);
    case GPU_RT_DTYPE_INT32:  return mrb_int_value(mrb, (mrb_int)((const int32_t *)m)[i]);
    default:                  return mrb_float_value(mrb, (mrb_float)((const float *)m)[i]);
  }
}

/* =========================================================================
 * Class methods: new / cast
 * ========================================================================= */

/* GPU::SFloat.new(480, 640) or .new([480, 640]) -> uninitialized array of
 * that shape (like Numo::SFloat.new). */
static mrb_value narray_s_new(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  gpu_rt_dtype dtype = class_dtype(mrb, mrb_class_ptr(self));
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t ndim = shape_from_args(mrb, argv, argc, shape, NULL);
  return narray_create(mrb, mrb_class_ptr(self), dtype, ndim, shape);
}

/* Walk a nested Array whose shape is `shape`. Checks that every level has
 * the extent of its dimension and that the leaves are numbers, and sets
 * *big if one of them is a big Integer; with `m` not NULL it stores them
 * instead, in row-major order from *pos, and then nothing can raise. */
static void nested_walk(mrb_state *mrb, mrb_value ary, uint32_t dim, uint32_t ndim,
                        const uint32_t *shape, gpu_rt_dtype dtype, void *m, uint32_t *pos,
                        mrb_bool *big) {
  if (!m && (!mrb_array_p(ary) || (uint64_t)RARRAY_LEN(ary) != shape[dim])) {
    mrb_raisef(mrb, shape_error(mrb),
      "the nested Array is not rectangular: expected shape %v", shape_str(mrb, ndim, shape));
  }
  for (uint32_t i = 0; i < shape[dim]; i++) {
    mrb_value e = RARRAY_PTR(ary)[i];
    if (dim + 1 < ndim) {
      nested_walk(mrb, e, dim + 1, ndim, shape, dtype, m, pos, big);
    } else if (m) {
      elem_set(dtype, m, (*pos)++, e);
    } else if (mrb_array_p(e)) {
      mrb_raisef(mrb, shape_error(mrb),
        "the nested Array is not rectangular, or has more than %d dimensions", GPU_RT_MAX_DIMS);
    } else {
      check_number(mrb, e);
      if (big_integer_p(mrb, e)) *big = TRUE;
    }
  }
}

/* A copy of a nested Array that nested_walk has checked, with every leaf as
 * element_value gives it. Only made when a leaf is a big Integer. */
static mrb_value nested_element_values(mrb_state *mrb, mrb_value ary, uint32_t dim, uint32_t ndim,
                                       gpu_rt_dtype dtype) {
  mrb_int len = RARRAY_LEN(ary);
  mrb_value copy = mrb_ary_new_capa(mrb, len);
  int ai = mrb_gc_arena_save(mrb);
  for (mrb_int i = 0; i < len; i++) {
    mrb_value e = RARRAY_PTR(ary)[i];
    mrb_ary_push(mrb, copy, dim + 1 < ndim ? nested_element_values(mrb, e, dim + 1, ndim, dtype)
                                           : element_value(mrb, dtype, e));
    mrb_gc_arena_restore(mrb, ai);
  }
  return copy;
}

static mrb_value cast_from_array(mrb_state *mrb, struct RClass *klass, mrb_value ary) {
  /* GPU::SComplex.cast([[re, im], ...]): the nested Array that #to_a gives,
   * with each element as a pair. It is the float32 buffer as it is. */
  mrb_bool complex_out = klass == gpu_class(mrb, "SComplex");
  gpu_rt_dtype dtype = complex_out ? GPU_RT_DTYPE_FLOAT32 : class_dtype(mrb, klass);
  /* The shape is read along the first element of each level. */
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = 0;
  mrb_value level = ary;
  while (mrb_array_p(level) && ndim < GPU_RT_MAX_DIMS) {
    shape[ndim++] = (uint32_t)RARRAY_LEN(level);
    if (RARRAY_LEN(level) == 0) break;
    level = RARRAY_PTR(level)[0];
  }
  if (complex_out && (ndim < 2 || shape[ndim - 1] != 2)) {
    mrb_raise(mrb, shape_error(mrb),
      "GPU::SComplex.cast expects every element as [re, im], nested like #to_a");
  }
  uint32_t pos = 0;
  mrb_bool big = FALSE;
  nested_walk(mrb, ary, 0, ndim, shape, dtype, NULL, &pos, &big);   /* raises before anything is mapped */
  if (big) ary = nested_element_values(mrb, ary, 0, ndim, dtype);

  mrb_value result = narray_create(mrb, klass, dtype, ndim, shape);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, result);
  if (narray_len(mrb, buf) > 0) {
    void *m = gpu_rt_buffer_map(mrb, buf);
    nested_walk(mrb, ary, 0, ndim, shape, dtype, m, &pos, &big);
    gpu_rt_buffer_unmap(mrb, buf);
  }
  return result;
}

static mrb_value cast_from_narray(mrb_state *mrb, struct RClass *klass, mrb_value src);

/* GPU::SFloat.cast([[1, 2], [3, 4]]) -> array copied from a (nested) Ruby
 * Array of Integers and Floats.
 * GPU::SFloat.cast(narray) -> a new array of this dtype with the elements of
 * another array, converted on the GPU. */
static mrb_value narray_s_cast(mrb_state *mrb, mrb_value self) {
  mrb_value obj;
  mrb_get_args(mrb, "o", &obj);
  if (mrb_array_p(obj)) return cast_from_array(mrb, mrb_class_ptr(self), obj);
  if (gpu_rt_buffer_check(mrb, obj)) return cast_from_narray(mrb, mrb_class_ptr(self), obj);
  mrb_raisef(mrb, E_TYPE_ERROR, "cast expects an Array or a GPU::NArray, got %C",
             mrb_obj_class(mrb, obj));
  return mrb_nil_value(); /* unreachable */
}

/* =========================================================================
 * Instance methods: metadata and host transfer
 * ========================================================================= */

/* #size / #length -> element count, over every dimension */
static mrb_value narray_size(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  return mrb_int_value(mrb, (mrb_int)narray_len(mrb, buf));
}

/* #ndim -> number of dimensions */
static mrb_value narray_ndim(mrb_state *mrb, mrb_value self) {
  return mrb_fixnum_value(gpu_rt_buffer_ndim(mrb, gpu_rt_buffer_get(mrb, self)));
}

/* #shape -> Array of the extents, outermost first */
static mrb_value narray_shape(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, buf);
  gpu_rt_buffer_shape(mrb, buf, shape);
  mrb_value ary = mrb_ary_new_capa(mrb, ndim);
  for (uint32_t d = 0; d < ndim; d++) mrb_ary_push(mrb, ary, mrb_int_value(mrb, (mrb_int)shape[d]));
  return ary;
}

static mrb_value to_a_level(mrb_state *mrb, gpu_rt_dtype dtype, const void *m, uint32_t dim,
                            uint32_t ndim, const uint32_t *shape, uint32_t *pos) {
  mrb_value ary = mrb_ary_new_capa(mrb, shape[dim]);
  int ai = mrb_gc_arena_save(mrb);
  for (uint32_t i = 0; i < shape[dim]; i++) {
    mrb_value e = dim + 1 < ndim
      ? to_a_level(mrb, dtype, m, dim + 1, ndim, shape, pos)
      : elem_get(mrb, dtype, m, (*pos)++);
    mrb_ary_push(mrb, ary, e);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #to_a -> Ruby Array of every element (host copy), nested once per
 * dimension, like Numo. Integer arrays give Integers. */
static mrb_value narray_to_a(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, buf);
  gpu_rt_buffer_shape(mrb, buf, shape);
  uint32_t pos = 0;
  if (narray_len(mrb, buf) == 0) {   /* nothing to read, and an empty mapping must not be touched */
    return to_a_level(mrb, gpu_rt_buffer_dtype(mrb, buf), NULL, 0, ndim, shape, &pos);
  }
  const void *m = gpu_rt_buffer_map(mrb, buf);
  mrb_value ary = to_a_level(mrb, gpu_rt_buffer_dtype(mrb, buf), m, 0, ndim, shape, &pos);
  gpu_rt_buffer_unmap(mrb, buf);
  return ary;
}

/* #head(k) -> flat Ruby Array of the first k elements in row-major order
 * (debugging aid) */
static mrb_value narray_head(mrb_state *mrb, mrb_value self) {
  mrb_int k;
  mrb_get_args(mrb, "i", &k);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  gpu_rt_dtype dtype = gpu_rt_buffer_dtype(mrb, buf);
  if (k < 0) k = 0;
  if ((uint64_t)k > narray_len(mrb, buf)) k = narray_len(mrb, buf);
  mrb_value ary = mrb_ary_new_capa(mrb, k);
  if (k == 0) return ary;
  const void *m = gpu_rt_buffer_map(mrb, buf);
  int ai = mrb_gc_arena_save(mrb);
  for (mrb_int i = 0; i < k; i++) {
    mrb_ary_push(mrb, ary, elem_get(mrb, dtype, m, (uint32_t)i));
    mrb_gc_arena_restore(mrb, ai);
  }
  gpu_rt_buffer_unmap(mrb, buf);
  return ary;
}

/* #seq(start=0, step=1) -> self, filled in row-major order with start,
 * start+step, ... (host write). On an integer array with Integer arguments
 * the values are computed as integers and wrap around. */
static mrb_value narray_seq(mrb_state *mrb, mrb_value self) {
  mrb_value start = mrb_fixnum_value(0), step = mrb_fixnum_value(1);
  mrb_get_args(mrb, "|oo", &start, &step);
  check_number(mrb, start);
  check_number(mrb, step);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  gpu_rt_dtype dtype = gpu_rt_buffer_dtype(mrb, buf);
  uint32_t n = narray_len(mrb, buf);
  if (n == 0) return self;
  /* Everything that can raise comes before the mapping. Integers on an
   * integer array are added modulo 2**32, so the low bits of a big one do. */
  mrb_bool integers = dtype != GPU_RT_DTYPE_FLOAT32 && !mrb_float_p(start) && !mrb_float_p(step);
  double fs = 0.0, fd = 0.0;
  if (integers) {
    start = element_value(mrb, dtype, start);
    step  = element_value(mrb, dtype, step);
  } else {
    fs = number_to_double(mrb, start);
    fd = number_to_double(mrb, step);
  }
  void *m = gpu_rt_buffer_map(mrb, buf);
  if (integers) {
    uint64_t s = (uint64_t)mrb_integer(start), d = (uint64_t)mrb_integer(step);
    switch (dtype) {
      case GPU_RT_DTYPE_UINT8:  for (uint32_t i = 0; i < n; i++) ((uint8_t *)m)[i]  = (uint8_t)(s + d * i);  break;
      case GPU_RT_DTYPE_UINT16: for (uint32_t i = 0; i < n; i++) ((uint16_t *)m)[i] = (uint16_t)(s + d * i); break;
      default:                  for (uint32_t i = 0; i < n; i++) ((uint32_t *)m)[i] = (uint32_t)(s + d * i); break;
    }
  } else {
    for (uint32_t i = 0; i < n; i++) {
      double v = fs + fd * (double)i;
      if (dtype == GPU_RT_DTYPE_FLOAT32) ((float *)m)[i] = (float)v;
      else elem_set(dtype, m, i, mrb_float_value(mrb, (mrb_float)v));
    }
  }
  gpu_rt_buffer_unmap(mrb, buf);
  return self;
}

/* #fill(value) -> self, every element set to value (host write) */
static mrb_value narray_fill(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  check_number(mrb, v);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  gpu_rt_dtype dtype = gpu_rt_buffer_dtype(mrb, buf);
  uint32_t n = narray_len(mrb, buf);
  if (n == 0) return self;
  v = element_value(mrb, dtype, v);
  void *m = gpu_rt_buffer_map(mrb, buf);
  elem_set(dtype, m, 0, v);
  size_t es = gpu_rt_dtype_size(mrb, dtype);
  for (uint32_t i = 1; i < n; i++) memcpy((char *)m + i * es, m, es);
  gpu_rt_buffer_unmap(mrb, buf);
  return self;
}

/* =========================================================================
 * Element-wise operations (run on the GPU)
 *
 * One shader does all of them (shader/elementwise.comp), built once per
 * output dtype. Which operation a dispatch is, the dtypes of its inputs and
 * how an output element finds its inputs choose the pipeline
 * (ElementwiseVariant). Where each output element reads its inputs is in
 * push constants: that is what broadcasting and slicing are.
 * ========================================================================= */

enum { OP_ADD = 0, OP_SUB, OP_MUL, OP_DIV, OP_COPY };

/* The push-constant block of elementwise.comp. */
typedef struct {
  uint32_t n, scalar, aoff, pad;
  uint32_t oshape[4], astr[4], bstr[4];
} ElementwisePush;

/* How many elements one 32-bit word of a buffer holds. */
static uint32_t elems_per_word(gpu_rt_dtype dtype) {
  return dtype == GPU_RT_DTYPE_UINT8 ? 4 : dtype == GPU_RT_DTYPE_UINT16 ? 2 : 1;
}

/* Record c = a (op) b. `b` is NULL for a scalar (`bkind` says which) and for
 * a copy; the binding still needs a buffer, so `a` is bound there and not
 * read. `rank` is 0 when output element i reads a[i] and b[i], and otherwise
 * what push_index returned. One invocation writes one word of c, so the
 * dispatch covers c's words, not its elements. */
static void elementwise_dispatch(mrb_state *mrb, uint32_t op, uint32_t bkind, uint32_t rank,
                                 gpu_rt_buffer *a, gpu_rt_buffer *b, gpu_rt_buffer *c,
                                 ElementwisePush *push, const char *label) {
  /* What the pipeline does not read is 0, so that fewer pipelines are made. */
  ElementwiseVariant variant = {
    .spec = { op, gpu_rt_buffer_dtype(mrb, a), b ? gpu_rt_buffer_dtype(mrb, b) : 0, bkind, rank,
              rank > 1 },
    .out = gpu_rt_buffer_dtype(mrb, c),
  };
  /* The shader divides by the last rank - 1 extents, and shifts instead when
   * they are all powers of two. */
  for (uint32_t d = 5 - rank; rank > 1 && d < 4; d++) {
    if ((push->oshape[d] & (push->oshape[d] - 1)) != 0) variant.spec[5] = 0;
  }
  push->n = narray_len(mrb, c);
  uint32_t epw = elems_per_word(variant.out);
  uint32_t words = push->n / epw + (push->n % epw ? 1 : 0);
  gpu_rt_buffer *bufs[3] = {a, b ? b : a, c};
  dispatch_elementwise(mrb, &variant, label, bufs, push, sizeof(*push),
                       words / 256 + (words % 256 ? 1 : 0));
}

/* The steps of an operand of shape `shape` broadcast to an output of `ndim`
 * dimensions, aligned at the last one: its row-major stride where it has the
 * dimension, and 0 where it is missing or has extent 1, so that every output
 * index reads its one element there. */
static void broadcast_strides(uint32_t ndim, uint32_t opnd_ndim, const uint32_t *shape,
                              uint32_t str[GPU_RT_MAX_DIMS]) {
  for (uint32_t d = 0; d < ndim; d++) str[d] = 0;
  uint32_t stride = 1;
  for (uint32_t d = opnd_ndim; d-- > 0;) {
    str[ndim - opnd_ndim + d] = shape[d] == 1 ? 0 : stride;
    stride *= shape[d];
  }
}

/* Fill the indexed part of the block: the output's shape and the steps of a
 * and b (`bstr` is NULL when there is no b), one entry per output dimension.
 * Returns the rank the shader has to index with, 1 to 4.
 *
 * The shader divides once per dimension after the first, and a division is
 * slow where the GPU has no instruction for it (V3D), so the dimensions are
 * reduced first:
 *  - a dimension of extent 1 is dropped: its index is always 0;
 *  - two neighbours become one where both operands step through them as
 *    through a single dimension: the outer step is the inner step times the
 *    inner extent. Both steps being 0 is such a case.
 * So [h, w, 2] * [h, w, 1] runs as [h * w, 2] * [h * w, 1] with one division,
 * and a slice of a one-dimensional array, or an operand of one element, with
 * none. */
static uint32_t push_index(ElementwisePush *push, uint32_t ndim, const uint32_t *shape,
                           const uint32_t *astr, const uint32_t *bstr) {
  uint32_t os[GPU_RT_MAX_DIMS], as[GPU_RT_MAX_DIMS], bs[GPU_RT_MAX_DIMS], rank = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    uint32_t sa = astr[d], sb = bstr ? bstr[d] : 0;
    if (shape[d] == 1) continue;
    if (rank > 0 && as[rank - 1] == sa * shape[d] && bs[rank - 1] == sb * shape[d]) {
      os[rank - 1] *= shape[d];
      as[rank - 1] = sa;
      bs[rank - 1] = sb;
    } else {
      os[rank] = shape[d]; as[rank] = sa; bs[rank] = sb;
      rank++;
    }
  }
  for (uint32_t d = 0; d < 4; d++) {
    push->oshape[d] = 1;
    push->astr[d] = push->bstr[d] = 0;
  }
  for (uint32_t d = 0; d < rank; d++) {
    push->oshape[4 - rank + d] = os[d];
    push->astr[4 - rank + d] = as[d];
    push->bstr[4 - rank + d] = bs[d];
  }
  return rank ? rank : 1;
}

/* The dtype of an operation between two arrays: float32 if either is, else
 * the wider integer (uint8 < uint16 < int32). */
static gpu_rt_dtype promote(gpu_rt_dtype a, gpu_rt_dtype b) {
  static const int rank[GPU_RT_DTYPE_COUNT] = {
    [GPU_RT_DTYPE_UINT8] = 0, [GPU_RT_DTYPE_UINT16] = 1,
    [GPU_RT_DTYPE_INT32] = 2, [GPU_RT_DTYPE_FLOAT32] = 3,
  };
  return rank[a] >= rank[b] ? a : b;
}

/* What complex arrays cannot do yet. */
static void complex_unsupported(mrb_state *mrb, const char *left, uint32_t op,
                                const char *right) {
  static const char *const sym[] = { "+", "-", "*", "/" };
  mrb_raisef(mrb, E_TYPE_ERROR,
    "%s %s %s is not supported yet: complex arrays add and subtract each other, and "
    "multiply and divide by real arrays and numbers (mruby-gpu-narray#15 adds the rest)",
    left, sym[op], right);
}

/* The shape of a real operand next to a complex one: S becomes S + [1]. */
static void append_unit_dim(mrb_state *mrb, uint32_t *ndim, uint32_t shape[GPU_RT_MAX_DIMS]) {
  if (*ndim >= GPU_RT_MAX_DIMS) {
    mrb_raisef(mrb, shape_error(mrb),
      "an array of %d dimensions cannot be combined with a complex array, which has at most %d",
      GPU_RT_MAX_DIMS, GPU_RT_MAX_DIMS - 1);
  }
  shape[(*ndim)++] = 1;
}

/* c = a (op) b between two arrays, broadcast by NumPy's rules. */
static mrb_value binop_nn(mrb_state *mrb, mrb_value self, mrb_value other, uint32_t op,
                          const char *label) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_rt_buffer *b = gpu_rt_buffer_get(mrb, other);
  uint32_t as[GPU_RT_MAX_DIMS], bs[GPU_RT_MAX_DIMS], os[GPU_RT_MAX_DIMS];
  uint32_t an = gpu_rt_buffer_ndim(mrb, a), bn = gpu_rt_buffer_ndim(mrb, b);
  gpu_rt_buffer_shape(mrb, a, as);
  gpu_rt_buffer_shape(mrb, b, bs);

  /* A complex array of shape S is a float32 buffer of shape S + [2]. Two of
   * them add and subtract as they are. A real array multiplies or divides
   * both parts, which is broadcasting once its shape is S + [1]. Everything
   * else needs complex arithmetic, which is not written yet. */
  mrb_bool ac = is_scomplex(mrb, self), bc = is_scomplex(mrb, other);
  if (ac && bc) {
    if (op != OP_ADD && op != OP_SUB) complex_unsupported(mrb, "a complex array", op, "a complex array");
  } else if (ac) {
    if (op != OP_MUL && op != OP_DIV) complex_unsupported(mrb, "a complex array", op, "a real array");
    append_unit_dim(mrb, &bn, bs);
  } else if (bc) {
    if (op != OP_MUL) complex_unsupported(mrb, "a real array", op, "a complex array");
    append_unit_dim(mrb, &an, as);
  }

  /* Shapes are aligned at their last dimension. Two extents fit when they
   * are equal or one of them is 1. */
  uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) {
      /* The shapes as the caller sees them: without the part dimension. */
      mrb_raisef(mrb, shape_error(mrb), "shapes %v and %v do not broadcast (%s)",
                 shape_str(mrb, an - (ac || bc), as), shape_str(mrb, bn - (ac || bc), bs), label);
    }
    os[on - k] = ea == 1 ? eb : ea;
  }

  gpu_rt_dtype adt = gpu_rt_buffer_dtype(mrb, a), bdt = gpu_rt_buffer_dtype(mrb, b);
  gpu_rt_dtype out = promote(adt, bdt);
  /* The class of the operand that already has the result's dtype, so that a
   * subclass (and GPU::SComplex) keeps its class. */
  struct RClass *klass = ac ? mrb_obj_class(mrb, self) : bc ? mrb_obj_class(mrb, other)
                       : out == adt ? mrb_obj_class(mrb, self)
                       : out == bdt ? mrb_obj_class(mrb, other) : dtype_class(mrb, out);
  mrb_value result = narray_create(mrb, klass, out, on, os);
  gpu_rt_buffer *c = gpu_rt_buffer_get(mrb, result);

  ElementwisePush push = {0};
  uint32_t rank = 0;
  /* An operand with as many elements as the output is not broadcast. */
  if (narray_len(mrb, a) != narray_len(mrb, c) || narray_len(mrb, b) != narray_len(mrb, c)) {
    uint32_t astr[GPU_RT_MAX_DIMS], bstr[GPU_RT_MAX_DIMS];
    broadcast_strides(on, an, as, astr);
    broadcast_strides(on, bn, bs, bstr);
    rank = push_index(&push, on, os, astr, bstr);
  }
  elementwise_dispatch(mrb, op, ELEMENTWISE_B_ARRAY, rank, a, b, c, &push, label);
  return result;
}

/* b = a (op) scalar. An Integer keeps an integer array's dtype; a Float
 * makes the result float32. */
static mrb_value binop_scalar(mrb_state *mrb, mrb_value self, mrb_value scalar, uint32_t op,
                              const char *label) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_rt_dtype adt = gpu_rt_buffer_dtype(mrb, a);
  /* A real number scales both parts of a complex array; adding it to both
   * would be wrong. */
  if (is_scomplex(mrb, self) && op != OP_MUL && op != OP_DIV) {
    complex_unsupported(mrb, "a complex array", op, "a number");
  }
  ElementwisePush push = {0};
  gpu_rt_dtype out = adt;

  if (adt != GPU_RT_DTYPE_FLOAT32 && !mrb_float_p(scalar)) {
    /* Integer arithmetic runs in 32 bits and the store keeps the low bits. */
    mrb_int v = big_integer_p(mrb, scalar) ? 0 : mrb_integer(scalar);
    if (big_integer_p(mrb, scalar) || (int64_t)v < INT32_MIN || (int64_t)v > INT32_MAX) {
      mrb_raisef(mrb, E_RANGE_ERROR, "integer scalar %v does not fit in 32 bits", scalar);
    }
    push.scalar = (uint32_t)(int32_t)v;
  } else {
    float f = (float)number_to_double(mrb, scalar);
    memcpy(&push.scalar, &f, sizeof(f));
    out = GPU_RT_DTYPE_FLOAT32;
  }

  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, a);
  gpu_rt_buffer_shape(mrb, a, shape);
  struct RClass *klass = out == adt ? mrb_obj_class(mrb, self) : dtype_class(mrb, out);
  mrb_value result = narray_create(mrb, klass, out, ndim, shape);
  elementwise_dispatch(mrb, op, ELEMENTWISE_B_SCALAR, 0, a, NULL, gpu_rt_buffer_get(mrb, result),
                       &push, label);
  return result;
}

static mrb_value binop(mrb_state *mrb, mrb_value self, uint32_t op, const char *label,
                       const char *sym) {
  mrb_value o;
  mrb_get_args(mrb, "o", &o);
  if (gpu_rt_buffer_check(mrb, o)) return binop_nn(mrb, self, o, op, label);
  if (mrb_integer_p(o) || mrb_float_p(o) || big_integer_p(mrb, o)) {
    return binop_scalar(mrb, self, o, op, label);
  }
  mrb_raisef(mrb, E_TYPE_ERROR,
    "GPU::NArray#%s expects an NArray or a Numeric on the right "
    "(write `narray %s scalar`, not `scalar %s narray`); got %s",
    sym, sym, sym, mrb_obj_classname(mrb, o));
  return mrb_nil_value(); /* unreachable */
}

static mrb_value narray_add(mrb_state *mrb, mrb_value self) { return binop(mrb, self, OP_ADD, "add", "+"); }
static mrb_value narray_sub(mrb_state *mrb, mrb_value self) { return binop(mrb, self, OP_SUB, "sub", "-"); }
static mrb_value narray_mul(mrb_state *mrb, mrb_value self) { return binop(mrb, self, OP_MUL, "mul", "*"); }
static mrb_value narray_div(mrb_state *mrb, mrb_value self) { return binop(mrb, self, OP_DIV, "div", "/"); }

/* #-@ -> negation, as a * -1. On the unsigned dtypes it wraps around, like
 * every integer operation: -GPU::UInt8[1] is [255]. */
static mrb_value narray_neg(mrb_state *mrb, mrb_value self) {
  return binop_scalar(mrb, self, mrb_fixnum_value(-1), OP_MUL, "neg");
}

/* A copy of `a` with the given class, dtype and shape, converted on the GPU.
 * With `astr` NULL the elements are taken in order (cast, reshape). Otherwise
 * output element (i0, i1, ...) is a's element aoff + i0 * astr[0] + ...
 * (slicing). */
static mrb_value copy_dispatch(mrb_state *mrb, gpu_rt_buffer *a, struct RClass *klass,
                               gpu_rt_dtype dtype, uint32_t ndim, const uint32_t *shape,
                               uint32_t aoff, const uint32_t *astr, const char *label) {
  ElementwisePush push = { .aoff = aoff };
  mrb_value result = narray_create(mrb, klass, dtype, ndim, shape);
  uint32_t rank = astr ? push_index(&push, ndim, shape, astr, NULL) : 0;
  elementwise_dispatch(mrb, OP_COPY, ELEMENTWISE_B_NONE, rank, a, NULL,
                       gpu_rt_buffer_get(mrb, result), &push, label);
  return result;
}

/* GPU::SFloat.cast(narray): always a new array, also when the dtype is
 * already this one. */
static mrb_value cast_from_narray(mrb_state *mrb, struct RClass *klass, mrb_value src) {
  gpu_rt_dtype dtype = class_dtype(mrb, klass);
  if (is_scomplex(mrb, src)) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::SComplex cannot be cast; use #magnitude or #power_spectrum");
  }
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, src);
  uint32_t shape[GPU_RT_MAX_DIMS];
  gpu_rt_buffer_shape(mrb, a, shape);
  return copy_dispatch(mrb, a, klass, dtype, gpu_rt_buffer_ndim(mrb, a), shape, 0, NULL, "cast");
}

/* #reshape(2, 3), #reshape([2, 3]) -> a new array with the same elements in
 * row-major order (a copy on the GPU, not a view). One extent may be nil
 * (Numo) or -1 (NumPy), and is then inferred. */
static mrb_value narray_reshape(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS];
  int infer;
  uint32_t ndim = shape_from_args(mrb, argv, argc, shape, &infer);
  uint32_t n = narray_len(mrb, a);

  uint64_t known = shape_count(ndim, shape, infer);   /* TOO_MANY never equals or divides n */
  mrb_bool fits;
  if (infer >= 0) {
    fits = known != 0 && known != TOO_MANY && n % known == 0;
    if (fits) shape[infer] = (uint32_t)(n / known);
  } else {
    fits = known == n;
  }
  if (!fits) {
    /* Show the request as it was written, with -1 for the inferred extent. */
    mrb_value want = mrb_str_new_lit(mrb, "[");
    for (uint32_t d = 0; d < ndim; d++) {
      if (d > 0) mrb_str_cat_lit(mrb, want, ", ");
      mrb_str_concat(mrb, want, mrb_fixnum_value((int)d == infer ? -1 : (mrb_int)shape[d]));
    }
    mrb_str_cat_lit(mrb, want, "]");
    mrb_raisef(mrb, shape_error(mrb), "cannot reshape an array of shape %v (%i elements) into %v",
               buffer_shape_str(mrb, a), (mrb_int)n, want);
  }
  return copy_dispatch(mrb, a, mrb_obj_class(mrb, self), gpu_rt_buffer_dtype(mrb, a),
                       ndim, shape, 0, NULL, "reshape");
}

/* #[] with one index per dimension. An index is an Integer (negative counts
 * from the end; it drops the dimension, as in Numo), a Range (`a..b`,
 * `a...b`, `a..`, `..b`; negative ends count from the end) or `true` (the
 * whole dimension, as in Numo).
 *
 *   img[112...368, 192...448]  -> a new [256, 256] array, copied on the GPU
 *   img[3, true]               -> row 3, a one-dimensional array
 *   img[3, 4]                  -> the element, read on the host
 *
 * Outside the dimension, an Integer raises IndexError and a Range raises
 * RangeError, as in Numo. A Range may be empty, and `0..-1` and `..-1` are
 * the whole dimension also when it is empty. */
static mrb_value narray_aref(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, a);
  gpu_rt_buffer_shape(mrb, a, shape);
  if ((uint64_t)argc != ndim) {
    mrb_raisef(mrb, E_INDEX_ERROR,
      "an array of shape %v takes %i indices, one per dimension, got %i",
      shape_str(mrb, ndim, shape), (mrb_int)ndim, argc);
  }

  uint32_t stride[GPU_RT_MAX_DIMS], s = 1;
  for (uint32_t d = ndim; d-- > 0;) { stride[d] = s; s *= shape[d]; }

  uint32_t out_shape[GPU_RT_MAX_DIMS], out_stride[GPU_RT_MAX_DIMS], out_ndim = 0;
  uint64_t offset = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    mrb_value ix = argv[d];
    mrb_int ext = (mrb_int)shape[d], beg, end;
    if (big_integer_p(mrb, ix)) {                 /* too large for any dimension */
      mrb_raisef(mrb, E_INDEX_ERROR, "index %v is out of range for dimension %i of shape %v",
                 ix, (mrb_int)d, shape_str(mrb, ndim, shape));
    } else if (mrb_integer_p(ix)) {
      beg = mrb_integer(ix);
      if (beg < 0) beg += ext;
      if (beg < 0 || beg >= ext) {
        mrb_raisef(mrb, E_INDEX_ERROR, "index %v is out of range for dimension %i of shape %v",
                   ix, (mrb_int)d, shape_str(mrb, ndim, shape));
      }
      offset += (uint64_t)beg * stride[d];
      continue;                                   /* the dimension is dropped */
    } else if (mrb_true_p(ix)) {
      beg = 0; end = ext;
    } else if (mrb_range_p(ix)) {
      struct RRange *r = mrb_range_ptr(mrb, ix);
      mrb_value rb = RANGE_BEG(r), re = RANGE_END(r);
      if (big_integer_p(mrb, rb) || big_integer_p(mrb, re)) {
        mrb_raisef(mrb, E_RANGE_ERROR, "range %v is out of range for dimension %i of shape %v",
                   ix, (mrb_int)d, shape_str(mrb, ndim, shape));
      }
      if ((!mrb_nil_p(rb) && !mrb_integer_p(rb)) || (!mrb_nil_p(re) && !mrb_integer_p(re))) {
        mrb_raisef(mrb, E_TYPE_ERROR, "a Range index needs Integer ends, got %v", ix);
      }
      beg = mrb_nil_p(rb) ? 0 : mrb_integer(rb);
      if (beg < 0) beg += ext;
      if (mrb_nil_p(re)) {
        end = ext;
      } else {
        end = mrb_integer(re);
        if (end < 0) end += ext;
        /* `end` is exclusive from here. An inclusive end at or past the
         * extent is out of range as it is; adding 1 to the largest Integer
         * would overflow, so it becomes extent + 1, which the test below
         * refuses all the same. An inclusive end may be one before the
         * dimension (-extent - 1 as written): the range is then empty, which
         * is what `0..-1` means on an empty dimension. */
        if (end >= -1 && !RANGE_EXCL(r)) end = end < ext ? end + 1 : ext + 1;
      }
      if (beg < 0 || beg > ext || end < 0 || end > ext) {
        mrb_raisef(mrb, E_RANGE_ERROR, "range %v is out of range for dimension %i of shape %v",
                   ix, (mrb_int)d, shape_str(mrb, ndim, shape));
      }
      if (end < beg) end = beg;                   /* an empty range */
    } else {
      mrb_raisef(mrb, E_TYPE_ERROR, "an index must be an Integer, a Range or true, got %C",
                 mrb_obj_class(mrb, ix));
      return mrb_nil_value(); /* unreachable */
    }
    offset += (uint64_t)beg * stride[d];
    out_shape[out_ndim] = (uint32_t)(end - beg);
    out_stride[out_ndim] = stride[d];
    out_ndim++;
  }

  if (out_ndim == 0) {                            /* every index is an Integer: one element */
    const void *m = gpu_rt_buffer_map(mrb, a);
    mrb_value v = elem_get(mrb, gpu_rt_buffer_dtype(mrb, a), m, (uint32_t)offset);
    gpu_rt_buffer_unmap(mrb, a);
    return v;
  }

  return copy_dispatch(mrb, a, mrb_obj_class(mrb, self), gpu_rt_buffer_dtype(mrb, a),
                       out_ndim, out_shape, (uint32_t)offset, out_stride, "slice");
}

/* #sum -> the sum of every element: a Float for float32, an Integer for the
 * integer dtypes (exact). The GPU produces one partial per workgroup and the
 * host adds them: floats in double precision, integers in 64 bits. The
 * partial buffer is wrapped and left to the GC -- it is never returned, but
 * owning it means a raise from the dispatch or the mapping cannot strand
 * it. */
static mrb_value narray_sum(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_rt_dtype dtype = gpu_rt_buffer_dtype(mrb, a);
  mrb_bool is_float = dtype == GPU_RT_DTYPE_FLOAT32;
  uint32_t n = narray_len(mrb, a);
  if (n == 0) return is_float ? mrb_float_value(mrb, 0.0) : mrb_fixnum_value(0);
  PipeId pipe = is_float ? PIPE_SUM : PIPE_SUM_INT;
  ensure_pipeline(mrb, pipe);

  uint32_t groups = n / 256 + (n % 256 ? 1 : 0);
  /* An integer partial is 64 bits: two int32 words, low then high. */
  uint32_t words = is_float ? groups : 2 * groups;
  mrb_value partial_obj = narray_create(mrb, dtype_class(mrb, is_float ? GPU_RT_DTYPE_FLOAT32 : GPU_RT_DTYPE_INT32),
                                        is_float ? GPU_RT_DTYPE_FLOAT32 : GPU_RT_DTYPE_INT32, 1, &words);
  gpu_rt_buffer *partial = gpu_rt_buffer_get(mrb, partial_obj);
  gpu_rt_buffer *bufs[2] = {a, partial};
  struct { uint32_t n, dtype; } push = {n, (uint32_t)dtype};
  dispatch_compute(mrb, pipe, "sum", bufs, 2, &push, sizeof(push), groups, 1, 1);

  /* Mapping runs the batch: the partials are its last dispatch. */
  mrb_value result;
  if (is_float) {
    const float *pm = (const float *)gpu_rt_buffer_map(mrb, partial);
    double total = 0.0;
    for (uint32_t i = 0; i < groups; i++) total += (double)pm[i];
    result = mrb_float_value(mrb, (mrb_float)total);
  } else {
    const uint32_t *pm = (const uint32_t *)gpu_rt_buffer_map(mrb, partial);
    int64_t total = 0;   /* at most 2**32 elements of 32 bits: it fits */
    for (uint32_t i = 0; i < groups; i++) {
      total += (int64_t)(((uint64_t)pm[2 * i + 1] << 32) | pm[2 * i]);
    }
    result = (total >= (int64_t)MRB_INT_MIN && total <= (int64_t)MRB_INT_MAX)
      ? mrb_int_value(mrb, (mrb_int)total) : mrb_float_value(mrb, (mrb_float)total);
  }
  gpu_rt_buffer_unmap(mrb, partial);
  return result;
}

/* =========================================================================
 * Complex arrays and spectral transforms (run on the GPU)
 *
 * A complex array of shape S is a float32 buffer of shape S + [2]: (re, im)
 * interleaved, wrapped in GPU::SComplex. Other gems see an ordinary float32
 * buffer. The transforms are radix-2 Cooley-Tukey.
 * ========================================================================= */

static uint32_t log2_exact(uint32_t n) {
  uint32_t l = 0;
  while ((1u << l) < n) l++;
  return l;
}

/* The twiddle factors of a transform whose longest line has n points,
 * computed in double precision on the host. The factors of each pass lie
 * next to each other, so that a pass reads them in order: entry (h - 1) + j
 * is exp(-2 pi i j / (2 h)), for h = 1, 2, 4, ... n / 2 and j < h, n - 1
 * entries of two floats. A longer table begins with every shorter one, so
 * the largest made so far is kept on the GPU module and serves every shorter
 * transform too: a program that transforms one size over and over writes it
 * once. */
static gpu_rt_buffer *fft_twiddles(mrb_state *mrb, uint32_t n) {
  mrb_value gpu = mrb_obj_value(mrb_module_get(mrb, "GPU"));
  mrb_sym key = mrb_intern_lit(mrb, "__narray_fft_twiddles");
  mrb_value table = mrb_iv_get(mrb, gpu, key);
  uint32_t floats = n < 2 ? 2 : 2 * (n - 1);     /* a buffer cannot be empty */
  if (!mrb_nil_p(table)) {
    gpu_rt_buffer *t = gpu_rt_buffer_get(mrb, table);
    if (narray_len(mrb, t) >= floats) return t;
  }
  table = narray_create(mrb, gpu_class(mrb, "SFloat"), GPU_RT_DTYPE_FLOAT32, 1, &floats);
  gpu_rt_buffer *t = gpu_rt_buffer_get(mrb, table);
  float *m = (float *)gpu_rt_buffer_map(mrb, t);
  m[0] = 1.0f; m[1] = 0.0f;                      /* h = 1; all there is when n < 2 */
  for (uint32_t h = 2; h < n; h *= 2) {
    for (uint32_t j = 0; j < h; j++) {
      double ang = -3.1415926535897932384626433832795 * (double)j / (double)h;
      m[2 * (h - 1 + j)]     = (float)cos(ang);
      m[2 * (h - 1 + j) + 1] = (float)sin(ang);
    }
  }
  gpu_rt_buffer_unmap(mrb, t);
  mrb_iv_set(mrb, gpu, key, table);
  return t;
}

/* The push-constant blocks of fft_bitrev.comp and fft_stage.comp. */
typedef struct { uint32_t log2cols, log2rows, complex_in; float scale; } FftBitrevPush;
typedef struct {
  uint32_t count, log2s, log2step, hmask;
  float sign;
  uint32_t unused[2];                            /* the pipeline's block is 28 bytes */
} FftStagePush;

/* The transform of `self`, a real (GPU::SFloat) or complex array, over its
 * one dimension (`dims` 1) or its two (`dims` 2) -> GPU::SComplex.
 *
 * One dispatch copies the input into the result in bit-reversed order (both
 * indices at once in two dimensions), scaled by 1 / points for an inverse
 * transform. Then every row is transformed in place, log2(cols) passes that
 * each cover all the rows, and then every column, log2(rows) passes. A
 * dispatch does two passes (fft_stage4.comp), and the last of an odd number
 * goes alone (fft_stage.comp). So a transform is
 * 1 + ceil(log2(rows) / 2) + ceil(log2(cols) / 2) dispatches, all recorded
 * into the same batch: one submit, and nothing is copied to the host. Every
 * dispatch is labelled with the operation. */
static mrb_value fft_dispatch(mrb_state *mrb, mrb_value self, uint32_t dims, mrb_bool inverse,
                              const char *label) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_bool complex_in = is_scomplex(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, a);
  gpu_rt_buffer_shape(mrb, a, shape);
  if (complex_in) ndim--;                        /* without the part dimension */
  if (ndim != dims) {
    mrb_raisef(mrb, shape_error(mrb), "%s works on %s arrays, got shape %v%s",
               label, dims == 1 ? "one-dimensional" : "two-dimensional", shape_str(mrb, ndim, shape),
               dims == 1 && ndim == 2 ? "; use fft2 for a two-dimensional array" : "");
  }
  uint32_t rows = dims == 2 ? shape[0] : 1, cols = shape[dims - 1];
  uint32_t least = dims == 1 ? 2 : 1;            /* rfft has always refused one point */
  if (rows < 1 || cols < least || (rows & (rows - 1)) != 0 || (cols & (cols - 1)) != 0) {
    mrb_raisef(mrb, shape_error(mrb),
      dims == 1 ? "%s needs a power-of-two length >= 2, got shape %v"
                : "%s needs power-of-two extents, got shape %v",
      label, shape_str(mrb, ndim, shape));
  }
  uint32_t log2rows = log2_exact(rows), log2cols = log2_exact(cols);
  /* Only the pipelines that this transform dispatches: a direction of two
   * passes or more uses fft_stage4, and one of an odd count ends with
   * fft_stage. So a driver that rejects one of them only stops the
   * transforms that need it. */
  ensure_pipeline(mrb, PIPE_FFT_BITREV);
  if (log2rows % 2 == 1 || log2cols % 2 == 1) ensure_pipeline(mrb, PIPE_FFT_STAGE);
  if (log2rows >= 2 || log2cols >= 2) ensure_pipeline(mrb, PIPE_FFT_STAGE4);

  /* Wrapped up front: each dispatch below can raise, and the GC can only
   * free a buffer it owns. */
  shape[ndim] = 2;
  mrb_value result = narray_create(mrb, gpu_class(mrb, "SComplex"), GPU_RT_DTYPE_FLOAT32, ndim + 1, shape);
  gpu_rt_buffer *x = gpu_rt_buffer_get(mrb, result);
  uint32_t points = rows * cols;

  gpu_rt_buffer *tw = fft_twiddles(mrb, rows > cols ? rows : cols);

  gpu_rt_buffer *bitrev_bufs[2] = {a, x};
  FftBitrevPush bitrev = {
    .log2cols = log2cols, .log2rows = log2rows, .complex_in = complex_in,
    .scale = inverse ? (float)(1.0 / (double)points) : 1.0f,
  };
  dispatch_compute(mrb, PIPE_FFT_BITREV, label, bitrev_bufs, 2, &bitrev, sizeof(bitrev),
                   (points + 255) / 256, 1, 1);

  gpu_rt_buffer *stage_bufs[2] = {x, tw};
  FftStagePush stage = { .sign = inverse ? -1.0f : 1.0f };
  /* Rows first: a point is one element on. Then columns: a point is one
   * row down. Either way a pass goes through the buffer in the order of
   * memory (see fft_stage.comp). */
  for (uint32_t dim = 0; dim < 2; dim++) {
    uint32_t log2n = dim == 0 ? log2cols : log2rows;
    stage.log2step = dim == 0 ? 0 : log2cols;
    for (uint32_t log2h = 0; log2h < log2n;) {
      uint32_t passes = log2n - log2h >= 2 ? 2 : 1;      /* two at a time while two are left */
      stage.count = points >> passes;
      stage.log2s = log2h + stage.log2step;
      stage.hmask = (1u << log2h) - 1u;
      dispatch_compute(mrb, passes == 2 ? PIPE_FFT_STAGE4 : PIPE_FFT_STAGE, label, stage_bufs, 2,
                       &stage, sizeof(stage), (stage.count + 255) / 256, 1, 1);
      log2h += passes;
    }
  }
  return result;
}

/* SFloat#rfft -> GPU::SComplex, the n-point DFT of this real array: all n
 * bins. 1 + ceil(log2(n) / 2) dispatches. */
static mrb_value narray_rfft(mrb_state *mrb, mrb_value self) {
  return fft_dispatch(mrb, self, 1, FALSE, "rfft");
}

/* #fft2 -> GPU::SComplex, the two-dimensional DFT of a real or complex
 * [rows, cols] array, like numpy.fft.fft2: the full spectrum, not scaled. */
static mrb_value narray_fft2(mrb_state *mrb, mrb_value self) {
  return fft_dispatch(mrb, self, 2, FALSE, "fft2");
}

/* #ifft2 -> GPU::SComplex, the inverse of #fft2, scaled by 1 / (rows * cols)
 * like numpy.fft.ifft2. */
static mrb_value narray_ifft2(mrb_state *mrb, mrb_value self) {
  return fft_dispatch(mrb, self, 2, TRUE, "ifft2");
}

/* SComplex#real -> GPU::SFloat of the real parts, with the complex array's
 * shape: one dispatch, a slice of the part dimension. */
static mrb_value complex_real(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, a) - 1;
  gpu_rt_buffer_shape(mrb, a, shape);
  uint32_t astr[GPU_RT_MAX_DIMS], stride = 2;    /* the part dimension */
  for (uint32_t d = ndim; d-- > 0;) {
    astr[d] = stride;
    stride *= shape[d];
  }
  return copy_dispatch(mrb, a, gpu_class(mrb, "SFloat"), GPU_RT_DTYPE_FLOAT32, ndim, shape, 0, astr, "real");
}

/* GPU.fftfreq(n, d = 1.0), GPU::SFloat.fftfreq(n, d = 1.0) -> the sample
 * frequencies of an n-point DFT as a GPU::SFloat, like numpy.fft.fftfreq:
 * [0, 1, ..., (n - 1) / 2, -(n / 2), ..., -1] / (d * n). Computed on the
 * host in double precision. Both names are one function: called on the GPU
 * module it makes a GPU::SFloat, and called on a class it makes that class. */
static mrb_value gpu_s_fftfreq(mrb_state *mrb, mrb_value self) {
  struct RClass *klass = mrb_class_p(self) ? mrb_class_ptr(self) : gpu_class(mrb, "SFloat");
  mrb_int n; mrb_float d = 1.0;
  mrb_get_args(mrb, "i|f", &n, &d);
  if (n < 1) mrb_raisef(mrb, E_ARGUMENT_ERROR, "fftfreq needs n >= 1, got %i", n);
  if ((uint64_t)n > (uint64_t)UINT32_MAX) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "array size %i exceeds the maximum of %i", n, (mrb_int)UINT32_MAX);
  }
  uint32_t count = (uint32_t)n, positive = (count - 1) / 2 + 1;
  mrb_value result = narray_create(mrb, klass, GPU_RT_DTYPE_FLOAT32, 1, &count);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, result);
  float *m = (float *)gpu_rt_buffer_map(mrb, buf);
  double unit = 1.0 / ((double)count * (double)d);
  for (uint32_t i = 0; i < count; i++) {
    double k = i < positive ? (double)i : (double)i - (double)count;
    m[i] = (float)(k * unit);
  }
  gpu_rt_buffer_unmap(mrb, buf);
  return result;
}

/* Shared by GPU::SComplex#magnitude and #power_spectrum.
 * `count` defaults to half the spectrum -- the non-redundant bins of a
 * real-input transform. */
static mrb_value complex_reduce(mrb_state *mrb, mrb_value self, uint32_t square) {
  mrb_int count = -1;
  mrb_get_args(mrb, "|i", &count);
  gpu_rt_buffer *x = gpu_rt_buffer_get(mrb, self);
  if (gpu_rt_buffer_ndim(mrb, x) != 2) {         /* [n, 2] */
    uint32_t shape[GPU_RT_MAX_DIMS];
    gpu_rt_buffer_shape(mrb, x, shape);
    mrb_raisef(mrb, shape_error(mrb),
      "%s works on a one-dimensional spectrum, got shape %v (mruby-gpu-narray#15 adds abs)",
      square ? "power_spectrum" : "magnitude", shape_str(mrb, gpu_rt_buffer_ndim(mrb, x) - 1, shape));
  }
  uint32_t points = narray_len(mrb, x) / 2;

  if (count < 0) count = points / 2;          /* omitted -> the useful half */
  if (count > (mrb_int)points) count = points;
  ensure_pipeline(mrb, PIPE_CMAG);

  uint32_t out_n = (uint32_t)count;
  mrb_value result = narray_create(mrb, gpu_class(mrb, "SFloat"), GPU_RT_DTYPE_FLOAT32, 1, &out_n);
  gpu_rt_buffer *out = gpu_rt_buffer_get(mrb, result);
  gpu_rt_buffer *bufs[2] = {x, out};
  struct { uint32_t out_n, square; } push = {(uint32_t)count, square};
  dispatch_compute(mrb, PIPE_CMAG, NULL, bufs, 2, &push, sizeof(push),
                   ((uint32_t)count + 255) / 256, 1, 1);
  return result;
}

/* #magnitude(count = size / 2) -> GPU::SFloat of sqrt(re^2 + im^2) */
static mrb_value complex_magnitude(mrb_state *mrb, mrb_value self) {
  return complex_reduce(mrb, self, 0);
}

/* #power_spectrum(count = size / 2) -> GPU::SFloat of re^2 + im^2 */
static mrb_value complex_power_spectrum(mrb_state *mrb, mrb_value self) {
  return complex_reduce(mrb, self, 1);
}

/* =========================================================================
 * GPU module functions
 * ========================================================================= */

/* GPU.init -> nil. Start the device and create the built-in pipelines now,
 * instead of at the first array operation. Calling it is optional.
 *
 * Up to mruby-gpu-narray 0.2.0, GPU.init(dir) loaded the shaders from the
 * .spv files in `dir`. They are built into the binary now. The argument is
 * still accepted, so that such scripts keep running, but it is ignored, with
 * a warning on stderr. */
static mrb_value gpu_s_init(mrb_state *mrb, mrb_value self) {
  mrb_value dir = mrb_nil_value();
  mrb_get_args(mrb, "|o", &dir);
  if (!mrb_nil_p(dir)) {
    mrb_warn(mrb, "GPU.init: the shaders are built into mruby now, so the directory %!v is ignored", dir);
  }
  narray_init(mrb);
  return mrb_nil_value();
}

/* =========================================================================
 * gem init / final
 * ========================================================================= */

void mrb_mruby_gpu_narray_gem_init(mrb_state *mrb) {
  /* Written against version 0.1 of the runtime's C API. */
  gpu_rt_require(mrb, 0, 1);

  struct RClass *gpu = mrb_define_module(mrb, "GPU");
  mrb_define_module_function(mrb, gpu, "init", gpu_s_init, MRB_ARGS_OPT(1));

  struct RClass *narray = mrb_define_class_under(mrb, gpu, "NArray", mrb->object_class);
  MRB_SET_INSTANCE_TT(narray, MRB_TT_CDATA);
  /* The constructors are GPU::NArray's class methods, and the dtype classes
   * inherit them: each reads its dtype from the class it is called on. */
  mrb_define_class_method(mrb, narray, "new",  narray_s_new,  MRB_ARGS_ANY());
  mrb_define_class_method(mrb, narray, "cast", narray_s_cast, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "to_a",    narray_to_a,    MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "head",    narray_head,    MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "size",    narray_size,    MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "length",  narray_size,    MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "ndim",    narray_ndim,    MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "shape",   narray_shape,   MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "seq",     narray_seq,     MRB_ARGS_OPT(2));
  mrb_define_method(mrb, narray, "fill",    narray_fill,    MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "reshape", narray_reshape, MRB_ARGS_ANY());
  mrb_define_method(mrb, narray, "[]",      narray_aref,    MRB_ARGS_ANY());
  mrb_define_method(mrb, narray, "+",       narray_add,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "-",       narray_sub,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "*",       narray_mul,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "/",       narray_div,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "-@",      narray_neg,     MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "sum",     narray_sum,     MRB_ARGS_NONE());

  /* One class per dtype of the runtime. */
  struct RClass *sfloat = NULL;
  for (int d = 0; d < GPU_RT_DTYPE_COUNT; d++) {
    struct RClass *c = mrb_define_class_under(mrb, gpu, dtype_class_names[d], narray);
    MRB_SET_INSTANCE_TT(c, MRB_TT_CDATA);
    if (d == GPU_RT_DTYPE_FLOAT32) sfloat = c;
  }
  /* rfft is on SFloat, not NArray: it reads its receiver as real samples,
   * which is not what an SComplex buffer or an integer array holds. */
  mrb_define_method(mrb, sfloat, "rfft",  narray_rfft,  MRB_ARGS_NONE());
  mrb_define_method(mrb, sfloat, "fft2",  narray_fft2,  MRB_ARGS_NONE());
  mrb_define_method(mrb, sfloat, "ifft2", narray_ifft2, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, sfloat, "fftfreq", gpu_s_fftfreq, MRB_ARGS_ARG(1, 1));
  mrb_define_module_function(mrb, gpu, "fftfreq", gpu_s_fftfreq, MRB_ARGS_ARG(1, 1));

  /* Complex float32: a float32 buffer whose last dimension is the two parts
   * (re, im). The Ruby side (mrblib) adjusts the inherited shape, size and
   * host transfer to count complex elements. */
  struct RClass *scomplex = mrb_define_class_under(mrb, gpu, "SComplex", narray);
  MRB_SET_INSTANCE_TT(scomplex, MRB_TT_CDATA);
  mrb_define_method(mrb, scomplex, "fft2",  narray_fft2,  MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "ifft2", narray_ifft2, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "real",  complex_real, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "magnitude", complex_magnitude, MRB_ARGS_OPT(1));
  mrb_define_method(mrb, scomplex, "power_spectrum",
                    complex_power_spectrum, MRB_ARGS_OPT(1));

  /* .npy files: gpu_narray_npy.c. */
  narray_npy_init(mrb, gpu, narray);
}

/* mruby runs gem finals in reverse dependency order, so this runs before
 * mruby-gpu-runtime's final, which drops the batch and tears the device down. */
void mrb_mruby_gpu_narray_gem_final(mrb_state *mrb) {
  narray_destroy_pipelines(mrb);
}
