/* gpu_narray.c -- Numo-like N-dimensional array on top of the Vulkan core.
 *
 * Classes:
 *   GPU::NArray  -- abstract base (holds all shared methods)
 *   GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32
 *                -- one per dtype of the runtime, 1 to 4 dimensions
 *   GPU::SComplex -- the one-dimensional spectrum that #rfft returns
 *
 * The data always lives in a GPU buffer (a gpu_rt_buffer of mruby-gpu-runtime).
 * It is copied to the host only on #to_a / #head and friends. Arithmetic,
 * cast, reshape and slicing run as compute dispatches.
 *
 * Buffers, pipelines, dispatch and the GPU module's device and batch functions
 * (GPU.info, GPU.sync, GPU.pending, GPU.sync_mode) come from
 * mruby-gpu-runtime, through its C API (gpu_runtime.h). This gem does not call
 * Vulkan itself.
 */
#include "narray_internal.h"
#include <mruby/numeric.h>
#include <mruby/range.h>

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

/* A new array of `klass`, with undefined contents. The buffer is wrapped
 * before this returns, so the GC owns it whatever raises next. */
static mrb_value narray_create(mrb_state *mrb, struct RClass *klass, gpu_rt_dtype dtype,
                               uint32_t ndim, const uint32_t *shape) {
  gpu_rt_buffer_desc desc = { .usage = GPU_RT_BUFFER_STORAGE, .dtype = dtype, .ndim = ndim };
  /* Element counts are uint32_t on the GPU side. */
  uint64_t count = 1;
  for (uint32_t d = 0; d < ndim; d++) {
    desc.shape[d] = shape[d];
    count *= shape[d];
    if (count > (uint64_t)UINT32_MAX) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "an array of shape %v exceeds the maximum of %i elements",
                 shape_str(mrb, ndim, shape), (mrb_int)UINT32_MAX);
    }
  }
  ensure_initialized(mrb);
  gpu_rt_buffer *buf = gpu_rt_buffer_create(mrb, gpu_rt_context_get(mrb), &desc);
  return gpu_rt_buffer_wrap(mrb, klass, buf);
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
  if (!mrb_integer_p(v) && !mrb_float_p(v)) {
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

/* Does not raise: `v` has passed check_number. */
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
 * the extent of its dimension and that the leaves are numbers; with `m` not
 * NULL it also stores them, in row-major order from *pos, and then nothing
 * can raise. */
static void nested_walk(mrb_state *mrb, mrb_value ary, uint32_t dim, uint32_t ndim,
                        const uint32_t *shape, gpu_rt_dtype dtype, void *m, uint32_t *pos) {
  if (!m && (!mrb_array_p(ary) || (uint64_t)RARRAY_LEN(ary) != shape[dim])) {
    mrb_raisef(mrb, shape_error(mrb),
      "the nested Array is not rectangular: expected shape %v", shape_str(mrb, ndim, shape));
  }
  for (uint32_t i = 0; i < shape[dim]; i++) {
    mrb_value e = RARRAY_PTR(ary)[i];
    if (dim + 1 < ndim) {
      nested_walk(mrb, e, dim + 1, ndim, shape, dtype, m, pos);
    } else if (m) {
      elem_set(dtype, m, (*pos)++, e);
    } else if (mrb_array_p(e)) {
      mrb_raisef(mrb, shape_error(mrb),
        "the nested Array is not rectangular, or has more than %d dimensions", GPU_RT_MAX_DIMS);
    } else {
      check_number(mrb, e);
    }
  }
}

static mrb_value cast_from_array(mrb_state *mrb, struct RClass *klass, mrb_value ary) {
  gpu_rt_dtype dtype = class_dtype(mrb, klass);
  /* The shape is read along the first element of each level. */
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = 0;
  mrb_value level = ary;
  while (mrb_array_p(level) && ndim < GPU_RT_MAX_DIMS) {
    shape[ndim++] = (uint32_t)RARRAY_LEN(level);
    if (RARRAY_LEN(level) == 0) break;
    level = RARRAY_PTR(level)[0];
  }
  uint32_t pos = 0;
  nested_walk(mrb, ary, 0, ndim, shape, dtype, NULL, &pos);   /* raises before anything is mapped */

  mrb_value result = narray_create(mrb, klass, dtype, ndim, shape);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, result);
  if (narray_len(mrb, buf) > 0) {
    void *m = gpu_rt_buffer_map(mrb, buf);
    nested_walk(mrb, ary, 0, ndim, shape, dtype, m, &pos);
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
  void *m = gpu_rt_buffer_map(mrb, buf);
  if (dtype != GPU_RT_DTYPE_FLOAT32 && mrb_integer_p(start) && mrb_integer_p(step)) {
    uint64_t s = (uint64_t)mrb_integer(start), d = (uint64_t)mrb_integer(step);
    switch (dtype) {
      case GPU_RT_DTYPE_UINT8:  for (uint32_t i = 0; i < n; i++) ((uint8_t *)m)[i]  = (uint8_t)(s + d * i);  break;
      case GPU_RT_DTYPE_UINT16: for (uint32_t i = 0; i < n; i++) ((uint16_t *)m)[i] = (uint16_t)(s + d * i); break;
      default:                  for (uint32_t i = 0; i < n; i++) ((uint32_t *)m)[i] = (uint32_t)(s + d * i); break;
    }
  } else {
    double s = mrb_as_float(mrb, start), d = mrb_as_float(mrb, step);
    for (uint32_t i = 0; i < n; i++) {
      double v = s + d * (double)i;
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

/* c = a (op) b between two arrays, broadcast by NumPy's rules. */
static mrb_value binop_nn(mrb_state *mrb, mrb_value self, mrb_value other, uint32_t op,
                          const char *label) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_rt_buffer *b = gpu_rt_buffer_get(mrb, other);
  uint32_t as[GPU_RT_MAX_DIMS], bs[GPU_RT_MAX_DIMS], os[GPU_RT_MAX_DIMS];
  uint32_t an = gpu_rt_buffer_ndim(mrb, a), bn = gpu_rt_buffer_ndim(mrb, b);
  gpu_rt_buffer_shape(mrb, a, as);
  gpu_rt_buffer_shape(mrb, b, bs);

  /* Shapes are aligned at their last dimension. Two extents fit when they
   * are equal or one of them is 1. */
  uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) {
      mrb_raisef(mrb, shape_error(mrb), "shapes %v and %v do not broadcast (%s)",
                 shape_str(mrb, an, as), shape_str(mrb, bn, bs), label);
    }
    os[on - k] = ea == 1 ? eb : ea;
  }

  gpu_rt_dtype adt = gpu_rt_buffer_dtype(mrb, a), bdt = gpu_rt_buffer_dtype(mrb, b);
  gpu_rt_dtype out = promote(adt, bdt);
  /* The class of the operand that already has the result's dtype, so that a
   * subclass (and GPU::SComplex) keeps its class. */
  struct RClass *klass = out == adt ? mrb_obj_class(mrb, self)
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
  ElementwisePush push = {0};
  gpu_rt_dtype out = adt;

  if (adt != GPU_RT_DTYPE_FLOAT32 && mrb_integer_p(scalar)) {
    /* Integer arithmetic runs in 32 bits and the store keeps the low bits. */
    mrb_int v = mrb_integer(scalar);
    if ((int64_t)v < INT32_MIN || (int64_t)v > INT32_MAX) {
      mrb_raisef(mrb, E_RANGE_ERROR, "integer scalar %i does not fit in 32 bits", v);
    }
    push.scalar = (uint32_t)(int32_t)v;
  } else {
    float f = (float)mrb_as_float(mrb, scalar);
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
  if (mrb_integer_p(o) || mrb_float_p(o)) return binop_scalar(mrb, self, o, op, label);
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

  uint64_t known = 1;
  for (uint32_t d = 0; d < ndim; d++) if ((int)d != infer) known *= shape[d];
  mrb_bool fits;
  if (infer >= 0) {
    fits = known != 0 && n % known == 0;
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
 * RangeError, as in Numo. A Range may be empty. */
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
    if (mrb_integer_p(ix)) {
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
        if (end >= 0 && !RANGE_EXCL(r)) end++;    /* `end` is exclusive from here */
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
 * Spectral transform (runs on GPU)
 *
 * Radix-2 Cooley-Tukey. A length-k complex spectrum lives in a buffer of
 * 2k floats, interleaved (re, im) -- that is what GPU::SComplex wraps.
 * ========================================================================= */

/* #rfft -> GPU::SComplex, the n-point DFT of this real array.
 *
 * Dispatches once to permute real -> complex into bit-reversed order, then
 * once per butterfly pass (log2(n) of them). The passes are recorded into the
 * same batch with a memory barrier between them, so the whole transform is
 * one submit. Nothing is copied to the host. */
static mrb_value narray_rfft(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  if (gpu_rt_buffer_ndim(mrb, a) != 1) {
    mrb_raisef(mrb, shape_error(mrb),
      "rfft works on one-dimensional arrays, got shape %v; "
      "fft2 for two-dimensional arrays comes later (mruby-gpu-narray#14)",
      buffer_shape_str(mrb, a));
  }
  uint32_t n = narray_len(mrb, a);
  if (n < 2 || (n & (n - 1)) != 0) {
    mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
      "rfft needs a power-of-two length >= 2, got %d", (int)n);
  }
  ensure_pipeline(mrb, PIPE_FFT_BITREV);
  ensure_pipeline(mrb, PIPE_FFT_STAGE);

  uint32_t log2n = 0;
  while ((1u << log2n) < n) log2n++;

  /* Wrapped up front: each of the log2(n) dispatches below can raise, and the
   * GC can only free a buffer it owns. */
  uint32_t floats = 2 * n;
  mrb_value result = narray_create(mrb, gpu_class(mrb, "SComplex"), GPU_RT_DTYPE_FLOAT32, 1, &floats);
  gpu_rt_buffer *x = gpu_rt_buffer_get(mrb, result);

  gpu_rt_buffer *bitrev_bufs[2] = {a, x};
  struct { uint32_t n, log2n; } bitrev_push = {n, log2n};
  dispatch_compute(mrb, PIPE_FFT_BITREV, NULL, bitrev_bufs, 2,
                   &bitrev_push, sizeof(bitrev_push), (n + 255) / 256, 1, 1);

  gpu_rt_buffer *stage_bufs[1] = {x};
  uint32_t groups = (n / 2 + 255) / 256;
  for (uint32_t h = 1; h < n; h <<= 1) {
    struct { uint32_t n, h; } stage_push = {n, h};
    dispatch_compute(mrb, PIPE_FFT_STAGE, NULL, stage_bufs, 1,
                     &stage_push, sizeof(stage_push), groups, 1, 1);
  }

  return result;
}

/* Shared by GPU::SComplex#magnitude and #power_spectrum.
 * `count` defaults to half the spectrum -- the non-redundant bins of a
 * real-input transform. */
static mrb_value complex_reduce(mrb_state *mrb, mrb_value self, uint32_t square) {
  mrb_int count = -1;
  mrb_get_args(mrb, "|i", &count);
  gpu_rt_buffer *x = gpu_rt_buffer_get(mrb, self);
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
  mrb_define_method(mrb, sfloat, "rfft", narray_rfft, MRB_ARGS_NONE());

  /* Interleaved (re, im) FP32 spectrum. The Ruby side (mrblib) adjusts the
   * inherited size / to_a / head for the two-floats-per-point layout. */
  struct RClass *scomplex = mrb_define_class_under(mrb, gpu, "SComplex", narray);
  MRB_SET_INSTANCE_TT(scomplex, MRB_TT_CDATA);
  mrb_define_method(mrb, scomplex, "magnitude", complex_magnitude, MRB_ARGS_OPT(1));
  mrb_define_method(mrb, scomplex, "power_spectrum",
                    complex_power_spectrum, MRB_ARGS_OPT(1));
}

/* mruby runs gem finals in reverse dependency order, so this runs before
 * mruby-gpu-runtime's final, which drops the batch and tears the device down. */
void mrb_mruby_gpu_narray_gem_final(mrb_state *mrb) {
  narray_destroy_pipelines(mrb);
}
