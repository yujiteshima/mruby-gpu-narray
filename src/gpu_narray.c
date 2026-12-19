/* gpu_narray.c -- the mruby binding of mruby-gpu-narray: a Numo-like
 * N-dimensional array on the GPU.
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
 * What an operation does is the core's (src/core/, gpu_narray_core.h): its
 * checks and their messages, the dispatches, the transforms. What is here
 * needs mruby: reading the arguments (nested Arrays, Ranges, Integers too
 * large for 64 bits), choosing the class of a result, wrapping its buffer,
 * and raising what the core reports, with gpu_mrb_raise_last().
 *
 * The core may create buffers, and the runtime's core may then run a GC to
 * make room. gpu_mrb_collect_for() names the state it runs on, before every
 * call of the core that may create one. The arrays passed to the core are
 * `self` and the method's arguments, which the GC sees.
 *
 * GPU::NArray#save_npy and GPU::NArray.load_npy are in gpu_narray_npy.c.
 */
#include "narray_internal.h"
#include <mruby/numeric.h>
#include <mruby/range.h>

/* =========================================================================
 * Dtypes, classes and shapes
 *
 * An array is a runtime buffer wrapped in the class of its dtype. Its dtype
 * and its shape are the buffer's, and whether it is complex is the buffer's
 * tag (GPU_NA_TAG_COMPLEX), so nothing about an array is stored on the Ruby
 * side, and a buffer that another gem creates and wraps is a full array.
 * ========================================================================= */

static const char *const dtype_class_names[GPU_CORE_DTYPE_COUNT] = {
  [GPU_CORE_DTYPE_FLOAT32] = "SFloat",
  [GPU_CORE_DTYPE_UINT8]   = "UInt8",
  [GPU_CORE_DTYPE_UINT16]  = "UInt16",
  [GPU_CORE_DTYPE_INT32]   = "Int32",
};

static struct RClass *gpu_class(mrb_state *mrb, const char *name) {
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), name);
}

static struct RClass *dtype_class(mrb_state *mrb, long dtype) {
  return gpu_class(mrb, dtype_class_names[dtype]);
}

/* The dtype that a class creates: its own if it is one of the four dtype
 * classes, or that of the one it descends from. GPU::NArray and GPU::SComplex
 * create nothing. */
static long class_dtype(mrb_state *mrb, struct RClass *klass) {
  for (long d = 0; d < GPU_CORE_DTYPE_COUNT; d++) {
    struct RClass *dc = dtype_class(mrb, d);
    for (struct RClass *c = klass; c; c = c->super) {
      if (c == dc) return d;
    }
  }
  mrb_raisef(mrb, E_TYPE_ERROR,
    "%C has no dtype: use GPU::SFloat, GPU::UInt8, GPU::UInt16 or GPU::Int32", klass);
  return GPU_CORE_DTYPE_FLOAT32; /* unreachable */
}

static struct RClass *shape_error(mrb_state *mrb) {
  return gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE);
}

/* "[480, 640]", for the messages that print a Ruby value too. */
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

/* Element count: the core refuses a buffer from another gem that holds more
 * than an array can. */
static uint32_t narray_len(mrb_state *mrb, gpu_rt_buffer *buf) {
  int64_t n = gpu_na_count(buf);
  if (n < 0) gpu_mrb_raise_last(mrb);
  return (uint32_t)n;
}

/* The array that the core made, as an object of `klass`, or the core's
 * failure raised. Nothing may raise between the core's return and this: the
 * buffer is the GC's once it is wrapped. */
static mrb_value wrap(mrb_state *mrb, struct RClass *klass, gpu_core_buffer *buf) {
  if (!buf) gpu_mrb_raise_last(mrb);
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
static mrb_value element_value(mrb_state *mrb, long dtype, mrb_value v) {
  if (!big_integer_p(mrb, v)) return v;
  if (dtype == GPU_CORE_DTYPE_FLOAT32) return mrb_float_value(mrb, (mrb_float)number_to_double(mrb, v));
  return big_integer_low_bits(mrb, v);
}

/* Read a shape from method arguments: Integers, or one Array of Integers.
 * `infer`, if not NULL, receives the index of the one extent given as nil or
 * -1 (reshape), or -1 when there is none; that extent is -1 in `shape`. */
static long shape_from_args(mrb_state *mrb, const mrb_value *argv, mrb_int argc,
                            int64_t shape[GPU_CORE_MAX_DIMS], int *infer) {
  if (argc == 1 && mrb_array_p(argv[0])) {
    argc = RARRAY_LEN(argv[0]);
    argv = RARRAY_PTR(argv[0]);
  }
  if (gpu_na_check_ndim((int64_t)argc) != 0) gpu_mrb_raise_last(mrb);
  if (infer) *infer = -1;
  for (mrb_int d = 0; d < argc; d++) {
    if (infer && (mrb_nil_p(argv[d]) || (mrb_integer_p(argv[d]) && mrb_integer(argv[d]) == -1))) {
      if (*infer >= 0) mrb_raise(mrb, shape_error(mrb), "only one extent of a shape can be inferred");
      *infer = (int)d;
      shape[d] = -1;
      continue;
    }
    if (big_integer_p(mrb, argv[d])) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "array size %v is outside 0 .. %i", argv[d], (mrb_int)UINT32_MAX);
    }
    if (!mrb_integer_p(argv[d])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "an extent must be an Integer, got %C", mrb_obj_class(mrb, argv[d]));
    }
    shape[d] = (int64_t)mrb_integer(argv[d]);
    if (gpu_na_check_extent(shape[d]) != 0) gpu_mrb_raise_last(mrb);
  }
  return (long)argc;
}

/* =========================================================================
 * Host values <-> elements
 *
 * Into an integer array, an Integer wraps around (the low bits are kept),
 * and a Float is truncated toward zero and saturated to the dtype's range,
 * with NaN as 0: the same rule as the cast shader. The core stores and
 * reads; this turns Ruby numbers into its integers and doubles.
 * ========================================================================= */

static void check_number(mrb_state *mrb, mrb_value v) {
  if (!mrb_integer_p(v) && !mrb_float_p(v) && !big_integer_p(mrb, v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "an element must be an Integer or a Float, got %C",
               mrb_obj_class(mrb, v));
  }
}

/* Does not raise: `v` has passed check_number and element_value. */
static void elem_set(long dtype, void *m, uint32_t i, mrb_value v) {
  if (mrb_integer_p(v)) gpu_na_store_int(m, dtype, i, (int64_t)mrb_integer(v));
  else gpu_na_store_float(m, dtype, i, (double)mrb_float(v));
}

static mrb_value elem_get(mrb_state *mrb, long dtype, const void *m, uint32_t i) {
  if (dtype == GPU_CORE_DTYPE_FLOAT32) return mrb_float_value(mrb, (mrb_float)gpu_na_load_float(m, dtype, i));
  return mrb_int_value(mrb, (mrb_int)gpu_na_load_int(m, dtype, i));
}

/* =========================================================================
 * Class methods: new / cast
 * ========================================================================= */

/* GPU::SFloat.new(480, 640) or .new([480, 640]) -> uninitialized array of
 * that shape (like Numo::SFloat.new). */
static mrb_value narray_s_new(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  long dtype = class_dtype(mrb, mrb_class_ptr(self));
  int64_t shape[GPU_CORE_MAX_DIMS];
  long ndim = shape_from_args(mrb, argv, argc, shape, NULL);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, mrb_class_ptr(self), gpu_na_create(dtype, ndim, shape));
}

/* Walk a nested Array whose shape is `shape`. Checks that every level has
 * the extent of its dimension and that the leaves are numbers, and sets
 * *big if one of them is a big Integer; with `m` not NULL it stores them
 * instead, in row-major order from *pos, and then nothing can raise. */
static void nested_walk(mrb_state *mrb, mrb_value ary, uint32_t dim, uint32_t ndim,
                        const uint32_t *shape, long dtype, void *m, uint32_t *pos,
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
        "the nested Array is not rectangular, or has more than %d dimensions", GPU_CORE_MAX_DIMS);
    } else {
      check_number(mrb, e);
      if (big_integer_p(mrb, e)) *big = TRUE;
    }
  }
}

/* A copy of a nested Array that nested_walk has checked, with every leaf as
 * element_value gives it. Only made when a leaf is a big Integer. */
static mrb_value nested_element_values(mrb_state *mrb, mrb_value ary, uint32_t dim, uint32_t ndim,
                                       long dtype) {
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
  long dtype = complex_out ? GPU_CORE_DTYPE_FLOAT32 : class_dtype(mrb, klass);
  /* The shape is read along the first element of each level. Zeroed: the
   * caller has checked that `ary` is an Array, which the compiler cannot see. */
  uint32_t shape[GPU_CORE_MAX_DIMS] = { 0 }, ndim = 0;
  mrb_value level = ary;
  while (mrb_array_p(level) && ndim < GPU_CORE_MAX_DIMS) {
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

  int64_t extents[GPU_CORE_MAX_DIMS];
  for (uint32_t d = 0; d < ndim; d++) extents[d] = shape[d];
  gpu_mrb_collect_for(mrb);
  /* A complex array of shape S is made from S, and gets the part dimension
   * and its tag from the core. */
  mrb_value result = wrap(mrb, klass, complex_out ? gpu_na_create_complex((long)ndim - 1, extents)
                                                  : gpu_na_create(dtype, (long)ndim, extents));
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, result);
  if (narray_len(mrb, buf) > 0) {
    void *m = gpu_rt_buffer_map(mrb, buf);
    nested_walk(mrb, ary, 0, ndim, shape, dtype, m, &pos, &big);
    gpu_rt_buffer_unmap(mrb, buf);
  }
  return result;
}

/* GPU::SFloat.cast(narray): always a new array, also when the dtype is
 * already this one. */
static mrb_value cast_from_narray(mrb_state *mrb, struct RClass *klass, mrb_value src) {
  long dtype = class_dtype(mrb, klass);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, src);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, klass, gpu_na_cast(a, dtype));
}

/* GPU::SFloat.cast([[1, 2], [3, 4]]) -> array copied from a (nested) Ruby
 * Array of Integers and Floats.
 * GPU::SFloat.cast(narray) -> a new array of this dtype with the elements of
 * another array, converted on the GPU. */
static mrb_bool scomplex_class_p(mrb_state *mrb, struct RClass *klass) {
  struct RClass *sc = gpu_class(mrb, "SComplex");
  for (struct RClass *c = klass; c; c = c->super) {
    if (c == sc) return TRUE;
  }
  return FALSE;
}

static mrb_value narray_s_cast(mrb_state *mrb, mrb_value self) {
  mrb_value obj;
  mrb_get_args(mrb, "o", &obj);
  if (mrb_array_p(obj)) return cast_from_array(mrb, mrb_class_ptr(self), obj);
  if (gpu_rt_buffer_check(mrb, obj)) return cast_from_narray(mrb, mrb_class_ptr(self), obj);
  mrb_raisef(mrb, E_TYPE_ERROR, "cast expects an Array or a GPU::NArray, got %C",
             mrb_obj_class(mrb, obj));
  return mrb_nil_value(); /* unreachable */
}

/* GPU::SFloat.frombuffer(bytes, count: -1, offset: 0) -> 1-D array copied
 * from a binary String in host byte order. Works on every dtype class and
 * GPU::SComplex (8 bytes per complex element). */
static mrb_value narray_s_frombuffer(mrb_state *mrb, mrb_value self) {
  mrb_sym kw_names[2] = { mrb_intern_lit(mrb, "count"), mrb_intern_lit(mrb, "offset") };
  mrb_value kw_values[2];
  const mrb_kwargs kwargs = { 2, 0, kw_names, kw_values, NULL };
  mrb_value bytes;
  mrb_get_args(mrb, "o:", &bytes, &kwargs);

  struct RClass *klass = mrb_class_ptr(self);
  mrb_bool complex_out = scomplex_class_p(mrb, klass);
  long dtype = complex_out ? GPU_CORE_DTYPE_FLOAT32 : class_dtype(mrb, klass);
  if (!mrb_string_p(bytes)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "frombuffer expects a String, got %C",
               mrb_obj_class(mrb, bytes));
  }

  int64_t count = -1;
  if (!mrb_undef_p(kw_values[0])) {
    mrb_value cv = kw_values[0];
    if (big_integer_p(mrb, cv)) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "frombuffer: count %v is outside -1 .. %i",
                 cv, (mrb_int)UINT32_MAX);
    }
    if (!mrb_integer_p(cv)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "count must be an Integer, got %C",
                 mrb_obj_class(mrb, cv));
    }
    count = (int64_t)mrb_integer(cv);
  }

  int64_t offset = 0;
  if (!mrb_undef_p(kw_values[1])) {
    mrb_value ov = kw_values[1];
    if (big_integer_p(mrb, ov)) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "frombuffer: offset %v exceeds buffer size %i",
                 ov, (mrb_int)RSTRING_LEN(bytes));
    }
    if (!mrb_integer_p(ov)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "offset must be an Integer, got %C",
                 mrb_obj_class(mrb, ov));
    }
    offset = (int64_t)mrb_integer(ov);
  }

  gpu_mrb_collect_for(mrb);
  return wrap(mrb, klass,
              gpu_na_frombuffer(dtype, complex_out ? 1 : 0,
                                RSTRING_PTR(bytes), (size_t)RSTRING_LEN(bytes),
                                count, offset));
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

static mrb_value to_a_level(mrb_state *mrb, long dtype, const void *m, uint32_t dim,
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
    return to_a_level(mrb, gpu_core_buffer_dtype(buf), NULL, 0, ndim, shape, &pos);
  }
  const void *m = gpu_rt_buffer_map(mrb, buf);
  mrb_value ary = to_a_level(mrb, gpu_core_buffer_dtype(buf), m, 0, ndim, shape, &pos);
  gpu_rt_buffer_unmap(mrb, buf);
  return ary;
}

/* #head(k) -> flat Ruby Array of the first k elements in row-major order
 * (debugging aid) */
static mrb_value narray_head(mrb_state *mrb, mrb_value self) {
  mrb_int k;
  mrb_get_args(mrb, "i", &k);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  long dtype = gpu_core_buffer_dtype(buf);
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
  long dtype = gpu_core_buffer_dtype(buf);
  if (narray_len(mrb, buf) == 0) return self;
  /* Everything that can raise comes before the core writes. Integers on an
   * integer array are added modulo 2**32, so the low bits of a big one do. */
  long st;
  if (dtype != GPU_CORE_DTYPE_FLOAT32 && !mrb_float_p(start) && !mrb_float_p(step)) {
    start = element_value(mrb, dtype, start);
    step  = element_value(mrb, dtype, step);
    st = gpu_na_seq_int(buf, (int64_t)mrb_integer(start), (int64_t)mrb_integer(step));
  } else {
    double fs = number_to_double(mrb, start), fd = number_to_double(mrb, step);
    st = gpu_na_seq_float(buf, fs, fd);
  }
  if (st != 0) gpu_mrb_raise_last(mrb);
  return self;
}

/* #fill(value) -> self, every element set to value (host write) */
static mrb_value narray_fill(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  check_number(mrb, v);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  long dtype = gpu_core_buffer_dtype(buf);
  if (narray_len(mrb, buf) == 0) return self;
  v = element_value(mrb, dtype, v);
  long st = mrb_integer_p(v) ? gpu_na_fill_int(buf, (int64_t)mrb_integer(v))
                             : gpu_na_fill_float(buf, (double)mrb_float(v));
  if (st != 0) gpu_mrb_raise_last(mrb);
  return self;
}

/* =========================================================================
 * Element-wise operations (run on the GPU)
 * ========================================================================= */

/* c = a (op) b between two arrays, broadcast by NumPy's rules. The result
 * has the class of the operand that already has its dtype, so that a
 * subclass keeps its class; a complex result, the class of the complex
 * operand. */
static mrb_value binop_nn(mrb_state *mrb, mrb_value self, mrb_value other, long op) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_rt_buffer *b = gpu_rt_buffer_get(mrb, other);
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer *c = gpu_na_binop(op, a, b);
  if (!c) gpu_mrb_raise_last(mrb);
  /* The dtype of the result is that of one of the operands. */
  mrb_bool self_class = gpu_na_is_complex(a) ||
    (!gpu_na_is_complex(b) && gpu_core_buffer_dtype(c) == gpu_core_buffer_dtype(a));
  return gpu_rt_buffer_wrap(mrb, mrb_obj_class(mrb, self_class ? self : other), c);
}

/* b = a (op) scalar. An Integer keeps an integer array's dtype; a Float
 * makes the result float32. */
static mrb_value binop_scalar(mrb_state *mrb, mrb_value self, mrb_value scalar, long op) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  long adt = gpu_core_buffer_dtype(a);
  gpu_core_buffer *c;
  struct RClass *klass;
  if (adt != GPU_CORE_DTYPE_FLOAT32 && !mrb_float_p(scalar)) {
    /* Integer arithmetic runs in 32 bits, and the core refuses what does not
     * fit; it never sees an Integer too large for 64 bits. */
    if (big_integer_p(mrb, scalar)) {
      mrb_raisef(mrb, E_RANGE_ERROR, "integer scalar %v does not fit in 32 bits", scalar);
    }
    klass = mrb_obj_class(mrb, self);
    gpu_mrb_collect_for(mrb);
    c = gpu_na_binop_int(op, a, (int64_t)mrb_integer(scalar));
  } else {
    klass = adt == GPU_CORE_DTYPE_FLOAT32 ? mrb_obj_class(mrb, self)
                                          : dtype_class(mrb, GPU_CORE_DTYPE_FLOAT32);
    double f = number_to_double(mrb, scalar);
    gpu_mrb_collect_for(mrb);
    c = gpu_na_binop_float(op, a, f);
  }
  return wrap(mrb, klass, c);
}

static mrb_value binop(mrb_state *mrb, mrb_value self, long op, const char *sym) {
  mrb_value o;
  mrb_get_args(mrb, "o", &o);
  if (gpu_rt_buffer_check(mrb, o)) return binop_nn(mrb, self, o, op);
  if (mrb_integer_p(o) || mrb_float_p(o) || big_integer_p(mrb, o)) {
    return binop_scalar(mrb, self, o, op);
  }
  mrb_raisef(mrb, E_TYPE_ERROR,
    "GPU::NArray#%s expects an NArray or a Numeric on the right "
    "(write `narray %s scalar`, not `scalar %s narray`); got %s",
    sym, sym, sym, mrb_obj_classname(mrb, o));
  return mrb_nil_value(); /* unreachable */
}

static mrb_value narray_add(mrb_state *mrb, mrb_value self) { return binop(mrb, self, GPU_NA_ADD, "+"); }
static mrb_value narray_sub(mrb_state *mrb, mrb_value self) { return binop(mrb, self, GPU_NA_SUB, "-"); }
static mrb_value narray_mul(mrb_state *mrb, mrb_value self) { return binop(mrb, self, GPU_NA_MUL, "*"); }
static mrb_value narray_div(mrb_state *mrb, mrb_value self) { return binop(mrb, self, GPU_NA_DIV, "/"); }

/* #-@ -> negation, as a * -1. On the unsigned dtypes it wraps around, like
 * every integer operation: -GPU::UInt8[1] is [255]. */
static mrb_value narray_neg(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, mrb_obj_class(mrb, self), gpu_na_neg(a));
}

/* =========================================================================
 * Copies: reshape and slicing (cast is with the class methods)
 * ========================================================================= */

/* #reshape(2, 3), #reshape([2, 3]) -> a new array with the same elements in
 * row-major order (a copy on the GPU, not a view). One extent may be nil
 * (Numo) or -1 (NumPy), and is then inferred. */
static mrb_value narray_reshape(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  int64_t shape[GPU_CORE_MAX_DIMS];
  int infer;
  long ndim = shape_from_args(mrb, argv, argc, shape, &infer);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, mrb_obj_class(mrb, self), gpu_na_reshape(a, ndim, shape));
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
 * the whole dimension also when it is empty. The indices are checked in
 * order, the core checking each after it is read, so that the first wrong
 * one is the one reported. */
static void read_slice_indices(mrb_state *mrb, gpu_rt_buffer *a,
                               const mrb_value *argv, mrb_int argc,
                               int64_t kind[GPU_CORE_MAX_DIMS],
                               int64_t begin[GPU_CORE_MAX_DIMS],
                               int64_t end[GPU_CORE_MAX_DIMS],
                               mrb_bool *element_out) {
  if (gpu_na_check_index_count(a, (long)argc) != 0) gpu_mrb_raise_last(mrb);

  mrb_bool element = TRUE;   /* every index is an Integer */
  for (mrb_int d = 0; d < argc; d++) {
    mrb_value ix = argv[d];
    begin[d] = end[d] = 0;
    if (big_integer_p(mrb, ix)) {                 /* too large for any dimension */
      mrb_raisef(mrb, E_INDEX_ERROR, "index %v is out of range for dimension %i of shape %v",
                 ix, (mrb_int)d, buffer_shape_str(mrb, a));
    } else if (mrb_integer_p(ix)) {
      kind[d] = GPU_NA_INDEX_INT;
      begin[d] = (int64_t)mrb_integer(ix);
    } else if (mrb_true_p(ix)) {
      kind[d] = GPU_NA_INDEX_ALL;
      element = FALSE;
    } else if (mrb_range_p(ix)) {
      struct RRange *r = mrb_range_ptr(mrb, ix);
      mrb_value rb = RANGE_BEG(r), re = RANGE_END(r);
      if (big_integer_p(mrb, rb) || big_integer_p(mrb, re)) {
        mrb_raisef(mrb, E_RANGE_ERROR, "range %v is out of range for dimension %i of shape %v",
                   ix, (mrb_int)d, buffer_shape_str(mrb, a));
      }
      if ((!mrb_nil_p(rb) && !mrb_integer_p(rb)) || (!mrb_nil_p(re) && !mrb_integer_p(re))) {
        mrb_raisef(mrb, E_TYPE_ERROR, "a Range index needs Integer ends, got %v", ix);
      }
      kind[d] = GPU_NA_INDEX_RANGE | (RANGE_EXCL(r) ? GPU_NA_RANGE_EXCL : 0) |
                (mrb_nil_p(rb) ? GPU_NA_RANGE_NO_BEGIN : 0) | (mrb_nil_p(re) ? GPU_NA_RANGE_NO_END : 0);
      if (!mrb_nil_p(rb)) begin[d] = (int64_t)mrb_integer(rb);
      if (!mrb_nil_p(re)) end[d] = (int64_t)mrb_integer(re);
      element = FALSE;
    } else {
      mrb_raisef(mrb, E_TYPE_ERROR, "an index must be an Integer, a Range or true, got %C",
                 mrb_obj_class(mrb, ix));
    }
    if (gpu_na_check_index(a, (long)d, kind[d], begin[d], end[d]) != 0) gpu_mrb_raise_last(mrb);
  }
  *element_out = element;
}

static mrb_value narray_aref(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);

  int64_t kind[GPU_CORE_MAX_DIMS], begin[GPU_CORE_MAX_DIMS], end[GPU_CORE_MAX_DIMS];
  mrb_bool element = TRUE;
  read_slice_indices(mrb, a, argv, argc, kind, begin, end, &element);

  if (element) {                                  /* one element, read on the host */
    int64_t at = gpu_na_element_index(a, (long)argc, begin);
    if (at < 0) gpu_mrb_raise_last(mrb);
    const void *m = gpu_rt_buffer_map(mrb, a);
    mrb_value v = elem_get(mrb, gpu_core_buffer_dtype(a), m, (uint32_t)at);
    gpu_rt_buffer_unmap(mrb, a);
    return v;
  }
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, mrb_obj_class(mrb, self), gpu_na_slice(a, (long)argc, kind, begin, end));
}

/* #[]= assigns a scalar (Numeric), a broadcast-compatible real GPU::NArray,
 * or a nested Array into an element or slice selected by the same indices as
 * #[]. Returns the assigned value. */
static mrb_value narray_aset(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv; mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  if (argc < 1) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "wrong number of arguments (given 0, expected 1+)");
  }
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_int nidx = argc - 1;
  mrb_value rhs = argv[nidx];

  int64_t kind[GPU_CORE_MAX_DIMS], begin[GPU_CORE_MAX_DIMS], end[GPU_CORE_MAX_DIMS];
  mrb_bool element = TRUE;
  read_slice_indices(mrb, a, argv, nidx, kind, begin, end, &element);

  long dtype = gpu_core_buffer_dtype(a);
  long st = 0;
  if (element) {
    check_number(mrb, rhs);
    mrb_value v = element_value(mrb, dtype, rhs);
    st = mrb_integer_p(v)
      ? gpu_na_slice_assign_int(a, (long)nidx, kind, begin, end, (int64_t)mrb_integer(v))
      : gpu_na_slice_assign_float(a, (long)nidx, kind, begin, end, (double)mrb_float(v));
  } else if (gpu_rt_buffer_check(mrb, rhs)) {
    st = gpu_na_slice_assign_buffer(a, (long)nidx, kind, begin, end, gpu_rt_buffer_get(mrb, rhs));
  } else if (mrb_array_p(rhs)) {
    if (gpu_na_is_complex(a)) {
      mrb_raise(mrb, E_TYPE_ERROR, "a GPU::SComplex cannot be assigned to a slice yet");
    }
    mrb_value tmp = cast_from_array(mrb, mrb_obj_class(mrb, self), rhs);
    st = gpu_na_slice_assign_buffer(a, (long)nidx, kind, begin, end, gpu_rt_buffer_get(mrb, tmp));
  } else if (mrb_integer_p(rhs) || mrb_float_p(rhs) || big_integer_p(mrb, rhs)) {
    mrb_value v = element_value(mrb, dtype, rhs);
    st = mrb_integer_p(v)
      ? gpu_na_slice_assign_int(a, (long)nidx, kind, begin, end, (int64_t)mrb_integer(v))
      : gpu_na_slice_assign_float(a, (long)nidx, kind, begin, end, (double)mrb_float(v));
  } else {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "value must be a Numeric, an Array or a GPU::NArray, got %C",
               mrb_obj_class(mrb, rhs));
  }
  if (st != 0) gpu_mrb_raise_last(mrb);
  return rhs;
}

/* #sum, #mean, #max, #min, #argmax and #argmin, each with the keyword
 * axis: (gpu_narray_core.h, "Reductions").
 *
 * Without an axis, over every element: a Float or an Integer, as
 * gpu_na_reduce_all says. An integer sum too large for mrb_int is a Float.
 * With an Integer axis (negative counts from the end), an array of the
 * shape without it, but for a one-dimensional array, which gives what no
 * axis gives, as NumPy gives a scalar there. */
static mrb_value reduce_method(mrb_state *mrb, mrb_value self, long op) {
  mrb_sym kw_names[1] = { mrb_intern_lit(mrb, "axis") };
  mrb_value kw_values[1];
  const mrb_kwargs kwargs = { 1, 0, kw_names, kw_values, NULL };
  mrb_get_args(mrb, ":", &kwargs);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_value axis = kw_values[0];

  int all = mrb_undef_p(axis) || mrb_nil_p(axis);
  if (!all) {
    const long ndim = gpu_core_buffer_ndim(a) - (gpu_na_is_complex(a) ? 1 : 0);
    if (big_integer_p(mrb, axis)) {
      mrb_raisef(mrb, E_INDEX_ERROR, "axis %v is out of bounds for an array of %i dimension%s",
                 axis, (mrb_int)ndim, ndim == 1 ? "" : "s");
    }
    if (!mrb_integer_p(axis)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "axis must be an Integer or nil, got %C", mrb_obj_class(mrb, axis));
    }
    const mrb_int k = mrb_integer(axis);
    /* A one-dimensional array along its axis gives what no axis gives; the
     * core reports any other axis of it, before it records anything. */
    all = ndim == 1 && (k == 0 || k == -1);
    if (!all) {
      gpu_mrb_collect_for(mrb);
      gpu_core_buffer *r = gpu_na_reduce(a, op, (long)k);
      if (!r) gpu_mrb_raise_last(mrb);
      /* The receiver's class when the dtype stays, as for arithmetic. */
      const long dtype = gpu_core_buffer_dtype(r);
      struct RClass *klass = dtype == gpu_core_buffer_dtype(a) ? mrb_obj_class(mrb, self)
                                                               : dtype_class(mrb, dtype);
      return wrap(mrb, klass, r);
    }
  }

  gpu_mrb_collect_for(mrb);
  double f;
  int64_t i;
  const long kind = gpu_na_reduce_all(a, op, &f, &i);
  if (kind < 0) gpu_mrb_raise_last(mrb);
  if (kind == 0) return mrb_float_value(mrb, (mrb_float)f);
  return (i >= (int64_t)MRB_INT_MIN && i <= (int64_t)MRB_INT_MAX)
    ? mrb_int_value(mrb, (mrb_int)i) : mrb_float_value(mrb, (mrb_float)i);
}

static mrb_value narray_sum(mrb_state *mrb, mrb_value self)    { return reduce_method(mrb, self, GPU_NA_REDUCE_SUM); }
static mrb_value narray_mean(mrb_state *mrb, mrb_value self)   { return reduce_method(mrb, self, GPU_NA_REDUCE_MEAN); }
static mrb_value narray_max(mrb_state *mrb, mrb_value self)    { return reduce_method(mrb, self, GPU_NA_REDUCE_MAX); }
static mrb_value narray_min(mrb_state *mrb, mrb_value self)    { return reduce_method(mrb, self, GPU_NA_REDUCE_MIN); }
static mrb_value narray_argmax(mrb_state *mrb, mrb_value self) { return reduce_method(mrb, self, GPU_NA_REDUCE_ARGMAX); }
static mrb_value narray_argmin(mrb_state *mrb, mrb_value self) { return reduce_method(mrb, self, GPU_NA_REDUCE_ARGMIN); }

/* The coordinates of one index, as an Array of Integers. `dims` is the
 * shape as given, for a message. */
static mrb_value unravel_one(mrb_state *mrb, mrb_value index, long n, const int64_t *shape,
                             mrb_value dims) {
  if (big_integer_p(mrb, index)) {
    mrb_raisef(mrb, E_INDEX_ERROR, "index %v is out of bounds for an array of shape %v",
               index, dims);
  }
  if (!mrb_integer_p(index)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "unravel_index needs Integer indices, got %C",
               mrb_obj_class(mrb, index));
  }
  int64_t out[GPU_NA_UNRAVEL_MAX_DIMS];
  if (gpu_na_unravel_index((int64_t)mrb_integer(index), n, shape, out) != 0) gpu_mrb_raise_last(mrb);
  mrb_value coords = mrb_ary_new_capa(mrb, (mrb_int)n);
  for (long d = 0; d < n; d++) mrb_ary_push(mrb, coords, mrb_int_value(mrb, (mrb_int)out[d]));
  return coords;
}

/* unravel_index for an index or an Array of them, nested as deep as it
 * goes: for an Array, one Array per dimension, nested as the indices are. */
static mrb_value unravel_any(mrb_state *mrb, mrb_value indices, long n, const int64_t *shape,
                             mrb_value dims) {
  if (!mrb_array_p(indices)) return unravel_one(mrb, indices, n, shape, dims);
  const mrb_int count = RARRAY_LEN(indices);
  mrb_value per_index = mrb_ary_new_capa(mrb, count);
  mrb_value result = mrb_ary_new_capa(mrb, (mrb_int)n);
  /* What each step makes is held by per_index or result. */
  const int arena = mrb_gc_arena_save(mrb);
  for (mrb_int k = 0; k < count; k++) {
    mrb_ary_push(mrb, per_index, unravel_any(mrb, mrb_ary_entry(indices, k), n, shape, dims));
    mrb_gc_arena_restore(mrb, arena);
  }
  for (long d = 0; d < n; d++) {
    mrb_value part = mrb_ary_new_capa(mrb, count);
    mrb_ary_push(mrb, result, part);
    for (mrb_int k = 0; k < count; k++) {
      mrb_ary_push(mrb, part, mrb_ary_entry(mrb_ary_entry(per_index, k), (mrb_int)d));
    }
    mrb_gc_arena_restore(mrb, arena);
  }
  return result;
}

/* GPU.unravel_index(indices, shape) -> the coordinates of a flat index in an
 * array of `shape` (row-major), as numpy.unravel_index: an Array of one
 * Integer per dimension, or for an Array of indices, an Array of one Array
 * per dimension. `shape` is an Array of Integers, or one Integer. */
static mrb_value gpu_s_unravel_index(mrb_state *mrb, mrb_value self) {
  mrb_value indices, shape_v;
  mrb_get_args(mrb, "oo", &indices, &shape_v);
  (void)self;
  const mrb_value *dims = &shape_v;
  mrb_int n = 1;
  if (mrb_array_p(shape_v)) {
    dims = RARRAY_PTR(shape_v);
    n = RARRAY_LEN(shape_v);
  }
  if (n > GPU_NA_UNRAVEL_MAX_DIMS) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "unravel_index takes 0 to %d extents, got %i",
               GPU_NA_UNRAVEL_MAX_DIMS, n);
  }
  int64_t shape[GPU_NA_UNRAVEL_MAX_DIMS];
  for (mrb_int d = 0; d < n; d++) {
    if (big_integer_p(mrb, dims[d])) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "unravel_index: extent %v is too large", dims[d]);
    }
    if (!mrb_integer_p(dims[d])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "an extent must be an Integer, got %C", mrb_obj_class(mrb, dims[d]));
    }
    shape[d] = (int64_t)mrb_integer(dims[d]);
  }
  return unravel_any(mrb, indices, (long)n, shape, shape_v);
}

/* =========================================================================
 * Complex arrays and spectral transforms (run on the GPU)
 *
 * A complex array of shape S is a float32 buffer of shape S + [2]: (re, im)
 * interleaved, wrapped in GPU::SComplex. Other gems see an ordinary float32
 * buffer.
 * ========================================================================= */

/* Helper for optional Integer `axis:` keyword argument. Returns -1 when
 * `axis` is omitted or nil and `default_axis` is negative with *omitted set;
 * otherwise validates and returns the axis value. */
static mrb_int read_axis_kw(mrb_state *mrb, mrb_value axis, gpu_rt_buffer *a, mrb_bool *omitted) {
  if (mrb_undef_p(axis) || mrb_nil_p(axis)) {
    if (omitted) *omitted = TRUE;
    return -1;
  }
  if (omitted) *omitted = FALSE;
  const long ndim = gpu_core_buffer_ndim(a) - (gpu_na_is_complex(a) ? 1 : 0);
  if (big_integer_p(mrb, axis)) {
    mrb_raisef(mrb, E_INDEX_ERROR, "axis %v is out of bounds for an array of %i dimension%s",
               axis, (mrb_int)ndim, ndim == 1 ? "" : "s");
  }
  if (!mrb_integer_p(axis)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "axis must be an Integer or nil, got %C", mrb_obj_class(mrb, axis));
  }
  return mrb_integer(axis);
}

/* SFloat#rfft(axis: nil) -> GPU::SComplex, the n-point DFT of this real
 * array: all n bins. Without `axis`, keeps the 1D-only contract (>= 2); with
 * an Integer `axis`, transforms along that axis on 1D to 3D arrays. */
static mrb_value narray_rfft(mrb_state *mrb, mrb_value self) {
  mrb_sym kw_names[1] = { mrb_intern_lit(mrb, "axis") };
  mrb_value kw_values[1];
  const mrb_kwargs kwargs = { 1, 0, kw_names, kw_values, NULL };
  mrb_get_args(mrb, ":", &kwargs);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_bool omitted;
  mrb_int axis = read_axis_kw(mrb, kw_values[0], a, &omitted);
  struct RClass *scomplex = gpu_class(mrb, "SComplex");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, scomplex, omitted ? gpu_na_rfft(a) : gpu_na_rfft_axis(a, (long)axis));
}

/* #fft(axis: -1) / #ifft(axis: -1) -> GPU::SComplex along one axis on real or
 * complex arrays of 1 to 3 dimensions. */
static mrb_value fft_axis_method(mrb_state *mrb, mrb_value self, int inverse) {
  mrb_sym kw_names[1] = { mrb_intern_lit(mrb, "axis") };
  mrb_value kw_values[1];
  const mrb_kwargs kwargs = { 1, 0, kw_names, kw_values, NULL };
  mrb_get_args(mrb, ":", &kwargs);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_int axis = read_axis_kw(mrb, kw_values[0], a, NULL);
  struct RClass *scomplex = gpu_class(mrb, "SComplex");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, scomplex, inverse ? gpu_na_ifft_axis(a, (long)axis)
                                     : gpu_na_fft_axis(a, (long)axis));
}

static mrb_value narray_fft(mrb_state *mrb, mrb_value self)  { return fft_axis_method(mrb, self, 0); }
static mrb_value narray_ifft(mrb_state *mrb, mrb_value self) { return fft_axis_method(mrb, self, 1); }

/* #irfft(axis: -1, n: nil) -> GPU::SFloat, the inverse of the full-spectrum
 * #rfft along `axis`. */
static mrb_value narray_irfft(mrb_state *mrb, mrb_value self) {
  mrb_sym kw_names[2] = { mrb_intern_lit(mrb, "axis"), mrb_intern_lit(mrb, "n") };
  mrb_value kw_values[2];
  const mrb_kwargs kwargs = { 2, 0, kw_names, kw_values, NULL };
  mrb_get_args(mrb, ":", &kwargs);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_int axis = read_axis_kw(mrb, kw_values[0], a, NULL);
  int64_t n = -1;
  mrb_value nv = kw_values[1];
  if (!mrb_undef_p(nv) && !mrb_nil_p(nv)) {
    if (big_integer_p(mrb, nv)) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "irfft: n %v is outside 1 .. %i", nv, (mrb_int)UINT32_MAX);
    }
    if (!mrb_integer_p(nv)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "n must be an Integer or nil, got %C", mrb_obj_class(mrb, nv));
    }
    if (mrb_integer(nv) < 1) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "irfft needs n >= 1, got %v", nv);
    }
    n = (int64_t)mrb_integer(nv);
  }
  struct RClass *sfloat = gpu_class(mrb, "SFloat");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, sfloat, gpu_na_irfft(a, (long)axis, n));
}

/* #fftshift(axes: nil) / #ifftshift(axes: nil) -> new array in receiver's
 * class with the zero-frequency component shifted to the center (or back). */
static mrb_value fftshift_method(mrb_state *mrb, mrb_value self, int inverse) {
  mrb_sym kw_names[1] = { mrb_intern_lit(mrb, "axes") };
  mrb_value kw_values[1];
  const mrb_kwargs kwargs = { 1, 0, kw_names, kw_values, NULL };
  mrb_get_args(mrb, ":", &kwargs);
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  mrb_value av = kw_values[0];
  const long ndim = gpu_core_buffer_ndim(a) - (gpu_na_is_complex(a) ? 1 : 0);

  int64_t one_axis = 0;
  int64_t *axes = NULL;
  long naxes = -1;
  if (!mrb_undef_p(av) && !mrb_nil_p(av)) {
    if (big_integer_p(mrb, av)) {
      mrb_raisef(mrb, E_INDEX_ERROR, "axis %v is out of bounds for an array of %i dimension%s",
                 av, (mrb_int)ndim, ndim == 1 ? "" : "s");
    } else if (mrb_integer_p(av)) {
      one_axis = (int64_t)mrb_integer(av);
      naxes = 1;
    } else if (mrb_array_p(av)) {
      naxes = (long)RARRAY_LEN(av);
      if (naxes > 0) {
        axes = (int64_t *)malloc(sizeof(int64_t) * (size_t)naxes);
        if (!axes) mrb_raise(mrb, E_RUNTIME_ERROR, "out of memory");
        for (long k = 0; k < naxes; k++) {
          mrb_value item = RARRAY_PTR(av)[k];
          if (big_integer_p(mrb, item)) {
            free(axes);
            mrb_raisef(mrb, E_INDEX_ERROR, "axis %v is out of bounds for an array of %i dimension%s",
                       item, (mrb_int)ndim, ndim == 1 ? "" : "s");
          }
          if (!mrb_integer_p(item)) {
            free(axes);
            mrb_raisef(mrb, E_TYPE_ERROR,
                       "axes must be an Integer, an Array of Integers, or nil, got %C",
                       mrb_obj_class(mrb, item));
          }
          axes[k] = (int64_t)mrb_integer(item);
        }
      }
    } else {
      mrb_raisef(mrb, E_TYPE_ERROR,
                 "axes must be an Integer, an Array of Integers, or nil, got %C",
                 mrb_obj_class(mrb, av));
    }
  }

  const int64_t *ptr = naxes == 1 && !axes ? &one_axis : axes;
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer *out = inverse ? gpu_na_ifftshift(a, naxes, ptr)
                                 : gpu_na_fftshift(a, naxes, ptr);
  free(axes);
  return wrap(mrb, mrb_obj_class(mrb, self), out);
}

static mrb_value narray_fftshift(mrb_state *mrb, mrb_value self)  { return fftshift_method(mrb, self, 0); }
static mrb_value narray_ifftshift(mrb_state *mrb, mrb_value self) { return fftshift_method(mrb, self, 1); }

/* #fft2 -> GPU::SComplex, the two-dimensional DFT of a real or complex
 * [rows, cols] array, like numpy.fft.fft2: the full spectrum, not scaled. */
static mrb_value narray_fft2(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  struct RClass *scomplex = gpu_class(mrb, "SComplex");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, scomplex, gpu_na_fft2(a));
}

/* #ifft2 -> GPU::SComplex, the inverse of #fft2, scaled by 1 / (rows * cols)
 * like numpy.fft.ifft2. */
static mrb_value narray_ifft2(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  struct RClass *scomplex = gpu_class(mrb, "SComplex");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, scomplex, gpu_na_ifft2(a));
}

/* SComplex#real -> GPU::SFloat of the real parts, with the complex array's
 * shape: one dispatch, a slice of the part dimension. */
static mrb_value complex_real(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  struct RClass *sfloat = gpu_class(mrb, "SFloat");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, sfloat, gpu_na_real(a));
}

/* SComplex#imag -> GPU::SFloat of the imaginary parts, as #real. */
static mrb_value complex_imag(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  struct RClass *sfloat = gpu_class(mrb, "SFloat");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, sfloat, gpu_na_imag(a));
}

/* SComplex#conj -> the complex conjugate, in the receiver's class: the
 * imaginary parts with their signs flipped. */
static mrb_value complex_conj(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, mrb_obj_class(mrb, self), gpu_na_conj(a));
}

/* SComplex#abs -> GPU::SFloat of |z| with the complex array's shape, as
 * numpy.abs computes it: hypot(re, im). */
static mrb_value complex_abs(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *a = gpu_rt_buffer_get(mrb, self);
  struct RClass *sfloat = gpu_class(mrb, "SFloat");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, sfloat, gpu_na_abs(a));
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
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, klass, gpu_na_fftfreq((int64_t)n, (double)d));
}

static mrb_value gpu_s_rfftfreq(mrb_state *mrb, mrb_value self) {
  struct RClass *klass = mrb_class_p(self) ? mrb_class_ptr(self) : gpu_class(mrb, "SFloat");
  mrb_int n; mrb_float d = 1.0;
  mrb_get_args(mrb, "i|f", &n, &d);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, klass, gpu_na_rfftfreq((int64_t)n, (double)d));
}

static mrb_value window_method(mrb_state *mrb, mrb_value self, long kind) {
  struct RClass *klass = mrb_class_p(self) ? mrb_class_ptr(self) : gpu_class(mrb, "SFloat");
  mrb_int m;
  mrb_get_args(mrb, "i", &m);
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, klass, gpu_na_window(kind, (int64_t)m));
}

static mrb_value gpu_s_hanning(mrb_state *mrb, mrb_value self)  { return window_method(mrb, self, GPU_NA_WINDOW_HANNING); }
static mrb_value gpu_s_hamming(mrb_state *mrb, mrb_value self)  { return window_method(mrb, self, GPU_NA_WINDOW_HAMMING); }
static mrb_value gpu_s_blackman(mrb_state *mrb, mrb_value self) { return window_method(mrb, self, GPU_NA_WINDOW_BLACKMAN); }

/* Shared by GPU::SComplex#magnitude and #power_spectrum.
 * `count` defaults to half the spectrum -- the non-redundant bins of a
 * real-input transform. */
static mrb_value complex_reduce(mrb_state *mrb, mrb_value self, int square) {
  mrb_int count = -1;
  mrb_get_args(mrb, "|i", &count);
  gpu_rt_buffer *x = gpu_rt_buffer_get(mrb, self);
  struct RClass *sfloat = gpu_class(mrb, "SFloat");
  gpu_mrb_collect_for(mrb);
  return wrap(mrb, sfloat, square ? gpu_na_power_spectrum(x, (int64_t)count)
                                  : gpu_na_magnitude(x, (int64_t)count));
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
  if (gpu_na_init() != 0) gpu_mrb_raise_last(mrb);
  return mrb_nil_value();
}

/* =========================================================================
 * gem init / final
 * ========================================================================= */

void mrb_mruby_gpu_narray_gem_init(mrb_state *mrb) {
  /* Written against version 0.1 of the runtime's C API, and against the
   * runtime's core whose copy is src/core/gpu_core.h. A failure here is
   * printed too: mruby may not show an exception raised while it opens. */
  gpu_rt_require(mrb, 0, 1);
  if (gpu_na_check_core() != 0) {
    fprintf(stderr, "mruby-gpu-narray: %s\n", gpu_core_last_error_message());
    gpu_mrb_raise_last(mrb);
  }

  struct RClass *gpu = mrb_define_module(mrb, "GPU");
  mrb_define_module_function(mrb, gpu, "init", gpu_s_init, MRB_ARGS_OPT(1));

  struct RClass *narray = mrb_define_class_under(mrb, gpu, "NArray", mrb->object_class);
  MRB_SET_INSTANCE_TT(narray, MRB_TT_CDATA);
  /* The constructors are GPU::NArray's class methods, and the dtype classes
   * inherit them: each reads its dtype from the class it is called on. */
  mrb_define_class_method(mrb, narray, "new",        narray_s_new,        MRB_ARGS_ANY());
  mrb_define_class_method(mrb, narray, "cast",       narray_s_cast,       MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, narray, "frombuffer", narray_s_frombuffer, MRB_ARGS_REQ(1) | MRB_ARGS_KEY(2, 0));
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
  mrb_define_method(mrb, narray, "[]=",     narray_aset,    MRB_ARGS_ANY());
  mrb_define_method(mrb, narray, "+",       narray_add,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "-",       narray_sub,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "*",       narray_mul,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "/",       narray_div,     MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "-@",      narray_neg,     MRB_ARGS_NONE());
  mrb_define_method(mrb, narray, "sum",     narray_sum,     MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "mean",    narray_mean,    MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "max",     narray_max,     MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "min",     narray_min,     MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "argmax",    narray_argmax,    MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "argmin",    narray_argmin,    MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "fftshift",  narray_fftshift,  MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, narray, "ifftshift", narray_ifftshift, MRB_ARGS_KEY(1, 0));

  /* One class per dtype of the runtime. */
  struct RClass *sfloat = NULL;
  for (int d = 0; d < GPU_CORE_DTYPE_COUNT; d++) {
    struct RClass *c = mrb_define_class_under(mrb, gpu, dtype_class_names[d], narray);
    MRB_SET_INSTANCE_TT(c, MRB_TT_CDATA);
    if (d == GPU_CORE_DTYPE_FLOAT32) sfloat = c;
  }
  /* rfft is on SFloat, not NArray: it reads its receiver as real samples,
   * which is not what an SComplex buffer or an integer array holds. */
  mrb_define_method(mrb, sfloat, "rfft",  narray_rfft,  MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, sfloat, "fft",   narray_fft,   MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, sfloat, "ifft",  narray_ifft,  MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, sfloat, "irfft", narray_irfft, MRB_ARGS_KEY(2, 0));
  mrb_define_method(mrb, sfloat, "fft2",  narray_fft2,  MRB_ARGS_NONE());
  mrb_define_method(mrb, sfloat, "ifft2", narray_ifft2, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, sfloat, "fftfreq",  gpu_s_fftfreq,  MRB_ARGS_ARG(1, 1));
  mrb_define_class_method(mrb, sfloat, "rfftfreq", gpu_s_rfftfreq, MRB_ARGS_ARG(1, 1));
  mrb_define_class_method(mrb, sfloat, "hanning",  gpu_s_hanning,  MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, sfloat, "hann",     gpu_s_hanning,  MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, sfloat, "hamming",  gpu_s_hamming,  MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, sfloat, "blackman", gpu_s_blackman, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "fftfreq",  gpu_s_fftfreq,  MRB_ARGS_ARG(1, 1));
  mrb_define_module_function(mrb, gpu, "rfftfreq", gpu_s_rfftfreq, MRB_ARGS_ARG(1, 1));
  mrb_define_module_function(mrb, gpu, "hanning",  gpu_s_hanning,  MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "hann",     gpu_s_hanning,  MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "hamming",  gpu_s_hamming,  MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "blackman", gpu_s_blackman, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "unravel_index", gpu_s_unravel_index, MRB_ARGS_REQ(2));

  /* Complex float32: a float32 buffer whose last dimension is the two parts
   * (re, im). The Ruby side (mrblib) adjusts the inherited shape, size and
   * host transfer to count complex elements. */
  struct RClass *scomplex = mrb_define_class_under(mrb, gpu, "SComplex", narray);
  MRB_SET_INSTANCE_TT(scomplex, MRB_TT_CDATA);
  mrb_define_method(mrb, scomplex, "fft",   narray_fft,   MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, scomplex, "ifft",  narray_ifft,  MRB_ARGS_KEY(1, 0));
  mrb_define_method(mrb, scomplex, "irfft", narray_irfft, MRB_ARGS_KEY(2, 0));
  mrb_define_method(mrb, scomplex, "fft2",  narray_fft2,  MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "ifft2", narray_ifft2, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "real",  complex_real, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "imag",  complex_imag, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "conj",  complex_conj, MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "abs",   complex_abs,  MRB_ARGS_NONE());
  mrb_define_method(mrb, scomplex, "magnitude", complex_magnitude, MRB_ARGS_OPT(1));
  mrb_define_method(mrb, scomplex, "power_spectrum",
                    complex_power_spectrum, MRB_ARGS_OPT(1));

  /* .npy files: gpu_narray_npy.c. */
  narray_npy_init(mrb, gpu, narray);
}

/* mruby runs gem finals in reverse dependency order, so this runs before
 * mruby-gpu-runtime's final, which drops the batch and tears the device
 * down: the core gives its pipelines and its table of FFT factors back
 * while there is a device. */
void mrb_mruby_gpu_narray_gem_final(mrb_state *mrb) {
  (void)mrb;
  gpu_na_shutdown();
}
