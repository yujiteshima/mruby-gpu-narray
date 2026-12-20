/* gpu_narray_reduce.c -- sum, mean, max, min, argmax, argmin, prod, ptp,
 * var, and std along one or more axes (with optional keepdims:) or over
 * every element, on shader/reduce.comp; and unravel_index.
 *
 * An array is seen as [outer, len, inner] around a single axis. A pass of
 * reduce.comp gives [nchunks, M] (M = outer * inner): each invocation
 * reduces up to `chunk` elements along the axis for one output. Passes are
 * run on the partials until one chunk is left, so a reduction is one
 * dispatch when there are enough outputs to keep the GPU busy, and a few
 * when there are not (over every element of a 640 x 480 frame: three).
 * Multi-axis reductions reduce axes from highest index to lowest, placing
 * keepdims=1 extents directly into the final pass with no extra copy.
 * Nothing is read back but by gpu_na_reduce_all / gpu_na_reduce_all_ex,
 * which waits for the batch.
 */
#include "gpu_narray_core_internal.h"
#include <math.h>

#ifndef GPU_NA_REDUCE_PARALLEL
#define GPU_NA_REDUCE_PARALLEL 4096u
#endif
#ifndef GPU_NA_REDUCE_MIN_CHUNK
#define GPU_NA_REDUCE_MIN_CHUNK 64u
#endif
#ifndef GPU_NA_REDUCE_MAX_CHUNK
#define GPU_NA_REDUCE_MAX_CHUNK 1024u
#endif

/* reduce.comp's values: its STAGE bits, SPLIT and AXIS modes. */
enum { ST_PAIRS = 1, ST_LAST = 2, ST_WIDE = 4 };
enum { SPLIT_ONE_CHUNK = 0, SPLIT_ONE_ROW, SPLIT_GENERAL };
enum { AXIS_LAST = 0, AXIS_FIRST, AXIS_MIDDLE };

static const char *const op_names[] = {
  "sum", "mean", "max", "min", "argmax", "argmin", "prod", "ptp", "var", "std"
};

static int is_arg(long op) {
  return op == GPU_NA_REDUCE_ARGMAX || op == GPU_NA_REDUCE_ARGMIN;
}

static int is_pow2(uint32_t x) {
  return x != 0 && (x & (x - 1)) == 0;
}

/* The elements an invocation reduces in a pass over `len` elements for each
 * of `m` outputs. Every chunk, the last too, gets at least one. */
static uint32_t pass_chunk(uint32_t len, uint32_t m) {
  if (len <= GPU_NA_REDUCE_MIN_CHUNK) return len;
  const uint64_t want = m >= GPU_NA_REDUCE_PARALLEL ? 1 : (GPU_NA_REDUCE_PARALLEL + m - 1) / m;
  const uint64_t most = ((uint64_t)len + GPU_NA_REDUCE_MIN_CHUNK - 1) / GPU_NA_REDUCE_MIN_CHUNK;
  const uint64_t least = ((uint64_t)len + GPU_NA_REDUCE_MAX_CHUNK - 1) / GPU_NA_REDUCE_MAX_CHUNK;
  uint64_t nchunks = want < most ? want : most;
  if (nchunks < least) nchunks = least;
  return (uint32_t)(((uint64_t)len + nchunks - 1) / nchunks);
}

/* The dtype that reduce.comp writes for the result: float32 for float32
 * reductions and every mean, Int32 words for indices and integer reductions. */
static long written_dtype(long op, long dtype) {
  if (op == GPU_NA_REDUCE_MEAN || op == GPU_NA_REDUCE_VAR || op == GPU_NA_REDUCE_STD) {
    return GPU_CORE_DTYPE_FLOAT32;
  }
  if (is_arg(op)) return GPU_CORE_DTYPE_INT32;
  return dtype == GPU_CORE_DTYPE_FLOAT32 ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32;
}

/* The dtype of the result as the caller gets it: max, min, and ptp keep
 * UInt8 and UInt16, which reduce.comp writes as Int32 words. */
static long result_dtype(long op, long dtype) {
  if (op == GPU_NA_REDUCE_MAX || op == GPU_NA_REDUCE_MIN || op == GPU_NA_REDUCE_PTP) {
    return dtype;
  }
  return written_dtype(op, dtype);
}

/* Reduce `a`, seen as [outer, len, inner], into a new array of `rdtype`
 * (written_dtype) and the shape given. len and outer * inner are not 0. */
static gpu_core_buffer *run_passes(gpu_core_buffer *a, long op, uint32_t outer, uint32_t len,
                                   uint32_t inner, long rdtype, uint32_t rndim,
                                   const uint32_t *rshape) {
  const long dtype = gpu_core_buffer_dtype(a);
  const int is_float = dtype == GPU_CORE_DTYPE_FLOAT32;
  /* Partials of two words: argmax and argmin (value, index), and the exact
   * 64-bit sums of a mean of integers. */
  const int wide = is_arg(op) || (op == GPU_NA_REDUCE_MEAN && !is_float);
  const uint32_t m = outer * inner;
  const char *label = op_names[op];

  ReducePush push;
  memset(&push, 0, sizeof(push));
  const float rcp = (float)(1.0 / (double)len);
  memcpy(&push.rcp, &rcp, sizeof(rcp));

  gpu_core_buffer *in = a;
  uint32_t in_dtype = (uint32_t)dtype;
  uint32_t pairs = 0;
  uint32_t axis = inner == 1 ? AXIS_LAST : outer == 1 ? AXIS_FIRST : AXIS_MIDDLE;
  uint32_t step = inner;
  for (;;) {
    const uint32_t chunk = pass_chunk(len, m);
    const uint32_t nchunks = (uint32_t)(((uint64_t)len + chunk - 1) / chunk);
    const int last = nchunks == 1;
    gpu_core_buffer *out;
    if (last) {
      out = na_create(rdtype, rndim, rshape);
    } else {
      uint32_t words = nchunks * m * (wide ? 2u : 1u);
      out = na_create(is_float ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32, 1, &words);
    }
    if (!out) {
      if (in != a) gpu_core_buffer_release(in);
      return NULL;
    }

    ElementwiseVariant v;
    memset(&v, 0, sizeof(v));
    v.out = ELEMENTWISE_OUT_REDUCE;
    v.spec[0] = (uint32_t)op;
    v.spec[1] = in_dtype;
    v.spec[2] = pairs | (last ? (uint32_t)ST_LAST : 0u);
    v.spec[3] = last ? SPLIT_ONE_CHUNK : m == 1 ? SPLIT_ONE_ROW : SPLIT_GENERAL;
    v.spec[4] = axis;
    v.spec[5] = (v.spec[3] == SPLIT_GENERAL && is_pow2(m) ? 1u : 0u) |
                (axis == AXIS_MIDDLE && is_pow2(step) ? 2u : 0u);
    push.m = m;
    push.len = len;
    push.inner = step;
    push.chunk = chunk;
    push.total = nchunks * m;
    gpu_core_buffer *bufs[2] = {in, out};
    const uint32_t groups = push.total / 256 + (push.total % 256 ? 1 : 0);
    const long st = na_dispatch_elementwise(&v, label, bufs, &push, sizeof(push), groups);
    if (in != a) gpu_core_buffer_release(in);
    if (st != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
    if (last) return out;

    in = out;
    in_dtype = is_float ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32;
    pairs = wide ? (uint32_t)ST_PAIRS : 0u;
    axis = AXIS_FIRST;
    len = nchunks;
    step = m;
  }
}

/* 64-bit exact integer product over all `n` elements (n > 0), writing two
 * Int32 words (lo, hi) into a [2] buffer via OP_PROD + ST_WIDE. */
static gpu_core_buffer *run_passes_prod_i64(gpu_core_buffer *a, uint32_t n) {
  const long dtype = gpu_core_buffer_dtype(a);
  ReducePush push;
  memset(&push, 0, sizeof(push));

  gpu_core_buffer *in = a;
  uint32_t in_dtype = (uint32_t)dtype;
  uint32_t pairs = 0;
  uint32_t len = n;
  for (;;) {
    const uint32_t chunk = pass_chunk(len, 1);
    const uint32_t nchunks = (uint32_t)(((uint64_t)len + chunk - 1) / chunk);
    const int last = nchunks == 1;
    uint32_t words = nchunks * 2u;
    gpu_core_buffer *out = na_create(GPU_CORE_DTYPE_INT32, 1, &words);
    if (!out) {
      if (in != a) gpu_core_buffer_release(in);
      return NULL;
    }
    ElementwiseVariant v;
    memset(&v, 0, sizeof(v));
    v.out = ELEMENTWISE_OUT_REDUCE;
    v.spec[0] = (uint32_t)GPU_NA_REDUCE_PROD;
    v.spec[1] = in_dtype;
    v.spec[2] = pairs | (uint32_t)ST_WIDE | (last ? (uint32_t)ST_LAST : 0u);
    v.spec[3] = last ? SPLIT_ONE_CHUNK : SPLIT_ONE_ROW;
    v.spec[4] = AXIS_LAST;
    v.spec[5] = 0;
    push.m = 1;
    push.len = len;
    push.inner = 1;
    push.chunk = chunk;
    push.total = nchunks;
    gpu_core_buffer *bufs[2] = {in, out};
    const uint32_t groups = push.total / 256 + (push.total % 256 ? 1 : 0);
    const long st = na_dispatch_elementwise(&v, "prod", bufs, &push, sizeof(push), groups);
    if (in != a) gpu_core_buffer_release(in);
    if (st != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
    if (last) return out;
    in = out;
    in_dtype = GPU_CORE_DTYPE_INT32;
    pairs = (uint32_t)ST_PAIRS;
    len = nchunks;
  }
}

/* What every reduction checks first. */
static long check_operand(const gpu_core_buffer *a, long op) {
  if (op < GPU_NA_REDUCE_SUM || op > GPU_NA_REDUCE_STD) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_reduce: no reduction %ld", op);
  }
  const long dtype = gpu_core_buffer_dtype(a);
  if (dtype < 0 || dtype >= GPU_CORE_DTYPE_COUNT) {
    return gpu_core_fail(GPU_CORE_TYPE, "mruby-gpu-narray: an array of dtype %ld", dtype);
  }
  if (gpu_na_is_complex(a)) {
    return gpu_core_fail(GPU_CORE_TYPE,
      "%s of a complex array is not defined; reduce its real, imag or abs", op_names[op]);
  }
  return 0;
}

/* Basic single-axis reduction (SUM, MEAN, MAX, MIN, ARGMAX, ARGMIN, PROD)
 * over [outer, len, inner] into a new array of the caller's dtype and shape. */
static gpu_core_buffer *reduce_basic(gpu_core_buffer *a, long op, uint32_t outer, uint32_t len,
                                     uint32_t inner, uint32_t rndim, const uint32_t *rshape,
                                     const char *axis_text) {
  const long dtype = gpu_core_buffer_dtype(a);
  const long rdtype = result_dtype(op, dtype);
  if (len == 0) {
    if (op != GPU_NA_REDUCE_SUM && op != GPU_NA_REDUCE_MEAN && op != GPU_NA_REDUCE_PROD) {
      uint32_t shape[GPU_CORE_MAX_DIMS];
      char text[NA_SHAPE_TEXT];
      const uint32_t ndim = na_shape(a, shape);
      gpu_core_fail(GPU_CORE_SHAPE, "%s needs an element%s, and shape %s has none",
                    op_names[op], axis_text, na_shape_text(text, ndim, shape));
      return NULL;
    }
    gpu_core_buffer *out = na_create(rdtype, rndim, rshape);
    if (!out) return NULL;
    long st;
    if (op == GPU_NA_REDUCE_SUM) st = gpu_na_fill_int(out, 0);
    else if (op == GPU_NA_REDUCE_PROD) {
      st = rdtype == GPU_CORE_DTYPE_FLOAT32 ? gpu_na_fill_float(out, 1.0) : gpu_na_fill_int(out, 1);
    } else {
      st = gpu_na_fill_float(out, NAN);
    }
    if (st != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
    return out;
  }
  if (outer == 0 || inner == 0) return na_create(rdtype, rndim, rshape);
  if (is_arg(op) && len > (uint32_t)INT32_MAX) {
    gpu_core_fail(GPU_CORE_SHAPE, "%s gives Int32 indices, and %s has %u elements",
                  op_names[op], *axis_text ? "the axis" : "the array", (unsigned)len);
    return NULL;
  }

  const long wdtype = written_dtype(op, dtype);
  gpu_core_buffer *out = run_passes(a, op, outer, len, inner, wdtype, rndim, rshape);
  if (!out || wdtype == rdtype) return out;
  gpu_core_buffer *narrow = na_copy(out, rdtype, rndim, rshape, 0, NULL, op_names[op]);
  gpu_core_buffer_release(out);
  return narrow;
}

/* Normalize `axes` into a boolean mask over [0..ndim-1] and a descending list
 * of axes to reduce. `naxes == -1` selects all axes. 0 or -1. */
static long normalize_axes(uint32_t ndim, long op, long naxes, const int64_t *axes,
                           uint8_t mask[GPU_CORE_MAX_DIMS],
                           uint32_t desc[GPU_CORE_MAX_DIMS], uint32_t *kcount_out) {
  memset(mask, 0, GPU_CORE_MAX_DIMS);
  if (naxes == -1) {
    for (uint32_t d = 0; d < ndim; d++) mask[d] = 1;
  } else {
    if (naxes < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_reduce_axes: invalid axis count %ld", naxes);
    }
    if (is_arg(op) && naxes != 1) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "%s takes a single axis, got %ld", op_names[op], naxes);
    }
    for (long i = 0; i < naxes; i++) {
      int64_t raw = axes[i];
      int64_t k = raw < 0 ? raw + (int64_t)ndim : raw;
      if (k < 0 || k >= (int64_t)ndim) {
        return gpu_core_fail(GPU_CORE_INDEX,
                             "axis %lld is out of bounds for an array of %u dimension%s",
                             (long long)raw, (unsigned)ndim, ndim == 1 ? "" : "s");
      }
      if (mask[k]) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "duplicate axis %lld in %s",
                             (long long)k, op_names[op]);
      }
      mask[k] = 1;
    }
  }
  uint32_t kcount = 0;
  for (uint32_t d = ndim; d-- > 0;) {
    if (mask[d]) desc[kcount++] = d;
  }
  *kcount_out = kcount;
  return 0;
}

/* Build the target output shape from the input shape, axis mask, and keepdims. */
static uint32_t target_shape(uint32_t ndim, const uint32_t *shape, const uint8_t *mask,
                             long keepdims, uint32_t rshape[GPU_CORE_MAX_DIMS]) {
  uint32_t rndim = 0;
  if (keepdims) {
    for (uint32_t d = 0; d < ndim; d++) rshape[rndim++] = mask[d] ? 1 : shape[d];
  } else {
    for (uint32_t d = 0; d < ndim; d++) {
      if (!mask[d]) rshape[rndim++] = shape[d];
    }
    if (rndim == 0) rshape[rndim++] = 1;
  }
  return rndim;
}

/* Execute a basic associative reduction (SUM, MEAN, MAX, MIN, ARGMAX, ARGMIN,
 * PROD) over the selected `mask` / `desc[0..kcount-1]` into `(rndim, rshape)`. */
static gpu_core_buffer *reduce_axes_basic(gpu_core_buffer *a, long op,
                                          uint32_t orig_ndim, const uint32_t *orig_shape,
                                          const uint32_t *desc, uint32_t kcount,
                                          uint32_t rndim, const uint32_t *rshape) {
  if (kcount == 0) {
    return na_copy(a, result_dtype(op, gpu_core_buffer_dtype(a)), orig_ndim, orig_shape,
                   0, NULL, op_names[op]);
  }
  if (kcount == orig_ndim) {
    uint32_t n;
    if (na_len(a, &n) != 0) return NULL;
    return reduce_basic(a, op, 1, n, 1, rndim, rshape, "");
  }

  /* Check whether any reduced axis is empty before intermediate passes, so
   * multi-axis MAX/MIN reports the empty axis cleanly even if an earlier
   * axis was non-empty. */
  for (uint32_t s = 0; s < kcount; s++) {
    uint32_t ax = desc[s];
    if (orig_shape[ax] == 0) {
      if (op != GPU_NA_REDUCE_SUM && op != GPU_NA_REDUCE_MEAN && op != GPU_NA_REDUCE_PROD) {
        char text[NA_SHAPE_TEXT];
        gpu_core_fail(GPU_CORE_SHAPE, "%s needs an element along axis %u, and shape %s has none",
                      op_names[op], (unsigned)ax, na_shape_text(text, orig_ndim, orig_shape));
        return NULL;
      }
      const long rdtype = result_dtype(op, gpu_core_buffer_dtype(a));
      gpu_core_buffer *out = na_create(rdtype, rndim, rshape);
      if (!out) return NULL;
      long st;
      if (op == GPU_NA_REDUCE_SUM) st = gpu_na_fill_int(out, 0);
      else if (op == GPU_NA_REDUCE_PROD) {
        st = rdtype == GPU_CORE_DTYPE_FLOAT32 ? gpu_na_fill_float(out, 1.0) : gpu_na_fill_int(out, 1);
      } else {
        st = gpu_na_fill_float(out, NAN);
      }
      if (st != 0) {
        gpu_core_buffer_release(out);
        return NULL;
      }
      return out;
    }
  }

  uint32_t cur_ndim = orig_ndim;
  uint32_t cur_shape[GPU_CORE_MAX_DIMS];
  memcpy(cur_shape, orig_shape, sizeof(cur_shape));
  gpu_core_buffer *cur = a;

  for (uint32_t s = 0; s < kcount; s++) {
    const uint32_t ax = desc[s];
    uint32_t outer = 1, inner = 1;
    uint32_t next_shape[GPU_CORE_MAX_DIMS], next_ndim = 0;
    for (uint32_t d = 0; d < cur_ndim; d++) {
      if (d < ax) outer *= cur_shape[d];
      if (d > ax) inner *= cur_shape[d];
      if (d != ax) next_shape[next_ndim++] = cur_shape[d];
    }
    const int is_final = (s + 1 == kcount);
    const uint32_t step_ndim = is_final ? rndim : next_ndim;
    const uint32_t *step_shape = is_final ? rshape : next_shape;
    char axis_text[48];
    snprintf(axis_text, sizeof(axis_text), " along axis %u", (unsigned)ax);

    gpu_core_buffer *next = reduce_basic(cur, op, outer, cur_shape[ax], inner,
                                         step_ndim, step_shape, axis_text);
    if (cur != a) gpu_core_buffer_release(cur);
    if (!next) return NULL;
    cur = next;
    cur_ndim = next_ndim;
    memcpy(cur_shape, next_shape, sizeof(cur_shape));
  }
  return cur;
}

gpu_core_buffer *gpu_na_reduce_axes(gpu_core_buffer *a, long op,
                                    long naxes, const int64_t *axes,
                                    long keepdims, double ddof) {
  if (check_operand(a, op) != 0) return NULL;
  uint32_t orig_shape[GPU_CORE_MAX_DIMS];
  const uint32_t orig_ndim = na_shape(a, orig_shape);
  uint32_t n_total;
  if (na_len(a, &n_total) != 0) return NULL;

  uint8_t mask[GPU_CORE_MAX_DIMS];
  uint32_t desc[GPU_CORE_MAX_DIMS];
  uint32_t kcount = 0;
  if (normalize_axes(orig_ndim, op, naxes, axes, mask, desc, &kcount) != 0) return NULL;

  uint32_t rshape[GPU_CORE_MAX_DIMS];
  const uint32_t rndim = target_shape(orig_ndim, orig_shape, mask, keepdims, rshape);

  if (op == GPU_NA_REDUCE_PTP) {
    if (kcount == 0) {
      /* ptp along zero axes: a - a (0 for finite, NaN for NaN/Inf). */
      return gpu_na_binop(GPU_NA_SUB, a, a);
    }
    for (uint32_t s = 0; s < kcount; s++) {
      if (orig_shape[desc[s]] == 0) {
        char text[NA_SHAPE_TEXT];
        if (kcount == orig_ndim) {
          gpu_core_fail(GPU_CORE_SHAPE, "ptp needs an element, and shape %s has none",
                        na_shape_text(text, orig_ndim, orig_shape));
        } else {
          gpu_core_fail(GPU_CORE_SHAPE, "ptp needs an element along axis %u, and shape %s has none",
                        (unsigned)desc[s], na_shape_text(text, orig_ndim, orig_shape));
        }
        return NULL;
      }
    }
    gpu_core_buffer *hi = reduce_axes_basic(a, GPU_NA_REDUCE_MAX, orig_ndim, orig_shape,
                                            desc, kcount, rndim, rshape);
    if (!hi) return NULL;
    gpu_core_buffer *lo = reduce_axes_basic(a, GPU_NA_REDUCE_MIN, orig_ndim, orig_shape,
                                            desc, kcount, rndim, rshape);
    if (!lo) {
      gpu_core_buffer_release(hi);
      return NULL;
    }
    gpu_core_buffer *res = gpu_na_binop(GPU_NA_SUB, hi, lo);
    gpu_core_buffer_release(hi);
    gpu_core_buffer_release(lo);
    return res;
  }

  if (op == GPU_NA_REDUCE_VAR || op == GPU_NA_REDUCE_STD) {
    uint64_t reduced_count = 1;
    for (uint32_t d = 0; d < orig_ndim; d++) {
      if (mask[d]) reduced_count *= orig_shape[d];
    }
    /* Check if any unreduced dimension is 0 -> empty output array. */
    for (uint32_t d = 0; d < rndim; d++) {
      if (rshape[d] == 0) return na_create(GPU_CORE_DTYPE_FLOAT32, rndim, rshape);
    }
    const double denom = (double)reduced_count - ddof;
    if (reduced_count == 0 || !(denom > 0.0)) {
      gpu_core_buffer *out = na_create(GPU_CORE_DTYPE_FLOAT32, rndim, rshape);
      if (!out) return NULL;
      if (gpu_na_fill_float(out, NAN) != 0) {
        gpu_core_buffer_release(out);
        return NULL;
      }
      return out;
    }
    if (kcount == 0) {
      gpu_core_buffer *af = gpu_na_cast(a, GPU_CORE_DTYPE_FLOAT32);
      if (!af) return NULL;
      gpu_core_buffer *diff = gpu_na_binop(GPU_NA_SUB, af, af);
      gpu_core_buffer_release(af);
      if (!diff) return NULL;
      gpu_core_buffer *var_buf = gpu_na_binop_float(GPU_NA_MUL, diff, 1.0 / denom);
      gpu_core_buffer_release(diff);
      if (!var_buf || op == GPU_NA_REDUCE_VAR) return var_buf;
      gpu_core_buffer *std_buf = gpu_na_math(GPU_NA_MATH_SQRT, var_buf);
      gpu_core_buffer_release(var_buf);
      return std_buf;
    }

    /* Two-pass centered variance: mean((a - mean(a, keepdims: true))**2). */
    uint32_t kd_shape[GPU_CORE_MAX_DIMS];
    const uint32_t kd_ndim = target_shape(orig_ndim, orig_shape, mask, 1, kd_shape);
    gpu_core_buffer *mu = reduce_axes_basic(a, GPU_NA_REDUCE_MEAN, orig_ndim, orig_shape,
                                            desc, kcount, kd_ndim, kd_shape);
    if (!mu) return NULL;
    gpu_core_buffer *diff = gpu_na_binop(GPU_NA_SUB, a, mu);
    gpu_core_buffer_release(mu);
    if (!diff) return NULL;
    gpu_core_buffer *sq = gpu_na_binop(GPU_NA_MUL, diff, diff);
    gpu_core_buffer_release(diff);
    if (!sq) return NULL;
    gpu_core_buffer *ss = reduce_axes_basic(sq, GPU_NA_REDUCE_SUM, orig_ndim, orig_shape,
                                            desc, kcount, rndim, rshape);
    gpu_core_buffer_release(sq);
    if (!ss) return NULL;
    gpu_core_buffer *var_buf = gpu_na_binop_float(GPU_NA_MUL, ss, 1.0 / denom);
    gpu_core_buffer_release(ss);
    if (!var_buf || op == GPU_NA_REDUCE_VAR) return var_buf;
    gpu_core_buffer *std_buf = gpu_na_math(GPU_NA_MATH_SQRT, var_buf);
    gpu_core_buffer_release(var_buf);
    return std_buf;
  }

  return reduce_axes_basic(a, op, orig_ndim, orig_shape, desc, kcount, rndim, rshape);
}

gpu_core_buffer *gpu_na_reduce(gpu_core_buffer *a, long op, long axis) {
  int64_t ax = (int64_t)axis;
  return gpu_na_reduce_axes(a, op, 1, &ax, 0, 0.0);
}

long gpu_na_reduce_all_ex(gpu_core_buffer *a, long op, double ddof, double *fout, int64_t *iout) {
  if (check_operand(a, op) != 0) return -1;
  const long dtype = gpu_core_buffer_dtype(a);
  uint32_t n;
  if (na_len(a, &n) != 0) return -1;

  if (op == GPU_NA_REDUCE_SUM || op == GPU_NA_REDUCE_MEAN) {
    double total;
    if (dtype == GPU_CORE_DTYPE_FLOAT32) {
      if (gpu_na_sum_float(a, &total) != 0) return -1;
    } else {
      int64_t exact;
      if (gpu_na_sum_int(a, &exact) != 0) return -1;
      if (op == GPU_NA_REDUCE_SUM) {
        *iout = exact;
        return 1;
      }
      total = (double)exact;
    }
    *fout = op == GPU_NA_REDUCE_SUM ? total : total / (double)n;
    return 0;
  }

  if (op == GPU_NA_REDUCE_PROD) {
    if (n == 0) {
      if (dtype == GPU_CORE_DTYPE_FLOAT32) { *fout = 1.0; return 0; }
      *iout = 1;
      return 1;
    }
    if (dtype != GPU_CORE_DTYPE_FLOAT32) {
      gpu_core_buffer *r = run_passes_prod_i64(a, n);
      if (!r) return -1;
      const uint32_t *w = (const uint32_t *)gpu_core_buffer_map(r);
      if (!w) {
        gpu_core_buffer_release(r);
        return -1;
      }
      const uint64_t bits = ((uint64_t)w[1] << 32) | (uint64_t)w[0];
      *iout = (int64_t)bits;
      gpu_core_buffer_unmap(r);
      gpu_core_buffer_release(r);
      return 1;
    }
    /* float32 falls through to reduce_basic below. */
  }

  if (op == GPU_NA_REDUCE_PTP) {
    if (n == 0) {
      uint32_t shape[GPU_CORE_MAX_DIMS];
      char text[NA_SHAPE_TEXT];
      const uint32_t ndim = na_shape(a, shape);
      return gpu_core_fail(GPU_CORE_SHAPE, "ptp needs an element, and shape %s has none",
                           na_shape_text(text, ndim, shape));
    }
    double fmax = 0.0, fmin = 0.0;
    int64_t imax = 0, imin = 0;
    const long k1 = gpu_na_reduce_all_ex(a, GPU_NA_REDUCE_MAX, 0.0, &fmax, &imax);
    if (k1 < 0) return -1;
    const long k2 = gpu_na_reduce_all_ex(a, GPU_NA_REDUCE_MIN, 0.0, &fmin, &imin);
    if (k2 < 0) return -1;
    if (k1 == 0) {
      *fout = fmax - fmin;
      return 0;
    }
    *iout = imax - imin;
    return 1;
  }

  if (op == GPU_NA_REDUCE_VAR || op == GPU_NA_REDUCE_STD) {
    const double denom = (double)n - ddof;
    if (n == 0 || !(denom > 0.0)) {
      *fout = (double)NAN;
      return 0;
    }
    double mu = 0.0;
    if (gpu_na_reduce_all_ex(a, GPU_NA_REDUCE_MEAN, 0.0, &mu, NULL) < 0) return -1;
    gpu_core_buffer *diff = gpu_na_binop_float(GPU_NA_SUB, a, mu);
    if (!diff) return -1;
    gpu_core_buffer *sq = gpu_na_binop(GPU_NA_MUL, diff, diff);
    gpu_core_buffer_release(diff);
    if (!sq) return -1;
    double ss = 0.0;
    const long st = gpu_na_sum_float(sq, &ss);
    gpu_core_buffer_release(sq);
    if (st != 0) return -1;
    const double v = ss / denom;
    *fout = op == GPU_NA_REDUCE_STD ? sqrt(v) : v;
    return 0;
  }

  const uint32_t one = 1;
  gpu_core_buffer *r = reduce_basic(a, op, 1, n, 1, 1, &one, "");
  if (!r) return -1;
  const void *m = gpu_core_buffer_map(r);
  if (!m) {
    gpu_core_buffer_release(r);
    return -1;
  }
  const long rdtype = gpu_core_buffer_dtype(r);
  long kind;
  if (rdtype == GPU_CORE_DTYPE_FLOAT32) {
    *fout = gpu_na_load_float(m, rdtype, 0);
    kind = 0;
  } else {
    *iout = gpu_na_load_int(m, rdtype, 0);
    kind = 1;
  }
  gpu_core_buffer_unmap(r);
  gpu_core_buffer_release(r);
  return kind;
}

long gpu_na_reduce_all(gpu_core_buffer *a, long op, double *fout, int64_t *iout) {
  return gpu_na_reduce_all_ex(a, op, 0.0, fout, iout);
}

long gpu_na_unravel_index(int64_t index, long n, const int64_t *shape, int64_t *out) {
  if (n < 0 || n > GPU_NA_UNRAVEL_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "unravel_index takes 0 to %d extents, got %ld",
                         GPU_NA_UNRAVEL_MAX_DIMS, n);
  }
  int64_t size = 1;
  int zero = 0;
  for (long d = 0; d < n; d++) {
    if (shape[d] < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "unravel_index needs extents of 0 or more, got %lld",
                           (long long)shape[d]);
    }
    if (shape[d] == 0) zero = 1;
  }
  for (long d = 0; d < n && !zero; d++) {
    if (size > INT64_MAX / shape[d]) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
                           "unravel_index: the shape has more than 2**63 - 1 elements");
    }
    size *= shape[d];
  }
  if (zero) size = 0;
  if (index < 0 || index >= size) {
    return gpu_core_fail(GPU_CORE_INDEX, "index %lld is out of bounds for an array of size %lld",
                         (long long)index, (long long)size);
  }
  for (long d = n - 1; d >= 0; d--) {
    out[d] = index % shape[d];
    index /= shape[d];
  }
  return 0;
}
