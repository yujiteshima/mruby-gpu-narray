/* gpu_narray_reduce.c -- sum, mean, max, min, argmax and argmin along an
 * axis or over every element, on shader/reduce.comp; and unravel_index.
 *
 * An array is seen as [outer, len, inner] around the axis. A pass of
 * reduce.comp gives [nchunks, M] (M = outer * inner): each invocation
 * reduces up to `chunk` elements along the axis for one output. Passes are
 * run on the partials until one chunk is left, so a reduction is one
 * dispatch when there are enough outputs to keep the GPU busy, and a few
 * when there are not (over every element of a 640 x 480 frame: three).
 * Nothing is read back but by gpu_na_reduce_all, which waits for the batch.
 */
#include "gpu_narray_core_internal.h"
#include <math.h>

/* A pass aims at GPU_NA_REDUCE_PARALLEL invocations, each of which reduces
 * at least GPU_NA_REDUCE_MIN_CHUNK elements (or the whole axis, when it is
 * shorter) and at most GPU_NA_REDUCE_MAX_CHUNK. The V3D of the Raspberry
 * Pi 5 runs about 800 invocations at once, the Apple M6 several times as
 * many. The most bounds the error of a float32 sum: an invocation adds its
 * chunk one element after another, so where the outputs alone fill the GPU
 * a long axis still takes two passes. */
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
enum { ST_PAIRS = 1, ST_LAST = 2 };
enum { SPLIT_ONE_CHUNK = 0, SPLIT_ONE_ROW, SPLIT_GENERAL };
enum { AXIS_LAST = 0, AXIS_FIRST, AXIS_MIDDLE };

static const char *const op_names[] = {"sum", "mean", "max", "min", "argmax", "argmin"};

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

/* The dtype that reduce.comp writes for the result: float32 for the sums
 * and maxima of float32 and for every mean, the indices and the integer
 * sums, maxima and minima as Int32 words. */
static long written_dtype(long op, long dtype) {
  if (op == GPU_NA_REDUCE_MEAN) return GPU_CORE_DTYPE_FLOAT32;
  if (is_arg(op)) return GPU_CORE_DTYPE_INT32;
  return dtype == GPU_CORE_DTYPE_FLOAT32 ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32;
}

/* The dtype of the result as the caller gets it: max and min keep UInt8 and
 * UInt16, which reduce.comp writes as Int32 words. */
static long result_dtype(long op, long dtype) {
  if (op == GPU_NA_REDUCE_MAX || op == GPU_NA_REDUCE_MIN) return dtype;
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
      /* About GPU_NA_REDUCE_PARALLEL partials, or, where the outputs
       * alone fill the GPU, one for each GPU_NA_REDUCE_MAX_CHUNK elements. */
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
    /* A buffer that a recorded dispatch reads is freed after it has run. */
    if (in != a) gpu_core_buffer_release(in);
    if (st != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
    if (last) return out;

    /* The next pass reduces the partials [nchunks, m] along their first
     * dimension. */
    in = out;
    in_dtype = is_float ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32;
    pairs = wide ? (uint32_t)ST_PAIRS : 0u;
    axis = AXIS_FIRST;
    len = nchunks;
    step = m;
  }
}

/* What gpu_na_reduce and gpu_na_reduce_all check first. */
static long check_operand(const gpu_core_buffer *a, long op) {
  if (op < GPU_NA_REDUCE_SUM || op > GPU_NA_REDUCE_ARGMIN) {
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

/* The result of `op` over [outer, len, inner] into a new array of the
 * caller's dtype and the shape given: the passes, or what an empty axis or
 * an empty result gives. `axis_text` names the axis in the message for an
 * empty one ("along axis 1" or ""). */
static gpu_core_buffer *reduce(gpu_core_buffer *a, long op, uint32_t outer, uint32_t len,
                               uint32_t inner, uint32_t rndim, const uint32_t *rshape,
                               const char *axis_text) {
  const long dtype = gpu_core_buffer_dtype(a);
  const long rdtype = result_dtype(op, dtype);
  if (len == 0) {
    if (op != GPU_NA_REDUCE_SUM && op != GPU_NA_REDUCE_MEAN) {
      uint32_t shape[GPU_CORE_MAX_DIMS];
      char text[NA_SHAPE_TEXT];
      const uint32_t ndim = na_shape(a, shape);
      gpu_core_fail(GPU_CORE_SHAPE, "%s needs an element%s, and shape %s has none",
                    op_names[op], axis_text, na_shape_text(text, ndim, shape));
      return NULL;
    }
    /* sum: 0, NumPy's identity. mean: NaN, as NumPy gives (with a warning
     * that mruby has no way to give). */
    gpu_core_buffer *out = na_create(rdtype, rndim, rshape);
    if (!out) return NULL;
    const long st = op == GPU_NA_REDUCE_SUM ? gpu_na_fill_int(out, 0) : gpu_na_fill_float(out, NAN);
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
  /* max and min of UInt8 and UInt16: the Int32 words into the dtype. */
  gpu_core_buffer *narrow = na_copy(out, rdtype, rndim, rshape, 0, NULL, op_names[op]);
  gpu_core_buffer_release(out);
  return narrow;
}

gpu_core_buffer *gpu_na_reduce(gpu_core_buffer *a, long op, long axis) {
  if (check_operand(a, op) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  const long k = axis < 0 ? axis + (long)ndim : axis;
  if (k < 0 || k >= (long)ndim) {
    gpu_core_fail(GPU_CORE_INDEX, "axis %ld is out of bounds for an array of %u dimension%s",
                  axis, (unsigned)ndim, ndim == 1 ? "" : "s");
    return NULL;
  }
  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  uint32_t outer = 1, inner = 1, rshape[GPU_CORE_MAX_DIMS], rndim = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    if ((long)d < k) outer *= shape[d];
    if ((long)d > k) inner *= shape[d];
    if ((long)d != k) rshape[rndim++] = shape[d];
  }
  if (rndim == 0) rshape[rndim++] = 1;   /* one dimension in: [1] out */
  char axis_text[48];
  snprintf(axis_text, sizeof(axis_text), " along axis %ld", k);
  return reduce(a, op, outer, shape[k], inner, rndim, rshape, axis_text);
}

long gpu_na_reduce_all(gpu_core_buffer *a, long op, double *fout, int64_t *iout) {
  if (check_operand(a, op) != 0) return -1;
  const long dtype = gpu_core_buffer_dtype(a);
  uint32_t n;
  if (na_len(a, &n) != 0) return -1;

  /* The sums of every element are gpu_na_sum_float's and gpu_na_sum_int's,
   * added in double precision or exactly; the mean divides that sum. */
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

  const uint32_t one = 1;
  gpu_core_buffer *r = reduce(a, op, 1, n, 1, 1, &one, "");
  if (!r) return -1;
  /* Mapping runs the batch. */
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

long gpu_na_unravel_index(int64_t index, long n, const int64_t *shape, int64_t *out) {
  if (n < 0 || n > GPU_NA_UNRAVEL_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "unravel_index takes 0 to %d extents, got %ld",
                         GPU_NA_UNRAVEL_MAX_DIMS, n);
  }
  /* The size, which must fit in an int64 as NumPy's must fit in an intp. */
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
