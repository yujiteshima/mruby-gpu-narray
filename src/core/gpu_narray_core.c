/* gpu_narray_core.c -- the core's arrays: making them, their elements on the
 * host, element-wise arithmetic, copies (cast, reshape, slicing) and sums.
 * The transforms are in gpu_narray_fft.c, and the pipelines in
 * gpu_narray_pipelines.c.
 *
 * Element-wise operations, copies included, are one shader
 * (shader/elementwise.comp), built once per output dtype. Which operation a
 * dispatch is, the dtypes of its inputs and how an output element finds its
 * inputs choose the pipeline (ElementwiseVariant). Where each output element
 * reads its inputs is in push constants: that is what broadcasting and
 * slicing are. Complex arithmetic that the buffers do not give as they are
 * is in gpu_narray_complex.c, on shader/complex.comp.
 */

/* This file computes floats on the host (seq, sums, the conversions into an
 * element), and both forms must get the same bits on every machine: no
 * contraction into fused multiply-adds, which compilers may do by default
 * where the target has them. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include "gpu_narray_core_internal.h"

/* =========================================================================
 * Versions, start and stop
 * ========================================================================= */

long gpu_na_api_version(void) {
  return GPU_NA_API_VERSION;
}

long gpu_na_check_core(void) {
  const long have = gpu_core_api_version();
  const long major = have >> 16, minor = have & 0xffff;
  const int ok = major == GPU_CORE_API_VERSION_MAJOR &&
                 (major == 0 ? minor == GPU_CORE_API_VERSION_MINOR
                             : minor >= GPU_CORE_API_VERSION_MINOR);
  if (ok) return 0;
  const int runtime_is_older = GPU_CORE_API_VERSION_MAJOR > major ||
    (GPU_CORE_API_VERSION_MAJOR == major && GPU_CORE_API_VERSION_MINOR > minor);
  return gpu_core_fail(GPU_CORE_RUNTIME,
    "mruby-gpu-narray was built with the core API %d.%d of mruby-gpu-runtime "
    "(its copy of gpu_core.h), but the runtime provides %ld.%ld. %s",
    GPU_CORE_API_VERSION_MAJOR, GPU_CORE_API_VERSION_MINOR, major, minor,
    runtime_is_older ? "Update mruby-gpu-runtime."
                     : "Update mruby-gpu-narray, or build with an older mruby-gpu-runtime.");
}

long gpu_na_init(void) {
  return na_pipelines_init();
}

void gpu_na_shutdown(void) {
  na_fft_release();
  na_pipelines_release();
}

/* =========================================================================
 * Dtypes and shapes
 *
 * An array's dtype and shape are its buffer's, so nothing about an array is
 * kept anywhere else, and a buffer that another gem made is a full array.
 * ========================================================================= */

long gpu_na_is_complex(const gpu_core_buffer *buf) {
  return buf && (gpu_core_buffer_tag(buf) & GPU_NA_TAG_COMPLEX) ? 1 : 0;
}

const char *na_shape_text(char out[NA_SHAPE_TEXT], uint32_t ndim, const uint32_t *shape) {
  size_t used = 1;
  out[0] = '[';
  out[1] = '\0';
  for (uint32_t d = 0; d < ndim && d < GPU_CORE_MAX_DIMS; d++) {
    used += (size_t)snprintf(out + used, NA_SHAPE_TEXT - used, d ? ", %lu" : "%lu",
                             (unsigned long)shape[d]);
  }
  snprintf(out + used, NA_SHAPE_TEXT - used, "]");
  return out;
}

uint32_t na_shape(const gpu_core_buffer *buf, uint32_t shape[GPU_CORE_MAX_DIMS]) {
  const uint32_t ndim = (uint32_t)gpu_core_buffer_ndim(buf);
  for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
    shape[d] = d < ndim ? (uint32_t)gpu_core_buffer_dim(buf, (long)d) : 0;
  }
  return ndim;
}

long na_len(const gpu_core_buffer *buf, uint32_t *n) {
  const size_t count = gpu_core_buffer_count(buf);
  *n = 0;   /* set on every path: the compiler cannot know gpu_core_fail() is never 0 */
  if ((uint64_t)count > (uint64_t)UINT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "the array has more than 2**32 - 1 elements");
  }
  *n = (uint32_t)count;
  return 0;
}

int64_t gpu_na_count(const gpu_core_buffer *buf) {
  uint32_t n;
  if (na_len(buf, &n) != 0) return -1;
  return (int64_t)n;
}

/* The number of elements of a shape, leaving out dimension `skip` (-1 for
 * none): 0 if an extent is 0, whatever the others are and in whatever order,
 * as in the runtime; else the product, or NA_TOO_MANY once it passes what an
 * array can hold. So the product never overflows. */
static uint64_t shape_count(uint32_t ndim, const uint32_t *shape, int skip) {
  uint64_t count = 1;
  for (uint32_t d = 0; d < ndim; d++) {
    if ((int)d != skip && shape[d] == 0) return 0;
  }
  for (uint32_t d = 0; d < ndim; d++) {
    if ((int)d == skip) continue;
    count *= shape[d];
    if (count > (uint64_t)UINT32_MAX) return NA_TOO_MANY;
  }
  return count;
}

long gpu_na_check_ndim(int64_t ndim) {
  if (ndim < 1 || ndim > GPU_CORE_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_SHAPE, "a shape has 1 to %d dimensions, got %lld",
                         GPU_CORE_MAX_DIMS, (long long)ndim);
  }
  return 0;
}

long gpu_na_check_extent(int64_t extent) {
  if (extent < 0) return gpu_core_fail(GPU_CORE_ARGUMENT, "negative array size");
  if ((uint64_t)extent > (uint64_t)UINT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "array size %lld exceeds the maximum of %lld",
                         (long long)extent, (long long)UINT32_MAX);
  }
  return 0;
}

gpu_core_buffer *na_create(long dtype, uint32_t ndim, const uint32_t *shape) {
  /* Element counts are uint32_t on the GPU side. An array with an extent of
   * 0 has no elements, however large its other extents are. */
  if (shape_count(ndim, shape, -1) == NA_TOO_MANY) {
    char text[NA_SHAPE_TEXT];
    gpu_core_fail(GPU_CORE_ARGUMENT, "an array of shape %s exceeds the maximum of %lld elements",
                  na_shape_text(text, ndim, shape), (long long)UINT32_MAX);
    return NULL;
  }
  if (na_pipelines_init() != 0) return NULL;
  return gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, dtype, ndim,
                                ndim > 0 ? shape[0] : 0, ndim > 1 ? shape[1] : 0,
                                ndim > 2 ? shape[2] : 0, ndim > 3 ? shape[3] : 0);
}

/* A shape from the caller into `shape`; 0 or -1. */
static long read_shape(long ndim, const int64_t *in, uint32_t shape[GPU_CORE_MAX_DIMS]) {
  if (gpu_na_check_ndim(ndim) != 0) return -1;
  for (long d = 0; d < ndim; d++) {
    if (gpu_na_check_extent(in[d]) != 0) return -1;
    shape[d] = (uint32_t)in[d];
  }
  return 0;
}

gpu_core_buffer *gpu_na_create(long dtype, long ndim, const int64_t *shape) {
  uint32_t s[GPU_CORE_MAX_DIMS];
  if (read_shape(ndim, shape, s) != 0) return NULL;
  return na_create(dtype, (uint32_t)ndim, s);
}

gpu_core_buffer *gpu_na_create_complex(long ndim, const int64_t *shape) {
  uint32_t s[GPU_CORE_MAX_DIMS];
  if (ndim >= GPU_CORE_MAX_DIMS) {
    gpu_core_fail(GPU_CORE_SHAPE, "a complex array has 1 to %d dimensions, got %ld",
                  GPU_CORE_MAX_DIMS - 1, ndim);
    return NULL;
  }
  if (read_shape(ndim, shape, s) != 0) return NULL;
  s[ndim] = 2;   /* (re, im) */
  gpu_core_buffer *buf = na_create(GPU_CORE_DTYPE_FLOAT32, (uint32_t)ndim + 1, s);
  if (buf) gpu_core_buffer_set_tag(buf, gpu_core_buffer_tag(buf) | GPU_NA_TAG_COMPLEX);
  return buf;
}

gpu_core_buffer *gpu_na_frombuffer(long dtype, long is_complex,
                                   const char *data, size_t size,
                                   int64_t count, int64_t offset) {
  size_t es;
  if (is_complex) {
    if (dtype != GPU_CORE_DTYPE_FLOAT32) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "frombuffer: complex buffer requires float32 dtype, got %ld", dtype);
      return NULL;
    }
    es = 2 * sizeof(float);
  } else {
    if (dtype < 0 || dtype >= GPU_CORE_DTYPE_COUNT) {
      gpu_core_fail(GPU_CORE_TYPE, "mruby-gpu-narray: an array of dtype %ld", dtype);
      return NULL;
    }
    es = gpu_core_dtype_size(dtype);
  }
  if (offset < 0) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "frombuffer: offset must be >= 0, got %lld",
                  (long long)offset);
    return NULL;
  }
  if ((uint64_t)offset > (uint64_t)size) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "frombuffer: offset (%lld) exceeds buffer size (%llu)",
                  (long long)offset, (unsigned long long)size);
    return NULL;
  }
  const size_t rem = size - (size_t)offset;
  int64_t elem_count;
  if (count < -1) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "frombuffer: count must be >= -1, got %lld",
                  (long long)count);
    return NULL;
  } else if (count == -1) {
    if (rem % es != 0) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "frombuffer: buffer size (%llu) must be a multiple of element size (%llu)",
                    (unsigned long long)rem, (unsigned long long)es);
      return NULL;
    }
    const uint64_t n = (uint64_t)(rem / es);
    if (n > (uint64_t)UINT32_MAX) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "array size %llu exceeds the maximum of %lld",
                    (unsigned long long)n, (long long)UINT32_MAX);
      return NULL;
    }
    elem_count = (int64_t)n;
  } else {
    if ((uint64_t)count > (uint64_t)UINT32_MAX) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "array size %lld exceeds the maximum of %lld",
                    (long long)count, (long long)UINT32_MAX);
      return NULL;
    }
    if ((uint64_t)count > (uint64_t)(rem / es)) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "frombuffer: buffer is smaller than requested size (%llu bytes needed, %llu available)",
                    (unsigned long long)((uint64_t)count * (uint64_t)es),
                    (unsigned long long)rem);
      return NULL;
    }
    elem_count = count;
  }
  if (elem_count > 0 && !data) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "frombuffer: null data pointer with non-zero length");
    return NULL;
  }
  gpu_core_buffer *buf = is_complex
    ? gpu_na_create_complex(1, &elem_count)
    : gpu_na_create(dtype, 1, &elem_count);
  if (!buf) return NULL;
  if (elem_count > 0) {
    void *m = gpu_core_buffer_map(buf);
    if (!m) {
      gpu_core_buffer_release(buf);
      return NULL;
    }
    memcpy(m, data + (size_t)offset, (size_t)elem_count * es);
    gpu_core_buffer_unmap(buf);
  }
  return buf;
}

/* =========================================================================
 * Elements on the host
 *
 * Into an integer array, an integer wraps around (the low bits are kept),
 * and a float is truncated toward zero and saturated to the dtype's range,
 * with NaN as 0: the same rule as the cast shader.
 * ========================================================================= */

static int64_t double_to_int(double f, double lo, double hi) {
  if (f != f) return 0;
  if (f <= lo) return (int64_t)lo;
  if (f >= hi) return (int64_t)hi;
  return (int64_t)f;
}

void gpu_na_store_int(void *m, long dtype, int64_t i, int64_t v) {
  switch (dtype) {
    case GPU_CORE_DTYPE_UINT8:  ((uint8_t *)m)[i]  = (uint8_t)(uint64_t)v;  break;
    case GPU_CORE_DTYPE_UINT16: ((uint16_t *)m)[i] = (uint16_t)(uint64_t)v; break;
    case GPU_CORE_DTYPE_INT32:  ((uint32_t *)m)[i] = (uint32_t)(uint64_t)v; break;
    default:                    ((float *)m)[i]    = (float)(double)v;      break;
  }
}

void gpu_na_store_float(void *m, long dtype, int64_t i, double f) {
  switch (dtype) {
    case GPU_CORE_DTYPE_UINT8:
      ((uint8_t *)m)[i] = (uint8_t)(uint64_t)double_to_int(f, 0.0, 255.0);
      break;
    case GPU_CORE_DTYPE_UINT16:
      ((uint16_t *)m)[i] = (uint16_t)(uint64_t)double_to_int(f, 0.0, 65535.0);
      break;
    case GPU_CORE_DTYPE_INT32:
      ((uint32_t *)m)[i] = (uint32_t)(uint64_t)double_to_int(f, -2147483648.0, 2147483647.0);
      break;
    default:
      ((float *)m)[i] = (float)f;
      break;
  }
}

int64_t gpu_na_load_int(const void *m, long dtype, int64_t i) {
  switch (dtype) {
    case GPU_CORE_DTYPE_UINT8:  return ((const uint8_t *)m)[i];
    case GPU_CORE_DTYPE_UINT16: return ((const uint16_t *)m)[i];
    case GPU_CORE_DTYPE_INT32:  return ((const int32_t *)m)[i];
    default: {
      /* Truncated, and saturated to int64_t: 2**63 is the first float past it. */
      const double f = (double)((const float *)m)[i];
      if (f != f) return 0;
      if (f >= 9223372036854775808.0) return INT64_MAX;
      if (f <= -9223372036854775808.0) return INT64_MIN;
      return (int64_t)f;
    }
  }
}

double gpu_na_load_float(const void *m, long dtype, int64_t i) {
  switch (dtype) {
    case GPU_CORE_DTYPE_UINT8:  return (double)((const uint8_t *)m)[i];
    case GPU_CORE_DTYPE_UINT16: return (double)((const uint16_t *)m)[i];
    case GPU_CORE_DTYPE_INT32:  return (double)((const int32_t *)m)[i];
    default:                    return (double)((const float *)m)[i];
  }
}

static long fill(gpu_core_buffer *buf, int is_int, int64_t iv, double fv) {
  uint32_t n;
  if (na_len(buf, &n) != 0) return -1;
  if (n == 0) return 0;
  const long dtype = gpu_core_buffer_dtype(buf);
  char *m = (char *)gpu_core_buffer_map(buf);
  if (!m) return -1;
  if (is_int) gpu_na_store_int(m, dtype, 0, iv);
  else gpu_na_store_float(m, dtype, 0, fv);
  const size_t es = gpu_core_dtype_size(dtype);
  for (uint32_t i = 1; i < n; i++) memcpy(m + i * es, m, es);
  gpu_core_buffer_unmap(buf);
  return 0;
}

long gpu_na_fill_int(gpu_core_buffer *buf, int64_t value) {
  return fill(buf, 1, value, 0.0);
}

long gpu_na_fill_float(gpu_core_buffer *buf, double value) {
  return fill(buf, 0, 0, value);
}

long gpu_na_seq_int(gpu_core_buffer *buf, int64_t start, int64_t step) {
  const long dtype = gpu_core_buffer_dtype(buf);
  if (dtype == GPU_CORE_DTYPE_FLOAT32) return gpu_na_seq_float(buf, (double)start, (double)step);
  uint32_t n;
  if (na_len(buf, &n) != 0) return -1;
  if (n == 0) return 0;
  void *m = gpu_core_buffer_map(buf);
  if (!m) return -1;
  /* Added modulo 2**64, and stored modulo the dtype's range. */
  const uint64_t s = (uint64_t)start, d = (uint64_t)step;
  switch (dtype) {
    case GPU_CORE_DTYPE_UINT8:  for (uint32_t i = 0; i < n; i++) ((uint8_t *)m)[i]  = (uint8_t)(s + d * i);  break;
    case GPU_CORE_DTYPE_UINT16: for (uint32_t i = 0; i < n; i++) ((uint16_t *)m)[i] = (uint16_t)(s + d * i); break;
    default:                    for (uint32_t i = 0; i < n; i++) ((uint32_t *)m)[i] = (uint32_t)(s + d * i); break;
  }
  gpu_core_buffer_unmap(buf);
  return 0;
}

long gpu_na_seq_float(gpu_core_buffer *buf, double start, double step) {
  uint32_t n;
  if (na_len(buf, &n) != 0) return -1;
  if (n == 0) return 0;
  const long dtype = gpu_core_buffer_dtype(buf);
  void *m = gpu_core_buffer_map(buf);
  if (!m) return -1;
  for (uint32_t i = 0; i < n; i++) {
    const double v = start + step * (double)i;
    if (dtype == GPU_CORE_DTYPE_FLOAT32) ((float *)m)[i] = (float)v;
    else gpu_na_store_float(m, dtype, i, v);
  }
  gpu_core_buffer_unmap(buf);
  return 0;
}

/* =========================================================================
 * Element-wise operations (run on the GPU)
 * ========================================================================= */

static const char *const op_label[] = { "add", "sub", "mul", "div" };

/* How many elements one 32-bit word of a buffer holds. */
static uint32_t elems_per_word(long dtype) {
  return dtype == GPU_CORE_DTYPE_UINT8 ? 4 : dtype == GPU_CORE_DTYPE_UINT16 ? 2 : 1;
}

/* Record c = a (op) b. `b` is NULL for a scalar (`bkind` says which) and for
 * a copy; the binding still needs a buffer, so `a` is bound there and not
 * read. `rank` is 0 when output element i reads a[i] and b[i], and otherwise
 * what na_push_index returned. One invocation writes one word of c, so the
 * dispatch covers c's words, not its elements. 0 or -1. */
static long elementwise_dispatch(uint32_t op, uint32_t bkind, uint32_t rank,
                                 gpu_core_buffer *a, gpu_core_buffer *b, gpu_core_buffer *c,
                                 ElementwisePush *push, const char *label) {
  /* What the pipeline does not read is 0, so that fewer pipelines are made. */
  ElementwiseVariant variant = {
    .spec = { op, (uint32_t)gpu_core_buffer_dtype(a), b ? (uint32_t)gpu_core_buffer_dtype(b) : 0,
              bkind, rank, rank > 1 },
    .out = (uint32_t)gpu_core_buffer_dtype(c),
  };
  /* The shader divides by the last rank - 1 extents, and shifts instead when
   * they are all powers of two. */
  for (uint32_t d = 5 - rank; rank > 1 && d < 4; d++) {
    if ((push->oshape[d] & (push->oshape[d] - 1)) != 0) variant.spec[5] = 0;
  }
  if (na_len(c, &push->n) != 0) return -1;
  const uint32_t epw = elems_per_word((long)variant.out);
  const uint32_t words = push->n / epw + (push->n % epw ? 1 : 0);
  gpu_core_buffer *bufs[3] = {a, b ? b : a, c};
  return na_dispatch_elementwise(&variant, label, bufs, push, sizeof(*push),
                                 words / 256 + (words % 256 ? 1 : 0));
}

/* The steps of an operand of shape `shape` broadcast to an output of `ndim`
 * dimensions, aligned at the last one: its row-major stride where it has the
 * dimension, and 0 where it is missing or has extent 1, so that every output
 * index reads its one element there. */
void na_broadcast_strides(uint32_t ndim, uint32_t opnd_ndim, const uint32_t *shape,
                          uint32_t str[GPU_CORE_MAX_DIMS]) {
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
uint32_t na_push_index(ElementwisePush *push, uint32_t ndim, const uint32_t *shape,
                       const uint32_t *astr, const uint32_t *bstr) {
  uint32_t os[GPU_CORE_MAX_DIMS], as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS], rank = 0;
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
static long promote(long a, long b) {
  static const int rank[GPU_CORE_DTYPE_COUNT] = {
    [GPU_CORE_DTYPE_UINT8] = 0, [GPU_CORE_DTYPE_UINT16] = 1,
    [GPU_CORE_DTYPE_INT32] = 2, [GPU_CORE_DTYPE_FLOAT32] = 3,
  };
  return rank[a] >= rank[b] ? a : b;
}

static long check_op(long op) {
  if (op < GPU_NA_ADD || op > GPU_NA_DIV) {
    /* -1 written out, so that the compiler knows `op` indexes op_label[]
     * only when this returns 0. */
    gpu_core_fail(GPU_CORE_ARGUMENT, "mruby-gpu-narray: unknown operation %ld", op);
    return -1;
  }
  return 0;
}

static long check_dtype(const gpu_core_buffer *buf) {
  const long dtype = gpu_core_buffer_dtype(buf);
  if (dtype < 0 || dtype >= GPU_CORE_DTYPE_COUNT) {
    return gpu_core_fail(GPU_CORE_TYPE, "mruby-gpu-narray: an array of dtype %ld", dtype);
  }
  return 0;
}

long na_check_complex_partner(uint32_t ndim) {
  if (ndim >= GPU_CORE_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_SHAPE,
      "an array of %d dimensions cannot be combined with a complex array, which has at most %d",
      GPU_CORE_MAX_DIMS, GPU_CORE_MAX_DIMS - 1);
  }
  return 0;
}

/* The shape of a real operand next to a complex one: S becomes S + [1]. */
static long append_unit_dim(uint32_t *ndim, uint32_t shape[GPU_CORE_MAX_DIMS]) {
  if (na_check_complex_partner(*ndim) != 0) return -1;
  shape[(*ndim)++] = 1;
  return 0;
}

long na_fail_broadcast(uint32_t an, const uint32_t *as, uint32_t bn, const uint32_t *bs,
                       const char *label) {
  char at[NA_SHAPE_TEXT], bt[NA_SHAPE_TEXT];
  return gpu_core_fail(GPU_CORE_SHAPE, "shapes %s and %s do not broadcast (%s)",
                       na_shape_text(at, an, as), na_shape_text(bt, bn, bs), label);
}

static void set_complex(gpu_core_buffer *buf) {
  gpu_core_buffer_set_tag(buf, gpu_core_buffer_tag(buf) | GPU_NA_TAG_COMPLEX);
}

gpu_core_buffer *gpu_na_binop(long op, gpu_core_buffer *a, gpu_core_buffer *b) {
  if (check_op(op) != 0 || check_dtype(a) != 0 || check_dtype(b) != 0) return NULL;
  const char *label = op_label[op];

  /* A complex array of shape S is a float32 buffer of shape S + [2]. Two of
   * them add and subtract as they are, and a real array multiplies both
   * parts of a complex one, which is broadcasting once its shape is S + [1]:
   * those run here, on the buffers. The rest is complex arithmetic
   * (gpu_narray_complex.c). */
  const int ac = (int)gpu_na_is_complex(a), bc = (int)gpu_na_is_complex(b);
  const int on_buffers = ac && bc ? op == GPU_NA_ADD || op == GPU_NA_SUB : op == GPU_NA_MUL;
  if ((ac || bc) && !on_buffers) return na_complex_binop(op, a, b, label);
  uint32_t as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS], os[GPU_CORE_MAX_DIMS];
  uint32_t an = na_shape(a, as), bn = na_shape(b, bs);
  if (ac && !bc && append_unit_dim(&bn, bs) != 0) return NULL;
  if (bc && !ac && append_unit_dim(&an, as) != 0) return NULL;

  /* Shapes are aligned at their last dimension. Two extents fit when they
   * are equal or one of them is 1. */
  const uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) {
      /* The shapes as the caller sees them: without the part dimension. */
      na_fail_broadcast(an - (ac || bc), as, bn - (ac || bc), bs, label);
      return NULL;
    }
    os[on - k] = ea == 1 ? eb : ea;
  }

  const long out = promote(gpu_core_buffer_dtype(a), gpu_core_buffer_dtype(b));
  gpu_core_buffer *c = na_create(out, on, os);
  if (!c) return NULL;
  if (ac || bc) set_complex(c);

  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  uint32_t rank = 0, na, nb, nc;
  if (na_len(a, &na) != 0 || na_len(c, &nc) != 0 || na_len(b, &nb) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  /* An operand with as many elements as the output is not broadcast. */
  if (na != nc || nb != nc) {
    uint32_t astr[GPU_CORE_MAX_DIMS], bstr[GPU_CORE_MAX_DIMS];
    na_broadcast_strides(on, an, as, astr);
    na_broadcast_strides(on, bn, bs, bstr);
    rank = na_push_index(&push, on, os, astr, bstr);
  }
  if (elementwise_dispatch((uint32_t)op, ELEMENTWISE_B_ARRAY, rank, a, b, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

/* c = a (op) scalar, where `scalar` holds the value as the shader reads it:
 * a float32 for an output of float32, an int32 otherwise. */
static gpu_core_buffer *scalar_dispatch(long op, gpu_core_buffer *a, long out, uint32_t scalar,
                                        const char *label) {
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  gpu_core_buffer *c = na_create(out, ndim, shape);
  if (!c) return NULL;
  if (gpu_na_is_complex(a)) set_complex(c);
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.scalar = scalar;
  if (elementwise_dispatch((uint32_t)op, ELEMENTWISE_B_SCALAR, 0, a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

static uint32_t float_bits(double value) {
  const float f = (float)value;
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

/* a (op) a float32, for a float32 or a complex array. A real number scales
 * both parts of a complex array on the buffer; the rest is complex
 * arithmetic. */
static gpu_core_buffer *float_op(long op, gpu_core_buffer *a, uint32_t bits, const char *label) {
  if (gpu_na_is_complex(a) && op != GPU_NA_MUL) return na_complex_scalar(op, a, bits, label);
  return scalar_dispatch(op, a, GPU_CORE_DTYPE_FLOAT32, bits, label);
}

static gpu_core_buffer *int_op(long op, gpu_core_buffer *a, int64_t value, const char *label) {
  if (check_op(op) != 0 || check_dtype(a) != 0) return NULL;
  const long adt = gpu_core_buffer_dtype(a);
  if (adt == GPU_CORE_DTYPE_FLOAT32) return float_op(op, a, float_bits((double)value), label);
  /* Integer arithmetic runs in 32 bits and the store keeps the low bits. */
  if (value < INT32_MIN || value > INT32_MAX) {
    gpu_core_fail(GPU_CORE_RANGE, "integer scalar %lld does not fit in 32 bits", (long long)value);
    return NULL;
  }
  return scalar_dispatch(op, a, adt, (uint32_t)(int32_t)value, label);
}

gpu_core_buffer *gpu_na_binop_int(long op, gpu_core_buffer *a, int64_t value) {
  if (check_op(op) != 0) return NULL;
  return int_op(op, a, value, op_label[op]);
}

gpu_core_buffer *gpu_na_binop_float(long op, gpu_core_buffer *a, double value) {
  if (check_op(op) != 0 || check_dtype(a) != 0) return NULL;
  return float_op(op, a, float_bits(value), op_label[op]);
}

/* c = scalar (op) a on elementwise.comp (BKIND = B_LSCALAR). */
static gpu_core_buffer *lscalar_dispatch(long op, uint32_t scalar, gpu_core_buffer *a, long out,
                                         const char *label) {
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  gpu_core_buffer *c = na_create(out, ndim, shape);
  if (!c) return NULL;
  if (gpu_na_is_complex(a)) set_complex(c);
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.scalar = scalar;
  if (elementwise_dispatch((uint32_t)op, ELEMENTWISE_B_LSCALAR, 0, a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

static gpu_core_buffer *rfloat_op(long op, uint32_t bits, gpu_core_buffer *a, const char *label) {
  if (gpu_na_is_complex(a)) return na_complex_lscalar(op, bits, a, label);
  return lscalar_dispatch(op, bits, a, GPU_CORE_DTYPE_FLOAT32, label);
}

gpu_core_buffer *gpu_na_rbinop_int(long op, int64_t value, gpu_core_buffer *a) {
  if (check_op(op) != 0 || check_dtype(a) != 0) return NULL;
  if (op == GPU_NA_ADD || op == GPU_NA_MUL) return gpu_na_binop_int(op, a, value);
  const long adt = gpu_core_buffer_dtype(a);
  if (adt == GPU_CORE_DTYPE_FLOAT32) return rfloat_op(op, float_bits((double)value), a, op_label[op]);
  if (value < INT32_MIN || value > INT32_MAX) {
    gpu_core_fail(GPU_CORE_RANGE, "integer scalar %lld does not fit in 32 bits", (long long)value);
    return NULL;
  }
  return lscalar_dispatch(op, (uint32_t)(int32_t)value, a, adt, op_label[op]);
}

gpu_core_buffer *gpu_na_rbinop_float(long op, double value, gpu_core_buffer *a) {
  if (check_op(op) != 0 || check_dtype(a) != 0) return NULL;
  if (op == GPU_NA_ADD || op == GPU_NA_MUL) return gpu_na_binop_float(op, a, value);
  return rfloat_op(op, float_bits(value), a, op_label[op]);
}

gpu_core_buffer *gpu_na_neg(gpu_core_buffer *a) {
  return int_op(GPU_NA_MUL, a, -1, "neg");
}

/* =========================================================================
 * Element-wise math: sin, cos, sqrt, exp, log, and real abs
 * ========================================================================= */

static const char *const math_label[] = { "sin", "cos", "sqrt", "exp", "log" };

gpu_core_buffer *gpu_na_math(long op, gpu_core_buffer *a) {
  if (op < GPU_NA_MATH_SIN || op > GPU_NA_MATH_LOG) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "mruby-gpu-narray: unknown math operation %ld", op);
    return NULL;
  }
  const char *label = math_label[op];
  if (gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on real arrays", label);
    return NULL;
  }
  if (check_dtype(a) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  gpu_core_buffer *c = na_create(GPU_CORE_DTYPE_FLOAT32, ndim, shape);
  if (!c) return NULL;
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  const uint32_t ew_op = (uint32_t)(ELEMENTWISE_OP_SIN + op);
  if (elementwise_dispatch(ew_op, ELEMENTWISE_B_NONE, 0, a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *na_real_abs(gpu_core_buffer *a) {
  if (check_dtype(a) != 0) return NULL;
  const long dt = gpu_core_buffer_dtype(a);
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  /* Unsigned dtypes are non-negative, so abs is a copy (reusing OP_COPY). */
  if (dt == GPU_CORE_DTYPE_UINT8 || dt == GPU_CORE_DTYPE_UINT16) {
    return na_copy(a, dt, ndim, shape, 0, NULL, "abs");
  }
  gpu_core_buffer *c = na_create(dt, ndim, shape);
  if (!c) return NULL;
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  if (elementwise_dispatch(ELEMENTWISE_OP_ABS, ELEMENTWISE_B_NONE, 0, a, NULL, c, &push, "abs") != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

/* =========================================================================
 * Element-wise comparisons -> GPU::UInt8 (0 or 1)
 * ========================================================================= */

static const char *const cmp_label[] = { "eq", "ne", "lt", "le", "gt", "ge" };

static long check_cmp(long op) {
  if (op < GPU_NA_CMP_EQ || op > GPU_NA_CMP_GE) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "mruby-gpu-narray: unknown comparison %ld", op);
    return -1;
  }
  return 0;
}

static long compare_dispatch(uint32_t op, uint32_t adtype, uint32_t bdtype, uint32_t bkind,
                             uint32_t rank, gpu_core_buffer *a, gpu_core_buffer *b,
                             gpu_core_buffer *c, ElementwisePush *push, const char *label) {
  ElementwiseVariant variant = {
    .spec = { op, adtype, bdtype, bkind, rank, rank > 1 },
    .out = ELEMENTWISE_OUT_COMPARE,
  };
  for (uint32_t d = 5 - rank; rank > 1 && d < 4; d++) {
    if ((push->oshape[d] & (push->oshape[d] - 1)) != 0) variant.spec[5] = 0;
  }
  if (na_len(c, &push->n) != 0) return -1;
  const uint32_t words = push->n / 4 + (push->n % 4 ? 1 : 0);
  gpu_core_buffer *bufs[3] = {a, b ? b : a, c};
  return na_dispatch_elementwise(&variant, label, bufs, push, sizeof(*push),
                                 words / 256 + (words % 256 ? 1 : 0));
}

gpu_core_buffer *gpu_na_cmp(long op, gpu_core_buffer *a, gpu_core_buffer *b) {
  if (check_cmp(op) != 0 || check_dtype(a) != 0 || check_dtype(b) != 0) return NULL;
  const char *label = cmp_label[op];
  if (gpu_na_is_complex(a) || gpu_na_is_complex(b)) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on real arrays", label);
    return NULL;
  }
  uint32_t as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS], os[GPU_CORE_MAX_DIMS];
  const uint32_t an = na_shape(a, as), bn = na_shape(b, bs);
  const uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) {
      na_fail_broadcast(an, as, bn, bs, label);
      return NULL;
    }
    os[on - k] = ea == 1 ? eb : ea;
  }
  gpu_core_buffer *c = na_create(GPU_CORE_DTYPE_UINT8, on, os);
  if (!c) return NULL;
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  uint32_t rank = 0, na, nb, nc;
  if (na_len(a, &na) != 0 || na_len(b, &nb) != 0 || na_len(c, &nc) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  if (nc == 0) return c;
  if (na != nc || nb != nc) {
    uint32_t astr[GPU_CORE_MAX_DIMS], bstr[GPU_CORE_MAX_DIMS];
    na_broadcast_strides(on, an, as, astr);
    na_broadcast_strides(on, bn, bs, bstr);
    rank = na_push_index(&push, on, os, astr, bstr);
  }
  if (compare_dispatch((uint32_t)op, (uint32_t)gpu_core_buffer_dtype(a),
                       (uint32_t)gpu_core_buffer_dtype(b), ELEMENTWISE_B_ARRAY,
                       rank, a, b, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

static gpu_core_buffer *cmp_scalar(long op, gpu_core_buffer *a, uint32_t bdtype, uint32_t scalar) {
  const char *label = cmp_label[op];
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  gpu_core_buffer *c = na_create(GPU_CORE_DTYPE_UINT8, ndim, shape);
  if (!c) return NULL;
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.scalar = scalar;
  if (compare_dispatch((uint32_t)op, (uint32_t)gpu_core_buffer_dtype(a), bdtype,
                       ELEMENTWISE_B_SCALAR, 0, a, NULL, c, &push, label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *gpu_na_cmp_int(long op, gpu_core_buffer *a, int64_t value) {
  if (check_cmp(op) != 0 || check_dtype(a) != 0) return NULL;
  if (gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on real arrays", cmp_label[op]);
    return NULL;
  }
  const long adt = gpu_core_buffer_dtype(a);
  if (adt == GPU_CORE_DTYPE_FLOAT32) {
    return cmp_scalar(op, a, GPU_CORE_DTYPE_FLOAT32, float_bits((double)value));
  }
  if (value < INT32_MIN || value > INT32_MAX) {
    gpu_core_fail(GPU_CORE_RANGE, "integer scalar %lld does not fit in 32 bits", (long long)value);
    return NULL;
  }
  return cmp_scalar(op, a, GPU_CORE_DTYPE_INT32, (uint32_t)(int32_t)value);
}

gpu_core_buffer *gpu_na_cmp_float(long op, gpu_core_buffer *a, double value) {
  if (check_cmp(op) != 0 || check_dtype(a) != 0) return NULL;
  if (gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on real arrays", cmp_label[op]);
    return NULL;
  }
  return cmp_scalar(op, a, GPU_CORE_DTYPE_FLOAT32, float_bits(value));
}

/* =========================================================================
 * Selection: GPU.where(cond, a, b)
 * ========================================================================= */

static uint32_t push_index3(WherePush *push, uint32_t ndim, const uint32_t *shape,
                            const uint32_t *cstr, const uint32_t *astr, const uint32_t *bstr) {
  uint32_t os[GPU_CORE_MAX_DIMS], cs[GPU_CORE_MAX_DIMS], as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS];
  uint32_t rank = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    uint32_t sc = cstr[d], sa = astr[d], sb = bstr[d];
    if (shape[d] == 1) continue;
    if (rank > 0 && cs[rank - 1] == sc * shape[d] &&
        as[rank - 1] == sa * shape[d] && bs[rank - 1] == sb * shape[d]) {
      os[rank - 1] *= shape[d];
      cs[rank - 1] = sc;
      as[rank - 1] = sa;
      bs[rank - 1] = sb;
    } else {
      os[rank] = shape[d]; cs[rank] = sc; as[rank] = sa; bs[rank] = sb;
      rank++;
    }
  }
  for (uint32_t d = 0; d < 4; d++) {
    push->oshape[d] = 1;
    push->cstr[d] = push->astr[d] = push->bstr[d] = 0;
  }
  for (uint32_t d = 0; d < rank; d++) {
    push->oshape[4 - rank + d] = os[d];
    push->cstr[4 - rank + d] = cs[d];
    push->astr[4 - rank + d] = as[d];
    push->bstr[4 - rank + d] = bs[d];
  }
  return rank ? rank : 1;
}

static long broadcast_pair(uint32_t an, const uint32_t *as, uint32_t bn, const uint32_t *bs,
                           uint32_t *on_out, uint32_t os[GPU_CORE_MAX_DIMS], const char *label) {
  const uint32_t on = an > bn ? an : bn;
  for (uint32_t k = 1; k <= on; k++) {
    uint32_t ea = k <= an ? as[an - k] : 1;
    uint32_t eb = k <= bn ? bs[bn - k] : 1;
    if (ea != eb && ea != 1 && eb != 1) return na_fail_broadcast(an, as, bn, bs, label);
    os[on - k] = ea == 1 ? eb : ea;
  }
  *on_out = on;
  return 0;
}

static gpu_core_buffer *where_impl(gpu_core_buffer *cond,
                                   gpu_core_buffer *a, long a_is_float, int64_t a_int, double a_float,
                                   gpu_core_buffer *b, long b_is_float, int64_t b_int, double b_float) {
  if (check_dtype(cond) != 0) return NULL;
  if (a && check_dtype(a) != 0) return NULL;
  if (b && check_dtype(b) != 0) return NULL;
  if (gpu_na_is_complex(cond) || (a && gpu_na_is_complex(a)) || (b && gpu_na_is_complex(b))) {
    gpu_core_fail(GPU_CORE_TYPE, "GPU.where works on real arrays; use #real and #imag for GPU::SComplex");
    return NULL;
  }

  uint32_t cs[GPU_CORE_MAX_DIMS], as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS];
  uint32_t ts[GPU_CORE_MAX_DIMS], os[GPU_CORE_MAX_DIMS];
  const uint32_t cn = na_shape(cond, cs);
  uint32_t an = 0, bn = 0, tn = cn, on = cn;
  memcpy(ts, cs, sizeof(ts));
  if (a) {
    an = na_shape(a, as);
    if (broadcast_pair(cn, cs, an, as, &tn, ts, "where") != 0) return NULL;
  }
  memcpy(os, ts, sizeof(os));
  on = tn;
  if (b) {
    bn = na_shape(b, bs);
    if (broadcast_pair(tn, ts, bn, bs, &on, os, "where") != 0) return NULL;
  }

  /* Promote output dtype from a and b. */
  long out_dt;
  if (a && b) {
    out_dt = promote(gpu_core_buffer_dtype(a), gpu_core_buffer_dtype(b));
  } else if (a) {
    out_dt = b_is_float ? GPU_CORE_DTYPE_FLOAT32 : gpu_core_buffer_dtype(a);
  } else if (b) {
    out_dt = a_is_float ? GPU_CORE_DTYPE_FLOAT32 : gpu_core_buffer_dtype(b);
  } else {
    out_dt = (a_is_float || b_is_float) ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32;
  }

  /* Encode scalar operands according to out_dt. */
  uint32_t ascalar = 0, bscalar = 0;
  if (!a) {
    if (out_dt == GPU_CORE_DTYPE_FLOAT32) {
      ascalar = float_bits(a_is_float ? a_float : (double)a_int);
    } else {
      if (a_int < INT32_MIN || a_int > INT32_MAX) {
        gpu_core_fail(GPU_CORE_RANGE, "integer scalar %lld does not fit in 32 bits", (long long)a_int);
        return NULL;
      }
      ascalar = (uint32_t)(int32_t)a_int;
    }
  }
  if (!b) {
    if (out_dt == GPU_CORE_DTYPE_FLOAT32) {
      bscalar = float_bits(b_is_float ? b_float : (double)b_int);
    } else {
      if (b_int < INT32_MIN || b_int > INT32_MAX) {
        gpu_core_fail(GPU_CORE_RANGE, "integer scalar %lld does not fit in 32 bits", (long long)b_int);
        return NULL;
      }
      bscalar = (uint32_t)(int32_t)b_int;
    }
  }

  gpu_core_buffer *out = na_create(out_dt, on, os);
  if (!out) return NULL;

  uint32_t nc = 0, ncond = 0, na = 0, nb = 0;
  if (na_len(out, &nc) != 0 || na_len(cond, &ncond) != 0 ||
      (a && na_len(a, &na) != 0) || (b && na_len(b, &nb) != 0)) {
    gpu_core_buffer_release(out);
    return NULL;
  }
  if (nc == 0) return out;

  WherePush push;
  memset(&push, 0, sizeof(push));
  push.n = nc;
  push.ascalar = ascalar;
  push.bscalar = bscalar;

  uint32_t rank = 0;
  if (ncond != nc || (a && na != nc) || (b && nb != nc)) {
    uint32_t cstr[GPU_CORE_MAX_DIMS], astr[GPU_CORE_MAX_DIMS], bstr[GPU_CORE_MAX_DIMS];
    na_broadcast_strides(on, cn, cs, cstr);
    if (a) na_broadcast_strides(on, an, as, astr);
    else memset(astr, 0, sizeof(astr));
    if (b) na_broadcast_strides(on, bn, bs, bstr);
    else memset(bstr, 0, sizeof(bstr));
    rank = push_index3(&push, on, os, cstr, astr, bstr);
  }

  ElementwiseVariant variant = {
    .spec = {
      (uint32_t)gpu_core_buffer_dtype(cond),
      a ? (uint32_t)gpu_core_buffer_dtype(a) : (uint32_t)WHERE_SCALAR,
      b ? (uint32_t)gpu_core_buffer_dtype(b) : (uint32_t)WHERE_SCALAR,
      (uint32_t)out_dt,
      rank,
      rank > 1
    },
    .out = ELEMENTWISE_OUT_WHERE,
  };
  for (uint32_t d = 5 - rank; rank > 1 && d < 4; d++) {
    if ((push.oshape[d] & (push.oshape[d] - 1)) != 0) variant.spec[5] = 0;
  }

  const uint32_t epw = elems_per_word(out_dt);
  const uint32_t words = nc / epw + (nc % epw ? 1 : 0);
  gpu_core_buffer *bufs[4] = { cond, a ? a : cond, b ? b : cond, out };
  if (na_dispatch_elementwise(&variant, "where", bufs, &push, sizeof(push),
                              words / 256 + (words % 256 ? 1 : 0)) != 0) {
    gpu_core_buffer_release(out);
    return NULL;
  }
  return out;
}

gpu_core_buffer *gpu_na_where_bb(gpu_core_buffer *cond, gpu_core_buffer *a, gpu_core_buffer *b) {
  return where_impl(cond, a, 0, 0, 0.0, b, 0, 0, 0.0);
}

gpu_core_buffer *gpu_na_where_bs(gpu_core_buffer *cond, gpu_core_buffer *a,
                                 long b_is_float, int64_t b_int, double b_float) {
  return where_impl(cond, a, 0, 0, 0.0, NULL, b_is_float, b_int, b_float);
}

gpu_core_buffer *gpu_na_where_sb(gpu_core_buffer *cond,
                                 long a_is_float, int64_t a_int, double a_float,
                                 gpu_core_buffer *b) {
  return where_impl(cond, NULL, a_is_float, a_int, a_float, b, 0, 0, 0.0);
}

gpu_core_buffer *gpu_na_where_ss(gpu_core_buffer *cond,
                                 long a_is_float, int64_t a_int, double a_float,
                                 long b_is_float, int64_t b_int, double b_float) {
  return where_impl(cond, NULL, a_is_float, a_int, a_float, NULL, b_is_float, b_int, b_float);
}

/* =========================================================================
 * Copies: cast, reshape, slicing
 * ========================================================================= */

gpu_core_buffer *na_copy(gpu_core_buffer *a, long dtype, uint32_t ndim, const uint32_t *shape,
                         uint32_t aoff, const uint32_t *astr, const char *label) {
  ElementwisePush push;
  memset(&push, 0, sizeof(push));
  push.aoff = aoff;
  gpu_core_buffer *c = na_create(dtype, ndim, shape);
  if (!c) return NULL;
  const uint32_t rank = astr ? na_push_index(&push, ndim, shape, astr, NULL) : 0;
  if (elementwise_dispatch(ELEMENTWISE_OP_COPY, ELEMENTWISE_B_NONE, rank, a, NULL, c, &push,
                           label) != 0) {
    gpu_core_buffer_release(c);
    return NULL;
  }
  return c;
}

gpu_core_buffer *gpu_na_cast(gpu_core_buffer *a, long dtype) {
  if (gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "a GPU::SComplex cannot be cast; use #real, #imag or #abs");
    return NULL;
  }
  if (check_dtype(a) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  return na_copy(a, dtype, ndim, shape, 0, NULL, "cast");
}

/* Reshape and slicing refuse a complex array, as cast does. They would work
 * on its float32 buffer, part dimension included, and a copy whose last
 * dimension is no longer the (re, im) pair is not complex. */
gpu_core_buffer *gpu_na_reshape(gpu_core_buffer *a, long ndim, const int64_t *request) {
  if (gpu_na_is_complex(a)) {
    gpu_core_fail(GPU_CORE_TYPE, "a GPU::SComplex cannot be reshaped yet");
    return NULL;
  }
  if (check_dtype(a) != 0 || gpu_na_check_ndim(ndim) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  int infer = -1;
  for (long d = 0; d < ndim; d++) {
    if (request[d] == -1) {
      if (infer >= 0) {
        gpu_core_fail(GPU_CORE_SHAPE, "only one extent of a shape can be inferred");
        return NULL;
      }
      infer = (int)d;
      shape[d] = 0;
      continue;
    }
    if (gpu_na_check_extent(request[d]) != 0) return NULL;
    shape[d] = (uint32_t)request[d];
  }
  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  const uint64_t known = shape_count((uint32_t)ndim, shape, infer);   /* NA_TOO_MANY never equals or divides n */
  int fits;
  if (infer >= 0) {
    fits = known != 0 && known != NA_TOO_MANY && n % known == 0;
    if (fits) shape[infer] = (uint32_t)(n / known);
  } else {
    fits = known == n;
  }
  if (!fits) {
    /* The request as it was written, with -1 for the inferred extent. */
    char want[NA_SHAPE_TEXT], have[NA_SHAPE_TEXT];
    size_t used = 1;
    want[0] = '[';
    for (long d = 0; d < ndim; d++) {
      used += (size_t)snprintf(want + used, sizeof(want) - used, d ? ", %lld" : "%lld",
                               (long long)((int)d == infer ? -1 : (long long)shape[d]));
    }
    snprintf(want + used, sizeof(want) - used, "]");
    uint32_t ashape[GPU_CORE_MAX_DIMS];
    const uint32_t andim = na_shape(a, ashape);
    gpu_core_fail(GPU_CORE_SHAPE, "cannot reshape an array of shape %s (%lld elements) into %s",
                  na_shape_text(have, andim, ashape), (long long)n, want);
    return NULL;
  }
  return na_copy(a, gpu_core_buffer_dtype(a), (uint32_t)ndim, shape, 0, NULL, "reshape");
}

long gpu_na_check_index_count(const gpu_core_buffer *a, long n) {
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  if (n != (long)ndim) {
    char text[NA_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_INDEX,
      "an array of shape %s takes %lld indices, one per dimension, got %lld",
      na_shape_text(text, ndim, shape), (long long)ndim, (long long)n);
  }
  return 0;
}

/* The row-major strides of a's dimensions; returns its number of them. */
static uint32_t strides(const gpu_core_buffer *a, uint32_t shape[GPU_CORE_MAX_DIMS],
                        uint32_t stride[GPU_CORE_MAX_DIMS]) {
  const uint32_t ndim = na_shape(a, shape);
  uint32_t s = 1;
  for (uint32_t d = ndim; d-- > 0;) { stride[d] = s; s *= shape[d]; }
  return ndim;
}

/* An integer index of dimension d into *at, or -1: negative counts from the
 * end, and outside the dimension is GPU_CORE_INDEX. */
static long resolve_integer(int64_t index, uint32_t d, uint32_t ndim, const uint32_t *shape,
                            int64_t *at) {
  const int64_t ext = (int64_t)shape[d];
  *at = 0;   /* set on every path, as na_len() does */
  int64_t i = index;
  if (i < 0) i += ext;
  if (i < 0 || i >= ext) {
    char text[NA_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_INDEX, "index %lld is out of range for dimension %lu of shape %s",
                         (long long)index, (unsigned long)d, na_shape_text(text, ndim, shape));
  }
  *at = i;
  return 0;
}

/* A range as Ruby writes it, for messages: "1..5", "2...", "..-1". */
static const char *range_text(char *out, size_t size, int64_t kind, int64_t begin, int64_t end) {
  char b[24] = "", e[24] = "";
  if (!(kind & GPU_NA_RANGE_NO_BEGIN)) snprintf(b, sizeof(b), "%lld", (long long)begin);
  if (!(kind & GPU_NA_RANGE_NO_END)) snprintf(e, sizeof(e), "%lld", (long long)end);
  snprintf(out, size, "%s%s%s", b, (kind & GPU_NA_RANGE_EXCL) ? "..." : "..", e);
  return out;
}

/* A range of dimension d into [*beg, *end): negative ends count from the end,
 * and outside the dimension is GPU_CORE_RANGE. An empty range is allowed. */
static long resolve_range(int64_t kind, int64_t begin, int64_t end, uint32_t d, uint32_t ndim,
                          const uint32_t *shape, int64_t *beg_out, int64_t *end_out) {
  const int64_t ext = (int64_t)shape[d];
  *beg_out = *end_out = 0;   /* set on every path, as na_len() does */
  int64_t beg = (kind & GPU_NA_RANGE_NO_BEGIN) ? 0 : begin;
  if (beg < 0) beg += ext;
  int64_t e;
  if (kind & GPU_NA_RANGE_NO_END) {
    e = ext;
  } else {
    e = end;
    if (e < 0) e += ext;
    /* `e` is exclusive from here. An inclusive end at or past the extent is
     * out of range as it is; adding 1 to the largest integer would overflow,
     * so it becomes extent + 1, which the test below refuses all the same.
     * An inclusive end may be one before the dimension (-extent - 1 as
     * written): the range is then empty, which is what 0..-1 means on an
     * empty dimension. */
    if (e >= -1 && !(kind & GPU_NA_RANGE_EXCL)) e = e < ext ? e + 1 : ext + 1;
  }
  if (beg < 0 || beg > ext || e < 0 || e > ext) {
    char text[NA_SHAPE_TEXT], range[64];
    return gpu_core_fail(GPU_CORE_RANGE, "range %s is out of range for dimension %lu of shape %s",
                         range_text(range, sizeof(range), kind, begin, end), (unsigned long)d,
                         na_shape_text(text, ndim, shape));
  }
  if (e < beg) e = beg;   /* an empty range */
  *beg_out = beg;
  *end_out = e;
  return 0;
}

long gpu_na_check_index(const gpu_core_buffer *a, long d, int64_t kind, int64_t begin,
                        int64_t end) {
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  int64_t at, e;
  if (d < 0 || d >= (long)ndim) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_check_index: the array has no dimension %ld", d);
  }
  switch (kind & 0xf) {
    case GPU_NA_INDEX_INT:   return resolve_integer(begin, (uint32_t)d, ndim, shape, &at);
    case GPU_NA_INDEX_ALL:   return 0;
    case GPU_NA_INDEX_RANGE: return resolve_range(kind, begin, end, (uint32_t)d, ndim, shape, &at, &e);
    default:
      return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_check_index: index %ld has the unknown kind %lld",
                           d, (long long)kind);
  }
}

int64_t gpu_na_element_index(const gpu_core_buffer *a, long n, const int64_t *index) {
  if (gpu_na_check_index_count(a, n) != 0) return -1;
  uint32_t shape[GPU_CORE_MAX_DIMS], stride[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = strides(a, shape, stride);
  uint64_t offset = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    int64_t at;
    if (resolve_integer(index[d], d, ndim, shape, &at) != 0) return -1;
    offset += (uint64_t)at * stride[d];
  }
  return (int64_t)offset;
}

static long resolve_slice(const gpu_core_buffer *a, long n, const int64_t *kind,
                          const int64_t *begin, const int64_t *end,
                          uint32_t out_shape[GPU_CORE_MAX_DIMS],
                          uint32_t out_stride[GPU_CORE_MAX_DIMS],
                          uint32_t *out_ndim_ptr, uint64_t *offset_ptr, const char *fn) {
  *out_ndim_ptr = 0;
  *offset_ptr = 0;
  if (gpu_na_check_index_count(a, n) != 0) return -1;
  uint32_t shape[GPU_CORE_MAX_DIMS], stride[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = strides(a, shape, stride);
  uint32_t out_ndim = 0;
  uint64_t offset = 0;
  for (uint32_t d = 0; d < ndim; d++) {
    int64_t beg, e;
    switch (kind[d] & 0xf) {
      case GPU_NA_INDEX_INT:
        if (resolve_integer(begin[d], d, ndim, shape, &beg) != 0) return -1;
        offset += (uint64_t)beg * stride[d];
        continue;                                 /* the dimension is dropped */
      case GPU_NA_INDEX_ALL:
        beg = 0;
        e = (int64_t)shape[d];
        break;
      case GPU_NA_INDEX_RANGE:
        if (resolve_range(kind[d], begin[d], end[d], d, ndim, shape, &beg, &e) != 0) return -1;
        break;
      default:
        return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: index %lu has the unknown kind %lld",
                             fn, (unsigned long)d, (long long)kind[d]);
    }
    offset += (uint64_t)beg * stride[d];
    out_shape[out_ndim] = (uint32_t)(e - beg);
    out_stride[out_ndim] = stride[d];
    out_ndim++;
  }
  *out_ndim_ptr = out_ndim;
  *offset_ptr = offset;
  return 0;
}

gpu_core_buffer *gpu_na_slice(gpu_core_buffer *a, long n, const int64_t *kind,
                              const int64_t *begin, const int64_t *end) {
  if (gpu_na_is_complex(a)) {                     /* see gpu_na_reshape */
    gpu_core_fail(GPU_CORE_TYPE, "a GPU::SComplex cannot be sliced yet; use #real or #to_a");
    return NULL;
  }
  uint32_t out_shape[GPU_CORE_MAX_DIMS], out_stride[GPU_CORE_MAX_DIMS], out_ndim;
  uint64_t offset;
  if (check_dtype(a) != 0 ||
      resolve_slice(a, n, kind, begin, end, out_shape, out_stride, &out_ndim, &offset,
                    "gpu_na_slice") != 0) {
    return NULL;
  }
  if (out_ndim == 0) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
                  "gpu_na_slice: every index is an integer; read the element at gpu_na_element_index");
    return NULL;
  }
  return na_copy(a, gpu_core_buffer_dtype(a), out_ndim, out_shape, (uint32_t)offset, out_stride,
                 "slice");
}

static void odometer_step(uint32_t out_ndim, const uint32_t *out_shape,
                          const uint32_t *out_stride, const uint32_t *src_bstr,
                          uint32_t coord[GPU_CORE_MAX_DIMS],
                          uint64_t *dst_off, uint64_t *src_off) {
  for (uint32_t d = out_ndim; d-- > 0;) {
    coord[d]++;
    *dst_off += out_stride[d];
    if (src_bstr) *src_off += src_bstr[d];
    if (coord[d] < out_shape[d]) break;
    *dst_off -= (uint64_t)coord[d] * out_stride[d];
    if (src_bstr) *src_off -= (uint64_t)coord[d] * src_bstr[d];
    coord[d] = 0;
  }
}

static long slice_assign_scalar(gpu_core_buffer *dst, long n, const int64_t *kind,
                                const int64_t *begin, const int64_t *end,
                                int is_int, int64_t iv, double fv) {
  if (gpu_na_is_complex(dst)) {
    return gpu_core_fail(GPU_CORE_TYPE, "a GPU::SComplex cannot be assigned to a slice yet");
  }
  uint32_t out_shape[GPU_CORE_MAX_DIMS], out_stride[GPU_CORE_MAX_DIMS], out_ndim;
  uint64_t offset;
  if (check_dtype(dst) != 0 ||
      resolve_slice(dst, n, kind, begin, end, out_shape, out_stride, &out_ndim, &offset,
                    "gpu_na_slice_assign") != 0) {
    return -1;
  }
  uint32_t dst_n;
  if (na_len(dst, &dst_n) != 0) return -1;
  const uint64_t out_n = shape_count(out_ndim, out_shape, -1);
  if (out_n == 0) return 0;

  const long dtype = gpu_core_buffer_dtype(dst);
  const size_t es = gpu_core_dtype_size(dtype);
  uint8_t val[4];
  if (is_int) gpu_na_store_int(val, dtype, 0, iv);
  else gpu_na_store_float(val, dtype, 0, fv);

  char *dm = (char *)gpu_core_buffer_map(dst);
  if (!dm) return -1;
  if (out_ndim == 0) {
    memcpy(dm + offset * es, val, es);
  } else {
    uint64_t dst_off = offset, dummy = 0;
    uint32_t coord[GPU_CORE_MAX_DIMS] = {0};
    for (uint64_t k = 0; k < out_n; k++) {
      memcpy(dm + dst_off * es, val, es);
      odometer_step(out_ndim, out_shape, out_stride, NULL, coord, &dst_off, &dummy);
    }
  }
  gpu_core_buffer_unmap(dst);
  return 0;
}

long gpu_na_slice_assign_int(gpu_core_buffer *dst, long n, const int64_t *kind,
                             const int64_t *begin, const int64_t *end, int64_t value) {
  return slice_assign_scalar(dst, n, kind, begin, end, 1, value, 0.0);
}

long gpu_na_slice_assign_float(gpu_core_buffer *dst, long n, const int64_t *kind,
                               const int64_t *begin, const int64_t *end, double value) {
  return slice_assign_scalar(dst, n, kind, begin, end, 0, 0, value);
}

long gpu_na_slice_assign_buffer(gpu_core_buffer *dst, long n, const int64_t *kind,
                                const int64_t *begin, const int64_t *end,
                                gpu_core_buffer *src) {
  if (gpu_na_is_complex(dst) || gpu_na_is_complex(src)) {
    return gpu_core_fail(GPU_CORE_TYPE, "a GPU::SComplex cannot be assigned to a slice yet");
  }
  uint32_t out_shape[GPU_CORE_MAX_DIMS], out_stride[GPU_CORE_MAX_DIMS], out_ndim;
  uint64_t offset;
  if (check_dtype(dst) != 0 || check_dtype(src) != 0 ||
      resolve_slice(dst, n, kind, begin, end, out_shape, out_stride, &out_ndim, &offset,
                    "gpu_na_slice_assign") != 0) {
    return -1;
  }
  if (out_ndim == 0) {
    return gpu_core_fail(GPU_CORE_TYPE,
                         "cannot assign a GPU::NArray to a single element; assign a scalar");
  }
  uint32_t dst_n, src_n;
  if (na_len(dst, &dst_n) != 0 || na_len(src, &src_n) != 0) return -1;

  uint32_t ss[GPU_CORE_MAX_DIMS];
  const uint32_t sn = na_shape(src, ss);
  int fits = sn <= out_ndim;
  for (uint32_t k = 1; fits && k <= sn; k++) {
    if (ss[sn - k] != out_shape[out_ndim - k] && ss[sn - k] != 1) fits = 0;
  }
  if (!fits) {
    char st[NA_SHAPE_TEXT], dt[NA_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_SHAPE, "cannot broadcast shape %s into slice of shape %s",
                         na_shape_text(st, sn, ss), na_shape_text(dt, out_ndim, out_shape));
  }

  const uint64_t out_n = shape_count(out_ndim, out_shape, -1);
  if (out_n == 0) return 0;

  uint32_t src_bstr[GPU_CORE_MAX_DIMS];
  na_broadcast_strides(out_ndim, sn, ss, src_bstr);

  const long dst_dtype = gpu_core_buffer_dtype(dst);
  const long src_dtype = gpu_core_buffer_dtype(src);
  const size_t des = gpu_core_dtype_size(dst_dtype);
  const size_t ses = gpu_core_dtype_size(src_dtype);

  char *dm = (char *)gpu_core_buffer_map(dst);
  if (!dm) return -1;
  void *tmp = NULL;
  const void *sm = NULL;
  if (src == dst) {
    if ((uint64_t)src_n > (uint64_t)(SIZE_MAX / ses)) {
      gpu_core_buffer_unmap(dst);
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "slice assign: out of host memory");
    }
    const size_t bytes = (size_t)src_n * ses;
    tmp = malloc(bytes ? bytes : 1);
    if (!tmp) {
      gpu_core_buffer_unmap(dst);
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "slice assign: out of host memory");
    }
    if (bytes) memcpy(tmp, dm, bytes);
    sm = tmp;
  } else {
    sm = gpu_core_buffer_map(src);
    if (!sm) {
      gpu_core_buffer_unmap(dst);
      return -1;
    }
  }

  uint64_t dst_off = offset, src_off = 0;
  uint32_t coord[GPU_CORE_MAX_DIMS] = {0};
  for (uint64_t k = 0; k < out_n; k++) {
    if (src_dtype == dst_dtype) {
      memcpy(dm + dst_off * des, (const char *)sm + src_off * ses, des);
    } else if (src_dtype == GPU_CORE_DTYPE_FLOAT32) {
      gpu_na_store_float(dm, dst_dtype, (int64_t)dst_off,
                         gpu_na_load_float(sm, src_dtype, (int64_t)src_off));
    } else {
      gpu_na_store_int(dm, dst_dtype, (int64_t)dst_off,
                       gpu_na_load_int(sm, src_dtype, (int64_t)src_off));
    }
    odometer_step(out_ndim, out_shape, out_stride, src_bstr, coord, &dst_off, &src_off);
  }

  if (tmp) free(tmp);
  else gpu_core_buffer_unmap(src);
  gpu_core_buffer_unmap(dst);
  return 0;
}

/* =========================================================================
 * Sums
 *
 * The GPU produces one partial per workgroup and the host adds them: floats
 * in double precision, integers in 64 bits. The partials are a buffer of
 * the core's own, given back before the sum returns.
 * ========================================================================= */

static long sum(gpu_core_buffer *a, int is_float, double *fout, int64_t *iout) {
  uint32_t n;
  if (na_len(a, &n) != 0) return -1;
  if (n == 0) {
    if (is_float) *fout = 0.0;
    else *iout = 0;
    return 0;
  }
  const PipeId pipe = is_float ? PIPE_SUM : PIPE_SUM_INT;
  if (na_ensure_pipeline(pipe) != 0) return -1;

  const uint32_t groups = n / 256 + (n % 256 ? 1 : 0);
  /* An integer partial is 64 bits: two int32 words, low then high. */
  uint32_t words = is_float ? groups : 2 * groups;
  gpu_core_buffer *partial = na_create(is_float ? GPU_CORE_DTYPE_FLOAT32 : GPU_CORE_DTYPE_INT32,
                                       1, &words);
  if (!partial) return -1;
  gpu_core_buffer *bufs[2] = {a, partial};
  struct { uint32_t n, dtype; } push = {n, (uint32_t)gpu_core_buffer_dtype(a)};
  if (na_dispatch(pipe, "sum", bufs, 2, &push, sizeof(push), groups, 1, 1) != 0) {
    gpu_core_buffer_release(partial);
    return -1;
  }

  /* Mapping runs the batch: the partials are its last dispatch. */
  const void *pm = gpu_core_buffer_map(partial);
  if (!pm) {
    gpu_core_buffer_release(partial);
    return -1;
  }
  if (is_float) {
    double total = 0.0;
    for (uint32_t i = 0; i < groups; i++) total += (double)((const float *)pm)[i];
    *fout = total;
  } else {
    const uint32_t *w = (const uint32_t *)pm;
    int64_t total = 0;   /* at most 2**32 elements of 32 bits: it fits */
    for (uint32_t i = 0; i < groups; i++) {
      total += (int64_t)(((uint64_t)w[2 * i + 1] << 32) | w[2 * i]);
    }
    *iout = total;
  }
  gpu_core_buffer_unmap(partial);
  gpu_core_buffer_release(partial);
  return 0;
}

long gpu_na_sum_float(gpu_core_buffer *a, double *out) {
  const long dtype = gpu_core_buffer_dtype(a);
  if (dtype != GPU_CORE_DTYPE_FLOAT32) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_sum_float: the array is %s; use gpu_na_sum_int",
                         gpu_core_dtype_name(dtype));
  }
  return sum(a, 1, out, NULL);
}

long gpu_na_sum_int(gpu_core_buffer *a, int64_t *out) {
  const long dtype = gpu_core_buffer_dtype(a);
  if (dtype == GPU_CORE_DTYPE_FLOAT32 || check_dtype(a) != 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_sum_int: the array is %s; use gpu_na_sum_float",
                         gpu_core_dtype_name(dtype));
  }
  return sum(a, 0, NULL, out);
}
