/* gpu_narray_fft.c -- complex arrays and spectral transforms, on the GPU.
 *
 * A complex array of shape S is a float32 buffer of shape S + [2]: (re, im)
 * interleaved, with GPU_NA_TAG_COMPLEX in its tag. Other gems see an
 * ordinary float32 buffer. The transforms are radix-2 Cooley-Tukey.
 */

/* The factors of the transforms and the frequencies of fftfreq are computed
 * on the host, and both forms must get the same bits on every machine: no
 * contraction into fused multiply-adds. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include "gpu_narray_core_internal.h"
#include <math.h>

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
 * the largest made so far is kept, and serves every shorter transform too: a
 * program that transforms one size over and over writes it once. The core
 * holds it until gpu_na_shutdown(). */
static gpu_core_buffer *g_twiddles = NULL;

void na_fft_release(void) {
  gpu_core_buffer_release(g_twiddles);   /* NULL is ignored */
  g_twiddles = NULL;
}

static gpu_core_buffer *fft_twiddles(uint32_t n) {
  uint32_t floats = n < 2 ? 2 : 2 * (n - 1);     /* a buffer cannot be empty */
  if (g_twiddles) {
    uint32_t have;
    if (na_len(g_twiddles, &have) == 0 && have >= floats) return g_twiddles;
  }
  gpu_core_buffer *t = na_create(GPU_CORE_DTYPE_FLOAT32, 1, &floats);
  if (!t) return NULL;
  float *m = (float *)gpu_core_buffer_map(t);
  if (!m) {
    gpu_core_buffer_release(t);
    return NULL;
  }
  m[0] = 1.0f; m[1] = 0.0f;                      /* h = 1; all there is when n < 2 */
  for (uint32_t h = 2; h < n; h *= 2) {
    for (uint32_t j = 0; j < h; j++) {
      double ang = -3.1415926535897932384626433832795 * (double)j / (double)h;
      m[2 * (h - 1 + j)]     = (float)cos(ang);
      m[2 * (h - 1 + j) + 1] = (float)sin(ang);
    }
  }
  gpu_core_buffer_unmap(t);
  /* A dispatch recorded with the old table still reads it: the runtime frees
   * it after that has run. */
  gpu_core_buffer_release(g_twiddles);
  g_twiddles = t;
  return t;
}

/* The push-constant blocks of fft_bitrev.comp and fft_stage.comp. */
typedef struct { uint32_t log2cols, log2rows, complex_in; float scale; } FftBitrevPush;
typedef struct {
  uint32_t count, log2s, log2step, hmask;
  float sign;
  uint32_t unused[2];                            /* the pipeline's block is 28 bytes */
} FftStagePush;

/* The transform of `a`, a real (float32) or complex array, over its one
 * dimension (`dims` 1) or its two (`dims` 2), as a new complex array.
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
static gpu_core_buffer *fft_dispatch(gpu_core_buffer *a, uint32_t dims, int inverse,
                                     const char *label) {
  const uint32_t complex_in = (uint32_t)gpu_na_is_complex(a);
  if (!complex_in && gpu_core_buffer_dtype(a) != GPU_CORE_DTYPE_FLOAT32) {
    gpu_core_fail(GPU_CORE_TYPE, "%s works on float32 and complex arrays, got %s",
                  label, gpu_core_dtype_name(gpu_core_buffer_dtype(a)));
    return NULL;
  }
  uint32_t shape[GPU_CORE_MAX_DIMS + 1];
  uint32_t ndim = na_shape(a, shape);
  if (complex_in) ndim--;                        /* without the part dimension */
  if (ndim != dims) {
    char text[NA_SHAPE_TEXT];
    gpu_core_fail(GPU_CORE_SHAPE, "%s works on %s arrays, got shape %s%s",
                  label, dims == 1 ? "one-dimensional" : "two-dimensional",
                  na_shape_text(text, ndim, shape),
                  dims == 1 && ndim == 2 ? "; use fft2 for a two-dimensional array" : "");
    return NULL;
  }
  const uint32_t rows = dims == 2 ? shape[0] : 1, cols = shape[dims - 1];
  const uint32_t least = dims == 1 ? 2 : 1;      /* rfft has always refused one point */
  if (rows < 1 || cols < least || (rows & (rows - 1)) != 0 || (cols & (cols - 1)) != 0) {
    char text[NA_SHAPE_TEXT];
    gpu_core_fail(GPU_CORE_SHAPE,
                  dims == 1 ? "%s needs a power-of-two length >= 2, got shape %s"
                            : "%s needs power-of-two extents, got shape %s",
                  label, na_shape_text(text, ndim, shape));
    return NULL;
  }
  const uint32_t log2rows = log2_exact(rows), log2cols = log2_exact(cols);
  /* Only the pipelines that this transform dispatches: a direction of two
   * passes or more uses fft_stage4, and one of an odd count ends with
   * fft_stage. So a driver that rejects one of them only stops the
   * transforms that need it. */
  if (na_ensure_pipeline(PIPE_FFT_BITREV) != 0) return NULL;
  if ((log2rows % 2 == 1 || log2cols % 2 == 1) && na_ensure_pipeline(PIPE_FFT_STAGE) != 0) return NULL;
  if ((log2rows >= 2 || log2cols >= 2) && na_ensure_pipeline(PIPE_FFT_STAGE4) != 0) return NULL;

  shape[ndim] = 2;
  gpu_core_buffer *x = na_create(GPU_CORE_DTYPE_FLOAT32, ndim + 1, shape);
  if (!x) return NULL;
  gpu_core_buffer_set_tag(x, gpu_core_buffer_tag(x) | GPU_NA_TAG_COMPLEX);
  const uint32_t points = rows * cols;

  gpu_core_buffer *tw = fft_twiddles(rows > cols ? rows : cols);
  if (!tw) {
    gpu_core_buffer_release(x);
    return NULL;
  }

  gpu_core_buffer *bitrev_bufs[2] = {a, x};
  FftBitrevPush bitrev = {
    .log2cols = log2cols, .log2rows = log2rows, .complex_in = complex_in,
    .scale = inverse ? (float)(1.0 / (double)points) : 1.0f,
  };
  if (na_dispatch(PIPE_FFT_BITREV, label, bitrev_bufs, 2, &bitrev, sizeof(bitrev),
                  (points + 255) / 256, 1, 1) != 0) {
    gpu_core_buffer_release(x);
    return NULL;
  }

  gpu_core_buffer *stage_bufs[2] = {x, tw};
  FftStagePush stage;
  memset(&stage, 0, sizeof(stage));
  stage.sign = inverse ? -1.0f : 1.0f;
  /* Rows first: a point is one element on. Then columns: a point is one
   * row down. Either way a pass goes through the buffer in the order of
   * memory (see fft_stage.comp). */
  for (uint32_t dim = 0; dim < 2; dim++) {
    const uint32_t log2n = dim == 0 ? log2cols : log2rows;
    stage.log2step = dim == 0 ? 0 : log2cols;
    for (uint32_t log2h = 0; log2h < log2n;) {
      const uint32_t passes = log2n - log2h >= 2 ? 2 : 1;   /* two at a time while two are left */
      stage.count = points >> passes;
      stage.log2s = log2h + stage.log2step;
      stage.hmask = (1u << log2h) - 1u;
      if (na_dispatch(passes == 2 ? PIPE_FFT_STAGE4 : PIPE_FFT_STAGE, label, stage_bufs, 2,
                      &stage, sizeof(stage), (stage.count + 255) / 256, 1, 1) != 0) {
        gpu_core_buffer_release(x);
        return NULL;
      }
      log2h += passes;
    }
  }
  return x;
}

gpu_core_buffer *gpu_na_rfft(gpu_core_buffer *a) {
  return fft_dispatch(a, 1, 0, "rfft");
}

gpu_core_buffer *gpu_na_fft2(gpu_core_buffer *a) {
  return fft_dispatch(a, 2, 0, "fft2");
}

gpu_core_buffer *gpu_na_ifft2(gpu_core_buffer *a) {
  return fft_dispatch(a, 2, 1, "ifft2");
}

static long check_complex(const gpu_core_buffer *a, const char *what) {
  if (!gpu_na_is_complex(a)) {
    return gpu_core_fail(GPU_CORE_TYPE, "%s works on a complex array", what);
  }
  return 0;
}

/* One part of every element (0: re, 1: im), copied into a float32 array of
 * the complex array's shape: one dispatch, a slice of the part dimension. */
static gpu_core_buffer *complex_part(gpu_core_buffer *a, uint32_t part, const char *what) {
  if (check_complex(a, what) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape) - 1;
  uint32_t astr[GPU_CORE_MAX_DIMS], stride = 2;    /* the part dimension */
  for (uint32_t d = ndim; d-- > 0;) {
    astr[d] = stride;
    stride *= shape[d];
  }
  return na_copy(a, GPU_CORE_DTYPE_FLOAT32, ndim, shape, part, astr, what);
}

/* Push-constant blocks of fft_axis_bitrev.comp, fft_axis_stage.comp and
 * fftshift.comp. */
typedef struct {
  uint32_t points, inner, log2n, complex_in;
  float scale;
} FftAxisBitrevPush;

typedef struct {
  uint32_t count, inner, log2n, log2h;
  float sign;
} FftAxisStagePush;

typedef struct {
  uint32_t n, words, epw, ndim;
  uint32_t shape[4];
  uint32_t shift[4];
} FftshiftPush;

/* Validate a real/complex array and resolve `axis` for axis-based FFTs. */
static long check_fft_axis(const gpu_core_buffer *a, long axis, int real_only,
                           const char *label, uint32_t shape[GPU_CORE_MAX_DIMS + 1],
                           uint32_t *ndim_out, long *axis_out, uint32_t *complex_in_out) {
  const uint32_t complex_in = (uint32_t)gpu_na_is_complex(a);
  if (real_only && complex_in) {
    return gpu_core_fail(GPU_CORE_TYPE, "%s works on float32 arrays, got complex", label);
  }
  if (!complex_in && gpu_core_buffer_dtype(a) != GPU_CORE_DTYPE_FLOAT32) {
    return gpu_core_fail(GPU_CORE_TYPE, "%s works on %s arrays, got %s", label,
                         real_only ? "float32" : "float32 and complex",
                         gpu_core_dtype_name(gpu_core_buffer_dtype(a)));
  }
  uint32_t ndim = na_shape(a, shape);
  if (complex_in) ndim--;
  if (ndim >= GPU_CORE_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_SHAPE, "a complex array has 1 to %d dimensions, got %lu",
                         GPU_CORE_MAX_DIMS - 1, (unsigned long)ndim);
  }
  long ax = axis;
  if (ax < 0) ax += (long)ndim;
  if (ax < 0 || ax >= (long)ndim) {
    return gpu_core_fail(GPU_CORE_INDEX, "axis %ld is out of bounds for an array of %lu dimension%s",
                         axis, (unsigned long)ndim, ndim == 1 ? "" : "s");
  }
  const uint32_t len = shape[ax];
  if (len < 1 || (len & (len - 1)) != 0) {
    char text[NA_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_SHAPE, "%s needs a power-of-two length along axis %ld, got shape %s",
                         label, ax, na_shape_text(text, ndim, shape));
  }
  *ndim_out = ndim;
  *axis_out = ax;
  *complex_in_out = complex_in;
  return 0;
}

static gpu_core_buffer *fft_axis_dispatch(gpu_core_buffer *a, long axis, int inverse,
                                          int real_only, const char *label) {
  uint32_t shape[GPU_CORE_MAX_DIMS + 1];
  uint32_t ndim, complex_in;
  long ax;
  if (check_fft_axis(a, axis, real_only, label, shape, &ndim, &ax, &complex_in) != 0) {
    return NULL;
  }
  uint32_t total;
  if (na_len(a, &total) != 0) return NULL;
  const uint32_t points = complex_in ? total / 2 : total;
  const uint32_t len = shape[ax];

  if (points == 0) {
    shape[ndim] = 2;
    gpu_core_buffer *empty = na_create(GPU_CORE_DTYPE_FLOAT32, ndim + 1, shape);
    if (empty) gpu_core_buffer_set_tag(empty, gpu_core_buffer_tag(empty) | GPU_NA_TAG_COMPLEX);
    return empty;
  }
  if (ndim == 1 && len >= 2) {
    return fft_dispatch(a, 1, inverse, label);
  }

  uint32_t inner = 1;
  for (uint32_t d = (uint32_t)ax + 1; d < ndim; d++) inner *= shape[d];
  const uint32_t log2n = log2_exact(len);
  if (na_ensure_pipeline(PIPE_FFT_AXIS_BITREV) != 0) return NULL;
  if (log2n >= 1 && na_ensure_pipeline(PIPE_FFT_AXIS_STAGE) != 0) return NULL;

  shape[ndim] = 2;
  gpu_core_buffer *x = na_create(GPU_CORE_DTYPE_FLOAT32, ndim + 1, shape);
  if (!x) return NULL;
  gpu_core_buffer_set_tag(x, gpu_core_buffer_tag(x) | GPU_NA_TAG_COMPLEX);

  gpu_core_buffer *bitrev_bufs[2] = {a, x};
  FftAxisBitrevPush bitrev = {
    .points = points, .inner = inner, .log2n = log2n, .complex_in = complex_in,
    .scale = inverse ? (float)(1.0 / (double)len) : 1.0f,
  };
  if (na_dispatch(PIPE_FFT_AXIS_BITREV, label, bitrev_bufs, 2, &bitrev, sizeof(bitrev),
                  (points + 255) / 256, 1, 1) != 0) {
    gpu_core_buffer_release(x);
    return NULL;
  }

  if (log2n >= 1) {
    gpu_core_buffer *tw = fft_twiddles(len);
    if (!tw) {
      gpu_core_buffer_release(x);
      return NULL;
    }
    gpu_core_buffer *stage_bufs[2] = {x, tw};
    FftAxisStagePush stage = {
      .count = points >> 1, .inner = inner, .log2n = log2n, .log2h = 0,
      .sign = inverse ? -1.0f : 1.0f,
    };
    const uint32_t groups = (stage.count + 255) / 256;
    for (uint32_t log2h = 0; log2h < log2n; log2h++) {
      stage.log2h = log2h;
      if (na_dispatch(PIPE_FFT_AXIS_STAGE, label, stage_bufs, 2, &stage, sizeof(stage),
                      groups, 1, 1) != 0) {
        gpu_core_buffer_release(x);
        return NULL;
      }
    }
  }
  return x;
}

gpu_core_buffer *gpu_na_rfft_axis(gpu_core_buffer *a, long axis) {
  return fft_axis_dispatch(a, axis, 0, 1, "rfft");
}

gpu_core_buffer *gpu_na_fft_axis(gpu_core_buffer *a, long axis) {
  return fft_axis_dispatch(a, axis, 0, 0, "fft");
}

gpu_core_buffer *gpu_na_ifft_axis(gpu_core_buffer *a, long axis) {
  return fft_axis_dispatch(a, axis, 1, 0, "ifft");
}

gpu_core_buffer *gpu_na_irfft(gpu_core_buffer *a, long axis, int64_t n) {
  if (n != -1 && n < 1) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "irfft needs n >= 1, got %lld", (long long)n);
    return NULL;
  }
  uint32_t shape[GPU_CORE_MAX_DIMS + 1];
  uint32_t ndim, complex_in;
  long ax;
  if (check_fft_axis(a, axis, 0, "irfft", shape, &ndim, &ax, &complex_in) != 0) {
    return NULL;
  }
  if (n != -1 && n != (int64_t)shape[ax]) {
    char text[NA_SHAPE_TEXT];
    gpu_core_fail(GPU_CORE_SHAPE,
                  "irfft expects n (%lld) to match the extent along axis %ld (%lu) of shape %s "
                  "(full n-bin spectrum matching rfft)",
                  (long long)n, ax, (unsigned long)shape[ax], na_shape_text(text, ndim, shape));
    return NULL;
  }
  uint32_t total;
  if (na_len(a, &total) != 0) return NULL;
  if (total == 0) {
    return na_create(GPU_CORE_DTYPE_FLOAT32, ndim, shape);
  }
  gpu_core_buffer *z = fft_axis_dispatch(a, ax, 1, 0, "irfft");
  if (!z) return NULL;
  gpu_core_buffer *r = complex_part(z, 0, "irfft");
  gpu_core_buffer_release(z);
  return r;
}

static gpu_core_buffer *fftshift_dispatch(gpu_core_buffer *a, long naxes, const int64_t *axes,
                                          int inverse, const char *label) {
  const long dtype = gpu_core_buffer_dtype(a);
  if (dtype < 0 || dtype >= GPU_CORE_DTYPE_COUNT) {
    gpu_core_fail(GPU_CORE_TYPE, "%s: unsupported dtype %ld", label, dtype);
    return NULL;
  }
  const uint32_t complex_in = (uint32_t)gpu_na_is_complex(a);
  uint32_t buf_shape[GPU_CORE_MAX_DIMS];
  const uint32_t buf_ndim = na_shape(a, buf_shape);
  const uint32_t ndim = complex_in ? buf_ndim - 1 : buf_ndim;

  uint32_t shift[4] = {0, 0, 0, 0};
  if (naxes < 0) {
    for (uint32_t d = 0; d < ndim; d++) {
      const uint32_t s = buf_shape[d];
      if (s > 0) shift[d] = inverse ? (s / 2u) : ((s - (s / 2u)) % s);
    }
  } else {
    for (long k = 0; k < naxes; k++) {
      long ax = axes[k];
      if (ax < 0) ax += (long)ndim;
      if (ax < 0 || ax >= (long)ndim) {
        gpu_core_fail(GPU_CORE_INDEX, "axis %lld is out of bounds for an array of %lu dimension%s",
                      (long long)axes[k], (unsigned long)ndim, ndim == 1 ? "" : "s");
        return NULL;
      }
      const uint32_t s = buf_shape[ax];
      if (s > 0) {
        const uint32_t step = inverse ? (s / 2u) : ((s - (s / 2u)) % s);
        const uint32_t cur = shift[ax];
        shift[ax] = cur >= s - step ? cur - (s - step) : cur + step;
      }
    }
  }

  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;
  if (n > 0 && na_ensure_pipeline(PIPE_FFTSHIFT) != 0) return NULL;

  gpu_core_buffer *out = na_create(dtype, buf_ndim, buf_shape);
  if (!out) return NULL;
  if (complex_in) gpu_core_buffer_set_tag(out, gpu_core_buffer_tag(out) | GPU_NA_TAG_COMPLEX);
  if (n == 0) return out;

  const uint32_t epw = dtype == GPU_CORE_DTYPE_UINT8 ? 4u :
                       dtype == GPU_CORE_DTYPE_UINT16 ? 2u : 1u;
  const uint32_t words = n / epw + (n % epw ? 1u : 0u);
  FftshiftPush push;
  memset(&push, 0, sizeof(push));
  push.n = n;
  push.words = words;
  push.epw = epw;
  push.ndim = buf_ndim;
  for (uint32_t d = 0; d < 4; d++) {
    push.shape[d] = d < buf_ndim ? buf_shape[d] : 1u;
    push.shift[d] = shift[d];
  }
  gpu_core_buffer *bufs[2] = {a, out};
  if (na_dispatch(PIPE_FFTSHIFT, label, bufs, 2, &push, sizeof(push),
                  words / 256u + (words % 256u ? 1u : 0u), 1, 1) != 0) {
    gpu_core_buffer_release(out);
    return NULL;
  }
  return out;
}

gpu_core_buffer *gpu_na_fftshift(gpu_core_buffer *a, long naxes, const int64_t *axes) {
  return fftshift_dispatch(a, naxes, axes, 0, "fftshift");
}

gpu_core_buffer *gpu_na_ifftshift(gpu_core_buffer *a, long naxes, const int64_t *axes) {
  return fftshift_dispatch(a, naxes, axes, 1, "ifftshift");
}

gpu_core_buffer *gpu_na_rfftfreq(int64_t n, double d) {
  if (n < 1) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "rfftfreq needs n >= 1, got %lld", (long long)n);
    return NULL;
  }
  if ((uint64_t)n > (uint64_t)UINT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "array size %lld exceeds the maximum of %lld",
                  (long long)n, (long long)UINT32_MAX);
    return NULL;
  }
  uint32_t count = (uint32_t)((uint64_t)n / 2u + 1u);
  gpu_core_buffer *buf = na_create(GPU_CORE_DTYPE_FLOAT32, 1, &count);
  if (!buf) return NULL;
  float *m = (float *)gpu_core_buffer_map(buf);
  if (!m) {
    gpu_core_buffer_release(buf);
    return NULL;
  }
  const double unit = 1.0 / ((double)n * d);
  for (uint32_t i = 0; i < count; i++) {
    m[i] = (float)((double)i * unit);
  }
  gpu_core_buffer_unmap(buf);
  return buf;
}

gpu_core_buffer *gpu_na_window(long kind, int64_t m) {
  const char *name;
  switch (kind) {
    case GPU_NA_WINDOW_HANNING:  name = "hanning";  break;
    case GPU_NA_WINDOW_HAMMING:  name = "hamming";  break;
    case GPU_NA_WINDOW_BLACKMAN: name = "blackman"; break;
    default:
      gpu_core_fail(GPU_CORE_ARGUMENT, "mruby-gpu-narray: unknown window kind %ld", kind);
      return NULL;
  }
  if (m < 0) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s needs m >= 0, got %lld", name, (long long)m);
    return NULL;
  }
  if ((uint64_t)m > (uint64_t)UINT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "array size %lld exceeds the maximum of %lld",
                  (long long)m, (long long)UINT32_MAX);
    return NULL;
  }
  uint32_t count = (uint32_t)m;
  gpu_core_buffer *buf = na_create(GPU_CORE_DTYPE_FLOAT32, 1, &count);
  if (!buf) return NULL;
  if (count == 0) return buf;
  float *out = (float *)gpu_core_buffer_map(buf);
  if (!out) {
    gpu_core_buffer_release(buf);
    return NULL;
  }
  if (count == 1) {
    out[0] = 1.0f;
  } else {
    const double two_pi = 6.283185307179586476925286766559;
    const double denom = (double)(count - 1u);
    for (uint32_t i = 0; i < count; i++) {
      const double ang = two_pi * (double)i / denom;
      double v;
      if (kind == GPU_NA_WINDOW_HANNING) {
        v = 0.5 - 0.5 * cos(ang);
      } else if (kind == GPU_NA_WINDOW_HAMMING) {
        v = 0.54 - 0.46 * cos(ang);
      } else {
        v = 0.42 - 0.5 * cos(ang) + 0.08 * cos(2.0 * ang);
      }
      out[i] = (float)v;
    }
  }
  gpu_core_buffer_unmap(buf);
  return buf;
}

gpu_core_buffer *gpu_na_real(gpu_core_buffer *a) {
  return complex_part(a, 0, "real");
}

gpu_core_buffer *gpu_na_imag(gpu_core_buffer *a) {
  return complex_part(a, 1, "imag");
}

/* Shared by gpu_na_magnitude and gpu_na_power_spectrum. */
static gpu_core_buffer *complex_reduce(gpu_core_buffer *x, int64_t count, uint32_t square) {
  const char *what = square ? "power_spectrum" : "magnitude";
  if (check_complex(x, what) != 0) return NULL;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(x, shape);
  if (ndim != 2) {                                /* [n, 2] */
    char text[NA_SHAPE_TEXT];
    gpu_core_fail(GPU_CORE_SHAPE,
                  "%s works on a one-dimensional spectrum, got shape %s; abs works on any shape",
                  what, na_shape_text(text, ndim - 1, shape));
    return NULL;
  }
  uint32_t n;
  if (na_len(x, &n) != 0) return NULL;
  const uint32_t points = n / 2;

  if (count < 0) count = points / 2;              /* omitted -> the useful half */
  if (count > (int64_t)points) count = points;
  if (na_ensure_pipeline(PIPE_CMAG) != 0) return NULL;

  uint32_t out_n = (uint32_t)count;
  gpu_core_buffer *out = na_create(GPU_CORE_DTYPE_FLOAT32, 1, &out_n);
  if (!out) return NULL;
  gpu_core_buffer *bufs[2] = {x, out};
  struct { uint32_t out_n, square; } push = {out_n, square};
  if (na_dispatch(PIPE_CMAG, NULL, bufs, 2, &push, sizeof(push), (out_n + 255) / 256, 1, 1) != 0) {
    gpu_core_buffer_release(out);
    return NULL;
  }
  return out;
}

gpu_core_buffer *gpu_na_magnitude(gpu_core_buffer *a, int64_t count) {
  return complex_reduce(a, count, 0);
}

gpu_core_buffer *gpu_na_power_spectrum(gpu_core_buffer *a, int64_t count) {
  return complex_reduce(a, count, 1);
}

gpu_core_buffer *gpu_na_fftfreq(int64_t n, double d) {
  if (n < 1) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "fftfreq needs n >= 1, got %lld", (long long)n);
    return NULL;
  }
  if ((uint64_t)n > (uint64_t)UINT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "array size %lld exceeds the maximum of %lld",
                  (long long)n, (long long)UINT32_MAX);
    return NULL;
  }
  uint32_t count = (uint32_t)n;
  const uint32_t positive = (count - 1) / 2 + 1;
  gpu_core_buffer *buf = na_create(GPU_CORE_DTYPE_FLOAT32, 1, &count);
  if (!buf) return NULL;
  float *m = (float *)gpu_core_buffer_map(buf);
  if (!m) {
    gpu_core_buffer_release(buf);
    return NULL;
  }
  const double unit = 1.0 / ((double)count * d);
  for (uint32_t i = 0; i < count; i++) {
    const double k = i < positive ? (double)i : (double)i - (double)count;
    m[i] = (float)(k * unit);
  }
  gpu_core_buffer_unmap(buf);
  return buf;
}
