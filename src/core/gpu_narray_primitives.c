/* gpu_narray_primitives.c -- parallel GPU primitives:
 *   - Inclusive prefix scans: gpu_na_cumsum, gpu_na_cumprod (shader/scan.comp)
 *   - Stable hybrid bitonic sort, argsort, and median (shader/sort.comp)
 *   - Privatized GPU histogram: gpu_na_histogram_edges, gpu_na_histogram_counts
 *     (shader/histogram.comp)
 *
 * Plain C99 (no mruby/Spinel headers); both bindings call these functions
 * directly.
 */
#include "gpu_narray_core_internal.h"
#include <math.h>

typedef struct {
  uint32_t op, in_dtype, stage, has_totals;
  uint32_t len, inner, nblocks, total_groups, group_off;
} ScanPush;

typedef struct {
  uint32_t stage, mode, dtype, len;
  uint32_t P, inner, slices, k;
  uint32_t j, group_off, total_work;
} SortPush;

typedef struct {
  uint32_t n, dtype, bins, group_off, lo_bits, hi_bits;
} HistPush;

static uint32_t safe_wg_x(void) {
  int64_t lim = gpu_core_max_workgroups();
  if (lim <= 0) return 65535u;
  return lim > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)lim;
}

static long check_real_array(const gpu_core_buffer *a, const char *name) {
  const long dtype = gpu_core_buffer_dtype(a);
  if (dtype < 0 || dtype >= GPU_CORE_DTYPE_COUNT) {
    return gpu_core_fail(GPU_CORE_TYPE, "mruby-gpu-narray: an array of dtype %ld", dtype);
  }
  if (gpu_na_is_complex(a)) {
    return gpu_core_fail(GPU_CORE_TYPE,
                         "%s of a complex array is not defined; use its real, imag or abs", name);
  }
  return 0;
}

/* Normalize an optional single axis for an array of `ndim` dimensions.
 * Sets *ax_out to [0..ndim-1] when has_axis != 0. Returns 0 or -1. */
static long norm_axis(uint32_t ndim, long has_axis, int64_t raw_axis, uint32_t *ax_out) {
  if (!has_axis) {
    *ax_out = 0;
    return 0;
  }
  int64_t k = raw_axis < 0 ? raw_axis + (int64_t)ndim : raw_axis;
  if (k < 0 || k >= (int64_t)ndim) {
    return gpu_core_fail(GPU_CORE_INDEX,
                         "axis %lld is out of bounds for an array of %u dimension%s",
                         (long long)raw_axis, (unsigned)ndim, ndim == 1 ? "" : "s");
  }
  *ax_out = (uint32_t)k;
  return 0;
}

static uint32_t next_pow2_u32(uint32_t v) {
  if (v <= 2u) return 2u;
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1u;
}

/* =========================================================================
 * Prefix scans: cumsum & cumprod (hierarchical block scan)
 * ========================================================================= */

static long dispatch_scan_groups(const char *label, gpu_core_buffer *bufs[3],
                                 ScanPush *push, uint32_t total_groups) {
  const uint32_t max_gx = safe_wg_x();
  push->total_groups = total_groups;
  for (uint32_t off = 0; off < total_groups; off += max_gx) {
    uint32_t gx = (total_groups - off < max_gx) ? (total_groups - off) : max_gx;
    push->group_off = off;
    if (na_dispatch(PIPE_SCAN, label, bufs, 3, push, sizeof(*push), gx, 1, 1) != 0) {
      return -1;
    }
  }
  return 0;
}

/* Recursive inclusive scan on `in` seen as [outer, len, inner] into a new
 * buffer of `out_dtype` (FLOAT32 or INT32) and shape `(ondim, oshape)`. */
static gpu_core_buffer *run_scan(gpu_core_buffer *in, uint32_t op, uint32_t in_dtype,
                                 long out_dtype, uint32_t outer, uint32_t len, uint32_t inner,
                                 uint32_t ondim, const uint32_t *oshape, const char *label) {
  gpu_core_buffer *out = na_create(out_dtype, ondim, oshape);
  if (!out) return NULL;
  if (outer == 0 || len == 0 || inner == 0) return out;

  const uint32_t nblocks = (len + 255u) / 256u;
  const uint32_t slices = outer * inner;
  const uint64_t total_groups_64 = (uint64_t)slices * (uint64_t)nblocks;
  if (total_groups_64 >= NA_TOO_MANY) {
    gpu_core_buffer_release(out);
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: too many scan blocks (%llu)",
                  label, (unsigned long long)total_groups_64);
    return NULL;
  }
  const uint32_t total_groups = (uint32_t)total_groups_64;

  gpu_core_buffer *totals = NULL;
  if (nblocks > 1u) {
    uint32_t tshape[2] = { slices, nblocks };
    totals = na_create(out_dtype, 2, tshape);
    if (!totals) {
      gpu_core_buffer_release(out);
      return NULL;
    }
  }

  ScanPush push;
  memset(&push, 0, sizeof(push));
  push.op = op;
  push.in_dtype = in_dtype;
  push.stage = 0u;
  push.has_totals = nblocks > 1u ? 1u : 0u;
  push.len = len;
  push.inner = inner;
  push.nblocks = nblocks;

  gpu_core_buffer *bufs[3] = { in, out, totals ? totals : out };
  if (dispatch_scan_groups(label, bufs, &push, total_groups) != 0) {
    if (totals) gpu_core_buffer_release(totals);
    gpu_core_buffer_release(out);
    return NULL;
  }

  if (nblocks == 1u) return out;

  /* Recursively scan `totals` (shape [slices, nblocks]) along its last axis. */
  uint32_t tshape[2] = { slices, nblocks };
  const uint32_t rec_dtype = (out_dtype == GPU_CORE_DTYPE_FLOAT32) ? 0u : 3u;
  gpu_core_buffer *scanned_totals = run_scan(totals, op, rec_dtype, out_dtype,
                                             slices, nblocks, 1u, 2u, tshape, label);
  gpu_core_buffer_release(totals);
  if (!scanned_totals) {
    gpu_core_buffer_release(out);
    return NULL;
  }

  push.in_dtype = rec_dtype;
  push.stage = 1u;
  push.has_totals = 0u;
  gpu_core_buffer *add_bufs[3] = { in, out, scanned_totals };
  const long st = dispatch_scan_groups(label, add_bufs, &push, total_groups);
  gpu_core_buffer_release(scanned_totals);
  if (st != 0) {
    gpu_core_buffer_release(out);
    return NULL;
  }
  return out;
}

static gpu_core_buffer *scan_entry(gpu_core_buffer *a, uint32_t op, long has_axis, int64_t axis) {
  const char *label = op == 0u ? "cumsum" : "cumprod";
  if (check_real_array(a, label) != 0) return NULL;
  if (na_ensure_pipeline(PIPE_SCAN) != 0) return NULL;

  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  uint32_t ax = 0;
  if (norm_axis(ndim, has_axis, axis, &ax) != 0) return NULL;

  const long in_dtype = gpu_core_buffer_dtype(a);
  const long out_dtype = (in_dtype == GPU_CORE_DTYPE_FLOAT32)
                           ? GPU_CORE_DTYPE_FLOAT32
                           : GPU_CORE_DTYPE_INT32;

  if (!has_axis) {
    uint32_t oshape[1] = { n };
    return run_scan(a, op, (uint32_t)in_dtype, out_dtype, 1u, n, 1u, 1u, oshape, label);
  }

  uint32_t outer = 1u, inner = 1u;
  for (uint32_t d = 0; d < ndim; d++) {
    if (d < ax) outer *= shape[d];
    if (d > ax) inner *= shape[d];
  }
  return run_scan(a, op, (uint32_t)in_dtype, out_dtype,
                  outer, shape[ax], inner, ndim, shape, label);
}

gpu_core_buffer *gpu_na_cumsum(gpu_core_buffer *a, long has_axis, int64_t axis) {
  return scan_entry(a, 0u, has_axis, axis);
}

gpu_core_buffer *gpu_na_cumprod(gpu_core_buffer *a, long has_axis, int64_t axis) {
  return scan_entry(a, 1u, has_axis, axis);
}

/* =========================================================================
 * Stable hybrid bitonic sort, argsort, and median
 * ========================================================================= */

static long dispatch_sort_groups(const char *label, gpu_core_buffer *bufs[4],
                                 SortPush *push, uint32_t total_groups) {
  const uint32_t max_gx = safe_wg_x();
  for (uint32_t off = 0; off < total_groups; off += max_gx) {
    uint32_t gx = (total_groups - off < max_gx) ? (total_groups - off) : max_gx;
    push->group_off = off;
    if (na_dispatch(PIPE_SORT, label, bufs, 4, push, sizeof(*push), gx, 1, 1) != 0) {
      return -1;
    }
  }
  return 0;
}

/* Run sort (mode 0), argsort (mode 1), or median (mode 2) on `a` viewed as
 * [outer, len, inner], writing a new buffer of caller dtype and `(ondim, oshape)`. */
static gpu_core_buffer *run_sort_core(gpu_core_buffer *a, uint32_t mode,
                                      uint32_t outer, uint32_t len, uint32_t inner,
                                      uint32_t ondim, const uint32_t *oshape,
                                      const char *label) {
  const long dtype = gpu_core_buffer_dtype(a);
  const long out_dtype = (mode == 2u) ? GPU_CORE_DTYPE_FLOAT32
                       : (mode == 1u) ? GPU_CORE_DTYPE_INT32
                       : dtype;
  const long write_dtype = (mode == 0u && (dtype == GPU_CORE_DTYPE_UINT8 || dtype == GPU_CORE_DTYPE_UINT16))
                             ? GPU_CORE_DTYPE_INT32
                             : out_dtype;

  if (outer == 0 || inner == 0) {
    return na_create(out_dtype, ondim, oshape);
  }
  if (len == 0) {
    gpu_core_buffer *out = na_create(out_dtype, ondim, oshape);
    if (!out) return NULL;
    if (mode == 2u) {
      if (gpu_na_fill_float(out, NAN) != 0) {
        gpu_core_buffer_release(out);
        return NULL;
      }
    }
    return out;
  }
  if (mode == 1u && len > (uint32_t)INT32_MAX) {
    gpu_core_fail(GPU_CORE_SHAPE, "argsort gives Int32 indices, and axis has %u elements",
                  (unsigned)len);
    return NULL;
  }
  if (len > (1u << 30)) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: axis length %u exceeds maximum supported length",
                  label, (unsigned)len);
    return NULL;
  }

  const uint32_t slices = outer * inner;
  const uint32_t P = next_pow2_u32(len);

  gpu_core_buffer *out_raw = na_create(write_dtype, ondim, oshape);
  if (!out_raw) return NULL;

  SortPush push;
  memset(&push, 0, sizeof(push));
  push.mode = mode;
  push.dtype = (uint32_t)dtype;
  push.len = len;
  push.P = P;
  push.inner = inner;
  push.slices = slices;

  if (P <= 512u) {
    /* Single-dispatch shared-memory bitonic sort. */
    push.stage = 0u;
    push.total_work = slices;
    gpu_core_buffer *bufs[4] = { a, out_raw, out_raw, out_raw };
    if (dispatch_sort_groups(label, bufs, &push, slices) != 0) {
      gpu_core_buffer_release(out_raw);
      return NULL;
    }
  } else {
    /* Multi-pass global + local bitonic sort. */
    const uint64_t work_elems_64 = (uint64_t)slices * (uint64_t)P;
    if (work_elems_64 >= NA_TOO_MANY ||
        (int64_t)(work_elems_64 * 4ULL) > gpu_core_max_storage_buffer_size()) {
      gpu_core_buffer_release(out_raw);
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "%s: padded work buffer (%llu elements) exceeds device storage buffer limit",
                    label, (unsigned long long)work_elems_64);
      return NULL;
    }
    uint32_t wshape[1] = { (uint32_t)work_elems_64 };
    gpu_core_buffer *wval = na_create(GPU_CORE_DTYPE_INT32, 1, wshape);
    if (!wval) {
      gpu_core_buffer_release(out_raw);
      return NULL;
    }
    gpu_core_buffer *widx = na_create(GPU_CORE_DTYPE_INT32, 1, wshape);
    if (!widx) {
      gpu_core_buffer_release(wval);
      gpu_core_buffer_release(out_raw);
      return NULL;
    }

    gpu_core_buffer *bufs[4] = { a, out_raw, wval, widx };
    const uint32_t blocks_per_slice = P >> 9u;
    const uint32_t total_blocks = slices * blocks_per_slice;

    /* Stage 1: load & sort 512-element blocks locally. */
    push.stage = 1u;
    push.total_work = total_blocks;
    if (dispatch_sort_groups(label, bufs, &push, total_blocks) != 0) {
      gpu_core_buffer_release(widx);
      gpu_core_buffer_release(wval);
      gpu_core_buffer_release(out_raw);
      return NULL;
    }

    /* Stages 2 & 3: bitonic merge passes for k = 1024 .. P. */
    const uint32_t total_pairs = slices * (P >> 1u);
    const uint32_t pair_groups = (total_pairs + 255u) / 256u;
    for (uint32_t k = 1024u; k <= P; k <<= 1u) {
      push.k = k;
      for (uint32_t j = k >> 1u; j >= 512u; j >>= 1u) {
        push.stage = 2u;
        push.j = j;
        push.total_work = total_pairs;
        if (dispatch_sort_groups(label, bufs, &push, pair_groups) != 0) {
          gpu_core_buffer_release(widx);
          gpu_core_buffer_release(wval);
          gpu_core_buffer_release(out_raw);
          return NULL;
        }
      }
      /* Finish j = 256..1 inside shared memory per 512-block. */
      push.stage = 3u;
      push.j = 256u;
      push.total_work = total_blocks;
      if (dispatch_sort_groups(label, bufs, &push, total_blocks) != 0) {
        gpu_core_buffer_release(widx);
        gpu_core_buffer_release(wval);
        gpu_core_buffer_release(out_raw);
        return NULL;
      }
      if (k == P) break; /* guard shift overflow if P == 2^31 */
    }

    /* Stage 4: unpack final results into out_raw. */
    push.stage = 4u;
    push.total_work = (mode == 2u) ? slices : (slices * len);
    const uint32_t unpack_groups = (push.total_work + 255u) / 256u;
    const long st = dispatch_sort_groups(label, bufs, &push, unpack_groups);
    gpu_core_buffer_release(widx);
    gpu_core_buffer_release(wval);
    if (st != 0) {
      gpu_core_buffer_release(out_raw);
      return NULL;
    }
  }

  if (write_dtype == out_dtype) return out_raw;
  gpu_core_buffer *narrow = na_copy(out_raw, out_dtype, ondim, oshape, 0, NULL, label);
  gpu_core_buffer_release(out_raw);
  return narrow;
}

static gpu_core_buffer *sort_entry(gpu_core_buffer *a, uint32_t mode, long has_axis, int64_t axis) {
  const char *label = mode == 0u ? "sort" : "argsort";
  if (check_real_array(a, label) != 0) return NULL;
  if (na_ensure_pipeline(PIPE_SORT) != 0) return NULL;

  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  uint32_t ax = 0;
  if (norm_axis(ndim, has_axis, axis, &ax) != 0) return NULL;

  if (!has_axis) {
    uint32_t oshape[1] = { n };
    return run_sort_core(a, mode, 1u, n, 1u, 1u, oshape, label);
  }

  uint32_t outer = 1u, inner = 1u;
  for (uint32_t d = 0; d < ndim; d++) {
    if (d < ax) outer *= shape[d];
    if (d > ax) inner *= shape[d];
  }
  return run_sort_core(a, mode, outer, shape[ax], inner, ndim, shape, label);
}

gpu_core_buffer *gpu_na_sort(gpu_core_buffer *a, long has_axis, int64_t axis) {
  return sort_entry(a, 0u, has_axis, axis);
}

gpu_core_buffer *gpu_na_argsort(gpu_core_buffer *a, long has_axis, int64_t axis) {
  return sort_entry(a, 1u, has_axis, axis);
}

gpu_core_buffer *gpu_na_median_axis(gpu_core_buffer *a, long has_axis, int64_t axis,
                                    long keepdims) {
  if (check_real_array(a, "median") != 0) return NULL;
  if (na_ensure_pipeline(PIPE_SORT) != 0) return NULL;

  uint32_t shape[GPU_CORE_MAX_DIMS];
  const uint32_t ndim = na_shape(a, shape);
  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  uint32_t ax = 0;
  if (norm_axis(ndim, has_axis, axis, &ax) != 0) return NULL;

  uint32_t oshape[GPU_CORE_MAX_DIMS];
  uint32_t ondim = 0;
  if (!has_axis) {
    if (keepdims) {
      for (uint32_t d = 0; d < ndim; d++) oshape[ondim++] = 1u;
    } else {
      oshape[ondim++] = 1u;
    }
    return run_sort_core(a, 2u, 1u, n, 1u, ondim, oshape, "median");
  }

  uint32_t outer = 1u, inner = 1u;
  for (uint32_t d = 0; d < ndim; d++) {
    if (d < ax) outer *= shape[d];
    if (d > ax) inner *= shape[d];
    if (d == ax) {
      if (keepdims) oshape[ondim++] = 1u;
    } else {
      oshape[ondim++] = shape[d];
    }
  }
  if (ondim == 0) oshape[ondim++] = 1u;

  return run_sort_core(a, 2u, outer, shape[ax], inner, ondim, oshape, "median");
}

long gpu_na_median_all(gpu_core_buffer *a, double *fout) {
  if (check_real_array(a, "median") != 0) return -1;
  uint32_t n;
  if (na_len(a, &n) != 0) return -1;
  if (n == 0) {
    *fout = (double)NAN;
    return 0;
  }
  gpu_core_buffer *res = gpu_na_median_axis(a, 0, 0, 0);
  if (!res) return -1;
  const void *m = gpu_core_buffer_map(res);
  if (!m) {
    gpu_core_buffer_release(res);
    return -1;
  }
  *fout = gpu_na_load_float(m, GPU_CORE_DTYPE_FLOAT32, 0);
  gpu_core_buffer_unmap(res);
  gpu_core_buffer_release(res);
  return 0;
}

/* =========================================================================
 * Histogram: gpu_na_histogram_edges & gpu_na_histogram_counts
 * ========================================================================= */

gpu_core_buffer *gpu_na_histogram_edges(gpu_core_buffer *a, int64_t bins,
                                        long has_range, double lo, double hi) {
  if (check_real_array(a, "histogram") != 0) return NULL;
  if (bins < 1 || bins > (int64_t)INT32_MAX - 1) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "histogram: bins must be a positive Integer, got %lld",
                  (long long)bins);
    return NULL;
  }
  if (na_ensure_pipeline(PIPE_HISTOGRAM) != 0) return NULL;

  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  double rlo = 0.0, rhi = 1.0;
  if (has_range) {
    if (!isfinite(lo) || !isfinite(hi)) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "histogram: supplied range of [%g, %g] is not finite", lo, hi);
      return NULL;
    }
    if (lo > hi) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "histogram: max must be larger than min in range parameter");
      return NULL;
    }
    rlo = lo;
    rhi = hi;
  } else if (n > 0) {
    double fmin = 0.0, fmax = 0.0;
    int64_t imin = 0, imax = 0;
    const long kmin = gpu_na_reduce_all_ex(a, GPU_NA_REDUCE_MIN, 0.0, &fmin, &imin);
    if (kmin < 0) return NULL;
    const long kmax = gpu_na_reduce_all_ex(a, GPU_NA_REDUCE_MAX, 0.0, &fmax, &imax);
    if (kmax < 0) return NULL;
    rlo = (kmin == 0) ? fmin : (double)imin;
    rhi = (kmax == 0) ? fmax : (double)imax;
    if (!isfinite(rlo) || !isfinite(rhi)) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "histogram: autodetected range of [%g, %g] is not finite", rlo, rhi);
      return NULL;
    }
  }

  if (rlo == rhi) {
    rlo -= 0.5;
    rhi += 0.5;
  }

  uint32_t eshape[1] = { (uint32_t)bins + 1u };
  gpu_core_buffer *edges = na_create(GPU_CORE_DTYPE_FLOAT32, 1, eshape);
  if (!edges) return NULL;
  void *m = gpu_core_buffer_map(edges);
  if (!m) {
    gpu_core_buffer_release(edges);
    return NULL;
  }
  const double span = rhi - rlo;
  for (int64_t k = 0; k <= bins; k++) {
    double v = (k == 0) ? rlo : (k == bins) ? rhi : (rlo + span * ((double)k / (double)bins));
    gpu_na_store_float(m, GPU_CORE_DTYPE_FLOAT32, k, v);
  }
  gpu_core_buffer_unmap(edges);
  return edges;
}

gpu_core_buffer *gpu_na_histogram_counts(gpu_core_buffer *a, gpu_core_buffer *edges) {
  if (check_real_array(a, "histogram") != 0) return NULL;
  if (gpu_na_is_complex(edges) || gpu_core_buffer_dtype(edges) != GPU_CORE_DTYPE_FLOAT32 ||
      gpu_core_buffer_ndim(edges) != 1) {
    gpu_core_fail(GPU_CORE_TYPE, "histogram: edges must be a 1-D GPU::SFloat array");
    return NULL;
  }
  uint32_t nedges;
  if (na_len(edges, &nedges) != 0) return NULL;
  if (nedges < 2u) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "histogram: edges must have at least 2 elements");
    return NULL;
  }
  const uint32_t bins = nedges - 1u;

  if (na_ensure_pipeline(PIPE_HISTOGRAM) != 0) return NULL;

  uint32_t n;
  if (na_len(a, &n) != 0) return NULL;

  uint32_t cshape[1] = { bins };
  gpu_core_buffer *counts = na_create(GPU_CORE_DTYPE_INT32, 1, cshape);
  if (!counts) return NULL;
  if (gpu_na_fill_int(counts, 0) != 0) {
    gpu_core_buffer_release(counts);
    return NULL;
  }
  if (n == 0) return counts;

  /* Read first and last bin edge from `edges` for shader push constants. */
  const void *em = gpu_core_buffer_map(edges);
  if (!em) {
    gpu_core_buffer_release(counts);
    return NULL;
  }
  const float lo_f = (float)gpu_na_load_float(em, GPU_CORE_DTYPE_FLOAT32, 0);
  const float hi_f = (float)gpu_na_load_float(em, GPU_CORE_DTYPE_FLOAT32, (int64_t)bins);
  gpu_core_buffer_unmap(edges);

  HistPush push;
  memset(&push, 0, sizeof(push));
  push.n = n;
  push.dtype = (uint32_t)gpu_core_buffer_dtype(a);
  push.bins = bins;
  memcpy(&push.lo_bits, &lo_f, sizeof(lo_f));
  memcpy(&push.hi_bits, &hi_f, sizeof(hi_f));

  const uint32_t total_groups = (n + 255u) / 256u;
  const uint32_t max_gx = safe_wg_x();
  gpu_core_buffer *bufs[3] = { a, edges, counts };

  for (uint32_t off = 0; off < total_groups; off += max_gx) {
    uint32_t gx = (total_groups - off < max_gx) ? (total_groups - off) : max_gx;
    push.group_off = off;
    if (na_dispatch(PIPE_HISTOGRAM, "histogram", bufs, 3, &push, sizeof(push), gx, 1, 1) != 0) {
      gpu_core_buffer_release(counts);
      return NULL;
    }
  }
  return counts;
}
