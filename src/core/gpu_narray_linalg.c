/* gpu_narray_linalg.c -- tiled float32 matrix multiplication (2-D and
 * batched 3-D) and reproducible counter-based GPU RNG (Philox-4x32-10).
 *
 * Plain C (no mruby/Spinel headers); both bindings call gpu_na_matmul and
 * gpu_na_rand directly.
 */
#include "gpu_narray_core_internal.h"
#include <time.h>

typedef struct {
  uint32_t M, N, K, B;
  uint32_t a_batch_stride, b_batch_stride;
  uint32_t row_off, col_off, batch_off;
} MatmulPush;

typedef struct {
  uint32_t n, mode, pair_off, seed_lo, seed_hi;
} RngPush;

static const char *dtype_name_str(const gpu_core_buffer *buf) {
  if (gpu_na_is_complex(buf)) return "GPU::SComplex";
  switch (gpu_core_buffer_dtype(buf)) {
    case GPU_CORE_DTYPE_FLOAT32: return "GPU::SFloat";
    case GPU_CORE_DTYPE_UINT8:   return "GPU::UInt8";
    case GPU_CORE_DTYPE_UINT16:  return "GPU::UInt16";
    case GPU_CORE_DTYPE_INT32:   return "GPU::Int32";
    default:                     return "unknown";
  }
}

static long check_sfloat_matrix(const gpu_core_buffer *buf) {
  if (gpu_na_is_complex(buf) || gpu_core_buffer_dtype(buf) != GPU_CORE_DTYPE_FLOAT32) {
    return gpu_core_fail(GPU_CORE_TYPE,
                         "matmul expects GPU::SFloat arrays, got %s; cast with GPU::SFloat.cast",
                         dtype_name_str(buf));
  }
  return 0;
}

static uint32_t safe_workgroup_limit_x(void) {
  int64_t lim = gpu_core_max_workgroups();
  if (lim <= 0) return 65535u;
  return lim > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)lim;
}

static uint32_t safe_workgroup_limit_yz(void) {
  /* Vulkan 1.1 guarantees maxComputeWorkGroupCount[1..2] >= 65535. */
  uint32_t x = safe_workgroup_limit_x();
  return x < 65535u ? x : 65535u;
}

gpu_core_buffer *gpu_na_matmul(gpu_core_buffer *a, gpu_core_buffer *b) {
  if (check_sfloat_matrix(a) != 0 || check_sfloat_matrix(b) != 0) return NULL;

  uint32_t as[GPU_CORE_MAX_DIMS], bs[GPU_CORE_MAX_DIMS];
  const uint32_t an = na_shape(a, as);
  const uint32_t bn = na_shape(b, bs);
  char ta[NA_SHAPE_TEXT], tb[NA_SHAPE_TEXT];

  if (an != 2 && an != 3) {
    gpu_core_fail(GPU_CORE_SHAPE, "matmul expects 2-D or 3-D arrays, got shape %s",
                  na_shape_text(ta, an, as));
    return NULL;
  }
  if (bn != 2 && bn != 3) {
    gpu_core_fail(GPU_CORE_SHAPE, "matmul expects 2-D or 3-D arrays, got shape %s",
                  na_shape_text(tb, bn, bs));
    return NULL;
  }

  const uint32_t Ba = an == 3 ? as[0] : 1u;
  const uint32_t M  = an == 3 ? as[1] : as[0];
  const uint32_t Ka = an == 3 ? as[2] : as[1];
  const uint32_t Bb = bn == 3 ? bs[0] : 1u;
  const uint32_t Kb = bn == 3 ? bs[1] : bs[0];
  const uint32_t N  = bn == 3 ? bs[2] : bs[1];

  if (Ka != Kb) {
    gpu_core_fail(GPU_CORE_SHAPE, "matmul: inner dimensions do not match for shapes %s and %s",
                  na_shape_text(ta, an, as), na_shape_text(tb, bn, bs));
    return NULL;
  }

  uint32_t B;
  if (Ba == Bb) {
    B = Ba;
  } else if (Ba == 1u) {
    B = Bb;
  } else if (Bb == 1u) {
    B = Ba;
  } else {
    gpu_core_fail(GPU_CORE_SHAPE, "matmul: batch dimensions do not broadcast for shapes %s and %s",
                  na_shape_text(ta, an, as), na_shape_text(tb, bn, bs));
    return NULL;
  }

  const uint32_t ondim = (an == 3 || bn == 3) ? 3u : 2u;
  uint32_t oshape[GPU_CORE_MAX_DIMS];
  if (ondim == 3u) {
    oshape[0] = B;
    oshape[1] = M;
    oshape[2] = N;
  } else {
    oshape[0] = M;
    oshape[1] = N;
  }

  /* Verify total output element count fits in 32 bits before allocating. */
  const uint64_t total_out = (uint64_t)B * (uint64_t)M * (uint64_t)N;
  if (total_out >= NA_TOO_MANY) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "array size %llu exceeds the maximum of %u",
                  (unsigned long long)total_out, (unsigned)UINT32_MAX);
    return NULL;
  }

  /* Ensure pipeline is ready before allocating, matching other ops. */
  if (na_ensure_pipeline(PIPE_MATMUL) != 0) return NULL;

  gpu_core_buffer *out = na_create(GPU_CORE_DTYPE_FLOAT32, ondim, oshape);
  if (!out) return NULL;

  if (total_out == 0) return out;

  if (Ka == 0) {
    if (gpu_na_fill_float(out, 0.0) != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
    return out;
  }

  const uint32_t total_gx = (N + 15u) / 16u;
  const uint32_t total_gy = (M + 15u) / 16u;
  const uint32_t max_gx = safe_workgroup_limit_x();
  const uint32_t max_gy = safe_workgroup_limit_yz();
  const uint32_t max_gz = safe_workgroup_limit_yz();

  MatmulPush push;
  memset(&push, 0, sizeof(push));
  push.M = M;
  push.N = N;
  push.K = Ka;
  push.B = B;
  push.a_batch_stride = (an == 3 && Ba > 1u) ? (M * Ka) : 0u;
  push.b_batch_stride = (bn == 3 && Bb > 1u) ? (Ka * N) : 0u;

  gpu_core_buffer *bufs[3] = { a, b, out };

  for (uint32_t bz = 0; bz < B; bz += max_gz) {
    const uint32_t gz = (B - bz < max_gz) ? (B - bz) : max_gz;
    push.batch_off = bz;
    for (uint32_t gy_off = 0; gy_off < total_gy; gy_off += max_gy) {
      const uint32_t gy = (total_gy - gy_off < max_gy) ? (total_gy - gy_off) : max_gy;
      push.row_off = gy_off * 16u;
      for (uint32_t gx_off = 0; gx_off < total_gx; gx_off += max_gx) {
        const uint32_t gx = (total_gx - gx_off < max_gx) ? (total_gx - gx_off) : max_gx;
        push.col_off = gx_off * 16u;
        if (na_dispatch(PIPE_MATMUL, "matmul", bufs, 3, &push, sizeof(push), gx, gy, gz) != 0) {
          gpu_core_buffer_release(out);
          return NULL;
        }
      }
    }
  }
  return out;
}

/* SplitMix64 counter for unseeded GPU::SFloat.rand / rand_norm calls so two
 * back-to-back calls within the same second always get distinct seeds. */
static uint64_t g_auto_rng_state = 0;
static int g_auto_rng_seeded = 0;

static uint64_t next_auto_seed(void) {
  if (!g_auto_rng_seeded) {
    uint64_t t = (uint64_t)time(NULL);
    uint64_t p = (uint64_t)(uintptr_t)&g_auto_rng_state;
    g_auto_rng_state = (t * 0x9E3779B97F4A7C15ULL) ^ (p * 0xBF58476D1CE4E5B9ULL) ^ 0x94D049BB133111EBULL;
    g_auto_rng_seeded = 1;
  }
  g_auto_rng_state += 0x9E3779B97F4A7C15ULL;
  uint64_t z = g_auto_rng_state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

gpu_core_buffer *gpu_na_rand(long mode, long ndim, const int64_t *shape,
                             long has_seed, int64_t seed) {
  if (mode != GPU_NA_RAND_UNIFORM && mode != GPU_NA_RAND_NORM) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_na_rand: invalid mode %ld", mode);
    return NULL;
  }
  if (gpu_na_check_ndim(ndim) != 0) return NULL;

  uint32_t dims[GPU_CORE_MAX_DIMS];
  uint64_t count = 1;
  for (long d = 0; d < ndim; d++) {
    if (gpu_na_check_extent(shape[d]) != 0) return NULL;
    dims[d] = (uint32_t)shape[d];
    if (dims[d] == 0) count = 0;
    else if (count > (uint64_t)UINT32_MAX / dims[d]) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "array size exceeds the maximum of %u", (unsigned)UINT32_MAX);
      return NULL;
    } else {
      count *= dims[d];
    }
  }

  if (na_ensure_pipeline(PIPE_RNG) != 0) return NULL;

  gpu_core_buffer *out = na_create(GPU_CORE_DTYPE_FLOAT32, (uint32_t)ndim, dims);
  if (!out) return NULL;
  if (count == 0) return out;

  const uint64_t key = has_seed ? (uint64_t)seed : next_auto_seed();
  const uint32_t total_pairs = (uint32_t)((count + 1u) / 2u);
  const uint32_t total_groups = (total_pairs + 255u) / 256u;
  const uint32_t max_gx = safe_workgroup_limit_x();

  RngPush push;
  push.n = (uint32_t)count;
  push.mode = (uint32_t)mode;
  push.seed_lo = (uint32_t)(key & 0xFFFFFFFFu);
  push.seed_hi = (uint32_t)(key >> 32);

  const char *label = mode == GPU_NA_RAND_UNIFORM ? "rand" : "rand_norm";
  gpu_core_buffer *bufs[1] = { out };

  for (uint32_t g_off = 0; g_off < total_groups; g_off += max_gx) {
    const uint32_t gx = (total_groups - g_off < max_gx) ? (total_groups - g_off) : max_gx;
    push.pair_off = g_off * 256u;
    if (na_dispatch(PIPE_RNG, label, bufs, 1, &push, sizeof(push), gx, 1, 1) != 0) {
      gpu_core_buffer_release(out);
      return NULL;
    }
  }
  return out;
}
