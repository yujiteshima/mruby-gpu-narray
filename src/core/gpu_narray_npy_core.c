/* gpu_narray_npy_core.c -- Spinel-FFI-friendly core wrappers around npy.c.
 *
 * Plain C: no mruby header, no Spinel header. Both bindings (src/gpu_narray_npy.c
 * and gpu_narray.rb) call these functions so .npy I/O, dtype mapping, and error
 * reporting share one implementation without exposing npy_reader handles across
 * the FFI boundary.
 */
#include "gpu_narray_core_internal.h"
#include "npy.h"

/* Keep the core's dimension limit and dtype enum aligned with npy.h. */
typedef char na_npy_max_dims_match[NPY_MAX_DIMS == GPU_CORE_MAX_DIMS ? 1 : -1];
typedef char na_npy_f32_match[(int)NPY_FLOAT32 == (int)GPU_NA_NPY_FLOAT32 ? 1 : -1];
typedef char na_npy_u8_match[(int)NPY_UINT8 == (int)GPU_NA_NPY_UINT8 ? 1 : -1];
typedef char na_npy_u16_match[(int)NPY_UINT16 == (int)GPU_NA_NPY_UINT16 ? 1 : -1];
typedef char na_npy_i32_match[(int)NPY_INT32 == (int)GPU_NA_NPY_INT32 ? 1 : -1];
typedef char na_npy_c64_match[(int)NPY_COMPLEX64 == (int)GPU_NA_NPY_COMPLEX64 ? 1 : -1];

static const long npy_buffer_dtypes[NPY_DTYPE_COUNT] = {
  [NPY_FLOAT32]   = GPU_CORE_DTYPE_FLOAT32,
  [NPY_UINT8]     = GPU_CORE_DTYPE_UINT8,
  [NPY_UINT16]    = GPU_CORE_DTYPE_UINT16,
  [NPY_INT32]     = GPU_CORE_DTYPE_INT32,
  [NPY_COMPLEX64] = GPU_CORE_DTYPE_FLOAT32,
};

static long g_npy_status = GPU_NA_NPY_OK;
static long g_npy_file_dtype = -1;
static char g_npy_message[NPY_MESSAGE_SIZE];

static void npy_reset(void) {
  g_npy_status = GPU_NA_NPY_OK;
  g_npy_file_dtype = -1;
  g_npy_message[0] = '\0';
}

static void npy_set_error(const npy_error *error) {
  g_npy_status = GPU_NA_NPY_ERROR;
  memcpy(g_npy_message, error->message, sizeof(g_npy_message));
  g_npy_message[sizeof(g_npy_message) - 1] = '\0';
}

long gpu_na_npy_error_status(void) {
  return g_npy_status;
}

const char *gpu_na_npy_error_message(void) {
  return g_npy_message;
}

long gpu_na_npy_file_dtype(void) {
  return g_npy_file_dtype;
}

const char *gpu_na_npy_dtype_name(long dtype) {
  if (dtype < 0 || dtype >= NPY_DTYPE_COUNT) return "";
  return npy_dtype_name((npy_dtype)dtype);
}

const char *gpu_na_npy_dtype_descr(long dtype) {
  if (dtype < 0 || dtype >= NPY_DTYPE_COUNT) return "";
  return npy_dtype_descr((npy_dtype)dtype);
}

long gpu_na_save_npy(gpu_core_buffer *buf, const char *path) {
  npy_reset();
  if (!path) {
    g_npy_status = GPU_NA_NPY_CORE_ERROR;
    return gpu_core_fail(GPU_CORE_ARGUMENT, "save_npy: path is NULL");
  }
  uint32_t shape[GPU_CORE_MAX_DIMS];
  uint32_t ndim = na_shape(buf, shape);
  npy_header header;
  memset(&header, 0, sizeof(header));
  if (gpu_na_is_complex(buf)) {
    if (ndim < 2 || shape[ndim - 1] != 2) {
      g_npy_status = GPU_NA_NPY_CORE_ERROR;
      return gpu_core_fail(GPU_CORE_SHAPE, "a GPU::SComplex buffer has a last dimension of 2");
    }
    header.dtype = NPY_COMPLEX64;
    ndim--;
  } else {
    switch (gpu_core_buffer_dtype(buf)) {
      case GPU_CORE_DTYPE_UINT8:  header.dtype = NPY_UINT8;   break;
      case GPU_CORE_DTYPE_UINT16: header.dtype = NPY_UINT16;  break;
      case GPU_CORE_DTYPE_INT32:  header.dtype = NPY_INT32;   break;
      default:                    header.dtype = NPY_FLOAT32; break;
    }
  }
  header.ndim = ndim;
  for (uint32_t d = 0; d < ndim; d++) header.shape[d] = shape[d];

  /* An array without elements has nothing to map. */
  const void *data = NULL;
  if (gpu_core_buffer_size(buf) > 0) {
    data = gpu_core_buffer_map(buf);
    if (!data) {
      g_npy_status = GPU_NA_NPY_CORE_ERROR;
      return -1;
    }
  }
  npy_error error;
  npy_status st = npy_save(path, &header, data, &error);
  if (data) gpu_core_buffer_unmap(buf);
  if (st != NPY_OK) {
    npy_set_error(&error);
    return -1;
  }
  return 0;
}

gpu_core_buffer *gpu_na_load_npy(const char *path, long expected_dtype) {
  npy_reset();
  if (!path) {
    g_npy_status = GPU_NA_NPY_CORE_ERROR;
    gpu_core_fail(GPU_CORE_ARGUMENT, "load_npy: path is NULL");
    return NULL;
  }
  npy_reader *reader = NULL;
  npy_header header;
  npy_error error;
  if (npy_open(path, &reader, &header, &error) != NPY_OK) {
    npy_set_error(&error);
    return NULL;
  }
  g_npy_file_dtype = (long)header.dtype;
  if (expected_dtype >= 0 && (long)header.dtype != expected_dtype) {
    npy_close(reader);
    g_npy_status = GPU_NA_NPY_DTYPE_MISMATCH;
    return NULL;
  }

  /* A complex64 array of shape S is a complex array of shape S: the core
   * adds the part dimension (re, im) and the tag. */
  int64_t shape[NPY_MAX_DIMS];
  for (uint32_t d = 0; d < header.ndim; d++) shape[d] = header.shape[d];
  gpu_core_buffer *buf = header.dtype == NPY_COMPLEX64
    ? gpu_na_create_complex((long)header.ndim, shape)
    : gpu_na_create(npy_buffer_dtypes[header.dtype], (long)header.ndim, shape);
  if (!buf) {
    npy_close(reader);
    g_npy_status = GPU_NA_NPY_CORE_ERROR;
    return NULL;
  }

  npy_status st = NPY_OK;
  if (npy_data_size(&header) > 0) {
    void *data = gpu_core_buffer_map(buf);
    if (!data) {
      gpu_core_buffer_release(buf);
      npy_close(reader);
      g_npy_status = GPU_NA_NPY_CORE_ERROR;
      return NULL;
    }
    st = npy_read(reader, data, &error);
    gpu_core_buffer_unmap(buf);
  }
  npy_close(reader);
  if (st != NPY_OK) {
    gpu_core_buffer_release(buf);
    npy_set_error(&error);
    return NULL;
  }
  return buf;
}
