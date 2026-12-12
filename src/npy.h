/* npy.h -- reading and writing NumPy's .npy format: the core.
 *
 * Plain C. This header and npy.c include no mruby header and no
 * gpu_runtime.h: they take and return C types and buffers, and report an
 * error as a value (a status, and a message for the caller to show). The
 * binding for mruby is gpu_narray_npy.c; another binding can use this core
 * as it is.
 *
 * What is read and written is what mruby-gpu-narray can hold:
 *
 *   - format version 1.0 when writing; 1.0, 2.0 and 3.0 when reading
 *   - little-endian data in C (row-major) order
 *   - float32 ('<f4'), uint8 ('|u1'), uint16 ('<u2'), int32 ('<i4') and
 *     complex64 ('<c8')
 *   - 1 to NPY_MAX_DIMS dimensions; one fewer for complex64, because the
 *     gem holds a complex array as float32 with a last dimension of 2
 *   - at most 2**32 - 1 numbers (a complex64 element is two)
 *
 * Anything else in a well-formed file is NPY_ERROR_UNSUPPORTED, with a
 * message that names it.
 *
 * The format: https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html
 */
#ifndef GPU_NARRAY_NPY_H
#define GPU_NARRAY_NPY_H

#include <stddef.h>
#include <stdint.h>

/* The most dimensions an array can have. The binding checks that this is
 * the runtime's GPU_RT_MAX_DIMS. */
#define NPY_MAX_DIMS 4

typedef enum {
  NPY_FLOAT32 = 0,   /* '<f4' */
  NPY_UINT8,         /* '|u1' */
  NPY_UINT16,        /* '<u2' */
  NPY_INT32,         /* '<i4' */
  NPY_COMPLEX64,     /* '<c8': two float32, the real part first */
  NPY_DTYPE_COUNT
} npy_dtype;

typedef enum {
  NPY_OK = 0,
  NPY_ERROR_IO,          /* the file cannot be opened, read or written */
  NPY_ERROR_FORMAT,      /* not a .npy file, or a damaged or truncated one */
  NPY_ERROR_UNSUPPORTED  /* a valid array that this gem cannot hold */
} npy_status;

#define NPY_MESSAGE_SIZE 512

/* Filled by a function that returns something other than NPY_OK. */
typedef struct {
  npy_status status;
  char       message[NPY_MESSAGE_SIZE];   /* NUL-terminated */
} npy_error;

/* What a .npy file says about its array. */
typedef struct {
  npy_dtype dtype;
  uint32_t  ndim;                  /* 1 .. NPY_MAX_DIMS as the file counts them:
                                      a complex64 element is one element */
  uint32_t  shape[NPY_MAX_DIMS];   /* outermost first */

  /* Set when a header is read; not used when one is written. */
  uint8_t   major, minor;          /* format version */
  uint64_t  data_offset;           /* where the data starts in the file */
} npy_header;

/* Bytes per element: 8 for complex64. */
size_t npy_dtype_size(npy_dtype dtype);

/* "<f4", ... as the header spells it, and "float32", ... as NumPy names it. */
const char *npy_dtype_descr(npy_dtype dtype);
const char *npy_dtype_name(npy_dtype dtype);

/* The size of the data in bytes: the element count times npy_dtype_size(). */
uint64_t npy_data_size(const npy_header *header);

/* ---- The header, in memory ---- */

/* Room for any header that npy_header_write() writes. */
#define NPY_HEADER_CAPACITY 256

/* Write the header of a version 1.0 file into `out`: the magic string, the
 * version, the length and the dictionary, padded as NumPy pads it, so that
 * the file is byte for byte what numpy.save writes for the same array.
 * *size receives the number of bytes, which is where the data starts. */
npy_status npy_header_write(const npy_header *header, uint8_t *out, size_t capacity,
                            size_t *size, npy_error *error);

/* From the first bytes of a file (12 are always enough; a version 1.0 file
 * needs 10), the size of its whole header: npy_header_parse() needs that
 * many bytes. */
npy_status npy_header_size(const uint8_t *bytes, size_t size, size_t *header_size,
                           npy_error *error);

/* Read a header from the first `size` bytes of a file. */
npy_status npy_header_parse(const uint8_t *bytes, size_t size, npy_header *header,
                            npy_error *error);

/* ---- Files ----
 *
 * No function here leaves a file open, so a caller that has to raise
 * between two of them has nothing to close. Messages start with the path. */

/* Read and check the header of the file at `path`. Also checks, where the
 * file's size can be asked, that all of the data is there. */
npy_status npy_load_header(const char *path, npy_header *header, npy_error *error);

/* Read the data of a file whose header npy_load_header() gave, into `dst`,
 * which has room for npy_data_size(header) bytes. The values arrive in the
 * host's byte order. */
npy_status npy_load_data(const char *path, const npy_header *header, void *dst,
                         npy_error *error);

/* Write an array to `path`, replacing the file if it exists. `data` holds
 * npy_data_size(header) bytes in the host's byte order, in C order; it is
 * not read when that is 0. A file that could not be written whole is
 * removed. */
npy_status npy_save(const char *path, const npy_header *header, const void *data,
                    npy_error *error);

#endif
