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
 *   - little-endian data in C (row-major) order. Read as well: a dtype
 *     without a byte order ('=f4', '|f4', 'f4'), which is the reader's own,
 *     and Fortran order where it is the same bytes as C order, which is an
 *     array with at most one extent above 1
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
  uint8_t   host_order;            /* the data is in the reader's byte order
                                      ('=f4'), not little-endian ('<f4') */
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
 * Messages start with the path. */

/* A file that is open for reading. It is the one thing of this core that a
 * caller has to release: every way out of the caller, an exception that
 * unwinds it included, must reach npy_close(). */
typedef struct npy_reader npy_reader;

/* Open the file at `path`, and read and check its header. Also checks that
 * the data fits in memory here and, for a regular file, that all of it is
 * there, so that the caller can make the array before reading into it.
 * On NPY_OK, *reader is to be closed with npy_close(); otherwise it is NULL
 * and nothing is open.
 *
 * The file is opened once and read in order, without seeking. So the header
 * and the data are from the same file even if another is moved to `path`
 * between npy_open() and npy_read(), and `path` can be a pipe. */
npy_status npy_open(const char *path, npy_reader **reader, npy_header *header,
                    npy_error *error);

/* Read the data into `dst`, which has room for npy_data_size() bytes of the
 * header that npy_open() gave. The values arrive in the host's byte order.
 * Once per reader. */
npy_status npy_read(npy_reader *reader, void *dst, npy_error *error);

/* Close the file. NULL is allowed, and does nothing. */
void npy_close(npy_reader *reader);

/* Write an array to `path`. `data` holds npy_data_size(header) bytes in the
 * host's byte order, in C order; it is not read when that is 0.
 *
 * The file appears whole or not at all. The array is written to a new file
 * next to the one that `path` names (through any symbolic link, which
 * stays), and that file then takes its place, with the permissions of the
 * file it replaces. If anything fails, the new file is removed and what
 * `path` named is as it was. This needs permission to create a file in the
 * directory.
 *
 * Two exceptions. A `path` that names something other than a regular file
 * (a pipe, /dev/stdout) is written to directly. On Windows the file is
 * written in place, and a failure can leave part of it. */
npy_status npy_save(const char *path, const npy_header *header, const void *data,
                    npy_error *error);

#endif
