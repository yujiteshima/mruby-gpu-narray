/* npy.c -- reading and writing NumPy's .npy format: the core.
 *
 * Plain C: no mruby header, no gpu_runtime.h. See npy.h.
 *
 * A .npy file is
 *
 *   "\x93NUMPY"            the magic string, 6 bytes
 *   major, minor           the format version, one byte each
 *   header length          little-endian: 2 bytes in version 1.0, 4 in 2.0 and 3.0
 *   header                 a Python dictionary as text, padded with spaces
 *                          and ended with a newline:
 *                          {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }
 *   data                   the elements, in the order and the byte order
 *                          that the header gives
 */
#if !defined(_WIN32)
/* For files past 2 GiB where long is 32 bits, and for fseeko() and ftello()
 * under a strict -std=c99. */
#  if !defined(_FILE_OFFSET_BITS)
#    define _FILE_OFFSET_BITS 64
#  endif
#  if !defined(_POSIX_C_SOURCE)
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "npy.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
typedef __int64 npy_off;
#  define npy_fseek _fseeki64
#  define npy_ftell _ftelli64
#else
#  include <sys/types.h>
typedef off_t npy_off;
#  define npy_fseek fseeko
#  define npy_ftell ftello
#endif

#define NPY_MAGIC     "\x93NUMPY"
#define NPY_MAGIC_LEN 6

/* numpy.lib.format pads a header so that the data starts at a multiple of
 * ARRAY_ALIGN, and leaves room for the first extent to grow to
 * GROWTH_AXIS_MAX_DIGITS digits, so that a file can be appended to without
 * moving its data. npy_header_write() does the same, to write the same bytes. */
#define NPY_ARRAY_ALIGN            64
#define NPY_GROWTH_AXIS_MAX_DIGITS 21

/* A header longer than this is not read. The longest that this gem's arrays
 * need is under 200 bytes; version 2.0 exists for structured dtypes with
 * headers past 64 KiB, which are not supported anyway. */
#define NPY_HEADER_MAX (1u << 20)

#define NPY_SUPPORTED \
  "float32 ('<f4'), uint8 ('|u1'), uint16 ('<u2'), int32 ('<i4') and complex64 ('<c8')"

static const struct {
  const char *type;    /* the descr without its byte-order character */
  const char *descr;
  const char *name;
  size_t      size;    /* bytes per element */
  size_t      unit;    /* bytes per number: what a byte swap reverses */
  uint32_t    parts;   /* numbers per element */
} dtypes[NPY_DTYPE_COUNT] = {
  [NPY_FLOAT32]   = { "f4", "<f4", "float32",   4, 4, 1 },
  [NPY_UINT8]     = { "u1", "|u1", "uint8",     1, 1, 1 },
  [NPY_UINT16]    = { "u2", "<u2", "uint16",    2, 2, 1 },
  [NPY_INT32]     = { "i4", "<i4", "int32",     4, 4, 1 },
  [NPY_COMPLEX64] = { "c8", "<c8", "complex64", 8, 4, 2 },
};

size_t npy_dtype_size(npy_dtype dtype) { return dtypes[dtype].size; }
const char *npy_dtype_descr(npy_dtype dtype) { return dtypes[dtype].descr; }
const char *npy_dtype_name(npy_dtype dtype) { return dtypes[dtype].name; }

static npy_status fail(npy_error *error, npy_status status, const char *fmt, ...) {
  if (error) {
    va_list ap;
    error->status = status;
    va_start(ap, fmt);
    vsnprintf(error->message, sizeof(error->message), fmt, ap);
    va_end(ap);
  }
  return status;
}

/* Put "path: " in front of a message. */
static npy_status with_path(npy_error *error, const char *path) {
  char message[NPY_MESSAGE_SIZE];
  memcpy(message, error->message, sizeof(message));
  message[sizeof(message) - 1] = '\0';
  snprintf(error->message, sizeof(error->message), "%s: %s", path, message);
  return error->status;
}

static int host_is_little_endian(void) {
  const uint16_t one = 1;
  return *(const uint8_t *)&one == 1;
}

/* Reverse the bytes of each `unit`-byte number in place. */
static void swap_bytes(uint8_t *p, size_t bytes, size_t unit) {
  for (size_t i = 0; i + unit <= bytes; i += unit) {
    for (size_t a = 0, b = unit - 1; a < b; a++, b--) {
      uint8_t t = p[i + a];
      p[i + a] = p[i + b];
      p[i + b] = t;
    }
  }
}

/* The number of elements: 0 if an extent is 0, whatever the others are. */
static uint64_t element_count(const npy_header *header, int *too_many) {
  uint64_t count = 1;
  *too_many = 0;
  for (uint32_t d = 0; d < header->ndim; d++) {
    if (header->shape[d] == 0) return 0;
  }
  for (uint32_t d = 0; d < header->ndim; d++) {
    count *= header->shape[d];
    if (count * dtypes[header->dtype].parts > (uint64_t)UINT32_MAX) {
      *too_many = 1;
      return 0;
    }
  }
  return count;
}

uint64_t npy_data_size(const npy_header *header) {
  int too_many;
  return element_count(header, &too_many) * dtypes[header->dtype].size;
}

/* What this gem can hold, of an array that has `ndim` dimensions in its
 * file. header->ndim and header->shape are read only when it is 1 ..
 * NPY_MAX_DIMS. */
static npy_status check_array(const npy_header *header, uint32_t ndim, npy_error *error) {
  int complex64 = header->dtype == NPY_COMPLEX64, too_many;
  uint32_t max = complex64 ? NPY_MAX_DIMS - 1 : NPY_MAX_DIMS;
  if (ndim == 0) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
      "a zero-dimensional array (shape ()) is not supported: an array has 1 to %d dimensions. "
      "In NumPy, save a.reshape(1)", NPY_MAX_DIMS);
  }
  if (ndim > max) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
      "an array of %u dimensions is not supported: %s array has 1 to %u dimensions%s",
      (unsigned)ndim, complex64 ? "a complex64" : "an", (unsigned)max,
      complex64 ? " here, because it is held as float32 with a last dimension of 2" : "");
  }
  element_count(header, &too_many);
  if (too_many) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
      "the array is too large: an array holds at most 2**32 - 1 numbers%s",
      complex64 ? ", and a complex64 element is two" : "");
  }
  return NPY_OK;
}

/* =========================================================================
 * Writing a header
 * ========================================================================= */

static int decimal_digits(uint32_t v) {
  int digits = 1;
  while (v >= 10) { v /= 10; digits++; }
  return digits;
}

npy_status npy_header_write(const npy_header *header, uint8_t *out, size_t capacity,
                            size_t *size, npy_error *error) {
  char dict[NPY_HEADER_CAPACITY];
  size_t n = 0;
  if ((unsigned)header->dtype >= NPY_DTYPE_COUNT) {
    return fail(error, NPY_ERROR_UNSUPPORTED, "unknown dtype %d", (int)header->dtype);
  }
  npy_status st = check_array(header, header->ndim, error);
  if (st != NPY_OK) return st;

  /* The dictionary as numpy.lib.format writes it: the keys in alphabetical
   * order, each value followed by ", ", and the shape as Python prints a
   * tuple -- "(3,)" for one dimension, "(3, 4)" for two. */
  n += (size_t)snprintf(dict + n, sizeof(dict) - n,
                        "{'descr': '%s', 'fortran_order': False, 'shape': (",
                        dtypes[header->dtype].descr);
  for (uint32_t d = 0; d < header->ndim; d++) {
    n += (size_t)snprintf(dict + n, sizeof(dict) - n, "%s%lu", d > 0 ? ", " : "",
                          (unsigned long)header->shape[d]);
  }
  n += (size_t)snprintf(dict + n, sizeof(dict) - n, "%s), }", header->ndim == 1 ? "," : "");
  for (int i = decimal_digits(header->shape[0]); i < NPY_GROWTH_AXIS_MAX_DIGITS; i++) {
    dict[n++] = ' ';
  }

  /* Spaces up to the alignment, then the newline. NumPy pads by 1 to
   * NPY_ARRAY_ALIGN spaces, never by none. */
  size_t prefix = NPY_MAGIC_LEN + 2 + 2;
  size_t padding = NPY_ARRAY_ALIGN - ((prefix + n + 1) % NPY_ARRAY_ALIGN);
  size_t length = n + padding + 1;
  if (prefix + length > capacity || length > 0xffff) {
    return fail(error, NPY_ERROR_FORMAT, "the header needs %lu bytes, and there is room for %lu",
                (unsigned long)(prefix + length), (unsigned long)capacity);
  }
  memcpy(out, NPY_MAGIC, NPY_MAGIC_LEN);
  out[6] = 1;
  out[7] = 0;
  out[8] = (uint8_t)(length & 0xff);
  out[9] = (uint8_t)(length >> 8);
  memcpy(out + prefix, dict, n);
  memset(out + prefix + n, ' ', padding);
  out[prefix + length - 1] = '\n';
  *size = prefix + length;
  return NPY_OK;
}

/* =========================================================================
 * Reading a header
 * ========================================================================= */

npy_status npy_header_size(const uint8_t *bytes, size_t size, size_t *header_size,
                           npy_error *error) {
  if (size < NPY_MAGIC_LEN || memcmp(bytes, NPY_MAGIC, NPY_MAGIC_LEN) != 0) {
    return fail(error, NPY_ERROR_FORMAT,
                "not a .npy file: it does not start with the magic string \\x93NUMPY");
  }
  if (size < NPY_MAGIC_LEN + 2) {
    return fail(error, NPY_ERROR_FORMAT, "the file ends inside its header (truncated?)");
  }
  unsigned major = bytes[6], minor = bytes[7];
  if (major < 1 || major > 3 || minor != 0) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
                "format version %u.%u is not supported: 1.0, 2.0 and 3.0 are", major, minor);
  }
  size_t prefix = NPY_MAGIC_LEN + 2 + (major == 1 ? 2 : 4);
  if (size < prefix) {
    return fail(error, NPY_ERROR_FORMAT, "the file ends inside its header (truncated?)");
  }
  uint32_t length = (uint32_t)bytes[8] | ((uint32_t)bytes[9] << 8);
  if (major != 1) length |= ((uint32_t)bytes[10] << 16) | ((uint32_t)bytes[11] << 24);
  if (length > NPY_HEADER_MAX) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
                "a header of %lu bytes is not supported: the most is %lu",
                (unsigned long)length, (unsigned long)NPY_HEADER_MAX);
  }
  *header_size = prefix + length;
  return NPY_OK;
}

/* The dictionary's text, and how far it has been read. */
typedef struct {
  const char *p;
  const char *end;
} cursor;

static void skip_space(cursor *c) {
  while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) {
    c->p++;
  }
}

/* Whether the next character is `ch`, after any space. Consumes it if so. */
static int take(cursor *c, char ch) {
  skip_space(c);
  if (c->p < c->end && *c->p == ch) {
    c->p++;
    return 1;
  }
  return 0;
}

/* Whether `word` comes next. Consumes it if so. */
static int take_word(cursor *c, const char *word) {
  size_t len = strlen(word);
  skip_space(c);
  if ((size_t)(c->end - c->p) >= len && memcmp(c->p, word, len) == 0) {
    c->p += len;
    return 1;
  }
  return 0;
}

/* A Python string in either kind of quotes, without escapes: NumPy writes
 * none in these. Copied into `out`, cut to its size. Returns 0 if there is
 * no such string here. */
static int take_string(cursor *c, char *out, size_t capacity) {
  skip_space(c);
  if (c->p >= c->end || (*c->p != '\'' && *c->p != '"')) return 0;
  char quote = *c->p++;
  size_t n = 0;
  while (c->p < c->end && *c->p != quote) {
    if (*c->p == '\\') return 0;
    if (n + 1 < capacity) out[n++] = *c->p;
    c->p++;
  }
  if (c->p >= c->end) return 0;
  c->p++;
  out[n] = '\0';
  return 1;
}

static npy_status malformed(npy_error *error, const char *what) {
  return fail(error, NPY_ERROR_FORMAT, "the header is damaged: %s", what);
}

/* The dtype that a descr names. */
static npy_status descr_dtype(const char *descr, npy_dtype *dtype, npy_error *error) {
  char order = descr[0];
  if (order != '\0') {
    for (int d = 0; d < NPY_DTYPE_COUNT; d++) {
      if (strcmp(descr + 1, dtypes[d].type) != 0) continue;
      /* One byte has no order: NumPy writes '|u1', and reads any of these. */
      if (dtypes[d].unit == 1 ? strchr("|<>=", order) != NULL : order == '<') {
        *dtype = (npy_dtype)d;
        return NPY_OK;
      }
      if (order == '>') {
        return fail(error, NPY_ERROR_UNSUPPORTED,
          "the data is big-endian ('%s'), which is not supported: only little-endian is. "
          "In NumPy, save a.astype('%s')", descr, dtypes[d].descr);
      }
    }
  }
  return fail(error, NPY_ERROR_UNSUPPORTED,
    "dtype '%s' is not supported: the dtypes are " NPY_SUPPORTED, descr);
}

/* {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }
 * with the keys in any order, any space between the tokens, and either kind
 * of quotes: what Python's literal_eval, which NumPy reads it with, takes
 * for a header that has these three keys. */
static npy_status parse_dict(cursor *c, npy_header *header, npy_error *error) {
  char descr[32] = "";
  int have_descr = 0, have_order = 0, have_shape = 0, fortran_order = 0, extent_too_large = 0;
  uint32_t ndim = 0;

  if (!take(c, '{')) return malformed(error, "it is not a dictionary");
  while (!take(c, '}')) {
    char key[32];
    if (!take_string(c, key, sizeof(key))) return malformed(error, "a key is not a string");
    if (!take(c, ':')) return malformed(error, "a key has no value");

    if (strcmp(key, "descr") == 0) {
      skip_space(c);
      if (c->p < c->end && *c->p == '[') {
        return fail(error, NPY_ERROR_UNSUPPORTED,
          "a structured dtype is not supported: the dtypes are " NPY_SUPPORTED);
      }
      if (!take_string(c, descr, sizeof(descr))) return malformed(error, "'descr' is not a string");
      have_descr = 1;
    } else if (strcmp(key, "fortran_order") == 0) {
      if (take_word(c, "True")) fortran_order = 1;
      else if (take_word(c, "False")) fortran_order = 0;
      else return malformed(error, "'fortran_order' is not True or False");
      have_order = 1;
    } else if (strcmp(key, "shape") == 0) {
      if (!take(c, '(')) return malformed(error, "'shape' is not a tuple");
      ndim = 0;
      while (!take(c, ')')) {
        uint64_t extent = 0;
        int digits = 0;
        skip_space(c);
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
          if (extent <= (uint64_t)UINT32_MAX) extent = extent * 10 + (uint64_t)(*c->p - '0');
          c->p++;
          digits++;
        }
        if (digits == 0) return malformed(error, "an extent of 'shape' is not a number");
        if (c->p < c->end && *c->p == 'L') c->p++;   /* Python 2 wrote "3L" */
        if (extent > (uint64_t)UINT32_MAX) extent_too_large = 1;
        if (ndim < NPY_MAX_DIMS) header->shape[ndim] = (uint32_t)extent;
        ndim++;
        if (take(c, ',')) continue;
        if (take(c, ')')) break;
        return malformed(error, "'shape' is not a tuple");
      }
      have_shape = 1;
    } else {
      return fail(error, NPY_ERROR_FORMAT, "the header is damaged: unexpected key '%s'", key);
    }

    if (take(c, ',')) continue;
    if (take(c, '}')) break;
    return malformed(error, "a value is not followed by ',' or '}'");
  }
  skip_space(c);
  if (c->p != c->end) return malformed(error, "there is text after the dictionary");
  if (!have_descr) return malformed(error, "it has no 'descr'");
  if (!have_order) return malformed(error, "it has no 'fortran_order'");
  if (!have_shape) return malformed(error, "it has no 'shape'");

  /* Well formed. Now, whether this gem can hold it. */
  npy_status st = descr_dtype(descr, &header->dtype, error);
  if (st != NPY_OK) return st;
  if (fortran_order) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
      "the array is in Fortran (column-major) order, which is not supported: only C order is. "
      "In NumPy, save numpy.ascontiguousarray(a)");
  }
  if (extent_too_large) {
    return fail(error, NPY_ERROR_UNSUPPORTED,
      "the array is too large: an extent is at most 2**32 - 1");
  }
  header->ndim = ndim <= NPY_MAX_DIMS ? ndim : 0;
  return check_array(header, ndim, error);
}

npy_status npy_header_parse(const uint8_t *bytes, size_t size, npy_header *header,
                            npy_error *error) {
  size_t header_size;
  npy_status st = npy_header_size(bytes, size, &header_size, error);
  if (st != NPY_OK) return st;
  if (size < header_size) {
    return fail(error, NPY_ERROR_FORMAT, "the file ends inside its header (truncated?)");
  }
  size_t prefix = NPY_MAGIC_LEN + 2 + (bytes[6] == 1 ? 2 : 4);
  cursor c = { (const char *)bytes + prefix, (const char *)bytes + header_size };
  memset(header, 0, sizeof(*header));
  st = parse_dict(&c, header, error);
  if (st != NPY_OK) return st;
  header->major = bytes[6];
  header->minor = bytes[7];
  header->data_offset = header_size;
  return NPY_OK;
}

/* =========================================================================
 * Files
 * ========================================================================= */

npy_status npy_load_header(const char *path, npy_header *header, npy_error *error) {
  npy_error local;
  uint8_t first[12];
  size_t header_size;
  if (!error) error = &local;

  FILE *f = fopen(path, "rb");
  if (!f) {
    return fail(error, NPY_ERROR_IO, "%s: cannot open the file for reading: %s",
                path, strerror(errno));
  }
  size_t got = fread(first, 1, sizeof(first), f);
  npy_status st = npy_header_size(first, got, &header_size, error);
  if (st != NPY_OK) {
    fclose(f);
    return with_path(error, path);
  }
  /* A version 1.0 header can be shorter than what was just read. */
  size_t size = header_size > got ? header_size : got;
  uint8_t *bytes = (uint8_t *)malloc(size);
  if (!bytes) {
    fclose(f);
    return fail(error, NPY_ERROR_IO, "%s: out of memory reading a header of %lu bytes",
                path, (unsigned long)size);
  }
  memcpy(bytes, first, got);
  if (header_size > got) got += fread(bytes + got, 1, header_size - got, f);
  st = npy_header_parse(bytes, got, header, error);
  free(bytes);
  if (st != NPY_OK) {
    fclose(f);
    return with_path(error, path);
  }

  /* All of the data must be there. Asked now, so that the caller does not
   * make an array for a file that cannot fill it. A file that cannot say
   * its size (a pipe) is found short by npy_load_data(). */
  uint64_t need = npy_data_size(header);
  if (npy_fseek(f, 0, SEEK_END) == 0) {
    npy_off end = npy_ftell(f);
    if (end >= 0 && (uint64_t)end < header->data_offset + need) {
      uint64_t have = (uint64_t)end > header->data_offset ? (uint64_t)end - header->data_offset : 0;
      fclose(f);
      return fail(error, NPY_ERROR_FORMAT,
        "%s: the file is truncated: its header describes %llu bytes of data, and it holds %llu",
        path, (unsigned long long)need, (unsigned long long)have);
    }
  }
  fclose(f);
  return NPY_OK;
}

npy_status npy_load_data(const char *path, const npy_header *header, void *dst,
                         npy_error *error) {
  npy_error local;
  uint64_t need = npy_data_size(header);
  if (!error) error = &local;
  if (need == 0) return NPY_OK;
  if (need > (uint64_t)SIZE_MAX) {
    return fail(error, NPY_ERROR_UNSUPPORTED, "%s: %llu bytes of data do not fit in memory here",
                path, (unsigned long long)need);
  }

  FILE *f = fopen(path, "rb");
  if (!f) {
    return fail(error, NPY_ERROR_IO, "%s: cannot open the file for reading: %s",
                path, strerror(errno));
  }
  if (npy_fseek(f, (npy_off)header->data_offset, SEEK_SET) != 0) {
    fail(error, NPY_ERROR_IO, "%s: cannot seek to the data: %s", path, strerror(errno));
    fclose(f);
    return error->status;
  }
  size_t got = fread(dst, 1, (size_t)need, f);
  int read_error = ferror(f);
  fclose(f);
  if (got != (size_t)need) {
    if (read_error) {
      return fail(error, NPY_ERROR_IO, "%s: cannot read the data", path);
    }
    return fail(error, NPY_ERROR_FORMAT,
      "%s: the file is truncated: its header describes %llu bytes of data, and it holds %llu",
      path, (unsigned long long)need, (unsigned long long)got);
  }
  if (!host_is_little_endian()) swap_bytes((uint8_t *)dst, got, dtypes[header->dtype].unit);
  return NPY_OK;
}

/* Write `bytes` bytes of host-order numbers as little-endian. */
static int write_data(FILE *f, const uint8_t *data, size_t bytes, size_t unit) {
  if (host_is_little_endian() || unit == 1) {
    return fwrite(data, 1, bytes, f) == bytes;
  }
  uint8_t chunk[4096];   /* a multiple of every unit */
  while (bytes > 0) {
    size_t n = bytes < sizeof(chunk) ? bytes : sizeof(chunk);
    memcpy(chunk, data, n);
    swap_bytes(chunk, n, unit);
    if (fwrite(chunk, 1, n, f) != n) return 0;
    data += n;
    bytes -= n;
  }
  return 1;
}

npy_status npy_save(const char *path, const npy_header *header, const void *data,
                    npy_error *error) {
  npy_error local;
  uint8_t head[NPY_HEADER_CAPACITY];
  size_t head_size;
  if (!error) error = &local;

  npy_status st = npy_header_write(header, head, sizeof(head), &head_size, error);
  if (st != NPY_OK) return with_path(error, path);
  uint64_t bytes = npy_data_size(header);
  if (bytes > (uint64_t)SIZE_MAX) {
    return fail(error, NPY_ERROR_UNSUPPORTED, "%s: %llu bytes of data do not fit in memory here",
                path, (unsigned long long)bytes);
  }

  FILE *f = fopen(path, "wb");
  if (!f) {
    return fail(error, NPY_ERROR_IO, "%s: cannot open the file for writing: %s",
                path, strerror(errno));
  }
  int ok = fwrite(head, 1, head_size, f) == head_size;
  if (ok && bytes > 0) {
    ok = write_data(f, (const uint8_t *)data, (size_t)bytes, dtypes[header->dtype].unit);
  }
  int write_errno = errno;
  /* fclose() writes what is still buffered, so it can be the call that fails. */
  if (fclose(f) != 0 && ok) {
    ok = 0;
    write_errno = errno;
  }
  if (!ok) {
    remove(path);
    return fail(error, NPY_ERROR_IO, "%s: cannot write the file: %s", path, strerror(write_errno));
  }
  return NPY_OK;
}
