/* gpu_narray_core.h -- the core of mruby-gpu-narray: N-dimensional arrays
 * on the runtime's core, in plain C.
 *
 * Both forms of narray are built on it (the runtime's docs/spinel.md,
 * section 6): the binding for mruby (src/gpu_narray.c) and the binding for
 * Spinel. The core includes no mruby header and no Spinel header, and it
 * never raises. It follows the conventions of the runtime's gpu_core.h:
 *
 *  - An array is a gpu_core_buffer of the runtime's core: its dtype and its
 *    shape are the buffer's, so a buffer that another gem made is an array
 *    too. A complex array of shape S is a float32 buffer of shape S + [2],
 *    (re, im) interleaved, with GPU_NA_TAG_COMPLEX in its tag.
 *  - A function that makes an array returns a new buffer, which the caller
 *    owns, or NULL. A function that does something else returns 0, or -1.
 *    The reason for a failure is in the runtime's last-error record
 *    (gpu_core_last_error_kind(), _message()), and the binding raises what
 *    it stands for. The messages are the ones mruby-gpu-narray has always
 *    raised.
 *  - Arguments and results are integers, doubles, plain pointers and
 *    handles, so that Spinel's ffi_func can call every function here. A
 *    shape is an array of int64_t, outermost first.
 *  - A function that makes a buffer may start a collection (the runtime's
 *    collect hook) before it returns. Whatever buffer the caller passes in
 *    must stay reachable until the call returns: an object that holds one
 *    is kept in a local variable, in `self` or in an argument.
 *  - The device starts, and the built-in pipelines are made, the first time
 *    a function needs them, or at gpu_na_init().
 *  - Everything runs on one thread.
 *
 * What a binding does on its own: reading Ruby values (an Integer from a
 * Float, a Range, a nested Array), choosing the class of a result (from its
 * dtype, and its tag for GPU::SComplex), and building Ruby values from
 * elements.
 *
 * This file includes "gpu_core.h", a copy of the runtime's src/core/gpu_core.h
 * kept next to it, because spin gives a package's C no path to another
 * package's headers. CI fails when the copy differs from the runtime's, and
 * gpu_na_check_core() fails when the runtime it runs with has another API.
 */
#ifndef GPU_NARRAY_CORE_H
#define GPU_NARRAY_CORE_H

#include <stddef.h>
#include <stdint.h>
#include "gpu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- API version ----
 *
 * The version of this header. The rules are those of GPU_CORE_API_VERSION.
 *
 *   0.1  the first
 *   0.2  complex arithmetic: every operation between complex arrays, real
 *        arrays and numbers; gpu_na_conj, gpu_na_imag, gpu_na_abs
 *   0.3  reductions along an axis and argmax, argmin: gpu_na_reduce,
 *        gpu_na_reduce_all; gpu_na_unravel_index
 *   0.4  FFT along an axis, inverse FFT, fftshift/ifftshift, rfftfreq,
 *        window functions: gpu_na_rfft_axis, gpu_na_fft_axis,
 *        gpu_na_ifft_axis, gpu_na_irfft, gpu_na_fftshift, gpu_na_ifftshift,
 *        gpu_na_rfftfreq, gpu_na_window
 *   0.5  slice assignment and frombuffer: gpu_na_slice_assign_int,
 *        gpu_na_slice_assign_float, gpu_na_slice_assign_buffer,
 *        gpu_na_frombuffer
 *   0.6  .npy file I/O: gpu_na_save_npy, gpu_na_load_npy,
 *        gpu_na_npy_error_status, gpu_na_npy_error_message,
 *        gpu_na_npy_file_dtype, gpu_na_npy_dtype_name,
 *        gpu_na_npy_dtype_descr
 *   0.7  element-wise math (sin, cos, sqrt, exp, log, real abs),
 *        comparisons (eq, ne, lt, le, gt, ge), GPU.where, and left-hand
 *        scalar arithmetic (gpu_na_rbinop_int, gpu_na_rbinop_float)
 *   0.8  more reductions and complex phase: prod, ptp, var, std (ddof:),
 *        keepdims:, multi-axis reductions (gpu_na_reduce_axes,
 *        gpu_na_reduce_all_ex), and gpu_na_angle
 *   0.9  tiled float32 matmul (2-D and batched 3-D) and reproducible GPU
 *        RNG (Philox-4x32-10): gpu_na_matmul, gpu_na_rand
 *   0.10 parallel primitives: sort, argsort, median, cumsum, cumprod,
 *        and histogram (gpu_na_cumsum, gpu_na_cumprod, gpu_na_sort,
 *        gpu_na_argsort, gpu_na_median_axis, gpu_na_median_all,
 *        gpu_na_histogram_edges, gpu_na_histogram_counts) */
#define GPU_NA_API_VERSION_MAJOR 0
#define GPU_NA_API_VERSION_MINOR 10
#define GPU_NA_API_VERSION ((GPU_NA_API_VERSION_MAJOR << 16) | GPU_NA_API_VERSION_MINOR)

long gpu_na_api_version(void);

/* ---- Start and stop ---- */

/* Check that the runtime's core is the API version of the copy of gpu_core.h
 * that this core was compiled with: the same major number, and while it is
 * 0 the same minor number. 0, or -1 (GPU_CORE_RUNTIME) with a message that
 * names both versions. Needs no device. A binding calls it once, when it
 * loads. */
long gpu_na_check_core(void);

/* Start the device and make the built-in pipelines, unless that is done. A
 * shader that the driver rejects is not a failure here: the operations that
 * need it fail, and say why. 0, or -1 when the device cannot start (or, on
 * a host out of memory, a pipeline handle cannot be made). */
long gpu_na_init(void);

/* Give back what the core holds on the device: the pipelines and the table
 * of FFT factors. Call it before the runtime's core shuts the device down.
 * The next function that needs them makes them again. */
void gpu_na_shutdown(void);

/* ---- Arrays ---- */

/* The bit of a buffer's tag (gpu_core_buffer_tag) that marks a complex
 * array. The core sets it on the complex arrays it makes. */
#define GPU_NA_TAG_COMPLEX 1u

/* 1 when `buf` is a complex array, 0 when not. */
long gpu_na_is_complex(const gpu_core_buffer *buf);

/* The checks a binding makes while it reads a shape from its arguments, in
 * the order it reads them: the number of dimensions (1 to GPU_CORE_MAX_DIMS;
 * GPU_CORE_SHAPE), then each extent (0 to 2**32 - 1; GPU_CORE_ARGUMENT).
 * 0 or -1. */
long gpu_na_check_ndim(int64_t ndim);
long gpu_na_check_extent(int64_t extent);

/* The number of elements of `buf`, over every dimension, or -1
 * (GPU_CORE_ARGUMENT) for a buffer that another gem made with more than
 * 2**32 - 1, which no operation of this core takes. */
int64_t gpu_na_count(const gpu_core_buffer *buf);

/* A new array of `dtype` (a GPU_CORE_DTYPE_ value) and the shape given,
 * with undefined contents. An extent may be 0. GPU_CORE_ARGUMENT when it
 * would hold more than 2**32 - 1 elements. */
gpu_core_buffer *gpu_na_create(long dtype, long ndim, const int64_t *shape);

/* A new complex array of shape S, `ndim` 1 to GPU_CORE_MAX_DIMS - 1: a
 * float32 buffer of shape S + [2], with GPU_NA_TAG_COMPLEX. */
gpu_core_buffer *gpu_na_create_complex(long ndim, const int64_t *shape);

/* A new 1-D array of `dtype` (or complex float32 when `is_complex` is
 * non-zero; `dtype` must then be GPU_CORE_DTYPE_FLOAT32) copied from `data`
 * (`size` bytes, host byte order) starting at byte `offset`. When `count` is
 * -1, all remaining bytes are read and `size - offset` must be divisible by
 * the element size (8 for complex). When `count` >= 0, `count` elements must
 * fit in `size - offset`. `data` may be NULL when the resulting array has 0
 * elements. GPU_CORE_ARGUMENT on invalid count, offset, or length. */
gpu_core_buffer *gpu_na_frombuffer(long dtype, long is_complex,
                                   const char *data, size_t size,
                                   int64_t count, int64_t offset);

/* ---- Elements on the host ----
 *
 * Element `index` (row-major, from 0) of a buffer of `dtype` that the caller
 * has mapped with gpu_core_buffer_map(). None of these checks the index, and
 * none fails.
 *
 * Into an integer array an integer wraps around (the low bits are kept), and
 * a float is truncated toward zero and saturated to the dtype's range, with
 * NaN as 0, the same rule as gpu_na_cast(). Into a float32 array either is
 * rounded to the nearest float32. */
void    gpu_na_store_int(void *mapped, long dtype, int64_t index, int64_t value);
void    gpu_na_store_float(void *mapped, long dtype, int64_t index, double value);
/* An element of an integer array as an integer; of a float32 array as a
 * double (gpu_na_load_int truncates it). */
int64_t gpu_na_load_int(const void *mapped, long dtype, int64_t index);
double  gpu_na_load_float(const void *mapped, long dtype, int64_t index);

/* Set every element to `value`, by the rules above. Waits for the
 * dispatches that use `buf`. 0 or -1. */
long gpu_na_fill_int(gpu_core_buffer *buf, int64_t value);
long gpu_na_fill_float(gpu_core_buffer *buf, double value);

/* Set the elements, in row-major order, to start, start + step, ...
 * gpu_na_seq_int on an integer array computes in integers, which wrap
 * around; on a float32 array it is gpu_na_seq_float. gpu_na_seq_float
 * computes start + step * i in double precision and stores it by the rules
 * above. 0 or -1. */
long gpu_na_seq_int(gpu_core_buffer *buf, int64_t start, int64_t step);
long gpu_na_seq_float(gpu_core_buffer *buf, double start, double step);

/* ---- Arithmetic ----
 *
 * Element-wise, on the GPU. The result is a new array; the operands do not
 * change. */
enum { GPU_NA_ADD = 0, GPU_NA_SUB, GPU_NA_MUL, GPU_NA_DIV };

/* a (op) b, broadcast by NumPy's rules, in the wider dtype of the two
 * (uint8 < uint16 < int32 < float32). With a complex operand the result is
 * complex, and a real operand counts as (x, 0), as NumPy converts it: see
 * "Complex arrays" below. GPU_CORE_SHAPE for shapes that do not broadcast. */
gpu_core_buffer *gpu_na_binop(long op, gpu_core_buffer *a, gpu_core_buffer *b);

/* a (op) an integer. An integer array keeps its dtype and computes in 32
 * bits (GPU_CORE_RANGE for a value outside int32); a float32 array computes
 * with the value as a float32. */
gpu_core_buffer *gpu_na_binop_int(long op, gpu_core_buffer *a, int64_t value);

/* a (op) a float, as a float32: the result is float32. */
gpu_core_buffer *gpu_na_binop_float(long op, gpu_core_buffer *a, double value);

/* scalar (op) a: left-hand scalar arithmetic (used by coerce for - and /;
 * + and * delegate to gpu_na_binop_int / gpu_na_binop_float). Same dtype,
 * range, and complex rules as gpu_na_binop_int / gpu_na_binop_float. */
gpu_core_buffer *gpu_na_rbinop_int(long op, int64_t value, gpu_core_buffer *a);
gpu_core_buffer *gpu_na_rbinop_float(long op, double value, gpu_core_buffer *a);

/* -a, as a * -1: on the unsigned dtypes it wraps around. */
gpu_core_buffer *gpu_na_neg(gpu_core_buffer *a);

/* ---- Element-wise math ----
 *
 * sin, cos, sqrt, exp, log on a real array, returning a float32 array of the
 * same shape. GPU_CORE_TYPE for a complex array. */
enum {
  GPU_NA_MATH_SIN = 0,
  GPU_NA_MATH_COS,
  GPU_NA_MATH_SQRT,
  GPU_NA_MATH_EXP,
  GPU_NA_MATH_LOG
};
gpu_core_buffer *gpu_na_math(long op, gpu_core_buffer *a);

/* ---- Element-wise comparisons ----
 *
 * Compare two real arrays (broadcast by NumPy's rules) or a real array and
 * a scalar, returning a GPU_CORE_DTYPE_UINT8 array (0 or 1). Floating-point
 * comparisons follow IEEE-754 / NumPy NaN rules (NaN != x is 1; all other
 * comparisons with NaN are 0). Integer comparisons use exact 32-bit signed
 * arithmetic. GPU_CORE_TYPE for a complex operand. */
enum {
  GPU_NA_CMP_EQ = 0,
  GPU_NA_CMP_NE,
  GPU_NA_CMP_LT,
  GPU_NA_CMP_LE,
  GPU_NA_CMP_GT,
  GPU_NA_CMP_GE
};
gpu_core_buffer *gpu_na_cmp(long op, gpu_core_buffer *a, gpu_core_buffer *b);
gpu_core_buffer *gpu_na_cmp_int(long op, gpu_core_buffer *a, int64_t value);
gpu_core_buffer *gpu_na_cmp_float(long op, gpu_core_buffer *a, double value);

/* ---- Selection: GPU.where(cond, a, b) ----
 *
 * Element-wise cond ? a : b with 3-way NumPy broadcasting across cond, a,
 * and b. Non-zero elements of cond (including NaN for float32; -0.0 is
 * falsy) pick a; zero picks b. Result dtype is promoted from a and b
 * (Int32 when both are integer scalars, float32 when either is float).
 * GPU_CORE_TYPE for a complex operand; GPU_CORE_SHAPE on broadcast mismatch. */
gpu_core_buffer *gpu_na_where_bb(gpu_core_buffer *cond, gpu_core_buffer *a, gpu_core_buffer *b);
gpu_core_buffer *gpu_na_where_bs(gpu_core_buffer *cond, gpu_core_buffer *a,
                                 long b_is_float, int64_t b_int, double b_float);
gpu_core_buffer *gpu_na_where_sb(gpu_core_buffer *cond,
                                 long a_is_float, int64_t a_int, double a_float,
                                 gpu_core_buffer *b);
gpu_core_buffer *gpu_na_where_ss(gpu_core_buffer *cond,
                                 long a_is_float, int64_t a_int, double a_float,
                                 long b_is_float, int64_t b_int, double b_float);

/* ---- Complex arrays ----
 *
 * With a complex array, every operation above gives a complex array, as
 * NumPy computes it for complex64 (numpy/_core/src/umath/loops.c.src),
 * within the precision that Vulkan gives a division and a square root:
 *
 *  - a real array or a number counts as (x, 0): z + x is (re + x, im + 0),
 *    and x - z is (x - re, 0 - im), signs of zero included;
 *  - z * w is (ar br - ai bi, ar bi + ai br), not fused into multiply-adds;
 *  - a quotient is Smith's division, as NumPy does it, and a divisor of
 *    0 + 0i divides each part by +0: an infinity of the part's sign, or NaN
 *    for a part that is 0 or NaN, whatever the signs of the zeros;
 *  - a real array or a number times a complex array scales both parts. That
 *    is NumPy's value but for an infinite or NaN part, whose product with the
 *    other's 0 NumPy adds in, and the sign of a part that comes out 0.
 *
 * A real operand of GPU_CORE_MAX_DIMS dimensions is GPU_CORE_SHAPE: the
 * result would have more than a complex array can. An integer operand is
 * converted to float32 first, and the result is complex64 also where NumPy
 * would give complex128 (an int32 array). */

/* conj(z): the imaginary part with its sign flipped, as a new complex array.
 * GPU_CORE_TYPE for a real array. */
gpu_core_buffer *gpu_na_conj(gpu_core_buffer *a);

/* |a|: for a complex array, hypot(re, im) as float32 (no overflow or
 * underflow, +inf for an infinite part even next to NaN); for a real array,
 * element-wise absolute value in a's dtype (Int32 wraps INT32_MIN as NumPy
 * does; unsigned dtypes return a copy). */
gpu_core_buffer *gpu_na_abs(gpu_core_buffer *a);

/* Phase angle atan2(im, re) in radians [-pi, pi] as a float32 array of the
 * complex array's shape, matching numpy.angle. GPU_CORE_TYPE for a real array. */
gpu_core_buffer *gpu_na_angle(gpu_core_buffer *a);

/* ---- Copies ---- */

/* The elements of `a` as a new array of `dtype`, converted on the GPU (an
 * integer from a float by the rules of "Elements on the host"). A new array
 * also when the dtype is a's. GPU_CORE_TYPE for a complex array. */
gpu_core_buffer *gpu_na_cast(gpu_core_buffer *a, long dtype);

/* The elements of `a`, in row-major order, in a new array of the shape
 * given. One extent may be -1, and is inferred. GPU_CORE_SHAPE when the
 * element counts differ.
 *
 * GPU_CORE_TYPE for a complex array, here and in slicing: its float32 buffer
 * has the part dimension last, and a copy that no longer ends in the (re, im)
 * pair would not be complex. */
gpu_core_buffer *gpu_na_reshape(gpu_core_buffer *a, long ndim, const int64_t *shape);

/* Slicing, with one index for each dimension: `kind` says what it is.
 *
 *   GPU_NA_INDEX_INT     the element at `begin`, counted from the end when
 *                        negative; the dimension is dropped
 *   GPU_NA_INDEX_ALL     the whole dimension
 *   GPU_NA_INDEX_RANGE   begin..end, with the flags below or-ed into the
 *                        kind; a negative end counts from the end
 *
 * Outside its dimension an integer is GPU_CORE_INDEX and a range is
 * GPU_CORE_RANGE. A range may be empty, and 0..-1 and ..-1 are the whole
 * dimension also when it is empty. */
#define GPU_NA_INDEX_INT       0
#define GPU_NA_INDEX_ALL       1
#define GPU_NA_INDEX_RANGE     2
#define GPU_NA_RANGE_EXCL      0x10   /* begin...end */
#define GPU_NA_RANGE_NO_BEGIN  0x20   /* ..end; `begin` is not read */
#define GPU_NA_RANGE_NO_END    0x40   /* begin..; `end` is not read */

/* GPU_CORE_INDEX unless `n` is a's number of dimensions. 0 or -1. A binding
 * that reads its indices one at a time checks this first. */
long gpu_na_check_index_count(const gpu_core_buffer *a, long n);

/* Index `d` alone, as gpu_na_slice() checks it: 0, or -1 with the failure
 * that gpu_na_slice() would report for it. A binding that reads its indices
 * one at a time calls this after reading each, so that the first wrong
 * index is the one reported. */
long gpu_na_check_index(const gpu_core_buffer *a, long d, int64_t kind, int64_t begin,
                        int64_t end);

/* With an integer for every dimension: the element's position in row-major
 * order, to read it with gpu_na_load_int() or _float(). -1 on failure. */
int64_t gpu_na_element_index(const gpu_core_buffer *a, long n, const int64_t *index);

/* With at least one index that is not an integer: a new array of the
 * elements chosen, copied on the GPU. GPU_CORE_TYPE for a complex array, as
 * in gpu_na_reshape(). */
gpu_core_buffer *gpu_na_slice(gpu_core_buffer *a, long n, const int64_t *kind,
                              const int64_t *begin, const int64_t *end);

/* Assign a scalar or a broadcast-compatible real array into an element or
 * slice of `dst`, writing through a host mapping (waits for the batch).
 * Follows the conversion rules of "Elements on the host" when storing a
 * scalar or converting between real dtypes. Zero-element slices are no-ops
 * after all checks pass. `gpu_na_slice_assign_int` and `_float` accept both
 * all-integer (single-element) and slice indices; `_buffer` requires a slice
 * (at least one non-integer index) and broadcasts `src` into the slice shape
 * (GPU_CORE_SHAPE otherwise). Self-aliasing (`src == dst`) is handled via a
 * temporary host copy. GPU_CORE_TYPE for a complex `dst` or `src`. 0 or -1. */
long gpu_na_slice_assign_int(gpu_core_buffer *dst, long n, const int64_t *kind,
                             const int64_t *begin, const int64_t *end, int64_t value);
long gpu_na_slice_assign_float(gpu_core_buffer *dst, long n, const int64_t *kind,
                               const int64_t *begin, const int64_t *end, double value);
long gpu_na_slice_assign_buffer(gpu_core_buffer *dst, long n, const int64_t *kind,
                                const int64_t *begin, const int64_t *end,
                                gpu_core_buffer *src);

/* ---- Reductions ---- */

/* The sum of every element of a float32 array, added in double precision on
 * the host from one partial sum per 256 elements. 0.0 for an empty array.
 * 0 or -1 (GPU_CORE_ARGUMENT for another dtype). Waits for the dispatches
 * that lead to `a`. The partial sums are a buffer of the core's, given back
 * before this returns. */
long gpu_na_sum_float(gpu_core_buffer *a, double *out);

/* The exact sum of every element of an integer array, 0 for an empty one.
 * 0 or -1 (GPU_CORE_ARGUMENT for float32). */
long gpu_na_sum_int(gpu_core_buffer *a, int64_t *out);

/* The reductions of gpu_na_reduce and gpu_na_reduce_all, with NumPy's
 * results (shader/reduce.comp has the details):
 *
 *   sum     float32 sums in float32; integer sums wrap around in Int32
 *           (NumPy: int64 or uint64, so the result is its low 32 bits)
 *   mean    the sum times the reciprocal of the count, rounded to float32;
 *           a float32 for every dtype (NumPy: float64 for integers), from
 *           an exact sum for integers. NaN for no element.
 *   max     the largest element in the array's dtype; NaN if there is a NaN.
 *   min     max of -0.0 and +0.0 is +0.0, min is -0.0, in either order.
 *   argmax  the index of the first largest (smallest) element, or of the
 *   argmin  first NaN if there is one; -0.0 and +0.0 are equal there. Int32
 *           indices (NumPy: int64).
 *
 * max, min, argmax and argmin of no element are GPU_CORE_SHAPE (NumPy's
 * ValueError); sum is 0 and mean NaN. A complex array is GPU_CORE_TYPE. */
enum {
  GPU_NA_REDUCE_SUM = 0, GPU_NA_REDUCE_MEAN, GPU_NA_REDUCE_MAX, GPU_NA_REDUCE_MIN,
  GPU_NA_REDUCE_ARGMAX, GPU_NA_REDUCE_ARGMIN,
  GPU_NA_REDUCE_PROD, GPU_NA_REDUCE_PTP, GPU_NA_REDUCE_VAR, GPU_NA_REDUCE_STD
};

/* Multi-axis reduction returning a new array. `naxes == -1` reduces all
 * axes (used with keepdims != 0); `naxes >= 0` reduces the listed axes
 * (negative counts from the end; duplicates fail with GPU_CORE_ARGUMENT;
 * out of bounds fails with GPU_CORE_INDEX). `keepdims != 0` retains reduced
 * axes with extent 1. `ddof` is the delta degrees of freedom for VAR and STD. */
gpu_core_buffer *gpu_na_reduce_axes(gpu_core_buffer *a, long op,
                                    long naxes, const int64_t *axes,
                                    long keepdims, double ddof);

/* Scalar reduction over every element (supports all ops including PROD, PTP,
 * VAR, STD with `ddof`). Returns 0 if *fout was written, 1 if *iout was
 * written, or -1 on error. */
long gpu_na_reduce_all_ex(gpu_core_buffer *a, long op, double ddof,
                          double *fout, int64_t *iout);

/* Along `axis`, which counts from the end when negative: a new array of a's
 * shape without that axis (GPU_CORE_INDEX for an axis out of bounds). A
 * one-dimensional `a` gives shape [1], where NumPy gives a scalar: a binding
 * calls gpu_na_reduce_all for that. One to a few dispatches, labelled with
 * the reduction's name; max and min of UInt8 and UInt16 add a copy into the
 * dtype. Nothing waits. */
gpu_core_buffer *gpu_na_reduce(gpu_core_buffer *a, long op, long axis);

/* Over every element. An integer result (argmax and argmin; sum, max and min
 * of an integer array) goes to *iout and the call returns 1; a float (sum,
 * max and min of float32; every mean) goes to *fout and it returns 0. -1 on
 * failure. sum and mean of every element are gpu_na_sum_float's or
 * gpu_na_sum_int's sum (added in double precision, or exactly), and that
 * sum divided by the count in double precision. Waits for the batch. */
long gpu_na_reduce_all(gpu_core_buffer *a, long op, double *fout, int64_t *iout);

/* The most extents gpu_na_unravel_index takes, as NumPy 2. */
#define GPU_NA_UNRAVEL_MAX_DIMS 64

/* The position of element `index` of an array of shape `shape` (`n`
 * extents, row-major), as numpy.unravel_index(index, shape): out[0] to
 * out[n - 1]. 0 or -1: GPU_CORE_INDEX for an index outside 0 .. size - 1, a
 * negative one included (NumPy: ValueError), and GPU_CORE_ARGUMENT for more
 * than GPU_NA_UNRAVEL_MAX_DIMS extents, a negative extent, or a size past
 * 2**63 - 1. No extent (n 0) has one position, index 0. Needs no device. */
long gpu_na_unravel_index(int64_t index, long n, const int64_t *shape, int64_t *out);

/* ---- Spectra ----
 *
 * Radix-2 transforms on the GPU, of real (float32) or complex arrays. Each
 * result is a new complex array. A transform is 1 + ceil(log2(rows) / 2) +
 * ceil(log2(cols) / 2) dispatches, labelled with its name. The table of
 * factors is the core's: the largest one made so far is kept, for every
 * shorter transform too, until gpu_na_shutdown(). */

/* The DFT of a one-dimensional array of a power-of-two length >= 2: all n
 * bins. */
gpu_core_buffer *gpu_na_rfft(gpu_core_buffer *a);

/* The DFT along `axis` (negative counts from the end) of a real (float32)
 * array of 1 to 3 dimensions, with a power-of-two extent >= 1 along `axis`:
 * all n bins as a new complex array of the same shape. */
gpu_core_buffer *gpu_na_rfft_axis(gpu_core_buffer *a, long axis);

/* The forward or inverse DFT along `axis` of a real (float32) or complex
 * array of 1 to 3 dimensions, with a power-of-two extent >= 1 along `axis`.
 * gpu_na_ifft_axis() scales by 1 / len. Returns a new complex array. */
gpu_core_buffer *gpu_na_fft_axis(gpu_core_buffer *a, long axis);
gpu_core_buffer *gpu_na_ifft_axis(gpu_core_buffer *a, long axis);

/* The inverse of the full-spectrum rfft along `axis`: computes the real part
 * of gpu_na_ifft_axis(), returning a float32 array of the same shape. When
 * `n` is -1 it defaults to the extent along `axis`; otherwise `n` must be >= 1
 * and equal that extent (GPU_CORE_SHAPE if it does not). */
gpu_core_buffer *gpu_na_irfft(gpu_core_buffer *a, long axis, int64_t n);

/* Circular shift of the zero-frequency component to the center (or back),
 * matching numpy.fft.fftshift / ifftshift on any dtype (and complex arrays,
 * leaving the part dimension unshifted). When `naxes` is -1 all axes are
 * shifted (`axes` is ignored); when 0 a copy is returned; otherwise each
 * listed axis is shifted in order (negative counts from the end). */
gpu_core_buffer *gpu_na_fftshift(gpu_core_buffer *a, long naxes, const int64_t *axes);
gpu_core_buffer *gpu_na_ifftshift(gpu_core_buffer *a, long naxes, const int64_t *axes);

/* The two-dimensional DFT of a [rows, cols] array with power-of-two
 * extents, like numpy.fft.fft2: not scaled. */
gpu_core_buffer *gpu_na_fft2(gpu_core_buffer *a);

/* The inverse of gpu_na_fft2(), scaled by 1 / (rows * cols) like
 * numpy.fft.ifft2. */
gpu_core_buffer *gpu_na_ifft2(gpu_core_buffer *a);

/* The real or the imaginary parts of a complex array, as a float32 array of
 * its shape. GPU_CORE_TYPE for a real array. */
gpu_core_buffer *gpu_na_real(gpu_core_buffer *a);
gpu_core_buffer *gpu_na_imag(gpu_core_buffer *a);

/* sqrt(re^2 + im^2), or re^2 + im^2, of the first `count` points of a
 * one-dimensional complex array, as a float32 array. A negative `count` is
 * half the points (the bins of a real input that are not mirrored), and a
 * larger one than there are is all of them. */
gpu_core_buffer *gpu_na_magnitude(gpu_core_buffer *a, int64_t count);
gpu_core_buffer *gpu_na_power_spectrum(gpu_core_buffer *a, int64_t count);

/* The sample frequencies of an n-point DFT with a sample spacing of `d`,
 * like numpy.fft.fftfreq: [0, 1, ..., (n - 1) / 2, -(n / 2), ..., -1] /
 * (d * n), computed in double precision, as a float32 array. */
gpu_core_buffer *gpu_na_fftfreq(int64_t n, double d);

/* The sample frequencies for a real-input DFT, like numpy.fft.rfftfreq:
 * [0, 1, ..., n / 2] / (d * n) of length n / 2 + 1, computed in double
 * precision, as a float32 array. */
gpu_core_buffer *gpu_na_rfftfreq(int64_t n, double d);

/* Window functions matching numpy.hanning, numpy.hamming and numpy.blackman,
 * computed in double precision, as a float32 array of length `m`. `m == 0`
 * gives an empty array, `m == 1` gives [1.0], and `m < 0` is
 * GPU_CORE_ARGUMENT. */
enum {
  GPU_NA_WINDOW_HANNING = 0,
  GPU_NA_WINDOW_HAMMING,
  GPU_NA_WINDOW_BLACKMAN
};
gpu_core_buffer *gpu_na_window(long kind, int64_t m);

/* ---- .npy files ----
 *
 * Plain-C wrappers around src/core/npy.h for both mruby and Spinel bindings.
 * No npy_reader handle crosses the FFI boundary. */
enum {
  GPU_NA_NPY_FLOAT32 = 0,
  GPU_NA_NPY_UINT8,
  GPU_NA_NPY_UINT16,
  GPU_NA_NPY_INT32,
  GPU_NA_NPY_COMPLEX64
};

enum {
  GPU_NA_NPY_OK = 0,
  GPU_NA_NPY_ERROR = 1,          /* raise GPU::NpyError with gpu_na_npy_error_message() */
  GPU_NA_NPY_CORE_ERROR = 2,     /* raise via gpu_core_last_error_*() */
  GPU_NA_NPY_DTYPE_MISMATCH = 3  /* load_npy: file dtype != expected_dtype */
};

/* Last .npy operation's status, message (NUL-terminated), and file dtype
 * (set on success and on GPU_NA_NPY_DTYPE_MISMATCH). */
long        gpu_na_npy_error_status(void);
const char *gpu_na_npy_error_message(void);
long        gpu_na_npy_file_dtype(void);

/* NumPy dtype name ("float32", ...) and descr ("<f4", ...) for a
 * GPU_NA_NPY_* value, or "" if out of range. */
const char *gpu_na_npy_dtype_name(long dtype);
const char *gpu_na_npy_dtype_descr(long dtype);

/* Write `buf` to `path` as a version 1.0 .npy file.
 * Returns 0 on success, -1 on failure (check gpu_na_npy_error_status()). */
long gpu_na_save_npy(gpu_core_buffer *buf, const char *path);

/* Load a .npy file from `path` into a new buffer. Pass `expected_dtype` as -1
 * to accept any supported dtype (GPU::NArray.load_npy), or a GPU_NA_NPY_*
 * value to reject mismatches with GPU_NA_NPY_DTYPE_MISMATCH before allocating
 * the buffer. Returns NULL on failure (check gpu_na_npy_error_status()). */
gpu_core_buffer *gpu_na_load_npy(const char *path, long expected_dtype);

/* ---- Linear algebra & RNG (gpu_narray_linalg.c) ---- */

/* Tiled float32 matrix multiplication:
 *   [M, K] x [K, N]       -> [M, N]
 *   [B, M, K] x [B, K, N] -> [B, M, N] (including B==1 and 2-D/3-D broadcast).
 * Both operands must be real GPU::SFloat arrays (GPU_CORE_TYPE otherwise).
 * Non-2D/3D shapes, K mismatch, or batch mismatch fail with GPU_CORE_SHAPE. */
gpu_core_buffer *gpu_na_matmul(gpu_core_buffer *a, gpu_core_buffer *b);

/* Reproducible counter-based GPU RNG (Philox-4x32-10), returning a new
 * GPU::SFloat array of the requested shape:
 *   GPU_NA_RAND_UNIFORM (0): uniform [0.0, 1.0)
 *   GPU_NA_RAND_NORM    (1): standard normal N(0, 1) via Box-Muller
 * When `has_seed` is non-zero, `seed` deterministically selects the stream;
 * when 0, an internal host SplitMix64 counter picks a fresh seed per call. */
enum {
  GPU_NA_RAND_UNIFORM = 0,
  GPU_NA_RAND_NORM    = 1
};
gpu_core_buffer *gpu_na_rand(long mode, long ndim, const int64_t *shape,
                             long has_seed, int64_t seed);

/* ---- Parallel primitives (gpu_narray_primitives.c) ---- */

/* Inclusive prefix sum / product along `axis` (when has_axis != 0) or over
 * the flattened 1-D array (when has_axis == 0). Returns SFloat for SFloat
 * input and Int32 for integer inputs (wrapping at 32 bits). */
gpu_core_buffer *gpu_na_cumsum(gpu_core_buffer *a, long has_axis, int64_t axis);
gpu_core_buffer *gpu_na_cumprod(gpu_core_buffer *a, long has_axis, int64_t axis);

/* Stable ascending sort / argsort along `axis` (or flattened 1-D when
 * has_axis == 0). Ties preserve original index order; NaN sorts to the end.
 * sort preserves the input dtype; argsort returns Int32 indices. */
gpu_core_buffer *gpu_na_sort(gpu_core_buffer *a, long has_axis, int64_t axis);
gpu_core_buffer *gpu_na_argsort(gpu_core_buffer *a, long has_axis, int64_t axis);

/* Median along `axis` (or over all elements when has_axis == 0). Always
 * returns float32 (SFloat array from _axis, double scalar from _all).
 * Propagates NaN; empty returns NaN. */
gpu_core_buffer *gpu_na_median_axis(gpu_core_buffer *a, long has_axis, int64_t axis,
                                    long keepdims);
long             gpu_na_median_all(gpu_core_buffer *a, double *fout);

/* GPU histogram into `bins` equal-width bins over `[lo, hi]` (or autodetected
 * `[min, max]` when has_range == 0). Returns edges (SFloat [bins + 1]) and
 * counts (Int32 [bins]) via two single-buffer calls for clean FFI. */
gpu_core_buffer *gpu_na_histogram_edges(gpu_core_buffer *a, int64_t bins,
                                        long has_range, double lo, double hi);
gpu_core_buffer *gpu_na_histogram_counts(gpu_core_buffer *a, gpu_core_buffer *edges);

#ifdef __cplusplus
}
#endif

#endif
