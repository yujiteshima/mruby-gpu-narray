/* gpu_narray_npy.c -- GPU::NArray#save_npy and GPU::NArray.load_npy: the
 * binding for mruby of the .npy core (src/core/npy.h, npy.c).
 *
 * The core reads and writes the format, with plain C types, and narray's
 * core makes the array a file is read into. What is here is what needs
 * mruby: the arguments, the classes, the array's buffer, and raising the
 * core's errors.
 *
 * How the dtypes map:
 *
 *   GPU::SFloat   <-> float32   '<f4'
 *   GPU::UInt8    <-> uint8     '|u1'
 *   GPU::UInt16   <-> uint16    '<u2'
 *   GPU::Int32    <-> int32     '<i4'
 *   GPU::SComplex <-> complex64 '<c8'
 *
 * A GPU::SComplex of shape S is a float32 buffer of shape S + [2], each
 * element as (re, im). NumPy's complex64 is the same eight bytes: two
 * float32, the real part first. So the buffer is written
 * as it is, under the header of a complex64 array of shape S, and
 * numpy.load gives a complex array, not a float array with one dimension
 * more. Reading goes the other way: complex64 of shape S becomes a
 * GPU::SComplex of shape S. A GPU::SFloat whose last dimension happens to
 * be 2 stays float32 in both directions, because the class says which it is.
 */
#include "narray_internal.h"

/* For each GPU_NA_NPY_* dtype: the Ruby class. */
static const char *const npy_class_names[5] = {
  [GPU_NA_NPY_FLOAT32]   = "SFloat",
  [GPU_NA_NPY_UINT8]     = "UInt8",
  [GPU_NA_NPY_UINT16]    = "UInt16",
  [GPU_NA_NPY_INT32]     = "Int32",
  [GPU_NA_NPY_COMPLEX64] = "SComplex",
};

static struct RClass *gpu_class(mrb_state *mrb, const char *name) {
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), name);
}

/* Every error of the .npy core is a GPU::NpyError; runtime/shape errors from
 * the core go through gpu_mrb_raise_last(). */
static void raise_npy_last(mrb_state *mrb) {
  if (gpu_na_npy_error_status() == GPU_NA_NPY_CORE_ERROR) {
    gpu_mrb_raise_last(mrb);
  }
  mrb_raise(mrb, gpu_class(mrb, "NpyError"), gpu_na_npy_error_message());
}

/* a.save_npy(path) -> a
 *
 * Write the array to `path` as a version 1.0 .npy file, byte for byte what
 * numpy.save writes for the same array. The name is used as given: no
 * ".npy" is added. Waits for the batch, since it reads the array. */
static mrb_value narray_save_npy(mrb_state *mrb, mrb_value self) {
  const char *path;
  mrb_get_args(mrb, "z", &path);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  if (gpu_na_save_npy(buf, path) != 0) raise_npy_last(mrb);
  return self;
}

/* GPU::NArray.load_npy(path) -> a new array of the class of the file's dtype
 * GPU::SFloat.load_npy(path) -> the same, and TypeError unless the file
 *                               holds float32; likewise for the other
 *                               classes
 *
 * Nothing is converted: the class to convert to is one `cast` away. */
static mrb_value narray_s_load_npy(mrb_state *mrb, mrb_value self) {
  const char *path;
  mrb_get_args(mrb, "z", &path);
  struct RClass *klass = mrb_class_ptr(self);
  struct RClass *narray = gpu_class(mrb, "NArray");
  long expected = -1;
  if (klass != narray) {
    expected = 5;
    for (long d = 0; d < 5; d++) {
      struct RClass *dc = gpu_class(mrb, npy_class_names[d]);
      struct RClass *c = klass;
      while (c && c != dc) c = c->super;
      if (c) { expected = d; break; }
    }
  }
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer *buf = gpu_na_load_npy(path, expected);
  if (!buf) {
    if (gpu_na_npy_error_status() == GPU_NA_NPY_DTYPE_MISMATCH) {
      long fd = gpu_na_npy_file_dtype();
      struct RClass *file_class = gpu_class(mrb, npy_class_names[fd]);
      struct RClass *scomplex = gpu_class(mrb, "SComplex");
      if (klass == scomplex || file_class == scomplex) {
        mrb_raisef(mrb, E_TYPE_ERROR,
          "%C.load_npy: %s holds %s ('%s'), which is a %C. Use GPU::NArray.load_npy",
          klass, path, gpu_na_npy_dtype_name(fd), gpu_na_npy_dtype_descr(fd), file_class);
      }
      mrb_raisef(mrb, E_TYPE_ERROR,
        "%C.load_npy: %s holds %s ('%s'), which is a %C. "
        "Use GPU::NArray.load_npy, and %C.cast to convert",
        klass, path, gpu_na_npy_dtype_name(fd), gpu_na_npy_dtype_descr(fd),
        file_class, klass);
    }
    raise_npy_last(mrb);
  }
  if (klass == narray) klass = gpu_class(mrb, npy_class_names[gpu_na_npy_file_dtype()]);
  return gpu_rt_buffer_wrap(mrb, klass, buf);
}

void narray_npy_init(mrb_state *mrb, struct RClass *gpu, struct RClass *narray) {
  mrb_define_class_under(mrb, gpu, "NpyError", E_STANDARD_ERROR);
  mrb_define_class_method(mrb, narray, "load_npy", narray_s_load_npy, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "save_npy", narray_save_npy, MRB_ARGS_REQ(1));
}
