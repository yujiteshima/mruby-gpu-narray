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
#include "npy.h"

/* The core's limit is the runtime's. */
typedef char npy_max_dims_is_the_runtimes[NPY_MAX_DIMS == GPU_RT_MAX_DIMS ? 1 : -1];

/* For each dtype of the .npy core: the class, and the dtype of its buffer. */
static const struct {
  const char *class_name;
  long        dtype;
} npy_classes[NPY_DTYPE_COUNT] = {
  [NPY_FLOAT32]   = { "SFloat",   GPU_CORE_DTYPE_FLOAT32 },
  [NPY_UINT8]     = { "UInt8",    GPU_CORE_DTYPE_UINT8   },
  [NPY_UINT16]    = { "UInt16",   GPU_CORE_DTYPE_UINT16  },
  [NPY_INT32]     = { "Int32",    GPU_CORE_DTYPE_INT32   },
  [NPY_COMPLEX64] = { "SComplex", GPU_CORE_DTYPE_FLOAT32 },
};

static struct RClass *gpu_class(mrb_state *mrb, const char *name) {
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), name);
}

/* Every error of the core is a GPU::NpyError: the file cannot be read or
 * written, it is not a .npy file, or it holds what this gem cannot. */
static void raise_npy_error(mrb_state *mrb, const npy_error *error) {
  mrb_raise(mrb, gpu_class(mrb, "NpyError"), error->message);
}

/* The file that load_npy has open, as an object that the GC frees: whatever
 * raises between npy_open() and npy_close() (no memory for the array, a lost
 * device, a failed batch), the file is closed when the object is collected. */
static void npy_reader_free(mrb_state *mrb, void *reader) {
  (void)mrb;
  npy_close((npy_reader *)reader);
}

static const struct mrb_data_type npy_reader_type = { "GPU::NArray .npy reader", npy_reader_free };

/* a.save_npy(path) -> a
 *
 * Write the array to `path` as a version 1.0 .npy file, byte for byte what
 * numpy.save writes for the same array. The name is used as given: no
 * ".npy" is added. Waits for the batch, since it reads the array. */
static mrb_value narray_save_npy(mrb_state *mrb, mrb_value self) {
  const char *path;
  mrb_get_args(mrb, "z", &path);
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  uint32_t shape[GPU_RT_MAX_DIMS], ndim = gpu_rt_buffer_ndim(mrb, buf);
  gpu_rt_buffer_shape(mrb, buf, shape);

  npy_header header = { 0 };
  if (mrb_obj_is_kind_of(mrb, self, gpu_class(mrb, "SComplex"))) {
    if (ndim < 2 || shape[ndim - 1] != 2) {
      mrb_raise(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                "a GPU::SComplex buffer has a last dimension of 2");
    }
    header.dtype = NPY_COMPLEX64;
    ndim--;
  } else {
    switch (gpu_rt_buffer_dtype(mrb, buf)) {
      case GPU_RT_DTYPE_UINT8:  header.dtype = NPY_UINT8;   break;
      case GPU_RT_DTYPE_UINT16: header.dtype = NPY_UINT16;  break;
      case GPU_RT_DTYPE_INT32:  header.dtype = NPY_INT32;   break;
      default:                  header.dtype = NPY_FLOAT32; break;
    }
  }
  header.ndim = ndim;
  for (uint32_t d = 0; d < ndim; d++) header.shape[d] = shape[d];

  /* The core raises nothing, so the mapping is always given back. An array
   * without elements has nothing to map. */
  npy_error error;
  const void *data = gpu_rt_buffer_size(mrb, buf) > 0 ? gpu_rt_buffer_map(mrb, buf) : NULL;
  npy_status st = npy_save(path, &header, data, &error);
  if (data) gpu_rt_buffer_unmap(mrb, buf);
  if (st != NPY_OK) raise_npy_error(mrb, &error);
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

  /* Made first, so that nothing can raise between opening the file and
   * handing it to the GC. It stays alive in the arena until this returns. */
  struct RData *guard = mrb_data_object_alloc(mrb, mrb->object_class, NULL, &npy_reader_type);
  npy_reader *reader;
  npy_header header;
  npy_error error;
  if (npy_open(path, &reader, &header, &error) != NPY_OK) raise_npy_error(mrb, &error);
  guard->data = reader;

  struct RClass *file_class = gpu_class(mrb, npy_classes[header.dtype].class_name);
  struct RClass *klass = mrb_class_ptr(self);
  if (klass == gpu_class(mrb, "NArray")) {
    klass = file_class;
  } else {
    struct RClass *c = klass;
    while (c && c != file_class) c = c->super;
    if (!c) {
      /* `cast` converts between the real dtypes only. */
      struct RClass *scomplex = gpu_class(mrb, "SComplex");
      if (klass == scomplex || file_class == scomplex) {
        mrb_raisef(mrb, E_TYPE_ERROR,
          "%C.load_npy: %s holds %s ('%s'), which is a %C. Use GPU::NArray.load_npy",
          klass, path, npy_dtype_name(header.dtype), npy_dtype_descr(header.dtype), file_class);
      }
      mrb_raisef(mrb, E_TYPE_ERROR,
        "%C.load_npy: %s holds %s ('%s'), which is a %C. "
        "Use GPU::NArray.load_npy, and %C.cast to convert",
        klass, path, npy_dtype_name(header.dtype), npy_dtype_descr(header.dtype),
        file_class, klass);
    }
  }

  /* A complex64 array of shape S is a complex array of shape S: the core
   * adds the part dimension (re, im) and the tag. */
  int64_t shape[NPY_MAX_DIMS];
  for (uint32_t d = 0; d < header.ndim; d++) shape[d] = header.shape[d];
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer *buf = header.dtype == NPY_COMPLEX64
    ? gpu_na_create_complex((long)header.ndim, shape)
    : gpu_na_create(npy_classes[header.dtype].dtype, (long)header.ndim, shape);
  if (!buf) gpu_mrb_raise_last(mrb);
  mrb_value result = gpu_rt_buffer_wrap(mrb, klass, buf);   /* the GC owns it from here */
  npy_status st = NPY_OK;
  if (npy_data_size(&header) > 0) {
    void *data = gpu_rt_buffer_map(mrb, buf);
    st = npy_read(reader, data, &error);   /* the core raises nothing */
    gpu_rt_buffer_unmap(mrb, buf);
  }
  guard->data = NULL;
  npy_close(reader);
  if (st != NPY_OK) raise_npy_error(mrb, &error);
  return result;
}

void narray_npy_init(mrb_state *mrb, struct RClass *gpu, struct RClass *narray) {
  mrb_define_class_under(mrb, gpu, "NpyError", E_STANDARD_ERROR);
  mrb_define_class_method(mrb, narray, "load_npy", narray_s_load_npy, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, narray, "save_npy", narray_save_npy, MRB_ARGS_REQ(1));
}
