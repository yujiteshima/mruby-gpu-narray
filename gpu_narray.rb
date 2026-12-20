# gpu_narray.rb -- the binding for Spinel of mruby-gpu-narray (mruby-gpu-runtime's
# docs/spinel.md, section 8).
#
# This file is to Spinel what src/gpu_narray.c is to mruby. It declares the
# core's functions (src/core/gpu_narray_core.h) with ffi_func, defines
# GPU::NArray and its classes over them with the methods, the checks and the
# messages of the binding for mruby, and then loads the shared Ruby
# (mrblib/gpu_narray.rb), the same file that mruby compiles. spin compiles the
# core (spin.toml), and never the binding for mruby.
#
#   require "gpu_narray"
#
# What the Spinel form has, and what it does not have yet, is in README.md,
# "The Spinel form". The programs in test/spinel/ run this file, and mruby
# runs most of them too.
#
# The rules that the bindings for Spinel follow (mruby-gpu-runtime's
# docs/spinel.md, sections 5 and 8):
#
# - A handle is a :ptr. It lives in an instance variable or a local, never in
#   an Array or a Hash of mixed values.
# - An array whose handle is passed to a core function is held in a local, in
#   self or in an argument until the call returns: the runtime's core may run
#   the collect hook inside the call, and a finalizer must not free a buffer
#   that the call is using.
# - A class defines initialize, never self.new.
# - An ffi_func is called through its module, spelled out:
#   GPU::NANative.gpu_na_cast, GPU::Native.gpu_core_buffer_map. Spinel does not
#   follow a constant that names a module to the module's functions.
require "gpu_runtime"

module GPU
  # The core's functions and constants (src/core/gpu_narray_core.h). The C
  # types are those of the header; a handle is a gpu_core_buffer *.
  module NANative
    # The version of gpu_narray_core.h that this file was written against.
    ffi_const :GPU_NA_API_VERSION, 10   # (0 << 16) | 10
    ffi_func :gpu_na_api_version, [], :long
    ffi_func :gpu_na_check_core,  [], :long
    ffi_func :gpu_na_init,        [], :long
    ffi_func :gpu_na_shutdown,    [], :void

    # Arrays
    ffi_const :GPU_NA_TAG_COMPLEX, 1
    ffi_func :gpu_na_is_complex,     [:ptr], :long
    ffi_func :gpu_na_check_ndim,     [:int64], :long
    ffi_func :gpu_na_check_extent,   [:int64], :long
    ffi_func :gpu_na_count,          [:ptr], :int64
    ffi_func :gpu_na_create,         [:long, :long, :int_array], :ptr
    ffi_func :gpu_na_create_complex, [:long, :int_array], :ptr
    ffi_func :gpu_na_frombuffer,     [:long, :long, :str, :size_t, :int64, :int64], :ptr

    # Elements on the host, through a mapping (GPU::Native.gpu_core_buffer_map)
    ffi_func :gpu_na_store_int,   [:ptr, :long, :int64, :int64], :void
    ffi_func :gpu_na_store_float, [:ptr, :long, :int64, :double], :void
    ffi_func :gpu_na_load_int,    [:ptr, :long, :int64], :int64
    ffi_func :gpu_na_load_float,  [:ptr, :long, :int64], :double
    ffi_func :gpu_na_fill_int,    [:ptr, :int64], :long
    ffi_func :gpu_na_fill_float,  [:ptr, :double], :long
    ffi_func :gpu_na_seq_int,     [:ptr, :int64, :int64], :long
    ffi_func :gpu_na_seq_float,   [:ptr, :double, :double], :long

    # Arithmetic
    ffi_const :GPU_NA_ADD, 0
    ffi_const :GPU_NA_SUB, 1
    ffi_const :GPU_NA_MUL, 2
    ffi_const :GPU_NA_DIV, 3
    ffi_func :gpu_na_binop,        [:long, :ptr, :ptr], :ptr
    ffi_func :gpu_na_binop_int,    [:long, :ptr, :int64], :ptr
    ffi_func :gpu_na_binop_float,  [:long, :ptr, :double], :ptr
    ffi_func :gpu_na_rbinop_int,   [:long, :int64, :ptr], :ptr
    ffi_func :gpu_na_rbinop_float, [:long, :double, :ptr], :ptr
    ffi_func :gpu_na_neg,          [:ptr], :ptr

    # Element-wise math
    ffi_const :GPU_NA_MATH_SIN,  0
    ffi_const :GPU_NA_MATH_COS,  1
    ffi_const :GPU_NA_MATH_SQRT, 2
    ffi_const :GPU_NA_MATH_EXP,  3
    ffi_const :GPU_NA_MATH_LOG,  4
    ffi_func :gpu_na_math, [:long, :ptr], :ptr

    # Comparisons
    ffi_const :GPU_NA_CMP_EQ, 0
    ffi_const :GPU_NA_CMP_NE, 1
    ffi_const :GPU_NA_CMP_LT, 2
    ffi_const :GPU_NA_CMP_LE, 3
    ffi_const :GPU_NA_CMP_GT, 4
    ffi_const :GPU_NA_CMP_GE, 5
    ffi_func :gpu_na_cmp,       [:long, :ptr, :ptr], :ptr
    ffi_func :gpu_na_cmp_int,   [:long, :ptr, :int64], :ptr
    ffi_func :gpu_na_cmp_float, [:long, :ptr, :double], :ptr

    # Selection (GPU.where)
    ffi_func :gpu_na_where_bb, [:ptr, :ptr, :ptr], :ptr
    ffi_func :gpu_na_where_bs, [:ptr, :ptr, :long, :int64, :double], :ptr
    ffi_func :gpu_na_where_sb, [:ptr, :long, :int64, :double, :ptr], :ptr
    ffi_func :gpu_na_where_ss, [:ptr, :long, :int64, :double, :long, :int64, :double], :ptr

    # Copies
    ffi_func :gpu_na_cast,    [:ptr, :long], :ptr
    ffi_func :gpu_na_reshape, [:ptr, :long, :int_array], :ptr

    # Slicing
    ffi_const :GPU_NA_INDEX_INT,      0
    ffi_const :GPU_NA_INDEX_ALL,      1
    ffi_const :GPU_NA_INDEX_RANGE,    2
    ffi_const :GPU_NA_RANGE_EXCL,     0x10
    ffi_const :GPU_NA_RANGE_NO_BEGIN, 0x20
    ffi_const :GPU_NA_RANGE_NO_END,   0x40
    ffi_func :gpu_na_check_index_count, [:ptr, :long], :long
    ffi_func :gpu_na_check_index,       [:ptr, :long, :int64, :int64, :int64], :long
    ffi_func :gpu_na_element_index,     [:ptr, :long, :int_array], :int64
    ffi_func :gpu_na_slice,             [:ptr, :long, :int_array, :int_array, :int_array], :ptr
    ffi_func :gpu_na_slice_assign_int,    [:ptr, :long, :int_array, :int_array, :int_array, :int64], :long
    ffi_func :gpu_na_slice_assign_float,  [:ptr, :long, :int_array, :int_array, :int_array, :double], :long
    ffi_func :gpu_na_slice_assign_buffer, [:ptr, :long, :int_array, :int_array, :int_array, :ptr], :long

    # Sums and reductions: scalar results are written to IO::Buffer pointers of 8 bytes.
    ffi_func :gpu_na_sum_float, [:ptr, :ptr], :long
    ffi_func :gpu_na_sum_int,   [:ptr, :ptr], :long
    ffi_const :GPU_NA_REDUCE_SUM,    0
    ffi_const :GPU_NA_REDUCE_MEAN,   1
    ffi_const :GPU_NA_REDUCE_MAX,    2
    ffi_const :GPU_NA_REDUCE_MIN,    3
    ffi_const :GPU_NA_REDUCE_ARGMAX, 4
    ffi_const :GPU_NA_REDUCE_ARGMIN, 5
    ffi_const :GPU_NA_REDUCE_PROD,   6
    ffi_const :GPU_NA_REDUCE_PTP,    7
    ffi_const :GPU_NA_REDUCE_VAR,    8
    ffi_const :GPU_NA_REDUCE_STD,    9
    ffi_const :GPU_NA_UNRAVEL_MAX_DIMS, 64
    ffi_func :gpu_na_reduce,        [:ptr, :long, :long], :ptr
    ffi_func :gpu_na_reduce_axes,   [:ptr, :long, :long, :int_array, :long, :double], :ptr
    ffi_func :gpu_na_reduce_all,    [:ptr, :long, :ptr, :ptr], :long
    ffi_func :gpu_na_reduce_all_ex, [:ptr, :long, :double, :ptr, :ptr], :long
    ffi_func :gpu_na_unravel_index, [:int64, :long, :int_array, :ptr], :long

    # Spectra
    ffi_const :GPU_NA_WINDOW_HANNING,  0
    ffi_const :GPU_NA_WINDOW_HAMMING,  1
    ffi_const :GPU_NA_WINDOW_BLACKMAN, 2
    ffi_func :gpu_na_rfft,           [:ptr], :ptr
    ffi_func :gpu_na_rfft_axis,      [:ptr, :long], :ptr
    ffi_func :gpu_na_fft_axis,       [:ptr, :long], :ptr
    ffi_func :gpu_na_ifft_axis,      [:ptr, :long], :ptr
    ffi_func :gpu_na_irfft,          [:ptr, :long, :int64], :ptr
    ffi_func :gpu_na_fftshift,       [:ptr, :long, :int_array], :ptr
    ffi_func :gpu_na_ifftshift,      [:ptr, :long, :int_array], :ptr
    ffi_func :gpu_na_fft2,           [:ptr], :ptr
    ffi_func :gpu_na_ifft2,          [:ptr], :ptr
    ffi_func :gpu_na_real,           [:ptr], :ptr
    ffi_func :gpu_na_imag,           [:ptr], :ptr
    ffi_func :gpu_na_conj,           [:ptr], :ptr
    ffi_func :gpu_na_abs,            [:ptr], :ptr
    ffi_func :gpu_na_angle,          [:ptr], :ptr
    ffi_func :gpu_na_magnitude,      [:ptr, :int64], :ptr
    ffi_func :gpu_na_power_spectrum, [:ptr, :int64], :ptr
    ffi_func :gpu_na_fftfreq,        [:int64, :double], :ptr
    ffi_func :gpu_na_rfftfreq,       [:int64, :double], :ptr
    ffi_func :gpu_na_window,         [:long, :int64], :ptr

    # Linear algebra and RNG
    ffi_const :GPU_NA_RAND_UNIFORM, 0
    ffi_const :GPU_NA_RAND_NORM,    1
    ffi_func :gpu_na_matmul, [:ptr, :ptr], :ptr
    ffi_func :gpu_na_rand,   [:long, :long, :int_array, :long, :int64], :ptr

    # Parallel primitives (scan, sort, argsort, median, histogram)
    ffi_func :gpu_na_cumsum,           [:ptr, :long, :int64], :ptr
    ffi_func :gpu_na_cumprod,          [:ptr, :long, :int64], :ptr
    ffi_func :gpu_na_sort,             [:ptr, :long, :int64], :ptr
    ffi_func :gpu_na_argsort,          [:ptr, :long, :int64], :ptr
    ffi_func :gpu_na_median_axis,      [:ptr, :long, :int64, :long], :ptr
    ffi_func :gpu_na_median_all,       [:ptr, :ptr], :long
    ffi_func :gpu_na_histogram_edges,  [:ptr, :int64, :long, :double, :double], :ptr
    ffi_func :gpu_na_histogram_counts, [:ptr, :ptr], :ptr

    # .npy files
    ffi_const :GPU_NA_NPY_FLOAT32,        0
    ffi_const :GPU_NA_NPY_UINT8,          1
    ffi_const :GPU_NA_NPY_UINT16,         2
    ffi_const :GPU_NA_NPY_INT32,          3
    ffi_const :GPU_NA_NPY_COMPLEX64,      4
    ffi_const :GPU_NA_NPY_OK,             0
    ffi_const :GPU_NA_NPY_ERROR,          1
    ffi_const :GPU_NA_NPY_CORE_ERROR,     2
    ffi_const :GPU_NA_NPY_DTYPE_MISMATCH, 3
    ffi_func :gpu_na_npy_error_status,  [], :long
    ffi_func :gpu_na_npy_error_message, [], :str
    ffi_func :gpu_na_npy_file_dtype,    [], :long
    ffi_func :gpu_na_npy_dtype_name,    [:long], :str
    ffi_func :gpu_na_npy_dtype_descr,   [:long], :str
    ffi_func :gpu_na_save_npy,          [:ptr, :str], :long
    ffi_func :gpu_na_load_npy,          [:str, :long], :ptr
  end

  # Raised for .npy file errors (I/O, damaged/truncated format, unsupported
  # dtype/order/shape). Matches mrb_define_class_under(mrb, gpu, "NpyError",
  # E_STANDARD_ERROR) in src/gpu_narray_npy.c.
  class NpyError < StandardError
  end

  # The core checks that the runtime's core is the version of its copy of
  # gpu_core.h (src/core/), as mrb_mruby_gpu_narray_gem_init does in mruby.
  GPU.raise_last if GPU::NANative.gpu_na_check_core != 0

  # A Numo-like N-dimensional array on the GPU (src/gpu_narray.c has the same
  # methods for mruby). An array is a buffer of the runtime, held by its
  # handle; its dtype, its shape and whether it is complex are the buffer's.
  class NArray
    # The dtype of the arrays that a class makes: GPU::SFloat and the other
    # dtype classes, and what descends from them, define their own.
    def self.dtype_code
      raise TypeError, "#{self} has no dtype: use GPU::SFloat, GPU::UInt8, GPU::UInt16 or GPU::Int32"
    end

    # GPU::SFloat.new(480, 640) or .new([480, 640]): an array of that shape,
    # whose elements are not set (like Numo::SFloat.new).
    def initialize(*shape)
      dtype = self.class.dtype_code
      extents = NArray.shape_from_args(shape, false)
      handle = GPU::NANative.gpu_na_create(dtype, extents.size, extents)
      GPU.raise_last if handle == nil
      adopt(handle)
    end

    # The array that the core made, as an object of `klass`, or the core's
    # failure raised. The bindings for Spinel of the other gems wrap the
    # arrays that their cores make with it too: GPU::NArray.wrap(GPU::UInt8, handle).
    def self.wrap(klass, handle)
      GPU.raise_last if handle == nil
      a = klass.allocate
      a.adopt(handle)
      a
    end

    # Takes the buffer: it is released when the array is collected. An array
    # takes one buffer, when it is made: with a second finalizer, a buffer
    # would be released twice.
    def adopt(handle)
      raise TypeError, "#{self.class} already has a buffer" unless @handle.nil?
      @handle = handle
      ObjectSpace.define_finalizer(self, NArray.releaser(handle))
    end

    # The finalizer is made in a class method, so that it holds the handle and
    # not the array.
    def self.releaser(handle)
      proc { GPU::Native.gpu_core_buffer_release(handle) }
    end

    # dup and clone copy @handle, but not the finalizer: the copy would use
    # the buffer that its original releases. So a copy has no buffer, as an
    # object of allocate has none, and both raise at their first use, as in
    # mruby.
    def initialize_copy(other)
      @handle = nil
    end
    private :initialize_copy

    # The buffer, for the cores of the other gems.
    def handle
      checked_handle
    end

    # The handle, which every method reads through here. An array without a
    # buffer raises the TypeError of the binding for mruby (gpu_rt_buffer_get
    # in the runtime's C API).
    def checked_handle
      raise TypeError, "expected a GPU buffer (GPU::NArray), got #{self.class}" if @handle.nil?
      @handle
    end
    private :checked_handle

    # Whether obj is an array with a buffer, as gpu_rt_buffer_check asks in
    # the binding for mruby. A copy is not, so `a + a.dup` and cast(a.dup)
    # raise their own TypeError, as in mruby.
    def self.buffer?(obj)
      obj.is_a?(NArray) && !obj.instance_variable_get(:@handle).nil?
    end

    # GPU::SFloat.cast([[1, 2], [3, 4]]): an array copied from a nested Array
    # of Integers and Floats. GPU::SFloat.cast(narray): a new array of this
    # dtype with the elements of another array, converted on the GPU.
    def self.cast(obj)
      if obj.is_a?(Array)
        NArray.cast_from_array(self, obj)
      elsif NArray.buffer?(obj)
        dtype = dtype_code
        NArray.wrap(self, GPU::NANative.gpu_na_cast(obj.handle, dtype))
      else
        raise TypeError, "cast expects an Array or a GPU::NArray, got #{obj.class}"
      end
    end

    # GPU::SFloat.frombuffer(bytes, count: -1, offset: 0): a 1-D array copied
    # from a binary String in host byte order (8 bytes per complex element for
    # GPU::SComplex).
    def self.frombuffer(bytes, count: -1, offset: 0)
      NArray.from_buffer(self, bytes, count, offset)
    end

    # #size, #length: the number of elements, over every dimension.
    def size
      NArray.buffer_count(checked_handle)
    end

    def length
      NArray.buffer_count(checked_handle)
    end

    # #ndim: the number of dimensions.
    def ndim
      GPU::Native.gpu_core_buffer_ndim(checked_handle)
    end

    # #shape: the extents, outermost first.
    def shape
      NArray.buffer_shape(checked_handle)
    end

    # #to_a: every element (a copy on the host), nested once per dimension,
    # like Numo. Integer arrays give Integers.
    def to_a
      h = checked_handle
      dims = NArray.buffer_shape(h)
      if NArray.buffer_count(h) == 0
        return NArray.empty_level(dims, 0)
      end
      dtype = GPU::Native.gpu_core_buffer_dtype(h)
      mapped = GPU::Native.gpu_core_buffer_map(h)
      GPU.raise_last if mapped == nil
      out = NArray.read_level(mapped, dtype, dims, 0, 0)
      GPU::Native.gpu_core_buffer_unmap(h)
      out
    end

    # #head(k): the first k elements in row-major order, flat. k is read as
    # mruby reads it, before the buffer.
    def head(k)
      n = NArray.integer_arg(k)
      h = checked_handle
      count = NArray.buffer_count(h)
      n = 0 if n < 0
      n = count if n > count
      out = []
      return out if n == 0
      dtype = GPU::Native.gpu_core_buffer_dtype(h)
      mapped = GPU::Native.gpu_core_buffer_map(h)
      GPU.raise_last if mapped == nil
      i = 0
      while i < n
        out << NArray.load(mapped, dtype, i)
        i += 1
      end
      GPU::Native.gpu_core_buffer_unmap(h)
      out
    end

    # #seq(start = 0, step = 1): self, filled in row-major order with start,
    # start + step, ... On an integer array with Integer arguments the values
    # are integers and wrap around.
    def seq(start = 0, step = 1)
      NArray.check_number(start)
      NArray.check_number(step)
      h = checked_handle
      return self if NArray.buffer_count(h) == 0
      dtype = GPU::Native.gpu_core_buffer_dtype(h)
      status = 0
      if dtype != GPU::Native::GPU_CORE_DTYPE_FLOAT32 && start.is_a?(Integer) && step.is_a?(Integer)
        status = GPU::NANative.gpu_na_seq_int(h, NArray.element_value(dtype, start),
                                              NArray.element_value(dtype, step))
      else
        status = GPU::NANative.gpu_na_seq_float(h, start.to_f, step.to_f)
      end
      GPU.raise_last if status != 0
      self
    end

    # #fill(value): self, every element set to value.
    def fill(value)
      NArray.check_number(value)
      h = checked_handle
      return self if NArray.buffer_count(h) == 0
      v = NArray.element_value(GPU::Native.gpu_core_buffer_dtype(h), value)
      status = 0
      if v.is_a?(Integer)
        status = GPU::NANative.gpu_na_fill_int(h, v)
      else
        status = GPU::NANative.gpu_na_fill_float(h, v.to_f)
      end
      GPU.raise_last if status != 0
      self
    end

    # Element-wise, on the GPU. Between two arrays NumPy's broadcasting; with
    # an Integer an integer array keeps its dtype, and a Float makes float32.
    def +(other)
      NArray.binop(self, GPU::NANative::GPU_NA_ADD, "+", other)
    end

    def -(other)
      NArray.binop(self, GPU::NANative::GPU_NA_SUB, "-", other)
    end

    def *(other)
      NArray.binop(self, GPU::NANative::GPU_NA_MUL, "*", other)
    end

    def /(other)
      NArray.binop(self, GPU::NANative::GPU_NA_DIV, "/", other)
    end

    def __rsub__(scalar)
      NArray.rbinop(self, GPU::NANative::GPU_NA_SUB, "-", scalar)
    end

    def __rdiv__(scalar)
      NArray.rbinop(self, GPU::NANative::GPU_NA_DIV, "/", scalar)
    end

    # #-@: negation, as a * -1. On the unsigned dtypes it wraps around.
    def -@
      NArray.wrap(self.class, GPU::NANative.gpu_na_neg(checked_handle))
    end

    # Element-wise math on real arrays -> GPU::SFloat.
    def sin
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_math(GPU::NANative::GPU_NA_MATH_SIN, checked_handle))
    end

    def cos
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_math(GPU::NANative::GPU_NA_MATH_COS, checked_handle))
    end

    def sqrt
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_math(GPU::NANative::GPU_NA_MATH_SQRT, checked_handle))
    end

    def exp
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_math(GPU::NANative::GPU_NA_MATH_EXP, checked_handle))
    end

    def log
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_math(GPU::NANative::GPU_NA_MATH_LOG, checked_handle))
    end

    def abs
      h = checked_handle
      klass = GPU::NANative.gpu_na_is_complex(h) != 0 ? GPU::SFloat : self.class
      NArray.wrap(klass, GPU::NANative.gpu_na_abs(h))
    end

    # Element-wise comparisons -> GPU::UInt8 (0 or 1).
    def eq(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_EQ, "eq", other)
    end

    def ne(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_NE, "ne", other)
    end

    def lt(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_LT, "<", other)
    end

    def le(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_LE, "<=", other)
    end

    def gt(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_GT, ">", other)
    end

    def ge(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_GE, ">=", other)
    end

    def <(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_LT, "<", other)
    end

    def <=(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_LE, "<=", other)
    end

    def >(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_GT, ">", other)
    end

    def >=(other)
      NArray.cmp(self, GPU::NANative::GPU_NA_CMP_GE, ">=", other)
    end

    # #reshape(2, 3), #reshape([2, 3]): a new array with the same elements in
    # row-major order. One extent may be nil (Numo) or -1 (NumPy), and is
    # then inferred. The buffer is read before the shape, as in mruby.
    def reshape(*shape)
      h = checked_handle
      extents = NArray.shape_from_args(shape, true)
      NArray.wrap(self.class, GPU::NANative.gpu_na_reshape(h, extents.size, extents))
    end

    # #[] with one index per dimension: an Integer (negative counts from the
    # end, and the dimension is dropped), a Range (negative ends count from
    # the end) or true (the whole dimension). Every index an Integer reads
    # the element on the host. The indices are checked in order, the core
    # checking each after it is read, so that the first wrong one is reported.
    def [](*index)
      h = checked_handle
      count = index.size
      kinds = []
      begins = []
      ends = []
      element = NArray.parse_indices(h, index, count, kinds, begins, ends)
      if element
        at = GPU::NANative.gpu_na_element_index(h, count, begins)
        GPU.raise_last if at < 0
        dtype = GPU::Native.gpu_core_buffer_dtype(h)
        mapped = GPU::Native.gpu_core_buffer_map(h)
        GPU.raise_last if mapped == nil
        value = NArray.load(mapped, dtype, at)
        GPU::Native.gpu_core_buffer_unmap(h)
        return value
      end
      NArray.wrap(self.class, GPU::NANative.gpu_na_slice(h, count, kinds, begins, ends))
    end

    # #[]=: assign a scalar, a broadcast-compatible real GPU::NArray, or a
    # nested Array into an element or slice. Returns the assigned value.
    def []=(*args)
      raise ArgumentError, "wrong number of arguments (given 0, expected 1+)" if args.size < 1
      h = checked_handle
      nidx = args.size - 1
      rhs = args[nidx]
      kinds = []
      begins = []
      ends = []
      element = NArray.parse_indices(h, args, nidx, kinds, begins, ends)
      dtype = GPU::Native.gpu_core_buffer_dtype(h)
      status = 0
      if element
        NArray.check_number(rhs)
        v = NArray.element_value(dtype, rhs)
        if v.is_a?(Integer)
          status = GPU::NANative.gpu_na_slice_assign_int(h, nidx, kinds, begins, ends, v)
        else
          status = GPU::NANative.gpu_na_slice_assign_float(h, nidx, kinds, begins, ends, v.to_f)
        end
      elsif NArray.buffer?(rhs)
        status = GPU::NANative.gpu_na_slice_assign_buffer(h, nidx, kinds, begins, ends, rhs.handle)
      elsif rhs.is_a?(Array)
        if GPU::NANative.gpu_na_is_complex(h) != 0
          raise TypeError, "a GPU::SComplex cannot be assigned to a slice yet"
        end
        tmp = NArray.cast_from_array(self.class, rhs)
        status = GPU::NANative.gpu_na_slice_assign_buffer(h, nidx, kinds, begins, ends, tmp.handle)
      elsif rhs.is_a?(Integer) || rhs.is_a?(Float)
        v = NArray.element_value(dtype, rhs)
        if v.is_a?(Integer)
          status = GPU::NANative.gpu_na_slice_assign_int(h, nidx, kinds, begins, ends, v)
        else
          status = GPU::NANative.gpu_na_slice_assign_float(h, nidx, kinds, begins, ends, v.to_f)
        end
      else
        raise TypeError, "value must be a Numeric, an Array or a GPU::NArray, got #{rhs.class}"
      end
      GPU.raise_last if status != 0
      rhs
    end

    # #sum, #mean, #max, #min, #argmax, #argmin, #prod, #ptp, #var, #std.
    def sum(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_SUM, axis, keepdims, 0.0)
    end

    def mean(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_MEAN, axis, keepdims, 0.0)
    end

    def max(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_MAX, axis, keepdims, 0.0)
    end

    def min(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_MIN, axis, keepdims, 0.0)
    end

    def argmax(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_ARGMAX, axis, keepdims, 0.0)
    end

    def argmin(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_ARGMIN, axis, keepdims, 0.0)
    end

    def prod(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_PROD, axis, keepdims, 0.0)
    end

    def ptp(axis: nil, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_PTP, axis, keepdims, 0.0)
    end

    def var(axis: nil, ddof: 0, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_VAR, axis, keepdims, NArray.ddof_arg(ddof))
    end

    def std(axis: nil, ddof: 0, keepdims: false)
      NArray.reduce(self, checked_handle, GPU::NANative::GPU_NA_REDUCE_STD, axis, keepdims, NArray.ddof_arg(ddof))
    end

    # #fftshift(axes: nil) / #ifftshift(axes: nil): circular shift of the
    # zero-frequency component to the center (or back).
    def fftshift(axes: nil)
      NArray.fftshift(self, checked_handle, axes, false)
    end

    def ifftshift(axes: nil)
      NArray.fftshift(self, checked_handle, axes, true)
    end

    # #matmul(other): tiled float32 matrix multiplication (2-D or batched 3-D).
    def matmul(other)
      h = checked_handle
      if other.is_a?(NArray) && NArray.buffer?(other)
        NArray.wrap(self.class, GPU::NANative.gpu_na_matmul(h, other.handle))
      else
        raise TypeError, "GPU::NArray#matmul expects a GPU::NArray, got #{other.class}"
      end
    end

    # Parallel primitives: #cumsum, #cumprod, #sort, #argsort, #median, #histogram.
    def cumsum(axis: nil)
      NArray.scan_impl(self, checked_handle, 0, axis)
    end

    def cumprod(axis: nil)
      NArray.scan_impl(self, checked_handle, 1, axis)
    end

    def sort(axis: -1)
      NArray.sort_impl(self, checked_handle, 0, axis)
    end

    def argsort(axis: -1)
      NArray.sort_impl(self, checked_handle, 1, axis)
    end

    def median(axis: nil, keepdims: false)
      NArray.median_impl(self, checked_handle, axis, keepdims)
    end

    def histogram(bins: 10, range: nil)
      NArray.histogram_impl(checked_handle, bins, range)
    end

    # #save_npy(path): write this array as a version 1.0 .npy file and return
    # self. The path is used as given (no ".npy" is appended).
    def save_npy(path)
      p = NArray.path_arg(path)
      h = checked_handle
      status = GPU::NANative.gpu_na_save_npy(h, p)
      NArray.raise_npy_error if status != 0
      self
    end

    # GPU::NArray.load_npy(path): read a .npy file into a new array of the
    # file's dtype class; on a subclass, TypeError unless the file matches.
    def self.load_npy(path)
      NArray.load_npy_as(self, path)
    end

    # --- What the methods above share. Class methods, so that an array has
    # --- no public instance methods that the binding for mruby does not give
    # --- it but #handle and #adopt, which the bindings of the other gems use.

    # The buffer's element count and shape. For a complex array these count
    # the part dimension too, as the binding for mruby does: mrblib adjusts
    # GPU::SComplex's own #size, #ndim and #shape.
    def self.dtype_class(dtype)
      if dtype == GPU::Native::GPU_CORE_DTYPE_FLOAT32
        GPU::SFloat
      elsif dtype == GPU::Native::GPU_CORE_DTYPE_UINT8
        GPU::UInt8
      elsif dtype == GPU::Native::GPU_CORE_DTYPE_UINT16
        GPU::UInt16
      elsif dtype == GPU::Native::GPU_CORE_DTYPE_INT32
        GPU::Int32
      else
        raise TypeError, "unknown dtype code #{dtype}"
      end
    end

    def self.parse_indices(h, index, count, kinds, begins, ends)
      GPU.raise_last if GPU::NANative.gpu_na_check_index_count(h, count) != 0
      element = true
      d = 0
      while d < count
        ix = index[d]
        kind = GPU::NANative::GPU_NA_INDEX_INT
        b = 0
        e = 0
        if NArray.big?(ix)
          raise IndexError, "index #{ix} is out of range for dimension #{d} of shape #{NArray.shape_text(NArray.buffer_shape(h))}"
        elsif ix.is_a?(Integer)
          b = ix
        elsif ix == true
          kind = GPU::NANative::GPU_NA_INDEX_ALL
          element = false
        elsif ix.is_a?(Range)
          # A Range has no end past 64 bits here: Spinel refuses to build one,
          # so the RangeError of the binding for mruby for it has no twin.
          rb = ix.begin
          re = ix.end
          if (!rb.nil? && !rb.is_a?(Integer)) || (!re.nil? && !re.is_a?(Integer))
            raise TypeError, "a Range index needs Integer ends, got #{ix}"
          end
          kind = GPU::NANative::GPU_NA_INDEX_RANGE
          kind |= GPU::NANative::GPU_NA_RANGE_EXCL if ix.exclude_end?
          if rb.nil?
            kind |= GPU::NANative::GPU_NA_RANGE_NO_BEGIN
          else
            b = rb
          end
          if re.nil?
            kind |= GPU::NANative::GPU_NA_RANGE_NO_END
          else
            e = re
          end
          element = false
        else
          raise TypeError, "an index must be an Integer, a Range or true, got #{ix.class}"
        end
        GPU.raise_last if GPU::NANative.gpu_na_check_index(h, d, kind, b, e) != 0
        kinds << kind
        begins << b
        ends << e
        d += 1
      end
      element
    end

    def self.path_arg(path)
      raise TypeError, "#{NArray.value_name(path)} cannot be converted to String" unless path.is_a?(String)
      i = 0
      n = path.bytesize
      while i < n
        raise ArgumentError, "string contains null byte" if path.getbyte(i) == 0
        i += 1
      end
      path
    end

    def self.raise_npy_error
      if GPU::NANative.gpu_na_npy_error_status == GPU::NANative::GPU_NA_NPY_CORE_ERROR
        GPU.raise_last
      end
      raise GPU::NpyError, GPU::NANative.gpu_na_npy_error_message
    end

    def self.npy_class(dtype)
      if dtype == GPU::NANative::GPU_NA_NPY_FLOAT32
        GPU::SFloat
      elsif dtype == GPU::NANative::GPU_NA_NPY_UINT8
        GPU::UInt8
      elsif dtype == GPU::NANative::GPU_NA_NPY_UINT16
        GPU::UInt16
      elsif dtype == GPU::NANative::GPU_NA_NPY_INT32
        GPU::Int32
      elsif dtype == GPU::NANative::GPU_NA_NPY_COMPLEX64
        GPU::SComplex
      else
        raise GPU::NpyError, "unknown .npy dtype #{dtype}"
      end
    end

    def self.subclass_of?(klass, base)
      c = klass
      while !c.nil?
        return true if c == base
        c = c.superclass
      end
      false
    end

    def self.load_npy_as(klass, path)
      p = NArray.path_arg(path)
      expected = -1
      unless klass == GPU::NArray
        expected = 5
        if NArray.subclass_of?(klass, GPU::SFloat)
          expected = GPU::NANative::GPU_NA_NPY_FLOAT32
        elsif NArray.subclass_of?(klass, GPU::UInt8)
          expected = GPU::NANative::GPU_NA_NPY_UINT8
        elsif NArray.subclass_of?(klass, GPU::UInt16)
          expected = GPU::NANative::GPU_NA_NPY_UINT16
        elsif NArray.subclass_of?(klass, GPU::Int32)
          expected = GPU::NANative::GPU_NA_NPY_INT32
        elsif NArray.subclass_of?(klass, GPU::SComplex)
          expected = GPU::NANative::GPU_NA_NPY_COMPLEX64
        end
      end
      handle = GPU::NANative.gpu_na_load_npy(p, expected)
      if handle == nil
        if GPU::NANative.gpu_na_npy_error_status == GPU::NANative::GPU_NA_NPY_DTYPE_MISMATCH
          fd = GPU::NANative.gpu_na_npy_file_dtype
          file_class = NArray.npy_class(fd)
          name = GPU::NANative.gpu_na_npy_dtype_name(fd)
          descr = GPU::NANative.gpu_na_npy_dtype_descr(fd)
          if klass == GPU::SComplex || file_class == GPU::SComplex
            raise TypeError,
                  "#{klass}.load_npy: #{p} holds #{name} ('#{descr}'), which is a #{file_class}. " \
                  "Use GPU::NArray.load_npy"
          end
          raise TypeError,
                "#{klass}.load_npy: #{p} holds #{name} ('#{descr}'), which is a #{file_class}. " \
                "Use GPU::NArray.load_npy, and #{klass}.cast to convert"
        end
        NArray.raise_npy_error
      end
      target = klass == GPU::NArray ? NArray.npy_class(GPU::NANative.gpu_na_npy_file_dtype) : klass
      NArray.wrap(target, handle)
    end

    def self.from_buffer(klass, bytes, count, offset)
      complex_out = klass == GPU::SComplex
      dtype = complex_out ? GPU::Native::GPU_CORE_DTYPE_FLOAT32 : klass.dtype_code
      raw = ""
      if bytes.is_a?(String)
        raw = bytes
      else
        raise TypeError, "frombuffer expects a String, got #{bytes.class}"
      end
      if NArray.big?(count)
        raise ArgumentError, "frombuffer: count #{count} is outside -1 .. 4294967295"
      end
      c = -1
      if count.is_a?(Integer)
        c = count
      else
        raise TypeError, "count must be an Integer, got #{count.class}"
      end
      if NArray.big?(offset)
        raise ArgumentError, "frombuffer: offset #{offset} exceeds buffer size #{raw.bytesize}"
      end
      off = 0
      if offset.is_a?(Integer)
        off = offset
      else
        raise TypeError, "offset must be an Integer, got #{offset.class}"
      end
      NArray.wrap(klass, GPU::NANative.gpu_na_frombuffer(dtype, complex_out ? 1 : 0,
                                                         raw, raw.bytesize,
                                                         c, off))
    end

    def self.ddof_arg(ddof)
      if ddof.is_a?(Float)
        return ddof
      elsif ddof.is_a?(Integer)
        return ddof.to_f
      end
      raise TypeError, "ddof must be an Integer or a Float, got #{ddof.class}"
    end

    def self.reduce(a, h, op, axis, keepdims, ddof)
      if axis.nil? && !keepdims
        fout = IO::Buffer.new(8)
        iout = IO::Buffer.new(8)
        kind = GPU::NANative.gpu_na_reduce_all_ex(h, op, ddof, fout, iout)
        GPU.raise_last if kind < 0
        return fout.get_value(:f64, 0) if kind == 0
        return iout.get_value(:s64, 0)
      end

      kd = keepdims ? true : false
      is_arg = (op == GPU::NANative::GPU_NA_REDUCE_ARGMAX || op == GPU::NANative::GPU_NA_REDUCE_ARGMIN)
      ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
      suffix = ndim == 1 ? "" : "s"
      naxes = -1
      list = []
      all_axes = false

      if axis.nil?
        naxes = -1
        all_axes = true
      elsif NArray.big?(axis)
        raise IndexError, "axis #{axis} is out of bounds for an array of #{ndim} dimension#{suffix}"
      elsif axis.is_a?(Integer)
        naxes = 1
        list = [axis]
        all_axes = (ndim == 1 && (axis == 0 || axis == -1))
      elsif !is_arg && axis.is_a?(Array)
        naxes = axis.length
        seen = [false, false, false, false]
        uniq = 0
        valid_all = true
        k = 0
        while k < naxes
          item = axis[k]
          if NArray.big?(item)
            raise IndexError, "axis #{item} is out of bounds for an array of #{ndim} dimension#{suffix}"
          elsif item.is_a?(Integer)
            list << item
            norm = item < 0 ? item + ndim : item
            if norm < 0 || norm >= ndim || seen[norm]
              valid_all = false
            else
              seen[norm] = true
              uniq += 1
            end
          else
            raise TypeError, "axis must be an Integer, an Array of Integers, or nil, got #{item.class}"
          end
          k += 1
        end
        all_axes = (valid_all && uniq == ndim)
      else
        if is_arg
          raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
        else
          raise TypeError, "axis must be an Integer, an Array of Integers, or nil, got #{axis.class}"
        end
      end

      if all_axes && !kd
        fout = IO::Buffer.new(8)
        iout = IO::Buffer.new(8)
        kind = GPU::NANative.gpu_na_reduce_all_ex(h, op, ddof, fout, iout)
        GPU.raise_last if kind < 0
        return fout.get_value(:f64, 0) if kind == 0
        return iout.get_value(:s64, 0)
      end

      list = [0] if list.empty?
      r = GPU::NANative.gpu_na_reduce_axes(h, op, naxes, list, kd ? 1 : 0, ddof)
      GPU.raise_last if r == nil
      out_dtype = GPU::Native.gpu_core_buffer_dtype(r)
      klass = out_dtype == GPU::Native.gpu_core_buffer_dtype(h) ? a.class : NArray.dtype_class(out_dtype)
      NArray.wrap(klass, r)
    end

    def self.rand_impl(klass, shape_args, mode, seed)
      extents = NArray.shape_from_args(shape_args, false)
      has_seed = 0
      seed_val = 0
      if seed.nil?
        has_seed = 0
      elsif NArray.big?(seed)
        raise RangeError, "seed #{seed} is outside 64-bit integer range"
      elsif seed.is_a?(Integer)
        has_seed = 1
        seed_val = seed
      else
        raise TypeError, "seed must be an Integer or nil, got #{seed.class}"
      end
      NArray.wrap(klass, GPU::NANative.gpu_na_rand(mode, extents.size, extents, has_seed, seed_val))
    end

    def self.scan_impl(a, h, op, axis)
      has_axis = 0
      ax = 0
      if axis.nil?
        has_axis = 0
      elsif NArray.big?(axis)
        ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
        suffix = ndim == 1 ? "" : "s"
        raise IndexError, "axis #{axis} is out of bounds for an array of #{ndim} dimension#{suffix}"
      elsif axis.is_a?(Integer)
        has_axis = 1
        ax = axis
      else
        raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
      end
      r = op == 0 ? GPU::NANative.gpu_na_cumsum(h, has_axis, ax)
                  : GPU::NANative.gpu_na_cumprod(h, has_axis, ax)
      GPU.raise_last if r == nil
      out_dtype = GPU::Native.gpu_core_buffer_dtype(r)
      klass = out_dtype == GPU::Native.gpu_core_buffer_dtype(h) ? a.class : NArray.dtype_class(out_dtype)
      NArray.wrap(klass, r)
    end

    def self.sort_impl(a, h, mode, axis)
      has_axis = 0
      ax = 0
      if axis.nil?
        has_axis = 0
      elsif NArray.big?(axis)
        ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
        suffix = ndim == 1 ? "" : "s"
        raise IndexError, "axis #{axis} is out of bounds for an array of #{ndim} dimension#{suffix}"
      elsif axis.is_a?(Integer)
        has_axis = 1
        ax = axis
      else
        raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
      end
      if mode == 0
        NArray.wrap(a.class, GPU::NANative.gpu_na_sort(h, has_axis, ax))
      else
        NArray.wrap(GPU::Int32, GPU::NANative.gpu_na_argsort(h, has_axis, ax))
      end
    end

    def self.median_impl(a, h, axis, keepdims)
      if axis.nil? && !keepdims
        fout = IO::Buffer.new(8)
        GPU.raise_last if GPU::NANative.gpu_na_median_all(h, fout) != 0
        return fout.get_value(:f64, 0)
      end
      kd = keepdims ? 1 : 0
      ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
      suffix = ndim == 1 ? "" : "s"
      has_axis = 0
      ax = 0
      all_axes = false
      if axis.nil?
        has_axis = 0
        all_axes = true
      elsif NArray.big?(axis)
        raise IndexError, "axis #{axis} is out of bounds for an array of #{ndim} dimension#{suffix}"
      elsif axis.is_a?(Integer)
        has_axis = 1
        ax = axis
        all_axes = (ndim == 1 && (axis == 0 || axis == -1))
      else
        raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
      end
      if all_axes && kd == 0
        fout = IO::Buffer.new(8)
        GPU.raise_last if GPU::NANative.gpu_na_median_all(h, fout) != 0
        return fout.get_value(:f64, 0)
      end
      r = GPU::NANative.gpu_na_median_axis(h, has_axis, ax, kd)
      GPU.raise_last if r == nil
      klass = GPU::Native.gpu_core_buffer_dtype(h) == GPU::Native::GPU_CORE_DTYPE_FLOAT32 ? a.class : GPU::SFloat
      NArray.wrap(klass, r)
    end

    def self.histogram_impl(h, bins, range)
      nbins = 10
      if NArray.big?(bins)
        raise ArgumentError, "histogram: bins #{bins} is outside 1 .. 2147483646"
      elsif bins.is_a?(Integer)
        nbins = bins
      else
        raise TypeError, "bins must be an Integer, got #{bins.class}"
      end
      has_range = 0
      rlo = 0.0
      rhi = 0.0
      if range.nil?
        has_range = 0
      elsif range.is_a?(Array)
        if range.length != 2
          raise ArgumentError, "range must be a 2-element Array [min, max], got length #{range.length}"
        end
        v0 = range[0]
        v1 = range[1]
        if (v0.is_a?(Integer) || v0.is_a?(Float)) && (v1.is_a?(Integer) || v1.is_a?(Float))
          rlo = v0.to_f
          rhi = v1.to_f
          has_range = 1
        else
          bad = (v0.is_a?(Integer) || v0.is_a?(Float)) ? v1 : v0
          raise TypeError, "range endpoints must be Numeric, got #{bad.class}"
        end
      else
        raise TypeError, "range must be a 2-element Array or nil, got #{range.class}"
      end
      edges = NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_histogram_edges(h, nbins, has_range, rlo, rhi))
      counts = NArray.wrap(GPU::Int32, GPU::NANative.gpu_na_histogram_counts(h, edges.handle))
      [counts, edges]
    end

    def self.axis_arg(h, axis)
      return -1 if axis.nil?
      ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
      if NArray.big?(axis)
        suffix = ndim == 1 ? "" : "s"
        raise IndexError, "axis #{axis} is out of bounds for an array of #{ndim} dimension#{suffix}"
      end
      unless axis.is_a?(Integer)
        raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
      end
      axis
    end

    def self.irfft_n_arg(n)
      return -1 if n.nil?
      if NArray.big?(n)
        raise ArgumentError, "irfft: n #{n} is outside 1 .. 4294967295"
      end
      unless n.is_a?(Integer)
        raise TypeError, "n must be an Integer or nil, got #{n.class}"
      end
      raise ArgumentError, "irfft needs n >= 1, got #{n}" if n < 1
      n
    end

    def self.fftshift(a, h, axes, inverse)
      ndim = GPU::Native.gpu_core_buffer_ndim(h) - (GPU::NANative.gpu_na_is_complex(h) != 0 ? 1 : 0)
      suffix = ndim == 1 ? "" : "s"
      naxes = -1
      list = []
      unless axes.nil?
        if NArray.big?(axes)
          raise IndexError, "axis #{axes} is out of bounds for an array of #{ndim} dimension#{suffix}"
        elsif axes.is_a?(Integer)
          naxes = 1
          list = [axes]
        elsif axes.is_a?(Array)
          naxes = axes.length
          k = 0
          while k < naxes
            item = axes[k]
            if NArray.big?(item)
              raise IndexError, "axis #{item} is out of bounds for an array of #{ndim} dimension#{suffix}"
            end
            unless item.is_a?(Integer)
              raise TypeError, "axes must be an Integer, an Array of Integers, or nil, got #{item.class}"
            end
            list << item
            k += 1
          end
        else
          raise TypeError, "axes must be an Integer, an Array of Integers, or nil, got #{axes.class}"
        end
      end
      out = inverse ? GPU::NANative.gpu_na_ifftshift(h, naxes, list)
                    : GPU::NANative.gpu_na_fftshift(h, naxes, list)
      NArray.wrap(a.class, out)
    end

    def self.unravel_one(index, n, shape, dims)
      if NArray.big?(index)
        raise IndexError, "index #{index} is out of bounds for an array of shape #{dims.inspect}"
      end
      unless index.is_a?(Integer)
        raise TypeError, "unravel_index needs Integer indices, got #{index.class}"
      end
      out = IO::Buffer.new(n > 0 ? n * 8 : 8)
      GPU.raise_last if GPU::NANative.gpu_na_unravel_index(index, n, shape, out) != 0
      coords = []
      d = 0
      while d < n
        coords << out.get_value(:s64, d * 8)
        d += 1
      end
      coords
    end

    def self.unravel_any(indices, n, shape, dims)
      return NArray.unravel_one(indices, n, shape, dims) unless indices.is_a?(Array)
      per_index = []
      k = 0
      while k < indices.length
        per_index << NArray.unravel_any(indices[k], n, shape, dims)
        k += 1
      end
      result = []
      d = 0
      while d < n
        part = []
        k = 0
        while k < indices.length
          part << per_index[k][d]
          k += 1
        end
        result << part
        d += 1
      end
      result
    end

    def self.buffer_count(handle)
      n = GPU::NANative.gpu_na_count(handle)
      GPU.raise_last if n < 0
      n
    end

    def self.buffer_shape(handle)
      n = GPU::Native.gpu_core_buffer_ndim(handle)
      dims = []
      d = 0
      while d < n
        dims << GPU::Native.gpu_core_buffer_dim(handle, d)
        d += 1
      end
      dims
    end

    # A shape from the arguments of new and reshape: Integers, or one Array
    # of Integers. With `infer`, one extent may be nil or -1, and is -1 in
    # what this returns.
    def self.shape_from_args(args, infer)
      list = args
      list = args[0] if args.size == 1 && args[0].is_a?(Array)
      GPU.raise_last if GPU::NANative.gpu_na_check_ndim(list.size) != 0
      extents = []
      inferred = false
      d = 0
      while d < list.size
        e = list[d]
        if infer && (e.nil? || (e.is_a?(Integer) && e == -1))
          raise GPU::ShapeError, "only one extent of a shape can be inferred" if inferred
          inferred = true
          extents << -1
        elsif NArray.big?(e)
          raise ArgumentError, "array size #{e} is outside 0 .. 4294967295"
        elsif e.is_a?(Integer)
          GPU.raise_last if GPU::NANative.gpu_na_check_extent(e) != 0
          extents << e
        else
          raise TypeError, "an extent must be an Integer, got #{e.class}"
        end
        d += 1
      end
      extents
    end

    def self.check_number(v)
      unless v.is_a?(Integer) || v.is_a?(Float)
        raise TypeError, "an element must be an Integer or a Float, got #{v.class}"
      end
    end

    # Whether an Integer fits the int64_t of the core's functions. The
    # runtime's binding has the same check, private to GPU (GPU.int64?).
    def self.int64?(n)
      n >= -9223372036854775807 - 1 && n <= 9223372036854775807
    end

    # An Integer that the int64_t of the core's functions cannot hold, such
    # as 2**64. The binding for mruby has the same rules for what mruby-bigint
    # makes of it, an Integer too large for mrb_int.
    def self.big?(v)
      v.is_a?(Integer) && !NArray.int64?(v)
    end

    # An argument that the binding for mruby reads with mrb_get_args "i":
    # #head's k, the count of #magnitude and #power_spectrum, and fftfreq's n.
    # It is converted as mruby converts it, with mruby's messages. An Integer
    # must fit int64_t, and a Float is cut toward zero if it is finite and
    # fits; else RangeError. Any other object raises TypeError.
    def self.integer_arg(v)
      if v.is_a?(Integer)
        raise RangeError, "integer out of range" unless NArray.int64?(v)
        return v
      end
      if v.is_a?(Float)
        if v.nan? || v.infinite?
          raise RangeError, "float #{v.nan? ? "NaN" : (v > 0 ? "Infinity" : "-Infinity")} out of range"
        end
        # FIXABLE_FLOAT in mruby/numeric.h
        raise RangeError, "integer out of range" unless v >= -9223372036854775808.0 && v < 9223372036854775808.0
        return v.to_i
      end
      raise TypeError, "#{NArray.value_name(v)} cannot be converted to Integer"
    end

    # fftfreq's d, which the binding for mruby reads with "f": a Float, or an
    # Integer as a Float. Any other object raises TypeError, with mruby's
    # messages.
    def self.float_arg(v)
      raise TypeError, "can't convert nil into Float" if v.nil?
      return v.to_f if v.is_a?(Integer) || v.is_a?(Float)
      raise TypeError, "#{NArray.value_name(v)} cannot be converted to Float"
    end

    # A value as mruby's messages name it (%Y): nil, true and false as
    # themselves, anything else by its class.
    def self.value_name(v)
      return v.inspect if v.nil? || v == true || v == false
      v.class.to_s
    end

    # The value that a number has as an element of `dtype`. Only a big
    # Integer changes: it becomes its low 32 bits in an integer array (an
    # Integer wraps around), and a Float in a float32 array.
    def self.element_value(dtype, v)
      return v unless NArray.big?(v)
      return v.to_f if dtype == GPU::Native::GPU_CORE_DTYPE_FLOAT32
      bits = v % 4294967296
      bits >= 2147483648 ? bits - 4294967296 : bits
    end

    # One element of a mapping: a Float for float32, else an Integer.
    def self.load(mapped, dtype, index)
      if dtype == GPU::Native::GPU_CORE_DTYPE_FLOAT32
        GPU::NANative.gpu_na_load_float(mapped, dtype, index)
      else
        GPU::NANative.gpu_na_load_int(mapped, dtype, index)
      end
    end

    # The elements of dimension d and below, nested; `base` counts the
    # elements before them in row-major order, in units of dimension d.
    def self.read_level(mapped, dtype, dims, d, base)
      out = []
      i = 0
      if d + 1 == dims.size
        while i < dims[d]
          out << NArray.load(mapped, dtype, base * dims[d] + i)
          i += 1
        end
      else
        while i < dims[d]
          out << NArray.read_level(mapped, dtype, dims, d + 1, base * dims[d] + i)
          i += 1
        end
      end
      out
    end

    # #to_a of an array without elements: Arrays nested down to the first
    # extent of 0.
    def self.empty_level(dims, d)
      out = []
      return out if d + 1 >= dims.size
      i = 0
      while i < dims[d]
        out << NArray.empty_level(dims, d + 1)
        i += 1
      end
      out
    end

    # "[2, 3]"
    def self.shape_text(dims)
      "[" + dims.join(", ") + "]"
    end

    # The checks of cast_from_array: every level has the extent of its
    # dimension, and the leaves are numbers.
    def self.check_nested(ary, d, dims)
      unless ary.is_a?(Array) && ary.size == dims[d]
        raise GPU::ShapeError, "the nested Array is not rectangular: expected shape #{NArray.shape_text(dims)}"
      end
      i = 0
      while i < dims[d]
        e = ary[i]
        if d + 1 < dims.size
          NArray.check_nested(e, d + 1, dims)
        elsif e.is_a?(Array)
          raise GPU::ShapeError,
                "the nested Array is not rectangular, or has more than #{GPU::Native::GPU_CORE_MAX_DIMS} dimensions"
        else
          NArray.check_number(e)
        end
        i += 1
      end
    end

    # Stores what check_nested has checked, in row-major order.
    def self.store_nested(mapped, dtype, ary, d, dims, base)
      i = 0
      while i < dims[d]
        e = ary[i]
        at = base * dims[d] + i
        if d + 1 < dims.size
          NArray.store_nested(mapped, dtype, e, d + 1, dims, at)
        else
          v = NArray.element_value(dtype, e)
          if v.is_a?(Integer)
            GPU::NANative.gpu_na_store_int(mapped, dtype, at, v)
          else
            GPU::NANative.gpu_na_store_float(mapped, dtype, at, v.to_f)
          end
        end
        i += 1
      end
    end

    def self.cast_from_array(klass, ary)
      # GPU::SComplex.cast([[re, im], ...]): the nested Array that #to_a gives,
      # with each element as a pair. It is the float32 buffer as it is.
      complex_out = klass == GPU::SComplex
      dtype = complex_out ? GPU::Native::GPU_CORE_DTYPE_FLOAT32 : klass.dtype_code
      # The shape is read along the first element of each level.
      dims = []
      level = ary
      while level.is_a?(Array) && dims.size < GPU::Native::GPU_CORE_MAX_DIMS
        dims << level.size
        break if level.size == 0
        level = level[0]
      end
      if complex_out && (dims.size < 2 || dims[-1] != 2)
        raise GPU::ShapeError, "GPU::SComplex.cast expects every element as [re, im], nested like #to_a"
      end
      NArray.check_nested(ary, 0, dims)
      # A complex array of shape S is made from S, and gets the part
      # dimension and its tag from the core.
      handle = nil
      if complex_out
        handle = GPU::NANative.gpu_na_create_complex(dims.size - 1, dims)
      else
        handle = GPU::NANative.gpu_na_create(dtype, dims.size, dims)
      end
      a = NArray.wrap(klass, handle)
      if NArray.buffer_count(a.handle) > 0
        mapped = GPU::Native.gpu_core_buffer_map(a.handle)
        GPU.raise_last if mapped == nil
        NArray.store_nested(mapped, dtype, ary, 0, dims, 0)
        GPU::Native.gpu_core_buffer_unmap(a.handle)
      end
      a
    end

    # c = a (op) b. Between two arrays the result has the class of the
    # operand that already has its dtype, so that a subclass keeps its class;
    # a complex result, the class of the complex operand.
    def self.binop(a, op, sym, other)
      if NArray.buffer?(other)
        handle = GPU::NANative.gpu_na_binop(op, a.handle, other.handle)
        GPU.raise_last if handle == nil
        a_complex = GPU::NANative.gpu_na_is_complex(a.handle) != 0
        b_complex = GPU::NANative.gpu_na_is_complex(other.handle) != 0
        own = a_complex ||
              (!b_complex && GPU::Native.gpu_core_buffer_dtype(handle) == GPU::Native.gpu_core_buffer_dtype(a.handle))
        return NArray.wrap(own ? a.class : other.class, handle)
      end
      if other.is_a?(Integer) || other.is_a?(Float)
        float32 = GPU::Native.gpu_core_buffer_dtype(a.handle) == GPU::Native::GPU_CORE_DTYPE_FLOAT32
        if !float32 && other.is_a?(Integer)
          # Integer arithmetic runs in 32 bits, and the core refuses what does
          # not fit; it never sees an Integer too large for 64 bits.
          raise RangeError, "integer scalar #{other} does not fit in 32 bits" if NArray.big?(other)
          return NArray.wrap(a.class, GPU::NANative.gpu_na_binop_int(op, a.handle, other))
        end
        klass = float32 ? a.class : GPU::SFloat
        return NArray.wrap(klass, GPU::NANative.gpu_na_binop_float(op, a.handle, other.to_f))
      end
      raise TypeError,
            "GPU::NArray##{sym} expects a GPU::NArray or a Numeric, got #{other.class}"
    end

    def self.rbinop(a, op, sym, scalar)
      ah = a.handle
      float32 = GPU::Native.gpu_core_buffer_dtype(ah) == GPU::Native::GPU_CORE_DTYPE_FLOAT32
      if scalar.is_a?(Integer)
        if !float32
          raise RangeError, "integer scalar #{scalar} does not fit in 32 bits" if NArray.big?(scalar)
          return NArray.wrap(a.class, GPU::NANative.gpu_na_rbinop_int(op, scalar, ah))
        end
        return NArray.wrap(a.class, GPU::NANative.gpu_na_rbinop_float(op, scalar.to_f, ah))
      elsif scalar.is_a?(Float)
        klass = float32 ? a.class : GPU::SFloat
        return NArray.wrap(klass, GPU::NANative.gpu_na_rbinop_float(op, scalar, ah))
      end
      raise TypeError,
            "GPU::NArray##{sym} expects a GPU::NArray or a Numeric, got #{scalar.class}"
    end

    def self.cmp(a, op, sym, other)
      ah = a.handle
      if NArray.buffer?(other)
        return NArray.wrap(GPU::UInt8, GPU::NANative.gpu_na_cmp(op, ah, other.handle))
      end
      float32 = GPU::Native.gpu_core_buffer_dtype(ah) == GPU::Native::GPU_CORE_DTYPE_FLOAT32
      if other.is_a?(Integer)
        if !float32
          raise RangeError, "integer scalar #{other} does not fit in 32 bits" if NArray.big?(other)
          return NArray.wrap(GPU::UInt8, GPU::NANative.gpu_na_cmp_int(op, ah, other))
        end
        return NArray.wrap(GPU::UInt8, GPU::NANative.gpu_na_cmp_float(op, ah, other.to_f))
      elsif other.is_a?(Float)
        return NArray.wrap(GPU::UInt8, GPU::NANative.gpu_na_cmp_float(op, ah, other))
      end
      raise TypeError,
            "GPU::NArray##{sym} expects a GPU::NArray or a Numeric, got #{other.class}"
    end

    def self.dtype_class_for(dtype)
      if dtype == GPU::Native::GPU_CORE_DTYPE_FLOAT32
        GPU::SFloat
      elsif dtype == GPU::Native::GPU_CORE_DTYPE_UINT8
        GPU::UInt8
      elsif dtype == GPU::Native::GPU_CORE_DTYPE_UINT16
        GPU::UInt16
      else
        GPU::Int32
      end
    end

    def self.where_impl(cond, a, b)
      unless NArray.buffer?(cond)
        raise TypeError, "GPU.where expects a GPU::NArray condition, got #{cond.class}"
      end
      ch = cond.handle
      a_buf = NArray.buffer?(a)
      b_buf = NArray.buffer?(b)
      unless a_buf || a.is_a?(Integer) || a.is_a?(Float)
        raise TypeError, "GPU.where expects a GPU::NArray or a Numeric, got #{a.class}"
      end
      unless b_buf || b.is_a?(Integer) || b.is_a?(Float)
        raise TypeError, "GPU.where expects a GPU::NArray or a Numeric, got #{b.class}"
      end

      if a_buf && b_buf
        ah = a.handle
        bh = b.handle
        out = GPU::NANative.gpu_na_where_bb(ch, ah, bh)
        GPU.raise_last if out == nil
        odt = GPU::Native.gpu_core_buffer_dtype(out)
        klass = odt == GPU::Native.gpu_core_buffer_dtype(ah) ? a.class : b.class
        return NArray.wrap(klass, out)
      elsif a_buf
        ah = a.handle
        adt = GPU::Native.gpu_core_buffer_dtype(ah)
        out = nil
        if b.is_a?(Float)
          out = GPU::NANative.gpu_na_where_bs(ch, ah, 1, 0, b)
        elsif b.is_a?(Integer)
          if adt == GPU::Native::GPU_CORE_DTYPE_FLOAT32
            out = GPU::NANative.gpu_na_where_bs(ch, ah, 1, 0, b.to_f)
          else
            raise RangeError, "integer scalar #{b} does not fit in 32 bits" if NArray.big?(b)
            out = GPU::NANative.gpu_na_where_bs(ch, ah, 0, b, 0.0)
          end
        end
        GPU.raise_last if out == nil
        odt = GPU::Native.gpu_core_buffer_dtype(out)
        klass = odt == adt ? a.class : NArray.dtype_class_for(odt)
        return NArray.wrap(klass, out)
      elsif b_buf
        bh = b.handle
        bdt = GPU::Native.gpu_core_buffer_dtype(bh)
        out = nil
        if a.is_a?(Float)
          out = GPU::NANative.gpu_na_where_sb(ch, 1, 0, a, bh)
        elsif a.is_a?(Integer)
          if bdt == GPU::Native::GPU_CORE_DTYPE_FLOAT32
            out = GPU::NANative.gpu_na_where_sb(ch, 1, 0, a.to_f, bh)
          else
            raise RangeError, "integer scalar #{a} does not fit in 32 bits" if NArray.big?(a)
            out = GPU::NANative.gpu_na_where_sb(ch, 0, a, 0.0, bh)
          end
        end
        GPU.raise_last if out == nil
        odt = GPU::Native.gpu_core_buffer_dtype(out)
        klass = odt == bdt ? b.class : NArray.dtype_class_for(odt)
        return NArray.wrap(klass, out)
      else
        out = nil
        if a.is_a?(Float) && b.is_a?(Float)
          out = GPU::NANative.gpu_na_where_ss(ch, 1, 0, a, 1, 0, b)
        elsif a.is_a?(Float) && b.is_a?(Integer)
          out = GPU::NANative.gpu_na_where_ss(ch, 1, 0, a, 1, 0, b.to_f)
        elsif a.is_a?(Integer) && b.is_a?(Float)
          out = GPU::NANative.gpu_na_where_ss(ch, 1, 0, a.to_f, 1, 0, b)
        elsif a.is_a?(Integer) && b.is_a?(Integer)
          raise RangeError, "integer scalar #{a} does not fit in 32 bits" if NArray.big?(a)
          raise RangeError, "integer scalar #{b} does not fit in 32 bits" if NArray.big?(b)
          out = GPU::NANative.gpu_na_where_ss(ch, 0, a, 0.0, 0, b, 0.0)
        end
        GPU.raise_last if out == nil
        return NArray.wrap(NArray.dtype_class_for(GPU::Native.gpu_core_buffer_dtype(out)), out)
      end
    end
  end

  # One class per dtype of the runtime.
  class SFloat < NArray
    def self.dtype_code
      GPU::Native::GPU_CORE_DTYPE_FLOAT32
    end

    # #rfft(axis: nil): the n-point DFT of this real array, all n bins, as a
    # GPU::SComplex. Without axis, keeps the 1D-only contract; with an Integer
    # axis, transforms along that axis on 1D to 3D arrays.
    def rfft(axis: nil)
      h = checked_handle
      if axis.nil?
        return NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_rfft(h))
      end
      ax = NArray.axis_arg(h, axis)
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_rfft_axis(h, ax))
    end

    # #fft(axis: -1) / #ifft(axis: -1): forward or inverse DFT along one axis.
    def fft(axis: -1)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_fft_axis(h, ax))
    end

    def ifft(axis: -1)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_ifft_axis(h, ax))
    end

    # #irfft(axis: -1, n: nil): inverse of full-spectrum #rfft along axis.
    def irfft(axis: -1, n: nil)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      len = NArray.irfft_n_arg(n)
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_irfft(h, ax, len))
    end

    # #fft2: the two-dimensional DFT of a [rows, cols] array, like
    # numpy.fft.fft2: the full spectrum, not scaled.
    def fft2
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_fft2(checked_handle))
    end

    # #ifft2: the inverse of #fft2, scaled by 1 / (rows * cols).
    def ifft2
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_ifft2(checked_handle))
    end

    # GPU::SFloat.fftfreq(n, d = 1.0): the sample frequencies of an n-point
    # DFT, like numpy.fft.fftfreq, as an array of the class it is called on.
    def self.fftfreq(n, d = 1.0)
      count = NArray.integer_arg(n)
      spacing = NArray.float_arg(d)
      NArray.wrap(self, GPU::NANative.gpu_na_fftfreq(count, spacing))
    end

    # GPU::SFloat.rfftfreq(n, d = 1.0): like numpy.fft.rfftfreq.
    def self.rfftfreq(n, d = 1.0)
      count = NArray.integer_arg(n)
      spacing = NArray.float_arg(d)
      NArray.wrap(self, GPU::NANative.gpu_na_rfftfreq(count, spacing))
    end

    # Window functions matching numpy.hanning / hamming / blackman.
    def self.hanning(m)
      len = NArray.integer_arg(m)
      NArray.wrap(self, GPU::NANative.gpu_na_window(GPU::NANative::GPU_NA_WINDOW_HANNING, len))
    end

    def self.hann(m)
      hanning(m)
    end

    def self.hamming(m)
      len = NArray.integer_arg(m)
      NArray.wrap(self, GPU::NANative.gpu_na_window(GPU::NANative::GPU_NA_WINDOW_HAMMING, len))
    end

    def self.blackman(m)
      len = NArray.integer_arg(m)
      NArray.wrap(self, GPU::NANative.gpu_na_window(GPU::NANative::GPU_NA_WINDOW_BLACKMAN, len))
    end

    # GPU::SFloat.rand(*shape, seed: nil): uniform [0, 1) float32 on GPU.
    def self.rand(*shape, seed: nil)
      NArray.rand_impl(self, shape, GPU::NANative::GPU_NA_RAND_UNIFORM, seed)
    end

    # GPU::SFloat.rand_norm(*shape, seed: nil): standard normal N(0, 1) on GPU.
    def self.rand_norm(*shape, seed: nil)
      NArray.rand_impl(self, shape, GPU::NANative::GPU_NA_RAND_NORM, seed)
    end
  end

  class UInt8 < NArray
    def self.dtype_code
      GPU::Native::GPU_CORE_DTYPE_UINT8
    end
  end

  class UInt16 < NArray
    def self.dtype_code
      GPU::Native::GPU_CORE_DTYPE_UINT16
    end
  end

  class Int32 < NArray
    def self.dtype_code
      GPU::Native::GPU_CORE_DTYPE_INT32
    end
  end

  # Complex float32: a float32 buffer whose last dimension is the two parts
  # (re, im), tagged complex. mrblib adjusts the inherited shape, size and
  # host transfer to count complex elements.
  class SComplex < NArray
    def fft(axis: -1)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_fft_axis(h, ax))
    end

    def ifft(axis: -1)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_ifft_axis(h, ax))
    end

    def irfft(axis: -1, n: nil)
      h = checked_handle
      ax = NArray.axis_arg(h, axis)
      len = NArray.irfft_n_arg(n)
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_irfft(h, ax, len))
    end

    def fft2
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_fft2(checked_handle))
    end

    def ifft2
      NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_ifft2(checked_handle))
    end

    # #real: the real parts, as a GPU::SFloat of the complex array's shape.
    def real
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_real(checked_handle))
    end

    # #imag: the imaginary parts, as a GPU::SFloat of the complex array's shape.
    def imag
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_imag(checked_handle))
    end

    # #conj: the complex conjugate, in the receiver's class.
    def conj
      NArray.wrap(self.class, GPU::NANative.gpu_na_conj(checked_handle))
    end

    # #abs: hypot(re, im) as a GPU::SFloat of the complex array's shape.
    def abs
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_abs(checked_handle))
    end

    # #angle: phase atan2(im, re) in radians [-pi, pi] as a GPU::SFloat.
    def angle
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_angle(checked_handle))
    end

    # #magnitude(count = size / 2): sqrt(re^2 + im^2) of the first count bins.
    # count is read as mruby reads it, before the buffer.
    def magnitude(count = -1)
      n = NArray.integer_arg(count)
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_magnitude(checked_handle, n))
    end

    # #power_spectrum(count = size / 2): re^2 + im^2 of the first count bins.
    def power_spectrum(count = -1)
      n = NArray.integer_arg(count)
      NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_power_spectrum(checked_handle, n))
    end
  end

  # GPU.where(cond, a, b): element-wise selection with 3-way broadcasting.
  def self.where(cond, a, b)
    NArray.where_impl(cond, a, b)
  end

  # GPU.matmul(a, b): tiled float32 matrix multiplication (2-D or batched 3-D).
  def self.matmul(a, b)
    if a.is_a?(NArray) && NArray.buffer?(a)
      if b.is_a?(NArray) && NArray.buffer?(b)
        NArray.wrap(a.class, GPU::NANative.gpu_na_matmul(a.handle, b.handle))
      else
        raise TypeError, "GPU.matmul expects a GPU::NArray, got #{b.class}"
      end
    else
      raise TypeError, "GPU.matmul expects a GPU::NArray, got #{a.class}"
    end
  end

  def self.rand(*shape, seed: nil)
    GPU::SFloat.rand(*shape, seed: seed)
  end

  def self.rand_norm(*shape, seed: nil)
    GPU::SFloat.rand_norm(*shape, seed: seed)
  end

  def self.histogram(a, bins: 10, range: nil)
    if a.is_a?(NArray) && NArray.buffer?(a)
      NArray.histogram_impl(a.handle, bins, range)
    else
      raise TypeError, "GPU.histogram expects a GPU::NArray, got #{a.class}"
    end
  end

  # GPU.unravel_index(indices, shape): row-major coordinates of flat indices.
  def self.unravel_index(indices, shape)
    dims = shape.is_a?(Array) ? shape : [shape]
    n = dims.length
    if n > GPU::NANative::GPU_NA_UNRAVEL_MAX_DIMS
      raise ArgumentError, "unravel_index takes 0 to #{GPU::NANative::GPU_NA_UNRAVEL_MAX_DIMS} extents, got #{n}"
    end
    extents = []
    d = 0
    while d < n
      e = dims[d]
      raise ArgumentError, "unravel_index: extent #{e} is too large" if NArray.big?(e)
      raise TypeError, "an extent must be an Integer, got #{e.class}" unless e.is_a?(Integer)
      extents << e
      d += 1
    end
    NArray.unravel_any(indices, n, extents, shape)
  end

  # GPU.fftfreq(n, d = 1.0): GPU::SFloat.fftfreq, called on the module. In
  # mruby the two are one function.
  def self.fftfreq(n, d = 1.0)
    GPU::SFloat.fftfreq(n, d)
  end

  def self.rfftfreq(n, d = 1.0)
    GPU::SFloat.rfftfreq(n, d)
  end

  def self.hanning(m)
    GPU::SFloat.hanning(m)
  end

  def self.hann(m)
    GPU::SFloat.hanning(m)
  end

  def self.hamming(m)
    GPU::SFloat.hamming(m)
  end

  def self.blackman(m)
    GPU::SFloat.blackman(m)
  end

  # GPU.init: start the device and make the built-in pipelines now, instead
  # of at the first operation. Calling it is optional. A directory, which
  # mruby-gpu-narray 0.2.0 read shaders from, is ignored with a warning.
  def self.init(dir = nil)
    unless dir.nil?
      $stderr.puts "warning: GPU.init: the shaders are built into the program now, " \
                   "so the directory #{dir.inspect} is ignored"
    end
    GPU.raise_last if GPU::NANative.gpu_na_init != 0
    nil
  end

  # Spinel runs no final functions of gems, as mruby does. The core gives its
  # pipelines and its table of FFT factors back here, while there is a device:
  # at_exit runs the blocks in the reverse order of their registration, so
  # this runs before gpu_runtime.rb's, which shuts the device down.
  at_exit { GPU::NANative.gpu_na_shutdown }
end

require_relative "mrblib/gpu_narray"     # the shared Ruby, the same file that mruby compiles
