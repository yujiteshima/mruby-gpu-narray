# What only the binding for Spinel has: the core's functions in
# GPU::NANative, and GPU::NArray.wrap, #handle and #adopt, with which the
# bindings for Spinel of the other gems make arrays of the buffers that their
# cores create (README.md, "The Spinel form"). Spinel only: mruby has no
# handles, so this program is not a twin.
require "gpu_narray"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

# Arrays of 6 UInt8 that nothing holds, made as another gem's binding makes
# them: a buffer from the runtime's core, wrapped at once.
def drop_arrays(count)
  i = 0
  while i < count
    handle = GPU::Native.gpu_core_buffer_create(6, GPU::Native::GPU_CORE_BUFFER_STORAGE,
                                                GPU::Native::GPU_CORE_DTYPE_UINT8, 2, 2, 3, 0, 0)
    GPU::NArray.wrap(GPU::UInt8, handle)
    i += 1
  end
  nil
end

puts "== the version of gpu_narray_core.h"
puts GPU::NANative.gpu_na_api_version == GPU::NANative::GPU_NA_API_VERSION
puts GPU::NANative.gpu_na_check_core

puts "== an array of a buffer that the runtime's core made"
handle = GPU::Native.gpu_core_buffer_create(6, GPU::Native::GPU_CORE_BUFFER_STORAGE,
                                            GPU::Native::GPU_CORE_DTYPE_UINT8, 2, 2, 3, 0, 0)
a = GPU::NArray.wrap(GPU::UInt8, handle)
puts a.class
puts a.shape.inspect
puts a.seq(1).to_a.inspect
puts (a * 2).to_a.inspect
puts GPU::Native.gpu_core_buffer_dtype(a.handle)
puts GPU::Native.gpu_core_buffer_ndim(a.handle)
puts GPU::NANative.gpu_na_count(a.handle)
puts GPU::NANative.gpu_na_is_complex(a.handle)

puts "== a complex array is a tagged float32 buffer"
c = GPU::SFloat.new(8).seq.rfft
puts GPU::Native.gpu_core_buffer_dtype(c.handle)
puts GPU::Native.gpu_core_buffer_tag(c.handle) == GPU::NANative::GPU_NA_TAG_COMPLEX
puts GPU::NANative.gpu_na_is_complex(c.handle)
puts [GPU::Native.gpu_core_buffer_ndim(c.handle), c.ndim].inspect
puts [GPU::NANative.gpu_na_count(c.handle), c.size].inspect

puts "== a failure of the core, raised by wrap"
puts error_of { GPU::NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_create(0, 5, [1, 1, 1, 1, 1])) }
puts error_of { GPU::NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_reshape(a.handle, 1, [7])) }
puts error_of { GPU::NArray.wrap(GPU::SComplex, GPU::NANative.gpu_na_create_complex(1, [-1])) }
puts error_of { GPU::NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_reshape(c.handle, 1, [16])) }
puts error_of { GPU::NArray.wrap(GPU::SFloat, GPU::NANative.gpu_na_slice(c.handle, 2, [1, 0], [0, 0], [0, 0])) }

puts "== an array takes one buffer, and a copy has none"
puts error_of { a.adopt(a.handle) }
puts a.to_a.inspect
puts error_of { a.dup.handle }
puts error_of { a.clone.handle }
puts error_of { GPU::UInt8.allocate.handle }

puts "== the finalizer of adopt releases the buffer"
GC.start
start = GPU.memory[:buffers]
drop_arrays(100)
GC.start
puts "arrays alive after 100 were dropped, beyond those before: #{GPU.memory[:buffers] - start}"
