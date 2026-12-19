# .npy files: #save_npy, GPU::NArray.load_npy (and subclass load_npy),
# GPU::NpyError, and argument validation. mruby runs this program too
# (TWIN_TESTS in .github/workflows/ci.yml) and must print the same bytes, so it
# prints no Float and keeps temporary files relative to cwd.
require "gpu_narray" if RUBY_ENGINE == "spinel"

TMP_NPY = "_tmp_spinel_npy_test.npy"
TMP_BAD_MAGIC = "_tmp_spinel_npy_bad_magic.npy"
TMP_TRUNC_PREFIX = "_tmp_spinel_npy_trunc_prefix.npy"
TMP_TRUNC_DATA = "_tmp_spinel_npy_trunc_data.npy"
MISSING_NPY = "_tmp_spinel_npy_missing.npy"
NO_SUCH_DIR_NPY = "_tmp_spinel_no_such_dir/out.npy"

def show(value)
  puts value.inspect
end

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def npy_error_check(prefix, part)
  yield
  "nothing raised"
rescue GPU::NpyError => e
  "#{e.class}: prefix=#{e.message.start_with?(prefix)} part=#{e.message.include?(part)}"
end

def write_bytes(path, data)
  File.open(path, "wb") { |f| f.write(data) }
end

def roundtrip_int(label, src)
  same = src.save_npy(TMP_NPY).equal?(src)
  got = GPU::NArray.load_npy(TMP_NPY)
  puts "#{label}: same=#{same} class=#{got.class} shape=#{got.shape.inspect} eq=#{got.to_a == src.to_a}"
end

def roundtrip_float(label, src, expected)
  same = src.save_npy(TMP_NPY).equal?(src)
  got = GPU::NArray.load_npy(TMP_NPY)
  puts "#{label}: same=#{same} class=#{got.class} shape=#{got.shape.inspect} eq=#{got.to_a == expected}"
end

class Pixels < GPU::UInt8
end

class CustomArray < GPU::NArray
end

begin
  puts "== error class"
  show GPU::NpyError.superclass

  puts "== round-trip all dtypes (1D, 2D, 3D)"
  f1 = GPU::SFloat.cast([1.0, -2.5, 0.5])
  f2 = GPU::SFloat.cast([[1.0, 2.0, 3.0], [-4.5, 0.0, 8.25]])
  f3 = GPU::SFloat.cast([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
  roundtrip_float("f32 1d", f1, [1.0, -2.5, 0.5])
  roundtrip_float("f32 2d", f2, [[1.0, 2.0, 3.0], [-4.5, 0.0, 8.25]])
  roundtrip_float("f32 3d", f3, [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])

  u8_1 = GPU::UInt8.new(4).seq(0, 80)
  u8_2 = GPU::UInt8.new(2, 3).seq(10)
  u8_3 = GPU::UInt8.new(2, 2, 2).seq(250)
  roundtrip_int("u8 1d", u8_1)
  roundtrip_int("u8 2d", u8_2)
  roundtrip_int("u8 3d", u8_3)

  u16_1 = GPU::UInt16.new(4).seq(0, 20000)
  u16_2 = GPU::UInt16.new(2, 3).seq(65532)
  u16_3 = GPU::UInt16.new(2, 2, 2).seq(1000, 100)
  roundtrip_int("u16 1d", u16_1)
  roundtrip_int("u16 2d", u16_2)
  roundtrip_int("u16 3d", u16_3)

  i32_1 = GPU::Int32.cast([-2147483648, -1, 0, 2147483647])
  i32_2 = GPU::Int32.new(2, 3).seq(-3)
  i32_3 = GPU::Int32.new(2, 2, 2).seq(100, -50)
  roundtrip_int("i32 1d", i32_1)
  roundtrip_int("i32 2d", i32_2)
  roundtrip_int("i32 3d", i32_3)

  c1 = GPU::SComplex.cast([[1.0, -2.5], [0.5, 0.0], [3.25, -4.0]])
  c2 = GPU::SComplex.cast([[[1.0, 2.0], [3.0, -4.0]], [[-5.0, 6.0], [7.5, -8.25]]])
  c3 = GPU::SComplex.cast([[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
                           [[[9.0, 10.0], [11.0, 12.0]], [[13.0, 14.0], [15.0, 16.0]]]])
  roundtrip_float("c64 1d", c1, [[1.0, -2.5], [0.5, 0.0], [3.25, -4.0]])
  roundtrip_float("c64 2d", c2, [[[1.0, 2.0], [3.0, -4.0]], [[-5.0, 6.0], [7.5, -8.25]]])
  roundtrip_float("c64 3d", c3, [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
                                 [[[9.0, 10.0], [11.0, 12.0]], [[13.0, 14.0], [15.0, 16.0]]]])

  # SFloat with last dimension 2 stays SFloat (not SComplex).
  pair = GPU::SFloat.cast([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
  roundtrip_float("f32 [3,2]", pair, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

  puts "== empty arrays and pending GPU result"
  roundtrip_int("empty i32", GPU::Int32.new(0))
  roundtrip_float("empty c64", GPU::SComplex.frombuffer(""), [])
  (GPU::Int32[[1, 2], [3, 4]] + GPU::Int32[[10, 20], [30, 40]]).save_npy(TMP_NPY)
  pending = GPU::NArray.load_npy(TMP_NPY)
  show [pending.class, pending.shape, pending.to_a]

  puts "== typed load_npy and subclasses"
  u8_2.save_npy(TMP_NPY)
  show [GPU::UInt8.load_npy(TMP_NPY).class, GPU::UInt8.load_npy(TMP_NPY).to_a]
  px = Pixels.load_npy(TMP_NPY)
  show [px.class, px.shape, px.to_a]
  c1.save_npy(TMP_NPY)
  show [GPU::SComplex.load_npy(TMP_NPY).class, GPU::SComplex.load_npy(TMP_NPY).shape]
  f1.save_npy(TMP_NPY)
  show [GPU::SFloat.load_npy(TMP_NPY).class, GPU::SFloat.load_npy(TMP_NPY).shape]
  u16_1.save_npy(TMP_NPY)
  show [GPU::UInt16.load_npy(TMP_NPY).class, GPU::UInt16.load_npy(TMP_NPY).to_a]
  i32_2.save_npy(TMP_NPY)
  show [GPU::Int32.load_npy(TMP_NPY).class, GPU::Int32.load_npy(TMP_NPY).to_a]

  puts "== dtype mismatches"
  u8_2.save_npy(TMP_NPY)
  puts error_of { GPU::SFloat.load_npy(TMP_NPY) }
  puts error_of { GPU::SComplex.load_npy(TMP_NPY) }
  puts error_of { CustomArray.load_npy(TMP_NPY) }
  c1.save_npy(TMP_NPY)
  puts error_of { GPU::SFloat.load_npy(TMP_NPY) }

  puts "== GPU::NpyError cases"
  puts npy_error_check("#{MISSING_NPY}: ", "cannot open the file for reading") {
    GPU::NArray.load_npy(MISSING_NPY)
  }
  puts npy_error_check("#{NO_SUCH_DIR_NPY}: ", "cannot open the file for writing") {
    f1.save_npy(NO_SUCH_DIR_NPY)
  }
  write_bytes(TMP_BAD_MAGIC, "not a numpy file")
  puts error_of { GPU::NArray.load_npy(TMP_BAD_MAGIC) }
  write_bytes(TMP_TRUNC_PREFIX, "\x93NUMPY\x01\x00")
  puts error_of { GPU::NArray.load_npy(TMP_TRUNC_PREFIX) }
  GPU::Int32[[1, 2], [3, 4]].save_npy(TMP_NPY)
  bytes = File.read(TMP_NPY)
  show bytes.bytesize
  write_bytes(TMP_TRUNC_DATA, bytes[0, bytes.bytesize - 5])
  puts error_of { GPU::NArray.load_npy(TMP_TRUNC_DATA) }

  puts "== argument validation"
  puts error_of { GPU::NArray.load_npy(1) }
  puts error_of { f1.save_npy(nil) }
  puts error_of { GPU::NArray.load_npy("a\0b.npy") }
  puts error_of { f1.save_npy("a\0b.npy") }
  puts error_of { i32_2.dup.save_npy(TMP_NPY) }
ensure
  [TMP_NPY, TMP_BAD_MAGIC, TMP_TRUNC_PREFIX, TMP_TRUNC_DATA].each do |path|
    File.delete(path) if File.exist?(path)
  end
end
