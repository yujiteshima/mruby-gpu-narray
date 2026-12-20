# mruby-gpu-narray -- known-value tests (no CPU-backend parity; Vulkan only).
# The first part is the one-dimensional float32 suite; the dtypes, shapes,
# reshape, slicing, broadcasting and cast are tested from "dtype classes" on,
# complex arrays, fft2, ifft2 and fftfreq from "complex arrays" on, the
# reductions along an axis, argmax, argmin and unravel_index from
# "reductions along an axis" on, and save_npy and load_npy from ".npy files"
# on. Run it from the gem's root: the
# NumPy references are read from test/fixtures/, and the .npy tests write
# test/tmp_written.npy and delete it.
# Run: mruby test/narray_test.rb

$pass = 0
$fail = 0

def ok(label)
  $pass += 1
  puts "PASS #{label}"
end

def ng(label, detail)
  $fail += 1
  puts "FAIL #{label}: #{detail}"
end

def assert_ary(label, expected, actual, eps = 1e-3)
  unless actual.is_a?(Array)
    return ng(label, "expected Array, got #{actual.class}")
  end
  if expected.size != actual.size
    return ng(label, "size #{expected.size} != #{actual.size}")
  end
  expected.each_index do |i|
    if (expected[i] - actual[i]).abs > eps
      return ng(label, "index #{i}: expected #{expected[i]}, got #{actual[i]}")
    end
  end
  ok(label)
end

def assert_near(label, expected, actual, eps = 1e-3)
  if (expected - actual).abs <= eps
    ok(label)
  else
    ng(label, "expected #{expected}, got #{actual}")
  end
end

def assert_raise(label, klass)
  begin
    yield
  rescue => e
    if e.is_a?(klass)
      return ok(label)
    else
      return ng(label, "expected #{klass}, got #{e.class}: #{e.message}")
    end
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

puts "device: #{GPU.info[:device]} (#{GPU.info[:backend]})"
puts

# ---- construction / host transfer ----
assert_ary("cast + to_a roundtrip", [1.0, 2.0, 3.0], GPU::SFloat.cast([1, 2, 3]).to_a)
assert_ary("SFloat[] sugar",        [4.0, 5.0, 6.0], GPU::SFloat[4, 5, 6].to_a)
assert_ary("seq default",           [0.0, 1.0, 2.0, 3.0], GPU::SFloat.new(4).seq.to_a)
assert_ary("seq start/step",        [10.0, 12.0, 14.0], GPU::SFloat.new(3).seq(10, 2).to_a)
assert_ary("zeros",                 [0.0, 0.0, 0.0], GPU::SFloat.zeros(3).to_a)
assert_ary("ones",                  [1.0, 1.0, 1.0], GPU::SFloat.ones(3).to_a)
assert_ary("fill",                  [7.0, 7.0], GPU::SFloat.new(2).fill(7).to_a)
assert_ary("head",                  [0.0, 1.0], GPU::SFloat.new(5).seq.head(2))

# ---- shape metadata ----
n5 = GPU::SFloat.new(5)
assert_near("size",  5, n5.size)
assert_near("ndim",  1, n5.ndim)
assert_ary("shape",  [5], n5.shape)

# ---- element-wise: array (op) array ----
a = GPU::SFloat[1, 2, 3, 4]
b = GPU::SFloat[10, 20, 30, 40]
assert_ary("a + b", [11.0, 22.0, 33.0, 44.0], (a + b).to_a)
assert_ary("a - b", [-9.0, -18.0, -27.0, -36.0], (a - b).to_a)
assert_ary("a * b", [10.0, 40.0, 90.0, 160.0], (a * b).to_a)
assert_ary("b / a", [10.0, 10.0, 10.0, 10.0], (b / a).to_a)

# ---- scalar ops (array on the left) ----
assert_ary("a + 100",  [101.0, 102.0, 103.0, 104.0], (a + 100).to_a)
assert_ary("a - 1",    [0.0, 1.0, 2.0, 3.0], (a - 1).to_a)
assert_ary("a * 2",    [2.0, 4.0, 6.0, 8.0], (a * 2).to_a)
assert_ary("a * 0.5",  [0.5, 1.0, 1.5, 2.0], (a * 0.5).to_a)
assert_ary("b / 10",   [1.0, 2.0, 3.0, 4.0], (b / 10).to_a)
assert_ary("-a",       [-1.0, -2.0, -3.0, -4.0], (-a).to_a)

# ---- chained expression (the headline demo) ----
seq5 = GPU::SFloat.new(5).seq          # 0,1,2,3,4
assert_ary("a * 2 + 1", [1.0, 3.0, 5.0, 7.0, 9.0], (seq5 * 2 + 1).to_a)

# ---- reduction: sum / mean ----
# length not a multiple of 256, exercises the tail guard + partial workgroup.
assert_near("sum 1..1000 (n=1000)", 500500.0, GPU::SFloat.new(1000).seq(1, 1).sum)
# integer-valued FP32 sums are exact up to 2^24; 1e6 ones sum exactly.
assert_near("sum 1M ones",          1_000_000.0, GPU::SFloat.new(1_000_000).fill(1.0).sum)
assert_near("mean of ones",         1.0, GPU::SFloat.ones(512).mean)

# ---- spectral transform: rfft / magnitude / power_spectrum ----
# n = 8 against a hand-computed DFT. A constant signal puts all energy in bin 0.
const8 = GPU::SFloat.new(8).fill(2.0).rfft
assert_near("rfft(const) size",   8, const8.size)
assert_near("rfft(const) bin 0",  16.0, const8.to_a[0][0])
assert_near("rfft(const) bin 0 imag", 0.0, const8.to_a[0][1])
assert_near("rfft(const) bin 1",  0.0, const8.to_a[1][0])

# cos(2*pi*k*t/n) has magnitude n/2 at bin k (and at bin n-k).
PI = 3.141592653589793

# Builds cos(2*pi*freq*t/len) for t in 0...len. (Math comes from the default
# gembox's mruby-math.)
def tone(len, freq, sine = false)
  a = []
  t = 0
  while t < len
    ang = 2 * PI * freq * t / len
    a << (sine ? Math.sin(ang) : Math.cos(ang))
    t += 1
  end
  a
end

n    = 16
cos3 = GPU::SFloat.cast(tone(n, 3))
spec = cos3.rfft
assert_near("rfft(cos) bin 3 real", n / 2.0, spec.to_a[3][0], 1e-2)
assert_near("rfft(cos) bin 3 imag", 0.0,     spec.to_a[3][1], 1e-2)
assert_near("rfft(cos) bin 2 real", 0.0,     spec.to_a[2][0], 1e-2)

# sin has its energy in the imaginary part, negative for the forward transform.
sin5 = GPU::SFloat.cast(tone(n, 5, true))
assert_near("rfft(sin) bin 5 imag", -(n / 2.0), sin5.rfft.to_a[5][1], 1e-2)

# magnitude / power default to the non-redundant half (n/2 bins).
mag = cos3.rfft.magnitude
assert_near("magnitude size",  n / 2, mag.size)
assert_near("magnitude bin 3", n / 2.0, mag.to_a[3], 1e-2)
assert_near("magnitude bin 2", 0.0,     mag.to_a[2], 1e-2)
assert_near("power bin 3",     (n / 2.0) * (n / 2.0), cos3.power_spectrum.to_a[3], 1e-1)
assert_near("magnitude count arg size", 4, cos3.rfft.magnitude(4).size)

# Multi-tone: peaks must land on the expected bins and nowhere else.
n2  = 64
lo  = tone(n2, 5)
hi  = tone(n2, 11)
mix = []
lo.each_index { |i| mix << lo[i] + hi[i] }

# Each tone contributes n2/2 = 32 in magnitude, so 1024 in power; every other
# bin is ~0. Anything above (n2/4)^2 = 256 is a peak.
power = GPU::SFloat.cast(mix).power_spectrum.to_a
peaks = []
power.each_index { |i| peaks << i if power[i] > (n2 / 4.0) * (n2 / 4.0) }
assert_ary("multi-tone peak bins", [5, 11], peaks)

# A length that is not a power of two must be rejected.
assert_raise("rfft(non power of two) -> ArgumentError", ArgumentError) do
  GPU::SFloat.new(6).seq.rfft
end
assert_raise("rfft(non power of two) -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat.new(6).seq.rfft
end
assert_raise("SComplex#sum -> NoMethodError", NoMethodError) do
  GPU::SFloat.new(8).seq.rfft.sum
end

# ---- errors ----
assert_raise("shape mismatch -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2, 3] + GPU::SFloat[1, 2]
end
assert_raise("shape mismatch -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat[1, 2, 3] + GPU::SFloat[1, 2]
end
assert_ary("left-hand scalar * narray via coerce", [2.0, 4.0, 6.0], (2 * GPU::SFloat[1, 2, 3]).to_a)
assert_raise("narray * String -> TypeError", TypeError) do
  GPU::SFloat[1, 2, 3] * "nope"
end

# Element counts are uint32_t on the GPU side; a larger request must be
# refused rather than wrapped around into a different length.
assert_raise("size past uint32 -> ArgumentError", ArgumentError) do
  GPU::SFloat.new(2**32 + 10)
end

# One dispatch covers 256 elements per workgroup, bounded by the device's
# maxComputeWorkGroupCount. Past that the result is up to the driver, so it is
# rejected instead. Sized off the device, and skipped where the limit is high
# enough that probing it would mean a multi-gigabyte allocation.
max_elems = GPU.info[:max_workgroups] * 256
if max_elems <= 64_000_000
  assert_raise("array past one dispatch -> ArgumentError", ArgumentError) do
    GPU::SFloat.new(max_elems + 256).sum
  end
else
  puts "SKIP array past one dispatch (device allows #{max_elems} elements per dispatch)"
end

def assert_true(label, cond, detail = "false")
  cond ? ok(label) : ng(label, detail)
end

# ---- deferred submission ----
#
# Dispatches are recorded and submitted together when a result is read.
# These check the batching itself, the sync points, and the two things that
# could silently go wrong: a host write racing a queued read, and a buffer
# freed by the GC while a queued dispatch still references it.

GPU.sync_mode = :deferred
GPU.sync   # earlier tests may have left work queued; start the count from zero
assert_true("default sync mode is :deferred", GPU.sync_mode == :deferred, GPU.sync_mode.inspect)

dv = GPU::SFloat.new(1024).seq
chain = dv * 2 + 1 - 3 + 4
assert_true("four operators are recorded, not submitted", GPU.pending == 4, "pending = #{GPU.pending}")
assert_ary("deferred chain reads back correctly",
           [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0], chain.head(8))
assert_true("reading a result flushes the batch", GPU.pending == 0, "pending = #{GPU.pending}")

dr = dv * 2
dv.fill(0.0)          # host write to the input of a queued dispatch
assert_ary("a host write flushes the queued reader first", [0.0, 2.0, 4.0, 6.0], dr.head(4))
dv.seq

fresh = GPU::SFloat.new(4)
dv * 3                # queued
fresh.fill(1.0)       # a buffer the batch never touched must not force a flush
assert_true("writing an untouched buffer keeps the batch pending", GPU.pending == 1, "pending = #{GPU.pending}")
GPU.sync

long = dv
300.times { long = long * 1.0 }   # more dispatches than the descriptor pool holds
assert_ary("a batch longer than the descriptor pool still runs", [0.0, 1.0, 2.0, 3.0], long.head(4))

gy = nil
40.times { gy = (dv + 1) * 2 - 2 }   # (dv + 1) and its double are garbage on the next iteration
GC.start
assert_ary("garbage intermediates outlive the batch that reads them", [0.0, 2.0, 4.0, 6.0], gy.head(4))

ds = GPU::SFloat.cast([1.0, 2.0, 3.0, 4.0])
assert_near("sum flushes and reads the partials", 20.0, (ds * 2).sum)

dsig = GPU::SFloat.new(16).seq
spec_deferred = dsig.power_spectrum.to_a
GPU.sync_mode = :eager
spec_eager = dsig.power_spectrum.to_a
assert_ary("rfft agrees between deferred and eager", spec_eager, spec_deferred)
dsig * 2
assert_true("eager mode submits every dispatch", GPU.pending == 0, "pending = #{GPU.pending}")
assert_true("sync_mode reports :eager", GPU.sync_mode == :eager, GPU.sync_mode.inspect)
GPU.sync_mode = :deferred
GPU.sync
assert_true("GPU.sync with nothing pending is a no-op", GPU.pending == 0)
assert_raise("unknown sync mode -> ArgumentError", ArgumentError) { GPU.sync_mode = :later }

# ---- GPU.init ----
# The shaders are built into the binary. GPU.init only starts the device
# early, and the directory that 0.2.0 loaded .spv files from is ignored (with
# a warning on stderr), so old scripts keep running.
assert_true("GPU.init -> nil", GPU.init.nil?)
assert_true("GPU.init(dir) ignores the directory and returns nil",
            GPU.init("/nonexistent/mruby-gpu-narray-shaders").nil?)
assert_ary("arrays still work after GPU.init(dir)", [4.0, 6.0],
           (GPU::SFloat[1, 2] + GPU::SFloat[3, 4]).to_a)
assert_raise("GPU.init with two arguments -> ArgumentError", ArgumentError) { GPU.init("a", "b") }

def assert_eq(label, expected, actual)
  if expected == actual
    ok(label)
  else
    ng(label, "expected #{expected.inspect}, got #{actual.inspect}")
  end
end

# Exact equality and the same class for every element, so that an Integer
# array must give Integers and not Floats that compare equal.
def assert_ints(label, expected, actual)
  flat = actual.is_a?(Array) ? actual.flatten : [actual]
  if flat.all? { |v| v.is_a?(Integer) }
    assert_eq(label, expected, actual)
  else
    ng(label, "expected Integers, got #{actual.inspect}")
  end
end

INT_DTYPES = [GPU::UInt8, GPU::UInt16, GPU::Int32]
DTYPES     = [GPU::SFloat] + INT_DTYPES
NAN = 0.0 / 0.0
INF = 1.0 / 0.0

# ---- dtype classes ----
DTYPES.each do |k|
  assert_true("#{k} is a GPU::NArray", k.superclass == GPU::NArray)
  assert_true("#{k}.new gives a #{k}", k.new(3).class == k)
  assert_eq("#{k} shape / ndim / size", [[3], 1, 3], [k.new(3).shape, k.new(3).ndim, k.new(3).size])
  assert_eq("#{k} cast + to_a", [1, 2, 3], k.cast([1, 2, 3]).to_a)
  assert_eq("#{k}[] sugar", [4, 5, 6], k[4, 5, 6].to_a)
  assert_eq("#{k}.zeros", [0, 0, 0, 0, 0], k.zeros(5).to_a)
  assert_eq("#{k}.ones", [1, 1, 1, 1, 1], k.ones(5).to_a)
  assert_eq("#{k} seq", [0, 1, 2, 3, 4, 5, 6], k.new(7).seq.to_a)
  assert_eq("#{k} seq start/step", [10, 12, 14], k.new(3).seq(10, 2).to_a)
  assert_eq("#{k} fill", [7, 7, 7, 7, 7, 7], k.new(6).fill(7).to_a)
  assert_eq("#{k} head", [0, 1], k.new(5).seq.head(2))
  assert_eq("#{k} sum", 10, k[1, 2, 3, 4].sum)
  assert_eq("#{k} mean", 2.5, k[1, 2, 3, 4].mean)
  assert_eq("#{k} empty", [[], 0, [0]], [k.new(0).to_a, k.new(0).size, k.new(0).shape])
end
INT_DTYPES.each do |k|
  assert_ints("#{k} to_a gives Integers", [1, 2, 3], k[1, 2, 3].to_a)
  assert_ints("#{k} head gives Integers", [1, 2], k[1, 2, 3].head(2))
  assert_ints("#{k} sum is an Integer", 6, k[1, 2, 3].sum)
  assert_true("#{k} mean is a Float", k[1, 2].mean.is_a?(Float))
  assert_ints("#{k} sum of nothing is 0", 0, k.new(0).sum)
end
assert_true("SFloat to_a gives Floats", GPU::SFloat[1, 2].to_a.all? { |v| v.is_a?(Float) })
assert_true("SFloat sum is a Float", GPU::SFloat[1, 2].sum.is_a?(Float))
assert_eq("inspect of an integer array", "GPU::UInt8(shape=[3]) [1, 2, 3]", GPU::UInt8[1, 2, 3].inspect)
assert_eq("inspect of a long integer array",
          "GPU::Int32(shape=[100]) [0, 1, 2, 3, 4, 5, ..., (100 total)]", GPU::Int32.new(100).seq.inspect)
assert_raise("GPU::NArray.new -> TypeError", TypeError) { GPU::NArray.new(3) }
assert_raise("GPU::SComplex.new -> TypeError", TypeError) { GPU::SComplex.new(3) }
assert_raise("cast of a String element -> TypeError", TypeError) { GPU::UInt8.cast([1, "2"]) }
assert_raise("fill with a String -> TypeError", TypeError) { GPU::UInt8.new(2).fill("x") }

# ---- host values into integer arrays ----
# An Integer wraps around; a Float is truncated toward zero and saturated,
# and NaN is 0.
assert_ints("UInt8 from Integers wraps", [44, 255, 0, 255], GPU::UInt8[300, -1, 256, 255].to_a)
assert_ints("UInt16 from Integers wraps", [464, 65535, 0], GPU::UInt16[66000, -1, 65536].to_a)
assert_ints("Int32 from Integers wraps", [-2147483648, 2147483647, 0],
            GPU::Int32[2147483648, -2147483649, 4294967296].to_a)
assert_ints("UInt8 from Floats saturates", [0, 0, 1, 255, 255, 0, 255, 0],
            GPU::UInt8[-5.0, 0.9, 1.5, 255.7, 300.0, NAN, INF, -INF].to_a)
assert_ints("Int32 from Floats saturates", [-5, 2147483647, -2147483648, 0, 7],
            GPU::Int32[-5.9, 3e9, -3e9, NAN, 7.99].to_a)
assert_ints("UInt8 fill with an Integer wraps", [44, 44], GPU::UInt8.new(2).fill(300).to_a)
assert_ints("UInt8 fill with a Float saturates", [255, 255], GPU::UInt8.new(2).fill(300.7).to_a)
assert_ints("UInt8 seq wraps", [254, 255, 0, 1], GPU::UInt8.new(4).seq(254).to_a)
assert_ints("UInt8 seq with a Float step truncates", [0, 0, 1, 1, 2], GPU::UInt8.new(5).seq(0, 0.5).to_a)
# A Float element of seq is start + step * i in double, a multiply and then an
# add. A multiply-add fused into one instruction rounds once and gives other
# values: [0, 0, 0, 1] here, and 2**-55 for the last element below. The core
# turns contraction off (mruby-gpu-runtime's docs/spinel.md, rule 8), so these
# hold for every compiler, with gcc on arm64 too. The arguments are computed,
# not literals: mruby 4.0.0 reads the literal 0.3 one bit off.
assert_ints("Int32 seq with Floats: a separate multiply and add", [0, 0, 0, 0],
            GPU::Int32.new(4).seq(1.0 / 10, 3.0 / 10).to_a)
assert_eq("SFloat seq with Floats: a separate multiply and add", 0.0,
          GPU::SFloat.new(12).seq(11.0 / 10, -1.0 / 10).to_a.last)

# ---- sums ----
# 300 elements leave a partial workgroup, and a count that is not a multiple
# of four leaves a partial packed word.
assert_ints("UInt8 sum over packed words", 255 * 1001, GPU::UInt8.new(1001).fill(255).sum)
assert_ints("UInt16 sum over packed words", 65535 * 1001, GPU::UInt16.new(1001).fill(65535).sum)
assert_ints("Int32 sum past 32 bits", -200_000_000_000_000, GPU::Int32.new(100_000).fill(-2_000_000_000).sum)
assert_ints("Int32 sum carries into the high word", 4294967288, GPU::Int32[2147483647, 2147483647, -1, -5].sum)
assert_ints("Int32 sum of mixed signs", -300, GPU::Int32.new(300).fill(-1).sum)
assert_eq("sum of a two-dimensional array", 15.0, GPU::SFloat[[0, 1, 2], [3, 4, 5]].sum)

# ---- two-dimensional constructors, to_a and inspect ----
m23 = GPU::Int32.new(2, 3).seq
assert_eq("new(2, 3) shape / ndim / size", [[2, 3], 2, 6], [m23.shape, m23.ndim, m23.size])
assert_ints("to_a is nested, row-major", [[0, 1, 2], [3, 4, 5]], m23.to_a)
assert_eq("new([2, 3]) takes an Array", [2, 3], GPU::SFloat.new([2, 3]).shape)
assert_eq("zeros(3, 4)", [[0, 0, 0, 0]] * 3, GPU::Int32.zeros(3, 4).to_a)
assert_eq("ones(2, 2)", [[1.0, 1.0], [1.0, 1.0]], GPU::SFloat.ones(2, 2).to_a)
assert_ints("cast of a nested Array", [[1, 2], [3, 4]], GPU::UInt8.cast([[1, 2], [3, 4]]).to_a)
assert_eq("cast of a nested Array: shape", [2, 2], GPU::UInt8.cast([[1, 2], [3, 4]]).shape)
assert_eq("[] of nested Arrays is two-dimensional", [3, 2], GPU::SFloat[[1, 2], [3, 4], [5, 6]].shape)
assert_eq("head is flat", [0, 1, 2, 3], m23.head(4))
assert_eq("three dimensions", [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]], GPU::UInt8.new(2, 2, 3).seq.to_a)
assert_eq("four dimensions", [2, 1, 2, 2], GPU::SFloat.new(2, 1, 2, 2).shape)
assert_eq("an empty dimension", [[], [0, 3], 0], [GPU::SFloat.new(0, 3).to_a, GPU::SFloat.new(0, 3).shape, GPU::SFloat.new(0, 3).size])
assert_eq("inspect, two dimensions", "GPU::UInt8(shape=[2, 3]) [[1, 2, 3], [4, 5, 6]]",
          GPU::UInt8[[1, 2, 3], [4, 5, 6]].inspect)
assert_eq("inspect, a large image",
          "GPU::UInt8(shape=[480, 640]) [[0, 1, 2, 3, 4, 5, ...], ..., (307200 total)]",
          GPU::UInt8.new(480, 640).seq.inspect)
assert_eq("inspect, SFloat two dimensions", "GPU::SFloat(shape=[1, 2]) [[0.5, 1.5]]", GPU::SFloat[[0.5, 1.5]].inspect)
assert_raise("five dimensions -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(1, 2, 3, 4, 5) }
assert_raise("no shape -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new }
assert_raise("negative extent -> ArgumentError", ArgumentError) { GPU::SFloat.new(2, -1) }
assert_raise("a product past uint32 -> ArgumentError", ArgumentError) { GPU::UInt8.new(70_000, 70_000) }
assert_raise("ragged nested Array -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat[[1, 2], [3]] }
assert_raise("mixed nesting -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat[[1, 2], 3] }
assert_raise("deeper than the first row -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat[[1, 2], [3, [4]]] }

# ---- reshape ----
r6 = GPU::Int32.new(6).seq
assert_ints("reshape(2, 3)", [[0, 1, 2], [3, 4, 5]], r6.reshape(2, 3).to_a)
assert_ints("reshape([3, 2])", [[0, 1], [2, 3], [4, 5]], r6.reshape([3, 2]).to_a)
assert_eq("reshape(2, -1) infers an extent", [2, 3], r6.reshape(2, -1).shape)
assert_eq("reshape(nil, 2) infers an extent", [3, 2], r6.reshape(nil, 2).shape)
assert_ints("reshape back to one dimension", [0, 1, 2, 3, 4, 5], r6.reshape(2, 3).reshape(6).to_a)
assert_eq("reshape(1, 6) and (6, 1)", [[1, 6], [6, 1]], [r6.reshape(1, 6).shape, r6.reshape(6, 1).shape])
assert_true("reshape keeps the class", GPU::UInt16.new(4).reshape(2, 2).class == GPU::UInt16)
rcopy = r6.reshape(2, 3)
r6.fill(9)
assert_ints("reshape is a copy, not a view", [[0, 1, 2], [3, 4, 5]], rcopy.to_a)
assert_ints("reshape of packed UInt8", [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], GPU::UInt8.new(10).seq.reshape(2, 5).to_a)
assert_raise("reshape to another size -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(6).reshape(4, 2) }
assert_raise("reshape that does not divide -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(6).reshape(4, -1) }
assert_raise("reshape with two inferred extents -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(6).reshape(-1, -1) }
assert_raise("reshape to five dimensions -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(6).reshape(1, 1, 1, 1, 6) }
assert_raise("reshape errors are ArgumentErrors", ArgumentError) { GPU::SFloat.new(6).reshape(5) }
begin
  GPU::SFloat.new(2, 3).reshape(4, 2)
rescue => e
  assert_true("the reshape error names both shapes", e.message.include?("[2, 3]") && e.message.include?("[4, 2]"), e.message)
end

# ---- slicing ----
s45 = GPU::Int32.new(4, 5).seq        # s45[i, j] == 5 * i + j
assert_ints("a[1...3, 2..4]", [[7, 8, 9], [12, 13, 14]], s45[1...3, 2..4].to_a)
assert_ints("open end a[2.., 3..]", [[13, 14], [18, 19]], s45[2.., 3..].to_a)
assert_ints("open start a[..1, ...2]", [[0, 1], [5, 6]], s45[..1, ...2].to_a)
assert_ints("negative ends a[-2..-1, -3...-1]", [[12, 13], [17, 18]], s45[-2..-1, -3...-1].to_a)
assert_ints("true is the whole dimension", [[1], [6], [11], [16]], s45[true, 1..1].to_a)
assert_ints("an Integer drops its dimension: a row", [10, 11, 12, 13, 14], s45[2, true].to_a)
assert_ints("an Integer drops its dimension: a column", [3, 8, 13, 18], s45[true, 3].to_a)
assert_eq("the shape after an Integer index", [5], s45[-1, true].shape)
assert_ints("a negative Integer index", [15, 16, 17, 18, 19], s45[-1, true].to_a)
assert_ints("a[i, j] reads one element", 13, s45[2, 3])
assert_ints("a[-1, -1] reads the last element", 19, s45[-1, -1])
assert_eq("an element of an SFloat is a Float", 2.5, GPU::SFloat[[1.5, 2.5]][0, 1])
assert_eq("an empty range", [[2, 0], [[], []]], [s45[0...2, 3...3].shape, s45[0...2, 3...3].to_a])
assert_eq("a range that starts at the extent is empty", [0], GPU::SFloat.new(4)[4..].shape)
assert_ints("one dimension a[1..2]", [1, 2], GPU::UInt8.new(4).seq[1..2].to_a)
assert_ints("one dimension a[2]", 2, GPU::UInt8.new(4).seq[2])
assert_true("a slice keeps the class", GPU::UInt16.new(4, 4)[0..1, 0..1].class == GPU::UInt16)
s3 = GPU::UInt8.new(2, 3, 3).seq
assert_ints("three dimensions: one channel", [[1, 4, 7], [10, 13, 16]], s3[true, true, 1].to_a)
assert_ints("three dimensions: a[1, 1.., 0...2]", [[12, 13], [15, 16]], s3[1, 1.., 0...2].to_a)
scopy = s45[0..0, true]
s45.fill(0)
assert_ints("a slice is a copy, not a view", [[0, 1, 2, 3, 4]], scopy.to_a)
s45.seq
assert_raise("a range past the end -> RangeError", RangeError) { s45[0..4, true] }
assert_raise("a range that starts past the end -> RangeError", RangeError) { s45[true, 6..] }
assert_raise("a range below -extent -> RangeError", RangeError) { s45[-5..1, true] }
assert_raise("a range that ends below -extent -> RangeError", RangeError) { s45[0..-6, true] }
assert_raise("an Integer past the end -> IndexError", IndexError) { s45[4, 0] }
assert_raise("an Integer below -extent -> IndexError", IndexError) { s45[0, -6] }
assert_raise("too few indices -> IndexError", IndexError) { s45[1] }
assert_raise("too many indices -> IndexError", IndexError) { s45[1, 2, 3] }
assert_raise("a String index -> TypeError", TypeError) { s45["a", 0] }
assert_raise("a Float range -> TypeError", TypeError) { s45[0.5..1.5, 0] }

# ---- broadcasting ----
row = GPU::SFloat[1, 2, 3].reshape(1, 3)
col = GPU::SFloat[10, 20].reshape(2, 1)
assert_eq("a row plus a column is a matrix", [[11.0, 12.0, 13.0], [21.0, 22.0, 23.0]], (row + col).to_a)
assert_eq("a column minus a row", [[9.0, 8.0, 7.0], [19.0, 18.0, 17.0]], (col - row).to_a)
assert_eq("the shape of row * col", [2, 3], (row * col).shape)
bm = GPU::Int32[[1, 2, 3], [4, 5, 6]]
assert_ints("a matrix plus a one-dimensional array", [[11, 22, 33], [14, 25, 36]], (bm + GPU::Int32[10, 20, 30]).to_a)
assert_ints("a one-dimensional array minus a matrix", [[9, 18, 27], [6, 15, 24]], (GPU::Int32[10, 20, 30] - bm).to_a)
assert_ints("a matrix times a one-element array", [[2, 4, 6], [8, 10, 12]], (bm * GPU::Int32[2]).to_a)
assert_ints("a matrix plus a scalar", [[2, 3, 4], [5, 6, 7]], (bm + 1).to_a)
assert_ints("matrix and matrix", [[1, 4, 9], [16, 25, 36]], (bm * bm).to_a)
assert_ints("an image [2, 2, 3] times a per-channel [3]", [[[0, 2, 6], [0, 8, 15]], [[0, 14, 24], [0, 20, 33]]],
            (GPU::Int32.new(2, 2, 3).seq * GPU::Int32[0, 2, 3]).to_a)
assert_eq("four dimensions: [2, 1, 2, 1] + [3, 1, 2]", [2, 3, 2, 2],
          (GPU::SFloat.new(2, 1, 2, 1).seq + GPU::SFloat.new(3, 1, 2).seq).shape)
b4 = (GPU::Int32.new(2, 1, 2, 1).seq * 100 + GPU::Int32.new(3, 1, 2).seq).to_a
assert_ints("four dimensions: values", [[100, 101], [102, 103]], [b4[0][0][1], b4[0][1][1]])
assert_ints("four dimensions: the last element", 305, b4[1][2][1][1])
# A grid of 256 x 256, as Example 1 builds its frequency mask.
f = GPU::SFloat.new(256).seq
grid = f.reshape(1, 256) + f.reshape(256, 1) * 1000
assert_eq("f.reshape(1, 256) with f.reshape(256, 1)", [[256, 256], 0.0, 255.0, 3004.0, 255255.0],
          [grid.shape, grid[0, 0], grid[0, 255], grid[3, 4], grid[255, 255]])
assert_raise("[2, 3] + [2] -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 3) + GPU::SFloat.new(2) }
assert_raise("[2, 3] + [3, 2] -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 3) + GPU::SFloat.new(3, 2) }
begin
  GPU::SFloat.new(2, 3) * GPU::SFloat.new(4, 1, 2)
rescue => e
  assert_true("the broadcast error names both shapes", e.message.include?("[2, 3]") && e.message.include?("[4, 1, 2]"), e.message)
end

# ---- integer arithmetic ----
u8 = GPU::UInt8[250, 251, 5, 6, 7]     # five elements: a partial packed word
assert_ints("UInt8 + wraps", [4, 5, 15, 16, 17], (u8 + GPU::UInt8[10, 10, 10, 10, 10]).to_a)
assert_ints("UInt8 - wraps", [255, 0, 1], (GPU::UInt8[0, 1, 2] - 1).to_a)
assert_ints("UInt8 * wraps", [244, 246, 10, 12, 14], (u8 * 2).to_a)
assert_ints("UInt8 + a large Integer wraps", [38, 39, 49, 50, 51], (u8 + 300).to_a)
assert_ints("UInt16 * wraps", [65534, 4, 6], (GPU::UInt16[65535, 2, 3] * 2).to_a)
assert_ints("UInt16 + wraps", [0, 1], (GPU::UInt16[65535, 65535] + GPU::UInt16[1, 2]).to_a)
assert_ints("Int32 + wraps", [-2147483648, -2147483647], (GPU::Int32[2147483647, 2147483647] + GPU::Int32[1, 2]).to_a)
assert_ints("Int32 * wraps", [0, -2], (GPU::Int32[65536, 2147483647] * GPU::Int32[65536, 2]).to_a)
assert_ints("Int32 / rounds toward negative infinity", [-4, 3, 3, -4, -1, 0],
            (GPU::Int32[-7, 7, -7, 7, -1, 1] / GPU::Int32[2, 2, -2, -2, 2, 2]).to_a)
assert_ints("the same as Ruby's Integer#/", [-7 / 2, 7 / -2, -7 / -2], (GPU::Int32[-7, 7, -7] / GPU::Int32[2, -2, -2]).to_a)
assert_ints("Int32 / 0 is 0", [0, 0, 0], (GPU::Int32[5, -5, 0] / GPU::Int32[0, 0, 0]).to_a)
assert_ints("Int32 / scalar 0 is 0", [0, 0], (GPU::Int32[5, -5] / 0).to_a)
assert_ints("Int32 minimum / -1 wraps", [-2147483648], (GPU::Int32[-2147483648] / -1).to_a)
assert_ints("UInt8 / UInt8", [125, 83, 1, 0, 0], (u8 / GPU::UInt8[2, 3, 4, 0, 200]).to_a)
assert_ints("UInt8 / 0 is 0", [0, 0, 0, 0, 0], (u8 / 0).to_a)
assert_ints("UInt16 / scalar", [21845, 0], (GPU::UInt16[65535, 2] / 3).to_a)
assert_ints("-UInt8 wraps", [255, 0, 1], (-GPU::UInt8[1, 0, 255]).to_a)
assert_ints("-UInt16 wraps", [65535, 0], (-GPU::UInt16[1, 0]).to_a)
assert_ints("-Int32", [-1, 0, 5, -2147483648], (-GPU::Int32[1, 0, -5, -2147483648]).to_a)
assert_raise("an Integer scalar past 32 bits -> RangeError", RangeError) { GPU::Int32[1] + 2**40 }
# Packed words across workgroups: 2000 UInt8 elements are 500 words.
big = GPU::UInt8.new(2000).seq * 3 + 1
host = (0...2000).map { |i| (i * 3 + 1) % 256 }
assert_ints("UInt8 arithmetic over many packed words", host, big.to_a)
big16 = GPU::UInt16.new(1999).seq(60000) + GPU::UInt16.new(1999).seq
host16 = (0...1999).map { |i| (60000 + 2 * i) % 65536 }
assert_ints("UInt16 arithmetic over many packed words", host16, big16.to_a)

# ---- type promotion ----
def promoted(label, klass, expected, actual)
  assert_true("#{label} gives #{klass}", actual.class == klass, actual.class.to_s)
  assert_eq("#{label}: values", expected, actual.to_a)
end
promoted("UInt8 + UInt8",   GPU::UInt8,  [3, 5],        GPU::UInt8[1, 2] + GPU::UInt8[2, 3])
promoted("UInt8 + UInt16",  GPU::UInt16, [301, 302],    GPU::UInt8[1, 2] + GPU::UInt16[300, 300])
promoted("UInt16 + UInt8",  GPU::UInt16, [301, 302],    GPU::UInt16[300, 300] + GPU::UInt8[1, 2])
promoted("UInt8 + Int32",   GPU::Int32,  [-4, 100002],  GPU::UInt8[1, 2] + GPU::Int32[-5, 100000])
promoted("UInt16 - Int32",  GPU::Int32,  [-99999, 0],   GPU::UInt16[1, 2] - GPU::Int32[100000, 2])
promoted("Int32 * UInt8",   GPU::Int32,  [-10, 200000], GPU::Int32[-5, 100000] * GPU::UInt8[2, 2])
promoted("UInt8 + SFloat",  GPU::SFloat, [1.5, 2.25],   GPU::UInt8[1, 2] + GPU::SFloat[0.5, 0.25])
promoted("SFloat * UInt16", GPU::SFloat, [0.5, 1.0],    GPU::SFloat[0.5, 0.5] * GPU::UInt16[1, 2])
promoted("Int32 / SFloat",  GPU::SFloat, [-2.5, 0.5],   GPU::Int32[-5, 1] / GPU::SFloat[2, 2])
promoted("UInt8 * Integer", GPU::UInt8,  [2, 4],        GPU::UInt8[1, 2] * 2)
promoted("Int32 - Integer", GPU::Int32,  [-1, 0],       GPU::Int32[1, 2] - 2)
promoted("UInt8 * Float",   GPU::SFloat, [2.5, 5.0],    GPU::UInt8[1, 2] * 2.5)
promoted("Int32 / Float",   GPU::SFloat, [0.5, -1.0],   GPU::Int32[1, -2] / 2.0)
promoted("UInt16 + Float",  GPU::SFloat, [1.5, 65535.5], GPU::UInt16[1, 65535] + 0.5)
promoted("SFloat + Integer", GPU::SFloat, [2.5, 3.5],   GPU::SFloat[1.5, 2.5] + 1)
promoted("SFloat / Integer", GPU::SFloat, [0.5, 1.5],   GPU::SFloat[1, 3] / 2)

# ---- cast between dtypes ----
# Every dtype to every dtype, with values that every dtype holds.
DTYPES.each do |from|
  DTYPES.each do |to|
    src = from[[0, 1, 2], [200, 250, 255]]
    out = to.cast(src)
    assert_true("#{to}.cast(#{from}) gives #{to}", out.class == to, out.class.to_s)
    assert_eq("#{to}.cast(#{from}): shape and values", [[2, 3], [[0, 1, 2], [200, 250, 255]]], [out.shape, out.to_a])
  end
end
assert_ints("cast_to", [1, 2], GPU::SFloat[1.9, 2.1].cast_to(GPU::Int32).to_a)
cself = GPU::UInt8[1, 2, 3]
ccopy = GPU::UInt8.cast(cself)
cself.fill(0)
assert_ints("cast to the same dtype is a copy", [1, 2, 3], ccopy.to_a)
# float32 to integers: truncated toward zero, saturated, NaN is 0.
fsrc = GPU::SFloat[-5.5, -0.9, 0.9, 1.5, 255.7, 300.0, 70000.0, 3e9, -3e9, NAN, INF, -INF]
assert_ints("SFloat -> UInt8 saturates",  [0, 0, 0, 1, 255, 255, 255, 255, 0, 0, 255, 0], GPU::UInt8.cast(fsrc).to_a)
assert_ints("SFloat -> UInt16 saturates", [0, 0, 0, 1, 255, 300, 65535, 65535, 0, 0, 65535, 0], GPU::UInt16.cast(fsrc).to_a)
assert_ints("SFloat -> Int32 saturates",
            [-5, 0, 0, 1, 255, 300, 70000, 2147483647, -2147483648, 0, 2147483647, -2147483648],
            GPU::Int32.cast(fsrc).to_a)
# Integers to narrower integers keep the low bits.
isrc = GPU::Int32[300, -1, 255, 256, 65536, 65537, -65536, 70000]
assert_ints("Int32 -> UInt8 wraps",  [44, 255, 255, 0, 0, 1, 0, 112], GPU::UInt8.cast(isrc).to_a)
assert_ints("Int32 -> UInt16 wraps", [300, 65535, 255, 256, 0, 1, 0, 4464], GPU::UInt16.cast(isrc).to_a)
assert_ints("UInt16 -> UInt8 wraps", [44, 255, 0], GPU::UInt8.cast(GPU::UInt16[300, 255, 256]).to_a)
assert_ints("UInt16 -> Int32", [65535, 0], GPU::Int32.cast(GPU::UInt16[65535, 0]).to_a)
assert_eq("Int32 -> SFloat", [-2147483648.0, 16777216.0, -3.0], GPU::SFloat.cast(GPU::Int32[-2147483648, 16777216, -3]).to_a)
assert_raise("cast of an SComplex -> TypeError", TypeError) { GPU::SFloat.cast(GPU::SFloat.new(8).seq.rfft) }
assert_raise("cast of a String -> TypeError", TypeError) { GPU::SFloat.cast("abc") }
assert_raise("GPU::NArray.cast -> TypeError", TypeError) { GPU::NArray.cast([1, 2]) }

# ---- Example 1's path: a UInt8 [480, 640] frame to an SFloat [256, 256] ----
# The frame is written on the host, as the camera gem will. The crop and the
# cast are two dispatches in one batch, and nothing is read back in between.
frame_rows = (0...480).map { |y| (0...640).map { |x| (y * 7 + x * 13 + (x * y) % 11) % 256 } }
frame = GPU::UInt8.cast(frame_rows)
assert_eq("the frame's shape", [480, 640], frame.shape)
GPU.sync
img = GPU::SFloat.cast(frame[112...368, 192...448])
assert_true("crop and cast are two dispatches, not yet run", GPU.pending == 2, "pending = #{GPU.pending}")
assert_true("the result is an SFloat [256, 256]", img.class == GPU::SFloat && img.shape == [256, 256], img.inspect)
expected_img = (112...368).map { |y| (192...448).map { |x| frame_rows[y][x].to_f } }
assert_true("crop and cast match the host", img.to_a == expected_img)
assert_near("the sum matches the host", expected_img.flatten.sum, img.sum, 0.5)
scaled = (img / 255.0 * GPU::SFloat.new(256).fill(2.0).reshape(1, 256)).to_a
assert_near("arithmetic on the cropped image", frame_rows[112 + 7][192 + 9] / 255.0 * 2.0, scaled[7][9], 1e-5)
back = GPU::UInt8.cast(img * 2)
assert_ints("back to UInt8, saturated", (192...448).map { |x| [frame_rows[367][x] * 2, 255].min }, back[255, true].to_a)

# ---- how an output element finds its inputs ----
# Each operation runs in a pipeline made for it: its operation, the dtypes of
# its inputs, and how many dimensions the index has left once the host has
# dropped the extents of 1 and merged the dimensions that both inputs step
# through as one (rank 0: none, element i reads a[i] and b[i]). Extents that
# are powers of two are shifted by, and others divided by. These run every
# rank both ways, on a 32-bit dtype and on the packed ones, against the same
# operation on the host's nested Arrays.

# x (op) y on nested Arrays, broadcast by NumPy's rules.
def host_depth(x)
  x.is_a?(Array) ? 1 + host_depth(x[0]) : 0
end

def host_broadcast(x, y, &op)
  return op.call(x, y) unless x.is_a?(Array) || y.is_a?(Array)
  x = [x] while host_depth(x) < host_depth(y)
  y = [y] while host_depth(y) < host_depth(x)
  n = x.size > y.size ? x.size : y.size
  (0...n).map { |i| host_broadcast(x[x.size == 1 ? 0 : i], y[y.size == 1 ? 0 : i], &op) }
end

def host_slice(x, ranges)
  return x if ranges.empty?
  x[ranges[0]].map { |e| host_slice(e, ranges[1..-1]) }
end

[
  ["rank 1, a one-element operand",            [3, 5],       [1]],
  ["rank 1, a slice of a row as an operand",   [4, 8],       [1, 1]],
  ["rank 2, shifted",                          [4, 8],       [4, 1]],
  ["rank 2, shifted, the other operand",       [1, 8],       [4, 8]],
  ["rank 2, divided",                          [3, 5],       [3, 1]],
  ["rank 2, a column and a row",               [5, 1],       [1, 7]],
  ["rank 2 from three dimensions merged",      [4, 4, 2],    [4, 4, 1]],
  ["rank 2 from four dimensions merged",       [2, 3, 5, 2], [5, 1]],
  ["rank 3, shifted",                          [2, 4, 8],    [2, 1, 8]],
  ["rank 3, divided",                          [2, 3, 5],    [2, 1, 5]],
  ["rank 3, one extent a power of two",        [3, 4, 5],    [3, 1, 5]],
  ["rank 4, shifted",                          [2, 2, 4, 8], [2, 1, 4, 1]],
  ["rank 4, divided",                          [2, 3, 5, 7], [1, 3, 1, 7]],
  ["rank 4, both operands broadcast",          [2, 1, 5, 1], [3, 1, 7]],
].each do |label, sa, sb|
  [GPU::Int32, GPU::UInt8, GPU::UInt16, GPU::SFloat].each do |klass|
    x = klass.new(*sa).seq(1)
    y = klass.new(*sb).seq(3, 2)
    name = "#{klass.name.split('::').last} #{sa.inspect} and #{sb.inspect} (#{label})"
    wrap = { GPU::UInt8 => 256, GPU::UInt16 => 65536 }[klass]
    assert_eq("#{name}: -", host_broadcast(x.to_a, y.to_a) { |p, q| wrap ? (p - q) % wrap : p - q },
              (x - y).to_a)
    assert_eq("#{name}: / the other way", host_broadcast(y.to_a, x.to_a) { |p, q| klass == GPU::SFloat ? p / q : p.div(q) },
              (y / x).to_a) unless klass == GPU::SFloat
  end
end
# Two dtypes, broadcast: the Int32 operand is read where the UInt8 one says.
assert_ints("UInt8 [3, 5] * Int32 [5]", host_broadcast((0...15).each_slice(5).to_a, [1000, 2000, 3000, 4000, 5000]) { |p, q| p * q },
            (GPU::UInt8.new(3, 5).seq * GPU::Int32[1000, 2000, 3000, 4000, 5000]).to_a)

[
  ["rank 1, one dimension",                  [40],          [3...40]],
  ["rank 1, whole rows",                     [6, 10],       [1...5, true]],
  ["rank 1, a column",                       [6, 10],       [true, 3..3]],
  ["rank 2, shifted",                        [6, 10],       [1...5, 1...9]],
  ["rank 2, divided",                        [6, 10],       [1...5, 2...9]],
  ["rank 2 from three dimensions",           [4, 6, 10],    [1...3, 2...5, true]],
  ["rank 3, shifted",                        [4, 6, 10],    [0...2, 1...5, 2...10]],
  ["rank 3, divided",                        [4, 6, 10],    [1...3, 2...5, 3...8]],
  ["rank 4, shifted",                        [3, 4, 5, 6],  [1..2, 1..2, 0..3, 1..4]],
  ["rank 4, divided",                        [3, 4, 5, 6],  [0..2, 1..3, 1..3, 2..4]],
].each do |label, shape, ranges|
  [GPU::Int32, GPU::UInt8, GPU::UInt16, GPU::SFloat].each do |klass|
    x = klass.new(*shape).seq
    host_ranges = ranges.each_with_index.map { |r, d| r == true ? (0...shape[d]) : r }
    assert_eq("#{klass.name.split('::').last} #{shape.inspect}#{ranges.inspect} (#{label})",
              host_slice(x.to_a, host_ranges), x[*ranges].to_a)
  end
end

# The same operation on other dtypes, or after another operation, is another
# pipeline: each is made at its first use, also in the middle of a batch.
GPU.sync
mixed = GPU::Int32.new(6).seq
chain = ((mixed + 1) * GPU::UInt8.new(6).seq - GPU::UInt16.new(6).fill(2)) / 2.0
assert_true("pipelines made while a batch is recorded", GPU.pending == 4, "pending = #{GPU.pending}")
assert_eq("and the batch gives the values", [-1.0, 0.0, 2.0, 5.0, 9.0, 14.0], chain.to_a)

# Which operations share a pipeline (README, "How it works"). The count is
# the runtime's, read through its test bindings, so this runs only in a build
# that has mruby-gpu-runtime's test/capi gem.
if Object.const_defined?(:GPURuntimeTest) && GPURuntimeTest.respond_to?(:pipeline_count)
  made = lambda do |&block|
    GPU.sync
    before = GPURuntimeTest.pipeline_count
    block.call
    GPU.sync
    GPURuntimeTest.pipeline_count - before
  end
  share = GPU::SFloat.new(8, 8).seq
  made.call { share * 2; share[0...4, 0...4]; share[0...3, 0...3]; share + share[0...1, true] }
  assert_eq("an operation done again makes no pipeline", 0, made.call { share * 2 })
  assert_eq("a * 2 and a * 3 share a pipeline", 0, made.call { share * 3 })
  assert_eq("an array of another shape shares it too", 0, made.call { GPU::SFloat.new(3, 5, 7).seq * 4 })
  assert_eq("slices of power-of-two extents share a pipeline", 0, made.call { share[0...2, 4...8] })
  assert_eq("and so do slices of other extents", 0, made.call { share[1...7, 2...5] })
  assert_eq("a broadcast of another size shares one", 0,
            made.call { GPU::SFloat.new(16, 16).seq + GPU::SFloat.new(1, 16).seq })
  # No test above multiplies two UInt16 arrays with broadcasting.
  fresh = made.call { GPU::UInt16.new(4, 4).seq * GPU::UInt16.new(4, 1).seq }
  assert_eq("an operation on dtypes not used before makes one", 1, fresh)
end

# ---- labels: GPU.profile names each operation ----
if GPU.respond_to?(:profile)
  pa = GPU::Int32[[1, 2], [3, 4]]
  prof = GPU.profile do
    (-((pa + pa - 1) * 2 / 3)).reshape(4)[1..2].cast_to(GPU::SFloat).sum
  end
  assert_eq("every dispatch is labelled with its operation",
            ["add", "sub", "mul", "div", "neg", "reshape", "slice", "cast", "sum"],
            prof.dispatches.map { |d| d[:label] })
end

# ---- rfft stays one-dimensional ----
assert_raise("rfft of a two-dimensional array -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4, 4).rfft }
begin
  GPU::SFloat.new(4, 4).rfft
rescue => e
  assert_true("the rfft error points to fft2", e.message.include?("fft2"), e.message)
end
assert_raise("rfft of an integer array -> NoMethodError", NoMethodError) { GPU::Int32.new(8).rfft }
spec8 = GPU::SFloat.new(8).seq.rfft
assert_eq("the spectrum of rfft is one-dimensional", [[8], 1, 8], [spec8.shape, spec8.ndim, spec8.size])
assert_raise("SComplex#reshape -> NoMethodError", NoMethodError) { spec8.reshape(2, 4) }
assert_raise("SComplex#[] -> NoMethodError", NoMethodError) { spec8[0] }
# The core refuses them too, so that a copy whose last dimension is no longer
# the (re, im) pair is never marked complex. Only NArray's own methods reach
# it, as another gem's binding would.
assert_raise("NArray#reshape of an SComplex -> TypeError", TypeError) do
  GPU::NArray.instance_method(:reshape).bind(spec8).call(16)
end
assert_raise("NArray#[] of an SComplex -> TypeError", TypeError) do
  GPU::NArray.instance_method(:[]).bind(spec8).call(true, 0)
end

# ---- complex arrays ----
# A complex array of shape S is a float32 buffer of shape S + [2]; the class
# shows S.
c8 = GPU::SFloat.new(8).seq.rfft
assert_eq("a spectrum counts complex elements", [[8], 1, 8, 8], [c8.shape, c8.ndim, c8.size, c8.length])
assert_true("to_a gives [re, im] pairs", c8.to_a.size == 8 && c8.to_a.all? { |e| e.is_a?(Array) && e.size == 2 })
assert_eq("head gives pairs", [[28.0, 0.0], [-4.0, 4.0]], [c8.head(1)[0], c8.to_a[2].map { |v| v.round }])
cc = GPU::SComplex.cast([[[1, 2], [3, -4]], [[5, 6], [7, 8]]])
assert_eq("SComplex.cast of nested pairs", [[2, 2], 2, 4], [cc.shape, cc.ndim, cc.size])
assert_eq("SComplex to_a round trip", [[[1.0, 2.0], [3.0, -4.0]], [[5.0, 6.0], [7.0, 8.0]]], cc.to_a)
assert_eq("SComplex inspect, one dimension",
          "GPU::SComplex(shape=[2]) [(1.0+2.0i), (3.0-4.0i)]", GPU::SComplex.cast([[1, 2], [3, -4]]).inspect)
assert_eq("SComplex inspect, two dimensions",
          "GPU::SComplex(shape=[2, 2]) [[(1.0+2.0i), (3.0-4.0i)], ..., (4 total)]", cc.inspect)
assert_eq("real", [[1.0, 3.0], [5.0, 7.0]], cc.real.to_a)
assert_true("real is an SFloat of the same shape", cc.real.class == GPU::SFloat && cc.real.shape == [2, 2])
assert_eq("real of a one-dimensional spectrum", [1.0, 3.0], GPU::SComplex.cast([[1, 2], [3, -4]]).real.to_a)
assert_raise("SComplex.cast of a flat Array -> GPU::ShapeError", GPU::ShapeError) { GPU::SComplex.cast([1, 2, 3, 4]) }
assert_raise("SComplex.cast of triples -> GPU::ShapeError", GPU::ShapeError) { GPU::SComplex.cast([[1, 2, 3]]) }
assert_raise("SComplex.cast of an SFloat -> TypeError", TypeError) { GPU::SComplex.cast(GPU::SFloat[1, 2]) }
assert_raise("SComplex#fill -> NoMethodError", NoMethodError) { cc.fill(0) }

# Complex arithmetic: + - * / between complex arrays, real arrays and numbers,
# as NumPy does it for complex64 (narray#15). A real operand is (x, 0).
assert_eq("complex * number", [[[2.0, 4.0], [6.0, -8.0]], [[10.0, 12.0], [14.0, 16.0]]], (cc * 2).to_a)
assert_eq("complex / number", [[[0.5, 1.0], [1.5, -2.0]], [[2.5, 3.0], [3.5, 4.0]]], (cc / 2).to_a)
assert_eq("-complex", [[[-1.0, -2.0], [-3.0, 4.0]], [[-5.0, -6.0], [-7.0, -8.0]]], (-cc).to_a)
assert_eq("complex * real array", [[[1.0, 2.0], [0.0, -0.0]], [[10.0, 12.0], [21.0, 24.0]]],
          (cc * GPU::SFloat[[1, 0], [2, 3]]).to_a)
assert_eq("complex * a real row broadcasts", [[[10.0, 20.0], [300.0, -400.0]], [[50.0, 60.0], [700.0, 800.0]]],
          (cc * GPU::SFloat[10, 100]).to_a)
assert_eq("complex * a real column broadcasts", [[[10.0, 20.0], [30.0, -40.0]], [[500.0, 600.0], [700.0, 800.0]]],
          (cc * GPU::SFloat[10, 100].reshape(2, 1)).to_a)
assert_eq("real array * complex", [[[10.0, 20.0], [300.0, -400.0]], [[50.0, 60.0], [700.0, 800.0]]],
          (GPU::SFloat[10, 100] * cc).to_a)
assert_eq("complex * an integer array", [[[2.0, 4.0], [6.0, -8.0]], [[10.0, 12.0], [14.0, 16.0]]], (cc * GPU::UInt8[2, 2]).to_a)
assert_eq("complex / real array", [[[0.5, 1.0], [0.75, -1.0]], [[2.5, 3.0], [1.75, 2.0]]], (cc / GPU::SFloat[2, 4]).to_a)
assert_eq("complex + complex", [[[2.0, 4.0], [6.0, -8.0]], [[10.0, 12.0], [14.0, 16.0]]], (cc + cc).to_a)
assert_eq("complex - complex", [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], (cc - cc).to_a)
assert_eq("complex + a complex row broadcasts", [[[2.0, 4.0], [6.0, -8.0]], [[6.0, 8.0], [10.0, 4.0]]],
          (cc + GPU::SComplex.cast([[1, 2], [3, -4]])).to_a)
# The divisors below make Smith's division exact: 1 + i, 2 - 2i, 2i.
w2 = GPU::SComplex.cast([[1, 1], [2, -2]])
assert_eq("complex * complex", [[[-3.0, 4.0], [-7.0, -24.0]], [[-11.0, 60.0], [-15.0, 112.0]]], (cc * cc).to_a)
assert_eq("complex * its conjugate is real, to the last bit", [[[5.0, 0.0], [25.0, 0.0]], [[61.0, 0.0], [113.0, 0.0]]],
          (cc * cc.conj).to_a)
assert_eq("complex * a complex of one element broadcasts", [[[-2.0, 1.0], [4.0, 3.0]], [[-6.0, 5.0], [-8.0, 7.0]]],
          (cc * GPU::SComplex.cast([[0, 1]])).to_a)
assert_eq("complex / complex", [[[1.5, 0.5], [1.75, -0.25]], [[5.5, 0.5], [-0.25, 3.75]]], (cc / w2).to_a)
assert_eq("complex / a complex of 2i", [[[1.0, -0.5], [-2.0, -1.5]], [[3.0, -2.5], [4.0, -3.5]]],
          (cc / GPU::SComplex.cast([[0, 2]])).to_a)
assert_eq("complex + number", [[[2.0, 2.0], [4.0, -4.0]], [[6.0, 6.0], [8.0, 8.0]]], (cc + 1).to_a)
assert_eq("complex - number", [[[-0.5, 2.0], [1.5, -4.0]], [[3.5, 6.0], [5.5, 8.0]]], (cc - 1.5).to_a)
assert_eq("complex + real array", [[[2.0, 2.0], [5.0, -4.0]], [[6.0, 6.0], [9.0, 8.0]]], (cc + GPU::SFloat[1, 2]).to_a)
assert_eq("real array + complex", [[[2.0, 2.0], [5.0, -4.0]], [[6.0, 6.0], [9.0, 8.0]]], (GPU::SFloat[1, 2] + cc).to_a)
assert_eq("real array - complex", [[[9.0, -2.0], [17.0, 4.0]], [[5.0, -6.0], [13.0, -8.0]]], (GPU::SFloat[10, 20] - cc).to_a)
assert_eq("complex - an integer column", [[[0.0, 2.0], [2.0, -4.0]], [[2.0, 6.0], [4.0, 8.0]]],
          (cc - GPU::Int32[[1], [3]]).to_a)
assert_eq("real array / complex", [[1.0, -1.0], [1.0, 1.0]], (GPU::SFloat[2, 4] / w2).to_a)
assert_eq("integer array / complex", [[1.0, -1.0], [1.0, 1.0]], (GPU::UInt16[2, 4] / w2).to_a)
assert_eq("a complex column * a complex row: [2, 1] and [2] make [2, 2]",
          [[[-1.0, 3.0], [5.0, 0.0]], [[1.0, 5.0], [7.0, -4.0]]],
          (GPU::SComplex.cast([[[1, 2]], [[3, 2]]]) * GPU::SComplex.cast([[1, 1], [1, -2]])).to_a)
# Three dimensions, broadcast on both sides: [2, 1, 3] * [4, 1] is [2, 4, 3].
z3 = GPU::SComplex.cast([[[[1, 0], [0, 1], [1, 1]]], [[[2, 0], [0, 2], [2, -2]]]])
w3 = GPU::SComplex.cast([[[1, 0]], [[0, 1]], [[-1, 0]], [[1, -1]]])
cmul = lambda { |p, q| [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]] }
want3 = z3.to_a.map { |plane| w3.to_a.map { |wr| plane[0].map { |e| cmul.call(e, wr[0]) } } }
assert_eq("[2, 1, 3] * [4, 1] complex", [[2, 4, 3], want3], [(z3 * w3).shape, (z3 * w3).to_a])
[cc * 2, cc * GPU::SFloat[1, 2], GPU::SFloat[1, 2] * cc, cc + cc, -cc, cc * cc, cc / w2, cc + 1, cc - 1.5, cc / 2.5,
 cc + GPU::SFloat[1, 2], GPU::SFloat[1, 2] + cc, GPU::SFloat[1, 2] - cc, GPU::SFloat[2, 4] / cc, GPU::UInt8[1, 2] / cc,
 cc.conj].each_with_index do |r, i|
  assert_true("complex arithmetic gives an SComplex (#{i})", r.class == GPU::SComplex && r.shape == [2, 2], r.inspect)
end
class TestImage < GPU::SFloat; end
timg = TestImage.cast([1, 2])
assert_eq("a subclass of SFloat with a complex array gives an SComplex", [GPU::SComplex] * 3,
          [(timg + cc).class, (cc - timg).class, (timg / cc).class])
assert_raise("complex * a real array that does not broadcast -> GPU::ShapeError", GPU::ShapeError) { cc * GPU::SFloat[1, 2, 3] }
begin
  cc * GPU::SFloat[1, 2, 3]
rescue => e
  assert_true("the error shows the complex shape, not the buffer's", e.message.include?("[2, 2]") && e.message.include?("[3]"), e.message)
end
assert_raise("complex / a complex that does not broadcast -> GPU::ShapeError", GPU::ShapeError) { cc / GPU::SComplex.cast([[1, 0]] * 3) }
begin
  GPU::SFloat[1, 2, 3] + cc
rescue => e
  assert_true("so does the error of complex arithmetic", e.message == "shapes [3] and [2, 2] do not broadcast (add)", e.message)
end
r4 = GPU::SFloat.new(1, 1, 2, 2).fill(1)
assert_raise("complex + a real array of four dimensions -> GPU::ShapeError", GPU::ShapeError) { cc + r4 }
assert_raise("a real array of four dimensions / complex -> GPU::ShapeError", GPU::ShapeError) { r4 / cc }
assert_raise("complex * a real array of four dimensions -> GPU::ShapeError", GPU::ShapeError) { cc * r4 }
begin
  r4 / cc
rescue => e
  assert_true("the error says that a complex array has at most 3 dimensions", e.message.include?("at most 3"), e.message)
end
assert_raise("complex + a String -> TypeError", TypeError) { cc + "1" }

# conj, imag, abs. conj keeps the class; imag and abs are SFloats, as real is.
assert_eq("conj", [[[1.0, -2.0], [3.0, 4.0]], [[5.0, -6.0], [7.0, -8.0]]], cc.conj.to_a)
assert_eq("conjugate is conj", cc.conj.to_a, cc.conjugate.to_a)
assert_eq("imag", [[2.0, -4.0], [6.0, 8.0]], cc.imag.to_a)
assert_true("imag is an SFloat of the same shape", cc.imag.class == GPU::SFloat && cc.imag.shape == [2, 2])
assert_eq("imag of a one-dimensional spectrum", [2.0, -4.0], GPU::SComplex.cast([[1, 2], [3, -4]]).imag.to_a)
ab = cc.abs
assert_true("abs is an SFloat of the same shape", ab.class == GPU::SFloat && ab.shape == [2, 2], ab.inspect)
assert_ary("abs", [Math.sqrt(5), 5.0, Math.sqrt(61), Math.sqrt(113)], ab.to_a.flatten, 1e-5)
c3 = GPU::SComplex.cast([[[[3, 4]], [[0, -2]]], [[[-5, 12]], [[0, 0]]]])
assert_eq("conj, imag and abs keep three dimensions", [[2, 2, 1], [2, 2, 1], [2, 2, 1]], [c3.conj.shape, c3.imag.shape, c3.abs.shape])
assert_ary("abs of three dimensions", [5.0, 2.0, 13.0, 0.0], c3.abs.to_a.flatten, 1e-5)
# hypot: no overflow or underflow of re^2 + im^2.
big = GPU::SComplex.cast([[3e30, 4e30], [3e-30, -4e-30]]).abs.to_a
assert_true("abs of 3e30 + 4e30i is 5e30, and of 3e-30 - 4e-30i 5e-30",
            (big[0] / 5e30 - 1).abs < 1e-6 && (big[1] / 5e-30 - 1).abs < 1e-6, big.inspect)
assert_true("abs of an infinite part is inf, next to NaN too",
            GPU::SComplex.cast([[INF, NAN], [NAN, -INF], [1, NAN]]).abs.to_a.map { |v| v.to_s } == ["Infinity", "Infinity", "NaN"])
if GPU.respond_to?(:profile)
  prof_c = GPU.profile { ((cc * cc.conj) / cc.abs + 1).imag.to_a }
  assert_eq("complex arithmetic is labelled with its operation", ["conj", "mul", "abs", "div", "add", "imag"],
            prof_c.dispatches.map { |d| d[:label] })
end
# One pipeline per operation and dtypes, as for real arrays.
if Object.const_defined?(:GPURuntimeTest) && GPURuntimeTest.respond_to?(:pipeline_count)
  GPU.sync
  (cc * cc).to_a; (cc / cc.abs).to_a; cc.conj.to_a; (cc - GPU::SFloat[1, 2]).to_a
  before = GPURuntimeTest.pipeline_count
  (c3 * c3).to_a; (c3 / c3.abs).to_a; c3.conj.to_a; (GPU::SComplex.cast([[1, 1]] * 4) - GPU::SFloat.new(4, 1).seq).to_a
  assert_eq("complex arithmetic on other shapes makes no pipeline", 0, GPURuntimeTest.pipeline_count - before)
end

# ---- fft2 / ifft2 / fftfreq against NumPy ----
# test/fixtures/fft_numpy.txt holds small cases from tools/fft_reference.py:
# NumPy's results in double precision for float32 inputs. The tolerance is
# the documented one: every element within 1e-5 of the reference, relative to
# the root mean square of the reference's magnitudes.
FFT_TOL = 1e-5

# name => { "rows" => r, "cols" => c, key => rows of Floats }
def read_fixture(path)
  cases = {}
  cur = nil
  File.read(path).each_line do |l|
    w = l.split(" ")
    next if w.empty? || w[0] == "#"
    if w[0] == "case"
      cur = cases[w[1]] = { "rows" => w[2].to_i, "cols" => w[3].to_i }
    else
      (cur[w[0]] ||= []) << w[1..-1].map { |v| v.to_f }
    end
  end
  cases
end

# Rows of interleaved (re, im) -> rows of [re, im] pairs, as SComplex.cast takes.
def pairs(rows)
  rows.map { |r| (0...r.size / 2).map { |i| [r[2 * i], r[2 * i + 1]] } }
end

# The largest distance between `got` and `want`, divided by the root mean
# square of `want`. `parts` is 2 for complex data (rows of interleaved floats).
def rel_error(got, want, parts)
  g = got.flatten
  w = want.flatten
  return 1.0 / 0.0 if g.size != w.size
  max_err = 0.0
  sq = 0.0
  i = 0
  while i < w.size
    e = 0.0
    parts.times do |k|
      e += (g[i + k] - w[i + k])**2
      sq += w[i + k]**2
    end
    max_err = e if e > max_err
    i += parts
  end
  rms = Math.sqrt(sq / (w.size / parts))
  Math.sqrt(max_err) / (rms > 0.0 ? rms : 1.0)
end

def assert_close(label, got, want, parts, tol = FFT_TOL)
  err = rel_error(got, want, parts)
  err <= tol ? ok(label) : ng(label, "relative error #{err} > #{tol}")
end

fixture = "test/fixtures/fft_numpy.txt"
if Object.const_defined?(:File) && File.exist?(fixture)
  read_fixture(fixture).each do |name, c|
    if name.start_with?("fft2_real")
      x = GPU::SFloat.cast(c["in"])
      assert_eq("#{name}: the shape of fft2", [c["rows"], c["cols"]], x.fft2.shape)
      assert_close("#{name}: fft2 matches NumPy", x.fft2.to_a, c["fft2"], 2)
      assert_close("#{name}: ifft2 matches NumPy", x.ifft2.to_a, c["ifft2"], 2)
      assert_close("#{name}: ifft2(fft2(x)).real is x", x.fft2.ifft2.real.to_a, c["in"], 1)
    elsif name.start_with?("fft2_complex")
      z = GPU::SComplex.cast(pairs(c["in"]))
      assert_close("#{name}: fft2 matches NumPy", z.fft2.to_a, c["fft2"], 2)
      assert_close("#{name}: ifft2 matches NumPy", z.ifft2.to_a, c["ifft2"], 2)
      assert_close("#{name}: fft2(ifft2(z)) is z", z.ifft2.fft2.to_a, c["in"], 2)
    elsif name.start_with?("example1")
      img = GPU::SFloat.cast(c["in"])
      mask = GPU::SFloat.cast(c["mask"])
      assert_close("#{name}: ifft2(fft2(img) * mask).real matches NumPy", (img.fft2 * mask).ifft2.real.to_a, c["out"], 1)
    elsif name.start_with?("fft_real")
      assert_close("#{name}: rfft matches numpy.fft.fft", GPU::SFloat.cast(c["in"][0]).rfft.to_a, c["fft"], 2)
    elsif name.start_with?("fftfreq")
      n = c["cols"]
      d = c["d"][0][0]
      f = d == 1.0 ? GPU::SFloat.fftfreq(n) : GPU::SFloat.fftfreq(n, d)
      assert_true("#{name}: an SFloat of shape [#{n}]", f.class == GPU::SFloat && f.shape == [n], f.inspect)
      # float32 holds each frequency to within 6e-8 of its value.
      worst = (0...n).map { |i| (f.to_a[i] - c["freq"][0][i]).abs / [c["freq"][0][i].abs, 1e-30].max }.max
      assert_true("#{name}: matches numpy.fft.fftfreq", n == 1 ? f.to_a == [0.0] : worst <= 1e-7, "relative error #{worst}")
    else
      ng(name, "the test has no branch for this case")
    end
  end
else
  puts "SKIP the NumPy comparison: #{fixture} cannot be read (run from the gem's root, with mruby-io)"
end

# ---- complex arithmetic against NumPy ----
# test/fixtures/complex_numpy.txt holds cases from tools/complex_reference.py:
# NumPy's complex64 results for the same float32 inputs. Where a case gives a
# scale, each part of each element may differ from NumPy's by COMPLEX_TOL
# times it: the size of the exact result that the rounding is relative to
# (|a| |b| for a product, |a| / |b| for a quotient). NumPy itself is within
# 1.8e-7 of it. Where a case gives none, the result must be NumPy's to the
# bit, NaN, infinities and the signs of zeros included.
COMPLEX_TOL = 1e-6

def fixture_number(v)
  case v
  when "nan"  then NAN
  when "inf"  then INF
  when "-inf" then -INF
  else v.to_f
  end
end

# name => { "op" => op, key => [kind, shape, values] }, the values flat (a
# complex array's interleaved), or [kind, nil, value] for a number.
def read_complex_fixture(path)
  cases = {}
  cur = nil
  File.read(path).each_line do |l|
    w = l.split(" ")
    next if w.empty? || w[0] == "#"
    if w[0] == "case"
      cur = cases[w[1]] = { "op" => w[2] }
    elsif w[1] == "float" || w[1] == "int"
      cur[w[0]] = [w[1], nil, w[1] == "int" ? w[2].to_i : fixture_number(w[2])]
    elsif w[0] == "scale"
      cur["scale"] = ["f64", w[1].split("x").map { |d| d.to_i }, w[2..-1].map { |v| fixture_number(v) }]
    else
      ints = w[1] == "u8" || w[1] == "i32"
      cur[w[0]] = [w[1], w[2].split("x").map { |d| d.to_i }, w[3..-1].map { |v| ints ? v.to_i : fixture_number(v) }]
    end
  end
  cases
end

# A fixture's operand: an array of its class, or the number.
def fixture_operand(entry)
  kind, shape, flat = entry
  return flat if shape.nil?
  vals = kind == "c64" ? (0...flat.size / 2).map { |i| [flat[2 * i], flat[2 * i + 1]] } : flat
  nest = lambda { |v, dims| dims.size == 1 ? v : v.each_slice(v.size / dims[0]).map { |s| nest.call(s, dims[1..-1]) } }
  { "c64" => GPU::SComplex, "f32" => GPU::SFloat, "u8" => GPU::UInt8, "i32" => GPU::Int32 }[kind].cast(nest.call(vals, shape))
end

# A Float that == compares to the bit, but NaN equal to NaN: NaN as "nan", and
# a zero with its sign.
def exact_key(v)
  return "nan" if v.nan?
  return (1.0 / v > 0 ? "+0" : "-0") if v == 0
  v
end

cfix = "test/fixtures/complex_numpy.txt"
if Object.const_defined?(:File) && File.exist?(cfix)
  read_complex_fixture(cfix).each do |name, c|
    wkind, wshape, wflat = c["want"]
    a = fixture_operand(c["a"])
    b = c["b"] && fixture_operand(c["b"])
    if c["op"] == "example2"
      # Example 2: the phase correlation of a frame and the frame moved.
      cross = a.fft2 * b.fft2.conj
      r = (cross / cross.abs).ifft2.real
      flat = r.to_a.flatten
      worst = (0...flat.size).map { |i| (flat[i] - wflat[i]).abs }.max
      assert_true("#{name}: ifft2(F * conj(G) / abs(F * conj(G))).real matches NumPy", worst <= 1e-4, "largest difference #{worst}")
      assert_eq("#{name}: its peak is where NumPy's argmax is", c["peak"][2], flat.index(flat.max))
      assert_eq("#{name}: argmax finds it, and unravel_index its row and column",
                [c["peak"][2], [c["peak"][2] / 16, c["peak"][2] % 16]], [r.argmax, GPU.unravel_index(r.argmax, r.shape)])
      next
    end
    got = case c["op"]
          when "add"  then a + b
          when "sub"  then a - b
          when "mul"  then a * b
          when "div"  then a / b
          when "conj" then a.conj
          when "imag" then a.imag
          when "abs"  then a.abs
          end
    want_class = wkind == "c64" ? GPU::SComplex : GPU::SFloat
    assert_true("#{name}: a #{want_class} of shape #{wshape.inspect}", got.class == want_class && got.shape == wshape, got.inspect)
    g = got.to_a.flatten
    if c["scale"]
      scale = c["scale"][2]
      parts = wkind == "c64" ? 2 : 1
      worst = 0.0
      g.each_index do |i|
        sc = scale[i / parts]
        e = sc > 0 ? (g[i] - wflat[i]).abs / sc : (g[i] == wflat[i] ? 0.0 : INF)
        worst = e if e > worst || e.nan?
      end
      assert_true("#{name}: matches NumPy", g.size == wflat.size && worst <= COMPLEX_TOL, "error #{worst} of the scale")
    else
      # The fixture's text read as float32: mruby's String#to_f can be a few
      # units of a double off, which the float32 rounds away.
      want32 = GPU::SFloat.cast(wflat).to_a
      assert_eq("#{name}: matches NumPy to the bit", want32.map { |v| exact_key(v) }, g.map { |v| exact_key(v) })
    end
  end
else
  puts "SKIP the NumPy comparison of complex arithmetic: #{cfix} cannot be read (run from the gem's root, with mruby-io)"
end

# fftfreq without the fixture: even and odd n, by NumPy's definition.
assert_ary("fftfreq(8)", [0.0, 0.125, 0.25, 0.375, -0.5, -0.375, -0.25, -0.125], GPU::SFloat.fftfreq(8).to_a, 1e-7)
assert_ary("fftfreq(5)", [0.0, 0.2, 0.4, -0.4, -0.2], GPU::SFloat.fftfreq(5).to_a, 1e-7)
assert_ary("fftfreq(4, 0.25)", [0.0, 1.0, -2.0, -1.0], GPU::SFloat.fftfreq(4, 0.25).to_a, 1e-7)
assert_eq("fftfreq(256).reshape(256, 1)", [256, 1], GPU::SFloat.fftfreq(256).reshape(256, 1).shape)
assert_raise("fftfreq(0) -> ArgumentError", ArgumentError) { GPU::SFloat.fftfreq(0) }
# GPU.fftfreq is the same function, as the grant's example writes it.
gf = GPU.fftfreq(8)
assert_true("GPU.fftfreq gives an SFloat", gf.class == GPU::SFloat && gf.shape == [8], gf.inspect)
assert_eq("GPU.fftfreq(8) is GPU::SFloat.fftfreq(8)", GPU::SFloat.fftfreq(8).to_a, gf.to_a)
assert_eq("GPU.fftfreq(7, 0.5) is GPU::SFloat.fftfreq(7, 0.5)", GPU::SFloat.fftfreq(7, 0.5).to_a, GPU.fftfreq(7, 0.5).to_a)
assert_eq("GPU.fftfreq(256).reshape(1, 256)", [1, 256], GPU.fftfreq(256).reshape(1, 256).shape)
assert_raise("GPU.fftfreq(0) -> ArgumentError", ArgumentError) { GPU.fftfreq(0) }
assert_raise("GPU.fftfreq without n -> ArgumentError", ArgumentError) { GPU.fftfreq }
assert_raise("fftfreq is SFloat's", NoMethodError) { GPU::Int32.fftfreq(8) }

# Known spectra. A constant has only the first bin; one point has every bin.
k48 = GPU::SFloat.new(4, 8).fill(2.0).fft2.to_a
assert_near("fft2 of a constant: the first bin is the sum", 64.0, k48[0][0][0])
assert_true("fft2 of a constant: every other bin is 0", k48.flatten.map { |v| v.abs }.sum < 64.0 + 1e-4)
delta = GPU::SFloat.zeros(4, 4) + GPU::SFloat[1, 0, 0, 0].reshape(4, 1) * GPU::SFloat[1, 0, 0, 0]
assert_eq("fft2 of one point is all ones", [[[1.0, 0.0]] * 4] * 4, delta.fft2.to_a)
assert_eq("a [1, 1] array is its own transform", [[[5.0, 0.0]]], GPU::SFloat[[5]].fft2.to_a)
assert_eq("ifft2 of a real array", [[[2.5, 0.0], [-0.5, 0.0]], [[-1.0, 0.0], [0.0, 0.0]]], GPU::SFloat[[1, 2], [3, 4]].ifft2.to_a)

# ---- 256 x 256, the size of Example 1 ----
N2 = 256
# A plane wave of 3 cycles across and 5 down, on a constant.
wave = (0...N2).map { |y| (0...N2).map { |x| 10.0 + Math.cos(2 * PI * (3 * x + 5 * y) / N2) } }
gwave = GPU::SFloat.cast(wave)
GPU.sync
wspec = gwave.fft2
assert_true("fft2 of 256 x 256 is 9 dispatches in one batch", GPU.pending == 9, "pending = #{GPU.pending}")
assert_eq("its shape", [N2, N2], wspec.shape)
wrows = wspec.to_a
assert_near("the constant lands in bin [0, 0]", 10.0 * N2 * N2, wrows[0][0][0], 1.0)
assert_near("the wave lands in bin [5, 3]", N2 * N2 / 2.0, wrows[5][3][0], 1.0)
assert_near("and in its mirror [251, 253]", N2 * N2 / 2.0, wrows[251][253][0], 1.0)
assert_near("and nowhere else", 0.0, wrows[3][5][0].abs + wrows[5][3][1].abs + wrows[128][128][0].abs, 1.0)
assert_close("ifft2(fft2(x)).real is x on 256 x 256", wspec.ifft2.real.to_a, wave, 1)
noise = (0...N2).map { |y| (0...N2).map { |x| ((x * 31 + y * 17 + (x * y) % 13) % 256).to_f } }
assert_close("the round trip of camera-like values", GPU::SFloat.cast(noise).fft2.ifft2.real.to_a, noise, 1)

# Example 1: ifft2(fft2(img) * mask).real, with a low-pass mask from fftfreq.
# The image is a constant, a slow wave across (4 cycles) and a fast wave down
# (100 cycles). The mask keeps frequencies below 0.1, so the fast wave goes.
img1 = GPU::SFloat.cast((0...N2).map { |y| (0...N2).map { |x|
  100.0 + 50.0 * Math.cos(2 * PI * 4 * x / N2) + 20.0 * Math.cos(2 * PI * 100 * y / N2) } })
fy = GPU::SFloat.fftfreq(N2).reshape(N2, 1)
fx = GPU::SFloat.fftfreq(N2).reshape(1, N2)
r2 = (fy * fy + fx * fx).to_a                 # GPU.fuse will build the mask on the GPU
mask1 = GPU::SFloat.cast(r2.map { |row| row.map { |v| v < 0.1 * 0.1 ? 1.0 : 0.0 } })
GPU.sync
out1 = (img1.fft2 * mask1).ifft2.real
assert_true("Example 1 is 20 dispatches in one batch", GPU.pending == 20, "pending = #{GPU.pending}")
assert_true("its result is an SFloat [256, 256]", out1.class == GPU::SFloat && out1.shape == [N2, N2], out1.inspect)
expected1 = (0...N2).map { |y| (0...N2).map { |x| 100.0 + 50.0 * Math.cos(2 * PI * 4 * x / N2) } }
assert_close("Example 1 keeps the slow wave and drops the fast one", out1.to_a, expected1, 1)

# The grant's example, without the camera and the colormap: the frame is an
# SFloat [480, 640] made on the host, as GPU::SFloat.cast(cam.read_gray)
# would give, and the mask is built by broadcasting where the example uses
# GPU.fuse (mruby-gpu-kernel):
#
#   img = GPU::SFloat.cast(cam.read_gray)[112...368, 192...448]
#   f   = GPU.fftfreq(256)
#   low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
#   out = (img.fft2 * low.(f.reshape(1, 256), f.reshape(256, 1))).ifft2.real
#
# Inside the crop, column x and row y of the frame are (x - 192) and
# (y - 112). There the frame is a constant, a slow wave across (6 cycles in
# 256, frequency 0.023), a slow diagonal wave (3 across, 4 down: 0.020) and
# a fast wave down (60 cycles: 0.23). x * x + y * y < 0.01 keeps frequencies
# below 0.1, so only the fast wave goes.
slow = lambda { |x, y| 120.0 + 40.0 * Math.cos(2 * PI * 6 * (x - 192) / N2) +
                       25.0 * Math.sin(2 * PI * (3 * (x - 192) + 4 * (y - 112)) / N2) }
frame_f = GPU::SFloat.cast((0...480).map { |y| (0...640).map { |x|
  slow.call(x, y) + 30.0 * Math.cos(2 * PI * 60 * (y - 112) / N2) } })
assert_eq("the frame is an SFloat [480, 640]", [GPU::SFloat, [480, 640]], [frame_f.class, frame_f.shape])
f_g   = GPU.fftfreq(256)
fx_g  = f_g.reshape(1, 256)
fy_g  = f_g.reshape(256, 1)
r2_g  = fx_g * fx_g + fy_g * fy_g              # x * x + y * y, broadcast to [256, 256]
low_g = GPU::SFloat.cast(r2_g.to_a.map { |row| row.map { |v| v < 0.01 ? 1.0 : 0.0 } })
kept  = low_g.sum
assert_true("the mask keeps a disc of radius 0.1 around frequency 0", kept > 1900 && kept < 2200, "kept #{kept} bins")
GPU.sync                                       # reading the mask ran the batch; count from zero
img_g = frame_f[112...368, 192...448]
out_g = (img_g.fft2 * low_g).ifft2.real
assert_true("the example is slice, fft2, mul, ifft2 and real: 21 dispatches in one batch",
            GPU.pending == 21, "pending = #{GPU.pending}")
assert_true("its result is an SFloat [256, 256]", out_g.class == GPU::SFloat && out_g.shape == [N2, N2], out_g.inspect)
expected_g = (112...368).map { |y| (192...448).map { |x| slow.call(x, y) } }
assert_close("the example drops the high frequencies of the crop", out_g.to_a, expected_g, 1)
assert_near("and leaves the low ones as they were", slow.call(192 + 17, 112 + 201), out_g[201, 17], 1e-2)

if GPU.respond_to?(:profile)
  prof2 = GPU.profile { (GPU::SFloat.new(4, 8).seq.fft2 * 2).ifft2.real.to_a; GPU::SFloat.new(8).seq.rfft.to_a }
  assert_eq("the transforms are labelled with their operation",
            ["fft2"] * 4 + ["mul"] + ["ifft2"] * 4 + ["real"] + ["rfft"] * 3, prof2.dispatches.map { |d| d[:label] })
end

# The passes go two at a time, with one alone at the end of an odd count
# (mruby-gpu-narray#29). Every count of passes from 0 to 6, along the rows
# (log2 of the columns) and along the columns (log2 of the rows), against a
# transform done on the host in double precision; and one dispatch for the
# copy plus one for each two passes.
def host_dft2(rows)
  nr = rows.size; nc = rows[0].size
  (0...nr).map do |u|
    (0...nc).map do |v|
      re = 0.0; im = 0.0
      (0...nr).each do |y|
        (0...nc).each do |x|
          ang = -2 * PI * (u * y / nr.to_f + v * x / nc.to_f)
          re += rows[y][x] * Math.cos(ang); im += rows[y][x] * Math.sin(ang)
        end
      end
      [re, im]
    end
  end
end
def rel_err(got, want)
  g = got.flatten; w = want.flatten
  num = 0.0; den = 0.0
  g.each_index { |i| num += (g[i] - w[i])**2; den += w[i]**2 }
  Math.sqrt(num / den)
end
PASS_SHAPES = [[1, 1], [1, 2], [2, 1], [2, 2], [2, 4], [4, 4], [1, 8], [8, 1], [4, 2], [2, 32], [32, 2], [8, 16],
               [64, 1], [1, 64], [16, 8]]
assert_eq("the shapes cover 0 to 6 passes along the rows", (0..6).to_a, PASS_SHAPES.map { |_, nc| Math.log2(nc).round }.uniq.sort)
assert_eq("and 0 to 6 passes along the columns", (0..6).to_a, PASS_SHAPES.map { |nr, _| Math.log2(nr).round }.uniq.sort)
PASS_SHAPES.each do |nr, nc|
  rows = (0...nr).map { |y| (0...nc).map { |x| ((y * 7 + x * 13 + 3) % 17) / 4.0 - 1.5 } }
  g = GPU::SFloat.cast(rows)
  GPU.sync
  spec = g.fft2
  l2r = Math.log2(nr).round; l2c = Math.log2(nc).round
  want_dispatches = 1 + (l2r + 1) / 2 + (l2c + 1) / 2
  assert_true("fft2 of #{nr} x #{nc} is #{want_dispatches} dispatches", GPU.pending == want_dispatches, "pending = #{GPU.pending}")
  e = rel_err(spec.to_a, host_dft2(rows))
  assert_true("fft2 of #{nr} x #{nc} matches the host's transform", e < FFT_TOL, "relative error #{e}")
  e = rel_err(spec.ifft2.real.to_a, rows)
  assert_true("ifft2 of it gives #{nr} x #{nc} back", e < FFT_TOL, "relative error #{e}")
end
# A long one-dimensional transform, after shorter ones: the table of twiddle
# factors grows, and the short transforms that follow read its beginning.
[2048, 8, 4096, 2].each do |n|
  tone = (0...n).map { |i| 1.0 + (n > 2 ? Math.cos(2 * PI * 5 * i / n) : 0.0) + (n > 16 ? Math.sin(2 * PI * 9 * i / n) : 0.0) }
  bins = GPU::SFloat.cast(tone).rfft.to_a
  want = (0...n).map { [0.0, 0.0] }
  want[0] = [n.to_f, 0.0]
  if n > 2
    want[5 % n][0] += n / 2.0; want[(n - 5) % n][0] += n / 2.0
  end
  if n > 16
    want[9][1] -= n / 2.0; want[n - 9][1] += n / 2.0
  end
  e = rel_err(bins, want)
  assert_true("rfft of #{n} points finds its tones", e < FFT_TOL, "relative error #{e}")
end

# ---- fft2 errors ----
assert_raise("fft2 of [3, 4] -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(3, 4).fft2 }
assert_raise("fft2 of [4, 6] -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4, 6).fft2 }
assert_raise("ifft2 of [4, 6] -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4, 6).ifft2 }
assert_raise("fft2 of an empty array -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(0, 4).fft2 }
assert_raise("fft2 of one dimension -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4).fft2 }
assert_raise("fft2 of three dimensions -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 4, 4).fft2 }
assert_raise("fft2 of a one-dimensional spectrum -> GPU::ShapeError", GPU::ShapeError) { c8.fft2 }
assert_raise("ifft2 of a one-dimensional spectrum -> GPU::ShapeError", GPU::ShapeError) { c8.ifft2 }
assert_raise("fft2 of an integer array -> NoMethodError", NoMethodError) { GPU::UInt8.new(4, 4).fft2 }
assert_raise("magnitude of a two-dimensional spectrum -> GPU::ShapeError", GPU::ShapeError) { cc.magnitude }
assert_raise("SComplex#rfft -> NoMethodError", NoMethodError) { c8.rfft }
begin
  GPU::SFloat.new(4, 6).fft2
rescue => e
  assert_true("the fft2 error shows the shape", e.message.include?("[4, 6]"), e.message)
end

# ---- from the review of #26 ----
# A complex array next to real arrays of other ranks. Before the complex
# layout, `spectrum + SFloat.new(2, 1)` gave an SComplex whose buffer had two
# rows while its shape said one. The result must be well formed: its buffer
# is its shape plus the part dimension, or the operation raises.
def well_formed(z)
  z.class == GPU::SComplex && GPU::NArray.instance_method(:shape).bind(z).call == z.shape + [2] &&
    z.size == z.shape.inject(1) { |a, b| a * b } && z.ndim == z.shape.size
end
rspec = GPU::SFloat.new(8).seq.rfft
rcol = GPU::SFloat.new(2, 1).fill(2)
rv = rspec.to_a
radd = rspec + rcol
assert_true("spectrum + a [2, 1] real is a well-formed [2, 8]", well_formed(radd) && radd.shape == [2, 8], radd.inspect)
assert_eq("its rows are the spectrum plus 2", [rv.map { |c| [c[0] + 2, c[1]] }] * 2, radd.to_a)
rsub = rspec - rcol
assert_true("spectrum - a [2, 1] real is a well-formed [2, 8]", well_formed(rsub) && rsub.shape == [2, 8], rsub.inspect)
rradd = rcol + rspec
assert_true("a [2, 1] real + spectrum is a well-formed [2, 8]", well_formed(rradd) && rradd.to_a == radd.to_a, rradd.inspect)
rrsub = rcol - rspec
assert_true("a [2, 1] real - spectrum is a well-formed [2, 8]", well_formed(rrsub) && rrsub.shape == [2, 8], rrsub.inspect)
assert_eq("its rows are 2 minus the spectrum", [rv.map { |c| [2 - c[0], c[1] == 0 ? 0.0 : -c[1]] }] * 2, rrsub.to_a)
rrdiv = rcol / rspec
assert_true("a [2, 1] real / spectrum is a well-formed [2, 8]", well_formed(rrdiv) && rrdiv.shape == [2, 8], rrdiv.inspect)
assert_ary("its rows are 2 over the spectrum",
           ([rv.map { |c| d = c[0] * c[0] + c[1] * c[1]; [2 * c[0] / d, -2 * c[1] / d] }] * 2).flatten, rrdiv.to_a.flatten, 1e-6)
assert_raise("an Int32 [16] + spectrum -> GPU::ShapeError", GPU::ShapeError) { GPU::Int32.new(16).fill(0) + rspec }
rmul = rspec * rcol
assert_true("spectrum * a [2, 1] real is a well-formed [2, 8]", well_formed(rmul) && rmul.shape == [2, 8], rmul.inspect)
assert_eq("its rows are the spectrum times 2", [rv.map { |c| [c[0] * 2, c[1] * 2] }] * 2, rmul.to_a)
rdiv = rspec / rcol
assert_true("spectrum / a [2, 1] real is a well-formed [2, 8]", well_formed(rdiv) && rdiv.shape == [2, 8], rdiv.inspect)
assert_eq("its rows are the spectrum over 2", [rv.map { |c| [c[0] / 2, c[1] / 2] }] * 2, rdiv.to_a)
rrev = rcol * rspec
assert_true("a [2, 1] real * spectrum is a well-formed [2, 8]", well_formed(rrev) && rrev.to_a == rmul.to_a, rrev.inspect)
r3 = rspec * GPU::SFloat.new(2, 3, 1).fill(1)
assert_true("spectrum * a [2, 3, 1] real is a well-formed [2, 3, 8]", well_formed(r3) && r3.shape == [2, 3, 8], r3.inspect)
assert_eq("each of its rows is the spectrum", rv, r3.to_a[1][2])
r1 = rspec * GPU::SFloat[3]
assert_true("spectrum * a [1] real is a well-formed [8]", well_formed(r1) && r1.shape == [8], r1.inspect)
assert_raise("spectrum * a four-dimensional real -> GPU::ShapeError", GPU::ShapeError) { rspec * GPU::SFloat.new(2, 2, 3, 1).fill(1) }
assert_raise("spectrum * a [2, 3] real -> GPU::ShapeError", GPU::ShapeError) { rspec * GPU::SFloat.new(2, 3) }
rz = GPU::SComplex.cast([[[[1, 2]], [[3, 4]]]])            # shape [1, 2, 1]
rz3 = rz * GPU::SFloat.new(1, 3).fill(1)
assert_true("a [1, 2, 1] complex * a [1, 3] real is a well-formed [1, 2, 3]", well_formed(rz3) && rz3.shape == [1, 2, 3], rz3.inspect)
rsum = rspec + GPU::SComplex.cast([[[1, 1]], [[2, 2]]])    # [8] + [2, 1]
assert_true("a [8] complex + a [2, 1] complex is a well-formed [2, 8]", well_formed(rsum) && rsum.shape == [2, 8], rsum.inspect)
assert_eq("its second row is the spectrum plus 2+2i", rv.map { |c| [c[0] + 2, c[1] + 2] }, rsum.to_a[1])
assert_raise("magnitude of the [2, 8] result -> GPU::ShapeError", GPU::ShapeError) { rmul.magnitude }

# A Range whose end is the largest Integer: the inclusive end used to be
# incremented before it was compared with the extent, a signed overflow.
MAXI = 2**62 + (2**62 - 1)
rng5 = GPU::Int32.new(5).seq
if MAXI.is_a?(Integer)
  assert_raise("a[0..(2**63 - 1)] -> RangeError", RangeError) { rng5[0..MAXI] }
  assert_raise("a[2..(2**63 - 1)] -> RangeError", RangeError) { rng5[2..MAXI] }
  assert_raise("a[0...(2**63 - 1)] -> RangeError", RangeError) { rng5[0...MAXI] }
  assert_raise("a[(-2**63)..2] -> RangeError", RangeError) { rng5[(-MAXI - 1)..2] }
  assert_raise("a[2**63 - 1] -> IndexError", IndexError) { rng5[MAXI] }
  assert_raise("a[-2**63] -> IndexError", IndexError) { rng5[-MAXI - 1] }
end
assert_ints("a[0..4] is still the whole array", [0, 1, 2, 3, 4], rng5[0..4].to_a)
assert_raise("a[0..5] is still out of range", RangeError) { rng5[0..5] }

# `0..-1` and `..-1` are the whole dimension, also when it is empty; they
# used to raise RangeError there, while `0..` worked.
e30 = GPU::Int32.new(3, 0)
assert_eq("[true, 0..-1] of a [3, 0] array", [3, 0], e30[true, 0..-1].shape)
assert_eq("[true, ..-1] of a [3, 0] array", [3, 0], e30[true, ..-1].shape)
assert_eq("[true, 0..] of a [3, 0] array", [3, 0], e30[true, 0..].shape)
assert_eq("[0..-1, 0..-1] of a [3, 0] array", [[3, 0], [[], [], []]], [e30[0..-1, 0..-1].shape, e30[0..-1, 0..-1].to_a])
assert_eq("[0..-1] of an empty array", [0], GPU::Int32.new(0)[0..-1].shape)
assert_ints("[0..-1] is still the whole array", [0, 1, 2, 3, 4], rng5[0..-1].to_a)
assert_eq("an inclusive end one before the dimension is an empty range", [0], rng5[0..-6].shape)
assert_raise("an inclusive end further before it -> RangeError", RangeError) { rng5[0..-7] }
assert_raise("an exclusive end before the dimension -> RangeError", RangeError) { rng5[0...-6] }
assert_raise("[0...-1] of an empty array -> RangeError", RangeError) { GPU::Int32.new(0)[0...-1] }
assert_raise("[1..-1] of an empty array -> RangeError", RangeError) { GPU::Int32.new(0)[1..-1] }

# An array with an extent of 0 is empty wherever the 0 stands. The size
# check used to multiply the extents in order, so [70000, 70000, 0] was
# refused and [0, 70000, 70000] was not.
[[70000, 70000, 0], [0, 70000, 70000], [70000, 0, 70000], [65536, 65536, 65536, 0]].each do |sh|
  z = GPU::UInt8.new(*sh)
  assert_eq("new(#{sh.join(', ')}) is an empty array", [sh, 0], [z.shape, z.size])
end
assert_eq("zeros(70000, 70000, 0)", [70000, 70000, 0], GPU::SFloat.zeros(70000, 70000, 0).shape)
assert_eq("a broadcast to [70000, 70000, 0]", [70000, 70000, 0],
          (GPU::UInt8.new(70000, 1, 1) + GPU::UInt8.new(1, 70000, 0)).shape)
assert_eq("reshape of an empty array to [70000, 70000, 0]", [70000, 70000, 0], GPU::SFloat.new(0).reshape(70000, 70000, 0).shape)
assert_eq("reshape of an empty array to [0, 70000, 70000]", [0, 70000, 70000], GPU::SFloat.new(0).reshape(0, 70000, 70000).shape)
assert_eq("reshape(-1, 3) of an empty array", [0, 3], GPU::SFloat.new(0).reshape(-1, 3).shape)
assert_raise("[70000, 70000] is still too large", ArgumentError) { GPU::UInt8.new(70000, 70000) }
assert_raise("[70000, 70000, 1] is still too large", ArgumentError) { GPU::UInt8.new(70000, 70000, 1) }
# A product that overflows 64 bits must not pass for the size it wraps to.
assert_raise("reshape of an empty array to 65536 ** 4 elements -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat.new(0).reshape(65536, 65536, 65536, 65536)
end
assert_raise("reshape of one element to (2**32 - 1) ** 4 -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat.new(1).reshape(4294967295, 4294967295, 4294967295, 4294967295)
end
assert_raise("reshape(65536, 65536, 65536, -1) of 65536 elements -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat.new(65536).reshape(65536, 65536, 65536, -1)
end
assert_raise("reshape(0, -1) cannot infer an extent -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(0).reshape(0, -1) }

# Integers too large for mrb_int. With mruby-bigint, which the default gembox
# has, 2**64 is such an Integer, and the rules for Integers hold for it: it
# wraps around in an integer array, is a float32 in an SFloat, and is out of
# range as a scalar of integer arithmetic, as an extent and as an index.
# They used to raise TypeError "... got Integer".
big = begin
  2**64
rescue StandardError
  nil
end
if big.is_a?(Integer) && big > 2**62
  assert_ints("Int32.cast of big Integers wraps", [0, 5, -5, -2147483648, 7],
              GPU::Int32.cast([big, big + 5, -big - 5, big + 2**31, 7]).to_a)
  assert_ints("UInt8.cast of nested big Integers wraps", [[44, 1], [255, 2]], GPU::UInt8.cast([[big + 300, 1], [-big - 1, 2]]).to_a)
  assert_ints("UInt16[] of a big Integer wraps", [4464, 65535], GPU::UInt16[big + 70000, -big - 1].to_a)
  assert_ints("fill with a big Integer wraps", [4464, 4464], GPU::UInt16.new(2).fill(big + 70000).to_a)
  assert_ints("seq with big Integers wraps", [5, 7, 9], GPU::Int32.new(3).seq(big + 5, big + 2).to_a)
  assert_ints("seq with a big Integer and a Float saturates", [2147483647, 2147483647], GPU::Int32.new(2).seq(big, 0.5).to_a)
  assert_eq("SFloat.cast of a big Integer", [big.to_f, 1.0, 2.5], GPU::SFloat.cast([big, 1, 2.5]).to_a)
  assert_eq("SFloat#fill with a big Integer", [big.to_f, big.to_f], GPU::SFloat.new(2).fill(big).to_a)
  assert_eq("SFloat#seq with big Integers", [big.to_f, 2 * big.to_f], GPU::SFloat.new(2).seq(big, big).to_a)
  assert_eq("SComplex.cast of a big Integer", [[big.to_f, 1.0]], GPU::SComplex.cast([[big, 1]]).to_a)
  assert_eq("SFloat + a big Integer", [big.to_f], (GPU::SFloat[1.0] + big).to_a)
  assert_eq("SFloat * a big Integer", [2 * big.to_f], (GPU::SFloat[2.0] * big).to_a)
  assert_raise("Int32 + a big Integer -> RangeError", RangeError) { GPU::Int32[1] + big }
  assert_raise("UInt8 * a negative big Integer -> RangeError", RangeError) { GPU::UInt8[1] * -big }
  assert_raise("Int32 / a big Integer -> RangeError", RangeError) { GPU::Int32[1] / big }
  assert_raise("new with a big extent -> ArgumentError", ArgumentError) { GPU::SFloat.new(big) }
  assert_raise("new with a negative big extent -> ArgumentError", ArgumentError) { GPU::SFloat.new(2, -big) }
  assert_raise("reshape with a big extent -> ArgumentError", ArgumentError) { GPU::SFloat.new(2).reshape(big) }
  assert_raise("a big Integer index -> IndexError", IndexError) { rng5[big] }
  assert_raise("a negative big Integer index -> IndexError", IndexError) { rng5[-big] }
  assert_raise("a Range that ends at a big Integer -> RangeError", RangeError) { rng5[0..big] }
  assert_raise("a Range that starts at a negative big Integer -> RangeError", RangeError) { rng5[-big..2] }
else
  puts "NOTE the tests for Integers too large for mrb_int need mruby-bigint"
end
# Integers that mrb_int holds, past 32 bits, follow the same rules.
assert_raise("Int32 + 2**40 -> RangeError", RangeError) { GPU::Int32[1] + 2**40 }
assert_ints("Int32.cast([2**40 + 3]) wraps", [3], GPU::Int32.cast([2**40 + 3]).to_a)
assert_eq("SFloat + 2**40", [2.0**40], (GPU::SFloat[0.0] + 2**40).to_a)

# ---- reductions along an axis, argmax, argmin and unravel_index ----
#
# test/fixtures/reduce_numpy.txt holds cases from tools/reduce_reference.py:
# NumPy's sum, mean, max, min, argmax and argmin of the same arrays, along an
# axis and over every element, as the gem gives them (an integer sum along an
# axis as its low 32 bits, an Int32: see the tool). Where a case gives a
# scale, a result may differ from NumPy's by REDUCE_TOL times it: the sum of
# the magnitudes of the elements reduced (for a mean, over their count). The
# gem adds float32 in another order than NumPy: an invocation adds up to 1024
# elements one after another, and a pass adds the partials of the last. Where
# a case gives none, the result must be NumPy's to the bit, NaN, infinities
# and the signs of zeros included.
REDUCE_TOL = 1e-5
REDUCE_CLASSES = { "f32" => GPU::SFloat, "u8" => GPU::UInt8, "u16" => GPU::UInt16, "i32" => GPU::Int32 }

# [arrays, cases]: arrays name => [kind, shape, flat values or [:fill, v]],
# cases [{ "array", "op", "axis", and "out", "scale" or "error" }].
def read_reduce_fixture(path)
  arrays = {}
  cases = []
  File.read(path).each_line do |l|
    w = l.split(" ")
    next if w.empty? || w[0] == "#"
    case w[0]
    when "array"
      ints = w[2] != "f32"
      conv = lambda { |v| ints ? v.to_i : fixture_number(v) }
      flat = w[4] == "fill" ? [:fill, conv.call(w[5])] : w[4..-1].map { |v| conv.call(v) }
      arrays[w[1]] = [w[2], w[3].split("x").map { |d| d.to_i }, flat]
    when "case"
      cases << { "array" => w[1], "op" => w[2], "axis" => (w[3] == "all" ? nil : w[3].to_i) }
    when "out"
      cases[-1]["out"] = [w[1], w[2] == "scalar" ? nil : w[2].split("x").map { |d| d.to_i }, w[3..-1]]
    when "scale"
      cases[-1]["scale"] = w[1..-1].map { |v| fixture_number(v) }
    when "error"
      cases[-1]["error"] = w[1]
    end
  end
  [arrays, cases]
end

def reduce_input(entry)
  kind, shape, flat = entry
  klass = REDUCE_CLASSES[kind]
  return klass.new(*shape).fill(flat[1]) if flat[0] == :fill
  return klass.new(*shape) if flat.empty?
  klass.cast(flat).reshape(*shape)
end

# The result of `op` along `axis` (nil: over every element), or the error.
def reduced(a, op, axis)
  axis.nil? ? a.send(op) : a.send(op, axis: axis)
rescue StandardError => e
  e
end

rfix = "test/fixtures/reduce_numpy.txt"
if Object.const_defined?(:File) && File.exist?(rfix)
  rarrays, rcases = read_reduce_fixture(rfix)
  rinputs = {}
  rcases.each do |c|
    a = (rinputs[c["array"]] ||= reduce_input(rarrays[c["array"]]))
    op = c["op"]
    label = "#{c["array"]}.#{op}#{c["axis"].nil? ? "" : "(axis: #{c["axis"]})"}"
    got = reduced(a, op, c["axis"])
    if c["error"]
      want = c["error"] == "IndexError" ? IndexError : GPU::ShapeError
      assert_true("#{label} raises #{want}, as NumPy raises", got.is_a?(want), got.inspect)
      next
    end
    cls, shape, text = c["out"]
    if shape.nil?
      want_class = cls == "Float" ? Float : Integer
      assert_true("#{label} is a #{cls}, as NumPy gives a scalar", got.is_a?(want_class), got.inspect)
      next unless got.is_a?(want_class)
      g = [got]
    else
      want_class = GPU.const_get(cls)
      assert_true("#{label}: a #{want_class} of shape #{shape.inspect}",
                  got.class == want_class && got.shape == shape, got.inspect)
      next unless got.class == want_class && got.shape == shape
      g = got.to_a.flatten
    end
    if cls == "Integer" || (cls != "SFloat" && cls != "Float")
      assert_ints("#{label} matches NumPy", text.map { |v| v.to_i }, g)
    elsif c["scale"]
      want = text.map { |v| fixture_number(v) }
      worst = 0.0
      bad = nil
      g.each_index do |i|
        if !want[i].finite? || !c["scale"][i].finite? || c["scale"][i] == 0
          # NaN, an infinity, or a sum of zeros: the sign of a zero too.
          bad = i unless exact_key(g[i]) == exact_key(want[i])
          next
        end
        e = (g[i] - want[i]).abs
        tol = REDUCE_TOL * c["scale"][i]
        bad = i if e > tol || g[i].nan?
        worst = e / c["scale"][i] if c["scale"][i] > 0 && e / c["scale"][i] > worst
      end
      assert_true("#{label} matches NumPy", g.size == want.size && bad.nil?,
                  bad ? "element #{bad}: #{g[bad]}, NumPy #{want[bad]}" : "error #{worst} of the scale")
    else
      # The text read as float32, as in the complex tests above.
      want32 = GPU::SFloat.cast(text.map { |v| fixture_number(v) }).to_a
      assert_eq("#{label} matches NumPy to the bit", want32.map { |v| exact_key(v) }, g.map { |v| exact_key(v) })
    end
  end
else
  puts "SKIP the NumPy comparison of reductions: #{rfix} cannot be read (run from the gem's root, with mruby-io)"
end

# A frame of Example 3's size, reduced in several passes: along axis 1, nine
# chunks of 72 elements for each row and then their partials; over every
# element, three passes. The values are known: r * 640 + c.
frame = GPU::SFloat.new(480, 640).seq
assert_eq("argmax of a 480 x 640 frame", 307199, frame.argmax)
assert_eq("argmin of it", 0, frame.argmin)
assert_eq("max and min of it", [307199.0, 0.0], [frame.max, frame.min])
assert_ints("argmax(axis: 0) of it", [479] * 640, frame.argmax(axis: 0).to_a)
assert_ints("argmin(axis: 1) of it", [0] * 480, frame.argmin(axis: 1).to_a)
assert_eq("max(axis: 0) of it", (0...640).map { |c| 479.0 * 640 + c }, frame.max(axis: 0).to_a)
assert_eq("min(axis: 1) of it", (0...480).map { |r| r * 640.0 }, frame.min(axis: 1).to_a)
row_sums = frame.sum(axis: 1)
assert_eq("sum(axis: 1) of it: an SFloat of shape [480]", [GPU::SFloat, [480]], [row_sums.class, row_sums.shape])
want_rows = (0...480).map { |r| 640.0 * 640 * r + 204480 }
worst = (0...480).map { |r| (row_sums.to_a[r] - want_rows[r]).abs / want_rows[r] }.max
assert_true("sum(axis: 1) of it, within float32's rounding", worst <= REDUCE_TOL, "relative error #{worst}")
col_means = frame.mean(axis: 0).to_a
worst = (0...640).map { |c| (col_means[c] - (153280.0 + c)).abs / (153280.0 + c) }.max
assert_true("mean(axis: 0) of it", worst <= REDUCE_TOL, "relative error #{worst}")
assert_near("mean of it, over every element", 153599.5, frame.mean, 1e-6)

# One peak, found in every pass: -(i - k)**2 over the frame.
peak_at = 200_001
d = frame - peak_at
bump = -(d * d)
assert_eq("argmax finds a peak at 200001", peak_at, bump.argmax)
assert_eq("unravel_index of it is its row and column", [312, 321], GPU.unravel_index(bump.argmax, bump.shape))
# Each row's peak is the column nearest 200001 - 640 r; each column's, the
# row nearest (200001 - c) / 640, the first of two as near (column 1).
want_cols = (0...480).map { |r| [[peak_at - 640 * r, 0].max, 639].min }
want_rows = (0...640).map do |c|
  best = 0
  (1...480).each { |r| best = r if (640 * r + c - peak_at).abs < (640 * best + c - peak_at).abs }
  best
end
assert_ints("argmax(axis: 1) of it", want_cols, bump.argmax(axis: 1).to_a)
assert_ints("argmax(axis: 0) of it, the first of two as near", want_rows, bump.argmax(axis: 0).to_a)

# One NaN, at 250000: argmax, argmin, max and min find it in every pass.
nan_rows = Array.new(480) { Array.new(640, 1.0) }   # nested: an mruby Array holds at most 131072
nan_rows[390][400] = NAN                              # 390 * 640 + 400 = 250000
nan_frame = GPU::SFloat.cast(nan_rows)
assert_eq("argmax and argmin find a NaN at 250000", [250_000, 250_000], [nan_frame.argmax, nan_frame.argmin])
assert_true("max and min of it are NaN", nan_frame.max.nan? && nan_frame.min.nan?)
nan_rows = nan_frame.argmax(axis: 1).to_a
assert_ints("argmax(axis: 1) of it: the NaN in row 390, else the first of equals",
            (0...480).map { |r| r == 390 ? 400 : 0 }, nan_rows)

# Integers, exact in every pass.
iframe = GPU::Int32.new(480, 640).seq
assert_ints("Int32 sum(axis: 0) of a frame", (0...640).map { |c| 73574400 + 480 * c }, iframe.sum(axis: 0).to_a)
assert_ints("Int32 sum of it", 307199 * 307200 / 2, iframe.sum)
assert_ints("Int32 max(axis: 1) of it", (0...480).map { |r| 640 * r + 639 }, iframe.max(axis: 1).to_a)
u8frame = GPU::UInt8.new(480, 640).seq
want_means = (0...480).map { |r| (0...640).map { |c| (640 * r + c) % 256 }.sum / 640.0 }
got_means = u8frame.mean(axis: 1).to_a
worst = (0...480).map { |r| (got_means[r] - want_means[r]).abs / want_means[r] }.max
assert_true("UInt8 mean(axis: 1) of a frame", worst <= 3e-7, "relative error #{worst}")
assert_eq("UInt8 max(axis: 0) of it keeps UInt8", [GPU::UInt8, 255], [u8frame.max(axis: 0).class, u8frame.max(axis: 0).to_a.max])

# Where the outputs alone fill the GPU, a long axis still takes two passes,
# so that no invocation adds more than 1024 float32 one after another.
tall = GPU::UInt8.new(1100, 4096).fill(3)
tall_sum = tall.sum(axis: 0).to_a
assert_true("sum(axis: 0) of 1100 x 4096", tall_sum.size == 4096 && tall_sum.uniq == [3300], tall_sum.uniq.inspect)
# The mean is the sum times 1 / 1100 as a float32, within an ulp of 3.0.
tall_mean = tall.mean(axis: 0).to_a
assert_true("mean(axis: 0) of it", tall_mean.all? { |v| (v - 3.0).abs <= 3.0 * 2.4e-7 }, tall_mean.uniq.inspect)

# Result classes, and an axis of a one-dimensional array.
u8 = GPU::UInt8[[1, 9], [7, 3]]
assert_eq("UInt8 max(axis: 0) is a UInt8", [GPU::UInt8, [7, 9]], [u8.max(axis: 0).class, u8.max(axis: 0).to_a])
assert_eq("UInt8 sum(axis: 1) is an Int32", [GPU::Int32, [10, 10]], [u8.sum(axis: 1).class, u8.sum(axis: 1).to_a])
assert_eq("UInt8 mean(axis: 0) is an SFloat", [GPU::SFloat, [4.0, 6.0]], [u8.mean(axis: 0).class, u8.mean(axis: 0).to_a])
assert_eq("UInt8 argmin(axis: 1) is an Int32", [GPU::Int32, [0, 1]], [u8.argmin(axis: 1).class, u8.argmin(axis: 1).to_a])
assert_eq("argmax(axis: 0) of a one-dimensional array is an Integer", 1, GPU::SFloat[1, 5, 2].argmax(axis: 0))
assert_eq("max(axis: -1) of it is a Float", 5.0, GPU::SFloat[1, 5, 2].max(axis: -1))
assert_eq("sum(axis: nil) is the sum of every element", 8.0, GPU::SFloat[1, 5, 2].sum(axis: nil))
assert_eq("a reduction keeps no dimension of length 1", [3], GPU::SFloat.new(1, 3).seq.sum(axis: 0).shape)
sub = GPU::SFloat.new(4, 6).seq[1..2, 2..4]   # [[8, 9, 10], [14, 15, 16]]
assert_eq("the reductions of a slice", [5, [22.0, 24.0, 26.0], [2, 2], [1, 1, 1]],
          [sub.argmax, sub.sum(axis: 0).to_a, sub.argmax(axis: 1).to_a, sub.argmax(axis: 0).to_a])

# Errors, and their messages.
def message_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end
m2 = GPU::SFloat.new(2, 3)
assert_eq("an axis out of bounds -> IndexError",
          "IndexError: axis 2 is out of bounds for an array of 2 dimensions", message_of { m2.sum(axis: 2) })
assert_eq("a negative axis out of bounds -> IndexError",
          "IndexError: axis -3 is out of bounds for an array of 2 dimensions", message_of { m2.argmax(axis: -3) })
assert_eq("an axis of a one-dimensional array out of bounds",
          "IndexError: axis 1 is out of bounds for an array of 1 dimension", message_of { GPU::SFloat[1].max(axis: 1) })
assert_eq("a Float axis -> TypeError", "TypeError: axis must be an Integer, an Array of Integers, or nil, got Float",
          message_of { m2.mean(axis: 1.0) })
assert_eq("a Float axis on argmax -> TypeError", "TypeError: axis must be an Integer or nil, got Float",
          message_of { m2.argmax(axis: 1.0) })
assert_raise("an axis given without its keyword -> ArgumentError", ArgumentError) { m2.min(1) }
assert_raise("an unknown keyword -> ArgumentError", ArgumentError) { m2.max(axes: 0) }
assert_eq("max along an empty axis -> GPU::ShapeError",
          "GPU::ShapeError: max needs an element along axis 1, and shape [3, 0] has none",
          message_of { GPU::SFloat.new(3, 0).max(axis: 1) })
assert_eq("argmax of an empty array -> GPU::ShapeError",
          "GPU::ShapeError: argmax needs an element, and shape [0] has none",
          message_of { GPU::UInt8.new(0).argmax })
assert_eq("sum and mean along an empty axis: 0 and NaN", [[0.0, 0.0, 0.0], 3],
          [GPU::SFloat.new(3, 0).sum(axis: 1).to_a, GPU::SFloat.new(3, 0).mean(axis: 1).to_a.count { |v| v.nan? }])
assert_eq("argmax of a complex array -> NoMethodError, pointing at real, imag and abs",
          "NoMethodError: GPU::SComplex#argmax is not defined yet; use #real, #imag or #abs",
          message_of { GPU::SComplex.cast([[1, 2], [3, 4]]).argmax })
if big.is_a?(Integer) && big > 2**62
  assert_raise("a big Integer axis -> IndexError", IndexError) { m2.sum(axis: big) }
end

# unravel_index, as NumPy's: a flat index into the index along each
# dimension, for one index or an Array of them, nested or not.
assert_eq("unravel_index(22, [7, 6])", [3, 4], GPU.unravel_index(22, [7, 6]))
assert_eq("unravel_index of an Array of indices", [[3, 6, 6], [4, 5, 1]], GPU.unravel_index([22, 41, 37], [7, 6]))
assert_eq("unravel_index of nested Arrays", [[[3, 6], [6, 0]], [[4, 5], [1, 0]]],
          GPU.unravel_index([[22, 41], [37, 0]], [7, 6]))
assert_eq("unravel_index of an empty Array", [[], []], GPU.unravel_index([], [7, 6]))
assert_eq("unravel_index with an Integer for the shape", [5], GPU.unravel_index(5, 6))
assert_eq("unravel_index into the shape []", [], GPU.unravel_index(0, []))
assert_eq("unravel_index into three dimensions", [1, 2, 3], GPU.unravel_index(1 * 20 + 2 * 5 + 3, [2, 4, 5]))
assert_eq("unravel_index of the last element", [1, 3, 4], GPU.unravel_index(39, [2, 4, 5]))
assert_eq("an index past the end -> IndexError",
          "IndexError: index 6 is out of bounds for an array of size 6", message_of { GPU.unravel_index(6, [2, 3]) })
assert_eq("a negative index -> IndexError",
          "IndexError: index -1 is out of bounds for an array of size 6", message_of { GPU.unravel_index(-1, [2, 3]) })
assert_raise("an index into an empty shape -> IndexError", IndexError) { GPU.unravel_index(0, [2, 0]) }
assert_raise("a Float index -> TypeError", TypeError) { GPU.unravel_index(1.0, [2, 3]) }
assert_raise("a negative extent -> ArgumentError", ArgumentError) { GPU.unravel_index(1, [2, -3]) }
assert_raise("a Float extent -> TypeError", TypeError) { GPU.unravel_index(1, [2, 3.0]) }
assert_raise("a shape of more than 2**63 - 1 elements -> ArgumentError", ArgumentError) do
  GPU.unravel_index(1, [2**31, 2**31, 2**31])
end
assert_raise("unravel_index with one argument -> ArgumentError", ArgumentError) { GPU.unravel_index(1) }

# The dispatches: one pass along a short axis, three over every element of a
# frame; each labelled with its reduction.
if GPU.respond_to?(:profile)
  labels = lambda { |&blk| GPU.profile(&blk).dispatches.map { |d| d[:label] } }
  assert_eq("argmax(axis: 0) of a frame: two passes", ["argmax"] * 2, labels.call { frame.argmax(axis: 0) })
  short = GPU::SFloat.new(4, 8).seq
  assert_eq("sum(axis: 1) of [4, 8]: one pass", ["sum"], labels.call { short.sum(axis: 1) })
  assert_eq("argmax of a frame: three passes", ["argmax"] * 3, labels.call { frame.argmax })
  one_d = GPU::SFloat[1, 5, 2]
  assert_eq("max(axis: 0) of a one-dimensional array: one pass, as max", ["max"], labels.call { one_d.max(axis: 0) })
  assert_eq("UInt8 max(axis: 0): two passes, and the Int32 words into UInt8", ["max"] * 3,
            labels.call { u8frame.max(axis: 0) })
end

# A reduction along an axis is recorded, not submitted: it is an array, read
# when it is read.
GPU.sync
lazy = frame.mean(axis: 1)
assert_true("mean(axis: 1) is recorded, not submitted", GPU.pending > 0, "pending = #{GPU.pending}")
assert_near("and reads back", 319.5, lazy.to_a[0], 1e-3)

# ---- .npy files ----
#
# test/fixtures/npy/ holds files that NumPy wrote (tools/npy_fixtures.py):
# arrays that load_npy must load, with their values spelled out again here,
# and files that it must reject, named bad_*.npy. save_npy is checked against
# the same files: what it writes for an array must be byte for byte what
# numpy.save wrote for it, so that numpy.load reads it. (tools/npy_fixtures.py
# --check runs numpy.load itself on files written here; CI has no NumPy.)
NPY_DIR = "test/fixtures/npy"
NPY_TMP = "test/tmp_written.npy"

def assert_npy_error(label, name, part, klass = GPU::NArray)
  begin
    klass.load_npy("#{NPY_DIR}/#{name}.npy")
  rescue GPU::NpyError => e
    return e.message.include?(part) && e.message.start_with?("#{NPY_DIR}/#{name}.npy: ") ?
      ok(label) : ng(label, "the message is #{e.message.inspect}, without #{part.inspect} or the path")
  rescue => e
    return ng(label, "expected GPU::NpyError, got #{e.class}: #{e.message}")
  end
  ng(label, "expected GPU::NpyError, but nothing was raised")
end

if Object.const_defined?(:File) && File.exist?("#{NPY_DIR}/f32_2d.npy")
  npy_k = (0...8).map { |k| [k.to_f, 0.25 - 0.5 * k] }
  # name => [class, shape, to_a]
  npy_arrays = {
    "f32_1d"      => [GPU::SFloat, [5], [-1.0, -0.5, 0.0, 0.5, 1.0]],
    "f32_2d"      => [GPU::SFloat, [3, 4], GPU::SFloat.new(3, 4).seq(0, 0.25).to_a],
    "f32_4d"      => [GPU::SFloat, [2, 3, 4, 5], GPU::SFloat.new(2, 3, 4, 5).seq.to_a],
    # The largest float32 and the smallest subnormal, as powers of two, so
    # that they are exact.
    "f32_special" => [GPU::SFloat, [5], [INF, -INF, (2.0 - 2.0**-23) * 2.0**127, 2.0**-149, -0.0]],
    "u8_2d"       => [GPU::UInt8, [2, 3], [[0, 1, 127], [128, 254, 255]]],
    "u16_1d"      => [GPU::UInt16, [5], [0, 1, 255, 256, 65535]],
    "i32_2d"      => [GPU::Int32, [2, 2], [[-2147483648, -1], [0, 2147483647]]],
    "c64_1d"      => [GPU::SComplex, [3], [[1.0, 2.0], [-3.5, 0.0], [0.0, -0.25]]],
    "c64_3d"      => [GPU::SComplex, [2, 2, 2], [[npy_k[0, 2], npy_k[2, 2]], [npy_k[4, 2], npy_k[6, 2]]]],
    "empty_f32"   => [GPU::SFloat, [0], []],
    "empty_u8"    => [GPU::UInt8, [2, 0, 3], [[], []]],
    "empty_c64"   => [GPU::SComplex, [0, 4], []],
  }

  npy_arrays.each do |name, (klass, shape, values)|
    path = "#{NPY_DIR}/#{name}.npy"
    a = GPU::NArray.load_npy(path)
    assert_eq("load_npy #{name}: the class", klass, a.class)
    assert_eq("load_npy #{name}: the shape", shape, a.shape)
    klass == GPU::SFloat || klass == GPU::SComplex ?
      assert_eq("load_npy #{name}: the values", values, a.to_a) :
      assert_ints("load_npy #{name}: the values", values, a.to_a)

    # What was loaded, saved again, is the file that NumPy wrote. This also
    # holds the bits that == does not see: the sign of -0.0.
    assert_true("save_npy #{name}: returns the array", a.save_npy(NPY_TMP).equal?(a))
    assert_true("save_npy #{name}: the bytes that numpy.save writes", File.read(NPY_TMP) == File.read(path))

    # The same from an array made here, not read from the file. An empty
    # GPU::SComplex cannot be made from an Array.
    next if name == "empty_c64"
    made = values.empty? || values.flatten.empty? ? klass.new(*shape) : klass.cast(values)
    made.save_npy(NPY_TMP)
    assert_true("save_npy #{name}: an array made here gives the same bytes", File.read(NPY_TMP) == File.read(path))
  end

  # A dtype class loads its own dtype, and says so when the file holds another.
  assert_eq("GPU::SFloat.load_npy of float32", GPU::SFloat, GPU::SFloat.load_npy("#{NPY_DIR}/f32_1d.npy").class)
  assert_eq("GPU::SComplex.load_npy of complex64", [3], GPU::SComplex.load_npy("#{NPY_DIR}/c64_1d.npy").shape)
  assert_raise("GPU::SFloat.load_npy of uint8 -> TypeError", TypeError) { GPU::SFloat.load_npy("#{NPY_DIR}/u8_2d.npy") }
  assert_raise("GPU::SFloat.load_npy of complex64 -> TypeError", TypeError) { GPU::SFloat.load_npy("#{NPY_DIR}/c64_1d.npy") }
  assert_raise("GPU::SComplex.load_npy of float32 -> TypeError", TypeError) { GPU::SComplex.load_npy("#{NPY_DIR}/f32_2d.npy") }
  # The message names both dtypes, and suggests `cast` only where it works:
  # between the real dtypes.
  [[GPU::Int32, "u16_1d", "uint16", "GPU::UInt16", true],
   [GPU::SFloat, "c64_1d", "complex64", "GPU::SComplex", false],
   [GPU::SComplex, "f32_2d", "float32", "GPU::SFloat", false]].each do |klass, name, dtype, held, cast|
    begin
      klass.load_npy("#{NPY_DIR}/#{name}.npy")
      ng("#{klass}.load_npy of #{dtype}: the message", "nothing was raised")
    rescue TypeError => e
      m = e.message
      assert_true("#{klass}.load_npy of #{dtype}: the message",
                  m.include?(klass.to_s) && m.include?(dtype) && m.include?(held) &&
                  m.include?("GPU::NArray.load_npy") && m.include?(".cast") == cast, m)
    end
  end

  # complex64 keeps its shape: [3] in the file, a float32 buffer of [3, 2] here.
  z = GPU::NArray.load_npy("#{NPY_DIR}/c64_1d.npy")
  assert_eq("a loaded complex64 array computes", [[2.0, 4.0], [-7.0, 0.0], [0.0, -0.5]], (z * 2.0).to_a)
  # A float32 array whose last dimension is 2 stays float32.
  GPU::SFloat[[1, 2], [3, 4], [5, 6]].save_npy(NPY_TMP)
  pair = GPU::NArray.load_npy(NPY_TMP)
  assert_eq("an SFloat of shape [3, 2] stays an SFloat", [GPU::SFloat, [3, 2]], [pair.class, pair.shape])

  # Headers that numpy.save does not write today, and numpy.load reads.
  f32_2d = npy_arrays["f32_2d"][2]
  { "f32_2d_v2"    => "format version 2.0",
    "f32_2d_v3"    => "format version 3.0",
    "f32_2d_plain" => "keys in another order, double quotes, no padding" }.each do |name, what|
    a = GPU::NArray.load_npy("#{NPY_DIR}/#{name}.npy")
    assert_eq("load_npy: #{what}", [GPU::SFloat, f32_2d], [a.class, a.to_a])
  end
  assert_ints("load_npy: Python 2's (5L,), padded to 16", [0, 1, 255, 256, 65535],
              GPU::NArray.load_npy("#{NPY_DIR}/u16_1d_py2.npy").to_a)
  assert_ints("load_npy: '<u1' is uint8", [[0, 1, 127], [128, 254, 255]],
              GPU::UInt8.load_npy("#{NPY_DIR}/u8_2d_lt.npy").to_a)

  # A dtype without a byte order is in the reader's own, as NumPy takes it.
  f32_1d = npy_arrays["f32_1d"][2]
  { "f32_1d_eq" => "=f4", "f32_1d_pipe" => "|f4", "f32_1d_bare" => "f4" }.each do |name, descr|
    a = GPU::NArray.load_npy("#{NPY_DIR}/#{name}.npy")
    assert_eq("load_npy: descr '#{descr}' is float32", [GPU::SFloat, f32_1d], [a.class, a.to_a])
  end
  # Fortran order is C order when at most one extent is above 1, or one is 0.
  { "f32_fortran_1d" => [5], "f32_fortran_row" => [1, 5], "f32_fortran_col" => [5, 1, 1] }.each do |name, shape|
    a = GPU::NArray.load_npy("#{NPY_DIR}/#{name}.npy")
    assert_eq("load_npy: Fortran order of shape #{shape.inspect}", [shape, f32_1d], [a.shape, a.to_a.flatten])
  end
  assert_eq("load_npy: Fortran order without elements", [3, 0, 2], GPU::NArray.load_npy("#{NPY_DIR}/empty_fortran.npy").shape)
  assert_eq("load_npy: a key given twice keeps its last value", f32_1d,
            GPU::NArray.load_npy("#{NPY_DIR}/f32_1d_two_shapes.npy").to_a)

  # Saving reads the array, so it waits for the batch: results of GPU work.
  (GPU::SFloat[[1, 2], [3, 4]] + GPU::SFloat[[10, 20], [30, 40]]).save_npy(NPY_TMP)
  assert_eq("save_npy of a pending result", [[11.0, 22.0], [33.0, 44.0]], GPU::NArray.load_npy(NPY_TMP).to_a)
  spec = GPU::SFloat.new(8).seq.rfft
  spec.save_npy(NPY_TMP)
  back = GPU::NArray.load_npy(NPY_TMP)
  assert_eq("save_npy of a spectrum round-trips", [GPU::SComplex, [8], spec.to_a], [back.class, back.shape, back.to_a])
  assert_eq("a loaded array is an operand", [[2.0, 4.0], [6.0, 8.0]],
            (GPU::NArray.load_npy("#{NPY_DIR}/f32_2d.npy")[0...2, 0...2] * 8 + GPU::SFloat[[2, 2], [-2, -2]]).to_a)
  # 300,000 elements: more than one page, and past stdio's buffer.
  big = GPU::Int32.new(300, 1000).seq(-150000)
  big.save_npy(NPY_TMP)
  big_back = GPU::Int32.load_npy(NPY_TMP)
  assert_eq("a larger array round-trips", [[300, 1000], big.sum, -150000, 149999],
            [big_back.shape, big_back.sum, big_back[0, 0], big_back[299, 999]])
  assert_eq("its file is the header and the data", 128 + 4 * 300000, File.size(NPY_TMP))

  # ---- what the gem cannot hold: GPU::NpyError, with the reason ----
  assert_npy_error("Fortran order is rejected", "bad_fortran", "Fortran (column-major) order")
  assert_npy_error("big-endian float32 is rejected", "bad_big_endian", "big-endian ('>f4')")
  assert_npy_error("big-endian complex64 is rejected", "bad_big_endian_c64", "big-endian ('>c8')")
  { "bad_f64" => "<f8", "bad_f16" => "<f2", "bad_i64" => "<i8", "bad_i16" => "<i2", "bad_i8" => "|i1",
    "bad_u32" => "<u4", "bad_bool" => "|b1", "bad_c128" => "<c16", "bad_str" => "<U2",
    "bad_object" => "|O" }.each do |name, descr|
    assert_npy_error("dtype #{descr} is rejected", name, "dtype '#{descr}' is not supported")
  end
  assert_npy_error("a structured dtype is rejected", "bad_structured", "structured dtype")
  assert_npy_error("five dimensions are rejected", "bad_5d", "5 dimensions")
  assert_npy_error("a complex64 array of four dimensions is rejected", "bad_c64_4d", "1 to 3 dimensions")
  assert_npy_error("a zero-dimensional array is rejected", "bad_0d", "zero-dimensional")
  assert_npy_error("more than 2**32 - 1 elements are rejected", "bad_too_many", "too large")
  assert_npy_error("an extent past 2**32 - 1 is rejected", "bad_extent", "too large")
  assert_npy_error("format version 4.0 is rejected", "bad_version", "version 4.0")
  assert_npy_error("a dtype class rejects them the same way", "bad_f64", "dtype '<f8'", GPU::SFloat)

  # ---- not a .npy file, or a damaged one ----
  assert_npy_error("a file without the magic string", "bad_magic", "not a .npy file")
  assert_npy_error("an empty file", "bad_empty", "not a .npy file")
  assert_npy_error("a file cut inside the version and length", "bad_cut_prefix", "ends inside its header")
  assert_npy_error("a file cut inside the header", "bad_cut_header", "ends inside its header")
  assert_npy_error("a file cut inside the data", "bad_cut_data", "describes 48 bytes of data, and it holds 43")
  assert_npy_error("a header without 'shape'", "bad_no_shape", "no 'shape'")
  assert_npy_error("a header with another key", "bad_extra_key", "unexpected key 'x'")
  assert_npy_error("a header that is not a dictionary", "bad_not_dict", "not a dictionary")
  assert_npy_error("a negative extent", "bad_shape", "not a number")
  assert_npy_error("a file that does not exist", "no_such_file", "cannot open the file for reading")
  assert_npy_error("a NUL byte in a key", "bad_nul_key", "a key is not a string")
  assert_npy_error("a NUL byte in the dtype", "bad_nul_descr", "'descr' is not a string")
  # A read error is not "not a .npy file". Reading a directory fails where
  # opening it does not.
  begin
    GPU::NArray.load_npy("test/fixtures")
    ng("load_npy of a directory -> GPU::NpyError", "nothing was raised")
  rescue GPU::NpyError => e
    assert_true("load_npy of a directory -> GPU::NpyError", e.message.include?("cannot ") && !e.message.include?("not a .npy file"), e.message)
  end

  # ---- a failed save leaves what was there ----
  # The array goes to a new file that then replaces the old one, so a file is
  # whole or untouched.
  GPU::UInt8[1, 2, 3].save_npy(NPY_TMP)
  kept = File.read(NPY_TMP)
  assert_raise("save_npy to a directory -> GPU::NpyError", GPU::NpyError) do
    GPU::SFloat[1, 2].save_npy("test/fixtures")
  end
  assert_true("a directory given to save_npy is still there", File.exist?("#{NPY_DIR}/f32_2d.npy"))
  GPU::SFloat.new(2, 3).seq.save_npy(NPY_TMP)
  assert_true("save_npy replaces an existing file", File.read(NPY_TMP) != kept && GPU::NArray.load_npy(NPY_TMP).shape == [2, 3])
  if File.respond_to?(:symlink) && File.respond_to?(:symlink?)
    link = "test/tmp_link.npy"
    File.delete(link) if File.symlink?(link)
    File.symlink("tmp_written.npy", link)
    GPU::UInt16[7, 8, 9].save_npy(link)
    assert_true("save_npy through a symbolic link keeps the link", File.symlink?(link))
    assert_ints("save_npy through a symbolic link writes the file behind it", [7, 8, 9], GPU::NArray.load_npy(NPY_TMP).to_a)
    File.delete(link)
  end

  # ---- arguments, and files that cannot be written ----
  assert_raise("save_npy into a directory that does not exist -> GPU::NpyError", GPU::NpyError) do
    GPU::SFloat[1, 2].save_npy("test/no_such_directory/a.npy")
  end
  assert_raise("GPU::NpyError is a StandardError", StandardError) { GPU::NArray.load_npy("#{NPY_DIR}/bad_magic.npy") }
  assert_raise("load_npy without a path -> ArgumentError", ArgumentError) { GPU::NArray.load_npy }
  assert_raise("load_npy of a non-String -> TypeError", TypeError) { GPU::NArray.load_npy(1) }
  assert_raise("save_npy of a non-String -> TypeError", TypeError) { GPU::SFloat[1].save_npy(nil) }
  assert_raise("a path with a NUL byte -> ArgumentError", ArgumentError) { GPU::NArray.load_npy("a\0b.npy") }

  File.delete(NPY_TMP) if File.exist?(NPY_TMP)
else
  puts "SKIP the .npy tests: #{NPY_DIR} cannot be read (run from the gem's root, with mruby-io)"
end

# ---- FFT along an axis, inverse FFT, fftshift, rfftfreq, window functions ----
def parse_axes_spec(spec)
  return nil if spec == "all"
  return [] if spec == "empty"
  return spec.to_i unless spec.include?(",")
  spec.split(",").map { |v| v.to_i }
end

def read_fft_axis_fixture(path)
  cases = []
  cur = nil
  File.read(path).each_line do |l|
    w = l.split(" ")
    next if w.empty? || w[0] == "#"
    if w[0] == "case"
      cur = { "name" => w[1], "args" => w[2..-1] }
      cases << cur
    else
      cur[w[0]] = [w[1], w[2].split("x").map { |d| d.to_i }, w[3..-1].map { |v| fixture_number(v) }]
    end
  end
  cases
end

def run_fft_axis_tests
  fafix = "test/fixtures/fft_axis_numpy.txt"
  if Object.const_defined?(:File) && File.exist?(fafix)
  read_fft_axis_fixture(fafix).each do |c|
    name = c["name"]
    if name.start_with?("fft_real_")
      axis = c["args"][0].to_i
      x = fixture_operand(c["in"])
      shape = c["in"][1]
      rf = x.rfft(axis: axis)
      ff = x.fft(axis: axis)
      iff = x.ifft(axis: axis)
      assert_true("#{name}: rfft/fft/ifft classes and shapes",
                  rf.class == GPU::SComplex && rf.shape == shape &&
                  ff.class == GPU::SComplex && ff.shape == shape &&
                  iff.class == GPU::SComplex && iff.shape == shape,
                  [rf.class, rf.shape, ff.class, ff.shape, iff.class, iff.shape].inspect)
      assert_close("#{name}: rfft(axis: #{axis}) matches NumPy", rf.to_a, c["fft"][2], 2)
      assert_close("#{name}: fft(axis: #{axis}) matches NumPy", ff.to_a, c["fft"][2], 2)
      assert_close("#{name}: ifft(axis: #{axis}) matches NumPy", iff.to_a, c["ifft"][2], 2)
      assert_close("#{name}: ifft(fft(x)).real round-trips", ff.ifft(axis: axis).real.to_a, c["in"][2], 1)
      assert_close("#{name}: rfft(axis: #{axis}).irfft(axis: #{axis}) round-trips", rf.irfft(axis: axis).to_a, c["in"][2], 1)
      assert_close("#{name}: rfft(axis: #{axis}).irfft(axis: #{axis}, n: #{shape[axis]}) round-trips",
                   rf.irfft(axis: axis, n: shape[axis]).to_a, c["in"][2], 1)
    elsif name.start_with?("fft_complex_")
      axis = c["args"][0].to_i
      z = fixture_operand(c["in"])
      shape = c["in"][1]
      ff = z.fft(axis: axis)
      iff = z.ifft(axis: axis)
      assert_true("#{name}: fft/ifft classes and shapes",
                  ff.class == GPU::SComplex && ff.shape == shape &&
                  iff.class == GPU::SComplex && iff.shape == shape,
                  [ff.class, ff.shape, iff.class, iff.shape].inspect)
      assert_close("#{name}: fft(axis: #{axis}) matches NumPy", ff.to_a, c["fft"][2], 2)
      assert_close("#{name}: ifft(axis: #{axis}) matches NumPy", iff.to_a, c["ifft"][2], 2)
      assert_close("#{name}: ifft(fft(z)) round-trips", ff.ifft(axis: axis).to_a, c["in"][2], 2)
      assert_close("#{name}: fft(ifft(z)) round-trips", iff.fft(axis: axis).to_a, c["in"][2], 2)
    elsif name.start_with?("shift_real_") || name.start_with?("shift_complex_")
      axes = parse_axes_spec(c["args"][0])
      x = fixture_operand(c["in"])
      is_c = name.start_with?("shift_complex_")
      got_f = axes.nil? ? x.fftshift : x.fftshift(axes: axes)
      got_i = axes.nil? ? x.ifftshift : x.ifftshift(axes: axes)
      assert_eq("#{name}: fftshift keeps class and shape", [x.class, x.shape], [got_f.class, got_f.shape])
      assert_eq("#{name}: ifftshift keeps class and shape", [x.class, x.shape], [got_i.class, got_i.shape])
      assert_eq("#{name}: fftshift matches NumPy", c["fftshift"][2], got_f.to_a.flatten)
      assert_eq("#{name}: ifftshift matches NumPy", c["ifftshift"][2], got_i.to_a.flatten)
      assert_eq("#{name}: ifftshift(fftshift(x)) == x",
                c["in"][2], (axes.nil? ? got_f.ifftshift : got_f.ifftshift(axes: axes)).to_a.flatten) if axes != [0, 0]
      if !is_c && axes == [0, 0]
        assert_eq("#{name}: ifftshift(fftshift(x)) == x (duplicate axis)",
                  c["in"][2], got_f.ifftshift(axes: axes).to_a.flatten)
      end
    elsif name.start_with?("rfftfreq_")
      n = c["args"][0].to_i
      d = c["args"][1].to_f
      want = c["want"][2]
      f1 = d == 1.0 ? GPU.rfftfreq(n) : GPU.rfftfreq(n, d)
      f2 = d == 1.0 ? GPU::SFloat.rfftfreq(n) : GPU::SFloat.rfftfreq(n, d)
      assert_eq("#{name}: class and shape", [GPU::SFloat, [n / 2 + 1]], [f1.class, f1.shape])
      assert_eq("#{name}: GPU.rfftfreq == GPU::SFloat.rfftfreq", f2.to_a, f1.to_a)
      worst = (0...want.size).map { |i| (f1.to_a[i] - want[i]).abs / [want[i].abs, 1e-30].max }.max
      assert_true("#{name}: matches numpy.fft.rfftfreq", n == 1 ? f1.to_a == [0.0] : worst <= 1e-7, "relative error #{worst}")
    elsif name.start_with?("window_")
      wname = c["args"][0]
      m = c["args"][1].to_i
      want = c["want"][2]
      w1 = GPU.send(wname, m)
      w2 = GPU::SFloat.send(wname, m)
      assert_eq("#{name}: class and shape", [GPU::SFloat, [m]], [w1.class, w1.shape])
      assert_eq("#{name}: GPU.#{wname} == GPU::SFloat.#{wname}", w2.to_a, w1.to_a)
      assert_eq("#{name}: hann alias matches hanning", GPU.hann(m).to_a, w1.to_a) if wname == "hanning"
      assert_eq("#{name}: SFloat.hann alias matches hanning", GPU::SFloat.hann(m).to_a, w1.to_a) if wname == "hanning"
      if m == 0
        assert_eq("#{name}: empty array", [], w1.to_a)
      else
        worst = (0...m).map { |i| (w1.to_a[i] - want[i]).abs }.max
        assert_true("#{name}: matches numpy.#{wname}", worst <= 1e-6, "max abs error #{worst}")
      end
    else
      ng(name, "the test has no branch for this case")
    end
  end
else
  puts "SKIP the NumPy comparison of axis FFT / shift / windows: #{fafix} cannot be read (run from the gem's root, with mruby-io)"
end

# Negative axes, default axis: -1, fftshift on integer dtypes, and empty arrays
x2d = GPU::SFloat.new(4, 8).seq
assert_close("rfft(axis: -1) matches rfft(axis: 1)", x2d.rfft(axis: -1).to_a, x2d.rfft(axis: 1).to_a, 2)
assert_close("rfft(axis: -2) matches rfft(axis: 0)", x2d.rfft(axis: -2).to_a, x2d.rfft(axis: 0).to_a, 2)
assert_close("fft default axis is -1", x2d.fft.to_a, x2d.fft(axis: 1).to_a, 2)
assert_close("ifft default axis is -1", x2d.ifft.to_a, x2d.ifft(axis: 1).to_a, 2)
assert_close("rfft(axis: 0).irfft(axis: 0) == x", x2d.rfft(axis: 0).irfft(axis: 0).to_a, x2d.to_a, 1)
assert_close("SFloat#irfft works on real input", x2d.irfft(axis: 1).to_a, x2d.ifft(axis: 1).real.to_a, 1)
assert_close("rfft(axis: 0) followed by rfft along axis 1 matches fft2",
             x2d.rfft(axis: 0).fft(axis: 1).to_a, x2d.fft2.to_a, 2)
assert_close("fft(axis: 1) followed by fft(axis: 0) matches fft2",
             x2d.fft(axis: 1).fft(axis: 0).to_a, x2d.fft2.to_a, 2)

# fftshift / ifftshift on UInt8, UInt16, Int32 (packed storage paths)
u8s = GPU::UInt8[[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
assert_eq("UInt8 fftshift keeps class and shifts", [GPU::UInt8, [[8, 9, 5, 6, 7], [3, 4, 0, 1, 2]]],
          [u8s.fftshift.class, u8s.fftshift.to_a])
assert_ints("UInt8 ifftshift(fftshift(x)) == x", u8s.to_a.flatten, u8s.fftshift.ifftshift.to_a.flatten)
u16s = GPU::UInt16[[10, 20, 30], [40, 50, 60], [70, 80, 90]]
assert_eq("UInt16 fftshift keeps class and shifts", [GPU::UInt16, [[90, 70, 80], [30, 10, 20], [60, 40, 50]]],
          [u16s.fftshift.class, u16s.fftshift.to_a])
assert_ints("UInt16 ifftshift(fftshift(x)) == x", u16s.to_a.flatten, u16s.fftshift.ifftshift.to_a.flatten)
i32s = GPU::Int32[-3, -2, -1, 0, 1, 2]
assert_eq("Int32 fftshift keeps class and shifts", [GPU::Int32, [0, 1, 2, -3, -2, -1]],
          [i32s.fftshift.class, i32s.fftshift.to_a])
assert_ints("Int32 ifftshift(fftshift(x)) == x", i32s.to_a, i32s.fftshift.ifftshift.to_a)
assert_eq("fftshift of empty array", [GPU::SFloat, [0, 4], []],
          [GPU::SFloat.new(0, 4).fftshift.class, GPU::SFloat.new(0, 4).fftshift.shape, GPU::SFloat.new(0, 4).fftshift.to_a])
assert_eq("rfft(axis: 1) of [0, 4] empty array", [GPU::SComplex, [0, 4], []],
          [GPU::SFloat.new(0, 4).rfft(axis: 1).class, GPU::SFloat.new(0, 4).rfft(axis: 1).shape, GPU::SFloat.new(0, 4).rfft(axis: 1).to_a])
assert_eq("irfft(axis: 1) of [0, 4] empty array", [GPU::SFloat, [0, 4], []],
          [GPU::SFloat.new(0, 4).irfft(axis: 1).class, GPU::SFloat.new(0, 4).irfft(axis: 1).shape, GPU::SFloat.new(0, 4).irfft(axis: 1).to_a])

if GPU.respond_to?(:profile)
  prof3 = GPU.profile do
    GPU::SFloat.new(3, 4).seq.fft(axis: 1).ifft(axis: 1).to_a
    GPU::SFloat.new(4, 4).seq.rfft(axis: 1).irfft(axis: 1).to_a
    GPU::SFloat.new(4, 4).seq.fftshift.ifftshift.to_a
  end
  assert_eq("axis FFT and shift dispatches are labelled",
            ["fft"] * 3 + ["ifft"] * 3 + ["rfft"] * 3 + ["irfft"] * 4 + ["fftshift", "ifftshift"],
            prof3.dispatches.map { |d| d[:label] })
end

# Errors for axis FFT, irfft, fftshift, rfftfreq, and windows
assert_raise("fft(axis: 2) on 2D -> IndexError", IndexError) { x2d.fft(axis: 2) }
assert_raise("ifft(axis: -3) on 2D -> IndexError", IndexError) { x2d.ifft(axis: -3) }
assert_raise("rfft(axis: 2) on 2D -> IndexError", IndexError) { x2d.rfft(axis: 2) }
assert_raise("irfft(axis: 2) on 2D -> IndexError", IndexError) { x2d.irfft(axis: 2) }
assert_raise("rfft on 2D without axis still raises GPU::ShapeError", GPU::ShapeError) { x2d.rfft }
assert_raise("fft on non-power-of-two axis -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(3, 4).fft(axis: 0) }
assert_raise("ifft on non-power-of-two axis -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(3, 4).ifft(axis: 0) }
assert_raise("rfft(axis: 0) on non-power-of-two axis -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(3, 4).rfft(axis: 0) }
assert_raise("fft on 0-length axis -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(0, 4).fft(axis: 0) }
assert_raise("fft on 4D SFloat -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 2, 2, 2).fft }
assert_raise("irfft with mismatched n -> GPU::ShapeError", GPU::ShapeError) { x2d.rfft(axis: 1).irfft(axis: 1, n: 16) }
assert_raise("irfft with n: 0 -> ArgumentError", ArgumentError) { x2d.rfft(axis: 1).irfft(axis: 1, n: 0) }
assert_raise("irfft with n: -2 -> ArgumentError", ArgumentError) { x2d.rfft(axis: 1).irfft(axis: 1, n: -2) }
assert_raise("irfft with non-Integer n -> TypeError", TypeError) { x2d.rfft(axis: 1).irfft(axis: 1, n: "8") }
assert_raise("fft with non-Integer axis -> TypeError", TypeError) { x2d.fft(axis: "0") }
assert_raise("fftshift(axes: 2) on 2D -> IndexError", IndexError) { x2d.fftshift(axes: 2) }
assert_raise("ifftshift(axes: [-3]) on 2D -> IndexError", IndexError) { x2d.ifftshift(axes: [-3]) }
assert_raise("fftshift(axes: 'bad') -> TypeError", TypeError) { x2d.fftshift(axes: "bad") }
assert_raise("fftshift(axes: ['bad']) -> TypeError", TypeError) { x2d.fftshift(axes: ["bad"]) }
assert_raise("rfftfreq(0) -> ArgumentError", ArgumentError) { GPU.rfftfreq(0) }
assert_raise("GPU::SFloat.rfftfreq(-1) -> ArgumentError", ArgumentError) { GPU::SFloat.rfftfreq(-1) }
assert_raise("hanning(-1) -> ArgumentError", ArgumentError) { GPU.hanning(-1) }
assert_raise("hann(-1) -> ArgumentError", ArgumentError) { GPU::SFloat.hann(-1) }
assert_raise("hamming(-1) -> ArgumentError", ArgumentError) { GPU.hamming(-1) }
assert_raise("blackman(-1) -> ArgumentError", ArgumentError) { GPU.blackman(-1) }
assert_raise("UInt8#fft -> NoMethodError", NoMethodError) { GPU::UInt8.new(4).fft }
assert_raise("SComplex#rfft(axis: 0) -> NoMethodError", NoMethodError) { x2d.fft2.rfft(axis: 0) }
end

run_fft_axis_tests

def run_3d_slice_assign_frombuffer_tests
  puts
  puts "== 3-D arrays, slice assignment, and frombuffer =="

  # ---- 3-D creation, metadata, to_a, reshape, slicing ----
  f3 = GPU::SFloat.new(2, 3, 4).seq
  assert_eq("3D SFloat shape/ndim/size", [[2, 3, 4], 3, 24], [f3.shape, f3.ndim, f3.size])
  assert_eq("3D SFloat.new([2, 3, 4])", [2, 3, 4], GPU::SFloat.new([2, 3, 4]).shape)
  assert_eq("3D zeros", Array.new(2) { Array.new(3) { [0.0, 0.0, 0.0, 0.0] } }, GPU::SFloat.zeros(2, 3, 4).to_a)
  assert_eq("3D ones", Array.new(2) { Array.new(2) { [1, 1] } }, GPU::UInt8.ones(2, 2, 2).to_a)
  assert_eq("3D fill", Array.new(2) { Array.new(3) { [7, 7] } }, GPU::Int32.new(2, 3, 2).fill(7).to_a)
  c3 = GPU::UInt16.cast([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
  assert_eq("3D UInt16 cast/to_a", [[2, 2, 2], 3, 8, [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]],
            [c3.shape, c3.ndim, c3.size, c3.to_a])
  assert_eq("3D cast to SFloat", [GPU::SFloat, [2, 2, 2], [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]],
            [c3.cast_to(GPU::SFloat).class, c3.cast_to(GPU::SFloat).shape, c3.cast_to(GPU::SFloat).to_a])
  assert_eq("3D reshape roundtrip", [2, 3, 4], f3.reshape(4, 6).reshape(2, 3, 4).shape)
  assert_eq("3D element index", 23.0, f3[1, 2, 3])
  assert_eq("3D negative index", 20.0, f3[-1, -1, -4])
  assert_eq("3D slice [0..1, 1..2, 1...3]", [[[5.0, 6.0], [9.0, 10.0]], [[17.0, 18.0], [21.0, 22.0]]],
            f3[0..1, 1..2, 1...3].to_a)
  assert_eq("3D slice drops int dim", [2, 4], f3[true, 1, true].shape)
  assert_eq("3D slice to 1D", [12.0, 16.0, 20.0], f3[1, true, 0].to_a)

  # ---- 3-D arithmetic, broadcasting (both pow2 and non-pow2), reductions ----
  row = GPU::SFloat[100.0, 200.0, 300.0, 400.0]
  b3 = f3 + row
  assert_eq("3D + 1D broadcast shape", [2, 3, 4], b3.shape)
  assert_eq("3D + 1D broadcast value", [100.0, 201.0, 302.0, 403.0], b3[0, 0, true].to_a)
  assert_eq("3D + 1D broadcast last row", [120.0, 221.0, 322.0, 423.0], b3[1, 2, true].to_a)
  plane = GPU::SFloat.new(2, 1, 1).seq(10, 10)
  assert_eq("3D + [2, 1, 1] broadcast", 43.0, (f3 + plane)[1, 2, 3])
  np3 = GPU::Int32.new(2, 3, 5).seq
  assert_eq("3D non-pow2 broadcast", 29 + 20, (np3 + GPU::Int32[[[0], [10], [20]]])[1, 2, 4])
  assert_eq("3D sum all", 276.0, f3.sum)
  assert_eq("3D sum axis: 0", [[12.0, 14.0, 16.0, 18.0], [20.0, 22.0, 24.0, 26.0], [28.0, 30.0, 32.0, 34.0]],
            f3.sum(axis: 0).to_a)
  assert_eq("3D sum axis: 1", [[12.0, 15.0, 18.0, 21.0], [48.0, 51.0, 54.0, 57.0]],
            f3.sum(axis: 1).to_a)
  assert_eq("3D sum axis: -1", [[6.0, 22.0, 38.0], [54.0, 70.0, 86.0]],
            f3.sum(axis: -1).to_a)
  assert_eq("3D mean axis: 2", [[1.5, 5.5, 9.5], [13.5, 17.5, 21.5]], f3.mean(axis: 2).to_a)
  assert_eq("3D max axis: 0", [[12.0, 13.0, 14.0, 15.0], [16.0, 17.0, 18.0, 19.0], [20.0, 21.0, 22.0, 23.0]],
            f3.max(axis: 0).to_a)
  assert_eq("3D min axis: 1", [[0.0, 1.0, 2.0, 3.0], [12.0, 13.0, 14.0, 15.0]], f3.min(axis: 1).to_a)
  assert_eq("3D argmax axis: 2", [[3, 3, 3], [3, 3, 3]], f3.argmax(axis: 2).to_a)
  assert_eq("3D argmin axis: 0", [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], f3.argmin(axis: 0).to_a)
  assert_eq("3D empty reduction along axis 1", [2, 4], GPU::SFloat.new(2, 0, 4).sum(axis: 1).shape)
  assert_eq("3D empty reduction along axis 2 (drops 0-axis)", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            GPU::SFloat.new(2, 3, 0).sum(axis: 2).to_a)
  assert_eq("3D empty reduction along axis 1 (keeps 0-axis)", [2, 0],
            GPU::SFloat.new(2, 3, 0).sum(axis: 1).shape)

  # ---- 3-D SComplex (backed by 4-D float32 buffer) ----
  z3 = GPU::SComplex.cast([[[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
                           [[[9, 10], [11, 12]], [[13, 14], [15, 16]]]])
  assert_eq("3D SComplex shape/ndim/size", [[2, 2, 2], 3, 8], [z3.shape, z3.ndim, z3.size])
  assert_eq("3D SComplex head(2)", [[1.0, 2.0], [3.0, 4.0]], z3.head(2))
  assert_eq("3D SComplex real/imag", [1.0, 2.0], [z3.real[0, 0, 0], z3.imag[0, 0, 0]])
  assert_eq("3D SComplex conj", [15.0, -16.0], z3.conj.to_a[1][1][1])
  assert_eq("3D SComplex + 1D real broadcast", [11.0, 2.0], (z3 + GPU::SFloat[10, 20]).to_a[0][0][0])
  assert_close("3D SComplex fft/ifft roundtrip", z3.fft(axis: 1).ifft(axis: 1).to_a, z3.to_a, 2)
  assert_eq("3D SComplex fftshift/ifftshift", z3.to_a, z3.fftshift.ifftshift.to_a)
  assert_raise("3D SComplex + 4D real -> GPU::ShapeError", GPU::ShapeError) { z3 + GPU::SFloat.new(1, 2, 2, 2) }
  assert_raise("4D SComplex cast -> GPU::ShapeError", GPU::ShapeError) { GPU::SComplex.cast([[[[[1, 2]]]]]) }

  # ---- Slice assignment: 1D / 2D / 3D / 4D, scalar / NArray / nested Array ----
  v = GPU::Int32.new(6).seq
  ret = (v[1..3] = 99)
  assert_eq("1D slice assign scalar return and values", [99, [0, 99, 99, 99, 4, 5]], [ret, v.to_a])
  v[-2] = -7
  assert_eq("1D negative element assign", [0, 99, 99, 99, -7, 5], v.to_a)
  v[2...4] = GPU::Int32[10, 20]
  assert_eq("1D slice assign NArray", [0, 99, 10, 20, -7, 5], v.to_a)
  v[..1] = [7, 8]
  assert_eq("1D open-begin slice assign Array", [7, 8, 10, 20, -7, 5], v.to_a)
  v[4..] = [30, 40]
  assert_eq("1D open-end slice assign Array", [7, 8, 10, 20, 30, 40], v.to_a)
  v[2...2] = 999
  assert_eq("1D empty slice assign no-op", [7, 8, 10, 20, 30, 40], v.to_a)
  v[true] = GPU::Int32[1, 2, 3, 4, 5, 6]
  assert_eq("1D all slice assign NArray", [1, 2, 3, 4, 5, 6], v.to_a)

  # Wait-for-batch interaction: GPU op before and after slice assign
  g = GPU::SFloat.new(4).seq * 2
  g[1..2] = 10.5
  assert_eq("slice assign after and before GPU dispatch", [1.0, 11.5, 11.5, 7.0], (g + 1).to_a)

  # 2D slice assignment
  m = GPU::SFloat.zeros(4, 5)
  m[1..2, 2..4] = GPU::SFloat[[1, 2, 3], [4, 5, 6]]
  assert_eq("2D block assign NArray", [[0.0, 0.0, 0.0, 0.0, 0.0],
                                       [0.0, 0.0, 1.0, 2.0, 3.0],
                                       [0.0, 0.0, 4.0, 5.0, 6.0],
                                       [0.0, 0.0, 0.0, 0.0, 0.0]], m.to_a)
  m[0, true] = 9
  assert_eq("2D row assign scalar", [9.0, 9.0, 9.0, 9.0, 9.0], m[0, true].to_a)
  m[true, 0] = [10, 20, 30, 40]
  assert_eq("2D col assign Array", [10.0, 20.0, 30.0, 40.0], m[true, 0].to_a)
  m[2..3, 1..3] = GPU::SFloat[7, 8, 9]
  assert_eq("2D block broadcast 1D NArray", [[20.0, 0.0, 1.0, 2.0, 3.0],
                                             [30.0, 7.0, 8.0, 9.0, 6.0],
                                             [40.0, 7.0, 8.0, 9.0, 0.0]], m[1..3, true].to_a)
  m[3, 4] = 42.5
  assert_eq("2D element assign float", 42.5, m[3, 4])

  # 3D and 4D slice assignment
  t3 = GPU::Int32.zeros(2, 3, 4)
  t3[1, 0..1, 1..2] = [[11, 12], [13, 14]]
  assert_eq("3D slice assign nested Array", [[[0, 11, 12, 0], [0, 13, 14, 0], [0, 0, 0, 0]]],
            t3[1..1, true, true].to_a)
  t3[0..1, 2, true] = 5
  assert_eq("3D slice assign scalar across outer dim", [[5, 5, 5, 5], [5, 5, 5, 5]],
            t3[true, 2, true].to_a)
  t4 = GPU::UInt8.zeros(2, 2, 2, 2)
  t4[1, true, 0, true] = [[1, 2], [3, 4]]
  assert_eq("4D slice assign nested Array", [[1, 2], [3, 4]], t4[1, true, 0, true].to_a)

  # Packed UInt8 / UInt16 + cross-dtype conversion + big integers + self-aliasing
  u8 = GPU::UInt8.zeros(5)
  u8[1..3] = GPU::SFloat[300.7, -5.2, Float::NAN]
  assert_eq("UInt8 slice assign from SFloat truncates/saturates/NaN->0", [0, 255, 0, 0, 0], u8.to_a)
  u8[0..2] = GPU::Int32[-1, 256, 42]
  assert_eq("UInt8 slice assign from Int32 wraps", [255, 0, 42, 0, 0], u8.to_a)
  u8[3..4] = 2**64 + 9
  assert_eq("UInt8 slice assign big integer wraps", [255, 0, 42, 9, 9], u8.to_a)
  u16 = GPU::UInt16.zeros(4)
  u16[1..2] = [70000, -2]
  assert_eq("UInt16 slice assign wraps", [0, 4464, 65534, 0], u16.to_a)
  sf = GPU::SFloat.zeros(3)
  sf[true] = GPU::UInt8[1, 2, 3]
  assert_eq("SFloat slice assign from UInt8", [1.0, 2.0, 3.0], sf.to_a)
  sa = GPU::Int32.new(2, 2).seq(1)
  sa[true, true] = sa
  assert_eq("slice assign self-aliasing", [[1, 2], [3, 4]], sa.to_a)

  # Slice assign zero-element destination
  e2 = GPU::SFloat.new(0, 3)
  e2[true, true] = GPU::SFloat.new(1, 3)
  assert_eq("empty slice assign broadcast no-op", [0, 3], e2.shape)
  e2[true, true] = 5.0
  assert_eq("empty slice assign scalar no-op", [], e2.to_a)

  # Slice assign errors
  assert_raise("[]= wrong index count -> IndexError", IndexError) { m[0] = 1 }
  assert_raise("[]= 0 indices -> IndexError", IndexError) { m[] = 1 }
  assert_raise("[]= out of range int -> IndexError", IndexError) { m[9, 0] = 1 }
  assert_raise("[]= out of range range -> RangeError", RangeError) { m[0..9, 0] = 1 }
  assert_raise("[]= bad shape NArray -> GPU::ShapeError", GPU::ShapeError) { m[0..1, 0..1] = GPU::SFloat.ones(2, 3) }
  assert_raise("[]= extra leading dim -> GPU::ShapeError", GPU::ShapeError) { v[0..1] = GPU::Int32[[1, 2]] }
  assert_raise("[]= ragged nested Array -> GPU::ShapeError", GPU::ShapeError) { m[0..1, 0..1] = [[1, 2], [3]] }
  assert_raise("[]= bad RHS type -> TypeError", TypeError) { m[0..1, 0..1] = "bad" }
  assert_raise("[]= Array to single element -> TypeError", TypeError) { m[0, 0] = [1] }
  assert_raise("[]= NArray to single element -> TypeError", TypeError) { m[0, 0] = GPU::SFloat[1] }
  assert_raise("[]= SComplex receiver -> NoMethodError", NoMethodError) { z3[0] = 1 }
  assert_raise("[]= SComplex RHS -> TypeError", TypeError) { m[0..1, 0..1] = GPU::SComplex.cast([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]) }
  assert_raise("[]= empty RHS into non-empty slice -> GPU::ShapeError", GPU::ShapeError) { v[0..1] = [] }

  # ---- frombuffer (all dtypes + SComplex, embedded NULs, count/offset, errors) ----
  fb_u8 = GPU::UInt8.frombuffer("\x00\x01\x02\xff")
  assert_eq("UInt8.frombuffer", [GPU::UInt8, [4], [0, 1, 2, 255]], [fb_u8.class, fb_u8.shape, fb_u8.to_a])
  fb_u16 = GPU::UInt16.frombuffer("\x01\x00\x02\x01\x00\x00")
  assert_eq("UInt16.frombuffer", [GPU::UInt16, [3], [1, 258, 0]], [fb_u16.class, fb_u16.shape, fb_u16.to_a])
  fb_i32 = GPU::Int32.frombuffer("\x01\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x80")
  assert_eq("Int32.frombuffer", [GPU::Int32, [3], [1, -1, -2147483648]], [fb_i32.class, fb_i32.shape, fb_i32.to_a])
  # IEEE 754 little-endian: 1.0, -2.0, 0.5, 0.0
  fbytes = "\x00\x00\x80\x3f\x00\x00\x00\xc0\x00\x00\x00\x3f\x00\x00\x00\x00"
  fb_f32 = GPU::SFloat.frombuffer(fbytes)
  assert_eq("SFloat.frombuffer with embedded NULs", [GPU::SFloat, [4], [1.0, -2.0, 0.5, 0.0]],
            [fb_f32.class, fb_f32.shape, fb_f32.to_a])
  fb_c = GPU::SComplex.frombuffer(fbytes)
  assert_eq("SComplex.frombuffer", [GPU::SComplex, [2], [[1.0, -2.0], [0.5, 0.0]]],
            [fb_c.class, fb_c.shape, fb_c.to_a])
  # count and offset (including unaligned byte offset)
  assert_eq("frombuffer count", [1.0, -2.0], GPU::SFloat.frombuffer(fbytes, count: 2).to_a)
  assert_eq("frombuffer offset", [0.5, 0.0], GPU::SFloat.frombuffer(fbytes, offset: 8).to_a)
  assert_eq("frombuffer count + offset", [-2.0, 0.5], GPU::SFloat.frombuffer(fbytes, count: 2, offset: 4).to_a)
  assert_eq("frombuffer unaligned offset", [1.0], GPU::SFloat.frombuffer("\x99\x00\x00\x80\x3f", offset: 1).to_a)
  assert_eq("frombuffer count: 0", [0], GPU::SFloat.frombuffer("", count: 0).shape)
  assert_eq("frombuffer empty string", [], GPU::SFloat.frombuffer("").to_a)
  assert_eq("SComplex.frombuffer empty", [GPU::SComplex, [0], []],
            [GPU::SComplex.frombuffer("").class, GPU::SComplex.frombuffer("").shape, GPU::SComplex.frombuffer("").to_a])
  assert_eq("frombuffer offset == bytesize", [], GPU::UInt8.frombuffer("\x01\x02", offset: 2).to_a)
  assert_eq("frombuffer reshape to 3D", [2, 1, 2], fb_f32.reshape(2, 1, 2).shape)
  # Copy semantics: mutating source String does not affect GPU array
  mutable = "\x01\x02\x03\x04".dup
  fb_copy = GPU::UInt8.frombuffer(mutable)
  mutable.setbyte(0, 99) if mutable.respond_to?(:setbyte)
  assert_eq("frombuffer copies bytes", [1, 2, 3, 4], fb_copy.to_a)

  # frombuffer errors
  assert_raise("NArray.frombuffer -> TypeError", TypeError) { GPU::NArray.frombuffer("\x01") }
  assert_raise("frombuffer non-String -> TypeError", TypeError) { GPU::SFloat.frombuffer(123) }
  assert_raise("frombuffer non-Integer count -> TypeError", TypeError) { GPU::SFloat.frombuffer(fbytes, count: nil) }
  assert_raise("frombuffer non-Integer offset -> TypeError", TypeError) { GPU::SFloat.frombuffer(fbytes, offset: nil) }
  assert_raise("frombuffer count < -1 -> ArgumentError", ArgumentError) { GPU::UInt8.frombuffer("\x01", count: -2) }
  assert_raise("frombuffer offset < 0 -> ArgumentError", ArgumentError) { GPU::UInt8.frombuffer("\x01", offset: -1) }
  assert_raise("frombuffer offset > bytesize -> ArgumentError", ArgumentError) { GPU::UInt8.frombuffer("\x01\x02", offset: 3) }
  assert_raise("frombuffer size not multiple of 4 -> ArgumentError", ArgumentError) { GPU::SFloat.frombuffer("\x01\x02\x03") }
  assert_raise("frombuffer complex size not multiple of 8 -> ArgumentError", ArgumentError) { GPU::SComplex.frombuffer("\x00\x00\x80\x3f") }
  assert_raise("frombuffer unaligned offset leaves remainder -> ArgumentError", ArgumentError) { GPU::SFloat.frombuffer("\x00\x00\x80\x3f", offset: 1) }
  assert_raise("frombuffer count exceeds bytes -> ArgumentError", ArgumentError) { GPU::UInt16.frombuffer("\x01\x00\x02\x00", count: 3) }
  assert_raise("frombuffer big integer count -> ArgumentError", ArgumentError) { GPU::UInt8.frombuffer("\x01", count: 2**64) }
  assert_raise("frombuffer big integer offset -> ArgumentError", ArgumentError) { GPU::UInt8.frombuffer("\x01", offset: 2**64) }
end

run_3d_slice_assign_frombuffer_tests

def run_math_compare_where_coerce_tests
  puts "\n== element-wise math, comparisons, GPU.where, and coerce =="
  inf = 1.0 / 0.0
  ninf = -1.0 / 0.0
  nan = 0.0 / 0.0

  # ---- Element-wise math: sin, cos, sqrt, exp, log, abs ----
  xs = GPU::SFloat[-3.0, -1.5, -0.5, 0.0, 0.25, 1.0, 2.0, 4.0, 10.0]
  # Reference values computed with NumPy float32
  assert_ary("SFloat#sin vs NumPy",
             [-0.14112000, -0.99749500, -0.47942555, 0.0, 0.24740396, 0.84147102, 0.90929741, -0.75680250, -0.54402107],
             xs.sin.to_a, 1e-4)
  assert_ary("SFloat#cos vs NumPy",
             [-0.98999250, 0.07073720, 0.87758255, 1.0, 0.96891242, 0.54030228, -0.41614681, -0.65364361, -0.83907151],
             xs.cos.to_a, 1e-4)
  assert_ary("SFloat#exp vs NumPy",
             [0.04978707, 0.22313017, 0.60653067, 1.0, 1.28402543, 2.71828175, 7.38905621, 54.598148, 22026.465],
             xs.exp.to_a, 1e-2)

  sq = xs.sqrt.to_a
  assert_true("SFloat#sqrt negative -> NaN", sq[0].nan? && sq[1].nan? && sq[2].nan?, sq.inspect)
  assert_ary("SFloat#sqrt non-negative vs NumPy",
             [0.0, 0.5, 1.0, 1.41421354, 2.0, 3.16227770], sq[3..8], 1e-5)

  lg = xs.log.to_a
  assert_true("SFloat#log negative -> NaN, 0 -> -Inf",
              lg[0].nan? && lg[1].nan? && lg[2].nan? && lg[3] == ninf, lg.inspect)
  assert_ary("SFloat#log positive vs NumPy",
             [-1.38629436, 0.0, 0.69314718, 1.38629436, 2.30258512], lg[4..8], 1e-4)

  # Special IEEE-754 inputs for math functions
  sp = GPU::SFloat[nan, inf, ninf, 0.0, -0.0, 100.0, -200.0]
  sp_sin = sp.sin.to_a
  assert_true("sin(NaN, +Inf, -Inf) -> NaN", sp_sin[0].nan? && sp_sin[1].nan? && sp_sin[2].nan?, sp_sin.inspect)
  sp_cos = sp.cos.to_a
  assert_true("cos(NaN, +Inf, -Inf) -> NaN", sp_cos[0].nan? && sp_cos[1].nan? && sp_cos[2].nan?, sp_cos.inspect)
  sp_sqrt = sp.sqrt.to_a
  assert_true("sqrt(NaN, +Inf, -Inf, +0, -0)",
              sp_sqrt[0].nan? && sp_sqrt[1] == inf && sp_sqrt[2].nan? && sp_sqrt[3] == 0.0 && sp_sqrt[4] == 0.0,
              sp_sqrt.inspect)
  sp_exp = sp.exp.to_a
  assert_true("exp(NaN, +Inf, -Inf, 100, -200)",
              sp_exp[0].nan? && sp_exp[1] == inf && sp_exp[2] == 0.0 && sp_exp[5] == inf && sp_exp[6] == 0.0,
              sp_exp.inspect)
  sp_log = sp.log.to_a
  assert_true("log(NaN, +Inf, -Inf, +0, -0)",
              sp_log[0].nan? && sp_log[1] == inf && sp_log[2].nan? && sp_log[3] == ninf && sp_log[4] == ninf,
              sp_log.inspect)

  # Math on integer dtypes promotes to GPU::SFloat and preserves multi-dim shape
  u8m = GPU::UInt8[[0, 1], [4, 9]]
  assert_eq("UInt8#sqrt class & shape", [GPU::SFloat, [2, 2]], [u8m.sqrt.class, u8m.sqrt.shape])
  assert_ary("UInt8#sqrt values", [0.0, 1.0, 2.0, 3.0], u8m.sqrt.to_a.flatten, 1e-5)
  assert_ary("UInt16#exp", [1.0, 2.7182817], GPU::UInt16[0, 1].exp.to_a, 1e-4)
  assert_ary("Int32#cos", [1.0, 0.5403023], GPU::Int32[0, 1].cos.to_a, 1e-4)
  assert_ary("Int32#sin", [0.0, 0.8414710], GPU::Int32[0, 1].sin.to_a, 1e-4)
  assert_ary("Int32#log", [0.0, 0.6931472], GPU::Int32[1, 2].log.to_a, 1e-4)

  # Real #abs keeps dtype (SFloat, Int32, UInt8, UInt16)
  fa = GPU::SFloat[-3.5, -0.0, 0.0, 2.25, ninf, inf, nan].abs
  assert_eq("SFloat#abs class", GPU::SFloat, fa.class)
  fat = fa.to_a
  assert_true("SFloat#abs values + special",
              fat[0] == 3.5 && fat[1] == 0.0 && fat[2] == 0.0 && fat[3] == 2.25 &&
              fat[4] == inf && fat[5] == inf && fat[6].nan?, fat.inspect)
  ia = GPU::Int32[-5, 0, 7, -2147483648].abs
  assert_eq("Int32#abs class & values (INT32_MIN wraps)", [GPU::Int32, [5, 0, 7, -2147483648]], [ia.class, ia.to_a])
  u8a = GPU::UInt8[0, 1, 255].abs
  assert_eq("UInt8#abs class & values", [GPU::UInt8, [0, 1, 255]], [u8a.class, u8a.to_a])
  u16a = GPU::UInt16[0, 42, 65535].abs
  assert_eq("UInt16#abs class & values", [GPU::UInt16, [0, 42, 65535]], [u16a.class, u16a.to_a])
  assert_eq("empty array math", [GPU::SFloat, [0], []], [GPU::SFloat.new(0).sin.class, GPU::SFloat.new(0).sin.shape, GPU::SFloat.new(0).sin.to_a])

  # ---- Element-wise comparisons -> GPU::UInt8 (0/1) ----
  ca = GPU::SFloat[1.0, 2.0, 3.0, 4.0]
  cb = GPU::SFloat[2.0, 2.0, 1.0, 4.0]
  assert_eq("eq class & values", [GPU::UInt8, [0, 1, 0, 1]], [ca.eq(cb).class, ca.eq(cb).to_a])
  assert_eq("ne values", [1, 0, 1, 0], ca.ne(cb).to_a)
  assert_eq("< values", [1, 0, 0, 0], (ca < cb).to_a)
  assert_eq("<= values", [1, 1, 0, 1], (ca <= cb).to_a)
  assert_eq("> values", [0, 0, 1, 0], (ca > cb).to_a)
  assert_eq(">= values", [0, 1, 1, 1], (ca >= cb).to_a)
  assert_eq("lt/le/gt/ge aliases", [[1, 0, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0], [0, 1, 1, 1]],
            [ca.lt(cb).to_a, ca.le(cb).to_a, ca.gt(cb).to_a, ca.ge(cb).to_a])

  # Comparisons with scalars, broadcasting, and mixed dtypes
  assert_eq("SFloat > scalar", [0, 0, 1, 1], (ca > 2.0).to_a)
  assert_eq("SFloat <= int scalar", [1, 1, 0, 0], (ca <= 2).to_a)
  assert_eq("Int32 eq scalar", [0, 1, 0], GPU::Int32[-1, 0, 1].eq(0).to_a)
  assert_eq("UInt8 < UInt16", [1, 0, 0], (GPU::UInt8[10, 200, 255] < GPU::UInt16[100, 200, 100]).to_a)
  assert_eq("UInt8 > Int32 negative", [1, 1, 0], (GPU::UInt8[0, 5, 10] > GPU::Int32[-1, 0, 10]).to_a)
  assert_eq("Int32 == SFloat", [1, 0, 1], GPU::Int32[1, 2, 3].eq(GPU::SFloat[1.0, 2.5, 3.0]).to_a)
  assert_eq("broadcast 2D cmp exact", [[1, 0, 0], [1, 0, 0]],
            (GPU::Int32[[1, 2, 3], [4, 5, 6]] < GPU::Int32[[2], [5]]).to_a)
  assert_eq("comparison empty array", [GPU::UInt8, [0], []],
            [(GPU::SFloat.new(0) < 1.0).class, (GPU::SFloat.new(0) < 1.0).shape, (GPU::SFloat.new(0) < 1.0).to_a])

  # NaN and -0.0 comparison semantics (IEEE-754 / NumPy)
  cn = GPU::SFloat[nan, 1.0, -0.0, inf]
  cm = GPU::SFloat[nan, nan, 0.0, inf]
  assert_eq("NaN eq", [0, 0, 1, 1], cn.eq(cm).to_a)
  assert_eq("NaN ne", [1, 1, 0, 0], cn.ne(cm).to_a)
  assert_eq("NaN <", [0, 0, 0, 0], (cn < cm).to_a)
  assert_eq("NaN <=", [0, 0, 1, 1], (cn <= cm).to_a)
  assert_eq("NaN >", [0, 0, 0, 0], (cn > cm).to_a)
  assert_eq("NaN >=", [0, 0, 1, 1], (cn >= cm).to_a)
  assert_eq("NaN ne scalar", [1, 0, 1, 1], cn.ne(1.0).to_a)
  assert_eq("NaN < scalar", [0, 0, 1, 0], (cn < 1.0).to_a)

  # Ruby == / != preserved so Array/Hash equality never breaks
  assert_true("== is identity (same)", ca == ca)
  assert_true("== is identity (distinct)", !(ca == cb))
  assert_true("!= is identity", ca != cb)
  assert_true("Array == works", [ca, cb] == [ca, cb] && !([ca] == [cb]))
  assert_true("== nil is false", !(ca == nil))

  # ---- GPU.where(cond, a, b) ----
  w_x = GPU::SFloat[-2.0, -0.5, 0.0, 1.5, 3.0]
  relu = GPU.where(w_x > 0.0, w_x, 0.0)
  assert_eq("GPU.where ReLU (array, scalar)", [GPU::SFloat, [0.0, 0.0, 0.0, 1.5, 3.0]], [relu.class, relu.to_a])
  assert_eq("GPU.where (scalar, array)", [GPU::SFloat, [10.0, 10.0, 0.0, 1.5, 3.0]],
            [GPU.where(w_x < 0.0, 10.0, w_x).class, GPU.where(w_x < 0.0, 10.0, w_x).to_a])
  assert_eq("GPU.where (int scalar, int scalar) -> Int32", [GPU::Int32, [1, 1, 0, 0, 0]],
            [GPU.where(w_x < 0.0, 1, 0).class, GPU.where(w_x < 0.0, 1, 0).to_a])
  assert_eq("GPU.where (float scalar, int scalar) -> SFloat", [GPU::SFloat, [1.5, 1.5, 0.0, 0.0, 0.0]],
            [GPU.where(w_x < 0.0, 1.5, 0).class, GPU.where(w_x < 0.0, 1.5, 0).to_a])
  assert_eq("GPU.where (array, array) promotion U8/I32 -> I32", [GPU::Int32, [1, -20, 3, -40]],
            [GPU.where(GPU::UInt8[1, 0, 2, 0], GPU::UInt8[1, 2, 3, 4], GPU::Int32[-10, -20, -30, -40]).class,
             GPU.where(GPU::UInt8[1, 0, 2, 0], GPU::UInt8[1, 2, 3, 4], GPU::Int32[-10, -20, -30, -40]).to_a])
  assert_eq("GPU.where (UInt8, int scalar) keeps UInt8", [GPU::UInt8, [10, 99, 30]],
            [GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt8[10, 20, 30], 99).class,
             GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt8[10, 20, 30], 99).to_a])
  assert_eq("GPU.where (UInt16, int scalar) keeps UInt16", [GPU::UInt16, [500, 1000, 700]],
            [GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt16[500, 600, 700], 1000).class,
             GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt16[500, 600, 700], 1000).to_a])
  assert_eq("GPU.where (UInt8, float scalar) -> SFloat", [GPU::SFloat, [10.0, 0.5, 30.0]],
            [GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt8[10, 20, 30], 0.5).class,
             GPU.where(GPU::UInt8[1, 0, 1], GPU::UInt8[10, 20, 30], 0.5).to_a])

  # 3-way broadcasting across cond, a, b
  wc = GPU::UInt8[[1], [0]]                  # [2, 1]
  wa = GPU::Int32[10, 20, 30]                # [3]
  wb = GPU::Int32[[100, 200, 300], [400, 500, 600]] # [2, 3]
  assert_eq("GPU.where 3-way broadcast", [[10, 20, 30], [400, 500, 600]], GPU.where(wc, wa, wb).to_a)

  # SFloat cond truthiness: +/-0.0 is false, non-zero and NaN are true (NumPy)
  assert_eq("GPU.where float cond truthiness (NaN true, -0.0 false)", [0, 0, 1, 1, 1],
            GPU.where(GPU::SFloat[0.0, -0.0, 0.5, -1.0, nan], 1, 0).to_a)
  assert_eq("GPU.where empty", [GPU::SFloat, [0], []],
            [GPU.where(GPU::UInt8.new(0), 1.0, 0.0).class, GPU.where(GPU::UInt8.new(0), 1.0, 0.0).shape,
             GPU.where(GPU::UInt8.new(0), 1.0, 0.0).to_a])

  # ---- Left-hand scalar arithmetic & comparisons via coerce ----
  sf = GPU::SFloat[1.0, 2.0, 4.0]
  assert_ary("2.0 * SFloat", [2.0, 4.0, 8.0], (2.0 * sf).to_a)
  assert_ary("1 + SFloat", [2.0, 3.0, 5.0], (1 + sf).to_a)
  assert_ary("1.0 - SFloat", [0.0, -1.0, -3.0], (1.0 - sf).to_a)
  assert_ary("1.0 / SFloat", [1.0, 0.5, 0.25], (1.0 / sf).to_a)
  assert_ary("8 / SFloat", [8.0, 4.0, 2.0], (8 / sf).to_a)
  assert_ary("5 - SFloat", [4.0, 3.0, 1.0], (5 - sf).to_a)

  # Integer arrays with left-hand Integer vs Float scalars
  iv = GPU::Int32[2, -3, 0]
  assert_eq("1 + Int32 keeps Int32", [GPU::Int32, [3, -2, 1]], [(1 + iv).class, (1 + iv).to_a])
  assert_eq("10 - Int32 keeps Int32", [GPU::Int32, [8, 13, 10]], [(10 - iv).class, (10 - iv).to_a])
  assert_eq("3 * Int32 keeps Int32", [GPU::Int32, [6, -9, 0]], [(3 * iv).class, (3 * iv).to_a])
  assert_eq("10 / Int32 floor div & /0=0", [GPU::Int32, [5, -4, 0]], [(10 / iv).class, (10 / iv).to_a])
  assert_eq("1.0 - Int32 -> SFloat", [GPU::SFloat, [-1.0, 4.0, 1.0]], [(1.0 - iv).class, (1.0 - iv).to_a])
  assert_ary("1.0 / Int32 -> SFloat", [0.5, -1.0 / 3.0], (1.0 / GPU::Int32[2, -3]).to_a, 1e-6)
  assert_eq("1 - UInt8 wraps", [GPU::UInt8, [255, 1, 2]], [(1 - GPU::UInt8[2, 0, 255]).class, (1 - GPU::UInt8[2, 0, 255]).to_a])
  assert_eq("2 * UInt16 keeps UInt16", [GPU::UInt16, [2, 65534]], [(2 * GPU::UInt16[1, 32767]).class, (2 * GPU::UInt16[1, 32767]).to_a])

  # Left-hand scalar on GPU::SComplex
  cz = GPU::SComplex.cast([[1.0, 2.0], [3.0, -4.0]])
  assert_eq("2.0 * SComplex", [GPU::SComplex, [[2.0, 4.0], [6.0, -8.0]]], [(2.0 * cz).class, (2.0 * cz).to_a])
  assert_eq("1 + SComplex", [GPU::SComplex, [[2.0, 2.0], [4.0, -4.0]]], [(1 + cz).class, (1 + cz).to_a])
  assert_eq("1.0 - SComplex", [GPU::SComplex, [[0.0, -2.0], [-2.0, 4.0]]], [(1.0 - cz).class, (1.0 - cz).to_a])
  cdiv = (5.0 / cz).to_a
  assert_ary("5.0 / SComplex[0]", [1.0, -2.0], cdiv[0], 1e-5)
  assert_ary("5.0 / SComplex[1]", [0.6, 0.8], cdiv[1], 1e-5)

  # Left-hand scalar comparisons via coerce
  assert_eq("2 < SFloat", [0, 0, 1], (2 < sf).to_a)
  assert_eq("2 <= SFloat", [0, 1, 1], (2 <= sf).to_a)
  assert_eq("2 > SFloat", [1, 0, 0], (2 > sf).to_a)
  assert_eq("2 >= SFloat", [1, 1, 0], (2 >= sf).to_a)
  assert_eq("1.5 < Int32", [1, 0, 0], (1.5 < iv).to_a)

  # Big integer on the left
  assert_eq("2**40 + SFloat", [2.0**40], (2**40 + GPU::SFloat[0.0]).to_a)
  assert_raise("2**40 - Int32 -> RangeError", RangeError) { 2**40 - GPU::Int32[1] }

  # Errors
  assert_raise("SComplex#sin -> NoMethodError", NoMethodError) { cz.sin }
  assert_raise("SComplex#cos -> NoMethodError", NoMethodError) { cz.cos }
  assert_raise("SComplex#sqrt -> NoMethodError", NoMethodError) { cz.sqrt }
  assert_raise("SComplex#exp -> NoMethodError", NoMethodError) { cz.exp }
  assert_raise("SComplex#log -> NoMethodError", NoMethodError) { cz.log }
  assert_raise("SComplex#< -> NoMethodError", NoMethodError) { cz < 1 }
  assert_raise("SComplex#eq -> NoMethodError", NoMethodError) { cz.eq(1) }
  assert_raise("1 < SComplex -> NoMethodError", NoMethodError) { 1 < cz }
  assert_raise("cmp wrong type -> TypeError", TypeError) { sf < "x" }
  assert_raise("cmp bad shape -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat[1, 2] < GPU::SFloat[1, 2, 3] }
  assert_raise("cmp complex RHS -> TypeError", TypeError) { sf.eq(cz) }
  assert_raise("where non-NArray cond -> TypeError", TypeError) { GPU.where([1], 1, 0) }
  assert_raise("where bad a -> TypeError", TypeError) { GPU.where(GPU::UInt8[1], "x", 0) }
  assert_raise("where bad b -> TypeError", TypeError) { GPU.where(GPU::UInt8[1], 1, nil) }
  assert_raise("where complex cond -> TypeError", TypeError) { GPU.where(cz, 1, 0) }
  assert_raise("where complex a -> TypeError", TypeError) { GPU.where(GPU::UInt8[1, 0], cz, 0) }
  assert_raise("where broadcast mismatch -> GPU::ShapeError", GPU::ShapeError) { GPU.where(GPU::UInt8[1, 0], GPU::SFloat[1, 2, 3], 0.0) }
  assert_raise("coerce non-Numeric -> TypeError", TypeError) { sf.coerce("x") }
end

run_math_compare_where_coerce_tests

# ---- #45: prod, ptp, var, std, keepdims:, multi-axis reductions, and SComplex#angle ----
def run_reduction_ext_and_angle_tests
  nan = 0.0 / 0.0
  inf = 1.0 / 0.0
  pi  = Math::PI

  # ---- prod ----
  assert_near("SFloat 1D prod", 24.0, GPU::SFloat[1.0, 2.0, 3.0, 4.0].prod, 1e-6)
  assert_eq("SFloat empty prod -> 1.0", [Float, 1.0], [GPU::SFloat.new(0).prod.class, GPU::SFloat.new(0).prod])
  assert_eq("Int32 empty prod -> 1", [Integer, 1], [GPU::Int32.new(0).prod.class, GPU::Int32.new(0).prod])
  assert_eq("UInt8 1D prod", 120, GPU::UInt8[1, 2, 3, 4, 5].prod)
  assert_eq("Int32 64-bit exact scalar prod", 10_000_000_000, GPU::Int32[100_000, 100_000].prod)
  assert_eq("Int32 negative 64-bit scalar prod", -12_000_000_000, GPU::Int32[-100_000, 120_000].prod)
  assert_eq("UInt16 64-bit exact scalar prod", 1_000_000_000_000, GPU::UInt16[10_000, 10_000, 10_000].prod)
  assert_eq("UInt8 long prod of ones (multi-pass)", 1, GPU::UInt8.new(5000).fill(1).prod)
  assert_near("SFloat multi-pass prod (2**20)", 1048576.0, GPU::SFloat.new(20).fill(2.0).prod, 1e-3)
  assert_eq("Int32 prod with zero", 0, GPU::Int32[3, 4, 0, 5].prod)

  p2 = GPU::Int32[[1, 2, 3], [4, 5, 6]]
  assert_eq("Int32 prod(axis: 0)", [GPU::Int32, [4, 10, 18]], [p2.prod(axis: 0).class, p2.prod(axis: 0).to_a])
  assert_eq("Int32 prod(axis: 1)", [GPU::Int32, [6, 120]], [p2.prod(axis: 1).class, p2.prod(axis: 1).to_a])
  assert_eq("UInt8 prod(axis: 1) -> Int32", [GPU::Int32, [6, 120]],
            [GPU::UInt8[[1, 2, 3], [4, 5, 6]].prod(axis: 1).class, GPU::UInt8[[1, 2, 3], [4, 5, 6]].prod(axis: 1).to_a])
  assert_eq("SFloat prod along empty axis -> 1.0", [1.0, 1.0, 1.0], GPU::SFloat.new(3, 0).prod(axis: 1).to_a)
  assert_eq("Int32 prod along empty axis -> 1", [1, 1], GPU::Int32.new(2, 0).prod(axis: 1).to_a)

  # ---- ptp (max - min) ----
  assert_near("SFloat 1D ptp", 8.5, GPU::SFloat[1.5, 10.0, 3.0].ptp, 1e-6)
  assert_eq("UInt8 1D ptp", [Integer, 245], [GPU::UInt8[10, 255, 40].ptp.class, GPU::UInt8[10, 255, 40].ptp])
  assert_eq("UInt16 1D ptp", 60000, GPU::UInt16[5000, 65000, 12345].ptp)
  assert_eq("Int32 1D ptp", 15, GPU::Int32[-5, 10, 3].ptp)
  assert_eq("UInt8 ptp(axis: 0) keeps UInt8", [GPU::UInt8, [9, 20, 15]],
            [GPU::UInt8[[1, 30, 5], [10, 10, 20]].ptp(axis: 0).class,
             GPU::UInt8[[1, 30, 5], [10, 10, 20]].ptp(axis: 0).to_a])
  assert_eq("UInt16 ptp(axis: 1) keeps UInt16", [GPU::UInt16, [500, 1000]],
            [GPU::UInt16[[100, 600], [2000, 1000]].ptp(axis: 1).class,
             GPU::UInt16[[100, 600], [2000, 1000]].ptp(axis: 1).to_a])
  assert_true("SFloat ptp with NaN -> NaN", GPU::SFloat[1.0, nan, 5.0].ptp.nan?)
  assert_true("SFloat ptp with [Inf, Inf] -> NaN", GPU::SFloat[inf, inf].ptp.nan?)
  assert_eq("SFloat ptp with [1.0, Inf] -> Inf", inf, GPU::SFloat[1.0, inf].ptp)

  # ---- var and std ----
  v1 = GPU::SFloat[1.0, 2.0, 3.0]
  assert_near("SFloat var ddof: 0", 2.0 / 3.0, v1.var, 1e-6)
  assert_near("SFloat var ddof: 1", 1.0, v1.var(ddof: 1), 1e-6)
  assert_near("SFloat var ddof: 0.5", 0.8, v1.var(ddof: 0.5), 1e-6)
  assert_near("SFloat var ddof: -1", 0.5, v1.var(ddof: -1), 1e-6)
  assert_near("SFloat std ddof: 0", Math.sqrt(2.0 / 3.0), v1.std, 1e-6)
  assert_near("SFloat std ddof: 1", 1.0, v1.std(ddof: 1), 1e-6)
  assert_true("SFloat var ddof == n -> NaN", v1.var(ddof: 3).nan?)
  assert_true("SFloat std ddof > n -> NaN", v1.std(ddof: 5).nan?)
  assert_true("SFloat empty var -> NaN", GPU::SFloat.new(0).var.nan?)
  assert_true("SFloat empty std -> NaN", GPU::SFloat.new(0).std.nan?)
  assert_true("SFloat var with Inf -> NaN", GPU::SFloat[1.0, inf].var.nan?)
  assert_true("SFloat std with NaN -> NaN", GPU::SFloat[1.0, nan].std.nan?)

  # Two-pass centered variance avoids catastrophic cancellation on shifted values
  shifted = GPU::SFloat[1_000_000.0, 1_000_001.0, 1_000_002.0]
  assert_near("shifted SFloat var avoids cancellation", 2.0 / 3.0, shifted.var, 1e-5)
  assert_near("shifted SFloat std ddof: 1 avoids cancellation", 1.0, shifted.std(ddof: 1), 1e-5)

  # Integer inputs for var / std -> Float scalar or GPU::SFloat array
  u8v = GPU::UInt8[[1, 2], [3, 4]]
  assert_eq("UInt8 var scalar class", Float, u8v.var.class)
  assert_near("UInt8 var scalar value", 1.25, u8v.var, 1e-6)
  assert_eq("UInt8 var(axis: 0) class & values", [GPU::SFloat, [1.0, 1.0]], [u8v.var(axis: 0).class, u8v.var(axis: 0).to_a])
  assert_eq("UInt8 std(axis: 1, ddof: 1)", [GPU::SFloat, [Math.sqrt(0.5), Math.sqrt(0.5)].map { |x| (x * 10000).round }],
            [u8v.std(axis: 1, ddof: 1).class, u8v.std(axis: 1, ddof: 1).to_a.map { |x| (x * 10000).round }])
  assert_eq("SFloat var along empty axis -> NaN", 2, GPU::SFloat.new(2, 0).var(axis: 1).to_a.count { |x| x.nan? })
  assert_eq("SFloat var axis with ddof >= len -> NaN", 2, GPU::SFloat.new(2, 1).fill(5.0).var(axis: 1, ddof: 1).to_a.count { |x| x.nan? })

  # ---- Multi-axis reductions and keepdims: true (NumPy-verified fixtures) ----
  a3 = GPU::SFloat.new(2, 3, 4).seq
  assert_ary("3D sum(axis: [0, 2])", [60.0, 92.0, 124.0], a3.sum(axis: [0, 2]).to_a, 1e-5)
  assert_ary("3D sum(axis: [-1, 0]) order-independent", [60.0, 92.0, 124.0], a3.sum(axis: [-1, 0]).to_a, 1e-5)
  kd_sum = a3.sum(axis: [0, 2], keepdims: true)
  assert_eq("3D sum(axis: [0, 2], keepdims: true) shape & values",
            [[1, 3, 1], [[[60.0], [92.0], [124.0]]]], [kd_sum.shape, kd_sum.to_a])
  assert_ary("3D mean(axis: [0, 2])", [7.5, 11.5, 15.5], a3.mean(axis: [0, 2]).to_a, 1e-5)
  assert_ary("3D var(axis: [0, 2], ddof: 0)", [37.25, 37.25, 37.25], a3.var(axis: [0, 2]).to_a, 1e-4)
  assert_ary("3D var(axis: [0, 2], ddof: 1)", [42.57143, 42.57143, 42.57143], a3.var(axis: [0, 2], ddof: 1).to_a, 1e-4)
  assert_ary("3D std(axis: 1, ddof: 1) row 0", [4.0, 4.0, 4.0, 4.0], a3.std(axis: 1, ddof: 1).to_a[0], 1e-5)
  assert_ary("3D std(axis: 1, ddof: 1) row 1", [4.0, 4.0, 4.0, 4.0], a3.std(axis: 1, ddof: 1).to_a[1], 1e-5)
  assert_ary("3D prod(axis: [0, 1])", [208845.0, 665280.0, 1514205.0, 2949120.0], (a3 + 1.0).prod(axis: [0, 1]).to_a, 1.0)
  assert_ary("3D ptp(axis: [0, 2])", [15.0, 15.0, 15.0], a3.ptp(axis: [0, 2]).to_a, 1e-5)
  assert_eq("3D max(axis: [0, 1, 2]) -> scalar", 23.0, a3.max(axis: [0, 1, 2]))
  assert_eq("3D max(axis: [0, 1, 2], keepdims: true)", [[1, 1, 1], [[[23.0]]]],
            [a3.max(axis: [0, 1, 2], keepdims: true).shape, a3.max(axis: [0, 1, 2], keepdims: true).to_a])
  assert_eq("3D min(keepdims: true) (axis: nil)", [[1, 1, 1], [[[0.0]]]],
            [a3.min(keepdims: true).shape, a3.min(keepdims: true).to_a])
  assert_eq("3D argmax(axis: 1, keepdims: true)", [[2, 1, 4], [[[2, 2, 2, 2]], [[2, 2, 2, 2]]]],
            [a3.argmax(axis: 1, keepdims: true).shape, a3.argmax(axis: 1, keepdims: true).to_a])
  assert_eq("3D argmax(keepdims: true)", [[1, 1, 1], [[[23]]]],
            [a3.argmax(keepdims: true).shape, a3.argmax(keepdims: true).to_a])
  assert_eq("3D argmin(keepdims: true)", [[1, 1, 1], [[[0]]]],
            [a3.argmin(keepdims: true).shape, a3.argmin(keepdims: true).to_a])
  assert_eq("1D sum(axis: 0, keepdims: true)", [[1], [6.0]],
            [v1.sum(axis: 0, keepdims: true).shape, v1.sum(axis: 0, keepdims: true).to_a])
  assert_eq("1D var(keepdims: true)", [1], v1.var(keepdims: true).shape)
  assert_eq("4D sum(axis: [0, 2], keepdims: true) shape", [1, 2, 1, 4],
            GPU::SFloat.new(2, 2, 3, 4).seq.sum(axis: [0, 2], keepdims: true).shape)

  # keepdims: true enables broadcast normalization (a - a.mean(axis: 1, keepdims: true))
  mat = GPU::SFloat[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
  centered = mat - mat.mean(axis: 1, keepdims: true)
  assert_ary("centered row 0", [-1.0, 0.0, 1.0], centered.to_a[0], 1e-6)
  assert_ary("centered row 1", [-10.0, 0.0, 10.0], centered.to_a[1], 1e-5)

  # axis: [] (zero axes reduced) matches NumPy
  assert_eq("sum(axis: []) returns copy", [GPU::Int32, [2, 3], [[1, 2, 3], [4, 5, 6]]],
            [p2.sum(axis: []).class, p2.sum(axis: []).shape, p2.sum(axis: []).to_a])
  assert_eq("ptp(axis: []) returns zeros", [[0, 0, 0], [0, 0, 0]], p2.ptp(axis: []).to_a)
  assert_eq("var(axis: [], ddof: 0) returns zeros", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], mat.var(axis: []).to_a)
  assert_true("var(axis: [], ddof: 1) returns NaNs", mat.var(axis: [], ddof: 1).to_a.flatten.all? { |x| x.nan? })

  # ---- GPU::SComplex#angle ----
  z_card = GPU::SComplex.cast([
    [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0],
    [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]
  ])
  ang_card = z_card.angle
  assert_eq("SComplex#angle class & shape", [GPU::SFloat, [8]], [ang_card.class, ang_card.shape])
  assert_ary("SComplex#angle 8 directions",
             [0.0, pi / 2, pi, -pi / 2, pi / 4, 3 * pi / 4, -3 * pi / 4, -pi / 4],
             ang_card.to_a, 1e-5)

  # 2D and 3D SComplex#angle
  z2 = GPU::SComplex.cast([[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]]])
  assert_eq("2D SComplex#angle shape", [2, 2], z2.angle.shape)
  assert_ary("2D SComplex#angle row 0", [0.0, pi / 2], z2.angle.to_a[0], 1e-5)
  assert_ary("2D SComplex#angle row 1", [pi, -pi / 2], z2.angle.to_a[1], 1e-5)
  z3 = GPU::SComplex.cast([[[[1.0, 1.0], [-1.0, -1.0]]]])
  assert_eq("3D SComplex#angle shape", [1, 1, 2], z3.angle.shape)
  assert_ary("3D SComplex#angle values", [pi / 4, -3 * pi / 4], z3.angle.to_a[0][0], 1e-5)

  # IEEE-754 special values for SComplex#angle (matching np.angle)
  z_spec = GPU::SComplex.cast([
    [0.0, 0.0], [-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0],
    [inf, 0.0], [-inf, 0.0], [0.0, inf], [0.0, -inf],
    [inf, inf], [-inf, inf], [-inf, -inf], [inf, -inf],
    [nan, 1.0], [1.0, nan], [nan, inf]
  ])
  as = z_spec.angle.to_a
  assert_true("angle(+0+0i) == +0.0", as[0] == 0.0 && (1.0 / as[0]) > 0)
  assert_near("angle(-0+0i) == +pi", pi, as[1], 1e-5)
  assert_true("angle(+0-0i) == -0.0", as[2] == 0.0 && (1.0 / as[2]) < 0)
  assert_near("angle(-0-0i) == -pi", -pi, as[3], 1e-5)
  assert_true("angle(+inf+0i) == +0.0", as[4] == 0.0 && (1.0 / as[4]) > 0)
  assert_near("angle(-inf+0i) == +pi", pi, as[5], 1e-5)
  assert_near("angle(0+inf*i) == +pi/2", pi / 2, as[6], 1e-5)
  assert_near("angle(0-inf*i) == -pi/2", -pi / 2, as[7], 1e-5)
  assert_near("angle(+inf+inf*i) == +pi/4", pi / 4, as[8], 1e-5)
  assert_near("angle(-inf+inf*i) == +3pi/4", 3 * pi / 4, as[9], 1e-5)
  assert_near("angle(-inf-inf*i) == -3pi/4", -3 * pi / 4, as[10], 1e-5)
  assert_near("angle(+inf-inf*i) == -pi/4", -pi / 4, as[11], 1e-5)
  assert_true("angle(NaN, 1), (1, NaN), (NaN, Inf) -> NaN",
              as[12].nan? && as[13].nan? && as[14].nan?)

  # ---- Errors ----
  assert_raise("duplicate axis [0, 0] -> ArgumentError", ArgumentError) { mat.sum(axis: [0, 0]) }
  assert_raise("duplicate axis [0, -2] -> ArgumentError", ArgumentError) { mat.sum(axis: [0, -2]) }
  assert_raise("too many axes [0, 1, 0, 1, 0] -> ArgumentError", ArgumentError) { mat.sum(axis: [0, 1, 0, 1, 0]) }
  assert_raise("multi-axis OOB [0, 3] -> IndexError", IndexError) { mat.sum(axis: [0, 3]) }
  assert_raise("multi-axis non-int [0, '1'] -> TypeError", TypeError) { mat.sum(axis: [0, "1"]) }
  assert_raise("argmax multi-axis -> TypeError", TypeError) { mat.argmax(axis: [0, 1]) }
  assert_raise("argmin multi-axis -> TypeError", TypeError) { mat.argmin(axis: [0, 1]) }
  assert_raise("var bad ddof -> TypeError", TypeError) { mat.var(ddof: "1") }
  assert_raise("std bad ddof -> TypeError", TypeError) { mat.std(ddof: nil) }
  assert_raise("empty ptp -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(0).ptp }
  assert_raise("empty axis ptp -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 0).ptp(axis: 1) }
  assert_raise("SComplex#prod -> NoMethodError", NoMethodError) { z2.prod }
  assert_raise("SComplex#ptp -> NoMethodError", NoMethodError) { z2.ptp }
  assert_raise("SComplex#var -> NoMethodError", NoMethodError) { z2.var }
  assert_raise("SComplex#std -> NoMethodError", NoMethodError) { z2.std }
end

run_reduction_ext_and_angle_tests

# ---- #46: tiled float32 matmul (2-D and batched 3-D) and GPU RNG (rand, rand_norm) ----
def run_matmul_and_rng_tests
  puts "\n== matmul and GPU RNG (rand, rand_norm) =="

  # 1. Exact small 2-D [3, 5] x [5, 4] vs NumPy
  a = (GPU::SFloat.new(3, 5).seq - 7.0) * 0.5
  b = (GPU::SFloat.new(5, 4).seq - 9.0) * 0.25
  c = a.matmul(b)
  assert_eq("2D matmul class & shape", [GPU::SFloat, [3, 4]], [c.class, c.shape])
  assert_eq("2D matmul [3, 5]x[5, 4] vs NumPy",
            [[8.125, 5.0, 1.875, -1.25], [5.0, 5.0, 5.0, 5.0], [1.875, 5.0, 8.125, 11.25]],
            c.to_a)
  assert_eq("GPU.matmul(a, b) matches a.matmul(b)", c.to_a, GPU.matmul(a, b).to_a)

  # 2. [1, 1] x [1, 1] and exact tile multiples [16, 16], [32, 48] x [48, 32]
  assert_eq("1x1 matmul", [[21.0]], GPU::SFloat[[3.0]].matmul(GPU::SFloat[[7.0]]).to_a)
  eye32 = GPU::SFloat.cast((0...32).map { |r| (0...32).map { |col| r == col ? 1.0 : 0.0 } })
  r32 = GPU::SFloat.rand(32, 32, seed: 101)
  assert_true("32x32 matmul with identity", r32.matmul(eye32).to_a == r32.to_a)

  # 3. Non-multiple-of-16 [17, 33] x [33, 19] vs NumPy
  a17_rows = (0...17).map { |r| (0...33).map { |k| (((r * 33 + k) % 11) - 5.0) * 0.25 } }
  b33_rows = (0...33).map { |k| (0...19).map { |col| (((k * 19 + col) % 7) - 3.0) * 0.5 } }
  c17 = GPU::SFloat.cast(a17_rows).matmul(GPU::SFloat.cast(b33_rows))
  assert_eq("17x33x19 shape", [17, 19], c17.shape)
  assert_near("17x33x19 sum vs NumPy", 23.375, c17.sum, 1e-4)
  assert_ary("17x33x19 corners vs NumPy", [-3.75, 3.25, -3.75, 3.25, 1.5],
             [c17[0, 0], c17[0, 18], c17[16, 0], c17[16, 18], c17[16, 16]], 1e-5)

  # 4. Batched 3-D [3, 17, 19] x [3, 19, 13] vs NumPy
  ba_data = (0...3).map { |bi| (0...17).map { |r| (0...19).map { |k| ((((bi * 17 + r) * 19 + k) % 9) - 4.0) * 0.5 } } }
  bb_data = (0...3).map { |bi| (0...19).map { |k| (0...13).map { |col| ((((bi * 19 + k) * 13 + col) % 5) - 2.0) * 0.25 } } }
  ba = GPU::SFloat.cast(ba_data)
  bb = GPU::SFloat.cast(bb_data)
  bc = ba.matmul(bb)
  assert_eq("batched 3D matmul shape", [3, 17, 13], bc.shape)
  assert_ary("batched 3D per-batch sums vs NumPy", [0.25, -1.375, -1.125],
             [bc[0, true, true].sum, bc[1, true, true].sum, bc[2, true, true].sum], 1e-4)
  assert_ary("batched 3D samples vs NumPy", [0.25, 0.125, -0.875],
             [bc[0, 0, 0], bc[1, 16, 12], bc[2, 8, 6]], 1e-5)

  # 5. Batch broadcasting: 3D x 2D, 2D x 3D, and [1, M, K] x [B, K, N]
  b2_data = (0...19).map { |k| (0...11).map { |col| (((k * 11 + col) % 7) - 3.0) * 0.5 } }
  b2 = GPU::SFloat.cast(b2_data)
  bc32 = ba.matmul(b2)
  assert_eq("3D x 2D shape", [3, 17, 11], bc32.shape)
  assert_ary("3D x 2D sums vs NumPy", [9.0, 1.5, 0.75],
             [bc32[0, true, true].sum, bc32[1, true, true].sum, bc32[2, true, true].sum], 1e-4)
  assert_ary("3D x 2D samples vs NumPy", [3.75, -7.0], [bc32[0, 0, 0], bc32[2, 16, 10]], 1e-5)

  a2 = ba[0, true, true]
  bc23 = a2.matmul(bb)
  assert_eq("2D x 3D shape", [3, 17, 13], bc23.shape)
  assert_ary("2D x 3D sums vs NumPy", [0.25, -1.5, 1.125],
             [bc23[0, true, true].sum, bc23[1, true, true].sum, bc23[2, true, true].sum], 1e-4)
  assert_ary("2D x 3D samples vs NumPy", [0.25, -0.5], [bc23[0, 0, 0], bc23[2, 16, 12]], 1e-5)

  bc13 = a2.reshape(1, 17, 19).matmul(bb)
  assert_eq("[1, M, K] x [B, K, N] matches 2D x 3D", bc23.to_a, bc13.to_a)
  bc31 = ba.matmul(b2.reshape(1, 19, 11))
  assert_eq("[B, M, K] x [1, K, N] matches 3D x 2D", bc32.to_a, bc31.to_a)

  # 6. Empty dimensions (K == 0 fills zeros; M/N/B == 0 returns empty)
  k0 = GPU::SFloat.new(3, 0).matmul(GPU::SFloat.new(0, 4))
  assert_eq("K==0 matmul fills 0.0", [[3, 4], [[0.0, 0.0, 0.0, 0.0]] * 3], [k0.shape, k0.to_a])
  assert_eq("M==0 matmul empty", [[0, 4], []],
            [GPU::SFloat.new(0, 5).matmul(GPU::SFloat.new(5, 4)).shape,
             GPU::SFloat.new(0, 5).matmul(GPU::SFloat.new(5, 4)).to_a])
  assert_eq("B==0 matmul empty", [[0, 3, 4], []],
            [GPU::SFloat.new(0, 3, 5).matmul(GPU::SFloat.new(0, 5, 4)).shape,
             GPU::SFloat.new(0, 3, 5).matmul(GPU::SFloat.new(0, 5, 4)).to_a])

  # 7. Deferred execution and profiler label
  GPU.sync
  lazy_mm = a.matmul(b)
  assert_true("matmul is recorded in deferred batch", GPU.pending > 0, "pending=#{GPU.pending}")
  assert_eq("deferred matmul reads back", c.to_a, lazy_mm.to_a)
  if GPU.respond_to?(:profile)
    mm_labels = GPU.profile { a.matmul(b) }.dispatches.map { |d| d[:label] }
    assert_eq("matmul profile label", ["matmul"], mm_labels)
  end

  # 8. Random matrices multiplied on GPU vs exact Ruby host reference (non-tile size 23x19 x 19x27)
  ra = GPU::SFloat.rand(23, 19, seed: 7)
  rb = GPU::SFloat.rand(19, 27, seed: 11)
  rc = ra.matmul(rb).to_a
  ha = ra.to_a
  hb = rb.to_a
  max_err = 0.0
  23.times do |i|
    27.times do |j|
      s = 0.0
      19.times { |k| s += ha[i][k] * hb[k][j] }
      e = (rc[i][j] - s).abs
      max_err = e if e > max_err
    end
  end
  assert_true("random 23x19x27 matmul vs host reference", max_err <= 1e-4, "max_err=#{max_err}")

  # ---- GPU RNG: rand and rand_norm ----
  u1 = GPU::SFloat.rand(3, 5, seed: 42)
  u2 = GPU::SFloat.rand([3, 5], seed: 42)
  u3 = GPU::SFloat.rand(3, 5, seed: 43)
  u4 = GPU.rand(3, 5, seed: 42)
  assert_eq("rand class & shape", [GPU::SFloat, [3, 5]], [u1.class, u1.shape])
  assert_eq("rand deterministic with same seed (array shape form)", u1.to_a, u2.to_a)
  assert_eq("GPU.rand matches GPU::SFloat.rand", u1.to_a, u4.to_a)
  assert_true("rand differs with different seed", u1.to_a != u3.to_a)
  assert_eq("rand negative 64-bit seed deterministic",
            GPU::SFloat.rand(8, seed: -1234567890123456789).to_a,
            GPU::SFloat.rand(8, seed: -1234567890123456789).to_a)
  assert_eq("rand 4-D shape", [2, 2, 2, 3], GPU::SFloat.rand(2, 2, 2, 3, seed: 1).shape)
  assert_eq("rand empty shape", [[0], []], [GPU::SFloat.rand(0, seed: 1).shape, GPU::SFloat.rand(0, seed: 1).to_a])
  assert_eq("rand odd length 1", 1, GPU::SFloat.rand(1, seed: 9).to_a.size)

  # Unseeded consecutive calls produce distinct outputs
  un1 = GPU::SFloat.rand(16)
  un2 = GPU::SFloat.rand(16)
  assert_true("unseeded rand calls differ", un1.to_a != un2.to_a)

  # Uniform distribution range & moments on 65536 samples
  big_u = GPU::SFloat.rand(65536, seed: 12345)
  assert_true("rand strictly in [0, 1)", big_u.min >= 0.0 && big_u.max < 1.0,
              "min=#{big_u.min}, max=#{big_u.max}")
  u_mean = big_u.mean
  u_var  = big_u.var
  assert_near("rand(65536) mean ~ 0.5", 0.5, u_mean, 0.01)
  assert_near("rand(65536) var ~ 1/12", 1.0 / 12.0, u_var, 0.005)

  # Standard normal distribution determinism, finiteness, and moments on 65536 samples
  n1 = GPU::SFloat.rand_norm(3, 5, seed: 42)
  n2 = GPU.rand_norm(3, 5, seed: 42)
  n3 = GPU::SFloat.rand_norm(3, 5, seed: 99)
  assert_eq("rand_norm class & shape", [GPU::SFloat, [3, 5]], [n1.class, n1.shape])
  assert_eq("rand_norm deterministic & GPU.rand_norm matches", n1.to_a, n2.to_a)
  assert_true("rand_norm differs with different seed", n1.to_a != n3.to_a)
  assert_true("rand_norm differs from rand with same seed", n1.to_a != u1.to_a)
  assert_eq("rand_norm empty shape", [[2, 0], [[], []]],
            [GPU::SFloat.rand_norm(2, 0, seed: 1).shape, GPU::SFloat.rand_norm(2, 0, seed: 1).to_a])
  assert_eq("rand_norm odd length 17", 17, GPU::SFloat.rand_norm(17, seed: 5).to_a.size)

  big_n = GPU::SFloat.rand_norm(65536, seed: 12345)
  n_mean = big_n.mean
  n_std  = big_n.std
  n_min  = big_n.min
  n_max  = big_n.max
  assert_true("rand_norm all finite", !n_mean.nan? && !n_min.infinite? && !n_max.infinite?)
  assert_near("rand_norm(65536) mean ~ 0.0", 0.0, n_mean, 0.02)
  assert_near("rand_norm(65536) std ~ 1.0", 1.0, n_std, 0.02)
  assert_true("rand_norm(65536) has normal tails (min < -3, max > 3)", n_min < -3.0 && n_max > 3.0,
              "min=#{n_min}, max=#{n_max}")

  if GPU.respond_to?(:profile)
    assert_eq("rand profile label", ["rand"], GPU.profile { GPU::SFloat.rand(64, seed: 1) }.dispatches.map { |d| d[:label] })
    assert_eq("rand_norm profile label", ["rand_norm"], GPU.profile { GPU::SFloat.rand_norm(64, seed: 1) }.dispatches.map { |d| d[:label] })
  end

  # ---- Errors ----
  assert_raise("matmul non-NArray -> TypeError", TypeError) { a.matmul("x") }
  assert_raise("GPU.matmul non-NArray -> TypeError", TypeError) { GPU.matmul("x", a) }
  assert_raise("matmul Int32 -> TypeError", TypeError) { GPU::Int32.new(2, 2).matmul(GPU::SFloat.new(2, 2)) }
  assert_raise("matmul SComplex -> TypeError", TypeError) { GPU::SComplex.cast([[[1, 0], [0, 1]]]).matmul(GPU::SFloat.new(2, 2)) }
  assert_raise("matmul 1-D -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4).matmul(GPU::SFloat.new(4, 2)) }
  assert_raise("matmul 4-D -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(1, 2, 3, 4).matmul(GPU::SFloat.new(4, 2)) }
  assert_raise("matmul K mismatch -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 3).matmul(GPU::SFloat.new(4, 5)) }
  assert_raise("matmul batch mismatch -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(2, 3, 4).matmul(GPU::SFloat.new(3, 4, 5)) }
  assert_raise("rand no shape -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.rand(seed: 1) }
  assert_raise("rand negative extent -> ArgumentError", ArgumentError) { GPU::SFloat.rand(-1, seed: 1) }
  assert_raise("rand bad seed -> TypeError", TypeError) { GPU::SFloat.rand(4, seed: "42") }
  assert_raise("rand float seed -> TypeError", TypeError) { GPU::SFloat.rand(4, seed: 1.5) }
  assert_raise("rand big seed -> RangeError", RangeError) { GPU::SFloat.rand(4, seed: 2**70) }
end

run_matmul_and_rng_tests

# ---- #47: parallel primitives (cumsum, cumprod, sort, argsort, median, histogram) ----
def run_parallel_primitives_tests
  puts "\n== parallel primitives: cumsum, cumprod, sort, argsort, median, histogram =="
  nan = 0.0 / 0.0
  inf = 1.0 / 0.0

  # ---- cumsum & cumprod ----
  c2 = GPU::Int32[[1, 2, 3], [4, 5, 6]]
  assert_eq("Int32 cumsum(axis: nil)", [GPU::Int32, [6], [1, 3, 6, 10, 15, 21]],
            [c2.cumsum.class, c2.cumsum.shape, c2.cumsum.to_a])
  assert_eq("Int32 cumsum(axis: 0)", [[1, 2, 3], [5, 7, 9]], c2.cumsum(axis: 0).to_a)
  assert_eq("Int32 cumsum(axis: 1)", [[1, 3, 6], [4, 9, 15]], c2.cumsum(axis: 1).to_a)
  assert_eq("Int32 cumsum(axis: -1)", [[1, 3, 6], [4, 9, 15]], c2.cumsum(axis: -1).to_a)
  assert_eq("Int32 cumprod(axis: nil)", [1, 2, 6, 24, 120, 720], c2.cumprod.to_a)
  assert_eq("Int32 cumprod(axis: 0)", [[1, 2, 3], [4, 10, 18]], c2.cumprod(axis: 0).to_a)
  assert_eq("Int32 cumprod(axis: 1)", [[1, 2, 6], [4, 20, 120]], c2.cumprod(axis: 1).to_a)

  # UInt8 / UInt16 promote to Int32 without 8-bit overflow; SFloat keeps SFloat
  u8c = GPU::UInt8[200, 200, 200]
  assert_eq("UInt8 cumsum -> Int32", [GPU::Int32, [200, 400, 600]], [u8c.cumsum.class, u8c.cumsum.to_a])
  assert_eq("UInt16 cumprod -> Int32", [GPU::Int32, [100, 20000, 60000]],
            [GPU::UInt16[100, 200, 3].cumprod.class, GPU::UInt16[100, 200, 3].cumprod.to_a])
  assert_ary("SFloat cumsum", [0.5, 2.0, 2.25], GPU::SFloat[0.5, 1.5, 0.25].cumsum.to_a, 1e-6)
  assert_ary("SFloat cumprod", [0.5, 1.0, 4.0], GPU::SFloat[0.5, 2.0, 4.0].cumprod.to_a, 1e-6)

  # 3-D axis scan
  c3 = GPU::Int32.ones(2, 3, 4)
  assert_eq("3D cumsum(axis: 1)", [[[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]] * 2, c3.cumsum(axis: 1).to_a)

  # Multi-block recursive scan (> 256 and > 65536 elements, non-power-of-two)
  [255, 256, 257, 600, 1000].each do |len|
    cs = GPU::Int32.ones(len).cumsum
    assert_eq("cumsum len=#{len} endpoints", [1, len], [cs[0], cs[len - 1]])
  end
  cs70k = GPU::Int32.ones(70_000).cumsum
  assert_eq("3-level recursive cumsum len=70000", [1, 256, 257, 65536, 65537, 70_000],
            [cs70k[0], cs70k[255], cs70k[256], cs70k[65535], cs70k[65536], cs70k[69999]])
  cp300 = GPU::Int32.new(300).fill(-1).cumprod
  assert_eq("multi-block cumprod alternating signs", [-1, 1, -1, 1],
            [cp300[0], cp300[1], cp300[256], cp300[299]])
  assert_eq("empty cumsum", [[0], []], [GPU::SFloat.new(0).cumsum.shape, GPU::SFloat.new(0).cumsum.to_a])
  assert_eq("empty 2D cumprod(axis: 1)", [[2, 0], [[], []]],
            [GPU::Int32.new(2, 0).cumprod(axis: 1).shape, GPU::Int32.new(2, 0).cumprod(axis: 1).to_a])

  # ---- sort & argsort ----
  s1 = GPU::Int32[5, 2, 5, 1, 2, 5]
  assert_eq("Int32 sort", [GPU::Int32, [1, 2, 2, 5, 5, 5]], [s1.sort.class, s1.sort.to_a])
  assert_eq("Int32 argsort stable on ties", [GPU::Int32, [3, 1, 4, 0, 2, 5]],
            [s1.argsort.class, s1.argsort.to_a])

  # UInt8 / UInt16 preserve dtype class
  u8s = GPU::UInt8[200, 5, 255, 0, 5]
  assert_eq("UInt8 sort keeps class", [GPU::UInt8, [0, 5, 5, 200, 255]], [u8s.sort.class, u8s.sort.to_a])
  assert_eq("UInt8 argsort stable", [3, 1, 4, 0, 2], u8s.argsort.to_a)
  u16s = GPU::UInt16[50000, 10, 65535, 10, 300]
  assert_eq("UInt16 sort keeps class", [GPU::UInt16, [10, 10, 300, 50000, 65535]], [u16s.sort.class, u16s.sort.to_a])

  # NaN, Inf, -0.0, +0.0 stability matching NumPy kind='stable'
  sn = GPU::SFloat[3.0, nan, -0.0, 0.0, -inf, inf, 1.0, nan, 1.0]
  sn_sorted = sn.sort.to_a
  assert_true("SFloat sort NaN at end & -Inf first",
              sn_sorted[0] == -inf && sn_sorted[1] == 0.0 && sn_sorted[2] == 0.0 &&
              sn_sorted[3] == 1.0 && sn_sorted[4] == 1.0 && sn_sorted[5] == 3.0 &&
              sn_sorted[6] == inf && sn_sorted[7].nan? && sn_sorted[8].nan?,
              sn_sorted.inspect)
  assert_eq("SFloat argsort matches NumPy kind='stable'", [4, 2, 3, 6, 8, 0, 5, 1, 7], sn.argsort.to_a)

  # 2D & 3D axis sort / argsort, and axis: nil flattening
  m2 = GPU::Int32[[9, 2, 7], [4, 8, 1]]
  assert_eq("2D sort(axis: -1)", [[2, 7, 9], [1, 4, 8]], m2.sort.to_a)
  assert_eq("2D sort(axis: 0)", [[4, 2, 1], [9, 8, 7]], m2.sort(axis: 0).to_a)
  assert_eq("2D sort(axis: nil)", [1, 2, 4, 7, 8, 9], m2.sort(axis: nil).to_a)
  assert_eq("2D argsort(axis: 1)", [[1, 2, 0], [2, 0, 1]], m2.argsort(axis: 1).to_a)
  assert_eq("2D argsort(axis: 0)", [[1, 0, 1], [0, 1, 0]], m2.argsort(axis: 0).to_a)
  assert_eq("2D argsort(axis: nil)", [5, 1, 3, 2, 4, 0], m2.argsort(axis: nil).to_a)

  # Non-power-of-two lengths across BOTH local (<=512) and global (>512) paths
  [0, 1, 2, 3, 17, 255, 511, 512, 513, 1000, 2050].each do |len|
    if len == 0
      assert_eq("empty sort", [[0], []], [GPU::SFloat.new(0).sort.shape, GPU::SFloat.new(0).sort.to_a])
      next
    end
    r = GPU::SFloat.rand(len, seed: 100 + len)
    got_s = r.sort.to_a
    got_i = r.argsort.to_a
    raw = r.to_a
    want_s = raw.sort
    gathered = got_i.map { |idx| raw[idx] }
    assert_true("sort & argsort len=#{len} matches Ruby sort",
                got_s == want_s && gathered == want_s,
                "len=#{len} mismatch")
  end

  # Stability on global multi-pass path (len = 1000 with repeated keys 0..9)
  rep = GPU::Int32.cast((0...1000).map { |i| (i * 7) % 10 })
  rep_idx = rep.argsort.to_a
  rep_raw = rep.to_a
  stable_ok = true
  (0...999).each do |k|
    a_v = rep_raw[rep_idx[k]]
    b_v = rep_raw[rep_idx[k + 1]]
    if a_v > b_v || (a_v == b_v && rep_idx[k] > rep_idx[k + 1])
      stable_ok = false
      break
    end
  end
  assert_true("global multi-pass argsort (len=1000) is strictly stable", stable_ok)

  # ---- median ----
  assert_near("SFloat odd median", 3.0, GPU::SFloat[3.0, 1.0, 4.0, 1.0, 5.0].median, 1e-6)
  assert_near("SFloat even median", 2.5, GPU::SFloat[4.0, 1.0, 3.0, 2.0].median, 1e-6)
  assert_true("SFloat median with NaN -> NaN", GPU::SFloat[1.0, nan, 3.0].median.nan?)
  assert_true("empty median -> NaN", GPU::SFloat.new(0).median.nan?)
  mm = GPU::Int32[[10, 7, 4], [3, 2, 1]]
  assert_near("Int32 2D median", 3.5, mm.median, 1e-6)
  assert_eq("Int32 median(axis: 0) -> SFloat", [GPU::SFloat, [6.5, 4.5, 2.5]],
            [mm.median(axis: 0).class, mm.median(axis: 0).to_a])
  assert_eq("Int32 median(axis: 1)", [7.0, 2.0], mm.median(axis: 1).to_a)
  assert_eq("Int32 median(axis: 1, keepdims: true)", [[2, 1], [[7.0], [2.0]]],
            [mm.median(axis: 1, keepdims: true).shape, mm.median(axis: 1, keepdims: true).to_a])
  assert_eq("Int32 median(keepdims: true)", [[1, 1], [[3.5]]],
            [mm.median(keepdims: true).shape, mm.median(keepdims: true).to_a])

  # Multi-pass (>512) median and NaN propagation
  big_seq = GPU::SFloat.new(1000).seq(1.0)
  assert_near("global multi-pass even median (1..1000)", 500.5, big_seq.median, 1e-4)
  big_odd = GPU::SFloat.new(1001).seq(1.0)
  assert_near("global multi-pass odd median (1..1001)", 501.0, big_odd.median, 1e-4)
  big_nan = GPU::SFloat.new(600).seq
  big_nan[599] = nan
  assert_true("global multi-pass median with NaN -> NaN", big_nan.median.nan?)

  # ---- histogram ----
  cnt, edg = GPU::Int32[1, 2, 1].histogram(bins: 3, range: [0, 3])
  assert_eq("histogram basic classes", [GPU::Int32, GPU::SFloat], [cnt.class, edg.class])
  assert_eq("histogram basic counts & edges", [[0, 2, 1], [0.0, 1.0, 2.0, 3.0]], [cnt.to_a, edg.to_a])
  cnt2, edg2 = GPU.histogram(GPU::Int32[1, 2, 1], bins: 3, range: [0, 3])
  assert_eq("GPU.histogram matches a.histogram", [cnt.to_a, edg.to_a], [cnt2.to_a, edg2.to_a])

  # Constant values auto-range -> [v - 0.5, v + 0.5]
  eq_c, eq_e = GPU::SFloat[5.0, 5.0, 5.0].histogram(bins: 4)
  assert_eq("histogram constant auto-range", [[0, 0, 3, 0], [4.5, 4.75, 5.0, 5.25, 5.5]], [eq_c.to_a, eq_e.to_a])

  # Empty array -> [0.0, 1.0]
  em_c, em_e = GPU::SFloat.new(0).histogram(bins: 4)
  assert_eq("histogram empty", [[0, 0, 0, 0], [0.0, 0.25, 0.5, 0.75, 1.0]], [em_c.to_a, em_e.to_a])

  # Equal explicit range [5, 5] -> [4.5, 5.5]
  re_c, re_e = GPU::SFloat[5.0, 5.0].histogram(bins: 2, range: [5.0, 5.0])
  assert_eq("histogram equal range", [[0, 2], [4.5, 5.0, 5.5]], [re_c.to_a, re_e.to_a])

  # Boundary, OOB, and NaN exclusion
  nb_c, nb_e = GPU::SFloat[-1.0, 0.0, 0.5, 1.0, 1.5, nan].histogram(bins: 2, range: [0.0, 1.0])
  assert_eq("histogram boundary/OOB/NaN", [[1, 2], [0.0, 0.5, 1.0]], [nb_c.to_a, nb_e.to_a])

  # UInt8 256-bin histogram & large bins > 1024 (global atomic fallback)
  u8h = GPU::UInt8.new(512).seq
  h256_c, h256_e = u8h.histogram(bins: 256, range: [0, 256])
  assert_eq("UInt8 256-bin histogram all counts == 2", [256, [2]], [h256_c.size, h256_c.to_a.uniq])
  h2048_c, h2048_e = GPU::SFloat.rand(10_000, seed: 55).histogram(bins: 2048, range: [0.0, 1.0])
  assert_eq("histogram bins=2048 (global fallback) total count", [2048, 2049, 10_000],
            [h2048_c.size, h2048_e.size, h2048_c.sum])

  # ---- Errors ----
  cz = GPU::SComplex.cast([[1.0, 2.0], [3.0, 4.0]])
  assert_raise("SComplex#cumsum -> NoMethodError", NoMethodError) { cz.cumsum }
  assert_raise("SComplex#cumprod -> NoMethodError", NoMethodError) { cz.cumprod }
  assert_raise("SComplex#sort -> NoMethodError", NoMethodError) { cz.sort }
  assert_raise("SComplex#argsort -> NoMethodError", NoMethodError) { cz.argsort }
  assert_raise("SComplex#median -> NoMethodError", NoMethodError) { cz.median }
  assert_raise("SComplex#histogram -> NoMethodError", NoMethodError) { cz.histogram }
  assert_raise("GPU.histogram non-NArray -> TypeError", TypeError) { GPU.histogram("bad") }
  assert_raise("GPU.histogram SComplex -> TypeError", TypeError) { GPU.histogram(cz) }
  assert_raise("cumsum OOB axis -> IndexError", IndexError) { c2.cumsum(axis: 3) }
  assert_raise("sort bad axis -> TypeError", TypeError) { c2.sort(axis: "0") }
  assert_raise("median OOB axis -> IndexError", IndexError) { c2.median(axis: -3) }
  assert_raise("histogram bins=0 -> ArgumentError", ArgumentError) { c2.histogram(bins: 0) }
  assert_raise("histogram bad bins -> TypeError", TypeError) { c2.histogram(bins: "10") }
  assert_raise("histogram bad range type -> TypeError", TypeError) { c2.histogram(range: "bad") }
  assert_raise("histogram bad range len -> ArgumentError", ArgumentError) { c2.histogram(range: [0]) }
  assert_raise("histogram lo > hi -> ArgumentError", ArgumentError) { c2.histogram(range: [5, 1]) }
  assert_raise("histogram non-finite range -> ArgumentError", ArgumentError) { c2.histogram(range: [0, inf]) }
  assert_raise("histogram auto-range with NaN -> ArgumentError", ArgumentError) { GPU::SFloat[1.0, nan].histogram }
end

run_parallel_primitives_tests

# ---- summary ----
puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
