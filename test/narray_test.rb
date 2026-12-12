# mruby-gpu-narray -- known-value tests (no CPU-backend parity; Vulkan only).
# The first part is the one-dimensional float32 suite; the dtypes, shapes,
# reshape, slicing, broadcasting and cast are tested from "dtype classes" on.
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
assert_raise("scalar * narray -> TypeError", TypeError) do
  2 * GPU::SFloat[1, 2, 3]
end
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

# ---- what stays one-dimensional ----
assert_raise("rfft of a two-dimensional array -> GPU::ShapeError", GPU::ShapeError) { GPU::SFloat.new(4, 4).rfft }
begin
  GPU::SFloat.new(4, 4).rfft
rescue => e
  assert_true("the rfft error says that fft2 comes later", e.message.include?("fft2"), e.message)
end
assert_raise("rfft of an integer array -> NoMethodError", NoMethodError) { GPU::Int32.new(8).rfft }
spec8 = GPU::SFloat.new(8).seq.rfft
assert_eq("an SComplex is still one-dimensional", [[8], 1, 8], [spec8.shape, spec8.ndim, spec8.size])
assert_raise("SComplex#reshape -> NoMethodError", NoMethodError) { spec8.reshape(2, 4) }
assert_raise("SComplex#[] -> NoMethodError", NoMethodError) { spec8[0] }

# ---- summary ----
puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
