# Every error that the bindings raise, and those of the core that they pass
# on: class and message. mruby runs this program too and must print the same
# bytes, so the two bindings raise the same errors (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

a = GPU::Int32.new(2, 3).seq
c = GPU::SFloat.new(8).seq.rfft

puts "== classes without a dtype"
puts error_of { GPU::NArray.new(3) }
puts error_of { GPU::SComplex.new(3) }
puts error_of { GPU::NArray.cast([1, 2]) }
puts error_of { GPU::NArray.cast(a) }
puts error_of { GPU::NArray.zeros(2) }
puts error_of { GPU::NArray[1, 2] }
puts error_of { GPU::SComplex.cast(a) }
puts error_of { a.cast_to(GPU::NArray) }

puts "== shapes"
puts error_of { GPU::Int32.new }
puts error_of { GPU::Int32.new([]) }
puts error_of { GPU::Int32.new(1, 2, 3, 4, 5) }
puts error_of { GPU::Int32.new(-1) }
puts error_of { GPU::Int32.new(2, -3) }
puts error_of { GPU::Int32.new(4294967296) }
puts error_of { GPU::Int32.new(2, "3") }
puts error_of { GPU::Int32.new(2.0) }
puts error_of { GPU::Int32.new(nil) }
puts error_of { GPU::Int32.new([2, [3]]) }
puts error_of { a.reshape(4) }
puts error_of { a.reshape(-1, -1) }
puts error_of { a.reshape(nil, nil) }
puts error_of { a.reshape(4, -1) }
puts error_of { a.reshape(0, -1) }
puts error_of { a.reshape(2, "3") }
puts error_of { a.reshape(-2, 3) }
puts error_of { a.reshape }

puts "== elements"
puts error_of { a.fill("1") }
puts error_of { a.fill(nil) }
puts error_of { a.seq("0") }
puts error_of { a.seq(0, :one) }
puts error_of { GPU::Int32.cast([1, "2"]) }
puts error_of { GPU::Int32.cast([[1, 2], [3]]) }
puts error_of { GPU::Int32.cast([[1, 2], 3]) }
puts error_of { GPU::Int32.cast([1, [2]]) }
puts error_of { GPU::Int32.cast([[1], [nil]]) }
puts error_of { GPU::Int32.cast([[[[[1]]]]]) }
puts error_of { GPU::Int32.cast("12") }
puts error_of { GPU::Int32.cast(nil) }
puts error_of { GPU::SComplex.cast([1, 2]) }
puts error_of { GPU::SComplex.cast([[1, 2, 3]]) }
puts error_of { GPU::SComplex.cast([[1, "2"]]) }

puts "== operators"
puts error_of { a + "1" }
puts error_of { a - [1] }
puts error_of { a * nil }
puts error_of { a / :x }
puts error_of { a + GPU::Int32.new(3, 2) }
puts error_of { a * GPU::Int32.new(4) }
puts error_of { a + 4294967296 }
puts error_of { a * -2147483649 }
puts error_of { a + 2147483648 }
puts error_of { GPU::UInt8[1] - 4294967295 }

puts "== indices"
puts error_of { a[0] }
puts error_of { a[] }
puts error_of { a[0, 0, 0] }
puts error_of { a[2, 0] }
puts error_of { a[-3, 0] }
puts error_of { a[0, 3] }
puts error_of { a[0, -4] }
puts error_of { a[0, 1..3] }
puts error_of { a[0, 4..] }
puts error_of { a[0, -4..] }
puts error_of { a[0..2, 0] }
puts error_of { a[0, ..3] }
puts error_of { a[0, "1"] }
puts error_of { a[0, nil] }
puts error_of { a[0, false] }
puts error_of { a[0, "a".."b"] }

puts "== complex arrays"
puts error_of { c.sum }
puts error_of { c.mean }
puts error_of { c.reshape(4, 2) }
puts error_of { c[0] }
puts error_of { c.cast_to(GPU::SFloat) }
puts error_of { c.seq }
puts error_of { c.fill(0) }
puts error_of { GPU::SFloat.cast(c) }
puts error_of { GPU::Int32.cast(c) }
puts error_of { c + GPU::SFloat.new(8).seq.rfft.real }

puts "== spectra"
puts error_of { GPU::SFloat.new(6).seq.rfft }
puts error_of { GPU::SFloat.new(4, 4).rfft }
puts error_of { GPU::SFloat.new(0).rfft }
puts error_of { GPU::SFloat.new(8).fft2 }
puts error_of { GPU::SFloat.new(3, 4).fft2 }
puts error_of { GPU::SFloat.new(4, 4).ifft2.fft2.ifft2.real.rfft }
puts error_of { GPU::SFloat.new(4, 4).fft2.magnitude }
puts error_of { GPU::SFloat.new(4, 4).fft2.power_spectrum(4) }
puts error_of { GPU.fftfreq(0) }
puts error_of { GPU.fftfreq(-1) }
puts error_of { GPU::SFloat.fftfreq(0, 2.0) }

puts "== arrays without a buffer"
# dup, clone and allocate make an array without a buffer: in mruby an object
# without its C data, in Spinel one whose handle initialize_copy clears.
puts error_of { a.dup.to_a }
puts error_of { a.clone.to_a }
puts error_of { GPU::SFloat.allocate.shape }
puts error_of { c.dup.magnitude }
puts error_of { a.dup + 1 }
puts error_of { a + a.dup }
puts error_of { GPU::SFloat.cast(a.dup) }
puts error_of { a.dup.reshape(-5) }
puts error_of { a.dup.head(nil) }

puts "== arguments read as an Integer or a Float"
# As mrb_get_args reads them with "i" and "f": a Float is cut toward zero.
puts a.head(2.5).inspect
puts a.head(-0.5).inspect
puts c.magnitude(2.5).size
puts GPU.fftfreq(4.9).size
puts error_of { a.head(2**64) }
puts error_of { a.head(-(2**64)) }
puts error_of { a.head(1e30) }
puts error_of { a.head(Float::NAN) }
puts error_of { a.head(-Float::INFINITY) }
puts error_of { a.head(nil) }
puts error_of { a.head("2") }
puts error_of { a.head(true) }
puts error_of { c.magnitude(nil) }
puts error_of { c.magnitude(2**64) }
# power_spectrum takes nil too. Given only Integers and one past 64 bits,
# Spinel would type count as a big Integer, and find no method for
# `fft2.power_spectrum(4)` above (test/spinel/README.md).
puts error_of { c.power_spectrum(nil) }
puts error_of { c.power_spectrum(-(2**64)) }
puts error_of { GPU.fftfreq(2**64) }
puts error_of { GPU.fftfreq(nil) }
puts error_of { GPU::SFloat.fftfreq(2**63) }
puts error_of { GPU.fftfreq(4, nil) }
puts error_of { GPU::SFloat.fftfreq(4, nil) }
puts error_of { GPU.fftfreq(4, "2") }
puts error_of { GPU.fftfreq(4, false) }

puts "== slice assign and frombuffer"
puts error_of { a[0] = 1 }
puts error_of { a[] = 1 }
puts error_of { a[9, 0] = 1 }
puts error_of { a[0..9, 0] = 1 }
puts error_of { a[0..1, 0..1] = GPU::Int32.new(2, 3) }
puts error_of { a[0..1, 0..1] = [[1, 2], [3]] }
puts error_of { a[0..1, 0..1] = "bad" }
puts error_of { a[0, 0] = [1] }
puts error_of { a[0, 0] = GPU::Int32[1] }
puts error_of { a[0..1, 0..1] = a.dup }
puts error_of { c[0] = 1 }
puts error_of { a[0..1, 0..1] = GPU::SComplex.cast([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]) }
puts error_of { GPU::NArray.frombuffer("a") }
puts error_of { GPU::SFloat.frombuffer(123) }
puts error_of { GPU::SFloat.frombuffer("abcd", count: nil) }
puts error_of { GPU::SFloat.frombuffer("abcd", offset: nil) }
puts error_of { GPU::UInt8.frombuffer("a", count: -2) }
puts error_of { GPU::UInt8.frombuffer("a", offset: -1) }
puts error_of { GPU::UInt8.frombuffer("ab", offset: 3) }
puts error_of { GPU::SFloat.frombuffer("abc") }
puts error_of { GPU::SComplex.frombuffer("abcd") }
puts error_of { GPU::UInt16.frombuffer("abcd", count: 3) }

puts "== math, comparisons, where, and coerce"
puts error_of { c.sin }
puts error_of { c.cos }
puts error_of { c.sqrt }
puts error_of { c.exp }
puts error_of { c.log }
puts error_of { c < 1 }
puts error_of { c.eq(1) }
puts error_of { a < "1" }
puts error_of { a.eq(c) }
puts error_of { a < GPU::Int32.new(3, 2) }
puts error_of { GPU.where("bad", 1, 0) }
puts error_of { GPU.where(GPU::UInt8[1], "bad", 0) }
puts error_of { GPU.where(GPU::UInt8[1], 1, nil) }
puts error_of { GPU.where(c, 1, 0) }
puts error_of { GPU.where(GPU::UInt8[1, 0], GPU::Int32[1, 2, 3], 0) }
puts error_of { a.coerce("x") }
puts error_of { 2**40 - a }

puts "== reductions ext"
puts error_of { c.prod }
puts error_of { c.ptp }
puts error_of { c.var }
puts error_of { c.std }
puts error_of { a.sum(axis: [0, 0]) }
puts error_of { a.sum(axis: [0, -2]) }
puts error_of { a.sum(axis: [0, 1, 2]) }
puts error_of { a.sum(axis: [0, "1"]) }
puts error_of { a.argmax(axis: [0, 1]) }
puts error_of { a.var(ddof: "1") }
puts error_of { GPU::SFloat.new(0).ptp }
puts error_of { GPU::SFloat.new(2, 0).ptp(axis: 1) }

puts "== matmul and RNG"
f22 = GPU::SFloat.new(2, 2)
puts error_of { f22.matmul("bad") }
puts error_of { GPU.matmul("bad", f22) }
puts error_of { GPU.matmul(f22, "bad") }
puts error_of { a.matmul(f22) }
puts error_of { c.matmul(f22) }
puts error_of { GPU::SFloat.new(4).matmul(f22) }
puts error_of { GPU::SFloat.new(2, 3).matmul(GPU::SFloat.new(4, 5)) }
puts error_of { GPU::SFloat.new(2, 3, 4).matmul(GPU::SFloat.new(3, 4, 5)) }
puts error_of { GPU::SFloat.rand(seed: nil) }
puts error_of { GPU::SFloat.rand(2, seed: "42") }
puts error_of { GPU::SFloat.rand(2, seed: 2**70) }
puts error_of { GPU::SFloat.rand_norm(2, seed: nil).shape }
puts error_of { GPU::SFloat.rand_norm(2, seed: 1.5) }

puts "== parallel primitives"
puts error_of { c.cumsum }
puts error_of { c.cumprod }
puts error_of { c.sort }
puts error_of { c.argsort }
puts error_of { c.median }
puts error_of { c.histogram }
puts error_of { GPU.histogram("bad") }
puts error_of { GPU.histogram(c) }
puts error_of { a.cumsum(axis: 3) }
puts error_of { a.sort(axis: "0") }
puts error_of { a.median(axis: -3) }
puts error_of { a.histogram(bins: 0) }
puts error_of { a.histogram(bins: "10") }
puts error_of { a.histogram(range: "bad") }
puts error_of { a.histogram(range: [0]) }
puts error_of { a.histogram(range: [5, 1]) }
puts error_of { a.histogram(range: [0, Float::INFINITY]) }
