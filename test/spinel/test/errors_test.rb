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
