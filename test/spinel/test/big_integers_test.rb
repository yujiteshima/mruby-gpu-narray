# Integers that the core's int64_t cannot hold, such as 2**64: they wrap
# around in an integer array, are a float32 in an SFloat, and are out of
# range as a scalar of integer arithmetic, as an extent and as an index. In
# mruby they are mruby-bigint's, which the default gembox has. A Range cannot
# end at one in Spinel, which refuses to build it. mruby runs this program
# too and must print the same bytes (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

big = 2**64
v = GPU::Int32.new(5).seq

puts "== elements wrap around"
puts GPU::Int32.cast([big, big + 5, -big - 5, big + 2**31, 7]).to_a.inspect
puts GPU::UInt8.cast([[big + 300, 1], [-big - 1, 2]]).to_a.inspect
puts GPU::UInt16[big + 70000, -big - 1].to_a.inspect
puts GPU::UInt16.new(2).fill(big + 70000).to_a.inspect
puts GPU::Int32.new(3).seq(big + 5, big + 2).to_a.inspect
puts GPU::Int32.new(2).seq(big, 0.5).to_a.inspect
puts GPU::Int32.cast([2**40 + 3]).to_a.inspect

puts "== a float32 in an SFloat"
puts GPU::SFloat.cast([big, 1, 2.5]).to_a == [big.to_f, 1.0, 2.5]
puts GPU::SFloat.new(2).fill(big).to_a == [big.to_f, big.to_f]
puts GPU::SFloat.new(2).seq(big, big).to_a == [big.to_f, 2 * big.to_f]
puts GPU::SComplex.cast([[big, 1]]).to_a == [[big.to_f, 1.0]]
puts (GPU::SFloat[1.0] + big).to_a == [big.to_f]
puts (GPU::SFloat[2.0] * big).to_a == [2 * big.to_f]
puts (GPU::SFloat[0.0] + 2**40).to_a == [2.0**40]
puts (GPU::UInt8[1] + big * 1.0).class

puts "== out of range"
puts error_of { GPU::Int32[1] + big }
puts error_of { GPU::UInt8[1] * -big }
puts error_of { GPU::Int32[1] / big }
puts error_of { GPU::Int32[1] + 2**40 }
puts error_of { GPU::SFloat.new(big) }
puts error_of { GPU::SFloat.new(2, -big) }
puts error_of { GPU::SFloat.new(2).reshape(big) }
puts error_of { v[big] }
puts error_of { v[-big] }
puts error_of { GPU::Int32.new(2, 3)[1, big] }
