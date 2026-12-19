# Element-wise operations, broadcasting, the dtype and the class of results,
# and the sums. mruby runs this program too and must print the same bytes, so
# a float32 result is printed as Integers (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

# Prints a value as p does, but through puts: mruby 3.4 buffers p apart from
# puts, and in a file their lines came out of order.
def show(value)
  puts value.inspect
end

a = GPU::Int32.cast([[1, 2, 3], [4, 5, 6]])
b = GPU::Int32.cast([[10, 20, 30], [40, 50, 60]])

puts "== two arrays"
show((a + b).to_a)
show((b - a).to_a)
show((a * b).to_a)
show((b / a).to_a)
show((a - b).to_a)

puts "== broadcasting"
row = GPU::Int32.cast([100, 200, 300])
col = GPU::Int32.cast([[1000], [2000]])
show((a + row).to_a)
show((a + col).to_a)
show((row + col).to_a)
show((col * row).shape)
show((GPU::Int32.cast([[[1]], [[2]]]) + a).shape)
show((a + GPU::Int32[7]).to_a)

puts "== an Integer keeps an integer dtype"
show((a + 1).to_a)
show((a - 1).to_a)
show((a * 3).to_a)
show((a / 2).to_a)
show [(a + 1).class, (a * -1).class]
u = GPU::UInt8.cast([250, 251, 252])
show((u + 10).to_a)
show((u * 2).to_a)
show((u - 255).to_a)
show((u / 5).to_a)
show((-u).to_a)
show((-a).to_a)
show((-GPU::UInt8[1]).to_a)
show((-GPU::UInt16[1, 2]).to_a)
show((GPU::Int32[2147483647] + 1).to_a)
show((GPU::UInt16[65535] * 65535).to_a)

puts "== a Float makes float32"
h = a * 0.5
show [h.class, h.shape]
show((h * 4).cast_to(GPU::Int32).to_a)
show((u + 0.5).class)
show((u - 0.5).cast_to(GPU::Int32).to_a)
f = GPU::SFloat.cast([1, 2, 3])
show [(f + 1).class, (f * 2.5).class]
show((f * 2).cast_to(GPU::Int32).to_a)
show((f / 4 * 8).cast_to(GPU::Int32).to_a)
show((-f).cast_to(GPU::Int32).to_a)

puts "== the dtype of two arrays"
show((GPU::UInt8[1] + GPU::UInt8[1]).class)
show((GPU::UInt8[1] + GPU::UInt16[1]).class)
show((GPU::UInt8[1] + GPU::Int32[1]).class)
show((GPU::UInt16[1] + GPU::UInt8[1]).class)
show((GPU::UInt16[1] + GPU::Int32[1]).class)
show((GPU::Int32[1] + GPU::SFloat[1]).class)
show((GPU::SFloat[1] + GPU::UInt8[1]).class)
show((GPU::UInt8[200] + GPU::UInt16[100]).to_a)
show((GPU::UInt8[200] + GPU::Int32[-300]).to_a)

puts "== sum and mean"
show a.sum
show b.sum
show GPU::UInt8.new(1000).fill(255).sum
show GPU::Int32.new(3).fill(-2147483648).sum
show GPU::UInt16.new(0).sum
show GPU::Int32.new(4, 5, 6).seq.sum
show f.sum.class
show((f.sum * 4).to_i)
show GPU::Int32.new(0).sum.class
show f.mean.class
show((f.mean * 2).to_i)
show a.mean.class
show((a.mean * 2).to_i)
show((GPU::SFloat.new(1024).fill(0.25).sum * 4).to_i)
