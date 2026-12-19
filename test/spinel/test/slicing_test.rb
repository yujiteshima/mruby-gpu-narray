# Slicing with #[] and the copies of #reshape. mruby runs this program too
# and must print the same bytes (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

# Prints a value as p does, but through puts: mruby 3.4 buffers p apart from
# puts, and in a file their lines came out of order.
def show(value)
  puts value.inspect
end

m = GPU::Int32.new(4, 5).seq

puts "== one element"
show m[0, 0]
show m[3, 4]
show m[-1, -1]
show m[2, -5]
v = GPU::UInt8.new(6).seq(1)
show v[2]
show v[-1]
cube = GPU::Int32.new(2, 3, 4).seq
show cube[1, 2, 3]
show cube[-1, -1, -4]
show GPU::UInt16.new(2, 2, 2, 2).seq[1, 0, 1, 0]

puts "== rows, columns and blocks"
show m[1, true].to_a
show m[true, 2].to_a
show m[1..2, 1...4].to_a
show m[1..2, 1...4].shape
show m[2.., ..1].to_a
show m[...2, 3..].to_a
show m[-2..-1, 0..-1].to_a
show m[0..-1, -1].to_a
show m[true, true].shape
show m[1...1, true].shape
show m[3, 1..].to_a
show m[0, 4..].to_a
show m[0, 5..].to_a
show m[0..0, 0..0].to_a
show v[1..3].to_a
show v[true].to_a
show v[-3..].to_a
show v[..-5].to_a
show cube[1, true, 0].to_a
show cube[true, 1, 1..2].to_a
show cube[0, 1..2, true].shape
show cube[true, true, 3].to_a
show cube[1..1, true, true].shape
s = m[1..2, 1...4]
show [s.class, s[1, 2], s[-1, true].to_a]
show m[true, 1..3][2.., 1].to_a

puts "== reshape"
show m.reshape(5, 4).shape
show m.reshape([2, 10]).shape
show m.reshape(2, -1).shape
show m.reshape(nil, 2).shape
show m.reshape([-1]).shape
show m.reshape(20).to_a
show m.reshape(2, 2, 5)[1, 1, 4]
show m.reshape(1, 1, 1, 20).ndim
r = m.reshape(10, 2)
show [r.class, r[9, 1], r.reshape(20).equal?(m)]
show GPU::UInt8.new(0).reshape(0, 3).shape
show GPU::UInt8.new(2, 0).reshape(-1, 5).shape

puts "== slice assign"
v2 = GPU::Int32.new(6).seq
show (v2[1..3] = 99)
show v2.to_a
v2[-2] = -7
v2[2...4] = GPU::Int32[10, 20]
v2[..1] = [7, 8]
v2[4..] = [30, 40]
v2[2...2] = 999
show v2.to_a
m2 = GPU::Int32.zeros(3, 4)
m2[0..1, 1..3] = [[1, 2, 3], [4, 5, 6]]
m2[2, true] = 9
m2[true, 0] = [10, 20, 30]
m2[0..1, 2..3] = GPU::Int32[7, 8]
show m2.to_a
c2 = GPU::UInt8.zeros(2, 2, 3)
c2[1, 0..1, 1..2] = [[1, 2], [3, 4]]
c2[0, true, 0] = 5
show c2.to_a
u8a = GPU::UInt8.zeros(4)
u8a[1..2] = GPU::SFloat[300.7, -5.2]
show u8a.to_a
sa = GPU::Int32.new(2, 2).seq(1)
sa[true, true] = sa
show sa.to_a
