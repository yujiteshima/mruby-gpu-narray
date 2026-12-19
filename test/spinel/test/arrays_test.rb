# Arrays: creation, the host transfer, and what describes an array. mruby
# runs this program too (TWIN_TESTS in .github/workflows/ci.yml) and must
# print the same bytes, so it prints no Float (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

# Prints a value as p does, but through puts: mruby 3.4 buffers p apart from
# puts, and in a file their lines came out of order.
def show(value)
  puts value.inspect
end

show GPU.init

puts "== new"
a = GPU::Int32.new(2, 3)
show [a.class, a.shape, a.ndim, a.size, a.length]
b = GPU::UInt8.new([4, 5])
show [b.class, b.shape, b.ndim, b.size]
c = GPU::UInt16.new(3, 2, 2, 1)
show [c.class, c.shape, c.ndim, c.size]
f = GPU::SFloat.new(7)
show [f.class, f.shape, f.ndim, f.size]
show [GPU::Int32.new(0).shape, GPU::Int32.new(0).size, GPU::Int32.new(0).to_a]
show [GPU::Int32.new(2, 0).shape, GPU::Int32.new(2, 0).to_a]
show [GPU::UInt8.new(0, 3).shape, GPU::UInt8.new(0, 3).to_a]
show GPU::UInt8.new(2, 0, 3).to_a

puts "== seq and fill"
show GPU::Int32.new(2, 3).seq.to_a
show GPU::Int32.new(5).seq(10).to_a
show GPU::Int32.new(5).seq(10, -3).to_a
show GPU::UInt8.new(6).seq(250).to_a
show GPU::UInt8.new(4).seq(0, 100).to_a
show GPU::UInt16.new(3).seq(65534).to_a
show GPU::Int32.new(3).seq(2147483646).to_a
show GPU::Int32.new(4).seq(1.5, 2).to_a
show GPU::Int32.new(4).seq(0, 0.5).to_a
show GPU::SFloat.new(4).seq(3).cast_to(GPU::Int32).to_a
# start + step * i in double, a multiply and then an add in both forms: a
# fused multiply-add would give [0, 0, 0, 1], and 2**-55 for the last element.
show GPU::Int32.new(4).seq(1.0 / 10, 3.0 / 10).to_a
show GPU::SFloat.new(12).seq(11.0 / 10, -1.0 / 10).to_a.last == 0.0
show GPU::UInt8.new(3).fill(7).to_a
show GPU::UInt8.new(3).fill(300).to_a
show GPU::UInt8.new(3).fill(-1).to_a
show GPU::UInt8.new(3).fill(2.9).to_a
show GPU::UInt8.new(3).fill(-2.5).to_a
show GPU::UInt8.new(3).fill(1000.0).to_a
show GPU::Int32.new(2).fill(-7).to_a
show GPU::UInt16.new(2).fill(70000).to_a
show GPU::Int32.new(0).seq.fill(1).to_a
z = GPU::Int32.zeros(2, 2)
show [z.class, z.to_a]
o = GPU::UInt16.ones(3)
show [o.class, o.to_a]
show GPU::SFloat.zeros([2]).cast_to(GPU::UInt8).to_a

puts "== cast from an Array"
show GPU::Int32.cast([1, 2, 3]).to_a
show GPU::Int32.cast([[1, 2], [3, 4], [5, 6]]).shape
show GPU::UInt8.cast([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]).to_a
show GPU::UInt8.cast([[[[1], [2]], [[3], [4]]]]).shape
show GPU::Int32.cast([1.9, -1.9, 2.5]).to_a
show GPU::Int32.cast([1, 2.5, -3]).to_a
show GPU::UInt8.cast([256, 257, -1]).to_a
show GPU::UInt8.cast([300.0, -5.0, 3.7]).to_a
show GPU::Int32.cast([]).shape
show GPU::Int32.cast([[], []]).shape
show GPU::Int32[4, 5, 6].to_a
show GPU::UInt8[[1, 2], [3, 4]].shape
show GPU::SFloat[1, 2, 3].class

puts "== cast from an array"
x = GPU::Int32.cast([[1, 2], [3, 4]])
y = GPU::UInt8.cast(x)
show [y.class, y.shape, y.to_a]
w = x.cast_to(GPU::UInt16)
show [w.class, w.to_a]
show GPU::Int32.cast(x).equal?(x)
show GPU::UInt8.cast(GPU::Int32.cast([-1, 0, 255, 256, 1000])).to_a
show GPU::Int32.cast(GPU::SFloat.cast([1.5, -1.5, 3.99, -0.5])).to_a
show GPU::UInt8.cast(GPU::SFloat.cast([-3.0, 255.5, 256.0, 77.7])).to_a
show GPU::UInt16.cast(GPU::UInt8.new(3).fill(200)).to_a

puts "== head and to_a"
s = GPU::Int32.new(3, 4).seq
show s.head(5)
show s.head(0)
show s.head(-2)
show s.head(100).size
show s.to_a
show GPU::UInt16.new(2, 2, 2).seq(1).to_a

puts "== inspect"
puts GPU::Int32.new(4).seq.inspect
puts GPU::UInt8.new(10).seq.inspect
puts GPU::UInt8.new(2, 3).seq(1).inspect
puts GPU::Int32.new(3, 8).seq.inspect
puts GPU::UInt16.new(2, 2, 5).seq.inspect
puts GPU::Int32.new(0).inspect
puts GPU::Int32.new(4).seq.to_s

puts "== a subclass keeps its class"
class Pixels < GPU::UInt8
end
px = Pixels.new(2, 2).fill(3)
show [px.class, px.to_a]
show [(px + 1).class, (px * 2).class, (-px).class]
show [px.reshape(4).class, px[0, true].class, px[1, 1].class]
show [Pixels.cast([1, 2]).class, Pixels[[1, 2]].class, Pixels.zeros(2).class]
show Pixels.cast(GPU::Int32.new(2).seq).class
show (GPU::UInt8.new(2, 2).fill(1) + px).class
show (px + GPU::UInt8.new(2, 2).fill(1)).class
show (px + GPU::Int32.new(2, 2).fill(1)).class
show (px + 0.5).class

puts "== frombuffer"
show GPU::UInt8.frombuffer("\x00\x01\x02\xff").to_a
show GPU::UInt16.frombuffer("\x01\x00\x02\x01\x00\x00").to_a
show GPU::Int32.frombuffer("\x01\x00\x00\x00\xff\xff\xff\xff").to_a
fbytes = "\x00\x00\x80\x3f\x00\x00\x00\xc0\x00\x00\x00\x3f\x00\x00\x00\x00"
fbuf = GPU::SFloat.frombuffer(fbytes)
show [fbuf.class, fbuf.shape, fbuf.to_a == [1.0, -2.0, 0.5, 0.0]]
cbuf = GPU::SComplex.frombuffer(fbytes)
show [cbuf.class, cbuf.shape, cbuf.to_a == [[1.0, -2.0], [0.5, 0.0]]]
show GPU::SFloat.frombuffer(fbytes, count: 2, offset: 4).to_a == [-2.0, 0.5]
show GPU::SFloat.frombuffer("\x99\x00\x00\x80\x3f", offset: 1).to_a == [1.0]
show GPU::SFloat.frombuffer("").to_a
show GPU::SComplex.frombuffer("").shape
show GPU::UInt8.frombuffer("\x01\x02", offset: 2).to_a
show Pixels.frombuffer("\x05\x06").class
