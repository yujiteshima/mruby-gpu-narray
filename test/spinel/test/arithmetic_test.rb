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

puts "== math functions"
mf = GPU::SFloat[0.0, 1.0, 4.0, 9.0]
show [mf.sqrt.class, mf.sqrt.cast_to(GPU::Int32).to_a]
show((GPU::SFloat[0.0].sin * 1000).cast_to(GPU::Int32).to_a)
show((GPU::SFloat[0.0].cos * 1000).cast_to(GPU::Int32).to_a)
show((GPU::SFloat[0.0].exp * 1000).cast_to(GPU::Int32).to_a)
show((GPU::SFloat[1.0].log * 1000).cast_to(GPU::Int32).to_a)
show [GPU::Int32[-5, 0, 7].abs.class, GPU::Int32[-5, 0, 7].abs.to_a]
show [GPU::UInt8[0, 255].abs.class, GPU::UInt8[0, 255].abs.to_a]
show [GPU::SFloat[-2.0, 3.0].abs.class, GPU::SFloat[-2.0, 3.0].abs.cast_to(GPU::Int32).to_a]

puts "== comparisons and GPU.where"
c1 = GPU::Int32[1, 2, 3, 4]
c2 = GPU::Int32[2, 2, 1, 4]
show [c1.eq(c2).class, c1.eq(c2).to_a]
show c1.ne(c2).to_a
show((c1 < c2).to_a)
show((c1 <= c2).to_a)
show((c1 > c2).to_a)
show((c1 >= c2).to_a)
show((c1 > 2).to_a)
show [c1 == c1, c1 == c2, c1 != c2]
show [GPU.where(c1 > 2, c1, 0).class, GPU.where(c1 > 2, c1, 0).to_a]
show [GPU.where(c1 > 2, 10, c1).class, GPU.where(c1 > 2, 10, c1).to_a]
show [GPU.where(c1 > 2, 1, -1).class, GPU.where(c1 > 2, 1, -1).to_a]
show [GPU.where(GPU::UInt8[[1], [0]], GPU::Int32[10, 20], GPU::Int32[[100, 200], [300, 400]]).to_a]

puts "== left-hand scalar coerce"
ls = GPU::SFloat[1.0, 2.0, 4.0]
show [((2.0 * ls).class), (2.0 * ls).cast_to(GPU::Int32).to_a]
show((1 + ls).cast_to(GPU::Int32).to_a)
show((5.0 - ls).cast_to(GPU::Int32).to_a)
show((8.0 / ls).cast_to(GPU::Int32).to_a)
show [(10 - GPU::Int32[1, 2, 3]).class, (10 - GPU::Int32[1, 2, 3]).to_a]
show [(10 / GPU::Int32[3, -3, 0]).class, (10 / GPU::Int32[3, -3, 0]).to_a]
show [(1 - GPU::UInt8[2, 0]).class, (1 - GPU::UInt8[2, 0]).to_a]
show((ls > 2).to_a)
show((ls >= 2).to_a)
show((ls < 2).to_a)
show((ls <= 2).to_a)
cz = GPU::SComplex.cast([[1.0, 2.0]])
show [(1.0 - cz).class, (1.0 - cz).real.cast_to(GPU::Int32).to_a, (1.0 - cz).imag.cast_to(GPU::Int32).to_a]
show [(5.0 / cz).class, (5.0 / cz).real.cast_to(GPU::Int32).to_a, (5.0 / cz).imag.cast_to(GPU::Int32).to_a]

puts "== prod, ptp, var, std, keepdims, and multi-axis"
show GPU::Int32[1, 2, 3, 4].prod
show GPU::Int32[100000, 100000].prod
show GPU::UInt8.new(0).prod
show [a.prod(axis: 0).class, a.prod(axis: 0).to_a]
show a.prod(axis: 1).to_a
show GPU::UInt8[10, 255, 40].ptp
show [GPU::UInt8[[1, 30, 5], [10, 10, 20]].ptp(axis: 0).class, GPU::UInt8[[1, 30, 5], [10, 10, 20]].ptp(axis: 0).to_a]
v1 = GPU::SFloat[1.0, 2.0, 3.0]
show (v1.var * 300).round
show (v1.var(ddof: 1) * 100).round
show (v1.std(ddof: 1) * 100).round
u8v = GPU::UInt8[[1, 2], [3, 4]]
show [u8v.var(axis: 0).class, (u8v.var(axis: 0) * 100).cast_to(GPU::Int32).to_a]
a3 = GPU::SFloat.new(2, 3, 4).seq
show a3.sum(axis: [0, 2]).cast_to(GPU::Int32).to_a
show a3.sum(axis: [-1, 0]).cast_to(GPU::Int32).to_a
kd = a3.sum(axis: [0, 2], keepdims: true)
show [kd.shape, kd.cast_to(GPU::Int32).to_a]
show (a3.var(axis: [0, 2]) * 100).cast_to(GPU::Int32).to_a
show (a3.std(axis: 1, ddof: 1) * 100).cast_to(GPU::Int32).to_a
show a3.ptp(axis: [0, 2]).cast_to(GPU::Int32).to_a
show [a3.argmax(axis: 1, keepdims: true).shape, a3.argmax(axis: 1, keepdims: true).to_a]
show [a3.argmax(keepdims: true).shape, a3.argmax(keepdims: true).to_a]
show a.sum(axis: []).to_a
show [v1.sum(axis: 0, keepdims: true).shape, v1.sum(axis: 0, keepdims: true).cast_to(GPU::Int32).to_a]
mat = GPU::SFloat[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
show((mat - mat.mean(axis: 1, keepdims: true)).cast_to(GPU::Int32).to_a)

puts "== matmul and RNG"
ma = GPU::SFloat[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
mb = GPU::SFloat[[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
mc = ma.matmul(mb)
show [mc.class, mc.shape, mc.cast_to(GPU::Int32).to_a]
show GPU.matmul(ma, mb).cast_to(GPU::Int32).to_a
# Non-multiple-of-16 [17, 19] x [19, 13] of ones => every element == 19
m17 = GPU::SFloat.ones(17, 19).matmul(GPU::SFloat.ones(19, 13))
m17i = m17.cast_to(GPU::Int32)
show [m17.shape, m17i[0, 0], m17i[16, 12]]
# Batched 3-D and 3-D x 2-D broadcast
bma = GPU::SFloat.cast([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 0.0], [0.0, 2.0]]])
bmb = GPU::SFloat.cast([[[1.0, 0.0], [0.0, 1.0]], [[5.0, 6.0], [7.0, 8.0]]])
show bma.matmul(bmb).cast_to(GPU::Int32).to_a
show bma.matmul(GPU::SFloat[[1.0, 1.0], [0.0, 1.0]]).cast_to(GPU::Int32).to_a
show GPU::SFloat.new(2, 0).matmul(GPU::SFloat.new(0, 3)).cast_to(GPU::Int32).to_a

r1 = GPU::SFloat.rand(4, seed: 42)
r2 = GPU.rand(4, seed: 42)
r3 = GPU::SFloat.rand(4, seed: 43)
show [r1.class, r1.shape, r1.to_a == r2.to_a, r1.to_a != r3.to_a]
show((r1 * 16777216.0).cast_to(GPU::Int32).to_a)
rn1 = GPU::SFloat.rand_norm(2, 3, seed: 42)
rn2 = GPU.rand_norm([2, 3], seed: 42)
show [rn1.class, rn1.shape, rn1.to_a == rn2.to_a]
big_u = GPU::SFloat.rand(16384, seed: 123)
show [big_u.min >= 0.0 && big_u.max < 1.0, (big_u.mean - 0.5).abs < 0.02]
big_n = GPU::SFloat.rand_norm(16384, seed: 123)
show [big_n.mean.abs < 0.05, (big_n.std - 1.0).abs < 0.05]

puts "== parallel primitives: scan, sort, median, histogram"
show [a.cumsum.class, a.cumsum.to_a]
show a.cumsum(axis: 0).to_a
show a.cumsum(axis: 1).to_a
show a.cumprod(axis: 1).to_a
show [GPU::UInt8[200, 200].cumsum.class, GPU::UInt8[200, 200].cumsum.to_a]
cs600 = GPU::Int32.ones(600).cumsum
show [cs600[0], cs600[255], cs600[256], cs600[599]]
s1 = GPU::Int32[5, 2, 5, 1, 2, 5]
show [s1.sort.class, s1.sort.to_a, s1.argsort.to_a]
show [GPU::UInt8[200, 5, 0, 5].sort.class, GPU::UInt8[200, 5, 0, 5].sort.to_a]
m2s = GPU::Int32[[9, 2, 7], [4, 8, 1]]
show [m2s.sort(axis: 0).to_a, m2s.sort(axis: nil).to_a]
show m2s.argsort(axis: 1).to_a
s600 = GPU::Int32.new(600).seq(600, -1).sort
show [s600[0], s600[299], s600[599]]
mm = GPU::Int32[[10, 7, 4], [3, 2, 1]]
show (mm.median * 10).round
show((mm.median(axis: 0) * 10).cast_to(GPU::Int32).to_a)
show [mm.median(axis: 1, keepdims: true).shape, mm.median(axis: 1, keepdims: true).cast_to(GPU::Int32).to_a]
hc, he = GPU::Int32[1, 2, 1].histogram(bins: 3, range: [0, 3])
show [hc.class, hc.to_a, he.class, he.cast_to(GPU::Int32).to_a]
hc2, he2 = GPU.histogram(GPU::SFloat[5.0, 5.0, 5.0], bins: 4)
show [hc2.to_a, (he2 * 100).cast_to(GPU::Int32).to_a]
