# Complex arrays and the spectral transforms. mruby runs this program too and
# must print the same bytes. A float32 result is printed as Integers: each
# value times a scale, rounded. The inputs are chosen so that the exact
# results are whole at that scale, which keeps the rounding away from .5 on
# every device (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

# Prints a value as p does, but through puts: mruby 3.4 buffers p apart from
# puts, and in a file their lines came out of order.
def show(value)
  puts value.inspect
end

# A real array, as Integers: each element times `scale`, rounded.
def ints(a, scale)
  a.to_a.flatten.map { |v| (v * scale).round }
end

# A complex array, as [re, im] pairs of Integers.
def pairs(c, scale)
  out = []
  flat = c.to_a.flatten
  i = 0
  while i < flat.size
    out << [(flat[i] * scale).round, (flat[i + 1] * scale).round]
    i += 2
  end
  out
end

puts "== rfft"
impulse = GPU::SFloat.cast([1, 0, 0, 0, 0, 0, 0, 0])
s = impulse.rfft
show [s.class, s.shape, s.ndim, s.size, s.length]
show pairs(s, 100)
x = GPU::SFloat.cast([1, 2, 1, 0, 1, 2, 1, 0])
sx = x.rfft
show pairs(sx, 100)
show ints(sx.magnitude, 100)
show ints(sx.power_spectrum, 100)
show ints(sx.magnitude(8), 100)
show ints(sx.power_spectrum(3), 100)
show ints(sx.magnitude(100), 100)
show ints(x.power_spectrum, 100)
show ints(x.power_spectrum(2), 100)
show ints(sx.real, 100)
show [sx.real.class, sx.magnitude.class, sx.power_spectrum.class]
show ints(GPU::SFloat.new(16).fill(0.5).rfft.magnitude, 100)

puts "== complex arrays"
show [sx.head(3).size, pairs(GPU::SComplex.cast(sx.head(3)), 100)]
z = GPU::SComplex.cast([[[1, 2], [3, -4]], [[5, 6], [7, 8]]])
show [z.class, z.shape, z.ndim, z.size]
show pairs(z, 1)
show ints(z.real, 1)
show z.real.shape
show pairs(z + z, 1)
show pairs(z - z, 1)
show pairs(z * 2, 1)
show pairs(z / 2, 10)
show pairs(z * GPU::SFloat.cast([[1, 2], [3, 4]]), 1)
show (z * 2).class
w = GPU::SComplex.cast([[3, 4], [6, -8]])
show [w.shape, pairs(w, 1), ints(w.real, 1)]
show ints(w.magnitude(2), 100)
show ints(w.power_spectrum(2), 100)

puts "== fft2 and ifft2"
g = GPU::Int32.new(4, 4).seq.cast_to(GPU::SFloat)
fg = g.fft2
show [fg.class, fg.shape, fg.size]
show pairs(fg, 100)
back = fg.ifft2
show [back.class, back.shape]
show ints(back.real, 100)
show ints(g.ifft2.fft2.real, 100)
show pairs(GPU::SComplex.cast([[[1, 1], [0, 0]], [[0, 0], [0, 0]]]).fft2, 100)
show pairs(GPU::SFloat.new(2, 8).fill(1).fft2, 100)

puts "== fftfreq"
show ints(GPU.fftfreq(8), 1000)
show ints(GPU.fftfreq(8, 0.5), 1000)
show ints(GPU.fftfreq(5), 1000)
show ints(GPU.fftfreq(1), 1000)
show ints(GPU::SFloat.fftfreq(4, 2), 1000)
show [GPU.fftfreq(4).class, GPU::SFloat.fftfreq(4).class, GPU.fftfreq(6).shape]

puts "== axis FFT and irfft"
m24 = GPU::Int32.new(2, 4).seq.cast_to(GPU::SFloat)
show pairs(m24.rfft(axis: 0), 100)
show pairs(m24.rfft(axis: 1), 100)
show ints(m24.rfft(axis: 0).irfft(axis: 0), 100)
show ints(m24.rfft(axis: 1).irfft(axis: 1, n: 4), 100)
show ints(m24.fft(axis: 1).ifft(axis: 1).real, 100)
show pairs(m24.fft(axis: 0).ifft(axis: 0), 100)

puts "== fftshift and ifftshift"
show GPU::Int32[0, 1, 2, 3, 4].fftshift.to_a
show GPU::Int32[3, 4, 0, 1, 2].ifftshift.to_a
show GPU::UInt8[[0, 1, 2], [3, 4, 5]].fftshift.to_a
show GPU::UInt8[[0, 1, 2], [3, 4, 5]].fftshift(axes: 0).to_a
show pairs(GPU::SComplex.cast([[1, 2], [3, 4], [5, 6]]).fftshift, 1)

puts "== rfftfreq"
show ints(GPU.rfftfreq(8), 1000)
show ints(GPU.rfftfreq(8, 0.5), 1000)
show ints(GPU::SFloat.rfftfreq(5), 1000)
show ints(GPU.rfftfreq(1), 1000)

puts "== windows"
show ints(GPU.hanning(0), 100)
show ints(GPU.hanning(1), 100)
show ints(GPU.hanning(3), 100)
show ints(GPU.hann(3), 100)
show ints(GPU::SFloat.hamming(3), 100)
show ints(GPU.blackman(5), 100)

puts "== angle"
za = GPU::SComplex.cast([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, -1]])
show [za.angle.class, za.angle.shape]
show ints(za.angle, 1000)
za2 = GPU::SComplex.cast([[[1, 0], [0, 1]], [[-1, 0], [0, -1]]])
show [za2.angle.shape, ints(za2.angle, 1000)]
