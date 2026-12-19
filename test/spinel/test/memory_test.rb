# Arrays that nothing holds give their device memory back: the runtime's core
# calls the collect hook when the buffers have grown by GPU.gc_threshold, and
# the finalizer of each array releases its buffer (mruby-gpu-runtime's
# docs/spinel.md, section 5). Every result is checked while the collections
# run. mruby runs this program too and must print the same bytes, so it
# prints what both forms must agree on, not the counts that their collectors
# decide (README.md in test/spinel).
require "gpu_narray" if RUBY_ENGINE == "spinel"

GPU.pool_limit = 0      # a freed buffer goes back to the device at once
GC.start

# The device memory of one array of 1024 Int32. The device decides it, so the
# threshold is counted in it.
def unit
  before = GPU.memory[:bytes]
  a = GPU::Int32.new(1024)
  GPU.memory[:bytes] - before
end

one = unit
GPU.gc_threshold = 64 * one
start = GPU.memory[:buffers]
x = GPU::Int32.new(1024).seq

puts "== 2000 rounds of three temporaries, a collection every 64 arrays"
most = 0
wrong = 0
round = 0
while round < 2000
  # x * 2, its + 1 and its [] are dropped once the sum is read.
  total = (x * 2 + 1)[0...512].sum
  wrong += 1 if total != 262144
  n = GPU.memory[:buffers]
  most = n if n > most
  round += 1
end
puts "wrong sums: #{wrong}"
puts "most arrays alive, beyond those before: under 100: #{most - start < 100}"

puts "== chains of temporaries through the transforms"
wrong = 0
round = 0
while round < 200
  spectrum = GPU::SFloat.cast([1, 2, 1, 0, 1, 2, 1, 0]).rfft.power_spectrum(8)
  values = spectrum.to_a.map { |v| v.round }
  wrong += 1 if values != [64, 0, 16, 0, 0, 0, 16, 0]
  back = GPU::Int32.new(4, 4).seq.cast_to(GPU::SFloat).fft2.ifft2.real.cast_to(GPU::Int32)
  wrong += 1 if back.sum != 120
  round += 1
end
puts "wrong results: #{wrong}"

puts "== what is left"
x = nil
GC.start
puts "arrays alive, beyond those before: under 8: #{GPU.memory[:buffers] - start < 8}"
