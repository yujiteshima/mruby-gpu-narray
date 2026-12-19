# Times reductions of a 480 x 640 SFloat (a frame of Example 3's size) on the
# GPU, with the result read back, against the same in Ruby on the host from
# to_a: what a program did before reductions along an axis.
#
#   mruby tools/reduce_timing.rb [runs]     runs: 50 if not given
#
# For each reduction: the median wall time of the GPU's (dispatches, wait and
# reading the result back), the GPU's own time from GPU.profile (the median
# of the runs' sums over their dispatches), and the host's: to_a, then the
# reduction over the nested Arrays in Ruby. Each is run once first, so that
# the pipelines exist.

RUNS = (ARGV[0] || 50).to_i
FRAME = GPU::SFloat.new(480, 640).seq(0, 0.001)

def median(xs)
  s = xs.sort
  n = s.size
  n.odd? ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2.0
end

def ms(t0)
  (Time.now.to_f - t0) * 1000.0
end

def col_reduce(rows)
  (0...rows[0].size).map { |c| yield(rows.map { |r| r[c] }) }
end

# Over every element, row by row: an mruby Array holds at most 131072
# elements, so the frame cannot be flattened.
def host_argmax(rows)
  best = nil
  at = 0
  rows.each_with_index do |r, i|
    m = r.max
    if best.nil? || m > best
      best = m
      at = i * r.size + r.index(m)
    end
  end
  at
end

# name => [GPU, host from the nested Arrays]
CASES = [
  ["sum(axis: 0)",    lambda { FRAME.sum(axis: 0).to_a },    lambda { |rows| col_reduce(rows) { |v| v.sum } }],
  ["sum(axis: 1)",    lambda { FRAME.sum(axis: 1).to_a },    lambda { |rows| rows.map { |r| r.sum } }],
  ["mean(axis: 1)",   lambda { FRAME.mean(axis: 1).to_a },   lambda { |rows| rows.map { |r| r.sum / r.size } }],
  ["max(axis: 0)",    lambda { FRAME.max(axis: 0).to_a },    lambda { |rows| col_reduce(rows) { |v| v.max } }],
  ["argmax(axis: 1)", lambda { FRAME.argmax(axis: 1).to_a }, lambda { |rows| rows.map { |r| r.index(r.max) } }],
  ["argmax",          lambda { FRAME.argmax },               lambda { |rows| host_argmax(rows) }],
]

puts "device: #{GPU.info[:device]} (#{GPU.info[:backend]}), #{RUNS} runs, [480, 640] SFloat"
puts "%-16s %10s %10s %10s %10s %8s" % ["reduction", "GPU ms", "GPU-only", "to_a ms", "Ruby ms", "host/GPU"]
CASES.each do |name, gpu, host|
  gpu.call
  host.call(FRAME.to_a)
  wall = []
  dev = []
  to_a = []
  ruby = []
  RUNS.times do
    GPU.sync
    t0 = Time.now.to_f
    gpu.call
    wall << ms(t0)
    dev << GPU.profile { gpu.call }.dispatches.map { |d| d[:time_us] }.sum / 1000.0
    t0 = Time.now.to_f
    rows = FRAME.to_a
    to_a << ms(t0)
    t0 = Time.now.to_f
    host.call(rows)
    ruby << ms(t0)
  end
  g = median(wall)
  h = median(to_a) + median(ruby)
  puts "%-16s %10.3f %10.3f %10.3f %10.3f %7.0fx" % [name, g, median(dev), median(to_a), median(ruby), h / g]
end
