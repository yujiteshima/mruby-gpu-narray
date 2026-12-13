# Write .npy files with GPU::NArray#save_npy, for NumPy to load.
#
#   mruby tools/npy_write.rb DIR
#   tools/.venv/bin/python tools/npy_fixtures.py --check DIR
#
# DIR must exist. The arrays are the ones of arrays() and check() in
# tools/npy_fixtures.py: change them together.

dir = ARGV[0]
unless dir
  puts "usage: mruby tools/npy_write.rb DIR"
  exit 1
end

c64_3d = []
8.times { |k| c64_3d << [k.to_f, 0.25 - 0.5 * k] }

arrays = {
  "f32_1d"      => GPU::SFloat[-1.0, -0.5, 0.0, 0.5, 1.0],
  "f32_2d"      => GPU::SFloat.new(3, 4).seq(0, 0.25),
  "f32_4d"      => GPU::SFloat.new(2, 3, 4, 5).seq,
  "f32_special" => GPU::SFloat[Float::INFINITY, -Float::INFINITY, 3.4028234663852886e38, 1.0e-45, -0.0],
  "u8_2d"       => GPU::UInt8[[0, 1, 127], [128, 254, 255]],
  "u16_1d"      => GPU::UInt16[0, 1, 255, 256, 65535],
  "i32_2d"      => GPU::Int32[[-2147483648, -1], [0, 2147483647]],
  "c64_1d"      => GPU::SComplex.cast([[1, 2], [-3.5, 0], [0, -0.25]]),
  "c64_3d"      => GPU::SComplex.cast([[c64_3d[0, 2], c64_3d[2, 2]], [c64_3d[4, 2], c64_3d[6, 2]]]),
  "empty_f32"   => GPU::SFloat.new(0),
  "empty_u8"    => GPU::UInt8.new(2, 0, 3),
  # An empty GPU::SComplex cannot be made from a Ruby Array; test/narray_test.rb
  # loads one and saves it again.

  # Results of GPU work, read back when they are saved.
  "gpu_sum"     => GPU::SFloat[[1, 2], [3, 4]] + GPU::SFloat[[10, 20], [30, 40]],
  "gpu_cast"    => GPU::UInt8.cast(GPU::Int32[0, 1, 255, 256, 300]),
  "gpu_rfft"    => GPU::SFloat.new(8).seq.rfft,
  "gpu_slice"   => GPU::Int32.new(2, 3, 4, 5).seq[1, 0...2, 1...3, true],
}

arrays.each do |name, a|
  a.save_npy("#{dir}/#{name}.npy")
  puts "wrote #{dir}/#{name}.npy: #{a.class} #{a.shape.inspect}"
end
