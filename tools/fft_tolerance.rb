# Measures how far fft2 and the chain of Example 1 are from NumPy on one large
# case. The numbers in the README (Dtypes and shapes > Complex arrays and
# FFT > Tolerance) come from this script.
#
#   tools/.venv/bin/python tools/fft_reference.py 256 /tmp/fft256.txt
#   mruby tools/fft_tolerance.rb /tmp/fft256.txt
#
# It prints, for the spectrum and for the filtered image:
#   max error   the largest |GPU - NumPy| over all elements (for a complex
#               element, the distance in the complex plane)
#   rms error   the root mean square of those distances
#   rms value   the root mean square of the reference's magnitudes
#   max value   its largest magnitude
# and the two ratios the tests use: max error / rms value, and rms error /
# rms value.

path = ARGV[0] or raise "usage: mruby tools/fft_tolerance.rb REFERENCE_FILE"
data = {}                      # key => rows, each an Array of Floats
File.read(path).each_line do |l|
  w = l.split(" ")
  next if w.empty? || w[0] == "#" || w[0] == "case"
  (data[w[0]] ||= []) << w[1..-1].map { |v| v.to_f }
end
rows = data["in"].size
cols = data["in"][0].size

# `got` and `want` are rows of numbers; a complex row is interleaved.
def report(label, got, want, parts)
  max_err = 0.0
  sq_err = 0.0
  sq_val = 0.0
  max_val = 0.0
  n = 0
  want.each_index do |r|
    g = got[r].flatten
    w = want[r]
    i = 0
    while i < w.size
      e = 0.0
      v = 0.0
      parts.times do |k|
        e += (g[i + k] - w[i + k])**2
        v += w[i + k]**2
      end
      sq_err += e
      sq_val += v
      max_err = e if e > max_err
      max_val = v if v > max_val
      n += 1
      i += parts
    end
  end
  max_err = Math.sqrt(max_err)
  rms_err = Math.sqrt(sq_err / n)
  rms_val = Math.sqrt(sq_val / n)
  puts "#{label}:"
  puts "  max error #{max_err}   rms error #{rms_err}"
  puts "  rms value #{rms_val}   max value #{Math.sqrt(max_val)}"
  puts "  max error / rms value = #{max_err / rms_val}"
  puts "  rms error / rms value = #{rms_err / rms_val}"
  puts "  max error / max value = #{max_err / Math.sqrt(max_val)}"
end

puts "device: #{GPU.info[:device]}, #{rows} x #{cols}"
img  = GPU::SFloat.cast(data["in"])
mask = GPU::SFloat.cast(data["mask"])
spec = img.fft2
report("fft2", spec.to_a, data["fft2"], 2)
report("ifft2(fft2(img) * mask).real", (spec * mask).ifft2.real.to_a, data["out"], 1)
report("ifft2(fft2(img)).real against img", spec.ifft2.real.to_a, data["in"], 1)
