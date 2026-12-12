# Ruby-side sugar for GPU::NArray and its dtype classes.
#
# The heavy lifting (allocation, transfer, arithmetic, reduction, cast,
# reshape, slicing) is in C. Here we add the conveniences that are easier and
# clearer to express in Ruby: mean, a Numo-like #inspect, and the
# zeros/ones/[] constructors.
#
# These classes are first defined in C (src/gpu_narray.c); the definitions
# below reopen them.

module GPU
  class NArray
    # Numo::SFloat.zeros(480, 640) / .ones(n) equivalents, for every dtype.
    def self.zeros(*shape)
      new(*shape).fill(0)
    end

    def self.ones(*shape)
      new(*shape).fill(1)
    end

    # GPU::SFloat[1, 2, 3] == GPU::SFloat.cast([1, 2, 3]), and
    # GPU::UInt8[[1, 2], [3, 4]] is two-dimensional, as in Numo.
    def self.[](*elements)
      cast(elements)
    end

    # a.cast_to(GPU::SFloat) == GPU::SFloat.cast(a), as in Numo.
    def cast_to(klass)
      klass.cast(self)
    end

    # A Float for every dtype.
    def mean
      sum.to_f / size
    end

    # Numo-like preview. One dimension:
    #   GPU::SFloat(shape=[1024]) [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, ..., (1024 total)]
    # More dimensions, in full up to 16 elements:
    #   GPU::UInt8(shape=[2, 3]) [[1, 2, 3], [4, 5, 6]]
    # and otherwise the start of the first row:
    #   GPU::UInt8(shape=[480, 640]) [[0, 1, 2, 3, 4, 5, ...], ..., (307200 total)]
    def inspect
      n = size
      if ndim == 1
        shown = n < 6 ? n : 6
        body = head(shown).join(", ")
        body += ", ..., (#{n} total)" if n > shown
        body = "[#{body}]"
      elsif n <= 16
        body = to_a.inspect
      else
        cols = shape[-1]
        shown = cols < 6 ? cols : 6
        body = head(shown).join(", ")
        body += ", ..." if cols > shown
        body = "[" * ndim + body + "]" + ", ...]" * (ndim - 2) + ", ..., (#{n} total)]"
      end
      "#{self.class}(shape=#{shape.inspect}) #{body}"
    end
    alias to_s inspect
  end

  class SFloat
    # Convenience for the common spectral path: rfft then power. The complex
    # spectrum stays on the GPU and is dropped once this returns.
    def power_spectrum(count = nil)
      count ? rfft.power_spectrum(count) : rfft.power_spectrum
    end
  end

  # A complex spectrum, as produced by GPU::SFloat#rfft.
  #
  # The buffer is interleaved (re, im), so a length-k spectrum occupies 2k
  # floats. NArray's inherited methods count floats, so the ones that should
  # count *points* are adjusted here.
  class SComplex
    def size
      super / 2
    end
    alias length size

    def shape
      [size]
    end

    # [[re, im], ...] -- the inherited to_a returns the interleaved floats.
    def to_a
      interleaved_to_pairs(super)
    end

    def head(k)
      interleaved_to_pairs(super(2 * k))
    end

    def inspect
      n = size
      shown = n < 3 ? n : 3
      body = head(shown).map { |c| "(#{c[0]}#{c[1] < 0 ? '-' : '+'}#{c[1].abs}i)" }.join(", ")
      body += ", ..., (#{n} total)" if n > shown
      "#{self.class}(shape=#{shape.inspect}) [#{body}]"
    end
    alias to_s inspect

    # Summing interleaved re/im components would be meaningless, so the
    # inherited reductions are withdrawn rather than left to mislead.
    # NoMethodError (not NotImplementedError) so that an ordinary
    # `rescue => e` catches it -- NotImplementedError is a ScriptError.
    def sum
      raise NoMethodError,
            "#{self.class}#sum is not defined; use #magnitude or #power_spectrum"
    end

    def mean
      raise NoMethodError,
            "#{self.class}#mean is not defined; use #magnitude or #power_spectrum"
    end

    # A spectrum is one-dimensional, and its buffer holds interleaved floats,
    # so the inherited reshape and slicing would cut it at the wrong places.
    # Two-dimensional complex arrays come with fft2.
    def reshape(*)
      raise NoMethodError, "#{self.class}#reshape is not defined yet"
    end

    def [](*)
      raise NoMethodError, "#{self.class}#[] is not defined yet; use #to_a"
    end

    def cast_to(*)
      raise NoMethodError,
            "#{self.class}#cast_to is not defined; use #magnitude or #power_spectrum"
    end

    private

    def interleaved_to_pairs(flat)
      out = []
      i = 0
      while i < flat.size
        out << [flat[i], flat[i + 1]]
        i += 2
      end
      out
    end
  end
end
