# Ruby-side sugar for GPU::NArray and its dtype classes.
#
# The heavy lifting (allocation, transfer, arithmetic, reduction, cast,
# reshape, slicing) is in C. Here we add the conveniences that are easier and
# clearer to express in Ruby: a Numo-like #inspect, and the zeros/ones/[]
# constructors.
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

    # Ruby numeric coercion protocol so `2.0 * a`, `1 + a`, `1.0 - a`,
    # `1.0 / a`, and `1 < a` work with a scalar on the left.
    def coerce(other)
      if other.is_a?(Integer) || other.is_a?(Float)
        [GPU::CoercedScalar.new(other), self]
      else
        raise TypeError, "#{other.class} can't be coerced into #{self.class}"
      end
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

  # Left-hand scalar wrapper returned by GPU::NArray#coerce.
  class CoercedScalar
    def initialize(value)
      @value = value
    end

    def +(other)
      other + @value
    end

    def *(other)
      other * @value
    end

    def -(other)
      other.__rsub__(@value)
    end

    def /(other)
      other.__rdiv__(@value)
    end

    def <(other)
      other > @value
    end

    def <=(other)
      other >= @value
    end

    def >(other)
      other < @value
    end

    def >=(other)
      other <= @value
    end
  end

  class SFloat
    # Convenience for the common spectral path: rfft then power. The complex
    # spectrum stays on the GPU and is dropped once this returns.
    def power_spectrum(count = nil)
      count ? rfft.power_spectrum(count) : rfft.power_spectrum
    end
  end

  # A complex float32 array: what GPU::SFloat#rfft and #fft2 return.
  #
  # A complex array of shape S is a float32 buffer of shape S + [2], the two
  # parts (re, im) of each element side by side. NArray's inherited methods
  # see that buffer, so the ones that describe the array are adjusted here to
  # count complex elements.
  class SComplex
    def shape
      super[0...-1]
    end

    def ndim
      super - 1
    end

    def size
      super / 2
    end
    alias length size

    # NumPy and Ruby's Complex have both names.
    alias conjugate conj

    # The inherited to_a is already right: nested like the shape, with each
    # element as [re, im].

    # The first k elements in row-major order, as [[re, im], ...].
    def head(k)
      flat = super(2 * k)
      out = []
      i = 0
      while i < flat.size
        out << [flat[i], flat[i + 1]]
        i += 2
      end
      out
    end

    # GPU::SComplex(shape=[8]) [(28.0+0.0i), (-4.0+9.65i), (-4.0+4.0i), ..., (8 total)]
    # GPU::SComplex(shape=[256, 256]) [[(1.0+0.0i), (0.5-2.0i), (0.0+0.0i), ...], ..., (65536 total)]
    def inspect
      n = size
      last = shape[-1]
      shown = last < 3 ? last : 3
      body = head(shown).map { |c| "(#{c[0]}#{c[1] < 0 ? '-' : '+'}#{c[1].abs}i)" }.join(", ")
      if ndim == 1
        body += ", ..., (#{n} total)" if n > shown
        body = "[#{body}]"
      else
        body += ", ..." if last > shown
        body = "[" * ndim + body + "]" + ", ...]" * (ndim - 2) + ", ..., (#{n} total)]"
      end
      "#{self.class}(shape=#{shape.inspect}) #{body}"
    end
    alias to_s inspect

    # Summing interleaved re/im components would be meaningless, so the
    # inherited reductions are withdrawn rather than left to mislead.
    # NoMethodError (not NotImplementedError) so that an ordinary
    # `rescue => e` catches it -- NotImplementedError is a ScriptError.
    def sum(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#sum is not defined yet; use #real, #imag or #abs"
    end

    def mean(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#mean is not defined yet; use #real, #imag or #abs"
    end

    # NumPy orders complex numbers by their real parts, then their imaginary
    # parts. Not written yet.
    def max(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#max is not defined yet; use #real, #imag or #abs"
    end

    def min(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#min is not defined yet; use #real, #imag or #abs"
    end

    def argmax(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#argmax is not defined yet; use #real, #imag or #abs"
    end

    def argmin(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#argmin is not defined yet; use #real, #imag or #abs"
    end

    def prod(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#prod is not defined yet; use #real, #imag or #abs"
    end

    def ptp(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#ptp is not defined yet; use #real, #imag or #abs"
    end

    def var(axis: nil, ddof: 0, keepdims: false)
      raise NoMethodError,
            "#{self.class}#var is not defined yet; use #real, #imag or #abs"
    end

    def std(axis: nil, ddof: 0, keepdims: false)
      raise NoMethodError,
            "#{self.class}#std is not defined yet; use #real, #imag or #abs"
    end

    def cumsum(axis: nil)
      raise NoMethodError,
            "#{self.class}#cumsum is not defined yet; use #real, #imag or #abs"
    end

    def cumprod(axis: nil)
      raise NoMethodError,
            "#{self.class}#cumprod is not defined yet; use #real, #imag or #abs"
    end

    def sort(axis: -1)
      raise NoMethodError,
            "#{self.class}#sort is not defined yet; use #real, #imag or #abs"
    end

    def argsort(axis: -1)
      raise NoMethodError,
            "#{self.class}#argsort is not defined yet; use #real, #imag or #abs"
    end

    def median(axis: nil, keepdims: false)
      raise NoMethodError,
            "#{self.class}#median is not defined yet; use #real, #imag or #abs"
    end

    def histogram(bins: 10, range: nil)
      raise NoMethodError,
            "#{self.class}#histogram is not defined yet; use #real, #imag or #abs"
    end

    # Not written for complex arrays yet: the inherited ones would treat the
    # two parts of an element as a dimension.
    def reshape(*)
      raise NoMethodError, "#{self.class}#reshape is not defined yet"
    end

    def [](*)
      raise NoMethodError, "#{self.class}#[] is not defined yet; use #real or #to_a"
    end

    def []=(*)
      raise NoMethodError, "#{self.class}#[]= is not defined yet"
    end

    def cast_to(*)
      raise NoMethodError,
            "#{self.class}#cast_to is not defined; use #real, #imag or #abs"
    end

    def seq(*)
      raise NoMethodError, "#{self.class}#seq is not defined"
    end

    def fill(*)
      raise NoMethodError, "#{self.class}#fill is not defined"
    end

    def sin
      raise NoMethodError, "#{self.class}#sin is not defined for complex arrays; use #real, #imag or #abs"
    end

    def cos
      raise NoMethodError, "#{self.class}#cos is not defined for complex arrays; use #real, #imag or #abs"
    end

    def sqrt
      raise NoMethodError, "#{self.class}#sqrt is not defined for complex arrays; use #real, #imag or #abs"
    end

    def exp
      raise NoMethodError, "#{self.class}#exp is not defined for complex arrays; use #real, #imag or #abs"
    end

    def log
      raise NoMethodError, "#{self.class}#log is not defined for complex arrays; use #real, #imag or #abs"
    end

    def eq(*)
      raise NoMethodError, "#{self.class}#eq is not defined for complex arrays; use #real, #imag or #abs"
    end

    def ne(*)
      raise NoMethodError, "#{self.class}#ne is not defined for complex arrays; use #real, #imag or #abs"
    end

    def lt(*)
      raise NoMethodError, "#{self.class}#lt is not defined for complex arrays; use #real, #imag or #abs"
    end

    def le(*)
      raise NoMethodError, "#{self.class}#le is not defined for complex arrays; use #real, #imag or #abs"
    end

    def gt(*)
      raise NoMethodError, "#{self.class}#gt is not defined for complex arrays; use #real, #imag or #abs"
    end

    def ge(*)
      raise NoMethodError, "#{self.class}#ge is not defined for complex arrays; use #real, #imag or #abs"
    end

    def <(*)
      raise NoMethodError, "#{self.class}#< is not defined for complex arrays; use #real, #imag or #abs"
    end

    def <=(*)
      raise NoMethodError, "#{self.class}#<= is not defined for complex arrays; use #real, #imag or #abs"
    end

    def >(*)
      raise NoMethodError, "#{self.class}#> is not defined for complex arrays; use #real, #imag or #abs"
    end

    def >=(*)
      raise NoMethodError, "#{self.class}#>= is not defined for complex arrays; use #real, #imag or #abs"
    end
  end
end
