#!/usr/bin/env python3
"""Reference values from NumPy for the complex arithmetic tests of mruby-gpu-narray.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
    tools/.venv/bin/python tools/complex_reference.py   # writes test/fixtures/complex_numpy.txt

Each case is one operation of GPU::SComplex, done by NumPy on complex64
arrays (and float32, uint8, int32 arrays and Python numbers): what NumPy
gives, and how far from it a result may be. The inputs are float32 values,
because that is what an SComplex holds.

An int32 array next to a complex64 one makes complex128 in NumPy. The gem
converts it to float32 and gives complex64, so that case is written with the
array converted first.

The file is plain text, read by test/narray_test.rb:

    case <name> <op>              op: add sub mul div conj imag abs, or
                                  example2 (the phase correlation of Example 2)
    <key> <type> <shape> <values> an array: type c64 (the values interleaved
                                  re, im), f32, u8 or i32, and shape as 3x4
    <key> float <value>           a Python float, or
    <key> int <value>             a Python int, on the right of the operation

The keys are a and b (the operands), want (NumPy's result) and scale. With a
scale, each part of each element of the result may differ from want by
TOL * scale (test/narray_test.rb), where scale is the size of the exact result
the rounding is relative to: |a| |b| for a product, |a| / |b| for a quotient,
|a| + |b| for a sum and |z| for abs. Without one, the result must be want
exactly, NaN for nan and with the sign of each zero and infinity.

The fixture was written with NumPy 2.0.2 on an arm64 Mac. NumPy's last bits
depend on the machine (it fuses multiply-adds where the CPU has them), far
inside the tolerance of the tests.
"""
import warnings

import numpy as np

warnings.simplefilter("ignore")   # the divisions by zero are on purpose
C64 = np.complex64
F32 = np.float32


def num(v):
    v = float(v)
    return repr(v)   # nan, inf, -inf, -0.0 as Python writes them


def array_line(key, a):
    a = np.asarray(a)
    shape = "x".join(str(d) for d in a.shape)
    if a.dtype == C64:
        flat = np.stack([a.real, a.imag], axis=-1).reshape(-1)
        kind = "c64"
    else:
        flat = a.reshape(-1)
        kind = {np.dtype(F32): "f32", np.dtype(np.uint8): "u8", np.dtype(np.int32): "i32"}[a.dtype]
    if kind in ("u8", "i32"):
        values = " ".join(str(int(v)) for v in flat)
    else:
        values = " ".join(num(v) for v in flat)
    return "%s %s %s %s" % (key, kind, shape, values)


def operand_line(key, x):
    if isinstance(x, float):
        return "%s float %s" % (key, num(x))
    if isinstance(x, int):
        return "%s int %d" % (key, x)
    return array_line(key, x)


def complex_array(rng, shape, spread=1.0):
    re = (rng.standard_normal(shape) * spread).astype(F32)
    im = (rng.standard_normal(shape) * spread).astype(F32)
    return (re + 1j * im).astype(C64)


def magnitude(x):
    """|x| in double precision, for an array, a number or a float32 array."""
    return np.abs(np.asarray(x).astype(np.complex128))


def binop_case(name, op, a, b, exact=False):
    f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op]
    # The gem converts an int32 array to float32 first (see the top).
    bb = b.astype(F32) if isinstance(b, np.ndarray) and b.dtype == np.int32 else b
    aa = a.astype(F32) if isinstance(a, np.ndarray) and a.dtype == np.int32 else a
    want = f(aa, bb)
    assert want.dtype == C64, (name, want.dtype)
    ma, mb = magnitude(a), magnitude(b)
    scale = {"add": ma + mb, "sub": ma + mb, "mul": ma * mb, "div": ma / mb}[op]
    scale = np.broadcast_to(scale, want.shape).astype(np.float64)
    out = ["case %s %s" % (name, op), operand_line("a", a), operand_line("b", b), array_line("want", want)]
    if not exact and np.all(np.isfinite(want.view(F32))):
        out.append("scale %s %s" % ("x".join(str(d) for d in want.shape), " ".join(num(v) for v in scale.reshape(-1))))
    return out


def unary_case(name, op, z, exact=False):
    want = {"conj": np.conj, "imag": np.imag, "abs": np.abs}[op](z)
    out = ["case %s %s" % (name, op), array_line("a", z), array_line("want", want)]
    if not exact:
        scale = magnitude(z)
        out.append("scale %s %s" % ("x".join(str(d) for d in want.shape), " ".join(num(v) for v in scale.reshape(-1))))
    return out


def fixtures():
    rng = np.random.default_rng(20261213)
    out = ["# Written by tools/complex_reference.py with NumPy %s. Do not edit." % np.__version__]

    # Two complex arrays, as they are and broadcast; three dimensions.
    out += binop_case("mul_complex_complex", "mul", complex_array(rng, (3, 4)), complex_array(rng, (3, 4)))
    out += binop_case("mul_complex_complex_broadcast", "mul", complex_array(rng, (2, 1, 3)), complex_array(rng, (4, 1)))
    out += binop_case("div_complex_complex", "div", complex_array(rng, (5, 4)), complex_array(rng, (5, 4)))
    out += binop_case("div_complex_complex_broadcast", "div", complex_array(rng, (4, 1)), complex_array(rng, (3,)))
    # Divisors whose |b|^2 underflows or overflows float32: Smith's division
    # never forms it.
    out += binop_case("div_tiny_divisor", "div", complex_array(rng, (6,), 1e10), complex_array(rng, (6,), 1e-20))
    out += binop_case("div_huge_divisor", "div", complex_array(rng, (6,)), complex_array(rng, (6,), 1e25))
    out += binop_case("add_complex_complex_broadcast", "add", complex_array(rng, (2, 3)), complex_array(rng, (3,)))

    # Complex and real arrays, either side, of each kind of dtype.
    out += binop_case("div_complex_real", "div", complex_array(rng, (2, 3, 4)), rng.standard_normal((3, 1)).astype(F32))
    out += binop_case("div_real_complex", "div", rng.standard_normal((4,)).astype(F32), complex_array(rng, (3, 4)))
    out += binop_case("add_complex_real", "add", complex_array(rng, (3, 4)), rng.standard_normal((4,)).astype(F32))
    out += binop_case("sub_complex_real", "sub", complex_array(rng, (3, 4)), rng.standard_normal((3, 1)).astype(F32))
    out += binop_case("add_real_complex", "add", rng.standard_normal((2, 1, 1)).astype(F32), complex_array(rng, (3, 2)))
    out += binop_case("sub_real_complex", "sub", rng.standard_normal((3, 1)).astype(F32), complex_array(rng, (4,)))
    out += binop_case("mul_complex_real", "mul", complex_array(rng, (3, 4)), rng.standard_normal((3, 4)).astype(F32))
    out += binop_case("mul_real_complex", "mul", rng.standard_normal((4,)).astype(F32), complex_array(rng, (2, 4)))
    out += binop_case("sub_complex_uint8", "sub", complex_array(rng, (2, 5)), rng.integers(0, 256, (5,)).astype(np.uint8))
    out += binop_case("div_uint8_complex", "div", rng.integers(0, 256, (2, 3)).astype(np.uint8), complex_array(rng, (2, 3)))
    out += binop_case("add_complex_int32", "add", complex_array(rng, (2, 3)), rng.integers(-1000, 1000, (3,)).astype(np.int32))

    # Complex arrays and numbers.
    out += binop_case("add_complex_float", "add", complex_array(rng, (5,)), 0.375)
    out += binop_case("sub_complex_int", "sub", complex_array(rng, (2, 3)), 3)
    out += binop_case("mul_complex_float", "mul", complex_array(rng, (5,)), -2.5)
    out += binop_case("div_complex_float", "div", complex_array(rng, (2, 2, 2)), 0.37)
    out += binop_case("div_complex_int", "div", complex_array(rng, (7,)), 3)

    # conj, imag and abs.
    out += unary_case("conj_three_dimensions", "conj", complex_array(rng, (2, 3, 4)), exact=True)
    out += unary_case("imag_two_dimensions", "imag", complex_array(rng, (3, 5)), exact=True)
    z = complex_array(rng, (4, 5))
    z[0, :] *= F32(1e30)
    z[1, :] *= F32(1e-30)
    z[2, 0] = 0
    z[2, 1] = C64(complex(3, 0))
    z[2, 2] = C64(complex(0, -4))
    out += unary_case("abs_range", "abs", z)

    # Division by zero: a divisor 0 + 0i, whatever the signs of its zeros,
    # divides each part by +0.
    special = np.array([1 + 2j, -1 + 2j, 1j, 1, 0, -3 - 4j, complex(0.0, -0.0), complex(-0.0, 0.0)], dtype=C64)
    zeros = np.array([complex(s0, s1) for s0 in (0.0, -0.0) for s1 in (0.0, -0.0)] * 2, dtype=C64)
    out += binop_case("div_by_complex_zeros", "div", special, zeros)
    out += binop_case("div_by_real_zeros", "div", special, np.array([0.0, -0.0] * 4, dtype=F32))
    out += binop_case("div_by_float_zero", "div", special, 0.0)
    out += binop_case("div_by_float_minus_zero", "div", special, -0.0)
    out += binop_case("div_by_int_zero", "div", special, 0)
    out += binop_case("div_real_by_complex_zero", "div", np.array([2.0, 0.0, -1.0, -0.0], dtype=F32), zeros[:4])

    # A real operand is (x, +0): the sign of a zero imaginary part.
    signed = np.array([complex(1, -0.0), complex(2, 0.0)], dtype=C64)
    ones = np.array([1.0, 1.0], dtype=F32)
    out += binop_case("add_signed_zero", "add", signed, ones, exact=True)
    out += binop_case("sub_signed_zero", "sub", signed, ones, exact=True)
    out += binop_case("sub_real_signed_zero", "sub", ones, signed, exact=True)
    out += binop_case("add_real_signed_zero", "add", ones, signed, exact=True)
    out += binop_case("add_float_signed_zero", "add", signed, 1.0, exact=True)
    out += binop_case("sub_float_signed_zero", "sub", signed, 1.0, exact=True)
    out += unary_case("conj_signed_zero", "conj", signed, exact=True)

    # abs of infinities and NaN, and where |z|^2 would overflow.
    nan, inf = float("nan"), float("inf")
    edge = np.array([complex(inf, nan), complex(nan, -inf), complex(-inf, 1), complex(nan, 1),
                     complex(1, nan), complex(-0.0, -0.0), complex(3e38, 3e38), complex(0, -inf)], dtype=C64)
    out += unary_case("abs_special", "abs", edge, exact=True)

    # Example 2 (mruby-gpu-examples#4): the phase correlation of a frame and
    # the frame moved by (dy, dx) = (3, 5): r = ifft2(F conj(G) / |F conj(G)|).real
    # peaks at (-dy, -dx), wrapped around.
    img = rng.integers(0, 256, size=(16, 16)).astype(F32)
    moved = np.roll(img, (3, 5), axis=(0, 1))
    F = np.fft.fft2(img).astype(C64)
    G = np.fft.fft2(moved).astype(C64)
    cross = F * np.conj(G)
    r = np.fft.ifft2(cross / np.abs(cross)).real.astype(F32)
    peak = np.unravel_index(np.argmax(r), r.shape)
    out += ["case example2_16x16 example2", array_line("a", img), array_line("b", moved),
            array_line("want", r), "peak int %d" % (peak[0] * 16 + peak[1])]
    return out


if __name__ == "__main__":
    path = "test/fixtures/complex_numpy.txt"
    with open(path, "w") as f:
        f.write("\n".join(fixtures()) + "\n")
    print("wrote %s" % path)
