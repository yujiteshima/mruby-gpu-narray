#!/usr/bin/env python3
"""Reference values from NumPy for the FFT tests of mruby-gpu-narray.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
    tools/.venv/bin/python tools/fft_reference.py            # writes test/fixtures/fft_numpy.txt
    tools/.venv/bin/python tools/fft_reference.py 256 FILE   # one 256 x 256 case, for tools/fft_tolerance.rb

The inputs are float32 values, because that is what a GPU::SFloat holds. The
transforms are computed in double precision on exactly those values, so the
reference is what an exact transform of the same input would give.

The file is plain text, read by test/narray_test.rb:

    case <name> <rows> <cols>     a case; rows is 1 for a one-dimensional one
    <key> <float> <float> ...     one row of the array <key> of the case; the
                                  rows follow each other, and a complex row
                                  is interleaved (re, im)

The fixture was written with NumPy 2.0.2. Another version may print other
last digits; the values agree far inside the tolerance of the tests.
"""
import sys

import numpy as np


def line(key, values):
    """One line per row, so that no line is longer than mruby's largest Array."""
    rows = np.atleast_2d(np.asarray(values))
    if np.iscomplexobj(rows):
        rows = np.stack([rows.real, rows.imag], axis=-1).reshape(rows.shape[0], -1)
    return "\n".join(key + " " + " ".join(repr(float(v)) for v in row) for row in rows)


def real_input(rng, rows, cols):
    """Camera-like values: whole numbers from 0 to 255, as float32."""
    return rng.integers(0, 256, size=(rows, cols)).astype(np.float32)


def complex_input(rng, rows, cols):
    re = rng.standard_normal((rows, cols)).astype(np.float32)
    im = rng.standard_normal((rows, cols)).astype(np.float32)
    return re.astype(np.float64) + 1j * im.astype(np.float64)


def low_pass(rows, cols, cutoff):
    """The mask of Example 1: 1.0 where the frequency is below the cutoff."""
    fy = np.fft.fftfreq(rows).reshape(rows, 1)
    fx = np.fft.fftfreq(cols).reshape(1, cols)
    return (np.sqrt(fy * fy + fx * fx) < cutoff).astype(np.float32)


def fixtures():
    rng = np.random.default_rng(20261212)
    out = ["# Written by tools/fft_reference.py with NumPy %s. Do not edit." % np.__version__]

    for rows, cols in [(8, 8), (16, 16), (4, 16), (16, 2), (1, 8)]:
        x = real_input(rng, rows, cols)
        out.append("case fft2_real_%dx%d %d %d" % (rows, cols, rows, cols))
        out.append(line("in", x))
        out.append(line("fft2", np.fft.fft2(x.astype(np.float64))))
        out.append(line("ifft2", np.fft.ifft2(x.astype(np.float64))))

    for rows, cols in [(8, 8), (4, 16)]:
        z = complex_input(rng, rows, cols)
        out.append("case fft2_complex_%dx%d %d %d" % (rows, cols, rows, cols))
        out.append(line("in", z))
        out.append(line("fft2", np.fft.fft2(z)))
        out.append(line("ifft2", np.fft.ifft2(z)))

    # Example 1: ifft2(fft2(img) * mask).real
    rows, cols = 16, 16
    img = real_input(rng, rows, cols)
    mask = low_pass(rows, cols, 0.2)
    out.append("case example1_%dx%d %d %d" % (rows, cols, rows, cols))
    out.append(line("in", img))
    out.append(line("mask", mask))
    out.append(line("out", np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * mask).real))

    x = real_input(rng, 1, 16)[0]
    out.append("case fft_real_16 1 16")
    out.append(line("in", x))
    out.append(line("fft", np.fft.fft(x.astype(np.float64))))

    for n, d in [(8, 1.0), (7, 1.0), (16, 0.5), (5, 0.1), (1, 1.0), (2, 1.0)]:
        out.append("case fftfreq_%d_%s 1 %d" % (n, repr(d), n))
        out.append(line("d", [d]))
        out.append(line("freq", np.fft.fftfreq(n, d)))
    return out


def one_case(size):
    rng = np.random.default_rng(size)
    img = real_input(rng, size, size)
    mask = low_pass(size, size, 0.1)
    spec = np.fft.fft2(img.astype(np.float64))
    return [
        "case tolerance_%dx%d %d %d" % (size, size, size, size),
        line("in", img),
        line("mask", mask),
        line("fft2", spec),
        line("out", np.fft.ifft2(spec * mask).real),
    ]


if __name__ == "__main__":
    if len(sys.argv) == 3:
        lines, path = one_case(int(sys.argv[1])), sys.argv[2]
    else:
        lines, path = fixtures(), "test/fixtures/fft_numpy.txt"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s" % path)
