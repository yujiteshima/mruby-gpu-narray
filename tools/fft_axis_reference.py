#!/usr/bin/env python3
"""Reference values from NumPy for axis FFT, fftshift, rfftfreq, and window
function tests in test/narray_test.rb.

    tools/.venv/bin/python tools/fft_axis_reference.py
"""
import numpy as np


def fmt_shape(arr):
    return "x".join(str(d) for d in arr.shape)


def fmt_vals(arr):
    flat = np.asarray(arr).reshape(-1)
    if np.iscomplexobj(flat):
        flat = np.stack([flat.real, flat.imag], axis=-1).reshape(-1)
    return " ".join(repr(float(v)) for v in flat)


def fixtures():
    rng = np.random.default_rng(20261219)
    out = ["# Written by tools/fft_axis_reference.py with NumPy %s. Do not edit." % np.__version__]

    # Axis FFT / rfft / ifft / irfft on real arrays (1D, 2D, 3D, incl. non-pow2 other dims)
    real_cases = [
        ("r1_8_a0", (8,), 0),
        ("r1_1_a0", (1,), 0),
        ("r2_4x8_a0", (4, 8), 0),
        ("r2_4x8_a1", (4, 8), 1),
        ("r2_3x8_a1", (3, 8), 1),
        ("r2_8x5_a0", (8, 5), 0),
        ("r3_2x4x8_a0", (2, 4, 8), 0),
        ("r3_2x4x8_a1", (2, 4, 8), 1),
        ("r3_2x4x8_a2", (2, 4, 8), 2),
        ("r3_3x4x5_a1", (3, 4, 5), 1),
    ]
    for name, shape, axis in real_cases:
        x = rng.uniform(-10.0, 10.0, size=shape).astype(np.float32)
        xd = x.astype(np.float64)
        out.append("case fft_real_%s %d" % (name, axis))
        out.append("in f32 %s %s" % (fmt_shape(x), fmt_vals(x)))
        out.append("fft c64 %s %s" % (fmt_shape(x), fmt_vals(np.fft.fft(xd, axis=axis))))
        out.append("ifft c64 %s %s" % (fmt_shape(x), fmt_vals(np.fft.ifft(xd, axis=axis))))

    # Axis FFT / ifft on complex arrays
    complex_cases = [
        ("c1_8_a0", (8,), 0),
        ("c2_4x8_a0", (4, 8), 0),
        ("c2_4x8_a1", (4, 8), 1),
        ("c2_3x8_a1", (3, 8), 1),
        ("c2_8x3_a0", (8, 3), 0),
        ("c3_3x4x5_a1", (3, 4, 5), 1),
        ("c3_2x4x8_a0", (2, 4, 8), 0),
        ("c3_2x4x8_a2", (2, 4, 8), 2),
    ]
    for name, shape, axis in complex_cases:
        re = rng.standard_normal(shape).astype(np.float32)
        im = rng.standard_normal(shape).astype(np.float32)
        z = re.astype(np.float64) + 1j * im.astype(np.float64)
        out.append("case fft_complex_%s %d" % (name, axis))
        out.append("in c64 %s %s" % (fmt_shape(z), fmt_vals(z)))
        out.append("fft c64 %s %s" % (fmt_shape(z), fmt_vals(np.fft.fft(z, axis=axis))))
        out.append("ifft c64 %s %s" % (fmt_shape(z), fmt_vals(np.fft.ifft(z, axis=axis))))

    # fftshift / ifftshift on 1D/2D/3D/4D real and 2D/3D complex arrays
    shift_cases = [
        ("s1_8_all", (8,), None),
        ("s1_7_all", (7,), None),
        ("s1_1_all", (1,), None),
        ("s2_4x6_all", (4, 6), None),
        ("s2_5x3_all", (5, 3), None),
        ("s2_4x5_a0", (4, 5), 0),
        ("s2_4x5_a1", (4, 5), 1),
        ("s2_4x5_am1", (4, 5), -1),
        ("s2_4x5_a10", (4, 5), [1, 0]),
        ("s2_5x3_a00", (5, 3), [0, 0]),
        ("s2_4x5_empty", (4, 5), []),
        ("s3_3x4x5_all", (3, 4, 5), None),
        ("s3_3x4x5_a1", (3, 4, 5), 1),
        ("s3_3x4x5_a02", (3, 4, 5), [0, 2]),
        ("s3_3x4x5_am1m3", (3, 4, 5), [-1, -3]),
        ("s4_2x3x4x5_all", (2, 3, 4, 5), None),
        ("s4_2x3x4x5_a13", (2, 3, 4, 5), [1, 3]),
    ]
    for name, shape, axes in shift_cases:
        n = int(np.prod(shape))
        x = np.arange(n, dtype=np.float32).reshape(shape)
        ax_txt = "all" if axes is None else (
            str(axes) if isinstance(axes, int) else (
                "empty" if len(axes) == 0 else ",".join(str(a) for a in axes)
            )
        )
        out.append("case shift_real_%s %s" % (name, ax_txt))
        out.append("in f32 %s %s" % (fmt_shape(x), fmt_vals(x)))
        out.append("fftshift f32 %s %s" % (fmt_shape(x), fmt_vals(np.fft.fftshift(x, axes=axes))))
        out.append("ifftshift f32 %s %s" % (fmt_shape(x), fmt_vals(np.fft.ifftshift(x, axes=axes))))

    cshift_cases = [
        ("c2_3x4_all", (3, 4), None),
        ("c2_3x4_a0", (3, 4), 0),
        ("c3_2x3x5_all", (2, 3, 5), None),
        ("c3_2x3x5_a02", (2, 3, 5), [0, 2]),
    ]
    for name, shape, axes in cshift_cases:
        n = int(np.prod(shape))
        z = (np.arange(n, dtype=np.float32) + 1j * (np.arange(n, dtype=np.float32) + 0.5)).reshape(shape)
        ax_txt = "all" if axes is None else (
            str(axes) if isinstance(axes, int) else ",".join(str(a) for a in axes)
        )
        out.append("case shift_complex_%s %s" % (name, ax_txt))
        out.append("in c64 %s %s" % (fmt_shape(z), fmt_vals(z)))
        out.append("fftshift c64 %s %s" % (fmt_shape(z), fmt_vals(np.fft.fftshift(z, axes=axes))))
        out.append("ifftshift c64 %s %s" % (fmt_shape(z), fmt_vals(np.fft.ifftshift(z, axes=axes))))

    # rfftfreq
    for n, d in [(8, 1.0), (7, 1.0), (16, 0.5), (5, 0.1), (1, 1.0), (2, 1.0), (10, 0.25)]:
        f = np.fft.rfftfreq(n, d)
        out.append("case rfftfreq_%d_%s %d %s" % (n, repr(d), n, repr(d)))
        out.append("want f32 %s %s" % (fmt_shape(f), fmt_vals(f)))

    # Windows
    for wname, fn in [("hanning", np.hanning), ("hamming", np.hamming), ("blackman", np.blackman)]:
        for m in [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 64]:
            w = fn(m)
            out.append("case window_%s_%d %s %d" % (wname, m, wname, m))
            out.append("want f32 %s %s" % (fmt_shape(w), fmt_vals(w)))

    return out


if __name__ == "__main__":
    path = "test/fixtures/fft_axis_numpy.txt"
    lines = fixtures()
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s (%d lines)" % (path, len(lines)))
