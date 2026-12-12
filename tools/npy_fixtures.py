#!/usr/bin/env python3
"""Write the .npy fixtures of test/narray_test.rb, and check what the gem writes.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
    tools/.venv/bin/python tools/npy_fixtures.py            # write test/fixtures/npy/
    tools/.venv/bin/python tools/npy_fixtures.py --check DIR # numpy.load the files in DIR

Without arguments it writes test/fixtures/npy/: files that the gem must load
(their values are spelled out again in test/narray_test.rb), and files that it
must reject, named bad_*.npy. Commit the result.

With --check it loads, with numpy.load, the files that tools/npy_write.rb wrote
into DIR with GPU::NArray#save_npy, and compares each with the array it should
hold: its dtype, its shape and every value.

    mruby tools/npy_write.rb DIR && tools/.venv/bin/python tools/npy_fixtures.py --check DIR

The arrays that both directions use are in arrays() below, and again in
tools/npy_write.rb and test/narray_test.rb: change them together.
"""
import os
import struct
import sys
import warnings

import numpy as np
from numpy.lib import format as npy_format

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "test", "fixtures", "npy")


def arrays():
    """name -> array, for the files that load."""
    # Complex arrays from their (re, im) pairs, so that the sign of a zero
    # is the one written here: -0.25j alone has a real part of -0.0.
    def pairs(p):
        return np.array(p, np.float32).view(np.complex64).reshape(np.shape(p)[:-1])

    k = np.arange(8, dtype=np.float32)
    return {
        "f32_1d": np.array([-1.0, -0.5, 0.0, 0.5, 1.0], np.float32),
        "f32_2d": (np.arange(12, dtype=np.float32) * 0.25).reshape(3, 4),
        "f32_4d": np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5),
        # Infinities, the largest float32, the smallest subnormal, and -0.0.
        "f32_special": np.array([np.inf, -np.inf, 3.4028234663852886e38, 1e-45, -0.0], np.float32),
        "u8_2d": np.array([[0, 1, 127], [128, 254, 255]], np.uint8),
        "u16_1d": np.array([0, 1, 255, 256, 65535], np.uint16),
        "i32_2d": np.array([[-2147483648, -1], [0, 2147483647]], np.int32),
        "c64_1d": pairs([[1, 2], [-3.5, 0], [0, -0.25]]),
        "c64_3d": pairs(np.stack([k, 0.25 - 0.5 * k], axis=-1).reshape(2, 2, 2, 2)),
        "empty_f32": np.zeros((0,), np.float32),
        "empty_u8": np.zeros((2, 0, 3), np.uint8),
        "empty_c64": np.zeros((0, 4), np.complex64),
    }


def write_raw(name, header, data, version=(1, 0)):
    """A file whose header is the text `header` as it is, not NumPy's."""
    text = header.encode("latin1")
    length = struct.pack("<H" if version == (1, 0) else "<I", len(text))
    with open(os.path.join(OUT, name + ".npy"), "wb") as f:
        f.write(b"\x93NUMPY" + bytes(version) + length + text + data)


def write_fixtures():
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):
        if name.endswith(".npy"):
            os.remove(os.path.join(OUT, name))

    def save(name, a, **kw):
        np.save(os.path.join(OUT, name + ".npy"), a, **kw)

    for name, a in arrays().items():
        save(name, a)

    # ---- load, but not written the way numpy.save writes today ----
    f32_2d = arrays()["f32_2d"]
    for version in ((2, 0), (3, 0)):
        with open(os.path.join(OUT, "f32_2d_v%d.npy" % version[0]), "wb") as f:
            npy_format.write_array(f, f32_2d, version=version)
    # Keys in another order, double quotes, no space after ":" or ",", no
    # trailing comma, no padding: still what numpy.load reads.
    write_raw("f32_2d_plain", '{"shape":(3,4),"fortran_order":False,"descr":"<f4"}\n',
              f32_2d.tobytes())
    # Python 2's long extents, and a header padded to 16 as NumPy 1.x did.
    write_raw("u16_1d_py2", "{'descr': '<u2', 'fortran_order': False, 'shape': (5L,), }".ljust(69) + "\n",
              arrays()["u16_1d"].tobytes())
    # One byte has no order: '<u1' is uint8 too.
    write_raw("u8_2d_lt", "{'descr': '<u1', 'fortran_order': False, 'shape': (2, 3), }\n",
              arrays()["u8_2d"].tobytes())

    # A dtype without a byte order is in the reader's own, to NumPy.
    f32_1d = arrays()["f32_1d"]
    handmade = {"f32_2d_plain": f32_2d, "u16_1d_py2": arrays()["u16_1d"], "u8_2d_lt": arrays()["u8_2d"]}
    for name, descr in (("f32_1d_eq", "=f4"), ("f32_1d_pipe", "|f4"), ("f32_1d_bare", "f4")):
        write_raw(name, "{'descr': '%s', 'fortran_order': False, 'shape': (5,), }\n" % descr,
                  f32_1d.astype("=f4").tobytes())
        handmade[name] = f32_1d
    # Fortran order with at most one extent above 1: the same bytes as C order.
    for name, shape in (("f32_fortran_1d", (5,)), ("f32_fortran_row", (1, 5)), ("f32_fortran_col", (5, 1, 1))):
        write_raw(name, "{'descr': '<f4', 'fortran_order': True, 'shape': %r, }\n" % (shape,),
                  f32_1d.tobytes())
        handmade[name] = f32_1d.reshape(shape)
    write_raw("empty_fortran", "{'descr': '<f4', 'fortran_order': True, 'shape': (3, 0, 2), }\n", b"")
    handmade["empty_fortran"] = np.zeros((3, 0, 2), np.float32)
    # A key given twice keeps its last value.
    write_raw("f32_1d_two_shapes",
              "{'shape': (4294967296,), 'descr': '<f4', 'fortran_order': False, 'shape': (5,)}\n",
              f32_1d.tobytes())
    handmade["f32_1d_two_shapes"] = f32_1d
    # The headers written by hand here are ones that numpy.load reads.
    for name, want in handmade.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # "created on Python 2", for (5L,)
            got = np.load(os.path.join(OUT, name + ".npy"))
        assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes(), name

    # ---- valid arrays that the gem cannot hold ----
    save("bad_fortran", np.asfortranarray(f32_2d))
    save("bad_big_endian", f32_2d.astype(">f4"))
    save("bad_big_endian_c64", arrays()["c64_1d"].astype(">c8"))
    save("bad_f64", np.arange(3, dtype=np.float64))
    save("bad_f16", np.arange(3, dtype=np.float16))
    save("bad_i64", np.arange(3, dtype=np.int64))
    save("bad_i8", np.arange(3, dtype=np.int8))
    save("bad_i16", np.arange(3, dtype=np.int16))
    save("bad_u32", np.arange(3, dtype=np.uint32))
    save("bad_bool", np.array([True, False]))
    save("bad_c128", np.array([1 + 2j], np.complex128))
    save("bad_str", np.array(["a", "bc"]))
    save("bad_structured", np.zeros(2, dtype=[("a", "<f4"), ("b", "<i4")]))
    save("bad_object", np.array([None, 1], dtype=object), allow_pickle=True)
    save("bad_0d", np.float32(3))
    save("bad_5d", np.zeros((1, 1, 1, 1, 2), np.float32))
    save("bad_c64_4d", np.zeros((1, 1, 1, 2), np.complex64))
    # 65536 * 65536 float32: the header alone, since the gem must stop there.
    write_raw("bad_too_many", "{'descr': '<f4', 'fortran_order': False, 'shape': (65536, 65536), }\n", b"")
    write_raw("bad_extent", "{'descr': '<u1', 'fortran_order': False, 'shape': (4294967296,), }\n", b"")
    write_raw("bad_version", "{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }\n",
              b"\0\0\0\0", version=(4, 0))

    # ---- not .npy files, or damaged ones ----
    with open(os.path.join(OUT, "f32_2d.npy"), "rb") as f:
        good = f.read()
    for name, data in (
        ("bad_magic", b"not a .npy file\n"),
        ("bad_empty", b""),
        ("bad_cut_prefix", good[:9]),
        ("bad_cut_header", good[:40]),
        ("bad_cut_data", good[:-5]),
    ):
        with open(os.path.join(OUT, name + ".npy"), "wb") as f:
            f.write(data)
    data = f32_2d.tobytes()
    write_raw("bad_no_shape", "{'descr': '<f4', 'fortran_order': False, }\n", data)
    write_raw("bad_extra_key", "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), 'x': 1, }\n", data)
    write_raw("bad_not_dict", "('<f4', False, (3, 4))\n", data)
    write_raw("bad_shape", "{'descr': '<f4', 'fortran_order': False, 'shape': (3, -4), }\n", data)

    # A NUL byte inside a key or a dtype: NumPy rejects both.
    write_raw("bad_nul_key", "{'descr\0zz': '<f4', 'fortran_order': False, 'shape': (3,)}\n", data[:12])
    write_raw("bad_nul_descr", "{'descr': '<f4\0zz', 'fortran_order': False, 'shape': (3,)}\n", data[:12])
    for name in ("bad_nul_key", "bad_nul_descr", "bad_no_shape", "bad_extra_key", "bad_not_dict"):
        try:
            np.load(os.path.join(OUT, name + ".npy"))
        except Exception:  # noqa: BLE001
            continue
        raise AssertionError("numpy.load reads " + name)

    names = sorted(n for n in os.listdir(OUT) if n.endswith(".npy"))
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in names)
    print("wrote %d files, %d bytes, with NumPy %s, into %s" % (len(names), total, np.__version__,
                                                               os.path.normpath(OUT)))


def check(directory):
    """numpy.load what tools/npy_write.rb wrote, and compare."""
    expected = dict(arrays())
    del expected["empty_c64"]   # not written by tools/npy_write.rb: see there
    # Results of GPU work, not only arrays that came from the host.
    expected["gpu_sum"] = np.array([[11, 22], [33, 44]], np.float32)
    expected["gpu_cast"] = np.array([0, 1, 255, 0, 44], np.uint8)
    expected["gpu_rfft"] = np.fft.fft(np.arange(8, dtype=np.float32)).astype(np.complex64)
    expected["gpu_slice"] = np.arange(120, dtype=np.int32).reshape(2, 3, 4, 5)[1, :2, 1:3, :]
    failed = 0
    for name, want in sorted(expected.items()):
        path = os.path.join(directory, name + ".npy")
        try:
            got = np.load(path)
        except Exception as e:  # noqa: BLE001 -- every failure is reported the same way
            print("FAIL %s: numpy.load raised %s: %s" % (name, type(e).__name__, e))
            failed += 1
            continue
        if got.dtype != want.dtype or got.dtype.byteorder not in "=|<":
            print("FAIL %s: dtype %s, expected %s" % (name, got.dtype.str, want.dtype.str))
        elif got.shape != want.shape:
            print("FAIL %s: shape %s, expected %s" % (name, got.shape, want.shape))
        elif name == "gpu_rfft" and not np.allclose(got, want, rtol=0, atol=1e-4):
            print("FAIL %s: %s, expected %s" % (name, got, want))
        elif name != "gpu_rfft" and got.tobytes() != want.tobytes():
            print("FAIL %s: %s, expected %s" % (name, got, want))
        else:
            # The same bytes as numpy.save, header included, where the
            # values are exact.
            same = ""
            if name != "gpu_rfft":
                ref = os.path.join(directory, "_numpy.npy")
                np.save(ref, want)
                with open(ref, "rb") as a, open(path, "rb") as b:
                    if a.read() != b.read():
                        print("FAIL %s: loads, but is not byte for byte what numpy.save writes" % name)
                        failed += 1
                        continue
                os.remove(ref)
                same = ", the same bytes as numpy.save"
            print("PASS %s: %s %s%s" % (name, got.dtype.name, got.shape, same))
            continue
        failed += 1
    print()
    print("NumPy %s: %d files, %d failed" % (np.__version__, len(expected), failed))
    print("SOME FILES FAILED" if failed else "ALL FILES LOADED")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2]))
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    write_fixtures()
