#!/usr/bin/env python3
"""Reference values from NumPy for the reduction tests of mruby-gpu-narray.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
    tools/.venv/bin/python tools/reduce_reference.py   # writes test/fixtures/reduce_numpy.txt

Each case is one of sum, mean, max, min, argmax and argmin, along an axis or
over every element, done by NumPy on a float32, uint8, uint16 or int32 array:
what NumPy gives, as the gem gives it, or the error NumPy raises.

The gem has no 64-bit dtypes, so where NumPy's result has one the case is
written as the gem's (src/core/gpu_narray_core.h, "Reductions"): an integer
sum (NumPy: int64 or uint64) is written as its low 32 bits, an Int32; a mean
of integers (NumPy: float64) is written as NumPy's value, which the float32
result is compared with; argmax and argmin (NumPy: int64) are Int32.

The file is plain text, read by test/narray_test.rb:

    array <name> <type> <shape> <values>
                                an input: type f32, u8, u16 or i32, shape as
                                3x4 (0 for an empty extent); or, instead of
                                the values, fill <value> for one value in
                                every element
    case <array> <op> <axis>    op: sum mean max min argmax argmin; axis: an
                                Integer, or all (no axis)
    out <class> <shape> <values>
                                the result: the gem's class (SFloat, UInt8,
                                UInt16, Int32) and shape; or, where NumPy
                                gives a scalar, Float or Integer and shape
                                scalar (an integer sum exact, as the gem's)
    scale <values>              sum and mean of float32, and every mean: a
                                result may differ from out by TOL * scale
                                (test/narray_test.rb), where scale is the sum
                                of the magnitudes of the elements reduced
                                (for a mean, over their count)
    error <class>               what NumPy raised, as the gem's class:
                                GPU::ShapeError for its ValueError of an empty
                                reduction, IndexError for its AxisError

Without a scale, a result must be out exactly: NaN for nan, and with the
sign of each zero and infinity.

The fixture was written with NumPy 2.0.2 on an arm64 Mac. There, max of
-0.0 and +0.0 is +0.0 and min is -0.0 in either order, which the gem gives
on every device (NumPy on x86 may differ).
"""
import warnings

import numpy as np

warnings.simplefilter("ignore")   # the means of nothing are on purpose
F32 = np.float32
KINDS = {np.dtype(F32): "f32", np.dtype(np.uint8): "u8", np.dtype(np.uint16): "u16",
         np.dtype(np.int32): "i32"}
CLASSES = {"f32": "SFloat", "u8": "UInt8", "u16": "UInt16", "i32": "Int32"}
OPS = ["sum", "mean", "max", "min", "argmax", "argmin"]

lines = []
arrays = {}


def num(v):
    return repr(float(v))   # nan, inf, -inf, -0.0 as Python writes them


def num32(v):
    return str(F32(v))   # the shortest text that reads back as the float32


def shape_text(shape):
    return "x".join(str(d) for d in shape) if shape else "scalar"


def values(flat, kind):
    if kind == "f32":
        return " ".join(num32(v) for v in flat)
    return " ".join(str(int(v)) for v in flat)


def array(name, a):
    """Write the input `a` once, as `name`."""
    a = np.asarray(a)
    assert name not in arrays
    arrays[name] = a
    kind = KINDS[a.dtype]
    flat = a.reshape(-1)
    if flat.size > 1000 and (flat == flat[0]).all():
        text = "fill " + values(flat[:1], kind)
    else:
        text = values(flat, kind)
    lines.append(("array %s %s %s %s" % (name, kind, shape_text(a.shape), text)).rstrip())
    return name


def gem_class(op, kind):
    if op == "mean":
        return "SFloat"
    if op in ("argmax", "argmin"):
        return "Int32"
    if op == "sum":
        return "SFloat" if kind == "f32" else "Int32"
    return CLASSES[kind]


def case(name, op, axis=None):
    a = arrays[name]
    kind = KINDS[a.dtype]
    lines.append("case %s %s %s" % (name, op, "all" if axis is None else axis))
    try:
        r = getattr(a, op)() if axis is None else getattr(a, op)(axis=axis)
    except np.exceptions.AxisError:
        lines.append("error IndexError")
        return
    except ValueError:
        lines.append("error GPU::ShapeError")
        return
    r = np.asarray(r)
    flat = r.reshape(-1)
    if r.ndim == 0:
        # A number: Float or Integer, an integer sum exact.
        cls = "Float" if r.dtype.kind == "f" else "Integer"
        if cls == "Integer":
            out_text = str(int(flat[0]))
        else:
            out_text = num32(flat[0]) if r.dtype == F32 else num(flat[0])
    else:
        cls = gem_class(op, kind)
        if op == "sum" and kind != "f32":
            flat = flat.astype(np.int64).astype(np.uint64).astype(np.uint32).astype(np.int32)  # the low 32 bits
        if op == "mean" and kind != "f32":
            out_text = " ".join(num(v) for v in flat)   # float64: compared within scale
        else:
            out_text = values(flat, {"SFloat": "f32", "Int32": "i32", "UInt8": "u8", "UInt16": "u16"}[cls])
    lines.append(("out %s %s %s" % (cls, shape_text(r.shape), out_text)).rstrip())
    if op == "mean" or (op == "sum" and kind == "f32"):
        mag = np.abs(a.astype(np.float64))
        if axis is None:
            s = np.asarray(mag.sum())
            count = a.size
        else:
            s = mag.sum(axis=axis)
            count = a.shape[axis]
        if op == "mean" and count:
            s = s / count
        lines.append(("scale %s" % " ".join("%.7g" % v for v in np.asarray(s).reshape(-1))).rstrip())


def every_op(name, axes):
    for op in OPS:
        for axis in axes:
            case(name, op, axis)


rng = np.random.default_rng(20261213)

# Random arrays: every reduction along every axis, negative ones too, and
# over every element. The axes have odd lengths, and the 3-D array reduces
# along its middle one, which no other form of the shader does.
every_op(array("f32_5x13x6", rng.standard_normal((5, 13, 6)).astype(F32)), [None, 0, 1, 2, -1, -3])
every_op(array("f32_3x4x5x6", (rng.standard_normal((3, 4, 5, 6)) * 100).astype(F32)), [None, 1, -2, 3])
every_op(array("f32_70", rng.standard_normal(70).astype(F32)), [None, 0, -1])
every_op(array("u8_5x70", rng.integers(0, 256, (5, 70), dtype=np.uint8)), [None, 0, 1])
every_op(array("u16_4x9x3", rng.integers(0, 65536, (4, 9, 3), dtype=np.uint16)), [None, 0, 1, 2])
every_op(array("i32_6x5", rng.integers(-1000, 1000, (6, 5), dtype=np.int32)), [None, 0, 1])
every_op(array("i32_3x4", rng.integers(-2**31, 2**31, (3, 4), dtype=np.int64).astype(np.int32)), [None, 0, 1])
# Long axes, reduced in more than one pass: chunks of the axis, then the
# partials. Its first dimension, the middle one (an inner extent of 3 and of
# 4) and the last.
every_op(array("f32_3x300", rng.standard_normal((3, 300)).astype(F32)), [None, 0, 1])
every_op(array("f32_200x3", rng.standard_normal((200, 3)).astype(F32)), [0])
every_op(array("f32_2x200x3", rng.standard_normal((2, 200, 3)).astype(F32)), [1])
every_op(array("u8_2x300x4", rng.integers(0, 256, (2, 300, 4), dtype=np.uint8)), [1])
every_op(array("i32_2x300", rng.integers(-2**31, 2**31, (2, 300), dtype=np.int64).astype(np.int32)), [None, 1])
every_op(array("u16_2x300", rng.integers(0, 65536, (2, 300), dtype=np.uint16)), [1])

# Ties: the first of equal values, in one chunk and in chunks apart.
ties = np.array([[1, 3, 3, 2], [3, 3, 1, 1], [2, 2, 2, 2]], F32)
array("ties", ties)
array("ties_i32", ties.astype(np.int32))
array("ties_u8", ties.astype(np.uint8))
for name in ["ties", "ties_i32", "ties_u8"]:
    for op in ["argmax", "argmin", "max", "min"]:
        for axis in [None, 0, 1]:
            case(name, op, axis)
far = np.zeros((2, 300), F32)
far[0, 10] = far[0, 250] = 5.0
far[1, 290] = far[1, 70] = -5.0
array("ties_apart", far)
array("ties_apart_t", np.ascontiguousarray(far.T))
for op in ["argmax", "argmin"]:
    case("ties_apart", op, None)
    case("ties_apart", op, 1)
    case("ties_apart_t", op, 0)

# NaN: max and min give NaN, argmax and argmin the first NaN.
nan, inf = np.nan, np.inf
array("nan", np.array([[1, nan, 5, nan], [nan, 2, 3, 4], [1, 2, 3, 4]], F32))
for op in OPS:
    for axis in [None, 0, 1]:
        case("nan", op, axis)
late = np.ones((2, 300), F32)
late[0, 200] = late[0, 280] = nan
late[1, 299] = nan
array("nan_late", late)
for op in ["max", "min", "argmax", "argmin"]:
    for axis in [None, 1]:
        case("nan_late", op, axis)

# Signed zeros and infinities.
array("signed_zero", np.array([[-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0]], F32))
for op in ["max", "min", "argmax", "argmin", "sum"]:
    for axis in [None, 0, 1]:
        case("signed_zero", op, axis)
array("inf", np.array([[-inf, 1, inf], [inf, -inf, -inf], [-inf, -inf, -inf]], F32))
for op in ["max", "min", "argmax", "argmin", "sum"]:
    for axis in [None, 0, 1]:
        case("inf", op, axis)

# Empty arrays.
for shape in [(3, 0), (0, 3), (0, 0)]:
    name = array("empty_%dx%d" % shape, np.zeros(shape, F32))
    for op in OPS:
        for axis in [None, 0, 1]:
            case(name, op, axis)
array("empty_u8", np.zeros(0, np.uint8))
array("empty_i32_0x2", np.zeros((0, 2), np.int32))
for op in OPS:
    case("empty_u8", op, None)
    case("empty_u8", op, 0)
    case("empty_i32_0x2", op, 0)

# Integers past 32 bits: an Int32 sum along an axis wraps, a sum of every
# element and a mean are exact.
array("i32_big", np.array([[2**31 - 1, -2**31, 2**31 - 1], [1, -1, 2**31 - 1], [5, -7, 2**31 - 1]], np.int32))
array("i32_negative", np.array([[-2**31, -3], [-2**31, -4]], np.int32))
array("u16_full", np.full((70000, 2), 65535, np.uint16))
for op in OPS:
    for axis in [None, 0, 1]:
        case("i32_big", op, axis)
for op in ["sum", "mean"]:
    for axis in [None, 0, 1]:
        case("i32_negative", op, axis)
    for axis in [None, 0]:
        case("u16_full", op, axis)

# Axes out of bounds.
array("axis_out", np.zeros((2, 3), F32))
array("axis_out_1d", np.zeros(3, F32))
for axis in [2, -3]:
    for op in ["sum", "argmax"]:
        case("axis_out", op, axis)
case("axis_out_1d", "max", 1)
case("axis_out_1d", "mean", -2)

with open("test/fixtures/reduce_numpy.txt", "w") as out:
    out.write("# Written by tools/reduce_reference.py with NumPy %s. Do not edit.\n" % np.__version__)
    out.write("\n".join(lines) + "\n")
print("%d lines" % len(lines))
