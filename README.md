# mruby-gpu-narray

[![CI](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml/badge.svg)](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml)

> **Numo-like N-dimensional array for mruby, computed on the GPU via Vulkan Compute.**
> The code you prototype with is the code you deploy to the edge — no Python→C++ rewrite.

🚧 **Work in progress** — version `0.3.0` (pending tag `v0.3.0`, see
[CHANGELOG.md](CHANGELOG.md)): float32, three integer dtypes, complex float32,
and one- to four-dimensional arrays (1D–3D for `GPU::SComplex`). Built on
[mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime), extracted
from the Vulkan compute core of [mruby-gpu](https://github.com/yujiteshima/mruby-gpu).

```ruby
a = GPU::SFloat.new(1024).seq   # like Numo::SFloat.new(1024).seq
b = a * 2 + 1                    # runs on the GPU (no host copy)
b.to_a                           # only now is data copied back to the host
b.sum                            # GPU reduction -> Float

frame = GPU::UInt8.new(480, 640)                      # a camera frame, [height, width]
img   = GPU::SFloat.cast(frame[112...368, 192...448]) # crop + cast: two dispatches, shape [256, 256]
f     = GPU::SFloat.new(256).seq
grid  = f.reshape(1, 256) + f.reshape(256, 1)         # broadcast to [256, 256]

spec = img.fft2                                       # SFloat [256, 256] -> SComplex [256, 256]
out  = (spec * mask).ifft2.real                       # NumPy: ifft2(fft2(img) * mask).real
peak = GPU.unravel_index(out.argmax, out.shape)       # NumPy: np.unravel_index(np.argmax(out), out.shape)
rows = frame.mean(axis: 1)                            # each row's mean -> SFloat [480]
f    = GPU.fftfreq(256)                               # NumPy: np.fft.fftfreq(256)
fy   = f.reshape(256, 1)
```

## Motivation

Python has CuPy: change `import numpy` to `import cupy` and your array code runs on the
GPU. Ruby's small sibling, mruby, has nothing like it — and CuPy itself is CUDA-only, so
it never reaches the GPUs on boards like the Raspberry Pi.

Two things make this a real gap, not a quick port:

- **mruby is not "small CRuby."** Its C API, build system, and GC differ completely, so
  CRuby's arrays (Numo, and its CUDA cousin Cumo) don't run on mruby at all.
- **Vulkan has no cuBLAS/cuFFT-class library to lean on.** CuPy is easy because it wraps
  NVIDIA's mature libraries; on Vulkan you build the pieces yourself.

So `mruby-gpu-narray` builds the missing foundation natively: a Numo-like array whose
data lives in GPU memory from the first line, on Vulkan Compute — the *same* mruby code
runs from a workstation down to a Raspberry Pi 5. Moving a prototype to the edge no
longer means a Python→C++ rewrite.

## Status — what works today

This is the **L1 (array foundation)** layer, plus the first DSP piece built on it.
Arrays have one to four dimensions and one of four dtypes; see
[Dtypes and shapes](#dtypes-and-shapes) for the rules, and
[docs/numpy-mapping.md](docs/numpy-mapping.md) for the NumPy and CuPy equivalents.

| Area | API |
|---|---|
| Dtypes | `GPU::SFloat` (float32), `GPU::UInt8`, `GPU::UInt16`, `GPU::Int32` |
| Construct | `.new(480, 640)`, `.zeros(…)`, `.ones(…)`, `.cast(nested_array)`, `GPU::UInt8[[1, 2], [3, 4]]`, `.frombuffer(bytes, count: -1, offset: 0)`, `GPU::SFloat.rand(*shape, seed:)`, `GPU::SFloat.rand_norm(*shape, seed:)` |
| Convert | `GPU::SFloat.cast(narray)`, `#cast_to(GPU::SFloat)` |
| Initialize | `#seq(start=0, step=1)`, `#fill(v)` |
| Element-wise (array ⊗ array) | `+  -  *  /`, broadcast by NumPy's rules |
| Scalar (array ⊗ number) | `+  -  *  /`, unary `-@` |
| Shape | `#reshape(2, 3)`, `#[]` and `#[]=` with a Range, an Integer or `true` per dimension (1D–4D real; 1D–3D complex) |
| Reduction | `#sum`, `#mean`, `#max`, `#min`, `#prod`, `#ptp`, `#var`, `#std`, `#median`, `#argmax`, `#argmin`, over every element or along `axis:` (single or multi-axis `axis: [0, 1]`, with `keepdims:` and `ddof:`); `GPU.unravel_index` |
| Parallel primitives | `#cumsum(axis:)`, `#cumprod(axis:)`, `#sort(axis:)`, `#argsort(axis:)`, `#median(axis:, keepdims:)`, `#histogram(bins:, range:)` / `GPU.histogram` |
| Linear algebra | `#matmul(other)` / `GPU.matmul(a, b)` — shared-memory tiled float32 2-D `[M, K] × [K, N]` and batched 3-D `[B, M, K] × [B, K, N]` (with batch broadcasting) |
| Spectral | `#fft(axis:)`, `#ifft(axis:)`, `#rfft(axis:)`, `#irfft(axis:, n:)`, `#fft2`, `#ifft2` → `GPU::SComplex` / `GPU::SFloat`; `SComplex#real`; `#fftshift(axes:)`, `#ifftshift(axes:)`; `GPU.fftfreq(n, d)`, `GPU.rfftfreq(n, d)`; `GPU.hanning(m)` / `hann(m)`, `hamming(m)`, `blackman(m)`; `#magnitude(k)`, `#power_spectrum(k)` |
| Complex | `GPU::SComplex` (complex float32): `+ - * /` with complex arrays, real arrays and numbers; `#conj`, `#real`, `#imag`, `#abs`, `#angle` |
| Host transfer | `#to_a` (nested), `#head(k)`, `a[i, j]`, `a[i..j, true] = v` |
| Files | `#save_npy(path)`, `GPU::NArray.load_npy(path)`: NumPy's `.npy` format, every dtype |
| Metadata | `#size` / `#length`, `#shape`, `#ndim` |
| Device | `GPU.info` (device, API version, backend, `:max_workgroups`) and `GPU.device_name`, from [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime); `GPU.init` (optional) |

Data lives in a `VkBuffer` the whole time; the only host copies happen in `#to_a`,
`#head`, `#inspect`, an element read `a[i, j]`, slice assignment `#[]=`,
`.frombuffer`, and `#save_npy` / `load_npy`, which
copy between the buffer and a file. Arithmetic, cast, reshape, slicing,
reduction and the FFT are Vulkan compute dispatches.

```ruby
sig  = GPU::SFloat.cast(samples)   # samples.size must be a power of two
bins = sig.power_spectrum          # rfft + |X|^2 on the GPU -> n/2 bins
bins.to_a                          # only now does anything reach the host
```

### Supported devices

Device feature probes and raw `vulkaninfo` outputs are recorded in
[docs/devices/README.md](docs/devices/README.md):

| Device | Driver | Vulkan | Runtime notes |
|---|---|---|---|
| **Raspberry Pi 5** (V3D 7.1.10.2) | V3DV Mesa 25.2.8 (`Ubuntu 24.04.4 LTS`, aarch64) | 1.3.318 | Recorded 2026-12-12. Subgroups lack `arithmetic`/`clustered` (no `subgroupAdd`); `VK_EXT_memory_budget` reports the whole 987 MiB heap. Element-wise and FFT timings below. |
| **Apple M6** | MoltenVK 1.4.2 (`macOS 27.2.1`, arm64) | 1.4.357 (runtime reports `1.1.357`) | Recorded 2026-12-12. Reports a memory budget smaller than its heap (24.96 GiB). Element-wise, FFT, reduction, and `.npy` timings in this README. |
| **lavapipe (x86_64)** | llvmpipe Mesa 25.2.8, LLVM 20.1.2 (256-bit) | 1.4.318 | Recorded 2026-12-12 on CI's `ubuntu-24.04` runner. CI runs the mruby suite (3.4.0 and 4.0.0), twin tests, and `spin test` (with and without `GPU_CORE_GC_STRESS=1`). |
| **lavapipe (aarch64)** | llvmpipe Mesa 25.2.8, LLVM 20.1.2 (128-bit) | 1.4.318 | Recorded 2026-12-12 on CI's `ubuntu-24.04-arm` runner. Same CI coverage as x86_64. |
| **Jetson AGX Orin** | — | — | **Not recorded yet** (Vulkan features and `glslangValidator` not checked yet). |
| **GeForce GTX 1080 Ti** | — | — | **Not recorded yet** (Vulkan features and `glslangValidator` not checked yet). |

Every recorded device reports `storage_8bit`, `timestamp_query`, `subgroups`,
and `memory_budget` as usable; see [docs/devices/README.md](docs/devices/README.md)
for the details and what happens when a feature is missing. The same source runs
on Linux and macOS; on macOS, `build_config.rb` points at Homebrew's Vulkan
include/lib paths.

Scalar arithmetic works with the scalar on either side (`a * 2` or `2.0 * a`,
`1 + a`, `1.0 - a`, `1.0 / a`) via Ruby's `coerce` protocol, on both mruby and
Spinel.

## Examples

End-to-end applications combining the mruby GPU gems live in
[mruby-gpu-examples](https://github.com/yujiteshima/mruby-gpu-examples):

- **Example 1 — low-pass filter on camera frames with a 2-D FFT**
  ([mruby-gpu-examples#7](https://github.com/yujiteshima/mruby-gpu-examples/pull/7),
  `example1/lowpass.rb`): captures a `640 × 480` grayscale frame (`mruby-gpu-camera`),
  builds a frequency mask with a fused kernel (`mruby-gpu-kernel`), filters it in
  frequency space, and writes a viridis PNG (`mruby-gpu-image`). From
  `mruby-gpu-narray`, it uses:
  - `GPU::SFloat.cast` (`UInt8` → `SFloat` cast on the GPU)
  - 2-D slicing (`[112...368, 192...448]` to crop the central `256 × 256` region)
  - `GPU.fftfreq(256)`
  - `#reshape` (`f.reshape(1, 256)`, `f.reshape(256, 1)` passed to `GPU.fuse`)
  - `#fft2` and `#ifft2`
  - complex-by-real element-wise multiply (`*`)
  - `SComplex#real`
- **Example 2 — aligning two images with phase-only correlation**
  ([mruby-gpu-examples#15](https://github.com/yujiteshima/mruby-gpu-examples/pull/15),
  `example2/poc.rb`): uses `GPU::NArray.load_npy`, `GPU::SFloat.cast`, 2-D
  slicing, `#fft2`, `#conj`, complex `*` and `/`, `#abs`, scalar `+`, `#ifft2`,
  `#real`, `#argmax`, `GPU.unravel_index`, element reads, and optional `#save_npy`.

## Dtypes and shapes

An array is a buffer of mruby-gpu-runtime, wrapped in the class of its dtype. Its
dtype and its shape are the buffer's, so a buffer that another gem creates with a
dtype and a shape, and wraps in the class of that dtype, is a full array.

| Class | Element | Numo | NumPy |
|---|---|---|---|
| `GPU::SFloat` | 32-bit float | `Numo::SFloat` | `float32` |
| `GPU::UInt8` | 8-bit unsigned | `Numo::UInt8` | `uint8` |
| `GPU::UInt16` | 16-bit unsigned | `Numo::UInt16` | `uint16` |
| `GPU::Int32` | 32-bit signed | `Numo::Int32` | `int32` |

A shape has 1 to 4 dimensions, outermost first, in row-major order. An image is
`[height, width]`, or `[height, width, 3]` for RGB. A shape never changes: `reshape`
and slicing return new arrays, copied on the GPU. They are not views, so writing to
one never changes the other. An extent may be 0.

The API follows Numo where Numo has an answer. The places where it follows NumPy
instead, or neither, are marked.

### Constructors

```ruby
GPU::SFloat.new(480, 640)             # uninitialized; also .new([480, 640])
GPU::Int32.zeros(3, 4)                # and .ones
GPU::UInt8.cast([[1, 2], [3, 4]])     # from nested Arrays: shape [2, 2]
GPU::UInt8[[1, 2], [3, 4]]            # the same
GPU::SFloat.cast(frame)               # from another array, on the GPU
GPU::SFloat.frombuffer(bytes)         # 1-D copy from a binary String (host byte order)
```

A nested Array must be rectangular (`GPU::ShapeError` otherwise; Numo fills the gaps
with 0) and hold Integers and Floats. `GPU::NArray` cannot be constructed, and a
`GPU::SComplex` only by `cast` from nested pairs or `frombuffer` (see
[Complex arrays and FFT](#complex-arrays-and-fft)).

`frombuffer(bytes, count: -1, offset: 0)` copies bytes from a binary `String` in
host byte order into a new 1-D array on the GPU (mutating the `String` afterwards
does not change the array), for every dtype including `GPU::SComplex` (8 bytes per
complex element). `offset` is a byte offset (`0 <= offset <= bytes.bytesize`; it
need not be aligned to the element size). When `count` is `-1`, all remaining bytes
are read and `bytes.bytesize - offset` must be a multiple of the element size. When
`count >= 0`, `count` elements must fit in the remaining bytes. Invalid types raise
`TypeError`; negative `offset`, `count < -1`, out-of-range offsets, insufficient
bytes, or non-divisible remaining length raise `ArgumentError`. Both mruby and Spinel
support embedded NUL bytes.

### Host transfer

`to_a` gives nested Arrays, one level per dimension, as in Numo. `head(k)` gives the
first `k` elements in row-major order as a flat Array. `seq` and `fill` write in
row-major order. Integer arrays give Integers, and `sum` of an integer array is an
exact Integer; `mean` is always a Float. Along an axis the reductions give arrays: see
[Reductions](#reductions).

A value written from Ruby into an integer array (`cast`, `[]`, `fill`, `seq`) follows
the same rules as arithmetic and cast below: an Integer wraps around, and a Float is
truncated toward zero and saturated. Numo wraps an Integer too; NumPy 2 raises
`OverflowError` for one that does not fit.

### .npy files

`save_npy` writes an array as a NumPy `.npy` file, and `load_npy` reads one, so
recorded data opens directly in Python and data prepared there opens here.

```ruby
frame = GPU::UInt16.new(480, 640).seq
frame.save_npy("frame.npy")                   # returns frame

a = GPU::NArray.load_npy("frame.npy")         # a GPU::UInt16 of shape [480, 640]
b = GPU::UInt16.load_npy("frame.npy")         # the same; TypeError if the file holds another dtype

img.fft2.save_npy("spectrum.npy")             # complex64 of shape [rows, cols] in NumPy
```

```python
import numpy as np
frame = np.load("frame.npy")                  # dtype uint16, shape (480, 640)
np.save("mask.npy", mask.astype(np.float32))  # GPU::NArray.load_npy("mask.npy")
```

| Class | NumPy dtype | In the file |
|---|---|---|
| `GPU::SFloat` | `float32` | `<f4` |
| `GPU::UInt8` | `uint8` | `\|u1` |
| `GPU::UInt16` | `uint16` | `<u2` |
| `GPU::Int32` | `int32` | `<i4` |
| `GPU::SComplex` | `complex64` | `<c8` |

- **What is written** is format version 1.0, little-endian, in C order, and byte for
  byte the file that `numpy.save` writes for the same array (NumPy 2.0), header
  included. The path is used as given: `.npy` is not added to it, as `numpy.save`
  would.
- **A file is whole or untouched.** The array is written to a new file next to the
  path (`<name>.<pid>-0.tmp`), which then replaces the old file, with its
  permissions. So a failed save (a full disk) leaves what was there, a program that
  reads the file while it is saved again sees the old one or the new one, and a
  symbolic link stays a link to the file that was replaced. This needs permission to
  create a file in the directory. A path that is not a regular file, such as
  `/dev/stdout` or a named pipe, is written to directly.
- **Complex arrays.** A `GPU::SComplex` of shape S is a float32 buffer of shape
  S + `[2]`, and a `complex64` element is those same eight bytes: two float32, the real
  part first. So the buffer is written as it is, under the header of a `complex64`
  array of shape S: NumPy gets a complex array, not a float array with one dimension
  more, and a `complex64` file becomes a `GPU::SComplex` of the same shape. A
  `GPU::SFloat` whose last dimension happens to be 2 stays `float32` both ways, because
  the class says which it is.
- **What is read** is versions 1.0, 2.0 and 3.0 with those five dtypes, in C order,
  with 1 to 4 dimensions (1 to 3 for `complex64`) and at most 2³² − 1 numbers. Also
  read, because NumPy reads them and the bytes are the same: a dtype without a byte
  order (`=f4`, `|f4`, `f4`), which means the reader's own, and Fortran order when at
  most one extent is above 1, such as `(3,)` or `(1, 3)`. The file is opened once and
  read in order, so the path can be a pipe (`/dev/stdin`), and an array never mixes
  one file's header with another's data when the file is replaced meanwhile. Nothing
  is converted: `GPU::SFloat.cast(GPU::NArray.load_npy(path))` converts a real array
  on the GPU (a complex one has `#real`; `cast` does not take it).
- **Anything else raises `GPU::NpyError`** (a `StandardError`), with the path and the
  reason: Fortran order of an array with several extents above 1, big-endian data,
  another dtype (`float64`, `int64`, `bool`,
  structured, object, …), a zero-dimensional array, more dimensions, a file that is
  not `.npy`, one that is cut short, an array too large for this machine's memory,
  and a file that cannot be opened, read or written. For
  the first three the message says what to save from NumPy instead, for example
  `a.astype('<f4')` for `>f4`. Since `np.save` keeps whatever dtype the array has,
  and NumPy's defaults are `float64` and `int64`, convert before saving:
  `np.save(path, a.astype(np.float32))`.
- `save_npy` reads the array, so it waits for the batch, like `to_a`. Neither goes
  through Ruby Arrays: the file is read into, and written from, the mapped buffer.
  On the Apple M6, a 1080 × 1920 `SFloat` (8.3 MB) saves in 1.0 ms and loads in
  0.65 ms, where `to_a` alone takes 7 ms; 4096 × 4096 (64 MB) takes about 6 ms each
  way.
- `.npz` archives and memory-mapped files are not supported. A header is read as
  NumPy writes it, in any key order and spacing, not as a Python expression: one
  with a comment, a `u'...'` string, an escape or `+3` is rejected though
  `numpy.load` reads it.

The reading and writing is `src/core/npy.c`, plain C that includes no mruby header;
`src/core/gpu_narray_npy_core.c` wraps it for both `src/gpu_narray_npy.c` (mruby) and
`gpu_narray.rb` (Spinel).

### Integer arithmetic

- `+`, `-` and `*` wrap around on overflow, as in NumPy and Numo:
  `GPU::UInt8[250] + GPU::UInt8[10]` is `[4]`.
- `/` is integer division and rounds toward negative infinity, like Ruby's `Integer#/`
  and NumPy's `//`: `GPU::Int32[-7] / 2` is `[-4]`. Numo rounds toward zero (`[-3]`),
  as C does; here an array gives what Ruby gives for each element.
- Division by zero gives 0, as in NumPy. Numo raises `ZeroDivisionError`, which a
  shader cannot do. `-2147483648 / -1` wraps to `-2147483648`.
- `-a` on an unsigned array wraps around, as in NumPy: `-GPU::UInt8[1]` is `[255]`.
- The shader computes in 32-bit signed integers and the store keeps the low bits.
  So an Integer scalar is not reduced to the array's dtype first: `GPU::UInt8[200] / 300`
  is `[0]`. An Integer scalar outside 32 bits raises `RangeError`.

These rules hold for every Integer, also one too large for mruby's native integer
(`2**64`, with mruby-bigint): it wraps around when written into an integer array, is
the nearest float32 in an `SFloat`, raises `RangeError` as a scalar of integer
arithmetic, and is out of range as an extent or an index.

Float arithmetic is IEEE float32, as before.

### Type promotion

| Operands | Result |
|---|---|
| any array with `SFloat` | `SFloat` |
| `UInt8` with `UInt16` | `UInt16` |
| `UInt8` or `UInt16` with `Int32` | `Int32` |
| integer array with an Integer | the array's dtype |
| integer array with a Float | `SFloat` (Numo and NumPy give float64, which this gem does not have) |
| `SFloat` with any number | `SFloat` |

Scalars work on either side (`a * 2` or `2.0 * a`, `1 + a`, `1.0 - a`, `1.0 / a`,
including `GPU::SComplex`) via `#coerce`.

### Element-wise math, comparisons, and `GPU.where`

- **Math methods on real arrays**: `a.sin`, `a.cos`, `a.sqrt`, `a.exp`, `a.log`
  return a `GPU::SFloat` of the same shape (converting integer arrays to float32
  first), handling IEEE-754 special values (`NaN`, `±Inf`, `±0.0`, negative inputs
  to `sqrt`/`log`) consistently with NumPy across Vulkan drivers.
- **`a.abs`**: returns `GPU::SFloat` (`hypot(re, im)`) on `GPU::SComplex`, and
  keeps the receiver's dtype on real arrays (`SFloat`, `Int32` with `INT32_MIN`
  wrapping as in NumPy, `UInt8`, `UInt16`).
- **Element-wise comparisons**: `a.eq(b)`, `a.ne(b)`, `a.lt(b)`/`a < b`,
  `a.le(b)`/`a <= b`, `a.gt(b)`/`a > b`, `a.ge(b)`/`a >= b` (with NumPy
  broadcasting, mixed real dtypes, and right-hand scalars; left-hand scalar
  comparisons such as `1 < a` work in mruby, while Spinel coerces `Numeric#<`
  results to a boolean, so put the array on the left `a > 1` for portable code)
  return a `GPU::UInt8` mask (`0` or `1`). Floating-point comparisons follow
  IEEE-754 / NumPy `NaN` rules (`NaN != x` is `1`, all other comparisons with
  `NaN` are `0`). Ruby's `==` and `!=` stay object identity so `Array`, `Hash`,
  and `case` equality continue to work as expected (the same convention as
  Numo::NArray).
- **`GPU.where(cond, a, b)`**: element-wise `cond ? a : b` with 3-way NumPy
  broadcasting across `cond`, `a`, and `b`, where `a` and `b` may each be a real
  `GPU::NArray` or a scalar (`Integer`/`Float`). Non-zero elements of `cond`
  (including `NaN` for `SFloat`; `±0.0` is false) select `a`, zero selects `b`.
  Output dtype promotes from `a` and `b` (`Int32` when both are Integer scalars,
  `SFloat` when either is Float).

These are Numo's results, except for the Float scalar. `Int32` with `SFloat` gives
`SFloat`, as in Numo, where NumPy gives float64: integers above 2<sup>24</sup> lose
their low bits.

### Matrix multiplication and GPU RNG

- **`a.matmul(b)` / `GPU.matmul(a, b)`**: shared-memory `16 × 16` tiled float32
  matrix multiplication on the GPU (`shader/matmul.comp`), supporting 2-D
  `[M, K] × [K, N] → [M, N]`, batched 3-D `[B, M, K] × [B, K, N] → [B, M, N]`,
  and batch broadcasting (`[1, M, K]` or 2-D paired with 3-D). Handles
  non-multiple-of-16 dimensions, empty dimensions (`K == 0` fills `0.0`), and
  automatically chunks workgroups to stay within device `maxComputeWorkGroupCount`.
  Both operands must be `GPU::SFloat` (`TypeError` otherwise); invalid ranks or
  incompatible shapes raise `GPU::ShapeError`.
- **`GPU::SFloat.rand(*shape, seed: nil)` / `GPU.rand(*shape, seed: nil)`**:
  counter-based Philox-4x32-10 GPU PRNG generating uniform `[0.0, 1.0)` float32
  values (24-bit mantissa precision, never `1.0`).
- **`GPU::SFloat.rand_norm(*shape, seed: nil)` / `GPU.rand_norm(*shape, seed: nil)`**:
  standard normal `N(0, 1)` float32 values via Box-Muller transform on top of
  Philox-4x32-10 (strictly finite; `u1 ∈ [2⁻²⁵, 1 − 2⁻²⁵]` avoids `log(0)`).
  Passing an Integer `seed:` guarantees bit-identical output across runs,
  devices, and mruby/Spinel bindings; omitting `seed:` selects a fresh seed per
  call.

### Parallel primitives: `cumsum`, `cumprod`, `sort`, `argsort`, `median`, and `histogram`

- **`a.cumsum(axis: nil)` / `a.cumprod(axis: nil)`**: hierarchical inclusive
  prefix scan (`shader/scan.comp`) working on any length (including
  non-power-of-two lengths and lengths > 256). With `axis: nil`, flattens to
  1-D `[a.size]` (matching NumPy); with an Integer `axis:`, preserves `a.shape`.
  Returns `GPU::SFloat` for `SFloat` and `GPU::Int32` (wrapping at 32 bits) for
  integer arrays.
- **`a.sort(axis: -1)` / `a.argsort(axis: -1)`**: stable hybrid local/global
  bitonic sort (`shader/sort.comp`, 1 dispatch in shared memory for axis length
  `<= 512`, multi-pass bitonic merge for longer axes) supporting any
  non-power-of-two length across all 4 real dtypes. Returns a new sorted array
  of `a.class` (`sort`) or `GPU::Int32` indices (`argsort`); `axis: nil`
  flattens to 1-D `[a.size]`. **Tie and NaN semantics**: equal elements (and
  `-0.0`/`+0.0`, and multiple `NaN`s) preserve original index order (matching
  `np.argsort(..., kind='stable')`), and `NaN` sorts to the end after `+Inf`.
- **`a.median(axis: nil, keepdims: false)`**: built on the GPU sort, returning
  a `Float` scalar (when all elements are reduced with `keepdims: false`) or a
  `GPU::SFloat` array. Propagates `NaN` if any element in the slice is `NaN`,
  and returns `NaN` on empty arrays/axes (matching `np.median` without warning).
- **`a.histogram(bins: 10, range: nil)` / `GPU.histogram(a, bins: 10, range: nil)`**:
  returns `[counts, edges]` (`[GPU::Int32 [bins], GPU::SFloat [bins + 1]]`) via
  a shared-memory privatized GPU histogram (`shader/histogram.comp` for
  `bins <= 1024`, direct atomic fallback for larger bin counts). Matches NumPy
  boundary rules (`[edges[k], edges[k + 1])` with closed last bin
  `[edges[-2], edges[-1]]`, out-of-range and `NaN` ignored, equal `min == max`
  expanded to `[v - 0.5, v + 0.5]`, empty arrays using `[0.0, 1.0]`).

### Cast

`GPU::SFloat.cast(a)` and `a.cast_to(GPU::SFloat)` convert on the GPU, in one dispatch,
and always return a new array, also when `a` already has that dtype (Numo returns
`a` itself then; NumPy's `astype` copies).

- Integer to `SFloat`: the value, rounded to float32.
- Integer to a narrower integer: the low bits, as in NumPy and C. `300` becomes `44`
  in a `UInt8`.
- `SFloat` to an integer: truncated toward zero, then saturated to the dtype's range,
  and NaN becomes 0. `300.7` becomes `255` in a `UInt8`, `-5.5` becomes `0`. GLSL
  leaves a conversion that does not fit undefined, and NumPy and Numo leave it to the
  C compiler (`300.7` usually becomes `44`), so this is a rule of this gem.

### Slicing

`a[...]` takes exactly one index per dimension (`IndexError` otherwise):

| Index | Meaning |
|---|---|
| `1...3`, `1..2`, `2..`, `..2` | a range of the dimension; negative ends count from the end |
| `true` | the whole dimension, as in Numo |
| `2`, `-1` | one position; the dimension is dropped, as in Numo |

```ruby
img[112...368, 192...448]   # [256, 256], one dispatch
img[3, true]                # row 3, one-dimensional
img[3, 4]                   # one element, read on the host
```

Outside the dimension, an Integer raises `IndexError` and a Range raises `RangeError`,
as in Numo; NumPy and Ruby's Array clip a range instead. A range may be empty (`3...3`,
or one that starts at the extent) and gives an extent of 0, as in NumPy; Numo raises
`RangeError` for it. So `0..-1` and `..-1` are the whole dimension also when the
dimension is empty, like `0..`: an inclusive end may be one position before the
dimension (`0..-6` on five elements), which is an empty range, and anything further
out raises. When every index is an Integer the result is the element, and
reading it waits for the batch like `to_a`. Ranges with a step and index arrays are
not supported yet.

`a[...] = rhs` writes into an element or slice on 1D to 4D real arrays, using the
same index rules and errors as `a[...]`. It currently runs through a host mapping
(waits for the batch, like `fill`, `seq`, and element reads) and returns `rhs`:

- If every index is an Integer, `rhs` must be a number (`Integer` or `Float`).
- For a slice (at least one `Range` or `true`), `rhs` may be a number, a real
  `GPU::NArray`, or a nested `Array` of numbers. An array broadcasts into the slice
  shape by NumPy's rules (`rhs.ndim <= slice.ndim`, and each aligned extent is equal
  or `1`; `GPU::ShapeError` otherwise).
- Values convert into `a`'s dtype using the same rules as `fill`, `seq`, and `cast`
  (Integers wrap around; Floats truncate toward zero and saturate, with NaN as `0`).
- Zero-element slices are no-ops after all checks pass. Self-aliasing (`a[true, true] = a`)
  is handled safely via a temporary host copy.
- `GPU::SComplex` is refused (`NoMethodError` on the receiver; `TypeError` as `rhs`).

One index per dimension is stricter than both libraries: Numo reads `a[i]` on a
two-dimensional array as an index into the flattened array, and NumPy as row `i`.

### reshape

`a.reshape(2, 3)` or `a.reshape([2, 3])`. One extent may be `nil` (Numo's way) or
`-1` (NumPy's way, which Numo rejects) and is then inferred. A size that does not match raises `GPU::ShapeError`,
with both shapes in the message.

### Broadcasting

Element-wise operations between arrays broadcast by NumPy's rules, up to the four
dimensions of a shape: the shapes are aligned at their last dimension, and two extents
fit when they are equal or one of them is 1.

```ruby
f.reshape(1, 256) + f.reshape(256, 1)   # [256, 256]
rgb * GPU::SFloat[0.299, 0.587, 0.114]  # [h, w, 3] with [3]
```

Shapes that do not fit raise `GPU::ShapeError` (an `ArgumentError`) with both shapes
in the message.

### Reductions

`sum`, `mean`, `max`, `min`, `prod`, `ptp`, `var`, `std`, `argmax` and `argmin`
reduce over every element, or along one or more axes with `axis:` and optional
`keepdims: true`, as NumPy's do:

```ruby
a = GPU::SFloat[[3, 1, 4], [1, 5, 9]]
a.max                              # => 9.0
a.ptp                              # => 8.0 (max - min)
a.prod                             # => 540.0
a.var(ddof: 1)                     # => sample variance (Float)
a.std(axis: 1, keepdims: true)     # => GPU::SFloat shape [2, 1]
a.argmax                           # => 5, the index in the flat array
GPU.unravel_index(5, a.shape)      # => [1, 2], its row and column
a.sum(axis: 0)                     # => GPU::SFloat [4.0, 6.0, 13.0]
a.sum(axis: [0, 1], keepdims: true)# => GPU::SFloat [[23.0]] (shape [1, 1])
a.argmin(axis: -1)                 # => GPU::Int32 [1, 0]
frame.mean(axis: 1)                # a UInt8 [480, 640] frame: each row's mean, SFloat [480]
```

Over every element (or when `axis:` covers every dimension with `keepdims: false`)
the result is a number: a Float, or an Integer for `argmax`, `argmin`, and `sum`,
`max`, `min`, `prod` and `ptp` of an integer array. Along one or more axes (or with
`keepdims: true`) it is an array: reduced axes are dropped when `keepdims: false`
and replaced by extent `1` when `keepdims: true` (so `a - a.mean(axis: 1, keepdims: true)`
broadcasts directly). `axis:` accepts `nil`, an `Integer` (negative counts from the
last), or an `Array` of distinct `Integer`s (`axis: [0, 2]`, `axis: [-1, 0]`, or
`axis: []` for zero axes) for every reduction except `argmax`/`argmin`, which take
a single `Integer` or `nil` (matching NumPy; both support `keepdims: true`). An axis
out of bounds raises `IndexError` (NumPy: `AxisError`, also an `IndexError`), and
duplicate axes raise `ArgumentError`. `axis`, `keepdims`, and `ddof` are keyword
arguments only.

The class of the result along an axis, where NumPy's would need a 64-bit dtype:

| | `SFloat` | `UInt8`, `UInt16` | `Int32` | NumPy, where it differs |
|---|---|---|---|---|
| `sum`, `prod` | `SFloat` | `Int32` | `Int32` | int64 (uint64 for unsigned) |
| `mean`, `var`, `std` | `SFloat` | `SFloat` | `SFloat` | float64 for integers |
| `max`, `min`, `ptp` | `SFloat` | the same | `Int32` | |
| `argmax`, `argmin` | `Int32` | `Int32` | `Int32` | int64 |

So an integer `sum` or `prod` along an axis wraps around at 32 bits, as `Int32`
arithmetic does (a frame's rows are far from it for `sum`: 640 · 255 is 163 200);
over every element `sum` and `prod` are computed in 64-bit integer arithmetic and
returned as exact Integers. A `mean` of integers is their exact sum, in 64 bits,
times 1 / n. `var` and `std` use a two-pass centered formula (`mean((a - mean(a, keepdims: true)) ** 2)`)
to avoid catastrophic cancellation on shifted values, and accept `ddof:` (Integer or
Float, default `0`); when the reduced count is `0` or `count - ddof <= 0` they
return `NaN` without warning (NumPy 2 may return `inf` for non-zero variance when
`ddof >= count`).

- **Ties and NaN**, as in NumPy: `argmax` and `argmin` give the first of equal values,
  and the first NaN if there is one; `max`, `min` and `ptp` of values with a NaN are
  NaN. `-0.0` and `0.0` are equal to `argmax` (the first wins), while `max` gives
  `0.0` and `min` gives `-0.0`, in either order, as NumPy does on arm64 (IEEE
  754-2019's maximum and minimum; NumPy on x86 may give the first).
- **Empty**: along an axis of length 0, or over an empty array, `sum` gives 0,
  `prod` gives 1 (`1.0` for `SFloat`), and `mean`/`var`/`std` give NaN, as NumPy
  does (without its warning); `max`, `min`, `ptp`, `argmax` and `argmin` raise
  `GPU::ShapeError` (NumPy: `ValueError`). Where another extent is 0 the result is
  an empty array.
- **Precision**: along an axis a float32 `sum` is added in float32: chunks of at most
  1024 elements one after another, then the chunks' sums. NumPy adds pairwise, so the
  last bits differ: the tests accept 1e-5 of the sum of the magnitudes
  (`test/fixtures/reduce_numpy.txt`, written by `tools/reduce_reference.py`). A `mean`
  is the sum times 1 / n rounded to a float32, the same on every GPU, so the mean of a
  constant may be an ulp off it. Over every element, `sum` and `mean` add in double
  precision, as before. `max`, `min`, `argmax` and `argmin` are exact.
- **Speed**: a reduction of a 480 × 640 SFloat along either axis, read back, takes
  about 0.4 ms on the Apple M6 (35 to 45 µs of it on the GPU), where `to_a` alone takes
  1 ms and the reduction in Ruby 13 to 43 ms more (`tools/reduce_timing.rb`).
- `GPU.unravel_index(indices, shape)` turns a flat index into one per dimension, as
  `numpy.unravel_index`: an Array of Integers for one index, and for an Array of
  indices (nested or not) one Array per dimension. `shape` may be one Integer. An index
  out of bounds raises `IndexError` (NumPy: `ValueError`). It runs on the host.

### Complex arrays and FFT

```ruby
spec = img.fft2                  # SFloat [256, 256] -> SComplex [256, 256]
out  = (spec * mask).ifft2.real  # mask: SFloat [256, 256]; out: SFloat [256, 256]
f    = GPU.fftfreq(256)
fy   = f.reshape(256, 1)
fx   = f.reshape(1, 256)
```

**The layout.** `GPU::SComplex` is complex float32, of one to three dimensions. A
complex array of shape S is a float32 runtime buffer of shape S + `[2]`: the real and
the imaginary part of each element, side by side. The runtime has no complex dtype
and needs none, and a gem that reads the buffer through the C API sees a well-formed
float32 buffer whose last dimension is 2. The class shows S: `shape`, `ndim` and
`size` count complex elements. `to_a` gives `[re, im]` pairs, nested like the shape
(Numo gives `Complex` objects), `head(k)` gives the first `k` pairs, and
`GPU::SComplex.cast([[re, im], ...])` builds an array from such pairs. The spectrum
of `rfft` has the same layout: `[n, 2]` in the buffer, shape `[n]`.

**Arithmetic.** Complex arrays, real arrays and numbers combine as in NumPy, which
computes in complex64 here too. Each is one dispatch:

| Operation | Result |
|---|---|
| `z + w`, `z - w`, `z * w`, `z / w` (complex arrays, broadcast) | `SComplex` |
| `z + x`, `x - z`, `z * x`, `x / z`, ... (`x` a real array of any dtype, broadcast) | `SComplex` |
| `z + 1`, `z - 1.5`, `z * 2`, `z / 2.5`, `-z` | `SComplex` |
| `z.conj` (or `conjugate`) | `SComplex`, the class of `z` |
| `z.real`, `z.imag` | `SFloat` of the same shape |
| `z.abs` | `SFloat` of the same shape: \|z\|, as `numpy.abs` |
| `z.angle` | `SFloat` of the same shape: phase `atan2(im, re)` in `[−π, π]`, as `numpy.angle` |

A real operand is the complex number (x, 0), as NumPy converts it: `spec * mask`
multiplies both parts of each element by the mask, and `z + 1` adds 1 to the real
part only. A real array broadcasts over S, as it would against a real array of shape S.
An integer array is converted to float32 first, so `z + GPU::Int32[...]` is an
`SComplex` where NumPy gives complex128. Example 2's phase correlation is

```ruby
cross = f.fft2 * g.fft2.conj
r     = (cross / cross.abs).ifft2.real   # peaks where g is f moved
```

The formulas are NumPy's for complex64:

- `z * w` is (ar·br − ai·bi, ar·bi + ai·br), with no fused multiply-add, so the bits
  do not depend on the device (but for subnormal numbers, which a device may flush to
  zero), and `z * z.conj` is real to the last bit.
- `z / w` is Smith's division with NumPy's choice of branch, so |w|² is never formed
  and cannot overflow or underflow. A divisor of 0 + 0i, whatever the signs of its
  zeros, gives what NumPy gives: each part divided by +0, so ±inf, or NaN for a part
  that is 0 or NaN (`(1 + 0i) / 0` is inf + NaN·i).
- `abs` is hypot: `abs` of 3e30 + 4e30i is 5e30, and an infinite part gives +inf even
  next to a NaN.
- The sign of a zero imaginary part next to a real operand is NumPy's: (1 − 0i) + 1 is
  2 + 0i, and (1 − 0i) − 1 is 0 − 0i.

Where it differs from NumPy:

- `complex * real` and `real * complex` (arrays or numbers) scale both parts, as
  before. NumPy computes the full product with (x, 0), which gives the same value but
  for an infinite or NaN part, whose product with 0 NumPy adds in (`(inf + 0i) * 2` is
  inf + NaN·i in NumPy and inf + 0i here), and the sign of a part that comes out 0.
- An infinite or NaN operand of `*` or `/` (other than a zero divisor, above) gives
  what the device computes: Vulkan lets a driver assume that a float is finite.
- The last bits. The division and the square root are the device's (Vulkan allows a
  few units in the last place), and NumPy fuses multiply-adds on CPUs that have them.
  On the Apple M6 every result is within 1.1 · 2⁻²³ of NumPy's, relative to the size
  of the exact result (|z|·|w| for a product, |z| / |w| for a quotient, |z| for
  `abs`); NumPy itself is within 1.5 · 2⁻²³ of the exact result. The tests accept
  1e-6, about 8 · 2⁻²³ (`test/fixtures/complex_numpy.txt`, written by
  `tools/complex_reference.py`).

`sum`, `mean`, `max`, `min`, `prod`, `ptp`, `var`, `std`, `median`, `cumsum`, `cumprod`, `sort`, `argsort`, `histogram`, `argmax`, `argmin`, `reshape`, `[]`, `[]=`, `fill` and `seq` are
not defined on a complex array yet (`NoMethodError`). `GPU::SComplex` is limited to
1 to 3 dimensions because `GPU_CORE_MAX_DIMS` is 4 and the buffer stores `(re, im)`
as the last dimension; 4-D real arrays cannot be combined with complex arrays or
transformed with axis FFTs. `magnitude` and `power_spectrum` work on a one-dimensional spectrum,
as before; `abs` works on any shape.

**fft2 and ifft2** take a real (`SFloat`) or complex array of shape `[rows, cols]`
and return an `SComplex` of that shape, like `numpy.fft.fft2` and `ifft2`: a real
input gives the full spectrum, `fft2` is not scaled, and `ifft2` is scaled by
1 / (rows · cols). Both extents must be powers of two (1 is allowed); any other
shape raises `GPU::ShapeError`. Integer arrays do not have them: cast first.

**fftfreq.** `GPU.fftfreq(n, d = 1.0)` is `numpy.fft.fftfreq`, as a `GPU::SFloat`
(`GPU::SFloat.fftfreq(n, d)` is the same function under the class's name):
`[0, 1, ..., (n - 1) / 2, -(n / 2), ..., -1] / (d * n)`, for even and odd `n`. It is
computed on the host in double precision and stored as float32 (NumPy returns
float64).

**rfft(axis:), fft(axis:), ifft(axis:), and irfft(axis:, n:).** `rfft` without
`axis:` still works on a one-dimensional `SFloat` of power-of-two length `>= 2`
and raises `GPU::ShapeError` on a two-dimensional array, pointing to `fft2`.
With an explicit `axis:` (`rfft(axis: k)`), `fft(axis: -1)`, and
`ifft(axis: -1)`, transforms run along any single axis of a 1D to 3D array
whose extent along that axis is a power of two (`>= 1`); other dimensions may
have any extent (4D raises `GPU::ShapeError` because `GPU::SComplex` holds 1 to
3 dimensions, and an out-of-bounds axis raises `IndexError`). `rfft` is on
`SFloat` and returns all `n` complex bins as a `GPU::SComplex` of the same
shape. `fft` and `ifft` accept `SFloat` and `SComplex` and return a
`GPU::SComplex` (`ifft` is scaled by `1 / len`). `irfft(axis: -1, n: nil)` is
the inverse of the full `n`-bin `rfft`: it computes `ifft(axis:).real` and
returns a `GPU::SFloat` of the same shape (if `n` is given, it must match the
extent along `axis`).

**fftshift and ifftshift.** `x.fftshift(axes: nil)` and `x.ifftshift(axes: nil)`
run on the GPU for any dtype (`SFloat`, `UInt8`, `UInt16`, `Int32`) and
`SComplex`, returning a new array of the same class and shape matching
`numpy.fft.fftshift` / `ifftshift` for both even and odd extents. `axes` may be
`nil` (all axes), an Integer (negative counts from the end), or an Array of
Integers.

**rfftfreq.** `GPU.rfftfreq(n, d = 1.0)` (and `GPU::SFloat.rfftfreq(n, d = 1.0)`)
matches `numpy.fft.rfftfreq`, returning a `GPU::SFloat` of length `n / 2 + 1`
computed in double precision on the host (`n < 1` raises `ArgumentError`).

**Window functions.** `GPU.hanning(m)` (aliased as `GPU.hann(m)`),
`GPU.hamming(m)`, and `GPU.blackman(m)` (and the same class methods on
`GPU::SFloat`) match `numpy.hanning`, `numpy.hamming`, and `numpy.blackman`,
computed in double precision on the host and returned as a `GPU::SFloat` of
length `m`. `m == 0` returns an empty array, `m == 1` returns `[1.0]`, and
`m < 0` raises `ArgumentError` (NumPy returns an empty array for negative `m`).

**Tolerance.** The result is float32; NumPy 2 also returns complex64 for float32
input. The reference is NumPy's transform in double precision of the same float32
values. For each element, the error is its distance from the reference (in the
complex plane for a complex element), and it is taken relative to the root mean
square of the reference's magnitudes, because a spectrum spans many orders of
magnitude: its first bin is the sum of the image.

| Apple M6 (MoltenVK), camera-like values 0 to 255 | largest error / RMS | RMS error / RMS |
|---|---|---|
| `fft2`, 256 × 256 | 2.9e-7 | 7.1e-8 |
| `ifft2(fft2(img) * mask).real`, 256 × 256 | 3.8e-7 | 8.3e-8 |
| `ifft2(fft2(img)).real` against `img`, 256 × 256 | 5.2e-7 | 1.0e-7 |
| `fft2`, 1024 × 1024 | 6.6e-6 | 8.1e-8 |

The documented tolerance for a 256 × 256 transform is **1e-5**: every element is
within 1e-5 of NumPy's, relative to the RMS. It is what the tests accept, with a
margin of about 30 over the measurement, for devices that round differently. (The
largest error at 1024 × 1024 is in the first bin, 1.3e8, where neighbouring float32
values are 8 apart.) To measure it on another device:

```sh
python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
tools/.venv/bin/python tools/fft_reference.py 256 /tmp/fft256.txt
mruby tools/fft_tolerance.rb /tmp/fft256.txt
```

`tools/fft_reference.py` without arguments writes `test/fixtures/fft_numpy.txt`, the
small cases that `test/narray_test.rb` compares with.

### 8-bit and 16-bit storage

`UInt8` and `UInt16` elements are contiguous in the buffer, in host byte order:
element `i` of a `UInt8` array is byte `i`. The shaders read and write them as packed
32-bit words (four `UInt8` or two `UInt16` elements per word), which needs no optional
Vulkan feature. This is the only path, so the code that CI tests on lavapipe is the
code that runs on every device, whatever it answers for `storage_8bit`. One shader
invocation owns one whole output word, so no two invocations write the same word. The
packing assumes a little-endian host, which every target is.

## Requirements

- A Vulkan 1.1+ loader and a compute-capable device.
  - **Target:** Raspberry Pi 5 / VideoCore VII (Mesa V3DV).
  - **Dev:** also runs on macOS via MoltenVK (portability is auto-detected).
- mruby 3.4 or 4.0 (tested in CI), or [Spinel](https://github.com/matz/spinel) for [the Spinel form](#the-spinel-form).
- [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime), the Vulkan
  core this gem is built on (device, buffers, pipelines, the deferred batch). The build
  fetches it from GitHub unless `build_config.rb` already lists it. This gem uses only
  its C API (`gpu_runtime.h`) and does not call Vulkan itself.

The only link dependency is the Vulkan loader (`-lvulkan`), which comes with
mruby-gpu-runtime. Building needs no shader compiler: the shaders' SPIR-V is
committed (see [Build](#build)). `glslangValidator` is needed only to change a
shader; see [CONTRIBUTING.md](CONTRIBUTING.md#changing-a-shader).

## Build

`mruby-gpu-narray` is an mrbgem. Add it to your `build_config.rb`:

```ruby
MRuby::Build.new do |conf|
  conf.toolchain :gcc          # use :clang on macOS
  conf.gembox 'default'
  conf.gem '/path/to/mruby-gpu-narray'
  # On macOS, point at Homebrew's Vulkan (skip on Linux/Pi, where it's standard):
  # conf.cc.include_paths     << '/opt/homebrew/include'
  # conf.linker.library_paths << '/opt/homebrew/lib'
end
```

Then build mruby:

```sh
cd /path/to/mruby && MRUBY_CONFIG=build_config.rb rake
```

The compute shaders are built into the binary. Their SPIR-V is committed as C
headers (`src/core/shader/*_spv.h`, written from `shader/*.comp` by `make -C shader`),
so the build runs no shader compiler, and the program reads no shader file. A
built `mruby` keeps working after it is moved to another directory, and does not
need the gem's source tree.

`GPU.init` is optional: the first GPU operation starts the device and creates the
pipelines of `sum` and the FFT. Call `GPU.init` to do that at a time of your choosing.
The pipeline of an element-wise operation is created the first time the operation runs
(see [How it works](#how-it-works)). To have those ready too, run the program's
operations once before the part that must not wait, on arrays of the dtypes and
shapes it will really use: one frame of the camera loop, not a small stand-in. The
shapes matter because a broadcast or a slice gets its pipeline by how many dimensions
its index has left and by whether the extents it divides by are powers of two, so a
warm-up on `[3, 5]` arrays does not make the pipelines that `[256, 256]` needs.

Up to 0.2.0,
`GPU.init(dir)` loaded the shaders from the `.spv` files in `dir`; the argument is
still accepted, but it is ignored, with a warning on stderr.

Try it:

```sh
./build/host/bin/mruby /path/to/mruby-gpu-narray/examples/narray_basics.rb
./build/host/bin/mruby /path/to/mruby-gpu-narray/examples/fft_spectrum.rb
./build/host/bin/mruby /path/to/mruby-gpu-narray/test/narray_test.rb   # ALL TESTS PASSED
```

## The Spinel form

[Spinel](https://github.com/matz/spinel) compiles a Ruby program ahead of time into one
executable. This repository is a spin package as well as an mrbgem: `spin.toml` makes it
the package `gpu_narray`, and `require "gpu_narray"` loads [`gpu_narray.rb`](gpu_narray.rb),
the binding for Spinel. It declares the core's functions with `ffi_func`, in
`GPU::NANative`, and defines `GPU::NArray` and its classes over them in Ruby, with the
methods, the checks and the messages of the binding for mruby. Then it loads
`mrblib/gpu_narray.rb`, the Ruby that both forms share. spin compiles the core,
`src/core/`, and never the binding for mruby. The design is mruby-gpu-runtime's
[docs/spinel.md](https://github.com/yujiteshima/mruby-gpu-runtime/blob/main/docs/spinel.md).

```toml
# spin.toml of an application: mruby-gpu-runtime comes with it
[dependencies]
gpu_narray = { git = "https://github.com/yujiteshima/mruby-gpu-narray" }
```

```ruby
require "gpu_narray"                      # the one line that mruby does not need
bins = GPU::SFloat.cast(samples).power_spectrum
```

What each form has:

| | mruby | Spinel |
|---|---|---|
| The dtype classes, `GPU::SComplex`, and the methods of [Status](#status--what-works-today) | Yes | Yes: the same results, errors and messages, but for the differences named below |
| `GPU.init`, `GPU.fftfreq` | Yes | Yes |
| Integers past 64 bits, such as `2**64` | Yes, with mruby-bigint (the default gembox) | Yes, but no Range can end at one: Spinel refuses to build it. And once a program passes one to a method, Spinel may find no method of that name, in any class, for a call with an Integer that fits: a bug of Spinel ([test/spinel](test/spinel/README.md#rules-for-the-programs)) |
| `#save_npy`, `GPU::NArray.load_npy`, `GPU::NpyError` | Yes | Yes |
| Arrays of the buffers that another gem's core makes | The runtime's C API, `gpu_rt_buffer_wrap` | `GPU::NArray.wrap(klass, handle)`, `#handle`, and the core's functions in `GPU::NANative` |

In mruby, `new` is a method of `GPU::NArray` written in C: it makes the array and never
calls `initialize`. In Spinel, `new` is Ruby's own, which calls it. So a subclass that
defines `initialize` runs it in the Spinel form only, and mruby reads the arguments of
its `new` as a shape. A subclass that should behave the same in both forms defines no
`initialize`. Four more things differ:

- mruby-bigint keeps `-(2**63)`, made from `2**63`, a big Integer. The mruby form treats
  it as an Integer past 64 bits, and the Spinel form as the int64_t that it fits. So
  `#head`, `#magnitude`, `#power_spectrum` and `fftfreq` refuse it with RangeError in
  mruby only. As an extent, mruby calls it outside `0 .. 4294967295`, and Spinel
  negative. When Spinel builds the program, though, it types the value as past 64 bits,
  so the table's row on such Integers holds for it too. Written as
  `-9223372036854775807 - 1`, the same value is a plain Integer, and the forms agree.
- A Range with ends of two classes, such as `0.."1"`, raises a different error in each,
  from Ruby itself.
- `inspect` of an `SFloat` or an `SComplex` prints its Floats as each form's `Float#to_s`
  does: the float32 nearest 0.1 reads `0.100000001490116` in mruby, and
  `0.10000000149011612` in Spinel. The values are the same, and a Float from `to_a`, `sum`
  or `mean` prints each form's way too.
- `GPU.init(dir)` warns that the shaders are built "into the program now", where mruby's
  warning says "into mruby now".

An array from `dup`, `clone` or `allocate` has no buffer in either form, and raises
TypeError at its first use.

The two bindings give the same answers because the core decides everything but the Ruby
objects: the operations, their checks and their messages are the core's. What each
binding does itself, reading Ruby's arguments, choosing the class of a result, and the
messages about Ruby values, is written the same way in both. Spinel runs no final
functions of gems, so the core gives its pipelines back in `at_exit`, before the
runtime's binding shuts the device down.

For the binding of another gem, `gpu_narray.rb` lists the rules. The one that matters
most: an array whose handle is passed to a core function is held in a local, in `self` or
in an argument until the call returns. The runtime's core may start a GC inside the call,
and the GC must not free a buffer that the call is using.

[`test/spinel/`](test/spinel/README.md) holds the programs that `spin test` runs, each
with the output it must print. CI runs them on lavapipe, x86-64 and arm64, with Spinel
built at a pinned commit (`SPINEL_COMMIT`), and once more with the runtime's stress
switch, `GPU_CORE_GC_STRESS=1`. Eight of the nine use only what both forms have, and run
under mruby too, with and without the switch, where they must print the same bytes.

## How it works

```
GPU::SFloat, UInt8, ... (mruby)             mrblib/gpu_narray.rb  (inspect, zeros/ones/[])
   │  a * 2 + 1
   ▼
src/gpu_narray.c    the binding for mruby (gpu_narray.rb for Spinel): reads the arguments,
                    picks the class of a result
   ▼
src/core/           the core, plain C: dtypes and shapes; picks a pipeline; keeps results on the GPU
   ▼
mruby-gpu-runtime   dispatch_pipeline(): descriptor set → recorded into one command buffer, + barrier
                    gpu_flush():         submit → fence, once per batch, when a result is read
   ▼
shader/*.comp       elementwise (one build per output dtype, and one pipeline per
                    operation and dtypes in use) / complex / sum / sum_int / reduce
                    fft_bitrev / fft_stage / cmag            (GLSL → SPIR-V,
                    built into the binary from src/core/shader/*_spv.h)
   ▼
Vulkan driver → GPU (VideoCore VII on the Pi, or Metal via MoltenVK on macOS)
```

The gem is a core and a binding, as mruby-gpu-runtime is (its `docs/spinel.md`). The
core, `src/core/` with `gpu_narray_core.h`, is plain C that includes no mruby header:
it works on the runtime's core (`gpu_core.h`, of which `src/core/` keeps a copy that CI
compares with the runtime's), holds every operation with its checks and their messages,
and returns its errors as values. Whether an array is complex is in its buffer's tag
(`GPU_NA_TAG_COMPLEX`), so a buffer says everything about the array it holds. The
binding for mruby, `src/gpu_narray.c` and `src/gpu_narray_npy.c`, reads Ruby's
arguments (nested Arrays, Ranges, Integers past 64 bits), chooses the class of a
result, and raises what the core reports. The binding for Spinel, `gpu_narray.rb`,
does the same in Ruby ([The Spinel form](#the-spinel-form)).

One shader, `shader/elementwise.comp`, does every element-wise operation: `+ - * /`
between arrays and with a scalar, and the copies behind `cast`, `reshape` and slicing.
It is built four times, once per output dtype (`-DOUT_F32`, `-DOUT_I32`, `-DOUT_U16`,
`-DOUT_U8` in `shader/Makefile`), and each build gives one committed header. A mixed
operation such as `UInt8 + SFloat` is still one dispatch. Each dispatch is labelled
with its operation (`add`, `sub`, `mul`, `div`, `neg`, `cast`, `reshape`, `slice`,
`sum`, `mean`, `max`, `min`, `argmax`, `argmin`, and `conj`, `real`, `imag`, `abs` for
complex arrays), which is what `GPU.profile` shows.

Complex arrays are float32 buffers, and `elementwise.comp` does on them what the
layout gives as it is: two complex arrays added or subtracted, a complex array scaled
by a real array or a number (`spec * mask`), and the copy behind `real` and `imag`.
The rest is `shader/complex.comp`, with the same specialization constants and push
constants, counted in complex elements: products and quotients of complex numbers,
sums with real numbers, `conj` and `abs`.

What a dispatch does is in two places:

- **Fixed in the pipeline**, as specialization constants of the shader: the operation,
  the dtypes of the two inputs, whether the right operand is a scalar, and how an
  output element finds its inputs. `src/core/gpu_narray_pipelines.c` writes the values into a
  copy of the module and makes a pipeline of it, the first time a program uses that
  combination; the pipeline is kept until mruby closes. The driver compiles one
  operation on known dtypes, with no test left in it.
- **Push constants**, 64 bytes of the 128 that Vulkan guarantees: the element count,
  the scalar, and the output's shape with the steps of each input along it, which is
  what broadcasting and slicing are. `a * 2` and `a * 3` share a pipeline. Two slices
  or two broadcasts of different sizes share one when their indices have the same
  number of dimensions left (see below) and the extents they divide by are powers of
  two in both or in neither: `a[0...4, 0...4]` and `a[0...2, 0...2]` of an `[8, 8]`
  array do, and `a[0...3, 0...3]` gets another.

An output element that does not read `a[i]` and `b[i]` has to turn its flat index into
one index per dimension, which costs a division for each dimension after the first.
The host first drops the extents of 1 and merges the dimensions that both inputs step
through as one, so `[h, w, 2] * [h, w, 1]` runs as `[h * w, 2] * [h * w, 1]` with one
division, and a slice of a one-dimensional array with none. Where the extents to divide
by are powers of two, the pipeline shifts instead.

#### Why the operation is fixed in the pipeline

Until [#27](https://github.com/yujiteshima/mruby-gpu-narray/issues/27) the operation
and the dtypes were push constants, tested for every element, and four pipelines
served everything. On the Raspberry Pi 5 that was 5 times slower than the
single-purpose shaders before it. On V3D:

- The compiled shader had 566 instructions where `a + scalar` used to have 28. V3D ran
  the cheap-looking sides of each `if` and kept one result, so every element paid for
  three buffer reads per operand (one per dtype) and for six integer divisions of the
  index, which V3D has no instruction for, whatever the operation was.
- With the divisions taken out, `a + 1` on 1,048,576 float32 went from 9.2 ms to 4.1 ms;
  with the dtype fixed instead, to 3.3 ms.
- Written so that the driver did branch, each test of the operation still cost about
  0.3 ms, and reading an element whatever its dtype 0.5 ms, on an operation that takes
  1.7 ms without them.

GPU time of each dispatch, from `GPU.profile` with timestamp queries: the fastest of
15 runs on the Pi, and of four times 15 on the Mac, whose times move between runs.
"0.2.0" is the gem before the dtypes, with one shader per operation, float32 only.

| Raspberry Pi 5 (V3D 7.1.10.2, Mesa 25.2.8) | 0.2.0 | one general shader (#26) | now |
|---|---|---|---|
| `a * 2 + 1 - 3 + 4`, 1,048,576 float32, the four dispatches | 6.80 ms | 36.80 ms | 6.82 ms |
| `(a + b) * b / b`, 1,048,576 float32, the three dispatches | 6.31 ms | 33.25 ms | 6.36 ms |
| `frame[112...368, 192...448]`, UInt8 [480, 640] to [256, 256] | – | 0.575 ms | 0.076 ms |
| `GPU::SFloat.cast` of that UInt8 [256, 256] | – | 0.528 ms | 0.140 ms |
| `[256, 1] + [1, 256]`, float32 | – | 1.360 ms | 0.139 ms |
| `[256, 256, 2] * [256, 256, 1]`, float32 | – | 1.972 ms | 0.326 ms |
| `u + 3`, 1,048,576 UInt8 (packed words) | – | 7.27 ms | 0.96 ms |
| `u * v`, 1,048,576 UInt8 | – | 8.47 ms | 1.19 ms |
| the `mul` of `(img.fft2 * mask).ifft2.real`, 256 × 256: SComplex times SFloat | – | 1.99 ms | 0.33 ms |
| the `real` of it | – | 0.856 ms | 0.156 ms |

| Apple M6 (MoltenVK) | 0.2.0 | one general shader (#26) | now |
|---|---|---|---|
| `a * 2 + 1 - 3 + 4`, 1,048,576 float32, the four dispatches | 155 µs | 206 µs | 150 µs |
| `(a + b) * b / b`, 1,048,576 float32, the three dispatches | 188 µs | 181 µs | 167 µs |
| `frame[112...368, 192...448]`, UInt8 [480, 640] to [256, 256] | – | 10 µs | 7 µs |
| `GPU::SFloat.cast` of that UInt8 [256, 256] | – | 5 µs | 2 µs |
| `[256, 1] + [1, 256]`, float32 | – | 9 µs | 6 µs |
| `[256, 256, 2] * [256, 256, 1]`, float32 | – | 13 µs | 12 µs |
| `u + 3`, 1,048,576 UInt8 (packed words) | – | 54 µs | 20 µs |
| `u * v`, 1,048,576 UInt8 | – | 66 µs | 35 µs |
| the `mul` of `(img.fft2 * mask).ifft2.real`, 256 × 256: SComplex times SFloat | – | 27 µs | 10 µs |
| the `real` of it | – | 14 µs | 5 µs |

The price is that a pipeline is made at the first use of each combination, not all at
the start. On the Raspberry Pi 5 that takes 2 to 8 ms the first time the machine sees
the combination (3.5 ms on average over 24 of them) and 0.3 ms once Mesa's shader
cache has it; on the Apple M6, 6.5 ms. `GPU.init` got shorter by what it no longer
creates (127 ms to 68 ms on a Pi without the cache). The 24 pipelines added 1.6 MB to
the process on the Pi. An operation in a loop pays once. If a pipeline cannot be created
for lack of memory, the operation raises `GPU::OutOfMemoryError` and tries again at its
next use; a shader that the driver rejects is not compiled again.

`sum` is a two-level reduction: each workgroup reduces 256 elements in shared memory
to one partial, and the host adds the partials: floats in double precision, and
integers as 64-bit partials, so an integer sum is exact.

The reductions along an axis are `shader/reduce.comp`, which sees the array as
`[outer, len, inner]` around the axis. Each invocation reduces a chunk of the axis
for one output, a loop in its registers: no shared memory, no local array (which the
V3D compiler puts in scratch memory) and no branch on the operation or the dtype,
which are specialization constants, as in `elementwise.comp`. A pass gives
`[chunks, outer · inner]` partials, and passes run on the partials until one chunk is
left: one dispatch when the outputs alone keep the GPU busy, more when they are few.
The chunks aim at 4096 invocations of at least 64 elements, and hold at most 1024
(`src/core/gpu_narray_reduce.c`). `argmax` and `argmin` carry (value, index) pairs
from pass to pass, and a mean of integers a 64-bit sum. `max`, `min` and `argmax`
over every element are the same passes, read back.

`rfft`, `fft2` and `ifft2` are one radix-2 Cooley–Tukey transform, in place in the
result's buffer, with two passes in each dispatch:
`1 + ⌈log2(rows) / 2⌉ + ⌈log2(cols) / 2⌉` dispatches in one batch, 9 for 256 × 256, and
`1 + ⌈log2(n) / 2⌉` for `rfft`.

1. `fft_bitrev` copies the real or complex input into the result in bit-reversed
   order, so the butterflies afterwards run in natural order and in place. In two
   dimensions it reverses the row index and the column index in the same dispatch.
   An inverse transform gets its 1 / (rows · cols) here.
2. `fft_stage4` does two butterfly passes in one dispatch, with half-sizes `h` and
   `2h`, over every line at once: each invocation reads four elements, does both
   passes on them with the arithmetic of two separate passes, and writes them. The
   result is that of two separate passes up to rounding, not to the last bit: the
   shaders do not mark their arithmetic `precise`, so a driver may fuse a
   multiplication and an addition, and it chooses differently when the values of the
   first pass stay in registers. On the Apple M6 most outputs differ in their last
   bits (at most 1e-6 of the RMS value, the mean error is the same); on V3D they are
   identical.
   `fft_stage` does one pass, the last of an odd number. A line is a row (its points
   are 1 element apart) or a column (its points are `cols` elements apart), so the
   row passes and then the column passes work on the same buffer, with no transpose
   and no copy between them. The groups of a pass partition the buffer exactly — so
   the in-place writes don't race, and the memory barrier recorded after each
   dispatch orders it before the next.
3. The twiddle factors are read from a table that the host computes in double
   precision; an inverse transform conjugates them. So the result does not depend on
   how exact the device's `sin` and `cos` are. The table holds the factors of each
   pass next to each other (`exp(-2πij / 2h)` at entry `h - 1 + j`), so a longer
   table begins with every shorter one: the largest made so far is kept and serves
   shorter transforms too, and a loop over frames of one size writes it once. It is
   `2(n - 1)` floats for a longest line of `n` points and stays allocated until
   the process ends: 2 KB after 256 × 256, and 128 MB after one `rfft` of 2²⁴
   points.
4. `cmag` reduces a one-dimensional spectrum to a real `GPU::SFloat` of magnitudes or
   powers.

The shaders use shifts and masks where they would divide or multiply an index (every
size is a power of two), and have no branch but the bounds test, in the SPIR-V too.
A transform needs only the pipelines it dispatches: `fft_stage4` from two passes
along a direction on, `fft_stage` for an odd count. The dispatches of a transform are
labelled `rfft`, `fft2` or `ifft2`.

**The order of memory.** Every invocation of these shaders works on the elements next
to its neighbour's: invocation `t` of a pass owns the `t`-th group of elements in the
order of the buffer, whether the lines are rows or columns, and the bit reversal
writes in order and reads from the reversed index. On V3D (Raspberry Pi 5) that
decides the speed. With one invocation per butterfly of one column, each walking down
its own column a row away from the next, a column pass of 256 × 256 took 4.4 ms where
a row pass took 0.16 ms; in the order of memory both take 0.15 ms. The number of
instructions was never the cost here (56 for a pass then, 53 now, 88 for two passes),
and a dispatch of two passes takes the same time as one of one pass, which is why
they go two at a time.

GPU time from `GPU.profile` (timestamp queries), the fastest of 15 runs, before
(one pass per dispatch, one invocation per butterfly of a line) and now:

| Raspberry Pi 5, V3D 7.1.10.2, Mesa 25.2.8 | dispatches | before | now |
|---|---|---|---|
| `fft2`, 256 × 256 | 17 → 9 | 37.6 ms | 1.56 ms |
| `ifft2`, 256 × 256 | 17 → 9 | 38.0 ms | 1.57 ms |
| `(img.fft2 * mask).ifft2.real` | 36 → 20, one batch | 78.2 ms | 6.01 ms (`fft2` 1.59, `mul` 1.99, `ifft2` 1.58, `real` 0.86) |
| `rfft`, 65,536 points | 17 → 9 | 7.54 ms (6.46 ms before `fft2` was added) | 2.10 ms |
| `rfft`, 256 points | 9 → 5 | 0.29 ms | 0.16 ms |

| Apple M6, MoltenVK | dispatches | before | now |
|---|---|---|---|
| `fft2`, 256 × 256 | 17 → 9 | 0.25 ms | 0.08 ms |
| `ifft2`, 256 × 256 | 17 → 9 | 0.26 ms | 0.08 ms |
| `(img.fft2 * mask).ifft2.real` | 36 → 20, one batch | 0.55 ms | 0.20 ms |
| `rfft`, 65,536 points | 17 → 9 | 0.18 ms | 0.09 ms |
| `rfft`, 256 points | 9 → 5 | 0.045 ms | 0.026 ms |

On the Pi a pass costs about 2 µs per 1,024 points plus 25 µs, so `fft2` of
1,024 × 1,024 takes 26 ms. The bit reversal of one long line still reads far apart:
it is a third of `rfft` at 65,536 points (0.7 of 2.1 ms) and more beyond that.

### Deferred submission

A dispatch is not a round trip. Every operation is *recorded* into one long-lived
command buffer, followed by a memory barrier so the next dispatch sees its writes,
and nothing is submitted until the host actually needs a result. Then everything
recorded so far goes to the GPU in one `vkQueueSubmit`, with one fence wait.

```ruby
b = a * 2 + 1 - 3 + 4     # four dispatches recorded, nothing submitted
GPU.pending               #=> 4
b.to_a                    # one submit, one wait, then the copy
GPU.pending               #=> 0
```

The sync points, where the batch is flushed:

- reading a result (`to_a`, `head`, `inspect`, a reduction over every element such as
  `sum`, …; a reduction along an axis is an array, recorded like an operator);
- a host write (`seq`, `fill`) to a buffer that a queued dispatch reads or writes —
  a buffer the batch never touched is written at once;
- the descriptor pool running dry (256 dispatches), which just flushes early;
- `GPU.sync`, explicitly — useful when timing a batch;
- shutdown.

A buffer whose Ruby object is collected while a queued dispatch still references it
is kept until that batch has run, then freed. `rfft` benefits without changes: its
dispatches are one submit.

`GPU.sync_mode = :eager` restores a submit and a wait after every dispatch — the
behaviour this library had before batching, kept so the two can be measured
against each other (`GPU.sync_mode` reads it back; the default is `:deferred`).

| Apple M5, 100-run mean | `a * 2 + 1 - 3 + 4` (4 dispatches) | `power_spectrum` |
|---|---|---|
| 1,024 elements, eager (4 / 12 waits) | 0.95 ms | 2.69 ms |
| 1,024 elements, deferred (1 wait) | 0.25 ms | 0.29 ms |
| 1,048,576 elements, eager | 2.33 ms | 7.13 ms |
| 1,048,576 elements, deferred | 2.12 ms | 2.74 ms |

At 1M elements the four passes over memory dominate, and batching alone cannot
remove those — that is what fusing the expression into one shader is for
([mruby-gpu-kernel](https://github.com/yujiteshima/mruby-gpu-kernel): 0.35 ms).

Add-on gems can put their own pipelines into the same batch through
`gpu_rt_dispatch()` in mruby-gpu-runtime's `include/gpu_runtime.h`, and read a
`GPU::NArray` passed in from Ruby with `gpu_rt_buffer_get()`.

### Known limits and failures

- **Power-of-two FFT sizes:** `#rfft` without `axis:` requires a 1-D `SFloat` of
  power-of-two length `>= 2`; `#fft2` and `#ifft2` require 2-D `[rows, cols]` with
  power-of-two extents (`>= 1`); axis transforms (`#fft(axis:)`, `#ifft(axis:)`,
  `#rfft(axis:)`, `#irfft(axis:, n:)`) require a power-of-two extent (`>= 1`)
  along `axis` (other axes may be any size). Non-power-of-two lengths raise
  `GPU::ShapeError`.
- **`GPU::SComplex` limited to 1D–3D:** `mruby-gpu-runtime` sets
  `GPU_CORE_MAX_DIMS = 4`, and `GPU::SComplex` stores `(re, im)` in the final
  buffer dimension, so complex arrays (and axis FFTs producing them) support 1 to
  3 dimensions only. `sum`, `mean`, `max`, `min`, `argmax`, `argmin`, `reshape`,
  `[]`, `[]=`, `fill`, and `seq` are not defined on `GPU::SComplex`.
- **Integer division and wrap rules:** `+`, `-`, `*`, unary `-`, and integer
  conversions wrap around (low bits / two's complement). `/` is floor integer
  division (rounds toward negative infinity), division by zero returns `0`,
  `-2147483648 / -1` wraps to `-2147483648`, and integer scalars outside 32 bits
  raise `RangeError`. Float-to-integer writes and casts truncate toward zero,
  saturate, and map NaN to `0`. Integer `#sum(axis:)` returns `Int32` (wraps at
  32 bits); whole-array `#sum` returns an exact Integer.
- **Storage buffer size (`maxStorageBufferRange`) and dispatch limits:**
  `gpu_core_buffer_create()` in `mruby-gpu-runtime` enforces the device's
  `maxStorageBufferRange` (Vulkan guarantees at least 128 MiB; largest buffer is
  rounded down to a multiple of 4 bytes) and rejects larger allocations with
  `GPU_CORE_ARGUMENT` (`ArgumentError`). One operation is one dispatch, covering
  256 elements per workgroup up to the device's `maxComputeWorkGroupCount` —
  `GPU.info[:max_workgroups] * 256` elements (about 16.7M where that limit is
  65535), or four / two times as many elements for `UInt8` / `UInt16` outputs.
  Larger arrays raise rather than leaving the answer up to the driver.
- **Single-threaded context:** both `mruby-gpu-runtime`'s core (`gpu_core.h`) and
  this gem's core (`gpu_narray_core.h`) assume everything runs on one thread.
- **Float32 precision:** `GPU::SFloat` and `GPU::SComplex` are IEEE 754 float32
  (no `float64` / `complex128`). `fftfreq`, `rfftfreq`, window functions, and FFT
  twiddle factors are computed in double precision on the host and stored as
  float32. Axis `#sum` accumulates in float32; whole-array `#sum` and `#mean`
  accumulate in double precision. Documented tolerance is `1e-5` relative to
  reference RMS for `fft2` 256 × 256 and `1e-6` for complex arithmetic.
- **API gaps:** scalar must be on the right (`a * 2`, not `2 * a`); no
  `keepdims`, multi-axis tuple reductions, stepped slices, fancy/boolean
  indexing, `.npz`, or `mmap`.

Failed Vulkan calls raise `GPU::Error` or one of its subclasses
(`GPU::DeviceError`, `GPU::OutOfMemoryError`, `GPU::UnsupportedError`,
`GPU::CompileError`) with the operation, the call and the `VkResult`; the
classes are mruby-gpu-runtime's. Arrays that do not fit each other or the
operation raise `GPU::ShapeError`, which is an `ArgumentError`.
A shader the driver rejects raises `GPU::CompileError` (or the class its
`VkResult` calls for) when an operation needs it, and says that this is a device or
driver limitation: the shaders are built into mruby, so there is nothing to build.

## Roadmap

- **FFT growth**: the radix-2 transform above is in place, in one, two, and
  along any axis of 1D–3D arrays, forward and inverse. Next: a real-input
  packing that halves the work, and non-power-of-two lengths.
  [VkFFT](https://github.com/DTolm/VkFFT) was considered instead of writing this by hand
  and rejected for now: its Vulkan backend generates kernels at run time and so needs
  **glslang as a runtime dependency**, which would break the "only link dependency is the
  Vulkan loader" rule. It stays an option if the hand-written transform runs out of road.
- **L2 — kernel DSL**: turn a Ruby block into a compute shader by tracing operator
  overloads → GLSL → SPIR-V, so `na.map { |x| x * 2 + sin(x) }` runs on the GPU.
- **L1 growth**: more element-wise ops (`sqrt`/`exp`/`sin`, `angle`), complex
  reductions/slicing/`reshape`, reductions over several axes at once and
  `keepdims`, scalar-on-left coercion.
- **Backends**: a CUDA backend for Jetson behind the same mruby API.

Out of scope for now: dense linear algebra (GEMM/SVD/eigen) — Vulkan has no cuBLAS-class
library, so it isn't worth the effort yet.

## Relationship to mruby-gpu

[mruby-gpu](https://github.com/yujiteshima/mruby-gpu) is the predecessor: a Vulkan
compute mrbgem (plus camera / face detection / display) for the Pi. This project lifts
its proven Vulkan core (context init, host-visible buffers with a GC finalizer, generic
compute dispatch) and builds a Numo-like numeric array on top, dropping the
image/ML-specific parts. That core has since moved to
[mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime), so that other GPU
gems can share it.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for how to build,
test, and submit changes (the build needs a Vulkan loader; changing a shader needs
`glslangValidator` 16.6.0), and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.

## License

MIT © 2026 Yuji Teshima
