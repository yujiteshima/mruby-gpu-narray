# NumPy / CuPy mapping

What to write in mruby-gpu-narray for a NumPy or CuPy call. CuPy mirrors NumPy, so its
column differs only in the module name (`cp` for `import cupy as cp`, `np` for
`import numpy as np`). The Notes say where the result differs. The rules behind them
are in the README, under [Dtypes and shapes](../README.md#dtypes-and-shapes).

Each issue that adds an API adds its rows here.

## Dtypes

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `np.float32` | `cp.float32` | `GPU::SFloat` | |
| `np.uint8` | `cp.uint8` | `GPU::UInt8` | |
| `np.uint16` | `cp.uint16` | `GPU::UInt16` | |
| `np.int32` | `cp.int32` | `GPU::Int32` | |
| `a.dtype` | `a.dtype` | `a.class` | The class is the dtype, as in Numo. |

## Creating arrays

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `np.empty((480, 640), np.float32)` | `cp.empty((480, 640), cp.float32)` | `GPU::SFloat.new(480, 640)` | Contents are undefined. `.new([480, 640])` also works. 1 to 4 dimensions. |
| `np.zeros((3, 4), np.int32)` | `cp.zeros((3, 4), cp.int32)` | `GPU::Int32.zeros(3, 4)` | |
| `np.ones((3, 4), np.uint8)` | `cp.ones((3, 4), cp.uint8)` | `GPU::UInt8.ones(3, 4)` | |
| `np.array([[1, 2], [3, 4]], np.uint8)` | `cp.array([[1, 2], [3, 4]], cp.uint8)` | `GPU::UInt8.cast([[1, 2], [3, 4]])` or `GPU::UInt8[[1, 2], [3, 4]]` | An Integer that does not fit wraps around (NumPy 2 raises `OverflowError`). A Float in an integer array is truncated and saturated. |
| `np.arange(n, dtype=np.float32)` | `cp.arange(n, dtype=cp.float32)` | `GPU::SFloat.new(n).seq` | `seq(start, step)`; on a shape of several dimensions it counts in row-major order. |
| `np.full((2, 3), 7, np.uint8)` | `cp.full((2, 3), 7, cp.uint8)` | `GPU::UInt8.new(2, 3).fill(7)` | |
| `np.frombuffer(b, np.float32, count=-1, offset=0)` | `cp.frombuffer(b, cp.float32, ...)` | `GPU::SFloat.frombuffer(b, count: -1, offset: 0)` | Copies bytes from a binary `String` in host byte order (not a view). Works on every dtype, including `GPU::SComplex` (8 bytes per element). Embedded NULs supported in both mruby and Spinel. `offset` is an arbitrary byte offset; with `count: -1` the remaining length must be divisible by the element size. |
| `rng.random((m, n), dtype=np.float32)` | `cp.random.rand(m, n, dtype=cp.float32)` | `GPU::SFloat.rand(m, n, seed: 42)` or `GPU.rand(m, n, seed: 42)` | Counter-based Philox-4x32-10 GPU PRNG in `[0.0, 1.0)` (24-bit precision, never `1.0`). Deterministic for a given 64-bit Integer `seed:` across devices and mruby/Spinel; fresh seed per call when `seed:` is omitted (`nil`). |
| `rng.standard_normal((m, n), dtype=np.float32)` | `cp.random.standard_normal((m, n), dtype=cp.float32)` | `GPU::SFloat.rand_norm(m, n, seed: 42)` or `GPU.rand_norm(m, n, seed: 42)` | Standard normal `N(0, 1)` via Box-Muller on Philox-4x32-10 (`GPU::SFloat`, strictly finite). Same `seed:` semantics as `rand`. |

## Converting

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `a.astype(np.float32)` | `a.astype(cp.float32)` | `GPU::SFloat.cast(a)` or `a.cast_to(GPU::SFloat)` | One dispatch. Always a copy. |
| `a.astype(np.uint8)` from integers | the same | `GPU::UInt8.cast(a)` | Keeps the low bits, as NumPy does: 300 becomes 44. |
| `a.astype(np.uint8)` from floats | the same | `GPU::UInt8.cast(a)` | Truncates toward zero, saturates to the range, NaN becomes 0: 300.7 becomes 255. NumPy leaves a value that does not fit to the C compiler; `np.clip(a, 0, 255).astype(np.uint8)` gives the same as this gem, except for NaN. |
| `a.tolist()` | `a.tolist()` (`a.get()` copies to the host) | `a.to_a` | Nested Arrays. Integer arrays give Integers. |
| `a.flat[:k].tolist()` | the same | `a.head(k)` | |
| `a[i, j].item()` | the same | `a[i, j]` | Read on the host; waits for the batch. |

## Files

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `np.save("a.npy", a)` | `cp.save("a.npy", a)` | `a.save_npy("a.npy")` | Format version 1.0, the same bytes as NumPy writes. Returns `a`. Written to a new file that then replaces the old one, so a failed save leaves what was there; NumPy writes in place. The path is used as given; NumPy adds `.npy` when it is missing. |
| `np.load("a.npy")` | `cp.load("a.npy")` | `GPU::NArray.load_npy("a.npy")` | The class follows the file: `float32`, `uint8`, `uint16`, `int32` or `complex64`. Little-endian, C order, 1 to 4 dimensions (1 to 3 for `complex64`); also `=f4` and Fortran order of a single line of elements, which are the same bytes. The path can be a pipe. Anything else raises `GPU::NpyError` (NumPy: `ValueError`, or `FileNotFoundError`). |
| `np.load("a.npy")`, checking `a.dtype == np.float32` | the same with `cp` | `GPU::SFloat.load_npy("a.npy")` | `TypeError` when the file holds another dtype. Nothing is converted. |
| `np.load("a.npy").astype(np.float32)` | the same with `cp` | `GPU::SFloat.cast(GPU::NArray.load_npy("a.npy"))` | For a file of a real dtype. `cast` does not take a `GPU::SComplex`; use `#real`. |
| `np.save("z.npy", z)` for `complex64` `z` | `cp.save("z.npy", z)` | `z.save_npy("z.npy")` | A `GPU::SComplex` of shape S is `complex64` of shape S in the file, and back. |
| `np.save("a.npy", a.astype(np.float32))` | the same with `cp` | (what to write in Python for a file to load here) | NumPy's defaults, `float64` and `int64`, are not dtypes of this gem. |
| `np.savez`, `np.load` of `.npz`, `np.load(mmap_mode=...)`, `np.savetxt` | the same with `cp` | not yet | |

## Shape

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `a.shape` | `a.shape` | `a.shape` | An Array, outermost first. |
| `a.ndim` | `a.ndim` | `a.ndim` | |
| `a.size` | `a.size` | `a.size`, `a.length` | The number of elements. |
| `a.reshape(2, 3)` | `a.reshape(2, 3)` | `a.reshape(2, 3)` | A copy on the GPU; NumPy returns a view. `GPU::ShapeError` when the size does not match. |
| `a.reshape(2, -1)` | `a.reshape(2, -1)` | `a.reshape(2, -1)` or `a.reshape(2, nil)` | |
| `a.ravel()` | `a.ravel()` | `a.reshape(a.size)` | |

## Slicing

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `img[112:368, 192:448]` | the same | `img[112...368, 192...448]` | A copy on the GPU, one dispatch; NumPy returns a view. A range past the end raises `RangeError`; NumPy clips it. |
| `a[2:, :3]` | the same | `a[2.., ...3]` | |
| `a[-2:, :]` | the same | `a[-2.., true]` | `true` is the whole dimension. |
| `a[3, :]`, `a[3]` | the same | `a[3, true]` | One index per dimension is required. An Integer drops its dimension. |
| `a[:, 3]` | the same | `a[true, 3]` | |
| `a[::2]`, `a[[0, 2]]`, `a[mask]` | the same | not yet | |
| `a[1:3] = x` | the same | `a[1...3] = x` | Works on 1D–4D real arrays with the same indices as `[]`. `x` may be a scalar (`Integer`/`Float`), a broadcast-compatible real `GPU::NArray`, or a nested `Array` (converted to `a`'s dtype: ints wrap, floats truncate and saturate, NaN → 0). Single-element `a[i, j] = v` requires a scalar. Writes through a host mapping (waits for the batch). Zero-element slices are no-ops; `a[true, true] = a` is safe. `GPU::SComplex` raises `NoMethodError` / `TypeError`. |
| 3-D arrays `(d, h, w)` | the same | `GPU::SFloat.new(d, h, w)` (1D–4D real, 1D–3D complex) | Creation, `shape`/`ndim`/`size`, `to_a`, `reshape`, `[]`, `[]=`, arithmetic/broadcasting, reductions (`axis: 0, 1, 2, -1, ...`), `fft`/`ifft`/`rfft`/`irfft(axis:)`, `fftshift`/`ifftshift`, and `.npy` work on 3-D arrays. `GPU::SComplex` stops at 3-D because `GPU_CORE_MAX_DIMS` is 4 and `(re, im)` occupies the last buffer dimension. |

## Arithmetic

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `a + b`, `a - b`, `a * b` | the same | `a + b`, `a - b`, `a * b` | Broadcast by NumPy's rules, up to 4 dimensions. Integers wrap around. `GPU::ShapeError` when the shapes do not fit (NumPy: `ValueError`). |
| `a / b` (floats) | the same | `a / b` | |
| `a // b` (integers) | the same | `a / b` | Rounds toward negative infinity. Division by zero gives 0, as in NumPy, without a warning. On integer arrays `/` is integer division, as in Ruby; NumPy's `/` gives floats. |
| `a * 2`, `2 * a`, `1 + a`, `1.0 - a`, `1.0 / a` | the same | `a * 2`, `2 * a`, `1 + a`, `1.0 - a`, `1.0 / a` | Scalars work on either side via `#coerce` (real and complex). An Integer keeps an integer array's dtype. |
| `a * 0.5`, `0.5 * a` (integer `a`) | the same | `a * 0.5`, `0.5 * a` | `SFloat`; NumPy gives float64. |
| `-a` | `-a` | `-a` | Wraps around on unsigned dtypes, as in NumPy. |
| `u8 + u16`, `u8 + i32`, `u16 + i32` | the same | the same | `UInt16`, `Int32`, `Int32`, as in NumPy. |
| `i32 + f32` | the same | `i32 + f32` | `SFloat`; NumPy gives float64. |
| `f.reshape(1, 256) + f.reshape(256, 1)` | the same | `f.reshape(1, 256) + f.reshape(256, 1)` | Shape `[256, 256]`. |
| `np.sin(a)`, `np.cos(a)`, `np.sqrt(a)`, `np.exp(a)`, `np.log(a)` | `cp.sin(a)`, ... | `a.sin`, `a.cos`, `a.sqrt`, `a.exp`, `a.log` | On any real array; returns `GPU::SFloat` of the same shape (float32). Matches NumPy on IEEE-754 special values (`NaN`, `±Inf`, `±0.0`). |
| `np.abs(a)` | `cp.abs(a)` | `a.abs` | Keeps the dtype of a real array (`SFloat`, `Int32` with `INT32_MIN` wrap, `UInt8`, `UInt16`); returns `GPU::SFloat` (`hypot`) on `GPU::SComplex`. |
| `a == b`, `a != b` | the same | `a.eq(b)`, `a.ne(b)` | Returns `GPU::UInt8` (`0`/`1`), broadcast across real arrays or scalars. Ruby `==`/`!=` remain object equality so `Array`/`Hash` do not break. |
| `a < b`, `a <= b`, `a > b`, `a >= b` | the same | `a < b`, `a <= b`, `a > b`, `a >= b` (or `lt`/`le`/`gt`/`ge`) | Returns `GPU::UInt8` (`0`/`1`), broadcast across real arrays or right-hand scalars (left-hand `1 < a` works in mruby; put the array on the left `a > 1` for Spinel). IEEE-754 `NaN` semantics. |
| `np.where(cond, a, b)` | `cp.where(cond, a, b)` | `GPU.where(cond, a, b)` | 3-way NumPy broadcasting across real `cond`, `a`, `b`; `a` and `b` may be real arrays or scalars (`Integer`/`Float`). Non-zero (and `NaN`) is truthy. |
| `a @ b`, `np.matmul(a, b)` | `a @ b`, `cp.matmul(a, b)` | `a.matmul(b)` or `GPU.matmul(a, b)` | Shared-memory 16×16 tiled float32 matrix multiplication: 2-D `[M, K] × [K, N]` and batched 3-D `[B, M, K] × [B, K, N]` (with `B == 1` and 2-D/3-D batch broadcasting). `GPU::SFloat` only (`TypeError` for other dtypes); `K == 0` returns zeros. |

## Reductions

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `a.sum()` | `a.sum()` | `a.sum` | Over every element. A Float for `SFloat`; an exact Integer for the integer dtypes. |
| `a.mean()` | `a.mean()` | `a.mean` | A Float. |
| `a.max()`, `a.min()` | the same | `a.max`, `a.min` | A Float for `SFloat`, an Integer for the integer dtypes. NaN if there is one. Of `-0.0` and `0.0`, `max` gives `0.0` and `min` `-0.0`, as NumPy on arm64. An empty array raises `GPU::ShapeError`, where NumPy raises `ValueError`. |
| `np.argmax(a)`, `a.argmin()` | the same | `a.argmax`, `a.argmin` | An Integer, the index in the flat array. The first of equal values, and the first NaN if there is one. An empty array raises `GPU::ShapeError` (NumPy: `ValueError`). |
| `a.sum(axis=0)` | the same | `a.sum(axis: 0)` | `axis` is a keyword only. An array without that axis, and a number for a one-dimensional `a`. Integers give `Int32`, which wraps around at 32 bits, where NumPy gives int64 (uint64 for unsigned). 0 along an empty axis. |
| `a.mean(axis=1)` | the same | `a.mean(axis: 1)` | `SFloat`, where NumPy gives float64 for integers: the sum (exact for integers) times 1 / n as a float32. NaN along an empty axis, without NumPy's warning. |
| `a.max(axis=0)`, `a.min(axis=0)` | the same | `a.max(axis: 0)`, `a.min(axis: 0)` | The class of `a`. |
| `a.prod(axis=...)` | the same | `a.prod(axis: ..., keepdims: ...)` | Over every element: exact 64-bit Integer for integers, Float for `SFloat`. Along axis(es): `Int32` for integers (wraps at 32 bits), `SFloat` for `SFloat`. 1 (`1.0`) for empty. |
| `np.ptp(a, axis=...)` | `cp.ptp(a, axis=...)` | `a.ptp(axis: ..., keepdims: ...)` | `max - min`. Keeps the class of `a`. Empty raises `GPU::ShapeError` (NumPy: `ValueError`). |
| `a.var(axis=..., ddof=0, keepdims=False)` | the same | `a.var(axis: nil, ddof: 0, keepdims: false)` | Two-pass centered variance (`Float` scalar or `GPU::SFloat`). Returns `NaN` when empty or `count - ddof <= 0` without warning. |
| `a.std(axis=..., ddof=0, keepdims=False)` | the same | `a.std(axis: nil, ddof: 0, keepdims: false)` | `sqrt(var)`. `Float` scalar or `GPU::SFloat`. |
| `a.sum(axis=(0, 1))`, `keepdims=True` | the same | `a.sum(axis: [0, 1], keepdims: true)` | Multi-axis `axis: [...]` and `keepdims: true` work across `sum`, `mean`, `max`, `min`, `prod`, `ptp`, `var`, `std`. `argmax` and `argmin` support `keepdims: true` (single axis or `nil`). |
| `np.median(a, axis=..., keepdims=...)` | `cp.median(a, ...)` | `a.median(axis: nil, keepdims: false)` | GPU sort-based median (`Float` scalar or `GPU::SFloat`). Propagates `NaN`; empty returns `NaN` without warning. |
| `np.cumsum(a, axis=...)`, `np.cumprod(a, axis=...)` | `cp.cumsum`, `cp.cumprod` | `a.cumsum(axis: nil)`, `a.cumprod(axis: nil)` | Hierarchical GPU inclusive prefix scan on any length (including non-power-of-two). `axis: nil` flattens to 1-D; integer `axis:` keeps shape. Returns `SFloat` for `SFloat` and `Int32` (32-bit wrapping) for integers. |
| `np.sort(a, axis=-1)`, `np.argsort(a, axis=-1, kind='stable')` | `cp.sort`, `cp.argsort` | `a.sort(axis: -1)`, `a.argsort(axis: -1)` | Stable hybrid local/global GPU bitonic sort on any length (including non-power-of-two). Ties preserve original index order; `NaN` sorts to the end. `sort` keeps `a.class`; `argsort` returns `GPU::Int32`. `axis: nil` flattens to 1-D. |
| `np.histogram(a, bins=10, range=None)` | `cp.histogram(a, ...)` | `a.histogram(bins: 10, range: nil)` or `GPU.histogram(a, ...)` | Returns `[counts, edges]` (`[GPU::Int32 [bins], GPU::SFloat [bins + 1]]`). Matches NumPy half-open/closed-last-bin boundaries, `NaN`/OOB exclusion, equal-range `±0.5` expansion, and empty-array `[0, 1]` range. |
| `np.argmax(a, axis=1)`, `a.argmin(axis=1)` | the same | `a.argmax(axis: 1, keepdims: false)`, `a.argmin(axis: 1, keepdims: false)` | `Int32`, where NumPy gives int64. |
| `a.sum(axis=-1)` | the same | `a.sum(axis: -1)` | Counts from the last axis. An axis out of bounds raises `IndexError` (NumPy's `AxisError` is one too). |
| `np.unravel_index(i, a.shape)` | `cp.unravel_index(i, a.shape)` | `GPU.unravel_index(i, a.shape)` | An Array of Integers, where NumPy gives a tuple; for an Array of indices, nested or not, one Array per dimension. On the host. An index out of bounds raises `IndexError` (NumPy: `ValueError`). |
| `np.unravel_index(np.argmax(r), r.shape)` | the same with `cp` | `GPU.unravel_index(r.argmax, r.shape)` | The peak of Example 2. |
| `z.sum()`, `z.max()`, `np.argmax(z)` (complex `z`) | the same | not yet | Reduce `z.real`, `z.imag` or `z.abs`. |
| `a.sum(dtype=...)`, `np.nanmax` | the same | not yet | |

## Spectral

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `np.fft.fft(x)` for real `x` | `cp.fft.fft(x)` | `x.rfft` | One-dimensional `SFloat` of a power-of-two length, at least 2. Returns all `n` bins as a `GPU::SComplex`, where `np.fft.rfft` returns `n/2 + 1`. |
| `np.abs(np.fft.fft(x))[:k]` | the same with `cp` | `x.rfft.magnitude(k)` | `k` defaults to `n / 2`. |
| `np.abs(np.fft.fft(x))[:k] ** 2` | the same with `cp` | `x.power_spectrum(k)` | |
| `np.fft.fft2(img)` | `cp.fft.fft2(img)` | `img.fft2` | A real (`SFloat`) or complex `[rows, cols]` array with power-of-two extents; any other shape raises `GPU::ShapeError`. The full spectrum, not scaled, as a `GPU::SComplex`. Within 1e-5 of NumPy relative to the RMS of the spectrum (README, "Tolerance"). No `s`, `axes` or `norm`. |
| `np.fft.ifft2(spec)` | `cp.fft.ifft2(spec)` | `spec.ifft2` | Scaled by 1 / (rows · cols), as in NumPy. Returns a `GPU::SComplex`, also for a real input. |
| `np.fft.ifft2(np.fft.fft2(img) * mask).real` | the same with `cp` | `(img.fft2 * mask).ifft2.real` | Example 1. 20 dispatches in one batch for 256 × 256. |
| `np.fft.fftfreq(n, d)` | `cp.fft.fftfreq(n, d)` | `GPU.fftfreq(n, d)` or `GPU::SFloat.fftfreq(n, d)` | A `GPU::SFloat`: float32, where NumPy gives float64. `d` defaults to 1.0. |
| `np.fft.fftfreq(256).reshape(256, 1)` | the same with `cp` | `GPU.fftfreq(256).reshape(256, 1)` | |
| `np.fft.fft(x, axis=k)` for real `x` | `cp.fft.fft(x, axis=k)` | `x.rfft(axis: k)` | 1D to 3D `SFloat`, power-of-two extent `>= 1` along `axis` (other extents may be any size). Returns all `n` bins as a `GPU::SComplex` of the same shape. Negative `axis` counts from the end; out of bounds raises `IndexError`. |
| `np.fft.fft(x, axis=-1)` | `cp.fft.fft(x, axis=-1)` | `x.fft(axis: -1)` | 1D to 3D `SFloat` or `SComplex`, power-of-two extent `>= 1` along `axis`. Unscaled `GPU::SComplex` of the same shape. |
| `np.fft.ifft(x, axis=-1)` | `cp.fft.ifft(x, axis=-1)` | `x.ifft(axis: -1)` | 1D to 3D `SFloat` or `SComplex`, power-of-two extent `>= 1` along `axis`. Scaled by `1 / len`, returning `GPU::SComplex`. |
| `np.fft.ifft(spec, axis=-1).real` | `cp.fft.ifft(spec, axis=-1).real` | `spec.irfft(axis: -1, n: nil)` | Inverse of the full `n`-bin `rfft` (returns `GPU::SFloat` of the same shape). When `n` is given, it must match the extent along `axis` (`GPU::ShapeError` otherwise); `n < 1` raises `ArgumentError`. |
| `np.fft.fftshift(x, axes=...)` | `cp.fft.fftshift(x, axes=...)` | `x.fftshift(axes: nil)` | Any dtype (`SFloat`, `UInt8`, `UInt16`, `Int32`) and `SComplex`, 1D to 4D (1D to 3D for `SComplex`). Even and odd lengths match NumPy. `axes` may be `nil`, an Integer, or an Array of Integers. |
| `np.fft.ifftshift(x, axes=...)` | `cp.fft.ifftshift(x, axes=...)` | `x.ifftshift(axes: nil)` | Inverse of `fftshift`, matching NumPy for even and odd lengths. |
| `np.fft.rfftfreq(n, d)` | `cp.fft.rfftfreq(n, d)` | `GPU.rfftfreq(n, d)` or `GPU::SFloat.rfftfreq(n, d)` | A `GPU::SFloat` of length `n / 2 + 1` (float32; NumPy gives float64). `d` defaults to `1.0`. |
| `np.hanning(m)` | `cp.hanning(m)` | `GPU.hanning(m)`, `GPU.hann(m)` (or on `GPU::SFloat`) | A `GPU::SFloat` of length `m` (float32; NumPy gives float64). `m == 0` is empty, `m == 1` is `[1.0]`, `m < 0` raises `ArgumentError` (NumPy returns empty). |
| `np.hamming(m)` | `cp.hamming(m)` | `GPU.hamming(m)` or `GPU::SFloat.hamming(m)` | Same shape, dtype, and `m` rules as `hanning`. |
| `np.blackman(m)` | `cp.blackman(m)` | `GPU.blackman(m)` or `GPU::SFloat.blackman(m)` | Same shape, dtype, and `m` rules as `hanning`. |
| `np.fft.rfft2` | `cp.fft.rfft2` | not yet | |

## Complex arrays

| NumPy | CuPy | mruby-gpu-narray | Notes |
|---|---|---|---|
| `np.complex64` | `cp.complex64` | `GPU::SComplex` | 1 to 3 dimensions. The buffer is float32 of shape S + `[2]`. |
| `np.array([[1+2j, 3-4j]], np.complex64)` | `cp.array(...)` | `GPU::SComplex.cast([[[1, 2], [3, -4]]])` | Each element as `[re, im]`. |
| `z.tolist()` | `z.tolist()` | `z.to_a` | `[re, im]` pairs, nested like the shape. |
| `z.shape`, `z.ndim`, `z.size` | the same | `z.shape`, `z.ndim`, `z.size` | Count complex elements. |
| `z.real`, `z.imag` | `z.real`, `z.imag` | `z.real`, `z.imag` | An `SFloat`; a copy on the GPU, where NumPy returns a view. |
| `z * mask`, `mask * z` (real `mask`) | the same | `z * mask`, `mask * z` | Broadcast as against a real array of `z`'s shape. Both parts are scaled: NumPy's value, but for an infinite or NaN part and the sign of a part that comes out 0 (README, "Complex arrays and FFT"). |
| `z * 2.0`, `z / 2.0`, `-z` | the same | the same | |
| `z + w`, `z - w`, `z * w`, `z / w` (both complex) | the same | the same | Broadcast. NumPy's algorithms: no fused multiply-add, Smith's division. A divisor of 0 + 0i gives NumPy's infinities and NaNs. |
| `z + 1`, `1 + z`, `1.0 - z`, `1.0 / z`, `z + x`, `x - z`, `z / x`, `x / z` (real `x`) | the same | the same | `x` counts as (x, 0), as in NumPy. An integer array gives an `SComplex`, where NumPy gives complex128 for int32. Scalars work on either side via `#coerce`. |
| `np.conj(z)`, `z.conj()`, `z.conjugate()` | the same | `z.conj`, `z.conjugate` | An `SComplex` of `z`'s class. |
| `np.abs(z)` | `cp.abs(z)` | `z.abs` | An `SFloat` of `z`'s shape: hypot, so no overflow or underflow on the way. For a one-dimensional spectrum, `magnitude(k)` and `power_spectrum(k)` give the first `k` bins. |
| `np.angle(z)` | `cp.angle(z)` | `z.angle` | An `SFloat` of `z`'s shape: phase `atan2(im, re)` in `[−π, π]` (radians), matching NumPy on `±0`, `±Inf`, and `NaN`. |
| `np.conj(x)`, `x.imag` (real `x`) | the same | not yet | `conj` and `imag` are `SComplex`'s; `abs` works on both real and complex arrays. |
