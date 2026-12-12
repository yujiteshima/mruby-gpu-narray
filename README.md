# mruby-gpu-narray

[![CI](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml/badge.svg)](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml)

> **Numo-like N-dimensional array for mruby, computed on the GPU via Vulkan Compute.**
> The code you prototype with is the code you deploy to the edge — no Python→C++ rewrite.

🚧 **Work in progress** — an early but working GPU array library for mruby
(float32 and three integer dtypes, one to four dimensions). Built on the Vulkan compute core of
[mruby-gpu](https://github.com/yujiteshima/mruby-gpu).

```ruby
a = GPU::SFloat.new(1024).seq   # like Numo::SFloat.new(1024).seq
b = a * 2 + 1                    # runs on the GPU (no host copy)
b.to_a                           # only now is data copied back to the host
b.sum                            # GPU reduction -> Float

frame = GPU::UInt8.new(480, 640)                      # a camera frame, [height, width]
img   = GPU::SFloat.cast(frame[112...368, 192...448]) # crop + cast: two dispatches, shape [256, 256]
f     = GPU::SFloat.new(256).seq
grid  = f.reshape(1, 256) + f.reshape(256, 1)         # broadcast to [256, 256]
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
| Construct | `.new(480, 640)`, `.zeros(…)`, `.ones(…)`, `.cast(nested_array)`, `GPU::UInt8[[1, 2], [3, 4]]` |
| Convert | `GPU::SFloat.cast(narray)`, `#cast_to(GPU::SFloat)` |
| Initialize | `#seq(start=0, step=1)`, `#fill(v)` |
| Element-wise (array ⊗ array) | `+  -  *  /`, broadcast by NumPy's rules |
| Scalar (array ⊗ number) | `+  -  *  /`, unary `-@` |
| Shape | `#reshape(2, 3)`, `#[]` with a Range, an Integer or `true` per dimension |
| Reduction | `#sum`, `#mean` |
| Spectral | `SFloat#rfft` → `GPU::SComplex`; `#magnitude(k)`, `#power_spectrum(k)` (one dimension) |
| Host transfer | `#to_a` (nested), `#head(k)`, `a[i, j]` |
| Metadata | `#size` / `#length`, `#shape`, `#ndim` |
| Device | `GPU.info` (device, API version, backend, `:max_workgroups`) and `GPU.device_name`, from [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime); `GPU.init` (optional) |

Data lives in a `VkBuffer` the whole time; the only host copies happen in `#to_a`,
`#head`, `#inspect` and an element read `a[i, j]`. Arithmetic, cast, reshape, slicing,
reduction and the FFT are Vulkan compute dispatches.

```ruby
sig  = GPU::SFloat.cast(samples)   # samples.size must be a power of two
bins = sig.power_spectrum          # rfft + |X|^2 on the GPU -> n/2 bins
bins.to_a                          # only now does anything reach the host
```

### Verified on

- **Raspberry Pi 5** — VideoCore VII, Mesa V3DV (`V3D 7.1.10.2`, Vulkan 1.3): the 28
  array tests pass.
- **macOS** — Apple M-series GPU via MoltenVK: the 28 array tests pass (development host).

The same source runs on both; the only difference is the Homebrew include/lib paths in
`build_config.rb` on macOS.

The FFT (`#rfft` and the spectral helpers) is newer. The full 44-test suite passes on
**Mesa lavapipe** (software Vulkan), and the transform is checked against a reference DFT,
but it has **not yet been run on Pi 5 / V3D or on a discrete GPU**. Reports from real
hardware are welcome (see
[#1](https://github.com/yujiteshima/mruby-gpu-narray/issues/1)).

Scalar arithmetic is supported with the **array on the left** (`a * 2`). The reverse
(`2 * a`) raises `TypeError` — full numeric coercion is future work (see Roadmap).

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
```

A nested Array must be rectangular (`GPU::ShapeError` otherwise; Numo fills the gaps
with 0) and hold Integers and Floats. `GPU::NArray` and `GPU::SComplex` cannot be constructed.

### Host transfer

`to_a` gives nested Arrays, one level per dimension, as in Numo. `head(k)` gives the
first `k` elements in row-major order as a flat Array. `seq` and `fill` write in
row-major order. Integer arrays give Integers, and `sum` of an integer array is an
exact Integer; `mean` is always a Float.

A value written from Ruby into an integer array (`cast`, `[]`, `fill`, `seq`) follows
the same rules as arithmetic and cast below: an Integer wraps around, and a Float is
truncated toward zero and saturated. Numo wraps an Integer too; NumPy 2 raises
`OverflowError` for one that does not fit.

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

The scalar goes on the right: `a * 2`, not `2 * a` (`TypeError`).

These are Numo's results, except for the Float scalar. `Int32` with `SFloat` gives
`SFloat`, as in Numo, where NumPy gives float64: integers above 2<sup>24</sup> lose
their low bits.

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
`RangeError` for it. When every index is an Integer the result is the element, and
reading it waits for the batch like `to_a`. Ranges with a step, index arrays and
assignment to a slice are not supported yet.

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

### What stays one-dimensional

`rfft` works on a one-dimensional `SFloat` and raises `GPU::ShapeError` on anything
else, saying that `fft2` comes later. `GPU::SComplex`, its result, is unchanged: one
dimension, and without `reshape`, `[]` and `cast_to`. `sum` and `mean` reduce over
every element; reductions along an axis are not there yet.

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
- mruby 3.x.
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
headers (`src/shader/*_spv.h`, written from `shader/*.comp` by `make -C shader`),
so the build runs no shader compiler, and the program reads no shader file. A
built `mruby` keeps working after it is moved to another directory, and does not
need the gem's source tree.

`GPU.init` is optional: the first GPU operation starts the device and creates the
pipelines of `sum` and the FFT. Call `GPU.init` to do that at a time of your choosing.
The pipeline of an element-wise operation is created the first time the operation runs
on its dtypes (see [How it works](#how-it-works)), so to have those ready too, run the
operations once on small arrays. Up to 0.2.0,
`GPU.init(dir)` loaded the shaders from the `.spv` files in `dir`; the argument is
still accepted, but it is ignored, with a warning on stderr.

Try it:

```sh
./build/host/bin/mruby /path/to/mruby-gpu-narray/examples/narray_basics.rb
./build/host/bin/mruby /path/to/mruby-gpu-narray/examples/fft_spectrum.rb
./build/host/bin/mruby /path/to/mruby-gpu-narray/test/narray_test.rb   # ALL TESTS PASSED
```

## How it works

```
GPU::SFloat, UInt8, ... (mruby)             mrblib/gpu_narray.rb  (mean, inspect, zeros/ones/[])
   │  a * 2 + 1
   ▼
src/gpu_narray.c    dtypes and shapes; picks a pipeline; keeps results on the GPU
   ▼
mruby-gpu-runtime   dispatch_pipeline(): descriptor set → recorded into one command buffer, + barrier
                    gpu_flush():         submit → fence, once per batch, when a result is read
   ▼
shader/*.comp       elementwise (one build per output dtype, and one pipeline per
                    operation and dtypes in use) / sum / sum_int
                    fft_bitrev / fft_stage / cmag            (GLSL → SPIR-V,
                    built into the binary from src/shader/*_spv.h)
   ▼
Vulkan driver → GPU (VideoCore VII on the Pi, or Metal via MoltenVK on macOS)
```

One shader, `shader/elementwise.comp`, does every element-wise operation: `+ - * /`
between arrays and with a scalar, and the copies behind `cast`, `reshape` and slicing.
It is built four times, once per output dtype (`-DOUT_F32`, `-DOUT_I32`, `-DOUT_U16`,
`-DOUT_U8` in `shader/Makefile`), and each build gives one committed header. A mixed
operation such as `UInt8 + SFloat` is still one dispatch. Each dispatch is labelled
with its operation (`add`, `sub`, `mul`, `div`, `neg`, `cast`, `reshape`, `slice`,
`sum`), which is what `GPU.profile` shows.

What a dispatch does is in two places:

- **Fixed in the pipeline**, as specialization constants of the shader: the operation,
  the dtypes of the two inputs, whether the right operand is a scalar, and how an
  output element finds its inputs. `src/gpu_pipelines.c` writes the values into a
  copy of the module and makes a pipeline of it, the first time a program uses that
  combination; the pipeline is kept until mruby closes. The driver compiles one
  operation on known dtypes, with no test left in it.
- **Push constants**, 64 bytes of the 128 that Vulkan guarantees: the element count,
  the scalar, and the output's shape with the steps of each input along it, which is
  what broadcasting and slicing are. `a * 2` and `a * 3` share a pipeline, and so do
  two slices of different sizes.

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

The price is that a pipeline is made at the first use of each combination, not all at
the start. On the Raspberry Pi 5 that takes 2 to 8 ms the first time the machine sees
the combination (3.5 ms on average over 24 of them) and 0.3 ms once Mesa's shader
cache has it; on the Apple M6, 6.5 ms. `GPU.init` got shorter by what it no longer
creates (127 ms to 68 ms on a Pi without the cache). The 24 pipelines added 1.6 MB to
the process on the Pi. An operation in a loop pays once.

`sum` is a two-level reduction: each workgroup reduces 256 elements in shared memory
to one partial, and the host adds the partials: floats in double precision, and
integers as 64-bit partials, so an integer sum is exact.

`rfft` is a radix-2 Cooley–Tukey transform, `1 + log2(n)` dispatches over one complex
buffer of `2n` floats (interleaved re/im, wrapped as `GPU::SComplex`):

1. `fft_bitrev` widens the real input to complex and permutes it into bit-reversed
   order, so the butterflies afterwards run in natural order and in place.
2. `fft_stage` runs once per pass with a doubling half-size `h = 1, 2, … n/2`. Each
   invocation owns one butterfly, and a pass's pairs partition `[0, n)` exactly — so
   the in-place writes don't race, and the memory barrier recorded after each pass
   orders it before the next.
3. `cmag` reduces the spectrum to a real `GPU::SFloat` of magnitudes or powers.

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

- reading a result (`to_a`, `head`, `sum`, `mean`, `inspect`, …);
- a host write (`seq`, `fill`) to a buffer that a queued dispatch reads or writes —
  a buffer the batch never touched is written at once;
- the descriptor pool running dry (256 dispatches), which just flushes early;
- `GPU.sync`, explicitly — useful when timing a batch;
- shutdown.

A buffer whose Ruby object is collected while a queued dispatch still references it
is kept until that batch has run, then freed. `rfft` benefits without changes: its
`1 + log2(n)` passes are one submit.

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

### Limits and failures

One operation is one dispatch, covering 256 elements per workgroup up to the
device's `maxComputeWorkGroupCount` — `GPU.info[:max_workgroups] * 256`
elements, about 16.7M where that limit is 65535. (A dispatch that writes `UInt8`
or `UInt16` covers 256 words per workgroup, four or two times as many elements.) Larger arrays raise rather
than leaving the answer up to the driver.

Failed Vulkan calls raise `GPU::Error` or one of its subclasses
(`GPU::DeviceError`, `GPU::OutOfMemoryError`, `GPU::UnsupportedError`,
`GPU::CompileError`) with the operation, the call and the `VkResult`; the
classes are mruby-gpu-runtime's. Arrays that do not fit each other or the
operation raise `GPU::ShapeError`, which is an `ArgumentError`.
A shader the driver rejects raises `GPU::CompileError` (or the class its
`VkResult` calls for) when an operation needs it, and says that this is a device or
driver limitation: the shaders are built into mruby, so there is nothing to build.

## Roadmap

- **FFT growth**: the radix-2 transform above is in place. Next: an inverse transform,
  batching the `log2(n)` passes into one command buffer instead of one submit each, a
  real-input packing that halves the work, and non-power-of-two lengths.
  [VkFFT](https://github.com/DTolm/VkFFT) was considered instead of writing this by hand
  and rejected for now: its Vulkan backend generates kernels at run time and so needs
  **glslang as a runtime dependency**, which would break the "only link dependency is the
  Vulkan loader" rule. It stays an option if the hand-written transform runs out of road.
- **L2 — kernel DSL**: turn a Ruby block into a compute shader by tracing operator
  overloads → GLSL → SPIR-V, so `na.map { |x| x * 2 + sin(x) }` runs on the GPU.
- **L1 growth**: `fft2` and two-dimensional complex arrays, assignment to slices,
  reductions along an axis, more element-wise ops (`sqrt`/`exp`/`sin`), `min`/`max`,
  scalar-on-left coercion.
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
