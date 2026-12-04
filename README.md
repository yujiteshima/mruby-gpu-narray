# mruby-gpu-narray

[![CI](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml/badge.svg)](https://github.com/yujiteshima/mruby-gpu-narray/actions/workflows/ci.yml)

> **Numo-like N-dimensional array for mruby, computed on the GPU via Vulkan Compute.**
> The code you prototype with is the code you deploy to the edge — no Python→C++ rewrite.

🚧 **Work in progress** — an early but working GPU array library for mruby
(FP32, 1-D today; N-dimensional planned). Built on the Vulkan compute core of
[mruby-gpu](https://github.com/yujiteshima/mruby-gpu).

```ruby
a = GPU::SFloat.new(1024).seq   # like Numo::SFloat.new(1024).seq
b = a * 2 + 1                    # runs on the GPU (no host copy)
b.to_a                           # only now is data copied back to the host
b.sum                            # GPU reduction -> Float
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

This is the **L1 (array foundation)** layer, FP32 and 1-D, plus the first DSP piece
built on it:

| Area | API |
|---|---|
| Construct | `GPU::SFloat.new(n)`, `.cast(array)`, `GPU::SFloat[…]`, `.zeros(n)`, `.ones(n)` |
| Initialize | `#seq(start=0, step=1)`, `#fill(v)` |
| Element-wise (array ⊗ array) | `+  -  *  /` |
| Scalar (array ⊗ number) | `+  -  *  /`, unary `-@` |
| Reduction | `#sum`, `#mean` |
| Spectral | `#rfft` → `GPU::SComplex`; `#magnitude(k)`, `#power_spectrum(k)` |
| Host transfer | `#to_a`, `#head(k)` |
| Metadata | `#size` / `#length`, `#shape`, `#ndim` |
| Device | `GPU.info` (device, API version, backend, `:max_workgroups`) and `GPU.device_name`, from [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime); `GPU.init` (optional) |

Data lives in a `VkBuffer` the whole time; the only host copies happen in `#to_a` /
`#head`. Arithmetic, reduction and the FFT are Vulkan compute dispatches.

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
pipelines. Call `GPU.init` to do that at a time of your choosing. Up to 0.2.0,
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
GPU::SFloat (mruby)                         mrblib/gpu_narray.rb  (shape, mean, inspect, zeros/ones/[])
   │  a * 2 + 1
   ▼
src/gpu_narray.c    dtype methods; picks a pipeline; keeps results on the GPU
   ▼
mruby-gpu-runtime   dispatch_pipeline(): descriptor set → recorded into one command buffer, + barrier
                    gpu_flush():         submit → fence, once per batch, when a result is read
   ▼
shader/*.comp       add / sub / mul / div / scale / adds / sum
                    fft_bitrev / fft_stage / cmag            (GLSL → SPIR-V,
                    built into the binary from src/shader/*_spv.h)
   ▼
Vulkan driver → GPU (VideoCore VII on the Pi, or Metal via MoltenVK on macOS)
```

`sum` is a two-level reduction: each workgroup reduces 256 elements in shared memory
to one partial, and the host adds the partials in double precision.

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
elements, about 16.7M where that limit is 65535. Larger arrays raise rather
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
- **L1 growth**: 2-D + minimal broadcast, more element-wise ops (`sqrt`/`exp`/`sin`),
  `min`/`max`, scalar-on-left coercion.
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
