# Contributing to mruby-gpu-narray

Thanks for your interest! This is an **mrbgem** that computes on the GPU via
**Vulkan Compute**, so building it needs a Vulkan loader. A shader compiler is
needed only to change a shader. This guide covers how to build, test, and
contribute.

## Requirements

- **mruby 3.x** — you build this gem *inside* an mruby checkout (there is no
  standalone build).
- A **C compiler** (gcc or clang).
- **Vulkan loader + headers** (`libvulkan`, `vulkan/vulkan.h`)
  - Debian / Ubuntu / Raspberry Pi OS: `sudo apt install libvulkan-dev`
  - macOS: `brew install vulkan-loader vulkan-headers molten-vk`
- **glslangValidator 16.6.0** (from `glslang`), only if you change a shader:
  see [Changing a shader](#changing-a-shader). Building the gem does not need it.
- A **Vulkan compute-capable device** at runtime:
  - Raspberry Pi 5 (VideoCore VII / Mesa V3DV) — the primary target
  - macOS (Apple GPU via MoltenVK; portability is auto-detected)
  - any desktop GPU, or **lavapipe** (software Vulkan) for headless / CI

## Building & running

Add the gem to an mruby `build_config.rb`:

```ruby
MRuby::Build.new do |conf|
  conf.toolchain :gcc          # use :clang on macOS
  conf.gembox 'default'
  conf.gem '/path/to/mruby-gpu-narray'

  # macOS only (Homebrew Vulkan) — omit these two lines on Linux / Pi:
  # conf.cc.include_paths     << '/opt/homebrew/include'
  # conf.linker.library_paths << '/opt/homebrew/lib'

  conf.enable_test
end
```

Build and run:

```sh
cd /path/to/mruby
MRUBY_CONFIG=/path/to/build_config.rb rake
./build/host/bin/mruby /path/to/mruby-gpu-narray/test/narray_test.rb      # expect: ALL TESTS PASSED
./build/host/bin/mruby /path/to/mruby-gpu-narray/examples/narray_basics.rb
```

The compute shaders are built into the binary as SPIR-V. It is committed, as
C headers in `src/core/shader/`, so the build runs no shader compiler and the binary
reads no shader file: it still runs after it is moved to another directory.

## Changing a shader

The GLSL sources are `shader/*.comp`. After editing one, or adding one, write
the headers again and commit the `.comp` and its header together:

```sh
make -C shader     # shader/*.comp -> src/core/shader/<name>_spv.h
```

- Use **glslang 16.6.0** (`glslangValidator --version` prints
  `Glslang Version: 11:16.6.0`). glslang writes its version into every header,
  and CI makes the headers again with exactly that version
  (`GLSLANG_VERSION` in `.github/workflows/ci.yml`) and fails if they differ
  from the commit. Homebrew's `glslang` is 16.6.0 at the time of writing;
  Khronos publishes builds for Linux, macOS and Windows with the
  [16.6.0 release](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0).
  Debian's and Ubuntu's `glslang-tools` are other versions.
- To move to another glslang version, change `GLSLANG_VERSION` and
  `GLSLANG_SHA256` in `.github/workflows/ci.yml`, run `make -C shader` with
  that version, and commit the workflow and every header in one commit.
- Until the header is written again, the build keeps using the old shader.
- A new shader also needs a rule in `shader/Makefile`, an entry in
  `src/core/gpu_narray_pipelines.c` (its `#include`, its layout and its name)
  and one in `PipeId` in `src/core/gpu_narray_core_internal.h`.
- A shader can have several builds, each with a `-D` define and a header of
  its own: `elementwise.comp` has one per output dtype, and `sum.comp` has
  `sum` and `sum_int`. `shader/Makefile` lists them.
- `elementwise.comp` reads its operation and the dtypes of its inputs from
  specialization constants (`layout(constant_id = N)`), and
  `src/core/gpu_narray_pipelines.c` makes one pipeline for each combination in
  use by writing the values into a copy of the module. The `constant_id`
  numbers are the indices of `ElementwiseVariant.spec` in
  `src/core/gpu_narray_core_internal.h`: change them together. Do not move such a choice into a push constant: an `if` on a
  push constant is paid for by every element
  ([#27](https://github.com/yujiteshima/mruby-gpu-narray/issues/27)).

## Tests

`test/narray_test.rb` uses known-value assertions (there is no CPU-backend
parity yet). Please add cases there for any behavior you change or add, and make
sure it prints `ALL TESTS PASSED` before opening a PR. Run it from the gem's
root: it reads `test/fixtures/fft_numpy.txt`, NumPy's results for the FFT tests, and
the `.npy` files in `test/fixtures/npy/`, and it writes `test/tmp_written.npy` and
deletes it.

That fixture is written by `tools/fft_reference.py`. To change it, make a NumPy
environment inside the tree (it is not committed), and commit the new fixture:

```sh
python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy
tools/.venv/bin/python tools/fft_reference.py
```

The `.npy` tests read `test/fixtures/npy/`: files that NumPy wrote, some to load and
some (`bad_*.npy`) to reject. `tools/npy_fixtures.py` writes them, with the same
environment:

```sh
tools/.venv/bin/python tools/npy_fixtures.py
```

The test script compares what `save_npy` writes with those files, byte for byte, since
CI has no NumPy. To have NumPy itself load files written by the gem, after a change
to `src/core/npy.c`:

```sh
mkdir -p /tmp/npy && mruby tools/npy_write.rb /tmp/npy
tools/.venv/bin/python tools/npy_fixtures.py --check /tmp/npy    # expect: ALL FILES LOADED
```

The arrays are written out three times, in `tools/npy_fixtures.py`,
`tools/npy_write.rb` and `test/narray_test.rb`: change them together.

## Core and binding

The C is laid out in two layers, so that it can also be compiled without mruby, as
mruby-gpu-runtime's is (its `docs/spinel.md`):

- the **core**, `src/core/`, in plain C, which includes no mruby header (and so not
  `gpu_runtime.h` either). `gpu_narray_core.h` is its interface. It works on the
  runtime's core (`gpu_core.h`), takes and returns C types and buffers, and reports
  an error as a value: `gpu_core_fail()` records a kind and a message and returns -1,
  and a function that returns a buffer returns NULL. `src/core/gpu_core.h` is a copy
  of the runtime's, which `.github/workflows/header-copies.yml` compares with the
  runtime's main: take it again when the runtime's changes. The .npy format,
  `npy.h` and `npy.c`, is part of the core, with its own errors (a status and a
  message). CI builds the core alone (the "Build the core alone" job of `ci.yml`).
- the **binding for mruby**, `src/gpu_narray.c` and `src/gpu_narray_npy.c`, which
  parses arguments, wraps buffers in classes, defines the methods and raises the
  core's errors with `gpu_mrb_raise_last()`. Before a call of the core that may
  create a buffer it calls `gpu_mrb_collect_for()`, so that a GC that the runtime's
  core starts for device memory runs on this mrb_state.
- the **binding for Spinel**, `gpu_narray.rb` at the root, which does the same in
  Ruby over the core's functions (`ffi_func`), and raises the core's errors with
  `GPU.raise_last`. `spin.toml` makes the repository a spin package, which compiles
  `src/core/` and not `src/*.c` (README.md, "The Spinel form"). The rules for it
  are at the top of the file.

Both bindings define the same methods, with the same checks and messages, and
both load `mrblib/gpu_narray.rb`. A change to what one binding does goes into the
other in the same pull request. The programs in `test/spinel/` run the binding for
Spinel with `spin test`, and most of them run under mruby too, where they must
print the same bytes ([test/spinel/README.md](test/spinel/README.md)); CI runs
both.

A complex array is a float32 buffer whose tag has the core's `GPU_NA_TAG_COMPLEX`, so
a buffer says everything about its array, and the binding chooses the class of a
result from it.

Because `mrb_raise` unwinds, whatever a core hands out that has to be released must
be given to the GC before anything can raise: the binding wraps a buffer that the core
returns at once. `npy_open` returns an open file, and the binding keeps it in a data
object, made before the file is opened, whose free function closes it.

## Error handling

This gem does not call Vulkan itself. Its core reaches buffers, pipelines and
dispatches through mruby-gpu-runtime's core (`gpu_core.h`, the `gpu_core_`
functions), and its binding through the runtime's C API (`gpu_runtime.h`, the
`gpu_rt_` functions). The runtime checks every Vulkan result: a failed call
records an error of a kind, which `gpu_mrb_raise_last()` raises as `GPU::Error` or
a subclass, instead of leaving an unusable handle behind. In the core, report a
failure with `gpu_core_fail()` and the kind of the class it should raise; a shape
mismatch is `GPU_CORE_SHAPE`. In the binding, take a class from
`gpu_rt_error_class`; a shape mismatch is `GPU_RT_ERROR_SHAPE`. Please keep it that
way, and add what is missing to the runtime rather than including `vulkan.h`
here.

Because `mrb_raise` unwinds, anything already allocated has to be released
*before* a call that can raise. In the binding, wrap a buffer that the core returns
with `gpu_rt_buffer_wrap` at once, so the GC owns it whatever raises next. In the
core, a call that fails gives back what it made before it returns the error.

## Reporting issues

GPU behavior is environment-specific, so please include:

- Device / driver — paste `GPU.info` output, or `vulkaninfo --summary`
- OS and version, and the board (e.g. Raspberry Pi 5)
- mruby version
- the failing script, with expected vs. actual output

## Pull requests

- Keep the **only link dependency `libvulkan`** — please don't add new external
  libraries to `mrbgem.rake`.
- Match the surrounding style (C: the existing `src/*.c` and `src/core/*.c`;
  Ruby: `mrblib`).
- Add or update tests and keep `test/narray_test.rb` green, and `spin test` in
  `test/spinel/` too when a change reaches the binding for Spinel or what it calls.
- One focused change per PR. In the description, say **what you verified and on
  which device** (e.g. "tested on Raspberry Pi 5 / V3D and macOS / MoltenVK").

## Scope (current)

`v0.1.0` is the **L1 foundation**: FP32, 1-D `GPU::SFloat`, element-wise and
scalar arithmetic, and `sum` / `mean`. `v0.2.0`, the baseline for the Ruby
Association Grant 2026 work, adds a radix-2 `#rfft` with its spectral helpers,
records dispatches into one batch and submits it when a result is read, checks
every Vulkan result, and runs the tests on lavapipe in CI. `v0.3.0` builds on
`mruby-gpu-runtime`, embeds the shaders as committed SPIR-V headers, moves
operations into a plain-C core with a Spinel package, and adds integer dtypes,
1D–4D shapes (1D–3D complex), `cast`, `reshape`, slicing and slice assignment
(`[]` / `[]=`), `frombuffer`, complex arrays and arithmetic, `fft2` / `ifft2`,
axis FFTs (`fft` / `ifft` / `rfft` / `irfft`), `fftshift` / `ifftshift`,
`fftfreq` / `rfftfreq`, window functions, `argmax` / `argmin` /
`unravel_index` and axis reductions, `.npy` I/O, and V3D optimizations.
`v0.4.0` (pending tag) adds element-wise math (`sin`/`cos`/`sqrt`/`exp`/`log`/
`abs`), comparisons and `GPU.where`, left-hand scalar `#coerce`, `var` / `std` /
`prod` / `ptp`, `keepdims:` and multi-axis reductions, `SComplex#angle`, tiled
float32 `matmul`, Philox-4x32-10 GPU RNG (`rand`, `rand_norm`), and parallel
primitives (`cumsum`, `cumprod`, stable `sort` / `argsort`, `median`,
`histogram`). Matrix factorizations (SVD / eigen) remain intentionally **out of
scope on Vulkan** (see the README roadmap for why). If you're unsure whether a
change fits, please open an issue first.

## License

By contributing, you agree that your contributions are licensed under the
**MIT License** (see [LICENSE](LICENSE)).
