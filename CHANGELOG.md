# Changelog

All notable changes to `mruby-gpu-narray` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-24

Minor feature release adding element-wise math, comparisons and `GPU.where`,
left-hand scalar `#coerce`, extended and multi-axis reductions with `keepdims:`,
`GPU::SComplex#angle`, tiled float32 `matmul`, reproducible Philox GPU RNG, and
parallel primitives (`cumsum`, `cumprod`, `sort`, `argsort`, `median`,
`histogram`) across the plain-C core, mruby, and Spinel bindings.

### Added

- **Element-wise math, comparisons, `GPU.where`, and left-hand scalar `#coerce`**
  ([#48](https://github.com/yujiteshima/mruby-gpu-narray/pull/48), `42dcab9`):
  `sin`, `cos`, `sqrt`, `exp`, and `log` on real arrays (promoting to
  `GPU::SFloat`) and real `abs` (preserving input dtype; `SComplex#abs`
  unchanged); element-wise comparisons `eq`, `ne`, `lt`/`<`, `le`/`<=`,
  `gt`/`>`, and `ge`/`>=` returning `GPU::UInt8` 0/1 masks with broadcasting,
  mixed real dtypes, scalars, and IEEE-754 `NaN` semantics (leaving Ruby
  `==`/`!=` as object identity); `GPU.where(cond, a, b)` with 3-way
  broadcasting; and left-hand scalar `#coerce` via `GPU::CoercedScalar` across
  real dtypes and `GPU::SComplex` in mruby and Spinel.
- **Extended reductions, `keepdims:`, multi-axis reductions, and `GPU::SComplex#angle`**
  ([#49](https://github.com/yujiteshima/mruby-gpu-narray/pull/49), `33d4df2`):
  `#prod` (exact 64-bit integer product over all elements, 32-bit `Int32` along
  axis(es), `SFloat` for float32), `#ptp` (`max - min`), and two-pass centered
  `#var` and `#std` with `ddof:`; `keepdims:` across `sum`, `mean`, `max`,
  `min`, `prod`, `ptp`, `var`, `std`, `argmax`, and `argmin`; multi-axis
  `axis: [...]` (including negative, unsorted, and empty `[]`) across `sum`,
  `mean`, `max`, `min`, `prod`, `ptp`, `var`, and `std`; and
  `GPU::SComplex#angle` (`atan2(im, re)`) in core, mruby, and Spinel
  (`GPU_NA_API_VERSION` `0.8`).
- **Tiled float32 `matmul` and reproducible Philox-4x32-10 GPU RNG**
  ([#50](https://github.com/yujiteshima/mruby-gpu-narray/pull/50), `7be8047`):
  16×16 shared-memory tiled float32 `matmul` (`#matmul` / `GPU.matmul`) for
  2-D `[M, K] × [K, N]`, batched 3-D `[B, M, K] × [B, K, N]`, and batch
  broadcasting (`B == 1`, 3-D × 2-D, 2-D × 3-D) with workgroup chunking; and
  counter-based Philox-4x32-10 PRNG (`rand` and `rand_norm` on `GPU` and
  `GPU::SFloat`) with reproducible 64-bit `seed:` and Box-Muller standard
  normal output in core, mruby, and Spinel (`GPU_NA_API_VERSION` `0.9`).
- **GPU parallel primitives: `cumsum`, `cumprod`, `sort`, `argsort`, `median`, and `histogram`**
  ([#51](https://github.com/yujiteshima/mruby-gpu-narray/pull/51), `4bef030`):
  hierarchical multi-level inclusive prefix scans `#cumsum(axis: nil)` and
  `#cumprod(axis: nil)`; stable index-paired hybrid local/global bitonic
  `#sort(axis: -1)` and `#argsort(axis: -1)` (arbitrary non-power-of-two
  lengths, ties preserving original index order, `NaN` sorted last);
  `#median(axis: nil, keepdims: false)`; and workgroup-privatized
  `#histogram(bins: 10, range: nil)` / `GPU.histogram` returning
  `[counts, edges]` across all four real dtypes in core, mruby, and Spinel
  (`GPU_NA_API_VERSION` `0.10`).

### Changed

- **Package version bumped to `0.4.0`** in `mrbgem.rake`, `spin.toml`, and
  `test/spinel/spin.toml` (core API `GPU_NA_API_VERSION` is `0.10`).

## [0.3.0] - 2026-12-20

Release of the Ruby Association Grant 2026 work on `mruby-gpu-narray`: runtime
split, embedded SPIR-V shaders, integer dtypes, multi-dimensional arrays,
complex arithmetic, 2-D and axis FFTs, axis reductions, slice assignment,
`frombuffer`, `.npy` I/O, V3D optimizations, and Spinel packaging.

### Added

- **Integer dtypes, 1D–4D shapes, broadcasting, slicing, and `cast`**
  ([#26](https://github.com/yujiteshima/mruby-gpu-narray/pull/26)):
  `GPU::UInt8`, `GPU::UInt16`, and `GPU::Int32` alongside `GPU::SFloat`
  (packed 32-bit storage requiring no optional `storage_8bit` feature);
  1 to 4 dimensions with NumPy-style broadcasting, `#reshape` (including `-1`
  and `nil`), slicing (`#[]` with `Range`, `Integer`, and `true`), `#cast` /
  `#cast_to`, integer wrap/floor-division rules, and `docs/numpy-mapping.md`.
- **Complex arrays, 2-D FFT, and `fftfreq`**
  ([#28](https://github.com/yujiteshima/mruby-gpu-narray/pull/28)):
  `GPU::SComplex` (1 to 3 dimensions, backed by a float32 buffer of shape
  `S + [2]` tagged with `GPU_NA_TAG_COMPLEX`), `#fft2`, `#ifft2`,
  `SComplex#real`, and `GPU.fftfreq` / `GPU::SFloat.fftfreq`.
- **NumPy `.npy` file I/O**
  ([#33](https://github.com/yujiteshima/mruby-gpu-narray/pull/33),
  [#42](https://github.com/yujiteshima/mruby-gpu-narray/pull/42)):
  `#save_npy` (format v1.0, atomic replace for regular files),
  `GPU::NArray.load_npy` / typed `load_npy` (v1.0/v2.0/v3.0, little-endian C
  order, all five dtypes), and `GPU::NpyError` in plain C (`src/core/npy.c`),
  available in both mruby and Spinel.
- **Vulkan feature probe and device table**
  ([#34](https://github.com/yujiteshima/mruby-gpu-narray/pull/34)):
  `tools/vulkan_features.rb`, `tools/vulkan_features.sh`,
  `.github/workflows/vulkan-features.yml`, and recorded outputs in
  `docs/devices/` for Raspberry Pi 5, Apple M6, and lavapipe (x86_64 and
  aarch64).
- **Spinel package and twin test suite**
  ([#36](https://github.com/yujiteshima/mruby-gpu-narray/pull/36)):
  `spin.toml`, `gpu_narray.rb` binding over `src/core/` via `ffi_func`,
  `test/spinel/` (8 twin programs run under both `spin test` and mruby, plus
  `binding_test.rb`), and CI execution with and without `GPU_CORE_GC_STRESS=1`.
- **Complex arithmetic, `conj`, `imag`, and `abs`**
  ([#38](https://github.com/yujiteshima/mruby-gpu-narray/pull/38)):
  `+`, `-`, `*`, `/` between complex arrays, real arrays (any dtype), and
  scalars (no FMA for complex multiply, Smith's division, hypot `abs`),
  `#conj` / `#conjugate`, `#imag`, and `#abs` in the core, mruby, and Spinel.
- **`argmax`, `argmin`, `unravel_index`, and axis reductions**
  ([#39](https://github.com/yujiteshima/mruby-gpu-narray/pull/39)):
  `#argmax`, `#argmin`, `GPU.unravel_index`, and `axis:` support on `#sum`,
  `#mean`, `#max`, `#min`, `#argmax`, and `#argmin` (core, mruby, and Spinel).
- **Axis FFT, inverse FFT, `fftshift`, `rfftfreq`, and window functions**
  ([#40](https://github.com/yujiteshima/mruby-gpu-narray/pull/40)):
  `#fft(axis:)`, `#ifft(axis:)`, `#rfft(axis:)`, `#irfft(axis:, n:)` for
  1D–3D arrays; `#fftshift(axes:)` and `#ifftshift(axes:)` for all dtypes and
  `GPU::SComplex`; `GPU.rfftfreq`; and `GPU.hanning` / `hann`, `GPU.hamming`,
  and `GPU.blackman` (also on `GPU::SFloat`) in core, mruby, and Spinel.
- **3-D array coverage, slice assignment (`[]=`), and `frombuffer`**
  ([#41](https://github.com/yujiteshima/mruby-gpu-narray/pull/41)):
  end-to-end 3-D tests, `#[]=` for 1D–4D real arrays (scalar, broadcastable
  real `GPU::NArray`, or nested `Array`, safe self-aliasing), and
  `.frombuffer(bytes, count: -1, offset: 0)` for all dtypes including
  `GPU::SComplex` (embedded NULs supported) in core, mruby, and Spinel.

### Changed

- **Split Vulkan runtime into `mruby-gpu-runtime`**
  ([#21](https://github.com/yujiteshima/mruby-gpu-narray/pull/21),
  [#23](https://github.com/yujiteshima/mruby-gpu-narray/pull/23),
  [#24](https://github.com/yujiteshima/mruby-gpu-narray/pull/24),
  [#37](https://github.com/yujiteshima/mruby-gpu-narray/pull/37)):
  depends on `mruby-gpu-runtime` using only its public C API (`gpu_runtime.h`)
  and core header (`src/core/gpu_core.h`, refreshed to `mruby-gpu-runtime`
  `c62e7b5` and checked by `.github/workflows/header-copies.yml`); raises the
  runtime's `GPU::Error` hierarchy (`DeviceError`, `OutOfMemoryError`,
  `UnsupportedError`, `CompileError`) and `GPU::ShapeError`.
- **Embedded SPIR-V compute shaders**
  ([#25](https://github.com/yujiteshima/mruby-gpu-narray/pull/25)):
  precompiled headers in `src/core/shader/*_spv.h` (built by `make -C shader`
  with `glslang` 16.6.0) are compiled directly into the binary; builds no
  longer require `glslangValidator` and programs read no shader files at run
  time. `GPU.init(dir)` still accepts a directory argument for compatibility
  and ignores it with a warning.
- **Plain-C core separation**
  ([#35](https://github.com/yujiteshima/mruby-gpu-narray/pull/35)):
  operations moved into `src/core/` (`gpu_narray_core.h`) with no mruby
  headers, verified by the standalone C build job in CI (`gcc` and `clang`).
- **Package version bumped to `0.3.0`** in `mrbgem.rake`, `spin.toml`, and
  `test/spinel/spin.toml`.

### Performance

- **Specialized element-wise pipelines for V3D**
  ([#30](https://github.com/yujiteshima/mruby-gpu-narray/pull/30)):
  fixes operation, input dtypes, and indexing layout via SPIR-V specialization
  constants at pipeline creation time instead of branching on push constants.
  On Raspberry Pi 5 (V3D 7.1.10.2, Mesa 25.2.8), `a * 2 + 1 - 3 + 4` on
  1,048,576 float32 went from 36.80 ms (one general shader) to 6.82 ms
  (matching the float32-only `0.2.0` baseline of 6.80 ms).
- **Memory-order, two-pass-per-dispatch FFT**
  ([#31](https://github.com/yujiteshima/mruby-gpu-narray/pull/31)):
  runs butterflies in memory order and combines two passes per dispatch
  (`fft_stage4`), halving 256 × 256 `fft2` / `ifft2` from 17 to 9 dispatches.
  On Raspberry Pi 5 (V3D 7.1.10.2, Mesa 25.2.8), `fft2` 256 × 256 dropped from
  37.6 ms to 1.56 ms (`(img.fft2 * mask).ifft2.real`: 78.2 ms → 6.01 ms); on
  Apple M6 (MoltenVK), 0.25 ms → 0.08 ms (chain: 0.55 ms → 0.20 ms).

## [0.2.0] - 2026-11-21

Baseline tag for the Ruby Association Grant 2026 project.

### Added

- Radix-2 `#rfft`, `#magnitude`, and `#power_spectrum` on Vulkan compute
  ([#2](https://github.com/yujiteshima/mruby-gpu-narray/pull/2)).
- Deferred command-buffer batching with `GPU.pending`, `GPU.sync`, and
  `GPU.sync_mode` (`:deferred` / `:eager`)
  ([#4](https://github.com/yujiteshima/mruby-gpu-narray/pull/4)).
- GitHub Actions CI running tests on Mesa lavapipe
  ([#5](https://github.com/yujiteshima/mruby-gpu-narray/pull/5)).
- Pull request template linking GitHub and Linear issues
  ([#7](https://github.com/yujiteshima/mruby-gpu-narray/pull/7)).

### Fixed

- Check every Vulkan result instead of continuing past failures
  ([#3](https://github.com/yujiteshima/mruby-gpu-narray/pull/3)).

### Changed

- Version bumped to `0.2.0` and contributing guide updated
  ([#22](https://github.com/yujiteshima/mruby-gpu-narray/pull/22)).

## [0.1.0] - 2026-07-04

Initial L1 foundation release.

### Added

- Vulkan compute core, shaders, and `mrbgem.rake` with build-time GLSL→SPIR-V
  compilation.
- 1-D `GPU::SFloat` (`GPU::NArray`): construction, host transfer, element-wise
  and scalar arithmetic, `#sum`, `#mean`.
- Preference for a non-CPU Vulkan physical device.
- Example (`examples/narray_basics.rb`), 28-test suite (`test/narray_test.rb`),
  and README documenting verification on Raspberry Pi 5 (V3D 7.1.10.2) and
  macOS (MoltenVK).
