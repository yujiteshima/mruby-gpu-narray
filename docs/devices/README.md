# Vulkan features of the target devices

The profiler (timestamp queries), 8-bit camera frames (8-bit storage), faster
reductions (subgroups) and memory reporting (`VK_EXT_memory_budget`) rely on optional
Vulkan features. This page records which of them each target device offers, what
mruby-gpu-runtime makes of them, and what the gems do where one is missing
([#9](https://github.com/yujiteshima/mruby-gpu-narray/issues/9)). It will move to
mruby-gpu-runtime, with the tools that make it.

In short: every device recorded so far has all four features, and the runtime reports
each of them as usable. They differ in the details. V3D's subgroups have no `arithmetic` or
`clustered` operations, so no `subgroupAdd`. Only the Apple M6 reports a memory budget
smaller than its heap. MoltenVK reports Vulkan 1.1 to the runtime.

Each device has a folder with the raw output its rows come from:

- `vulkaninfo.txt`: the text output of `vulkaninfo` on the device, as it is;
- `probe.txt`: what [`tools/vulkan_features.rb`](../../tools/vulkan_features.rb)
  printed there, on the gems' own runtime;
- `system.txt`: the date, the system, and the versions of the Vulkan loader,
  glslangValidator, mruby and the gems.

[How a row is recorded](#how-a-row-is-recorded) gives the steps, so that a device can be
added the same way.

## Devices

| Device | Driver | Vulkan | System | Recorded (UTC) |
|---|---|---|---|---|
| [Raspberry Pi 5](raspberry-pi-5/): V3D 7.1.10.2 | V3DV Mesa (Mesa 25.2.8-0ubuntu0.24.04.2) | 1.3.318 | Ubuntu 24.04.4 LTS, Linux 6.8.0-1068-raspi, aarch64 | 2026-12-12 |
| [Apple M6](apple-m6/) | MoltenVK (1.4.2) | 1.4.357 | macOS 27.2.1, Darwin 27.2.0, arm64 | 2026-12-12 |
| [lavapipe on x86_64](lavapipe-x86_64/): llvmpipe (LLVM 20.1.2, 256 bits) | llvmpipe (Mesa 25.2.8-0ubuntu0.24.04.5 (LLVM 20.1.2)) | 1.4.318 | Ubuntu 24.04.5 LTS, Linux 7.0.0-1020-azure, x86_64: CI's `ubuntu-24.04` runner | 2026-12-12 |
| [lavapipe on aarch64](lavapipe-aarch64/): llvmpipe (LLVM 20.1.2, 128 bits) | llvmpipe (Mesa 25.2.8-0ubuntu0.24.04.5 (LLVM 20.1.2)) | 1.4.318 | Ubuntu 24.04.5 LTS, Linux 7.0.0-1020-azure, aarch64: CI's `ubuntu-24.04-arm` runner | 2026-12-12 |
| Jetson AGX Orin | not recorded yet | | | |
| GeForce GTX 1080 Ti | not recorded yet | | | |

Driver is `driverName (driverInfo)` and Vulkan is the device's `apiVersion`, from
vulkaninfo. lavapipe is Mesa's Vulkan driver on the CPU, as CI installs it
(`mesa-vulkan-drivers` 25.2.8-0ubuntu0.24.04.5 on both runners). Its device name says
how wide the vectors are that LLVM gives it: 256 bits on the x86_64 runner and 128 on
the aarch64 one.

## What each device offers

From vulkaninfo, for the device the runtime uses and the queue family it uses:

| Device | `timestampComputeAndGraphics` | `timestampPeriod` (ns) | `timestampValidBits` | `storageBuffer8BitAccess` | Subgroup size | Subgroup operations | `VK_EXT_memory_budget` |
|---|---|---|---|---|---|---|---|
| [Raspberry Pi 5](raspberry-pi-5/) | true | 1 | 64 | true | 16 | basic, vote, ballot, shuffle, shuffle_relative, quad | yes |
| [Apple M6](apple-m6/) | true | 1 | 64 | true | 32 (4 to 32) | basic, vote, arithmetic, ballot, shuffle, shuffle_relative, clustered, quad, rotate, rotate_clustered | yes |
| [lavapipe on x86_64](lavapipe-x86_64/) | true | 1 | 64 | true | 8 | basic, vote, arithmetic, ballot, shuffle, shuffle_relative, clustered, quad | yes |
| [lavapipe on aarch64](lavapipe-aarch64/) | true | 1 | 64 | true | 4 | basic, vote, arithmetic, ballot, shuffle, shuffle_relative, clustered, quad | yes |

- `timestampValidBits` is that of the queue family the runtime uses, the first one with
  `QUEUE_COMPUTE_BIT`. With 0 there are no timestamps on it, whatever
  `timestampComputeAndGraphics` says; the runtime does not read
  `timestampComputeAndGraphics`.
- Subgroup size is `subgroupSize`. Where `minSubgroupSize` and `maxSubgroupSize`
  differ, so that a pipeline may ask for another size (subgroup size control, core in
  Vulkan 1.3), they follow in parentheses. On lavapipe it is the vector width over 32
  bits, so the same CI test runs with subgroups of 8 on one runner and 4 on the other.
- Subgroup operations are `subgroupSupportedOperations`. On every device here compute
  is one of `subgroupSupportedStages`, so they are all available to compute shaders. A
  reduction with `subgroupAdd` needs `arithmetic`.

## What the runtime reports

From `tools/vulkan_features.rb`, run on the device:

| Device | `GPU.info[:api_version]` | `storage_8bit` | `timestamp_query` | `subgroups` | `memory_budget` | `GPU.memory[:heap_bytes]` | `GPU.profile` clock |
|---|---|---|---|---|---|---|---|
| [Raspberry Pi 5](raspberry-pi-5/) | 1.3.318 | true | true | true | true | 987 MiB (size) | gpu |
| [Apple M6](apple-m6/) | 1.1.357 | true | true | true | true | 24.96 GiB (budget) | gpu |
| [lavapipe on x86_64](lavapipe-x86_64/) | 1.4.318 | true | true | true | true | 15.61 GiB (size) | gpu |
| [lavapipe on aarch64](lavapipe-aarch64/) | 1.4.318 | true | true | true | true | 15.57 GiB (size) | gpu |

- The four features are those of `GPU.info[:features]`. On every device here each one
  follows from the values in the table before by the runtime's rules, which `probe.txt`
  checks line by line.
- `heap_bytes` is the heap the runtime counts for its early GC, whose threshold is an
  eighth of it and at most 256 MiB: the heap's budget where the device has
  `VK_EXT_memory_budget` and reports a budget smaller than the heap, and the heap's
  size otherwise. V3DV and lavapipe have the extension, but give the heap's whole size
  as its budget: 987 MiB on the Pi, and the runner's memory on lavapipe.
- The clock is that of `GPU::Profile` for two dispatches: `gpu` when their times come
  from timestamp queries.
- `api_version` is not always the device's. MoltenVK reports to an instance no higher
  version than the instance asks for, and the runtime asks for Vulkan 1.1: a small
  program that asked for 1.1, 1.2 and 1.3 on the Apple M6 got 1.1.357, 1.2.357 and
  1.3.357. Nothing the runtime does depends on more than 1.1, and it reaches 8-bit
  storage through `VK_KHR_8bit_storage`, which MoltenVK lists.

## Where a feature is missing

| Feature | What relies on it | Devices here without it | What the gems do today |
|---|---|---|---|
| Timestamp queries | `GPU.profile`: the GPU time of each dispatch | None | The profiler times each batch on the host, from the end of its recording to its fence, and gives each of its dispatches an equal share. `GPU::Profile#clock` is then `:cpu`, and the table and the trace say so. It is the path of `GPU.profile(timestamps: false)`, which `probe.txt` runs on each device. A batch whose timestamps cannot be right (the GPU busy for more than twice as long as the host waited, plus 1 ms) gets CPU-side times too. |
| 8-bit storage | `uint8` data in shaders: camera frames, images, `GPU::UInt8` | None | Nothing relies on it. mruby-gpu-narray and mruby-gpu-kernel keep `UInt8` and `UInt16` elements packed in 32-bit words, and one invocation writes a whole word; mruby-gpu-image writes its 8-bit output as whole 32-bit words too (four RGB pixels are three words); mruby-gpu-camera copies a frame's luma into a mapped buffer on the CPU. So 8-bit arrays work the same on every device, and no gem asks for `storage_8bit` yet. |
| Subgroups | Faster reductions (`sum`, `mean`) | None, but V3D (Raspberry Pi 5) has no `arithmetic` or `clustered` operations | Nothing uses them. `sum` reduces each workgroup of 256 elements in shared memory, in 8 steps with a barrier each, and the host adds the partial sums. On V3D a subgroup reduction could not use `subgroupAdd`: it would have to be built from `shuffle`, or stay in shared memory. |
| `VK_EXT_memory_budget` | `GPU.memory[:heap_bytes]` and the GC threshold | None, but V3DV and lavapipe give the heap's whole size as the budget | The runtime counts the heap's whole size, as it does where the budget is that size. Where other programs hold part of the memory, as where the GPU shares the system's memory, the threshold is then larger than what this process can expect to get, and the early GC comes later. The GC that the runtime starts when an allocation fails still catches it. Either way the budget is read once, when the device starts. |

## glslangValidator

mruby-gpu-kernel runs `glslangValidator` (or `$GLSLANG`) whenever it compiles a traced
block, so a device that runs kernels needs it at run time. The other gems need it only
to change a shader, and then version 16.6.0
([CONTRIBUTING.md](../../CONTRIBUTING.md#changing-a-shader)).

| Device | glslangValidator |
|---|---|
| Raspberry Pi 5 | 15.1.0, Ubuntu's `glslang-tools` (15.1.0-2~ubuntu0.24.04.2), installed |
| Apple M6 | 16.6.0, Homebrew's `glslang` |
| lavapipe (CI) | 15.1.0, Ubuntu's `glslang-tools` (15.1.0-2~ubuntu0.24.04.2), which CI installs |
| Jetson AGX Orin | not checked yet |
| GeForce GTX 1080 Ti | not checked yet |

Whether JetPack ships glslangValidator is still open. NVIDIA's Jetson Linux
documentation says that the Vulkan driver and its loader come with the driver package,
and does not mention glslang. The Jetson's `system.txt` will tell; where it is
missing, Ubuntu's `glslang-tools` package provides it.

## How a row is recorded

1. Build mruby with mruby-gpu-runtime and this gem, as
   [CONTRIBUTING.md](../../CONTRIBUTING.md#building--running) describes. The script
   also needs mruby-io, which the default gembox has.
2. On the device, from this gem's root:

   ```sh
   MRUBY=/path/to/mruby/build/host/bin/mruby RUNTIME_DIR=/path/to/mruby-gpu-runtime \
     tools/vulkan_features.sh docs/devices/<device>
   ```

   It writes the three files and prints `probe.txt`. `RUNTIME_DIR` is the checkout of
   mruby-gpu-runtime that the mruby was built with, for its commit. The runtime chooses
   the device as it always does; set `MRUBY_GPU_DEVICE` to record another one.
3. Check that each line of "The runtime's answers and vulkaninfo" in `probe.txt` says
   `follows`. A line that says `DIFFERS` is a finding: write it down on this page.
4. Copy the three rows at the end of `probe.txt` into the tables, with a link to the
   folder in the first cell, and the glslangValidator line of `system.txt` into its
   table.

The lavapipe rows come from the workflow
[`vulkan-features.yml`](../../.github/workflows/vulkan-features.yml), which runs these
steps on the two runners of CI, with the packages CI installs. It runs in a pull
request that changes the probe, at each push to it. To record again, for example after
the runners' Mesa has changed, run it by hand (Actions, Vulkan features, Run workflow),
and copy its artifacts `lavapipe-x86_64` and `lavapipe-aarch64` into the folders of the
same names.

The rows here were recorded so:

- Raspberry Pi 5: mruby 4.0.0 built on the Pi, with mruby-gpu-runtime b8ec9c7 and this
  gem at 5bce0c8, both cloned with `--depth 1` and listed by path (`rake -j4` took 2
  minutes). The build was deleted after the run.
- Apple M6: mruby 4.0.0 built on the Mac with mruby-gpu-runtime b8ec9c7 and this gem,
  both by path, with Homebrew's Vulkan loader 1.4.363 and MoltenVK 1.4.2.
- lavapipe: the workflow's run on this gem's pull request #34
  ([run 49004285366](https://github.com/yujiteshima/mruby-gpu-narray/actions/runs/49004285366)),
  with mruby 4.0.0, mruby-gpu-runtime b8ec9c7 from GitHub, and this gem at adc64d2.
