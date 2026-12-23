MRuby::Gem::Specification.new('mruby-gpu-narray') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.4.0'
  spec.summary = 'GPU N-dimensional array (Numo-like) for mruby via Vulkan Compute'

  # The Vulkan core (device, buffers, pipelines, the deferred batch) is
  # mruby-gpu-runtime.
  # It is not on mgem-list yet, so it comes from GitHub unless the build
  # configuration already lists it (for example from a local path). Name the
  # branch: mruby clones "master" when none is given, and the repository has
  # only "main".
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'

  # The core: plain C in src/core/ (gpu_narray_core.h), with no mruby header
  # (mruby-gpu-runtime's docs/spinel.md), on the runtime's core. The binding
  # for mruby is src/*.c. mruby compiles only src/*.c by itself, so the core's
  # files are added here. src/core/ also holds a copy of the runtime's
  # gpu_core.h, which the core includes from beside it; the runtime exports its
  # own src/core/ too, and .github/workflows/header-copies.yml checks that the
  # two are the same.
  spec.cc.include_paths << File.join(dir, 'src/core')
  spec.objs += Dir.glob(File.join(dir, 'src/core/*.c')).map do |f|
    objfile(f.relative_path_from(dir).pathmap("#{build_dir}/%X"))
  end

  # The tests are test/*.rb. mruby reads test/**/*.rb by default, and
  # test/spinel/ holds the programs that `spin test` runs on the binding for
  # Spinel (test/spinel/README.md).
  spec.test_rbfiles = Dir.glob(File.join(dir, 'test/*.rb')).sort

  # This gem reaches the GPU only through the runtime (its core, gpu_core.h,
  # and its C API, gpu_runtime.h), so it lists no library of its own: the
  # Vulkan loader, the one link dependency, comes with mruby-gpu-runtime. No
  # ncnn / SDL2 / glslang lib / OpenMP.

  # The compute shaders need nothing here. Their SPIR-V is committed as
  # headers (src/core/shader/<name>_spv.h, written by `make -C shader`), and
  # src/core/gpu_narray_pipelines.c includes them, so the build runs no
  # glslang and the binary reads no shader file. See shader/Makefile.
end
