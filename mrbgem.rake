MRuby::Gem::Specification.new('mruby-gpu-narray') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.2.0'
  spec.summary = 'GPU N-dimensional array (Numo-like) for mruby via Vulkan Compute'

  # The Vulkan core (device, buffers, pipelines, the deferred batch) is
  # mruby-gpu-runtime.
  # It is not on mgem-list yet, so it comes from GitHub unless the build
  # configuration already lists it (for example from a local path). Name the
  # branch: mruby clones "master" when none is given, and the repository has
  # only "main".
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'

  # This gem reaches the GPU only through the runtime's C API (gpu_runtime.h),
  # so it lists no library of its own: the Vulkan loader, the one link
  # dependency, comes with mruby-gpu-runtime. No ncnn / SDL2 / glslang lib /
  # OpenMP.

  # The compute shaders need nothing here. Their SPIR-V is committed as
  # headers (src/shader/<name>_spv.h, written by `make -C shader`), and
  # src/gpu_pipelines.c includes them, so the build runs no glslang and the
  # binary reads no shader file. See shader/Makefile.
end
