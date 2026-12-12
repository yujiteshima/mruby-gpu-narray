/* gpu_pipelines.c -- narray's built-in compute pipelines.
 *
 * The table and the pipeline creation used to sit in gpu_vulkan.c, next to
 * the Vulkan initialization. The rest of that file moved to
 * mruby-gpu-runtime; this is the part that is about narray's own shaders.
 *
 * The shaders are built into the binary. `make -C shader` compiles each
 * shader to SPIR-V and writes it to src/shader/<name>_spv.h as the array
 * narray_<name>_spv (a shader with -D variants gives one header per variant;
 * see shader/Makefile); those headers are committed. Nothing is read from a
 * file at run time, so the binary does not depend on where the source tree
 * was, and building it needs no glslang.
 */
#include "narray_internal.h"

/* Each header defines its array, so they are included here and nowhere else. */
#include "shader/elementwise_f32_spv.h"
#include "shader/elementwise_u8_spv.h"
#include "shader/elementwise_u16_spv.h"
#include "shader/elementwise_i32_spv.h"
#include "shader/sum_spv.h"
#include "shader/sum_int_spv.h"
#include "shader/fft_bitrev_spv.h"
#include "shader/cmag_spv.h"
#include "shader/fft_stage_spv.h"
#include "shader/fft_stage4_spv.h"

NArrayPipelines g_pipes = {0};

/* What each shader binds: its storage buffers, and the bytes of its
 * push-constant block. The element-wise block is 80 bytes; Vulkan guarantees
 * 128 on every device. */
static const gpu_rt_layout pipe_layouts[PIPE_COUNT] = {
  [PIPE_ELEMENTWISE_F32] = { .storage_buffers = 3, .push_constant_size = 80 },  /* ElementwisePush (gpu_narray.c) */
  [PIPE_ELEMENTWISE_U8]  = { .storage_buffers = 3, .push_constant_size = 80 },
  [PIPE_ELEMENTWISE_U16] = { .storage_buffers = 3, .push_constant_size = 80 },
  [PIPE_ELEMENTWISE_I32] = { .storage_buffers = 3, .push_constant_size = 80 },
  [PIPE_SUM]             = { .storage_buffers = 2, .push_constant_size = 8 },   /* { uint n, dtype; } */
  [PIPE_SUM_INT]         = { .storage_buffers = 2, .push_constant_size = 8 },
  [PIPE_FFT_BITREV]      = { .storage_buffers = 2, .push_constant_size = 16 },  /* FftBitrevPush (gpu_narray.c) */
  [PIPE_CMAG]            = { .storage_buffers = 2, .push_constant_size = 8 },   /* { uint out_n, square; } */
  [PIPE_FFT_STAGE]       = { .storage_buffers = 2, .push_constant_size = 28 },  /* FftStagePush (gpu_narray.c)  */
  [PIPE_FFT_STAGE4]      = { .storage_buffers = 2, .push_constant_size = 28 },
};

/* The name and the SPIR-V of each pipeline. The name is the header's
 * basename. It names the pipeline in error messages; a dispatch carries the
 * name of its operation instead (dispatch_compute). */
static const struct {
  const char     *name;
  const uint32_t *spirv;
  size_t          size;
} pipe_shaders[PIPE_COUNT] = {
  [PIPE_ELEMENTWISE_F32] = { "elementwise_f32", narray_elementwise_f32_spv, sizeof(narray_elementwise_f32_spv) },
  [PIPE_ELEMENTWISE_U8]  = { "elementwise_u8",  narray_elementwise_u8_spv,  sizeof(narray_elementwise_u8_spv) },
  [PIPE_ELEMENTWISE_U16] = { "elementwise_u16", narray_elementwise_u16_spv, sizeof(narray_elementwise_u16_spv) },
  [PIPE_ELEMENTWISE_I32] = { "elementwise_i32", narray_elementwise_i32_spv, sizeof(narray_elementwise_i32_spv) },
  [PIPE_SUM]             = { "sum",             narray_sum_spv,             sizeof(narray_sum_spv) },
  [PIPE_SUM_INT]         = { "sum_int",         narray_sum_int_spv,         sizeof(narray_sum_int_spv) },
  [PIPE_FFT_BITREV]      = { "fft_bitrev",      narray_fft_bitrev_spv,      sizeof(narray_fft_bitrev_spv) },
  [PIPE_CMAG]            = { "cmag",            narray_cmag_spv,            sizeof(narray_cmag_spv) },
  [PIPE_FFT_STAGE]       = { "fft_stage",       narray_fft_stage_spv,       sizeof(narray_fft_stage_spv) },
  [PIPE_FFT_STAGE4]      = { "fft_stage4",      narray_fft_stage4_spv,      sizeof(narray_fft_stage4_spv) },
};

const char *gpu_pipe_name(PipeId pipe_id) {
  if (pipe_id < 0 || pipe_id >= PIPE_COUNT) return "?";
  return pipe_shaders[pipe_id].name;
}

void narray_init(mrb_state *mrb) {
  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  if (g_pipes.loaded) return;

  for (int p = 0; p < PIPE_COUNT; p++) {
    /* A rejected shader is not fatal -- only the operations that need it
     * fail, and ensure_pipeline reports why at that point. Passing an error
     * struct makes the runtime report a rejected shader instead of raising. */
    g_pipes.pipelines[p] = gpu_rt_pipeline_create(mrb, ctx,
                                                  pipe_shaders[p].spirv, pipe_shaders[p].size,
                                                  &pipe_layouts[p], pipe_shaders[p].name,
                                                  &g_pipes.error[p]);
    g_pipes.state[p] = g_pipes.pipelines[p] ? PIPE_READY : PIPE_CREATE_FAILED;
  }
  g_pipes.loaded = 1;
}

void narray_destroy_pipelines(mrb_state *mrb) {
  for (int p = 0; p < PIPE_COUNT; p++) {
    gpu_rt_pipeline_release(mrb, g_pipes.pipelines[p]);   /* NULL is ignored */
  }
  memset(&g_pipes, 0, sizeof(g_pipes));
}

void dispatch_compute(
    mrb_state *mrb, PipeId pipe_id, const char *label,
    gpu_rt_buffer **bufs, int num_buffers,
    const void *push_data, uint32_t push_size,
    uint32_t group_x, uint32_t group_y, uint32_t group_z)
{
  gpu_rt_dispatch_desc d = {
    .pipeline = g_pipes.pipelines[pipe_id],
    .buffers = bufs, .buffer_count = (uint32_t)num_buffers,
    .push_constants = push_data, .push_constant_size = push_size,
    .groups = { group_x, group_y, group_z },
    .label = label ? label : pipe_shaders[pipe_id].name,
  };
  gpu_rt_dispatch(mrb, &d);
}
