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
 *
 * The element-wise pipelines are made from those modules too, but there is
 * one for each ElementwiseVariant a program uses: see "Element-wise
 * pipelines" below.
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
 * push-constant block. The element-wise block is 64 bytes; Vulkan guarantees
 * 128 on every device. */
static const gpu_rt_layout pipe_layouts[PIPE_COUNT] = {
  [PIPE_ELEMENTWISE_F32] = { .storage_buffers = 3, .push_constant_size = 64 },  /* ElementwisePush (gpu_narray.c) */
  [PIPE_ELEMENTWISE_U8]  = { .storage_buffers = 3, .push_constant_size = 64 },
  [PIPE_ELEMENTWISE_U16] = { .storage_buffers = 3, .push_constant_size = 64 },
  [PIPE_ELEMENTWISE_I32] = { .storage_buffers = 3, .push_constant_size = 64 },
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

  /* The element-wise entries are made into pipelines by dispatch_elementwise. */
  for (int p = PIPE_ELEMENTWISE_I32 + 1; p < PIPE_COUNT; p++) {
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

/* ---- Element-wise pipelines ----
 *
 * elementwise.comp reads what it does from specialization constants, so that
 * its compiled code holds one operation on known dtypes and no test (the
 * shader's top comment says what the tests cost on V3D). The runtime's C API
 * takes SPIR-V and no specialization, so the values are written into a copy
 * of the module instead, as the constants' default values, and the copy is
 * made into a pipeline. The driver sees a module whose constants have those
 * values, which is what a specialization gives it.
 *
 * A program uses few of the combinations: each of its operations on the
 * dtypes it runs on. Each is created at its first use and kept until the
 * gem's final. On the Raspberry Pi 5 one takes 2 to 8 ms to create the first
 * time a machine sees it, and 0.3 ms once Mesa's shader cache has it.
 */
typedef struct {
  ElementwiseVariant variant;
  gpu_rt_pipeline   *pipeline;   /* NULL: the driver rejected it; see error */
  gpu_rt_error       error;
} ElementwiseEntry;

static ElementwiseEntry *g_variants = NULL;
static int g_variant_count = 0, g_variant_capa = 0;

/* SPIR-V, as far as this file reads it. A module is five header words and
 * then instructions; the first word of an instruction is its length in words
 * (high half) and its opcode (low half).
 *
 *   OpDecorate      target-id SpecId constant_id
 *   OpSpecConstant  type-id result-id value        (a 32-bit scalar)
 *
 * A specialization constant can also be a Boolean (OpSpecConstantTrue,
 * OpSpecConstantFalse), a 64-bit scalar (OpSpecConstant with two value
 * words), a composite or an expression. This file sets none of those. */
enum {
  SPV_MAGIC = 0x07230203, SPV_HEADER_WORDS = 5,
  SPV_OP_SPEC_CONSTANT_TRUE = 48, SPV_OP_SPEC_CONSTANT = 50, SPV_OP_SPEC_CONSTANT_OP = 52,
  SPV_OP_DECORATE = 71, SPV_DECORATION_SPEC_ID = 1,
};

typedef enum {
  SPEC_SET = 0,
  SPEC_MALFORMED,   /* not a module, or an instruction runs past its end */
  SPEC_MISSING,     /* no constant has this constant_id */
  SPEC_OTHER_KIND   /* it is not a 32-bit scalar; *found_op and *found_len say what it is */
} SpecResult;

/* Set the default value of the specialization constant `constant_id` of the
 * module `words`, which must be a 32-bit scalar. */
static SpecResult spirv_set_spec_constant(uint32_t *words, size_t count,
                                          uint32_t constant_id, uint32_t value,
                                          uint32_t *found_op, uint32_t *found_len) {
  if (count < SPV_HEADER_WORDS || words[0] != SPV_MAGIC) return SPEC_MALFORMED;
  uint32_t target = 0;   /* an id is never 0 */
  for (int pass = 0; pass < 2; pass++) {
    for (size_t i = SPV_HEADER_WORDS; i < count;) {
      uint32_t len = words[i] >> 16, op = words[i] & 0xffff;
      if (len == 0 || len > count - i) return SPEC_MALFORMED;
      if (pass == 0 && op == SPV_OP_DECORATE && len == 4 &&
          words[i + 2] == SPV_DECORATION_SPEC_ID && words[i + 3] == constant_id) {
        target = words[i + 1];
      } else if (pass == 1 && op >= SPV_OP_SPEC_CONSTANT_TRUE && op <= SPV_OP_SPEC_CONSTANT_OP &&
                 len >= 3 && words[i + 2] == target) {
        /* Every OpSpecConstant* is: type-id result-id operands. */
        if (op != SPV_OP_SPEC_CONSTANT || len != 4) {
          *found_op = op;
          *found_len = len;
          return SPEC_OTHER_KIND;
        }
        words[i + 3] = value;
        return SPEC_SET;
      }
      i += len;
    }
    if (target == 0) return SPEC_MISSING;
  }
  return SPEC_MISSING;   /* decorated, but never defined */
}

/* "elementwise_f32(op 2, a 1, b 0, bkind 2, rank 2, pow2 1)", for error messages. */
static void variant_name(const ElementwiseVariant *v, char *buf, size_t size) {
  snprintf(buf, size, "%s(op %u, a %u, b %u, bkind %u, rank %u, pow2 %u)",
           pipe_shaders[PIPE_ELEMENTWISE_F32 + v->out].name,
           (unsigned)v->spec[0], (unsigned)v->spec[1], (unsigned)v->spec[2],
           (unsigned)v->spec[3], (unsigned)v->spec[4], (unsigned)v->spec[5]);
}

static ElementwiseEntry *elementwise_entry(mrb_state *mrb, const ElementwiseVariant *v) {
  for (int i = 0; i < g_variant_count; i++) {
    const ElementwiseVariant *e = &g_variants[i].variant;
    if (e->out == v->out && memcmp(e->spec, v->spec, sizeof(v->spec)) == 0) return &g_variants[i];
  }

  narray_init(mrb);
  if (g_variant_count == g_variant_capa) {
    int capa = g_variant_capa ? 2 * g_variant_capa : 16;
    g_variants = (ElementwiseEntry *)mrb_realloc(mrb, g_variants, sizeof(*g_variants) * (size_t)capa);
    g_variant_capa = capa;
  }

  /* The copy is an mruby String, so that the GC frees it whatever raises
   * below. Its bytes are on the heap (a module is far longer than a String
   * holds in place), so they are aligned for uint32_t. It is created empty
   * and then filled: given the module, which is read-only data, mruby would
   * make a String that points at it instead of copying it. */
  PipeId module = (PipeId)(PIPE_ELEMENTWISE_F32 + v->out);
  int ai = mrb_gc_arena_save(mrb);
  mrb_value copy = mrb_str_new(mrb, NULL, (mrb_int)pipe_shaders[module].size);
  uint32_t *words = (uint32_t *)RSTRING_PTR(copy);
  memcpy(words, pipe_shaders[module].spirv, pipe_shaders[module].size);
  char name[96];
  variant_name(v, name, sizeof(name));
  for (uint32_t id = 0; id < ELEMENTWISE_SPEC_COUNT; id++) {
    uint32_t op = 0, len = 0;
    switch (spirv_set_spec_constant(words, pipe_shaders[module].size / sizeof(uint32_t), id,
                                    v->spec[id], &op, &len)) {
      case SPEC_SET:
        break;
      case SPEC_MISSING:
        mrb_raisef(mrb, E_RUNTIME_ERROR,
          "mruby-gpu-narray: shader '%s' has no specialization constant %i; "
          "its header does not match src/gpu_pipelines.c", pipe_shaders[module].name, (mrb_int)id);
        break;
      case SPEC_OTHER_KIND:
        mrb_raisef(mrb, E_RUNTIME_ERROR,
          "mruby-gpu-narray: specialization constant %i of shader '%s' is not a 32-bit scalar "
          "(SPIR-V opcode %i, %i words), and src/gpu_pipelines.c sets only those: "
          "declare it as uint or int, not bool or a 64-bit type",
          (mrb_int)id, pipe_shaders[module].name, (mrb_int)op, (mrb_int)len);
        break;
      case SPEC_MALFORMED:
        mrb_raisef(mrb, E_RUNTIME_ERROR,
          "mruby-gpu-narray: the header of shader '%s' does not hold a SPIR-V module",
          pipe_shaders[module].name);
        break;
    }
  }

  ElementwiseEntry *e = &g_variants[g_variant_count];
  e->variant = *v;
  /* A failure does not raise here: dispatch_elementwise reports it. */
  e->pipeline = gpu_rt_pipeline_create(mrb, gpu_rt_context_get(mrb), words, pipe_shaders[module].size,
                                       &pipe_layouts[module], name, &e->error);
  /* A shader that the driver rejects will be rejected again, so that entry is
   * kept, and every later use reports it without compiling again. Running
   * out of memory says nothing about the shader, and may pass: that entry is
   * not kept (it stays valid until the next call), so the next use tries
   * again. Pipelines are made in the middle of a program, one per
   * combination, and one bad moment must not disable an operation for good. */
  if (e->pipeline || e->error.kind != GPU_RT_ERROR_OUT_OF_MEMORY) g_variant_count++;
  mrb_gc_arena_restore(mrb, ai);
  return e;
}

void dispatch_elementwise(mrb_state *mrb, const ElementwiseVariant *variant, const char *label,
                          gpu_rt_buffer **bufs, const void *push_data, uint32_t push_size,
                          uint32_t group_x)
{
  ElementwiseEntry *e = elementwise_entry(mrb, variant);
  if (!e->pipeline) {
    char name[96];
    variant_name(variant, name, sizeof(name));
    if (e->error.kind == GPU_RT_ERROR_OUT_OF_MEMORY) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, e->error.kind),
        "no memory to create the pipeline of shader '%s' (%s): %s (VkResult %d). "
        "It is created again at the next use of this operation, so free some arrays and retry.",
        name, label, e->error.reason, (int)e->error.vk_result);
    }
    mrb_raisef(mrb, gpu_rt_error_class(mrb, e->error.kind),
      "the Vulkan driver rejected shader '%s': %s (VkResult %d). "
      "The shader is built into mruby, so this is a device or driver "
      "limitation, not a missing build step.",
      name, e->error.reason, (int)e->error.vk_result);
  }
  gpu_rt_dispatch_desc d = {
    .pipeline = e->pipeline,
    .buffers = bufs, .buffer_count = 3,
    .push_constants = push_data, .push_constant_size = push_size,
    .groups = { group_x, 1, 1 },
    .label = label,
  };
  gpu_rt_dispatch(mrb, &d);
}

void narray_destroy_pipelines(mrb_state *mrb) {
  for (int p = 0; p < PIPE_COUNT; p++) {
    gpu_rt_pipeline_release(mrb, g_pipes.pipelines[p]);   /* NULL is ignored */
  }
  memset(&g_pipes, 0, sizeof(g_pipes));
  for (int i = 0; i < g_variant_count; i++) gpu_rt_pipeline_release(mrb, g_variants[i].pipeline);
  mrb_free(mrb, g_variants);
  g_variants = NULL;
  g_variant_count = g_variant_capa = 0;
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
