/* gpu_narray_pipelines.c -- narray's built-in compute pipelines, on the
 * runtime's core.
 *
 * The shaders are built into the binary. `make -C shader` compiles each
 * shader to SPIR-V and writes it to src/core/shader/<name>_spv.h as the array
 * narray_<name>_spv (a shader with -D variants gives one header per variant;
 * see shader/Makefile); those headers are committed. Nothing is read from a
 * file at run time, so the binary does not depend on where the source tree
 * was, and building it needs no glslang.
 *
 * The element-wise pipelines are made from those modules too (the four of
 * elementwise.comp, the one of complex.comp and the one of reduce.comp), but
 * there is one for each ElementwiseVariant a program uses: see "Element-wise
 * pipelines" below.
 */
#include "gpu_narray_core_internal.h"

/* Each header defines its array, so they are included here and nowhere else. */
#include "shader/elementwise_f32_spv.h"
#include "shader/elementwise_u8_spv.h"
#include "shader/elementwise_u16_spv.h"
#include "shader/elementwise_i32_spv.h"
#include "shader/complex_spv.h"
#include "shader/reduce_spv.h"
#include "shader/compare_spv.h"
#include "shader/where_spv.h"
#include "shader/sum_spv.h"
#include "shader/sum_int_spv.h"
#include "shader/fft_bitrev_spv.h"
#include "shader/cmag_spv.h"
#include "shader/fft_stage_spv.h"
#include "shader/fft_stage4_spv.h"
#include "shader/fft_axis_bitrev_spv.h"
#include "shader/fft_axis_stage_spv.h"
#include "shader/fftshift_spv.h"
#include "shader/matmul_spv.h"
#include "shader/rng_spv.h"
#include "shader/scan_spv.h"
#include "shader/sort_spv.h"
#include "shader/histogram_spv.h"

/* Why a pipeline cannot be used: what the runtime's core said when the
 * driver rejected it. `kind` is the kind that the binding raises, as
 * gpu_rt_pipeline_create() has always reported it (see stored_kind). */
typedef struct {
  long        kind;
  const char *reason;      /* a static string of the runtime's core */
  long        vk_result;
} PipeFailure;

/* The built-in pipelines, created together the first time an operation
 * needs the GPU. */
static struct {
  gpu_core_pipeline *pipelines[PIPE_COUNT];
  PipeFailure        failure[PIPE_COUNT];   /* when pipelines[] is NULL */
  int                loaded;
} g_pipes;

/* What each shader binds: its storage buffers, and the bytes of its
 * push-constant block. The element-wise block is 64 bytes; Vulkan guarantees
 * 128 on every device. */
static const struct {
  uint32_t storage_buffers, push_constant_size;
} pipe_layouts[PIPE_COUNT] = {
  [PIPE_ELEMENTWISE_F32] = { 3, 64 },   /* ElementwisePush (gpu_narray_core.c) */
  [PIPE_ELEMENTWISE_U8]  = { 3, 64 },
  [PIPE_ELEMENTWISE_U16] = { 3, 64 },
  [PIPE_ELEMENTWISE_I32] = { 3, 64 },
  [PIPE_COMPLEX]         = { 3, 64 },   /* ElementwisePush as well */
  [PIPE_REDUCE]          = { 2, 32 },   /* ReducePush */
  [PIPE_COMPARE]         = { 3, 64 },   /* ElementwisePush */
  [PIPE_WHERE]           = { 4, 80 },   /* WherePush */
  [PIPE_SUM]             = { 2, 8 },    /* { uint n, dtype; } */
  [PIPE_SUM_INT]         = { 2, 8 },
  [PIPE_FFT_BITREV]      = { 2, 16 },   /* FftBitrevPush (gpu_narray_fft.c) */
  [PIPE_CMAG]            = { 2, 8 },    /* { uint out_n, square; } */
  [PIPE_FFT_STAGE]       = { 2, 28 },   /* FftStagePush (gpu_narray_fft.c) */
  [PIPE_FFT_STAGE4]      = { 2, 28 },
  [PIPE_FFT_AXIS_BITREV] = { 2, 20 },   /* FftAxisBitrevPush (gpu_narray_fft.c) */
  [PIPE_FFT_AXIS_STAGE]  = { 2, 20 },   /* FftAxisStagePush (gpu_narray_fft.c) */
  [PIPE_FFTSHIFT]        = { 2, 48 },   /* FftshiftPush (gpu_narray_fft.c) */
  [PIPE_MATMUL]          = { 3, 36 },   /* MatmulPush (gpu_narray_linalg.c) */
  [PIPE_RNG]             = { 1, 20 },   /* RngPush (gpu_narray_linalg.c) */
  [PIPE_SCAN]            = { 3, 36 },   /* ScanPush (gpu_narray_primitives.c) */
  [PIPE_SORT]            = { 4, 44 },   /* SortPush (gpu_narray_primitives.c) */
  [PIPE_HISTOGRAM]       = { 3, 24 },   /* HistPush (gpu_narray_primitives.c) */
};

/* The name and the SPIR-V of each pipeline. The name is the header's
 * basename. It names the pipeline in error messages; a dispatch carries the
 * name of its operation instead (na_dispatch). */
static const struct {
  const char     *name;
  const uint32_t *spirv;
  size_t          size;
} pipe_shaders[PIPE_COUNT] = {
  [PIPE_ELEMENTWISE_F32] = { "elementwise_f32", narray_elementwise_f32_spv, sizeof(narray_elementwise_f32_spv) },
  [PIPE_ELEMENTWISE_U8]  = { "elementwise_u8",  narray_elementwise_u8_spv,  sizeof(narray_elementwise_u8_spv) },
  [PIPE_ELEMENTWISE_U16] = { "elementwise_u16", narray_elementwise_u16_spv, sizeof(narray_elementwise_u16_spv) },
  [PIPE_ELEMENTWISE_I32] = { "elementwise_i32", narray_elementwise_i32_spv, sizeof(narray_elementwise_i32_spv) },
  [PIPE_COMPLEX]         = { "complex",         narray_complex_spv,         sizeof(narray_complex_spv) },
  [PIPE_REDUCE]          = { "reduce",          narray_reduce_spv,          sizeof(narray_reduce_spv) },
  [PIPE_COMPARE]         = { "compare",         narray_compare_spv,         sizeof(narray_compare_spv) },
  [PIPE_WHERE]           = { "where",           narray_where_spv,           sizeof(narray_where_spv) },
  [PIPE_SUM]             = { "sum",             narray_sum_spv,             sizeof(narray_sum_spv) },
  [PIPE_SUM_INT]         = { "sum_int",         narray_sum_int_spv,         sizeof(narray_sum_int_spv) },
  [PIPE_FFT_BITREV]      = { "fft_bitrev",      narray_fft_bitrev_spv,      sizeof(narray_fft_bitrev_spv) },
  [PIPE_CMAG]            = { "cmag",            narray_cmag_spv,            sizeof(narray_cmag_spv) },
  [PIPE_FFT_STAGE]       = { "fft_stage",       narray_fft_stage_spv,       sizeof(narray_fft_stage_spv) },
  [PIPE_FFT_STAGE4]      = { "fft_stage4",      narray_fft_stage4_spv,      sizeof(narray_fft_stage4_spv) },
  [PIPE_FFT_AXIS_BITREV] = { "fft_axis_bitrev", narray_fft_axis_bitrev_spv, sizeof(narray_fft_axis_bitrev_spv) },
  [PIPE_FFT_AXIS_STAGE]  = { "fft_axis_stage",  narray_fft_axis_stage_spv,  sizeof(narray_fft_axis_stage_spv) },
  [PIPE_FFTSHIFT]        = { "fftshift",        narray_fftshift_spv,        sizeof(narray_fftshift_spv) },
  [PIPE_MATMUL]          = { "matmul",          narray_matmul_spv,          sizeof(narray_matmul_spv) },
  [PIPE_RNG]             = { "rng",             narray_rng_spv,             sizeof(narray_rng_spv) },
  [PIPE_SCAN]            = { "scan",            narray_scan_spv,            sizeof(narray_scan_spv) },
  [PIPE_SORT]            = { "sort",            narray_sort_spv,            sizeof(narray_sort_spv) },
  [PIPE_HISTOGRAM]       = { "histogram",       narray_histogram_spv,       sizeof(narray_histogram_spv) },
};

/* The kind to report a rejected pipeline with later, from the kind that the
 * runtime's core gave: the classes that gpu_rt_pipeline_create() has always
 * reported (GPU::DeviceError, OutOfMemoryError, UnsupportedError,
 * CompileError, ShapeError), and GPU::Error for every other kind. */
static long stored_kind(long kind) {
  switch (kind) {
    case GPU_CORE_DEVICE: case GPU_CORE_OUT_OF_MEMORY: case GPU_CORE_UNSUPPORTED:
    case GPU_CORE_COMPILE: case GPU_CORE_SHAPE:
      return kind;
    default:
      return GPU_CORE_ERROR;
  }
}

/* Create a pipeline. NULL either with *failure filled, for a shader the
 * driver rejected, which is not a failure of the call (0 in *fatal), or for
 * what fails the call: a layout the device does not take, or no host memory
 * for the handle, which gpu_rt_pipeline_create() has always raised at once
 * (1 in *fatal, and the record as the runtime's core left it). */
static gpu_core_pipeline *create_pipeline(const void *spirv, size_t size, PipeId module,
                                          const char *label, PipeFailure *failure, int *fatal) {
  gpu_core_pipeline *p = gpu_core_pipeline_create(spirv, size, pipe_layouts[module].storage_buffers,
                                                  pipe_layouts[module].push_constant_size, 0, label);
  *fatal = 0;
  if (p) return p;
  const long kind = gpu_core_last_error_kind();
  if (kind == GPU_CORE_ARGUMENT || kind == GPU_CORE_NO_MEMORY) {
    *fatal = 1;
    return NULL;
  }
  failure->kind = stored_kind(kind);
  failure->reason = gpu_core_last_error_reason();
  failure->vk_result = gpu_core_last_error_vk_result();
  return NULL;
}

long na_pipelines_init(void) {
  if (gpu_core_start() != 0) return -1;
  if (g_pipes.loaded) return 0;

  /* The modules (the element-wise entries and PIPE_COMPLEX) are made into
   * pipelines by na_dispatch_elementwise. */
  for (int p = PIPE_MODULE_COUNT; p < PIPE_COUNT; p++) {
    /* A rejected shader is not fatal: only the operations that need it fail,
     * and na_ensure_pipeline reports why at that point. */
    int fatal;
    g_pipes.pipelines[p] = create_pipeline(pipe_shaders[p].spirv, pipe_shaders[p].size, (PipeId)p,
                                           pipe_shaders[p].name, &g_pipes.failure[p], &fatal);
    if (fatal) {
      for (int q = PIPE_MODULE_COUNT; q < p; q++) {
        gpu_core_pipeline_release(g_pipes.pipelines[q]);
        g_pipes.pipelines[q] = NULL;
      }
      return -1;
    }
  }
  g_pipes.loaded = 1;
  return 0;
}

/* The failure of a pipeline that the driver rejected, as the binding has
 * always raised it. The SPIR-V is built in, so there is no build step to
 * point the user at. */
static long fail_rejected(const char *name, const PipeFailure *f) {
  return gpu_core_fail(f->kind,
    "the Vulkan driver rejected shader '%s': %s (VkResult %d). "
    "The shader is built into mruby, so this is a device or driver "
    "limitation, not a missing build step.",
    name, f->reason ? f->reason : "(null)", (int)f->vk_result);
}

long na_ensure_pipeline(PipeId pipe) {
  if (na_pipelines_init() != 0) return -1;
  if (g_pipes.pipelines[pipe]) return 0;
  return fail_rejected(pipe_shaders[pipe].name, &g_pipes.failure[pipe]);
}

/* ---- Element-wise pipelines ----
 *
 * elementwise.comp, complex.comp and reduce.comp read what they do from
 * specialization constants, so that their compiled code holds one operation
 * on known dtypes and no test (elementwise.comp's top comment says what the
 * tests cost on V3D). The runtime's core
 * takes SPIR-V and no specialization, so the values are written into a copy
 * of the module instead, as the constants' default values, and the copy is
 * made into a pipeline. The driver sees a module whose constants have those
 * values, which is what a specialization gives it.
 *
 * A program uses few of the combinations: each of its operations on the
 * dtypes it runs on. Each is created at its first use and kept until
 * na_pipelines_release. On the Raspberry Pi 5 one takes 2 to 8 ms to create
 * the first time a machine sees it, and 0.3 ms once Mesa's shader cache has
 * it.
 */
typedef struct {
  ElementwiseVariant variant;
  gpu_core_pipeline *pipeline;   /* NULL: the driver rejected it; see failure */
  PipeFailure        failure;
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

/* "elementwise_f32(op 2, a 1, b 0, bkind 2, rank 2, pow2 1)" or
 * "reduce(op 4, in 0, stage 2, split 0, axis 1, pow2 0)", for error
 * messages. */
static void variant_name(const ElementwiseVariant *v, char *buf, size_t size) {
  const char *fmt = v->out == ELEMENTWISE_OUT_REDUCE
    ? "%s(op %u, in %u, stage %u, split %u, axis %u, pow2 %u)"
    : v->out == ELEMENTWISE_OUT_WHERE
    ? "%s(c %u, a %u, b %u, out %u, rank %u, pow2 %u)"
    : "%s(op %u, a %u, b %u, bkind %u, rank %u, pow2 %u)";
  snprintf(buf, size, fmt,
           pipe_shaders[PIPE_ELEMENTWISE_F32 + v->out].name,
           (unsigned)v->spec[0], (unsigned)v->spec[1], (unsigned)v->spec[2],
           (unsigned)v->spec[3], (unsigned)v->spec[4], (unsigned)v->spec[5]);
}

/* A copy of the module of `module` with the specialization constants of `v`
 * written in, from malloc; NULL with the failure recorded. */
static uint32_t *specialized_module(PipeId module, const ElementwiseVariant *v) {
  const size_t size = pipe_shaders[module].size;
  uint32_t *words = (uint32_t *)malloc(size);
  if (!words) {
    gpu_core_fail(GPU_CORE_NO_MEMORY, "no memory to copy shader '%s'", pipe_shaders[module].name);
    return NULL;
  }
  memcpy(words, pipe_shaders[module].spirv, size);
  for (uint32_t id = 0; id < ELEMENTWISE_SPEC_COUNT; id++) {
    uint32_t op = 0, len = 0;
    switch (spirv_set_spec_constant(words, size / sizeof(uint32_t), id, v->spec[id], &op, &len)) {
      case SPEC_SET:
        continue;
      case SPEC_MISSING:
        gpu_core_fail(GPU_CORE_RUNTIME,
          "mruby-gpu-narray: shader '%s' has no specialization constant %u; "
          "its header does not match src/core/gpu_narray_pipelines.c",
          pipe_shaders[module].name, (unsigned)id);
        break;
      case SPEC_OTHER_KIND:
        gpu_core_fail(GPU_CORE_RUNTIME,
          "mruby-gpu-narray: specialization constant %u of shader '%s' is not a 32-bit scalar "
          "(SPIR-V opcode %u, %u words), and src/core/gpu_narray_pipelines.c sets only those: "
          "declare it as uint or int, not bool or a 64-bit type",
          (unsigned)id, pipe_shaders[module].name, (unsigned)op, (unsigned)len);
        break;
      case SPEC_MALFORMED:
        gpu_core_fail(GPU_CORE_RUNTIME,
          "mruby-gpu-narray: the header of shader '%s' does not hold a SPIR-V module",
          pipe_shaders[module].name);
        break;
    }
    free(words);
    return NULL;
  }
  return words;
}

/* The entry of `v`, made the first time it is asked for; NULL with the
 * failure recorded when it cannot be made at all. */
static ElementwiseEntry *elementwise_entry(const ElementwiseVariant *v) {
  for (int i = 0; i < g_variant_count; i++) {
    const ElementwiseVariant *e = &g_variants[i].variant;
    if (e->out == v->out && memcmp(e->spec, v->spec, sizeof(v->spec)) == 0) return &g_variants[i];
  }
  if (v->out >= PIPE_MODULE_COUNT - PIPE_ELEMENTWISE_F32) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "mruby-gpu-narray: no element-wise shader has output %u",
                  (unsigned)v->out);
    return NULL;
  }

  if (na_pipelines_init() != 0) return NULL;
  if (g_variant_count == g_variant_capa) {
    int capa = g_variant_capa ? 2 * g_variant_capa : 16;
    ElementwiseEntry *grown = (ElementwiseEntry *)realloc(g_variants, sizeof(*g_variants) * (size_t)capa);
    if (!grown) {
      gpu_core_fail(GPU_CORE_NO_MEMORY, "no memory for the table of element-wise pipelines");
      return NULL;
    }
    g_variants = grown;
    g_variant_capa = capa;
  }

  PipeId module = (PipeId)(PIPE_ELEMENTWISE_F32 + v->out);
  uint32_t *words = specialized_module(module, v);
  if (!words) return NULL;
  char name[96];
  variant_name(v, name, sizeof(name));

  ElementwiseEntry *e = &g_variants[g_variant_count];
  memset(e, 0, sizeof(*e));
  e->variant = *v;
  int fatal;
  /* The runtime's core copies the module, so the copy can go at once. */
  e->pipeline = create_pipeline(words, pipe_shaders[module].size, module, name, &e->failure, &fatal);
  free(words);
  if (fatal) return NULL;
  /* A shader that the driver rejects will be rejected again, so that entry is
   * kept, and every later use reports it without compiling again. Running
   * out of memory says nothing about the shader, and may pass: that entry is
   * not kept (it stays valid until the next call), so the next use tries
   * again. Pipelines are made in the middle of a program, one per
   * combination, and one bad moment must not disable an operation for good. */
  if (e->pipeline || e->failure.kind != GPU_CORE_OUT_OF_MEMORY) g_variant_count++;
  return e;
}

long na_dispatch_elementwise(const ElementwiseVariant *variant, const char *label,
                             gpu_core_buffer **bufs, const void *push, uint32_t push_size,
                             uint32_t group_x) {
  ElementwiseEntry *e = elementwise_entry(variant);
  if (!e) return -1;
  if (!e->pipeline) {
    char name[96];
    variant_name(variant, name, sizeof(name));
    if (e->failure.kind == GPU_CORE_OUT_OF_MEMORY) {
      return gpu_core_fail(e->failure.kind,
        "no memory to create the pipeline of shader '%s' (%s): %s (VkResult %d). "
        "It is created again at the next use of this operation, so free some arrays and retry.",
        name, label, e->failure.reason ? e->failure.reason : "(null)", (int)e->failure.vk_result);
    }
    return fail_rejected(name, &e->failure);
  }
  gpu_core_dispatch_desc d;
  memset(&d, 0, sizeof(d));
  d.pipeline = e->pipeline;
  d.buffers = bufs;
  d.buffer_count = pipe_layouts[PIPE_ELEMENTWISE_F32 + variant->out].storage_buffers;
  d.push_constants = push;
  d.push_constant_size = push_size;
  d.groups[0] = group_x;
  d.groups[1] = 1;
  d.groups[2] = 1;
  d.label = label;
  return gpu_core_dispatch(&d);
}

void na_pipelines_release(void) {
  for (int p = 0; p < PIPE_COUNT; p++) {
    gpu_core_pipeline_release(g_pipes.pipelines[p]);   /* NULL is ignored */
  }
  memset(&g_pipes, 0, sizeof(g_pipes));
  for (int i = 0; i < g_variant_count; i++) gpu_core_pipeline_release(g_variants[i].pipeline);
  free(g_variants);
  g_variants = NULL;
  g_variant_count = g_variant_capa = 0;
}

long na_dispatch(PipeId pipe, const char *label, gpu_core_buffer **bufs, uint32_t count,
                 const void *push, uint32_t push_size,
                 uint32_t group_x, uint32_t group_y, uint32_t group_z) {
  gpu_core_dispatch_desc d;
  memset(&d, 0, sizeof(d));
  d.pipeline = g_pipes.pipelines[pipe];
  d.buffers = bufs;
  d.buffer_count = count;
  d.push_constants = push;
  d.push_constant_size = push_size;
  d.groups[0] = group_x;
  d.groups[1] = group_y;
  d.groups[2] = group_z;
  d.label = label ? label : pipe_shaders[pipe].name;
  return gpu_core_dispatch(&d);
}
