/* gpu_core.h -- the core of mruby-gpu-runtime: the device, buffers,
 * pipelines and the deferred batch, in plain C.
 *
 * Both forms of the runtime are built on it (docs/spinel.md): the binding
 * for mruby (the C files in src/, which also provide the gpu_rt_ API of
 * include/gpu_runtime.h) and the binding for Spinel. The core includes no
 * mruby header and no Spinel header, and it never raises:
 *
 *  - A function that can fail returns a handle, NULL on failure, or a
 *    status, 0 on success and -1 on failure. The reason is in the last-error
 *    record ("Errors" below), and the binding raises the exception it stands
 *    for.
 *  - Arguments and results are integers, C strings, plain pointers and
 *    opaque handles, so that Spinel's ffi_func can call every function a
 *    binding calls. gpu_core_dispatch() takes a struct: other cores call it,
 *    and Ruby does not.
 *  - Sizes, limits and device indices are int64_t, so that none of them
 *    narrows where long has 32 bits (64-bit Windows, 32-bit systems). Other
 *    numbers (kinds, statuses, flags and small counts) are long.
 *  - There is one context for the process. It starts the first time a
 *    function needs the device.
 *  - Host memory comes from malloc. Running out of it is an error value:
 *    GPU_CORE_NO_MEMORY for a buffer or a pipeline handle, where the binding
 *    for mruby has always raised NoMemoryError, and GPU_CORE_OUT_OF_MEMORY
 *    where it has always raised GPU::OutOfMemoryError (listing the devices,
 *    copying a shader).
 *  - Everything runs on one thread.
 *
 * The messages are the ones the gpu_rt_ API has always raised, so they name
 * the gpu_rt_ function a mistake was made in. Both forms print the same
 * text.
 */
#ifndef GPU_CORE_H
#define GPU_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- API version ----
 *
 * Another gem's core that carries a copy of this header compares this with
 * gpu_core_api_version() when it starts, so a stale copy is an error at
 * once and not a crash later. The rules are those of GPU_RT_API_VERSION.
 *
 * One addition kept the number, as one did there: the two functions of the
 * largest storage buffer came in 0.2. While the major number is 0, a core
 * with a copy asks for the minor number exactly, so 0.3 would have stopped
 * the cores of every gem that copies this header (mruby-gpu-narray,
 * mruby-gpu-camera, mruby-gpu-image and mruby-gpu-kernel) until each took
 * the copy again, though the two functions change nothing for them. A core
 * that calls them and is built with a runtime that lacks them does not
 * link. */
#define GPU_CORE_API_VERSION_MAJOR 0
#define GPU_CORE_API_VERSION_MINOR 2   /* 0.2: GPU_CORE_MEMORY_GC_STRESS,
                                          gpu_core_max_storage_buffer_size(),
                                          gpu_core_test_limit_storage_buffers() */
#define GPU_CORE_API_VERSION \
  ((GPU_CORE_API_VERSION_MAJOR << 16) | GPU_CORE_API_VERSION_MINOR)

long gpu_core_api_version(void);

#if defined(__GNUC__) || defined(__clang__)
#define GPU_CORE_PRINTF(fmt, args) __attribute__((format(printf, fmt, args)))
#else
#define GPU_CORE_PRINTF(fmt, args)
#endif

/* ---- Errors ----
 *
 * One record for the process: the kind of the last failure, its message,
 * and its VkResult. A function that reports a failure has filled it, and
 * it stays as it is until the next failure, so a binding reads it right
 * after the call that failed. The kind says which exception to raise. The
 * tables from kind to class are gpu_mrb_raise_last() in the binding for
 * mruby (src/gpu_api.c) and the binding for Spinel's own. */
typedef enum gpu_core_error_kind {
  GPU_CORE_OK = 0,           /* nothing has failed yet */
  GPU_CORE_ERROR,            /* GPU::Error */
  GPU_CORE_DEVICE,           /* GPU::DeviceError */
  GPU_CORE_OUT_OF_MEMORY,    /* GPU::OutOfMemoryError */
  GPU_CORE_UNSUPPORTED,      /* GPU::UnsupportedError */
  GPU_CORE_COMPILE,          /* GPU::CompileError */
  GPU_CORE_SHAPE,            /* GPU::ShapeError (an ArgumentError) */
  GPU_CORE_ARGUMENT,         /* ArgumentError */
  GPU_CORE_TYPE,             /* TypeError */
  GPU_CORE_RANGE,            /* RangeError */
  GPU_CORE_INDEX,            /* IndexError */
  GPU_CORE_RUNTIME,          /* RuntimeError */
  GPU_CORE_IO,               /* SystemCallError where the form has it, else RuntimeError */
  GPU_CORE_CAMERA,           /* GPU::Camera::Error */
  GPU_CORE_NO_MEMORY,        /* NoMemoryError: no host memory for a buffer or a pipeline handle */
  GPU_CORE_KIND_COUNT
} gpu_core_error_kind;

/* The room for a message, its NUL included. A longer message is cut. */
#define GPU_CORE_MESSAGE_SIZE 1024

long        gpu_core_last_error_kind(void);
const char *gpu_core_last_error_message(void);
long        gpu_core_last_error_vk_result(void);   /* 0 when the failure was not Vulkan's */
long        gpu_core_last_error_errno(void);       /* errno when the failure was recorded */

/* For a caller that keeps a failure to report it later, as
 * gpu_rt_pipeline_create() does with its error_out: the step that failed
 * ("creating the compute pipeline") and the reason in words ("out of device
 * memory"). Static strings, valid for ever, or NULL when the failure did not
 * set them. Only a failure of gpu_core_pipeline_create() sets them today. */
const char *gpu_core_last_error_operation(void);
const char *gpu_core_last_error_reason(void);

/* Record a failure of `kind` with a printf message, and return -1. What
 * every core calls, the cores of other gems too:
 *
 *   if (n != m) return gpu_core_fail(GPU_CORE_SHAPE, "shape mismatch: %ld vs %ld", n, m);
 */
long gpu_core_fail(long kind, const char *format, ...) GPU_CORE_PRINTF(2, 3);

/* ---- Hooks ----
 *
 * The collector. The core decides when buffers that nothing reaches should
 * be freed (README.md, "Memory and the GC"); the binding says how. The hook
 * runs a full collection, so that the finalizers of unreachable buffers
 * have run when it returns, and returns 1. It returns 0, and frees nothing,
 * when the collector cannot run now (mruby: GC.disable, or
 * ObjectSpace.each_object); the core then counts no collection. With no
 * hook (NULL, the default), the core never asks.
 *
 * The hook runs inside gpu_core_buffer_create(). Whatever the calling code
 * still uses must be reachable then: an object that holds a buffer passed
 * to a core function is kept in a local variable, in `self` or in an
 * argument until the call returns. */
typedef int (*gpu_core_collect_fn)(void);
void gpu_core_set_collect(gpu_core_collect_fn fn);

/* ---- The context ----
 *
 * The device, its queue and the batch: one for the process. It starts the
 * first time a function needs the device, or with gpu_core_start(). Which
 * device it starts on is decided then (see gpu_core_device_choose()). */

/* Start the context, if it has not started. 0, or -1 (GPU_CORE_DEVICE as a
 * rule) when there is no usable device. A start that failed is not tried
 * again in this process. */
long gpu_core_start(void);

/* 1 when the context has started, else 0. Never starts it. */
long gpu_core_ready(void);

/* Tear everything down. What is recorded and has not run is dropped. Does
 * nothing when the context never started. A handle released after this frees
 * only its host memory. */
void gpu_core_shutdown(void);

/* ---- The device ----
 *
 * What it is and what it can do. These need a started context: before the
 * start, a number is 0 and a string is "". The strings belong to the core. */

/* The kinds of device. No typedef: gpu_core_device_type() is the getter. */
enum gpu_core_device_type {
  GPU_CORE_DEVICE_TYPE_OTHER = 0,
  GPU_CORE_DEVICE_TYPE_INTEGRATED,
  GPU_CORE_DEVICE_TYPE_DISCRETE,
  GPU_CORE_DEVICE_TYPE_VIRTUAL,
  GPU_CORE_DEVICE_TYPE_CPU          /* a software rasterizer such as llvmpipe or lavapipe */
};

/* The optional features (gpu_rt_feature has their meaning). The device has
 * the feature and the runtime has turned it on. */
typedef enum gpu_core_feature {
  GPU_CORE_FEATURE_STORAGE_8BIT = 0,
  GPU_CORE_FEATURE_TIMESTAMP_QUERY,
  GPU_CORE_FEATURE_SUBGROUPS,
  GPU_CORE_FEATURE_MEMORY_BUDGET,
  GPU_CORE_FEATURE_COUNT
} gpu_core_feature;

const char *gpu_core_device_name(void);      /* the device's own name */
const char *gpu_core_backend(void);          /* "Vulkan" */
long        gpu_core_device_api_major(void); /* the API version the device reports */
long        gpu_core_device_api_minor(void);
long        gpu_core_device_api_patch(void);
int64_t     gpu_core_max_workgroups(void);   /* the largest groups[0] of one dispatch */
int64_t     gpu_core_device_index(void);     /* which of gpu_core_devices() this is */
long        gpu_core_device_type(void);      /* a GPU_CORE_DEVICE_TYPE_ value */
long        gpu_core_has_feature(long feature);   /* 1 or 0; 0 for an unknown value */

/* "integrated", "discrete", "virtual", "cpu" or "other". Needs no context. */
const char *gpu_core_device_type_name(long type);

/* What this device allows in one layout (gpu_rt_limits has their meaning). */
int64_t gpu_core_max_storage_buffers(void);
int64_t gpu_core_max_uniform_buffers(void);
int64_t gpu_core_max_push_constant_size(void);
int64_t gpu_core_max_uniform_buffer_size(void);

/* The most bytes one storage buffer may have: the device's
 * maxStorageBufferRange, or less after gpu_core_test_limit_storage_buffers().
 * Vulkan guarantees 2^27 (128 MiB). A dispatch binds a storage buffer whole,
 * so gpu_core_buffer_create() refuses one whose memory, its size rounded up
 * to whole 32-bit words, is more, with GPU_CORE_ARGUMENT. The largest size
 * it creates is therefore this, rounded down to a multiple of 4. */
int64_t gpu_core_max_storage_buffer_size(void);

/* For tests only: make gpu_core_max_storage_buffer_size() `bytes`, so that
 * the core refuses what a device with that maxStorageBufferRange would. A
 * value above the device's own limit leaves that limit, and 0 or a negative
 * number is the device's limit again. Buffers that exist stay. Does not
 * start the context, and gpu_core_shutdown() forgets it. */
void gpu_core_test_limit_storage_buffers(int64_t bytes);

/* ---- Choosing the device ----
 *
 * Listing and choosing need Vulkan's instance and not the device, so
 * neither starts the context. */

/* List the devices of this machine, in index order: their number, or -1.
 * The list is kept until the next call, for the two functions after it. */
int64_t     gpu_core_devices(void);
const char *gpu_core_devices_name(int64_t index);   /* NULL past the end of the list */
long        gpu_core_devices_type(int64_t index);   /* a GPU_CORE_DEVICE_TYPE_ value */

/* Choose the device the context starts on: `index` when `by_index` is not
 * 0, else `name` (equal ignoring case, or else contained in the device's
 * name), else, when `name` is NULL, the default again (the environment
 * variable MRUBY_GPU_DEVICE, or the first device that is not a CPU). 0, or
 * -1: GPU_CORE_ARGUMENT when no device matches, and an earlier choice then
 * stays; GPU_CORE_ERROR when the context has started on another device;
 * GPU_CORE_DEVICE when the default is a MRUBY_GPU_DEVICE that matches
 * nothing. */
long gpu_core_device_choose(long by_index, int64_t index, const char *name);

/* ---- Buffers ----
 *
 * The handles are the handles of include/gpu_runtime.h under the core's
 * names: a gpu_rt_buffer * is a gpu_core_buffer *, and a gpu_rt_pipeline *
 * a gpu_core_pipeline *. Only the core looks inside. */
typedef struct gpu_rt_buffer   gpu_core_buffer;
typedef struct gpu_rt_pipeline gpu_core_pipeline;

#define GPU_CORE_BUFFER_STORAGE (1u << 0)   /* bound to a pipeline as a storage buffer */
#define GPU_CORE_BUFFER_UNIFORM (1u << 1)   /* bound to a pipeline as a uniform buffer */

typedef enum gpu_core_dtype {
  GPU_CORE_DTYPE_FLOAT32 = 0,
  GPU_CORE_DTYPE_UINT8,
  GPU_CORE_DTYPE_UINT16,
  GPU_CORE_DTYPE_INT32,
  GPU_CORE_DTYPE_COUNT
} gpu_core_dtype;

#define GPU_CORE_MAX_DIMS 4

size_t      gpu_core_dtype_size(long dtype);   /* 0 for a value that is not a dtype */
const char *gpu_core_dtype_name(long dtype);   /* "unknown" for a value that is not a dtype */

/* Create a buffer of `ndim` dimensions d0, d1, ... (outermost first; an
 * extent past `ndim` is ignored), of `dtype`, `size` bytes, used as `usage`
 * says. `size` and the shape relate as gpu_rt_buffer_desc describes: with
 * `ndim` 0 the buffer has one dimension of `size` / element size elements,
 * with `size` 0 the size comes from the shape, and when both are given they
 * must agree. Its contents are undefined. Starts the context.
 *
 * NULL on failure: GPU_CORE_ARGUMENT for a description that is not right,
 * GPU_CORE_OUT_OF_MEMORY when the device has no memory for it. Before that,
 * the collect hook may have run, and then the batch (README.md, "Memory and
 * the GC").
 *
 * The caller owns the buffer until gpu_core_buffer_release(). */
gpu_core_buffer *gpu_core_buffer_create(size_t size, uint32_t usage, long dtype, uint32_t ndim,
                                        uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3);

/* Give a buffer back. Never fails and never waits: a buffer that recorded
 * dispatches still use is freed after they have run. NULL is ignored. */
void gpu_core_buffer_release(gpu_core_buffer *buf);

/* What the buffer was created with. None of these fails or waits. */
size_t  gpu_core_buffer_size(const gpu_core_buffer *buf);    /* bytes */
long    gpu_core_buffer_dtype(const gpu_core_buffer *buf);
long    gpu_core_buffer_ndim(const gpu_core_buffer *buf);    /* 1 .. GPU_CORE_MAX_DIMS */
int64_t gpu_core_buffer_dim(const gpu_core_buffer *buf, long axis);   /* 0 past ndim */
size_t  gpu_core_buffer_count(const gpu_core_buffer *buf);   /* elements */
long    gpu_core_buffer_usage(const gpu_core_buffer *buf);   /* GPU_CORE_BUFFER_ bits */

/* One number a gem may keep with a buffer, 0 when it is created. The core
 * does not read it. */
uint32_t gpu_core_buffer_tag(const gpu_core_buffer *buf);
void     gpu_core_buffer_set_tag(gpu_core_buffer *buf, uint32_t tag);

/* Map the buffer for reading and writing gpu_core_buffer_size() bytes.
 * Recorded dispatches that touch it run first. NULL on failure. Unmap before
 * the next dispatch that uses the buffer, and do not map a buffer twice. */
void *gpu_core_buffer_map(gpu_core_buffer *buf);
void  gpu_core_buffer_unmap(gpu_core_buffer *buf);

/* Run the batch if a recorded dispatch touches `buf`, and wait for it.
 * 0 or -1. */
long gpu_core_buffer_sync(gpu_core_buffer *buf);

/* ---- Pipelines ---- */

/* Create a compute pipeline from `spirv_size` bytes of SPIR-V with the
 * entry point "main", against the layout gpu_rt_layout describes:
 * `storage_buffers` storage buffers at bindings 0.., then `uniform_buffers`
 * uniform buffers, and a push-constant block of `push_constant_size` bytes.
 * `label` names it in messages; it is copied, and may be NULL. Pipelines are
 * cached as gpu_rt_pipeline_create() describes. Starts the context.
 *
 * NULL on failure: GPU_CORE_ARGUMENT for a layout this device cannot
 * provide; otherwise GPU_CORE_COMPILE, or the kind the VkResult stands for,
 * with gpu_core_last_error_operation() and _reason() set. */
gpu_core_pipeline *gpu_core_pipeline_create(const void *spirv, size_t spirv_size,
                                            uint32_t storage_buffers,
                                            uint32_t push_constant_size,
                                            uint32_t uniform_buffers, const char *label);

/* Give a pipeline back. Never fails and never waits. NULL is ignored. */
void gpu_core_pipeline_release(gpu_core_pipeline *pipeline);

/* How many pipelines the device holds for the handles that are alive. */
long gpu_core_pipeline_count(void);

/* ---- Dispatch ---- */

/* As gpu_rt_dispatch_desc. */
typedef struct gpu_core_dispatch_desc {
  gpu_core_pipeline *pipeline;
  gpu_core_buffer  **buffers;              /* the storage buffers, in binding order */
  uint32_t           buffer_count;
  const void        *push_constants;
  uint32_t           push_constant_size;
  uint32_t           groups[3];            /* a 0 in y or z means 1 */
  const char        *label;                /* NULL: the pipeline's */
  gpu_core_buffer  **uniform_buffers;
  uint32_t           uniform_buffer_count;
} gpu_core_dispatch_desc;

/* Record one dispatch into the batch; with the sync mode eager, run it.
 * 0, or -1: GPU_CORE_ARGUMENT when the description does not fit the
 * pipeline or the device, a GPU kind when the device fails. */
long gpu_core_dispatch(const gpu_core_dispatch_desc *desc);

/* Run everything recorded and wait for it. 0 or -1. */
long gpu_core_sync(void);

/* Dispatches recorded and not yet run. */
long gpu_core_pending(void);

/* 1 when every dispatch runs at once (eager), 0 when they are recorded
 * until a result is needed (deferred, the default). */
long gpu_core_sync_mode(void);

/* Setting eager runs what is recorded. 0 or -1. */
long gpu_core_set_sync_mode(long eager);

/* ---- Memory ----
 *
 * What the buffers hold on the device, and what the core did about it
 * (README.md, "Memory and the GC" and "The buffer pool"). */
typedef enum gpu_core_memory_stat {
  GPU_CORE_MEMORY_BYTES = 0,       /* the buffers in use, those that wait for the batch included */
  GPU_CORE_MEMORY_BUFFERS,         /* how many buffers that is */
  GPU_CORE_MEMORY_PEAK_BYTES,      /* the most BYTES + POOL_BYTES has been */
  GPU_CORE_MEMORY_HEAP_BYTES,      /* the heap buffers come from, or its budget if smaller */
  GPU_CORE_MEMORY_GC_THRESHOLD,    /* the growth that starts a collection; 0: never */
  GPU_CORE_MEMORY_GC_RUNS,         /* collections the core started */
  GPU_CORE_MEMORY_GC_RETRIES,      /* of those, after an allocation failed */
  GPU_CORE_MEMORY_LIMIT,           /* gpu_core_set_memory_limit(); 0: none */
  GPU_CORE_MEMORY_POOL_BYTES,      /* freed buffers that wait in the pool */
  GPU_CORE_MEMORY_POOL_BUFFERS,
  GPU_CORE_MEMORY_POOL_LIMIT,      /* the most the pool keeps; 0: no pool */
  GPU_CORE_MEMORY_POOL_HITS,       /* buffers taken from the pool */
  GPU_CORE_MEMORY_POOL_MISSES,     /* buffers the device created */
  GPU_CORE_MEMORY_GC_STRESS,       /* 1: GPU_CORE_GC_STRESS turned the stress switch on when the
                                    * core started, and it collects before every creation too */
  GPU_CORE_MEMORY_STAT_COUNT
} gpu_core_memory_stat;

/* One of the numbers above, at most INT64_MAX; -1 for an unknown stat. */
int64_t gpu_core_memory(long stat);

/* The growth of the buffers that starts a collection: `bytes`, 0 for never,
 * or a negative number for the default (an eighth of the heap, at most
 * 256 MiB). Does not start the context. */
void gpu_core_set_gc_threshold(int64_t bytes);

/* The most device memory the buffers, the pool included, may hold; 0 for no
 * limit. Beyond it the core behaves as a device with no memory left.
 * Empties the pool. Does not start the context. */
void gpu_core_set_memory_limit(int64_t bytes);

/* The most device memory the pool keeps: `bytes`, 0 for no pool, or a
 * negative number for the default (the GC threshold). Does not start the
 * context. */
void gpu_core_set_pool_limit(int64_t bytes);

#ifdef __cplusplus
}
#endif

#endif
