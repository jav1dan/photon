#pragma once

/* ABI 5. Single-threaded Linux x86-64 CLI. All sizes are element counts
 * unless named bytes. IDs are opaque and belong to their creating context. */
typedef struct photon_context photon_context;
typedef unsigned long long photon_id;
typedef enum {
  PHOTON_OK = 0,
  PHOTON_INVALID_ARGUMENT = 1,
  PHOTON_INVALID_HANDLE = 2,
  PHOTON_DRIVER_ERROR = 3,
  PHOTON_COMPILATION_ERROR = 4,
  PHOTON_OUT_OF_MEMORY = 5,
  PHOTON_EXECUTION_ERROR = 6,
  PHOTON_INTERNAL_ERROR = 7,
  PHOTON_DRIVER_UNAVAILABLE = 8
} photon_status;

typedef struct {
  char name[256];
  photon_id memory_bytes;
  int major;
  int minor;
  int max_grid_x;
  int max_threads_per_block;
  int driver_version;
} photon_device;

int photon_abi_version(void);
/* Valid on this thread until the next operation. */
const char *photon_last_error(void);
int photon_device_count(int *out);
int photon_device_info(int ordinal, photon_device *out);
int photon_context_create(photon_context **out);
int photon_context_create_on(int ordinal, photon_context **out);
/* Default element width in bytes: 1, 4 or 8. Map entries are photon_map_u8,
 * photon_map_f32 and photon_map; the names encode the output width, not the
 * element type. Buffers, outputs of reductions and compactions, and map
 * outputs of photon_module_load_layout use this width; the _typed
 * functions and photon_map_load choose another. Legacy constructors
 * select 8. */
int photon_context_create_typed(int ordinal, unsigned width,
                                photon_context **out);
int photon_context_destroy(photon_context *ctx);
/* Device bytes available to this context, including its buffer pool. */
int photon_free_memory(photon_context *ctx, photon_id *bytes);
/* Freed buffers return to a per-context pool for reuse by buffers of the
 * same size, up to a quarter of device memory. Trim frees the pool. */
int photon_trim(photon_context *ctx);
/* Wait for queued work and report a kernel failure that deferred mode
 * collected. */
int photon_synchronize(photon_context *ctx);
/* Deferred mode (enabled = 1) queues launches without waiting for them.
 * Kernel failures surface at the next download, photon_synchronize or
 * when deferred mode ends (enabled = 0), which waits for the queue. */
int photon_defer(photon_context *ctx, int enabled);

/* Trusted PHoton-generated source. Module loading copies the code. */
int photon_nvrtc_version(int *major, int *minor);
/* Thread-local text, valid until the next target compilation. NULL on error. */
const char *photon_compile_target(const char *source, int major, int minor);
/* Argument layout uses b for buffer IDs and s for scalar bits in an
 * eight-byte slot (Float32 in the low word). Empty selects all buffers.
 * t passes a table buffer whose length need not match, and must be
 * followed by an s slot that carries its length. */
int photon_module_load_layout(photon_context *ctx, const char *ptx,
                              const char *layout, photon_id *module);
/* Reductions consume a nonempty buffer and return a new one-element buffer. */
int photon_reduction_load(photon_context *ctx, const char *ptx,
                          photon_id *module);
int photon_reduce(photon_context *ctx, photon_id module, photon_id input,
                  photon_id *out);
/* Compaction keeps values whose mask element is nonzero, including NaN, in
 * input order. Both inputs have equal lengths. The output may be empty. */
int photon_compaction_load(photon_context *ctx, const char *ptx,
                           photon_id *module);
int photon_compact(photon_context *ctx, photon_id module, photon_id values,
                   photon_id mask, photon_id *out, photon_id *count);
/* Fused filter: the PTX evaluates a bool kernel in its compaction kernels.
 * Layout follows photon_module_load_layout and must start with a buffer,
 * which supplies the kept values. Inputs follow photon_kernel_launch. */
int photon_filter_load(photon_context *ctx, const char *ptx,
                       const char *layout, photon_id *module);
int photon_filter(photon_context *ctx, photon_id module,
                  const photon_id *inputs, unsigned int arity, photon_id *out,
                  photon_id *count);
/* Fused map-reduce: the PTX evaluates a kernel in its first reduction pass
 * and stores no map results. Layout follows photon_module_load_layout.
 * Inputs follow photon_kernel_launch and must be nonempty. The output is a
 * new one-element buffer. */
int photon_map_reduce_load(photon_context *ctx, const char *ptx,
                           const char *layout, photon_id *module);
/* Block operations on one initialized buffer, with modules of the
 * matching kind. A scan returns the inclusive scan in the module width. A
 * histogram counts integer values in [0, bins) into bins 64-bit counters
 * and fails on other values. A sort returns the elements in ascending key
 * order and keeps equal keys in input order; the module width must match
 * the input. An argsort returns the 32-bit input positions of the elements
 * in that order, for at most 2^32 elements and a module width of 4. */
int photon_scan(photon_context *ctx, photon_id module, photon_id input,
                photon_id *out);
int photon_histogram(photon_context *ctx, photon_id module, photon_id input,
                     photon_id bins, photon_id *out);
int photon_sort(photon_context *ctx, photon_id module, photon_id input,
                photon_id *out);
int photon_argsort(photon_context *ctx, photon_id module, photon_id input,
                   photon_id *out);
/* Row-major matrices: out = a b for a of m x k and b of k x n, with a
 * matmul module of their element type. */
int photon_matmul(photon_context *ctx, photon_id module, photon_id a,
                  photon_id b, photon_id m, photon_id n, photon_id k,
                  photon_id *out);
/* Row-major rows x columns input to its columns x rows transpose. */
int photon_transpose(photon_context *ctx, photon_id module, photon_id input,
                     photon_id rows, photon_id columns, photon_id *out);
int photon_map_reduce(photon_context *ctx, photon_id module,
                      const photon_id *inputs, unsigned int arity,
                      photon_id *out);
typedef enum {
  PHOTON_MODULE_MAP = 0,
  PHOTON_MODULE_REDUCTION = 1,
  PHOTON_MODULE_COMPACTION = 2,
  PHOTON_MODULE_MAP_REDUCTION = 3,
  PHOTON_MODULE_SCAN = 4,
  PHOTON_MODULE_HISTOGRAM = 5,
  PHOTON_MODULE_SORT = 6,
  PHOTON_MODULE_MATMUL = 7,
  PHOTON_MODULE_TRANSPOSE = 8,
  PHOTON_MODULE_ARGSORT = 9
} photon_module_kind;

/* Load any generated module by its entry name. Compaction modules also
 * define entry_scan and entry_scatter, map-reduction modules entry_fold,
 * scan modules entry_acc and entry_add, and sort and argsort modules entry_scatter,
 * entry_counts_acc and entry_counts_add. Outputs and reduction passes have width bytes per element
 * (1, 4 or 8). Layouts follow photon_module_load_layout; reductions take
 * an empty layout. Launch with the operation that matches the kind. */
int photon_module_load_entry(photon_context *ctx, const char *ptx,
                             const char *entry, const char *layout, int kind,
                             unsigned width, photon_id *module);
/* A map module whose output elements have width bytes (1, 4 or 8). The
 * entry name follows that width. Input buffers may have any width. */
int photon_map_load(photon_context *ctx, const char *ptx, const char *layout,
                    unsigned width, photon_id *module);
int photon_module_load_ptx(photon_context *ctx, const char *ptx,
                           photon_id *module);
int photon_compile(photon_context *ctx, const char *source, photon_id *code);
int photon_compiled_code_free(photon_context *ctx, photon_id code);
int photon_module_load(photon_context *ctx, photon_id code, photon_id *module);
int photon_module_unload(photon_context *ctx, photon_id module);

/* Allocation is uninitialized. Upload or download exactly count doubles. */
int photon_buffer_alloc(photon_context *ctx, photon_id count, photon_id *out);
/* Allocate and initialize entirely on the device. */
int photon_buffer_zeros(photon_context *ctx, photon_id count, photon_id *out);
/* As photon_buffer_zeros and photon_upload, with elements of width bytes. */
int photon_buffer_zeros_typed(photon_context *ctx, photon_id count,
                              unsigned width, photon_id *out);
int photon_upload_typed(photon_context *ctx, const char *bytes,
                        photon_id count, unsigned width, photon_id *out);
int photon_buffer_upload(photon_context *ctx, photon_id buffer,
                         const char *bytes, photon_id count);
int photon_buffer_download(photon_context *ctx, photon_id buffer, char *bytes,
                           photon_id count);
int photon_buffer_free(photon_context *ctx, photon_id buffer);

/* Synchronous. Inputs are in declaration order. Success publishes a new buffer.
 * The kernel tail is (output, count, status). */
int photon_kernel_launch(photon_context *ctx, photon_id module,
                         const photon_id *inputs, unsigned int arity,
                         photon_id *out);

/* Synchronous launch with CUDA event timing. Empty input takes zero ms. */
int photon_kernel_profile(photon_context *ctx, photon_id module,
                          const photon_id *inputs, unsigned int arity,
                          photon_id *out, float *milliseconds);

/* ABI 2 convenience operations used by the PHP bridge. */
int photon_upload(photon_context *ctx, const char *bytes, photon_id count,
                  photon_id *out);
int photon_download(photon_context *ctx, photon_id buffer, char *bytes,
                    photon_id count);
int photon_release(photon_context *ctx, photon_id buffer);
int photon_map(photon_context *ctx, const char *source, const photon_id *inputs,
               unsigned int arity, photon_id *out);
