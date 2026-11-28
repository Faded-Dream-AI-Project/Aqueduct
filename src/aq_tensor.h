// aq_tensor.h — Aqueduct tensor library: shapes, views, CPU kernels.
// Tensors are dense row-major float32. Views share storage (offset+strides),
// enabling zero-copy slicing for attention windows and batch views.
#ifndef AQ_TENSOR_H
#define AQ_TENSOR_H

#include "aq_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aq_tensor aq_tensor;
typedef struct aq_device aq_device;

// Maximum tensor rank (batch, time, heads, dim, ...). 8 is plenty.
#define AQ_MAX_RANK 8

// ------------------------------------------------------------- device API
// A "device" is a compute target. cpu: pure C kernels. vulkan: SPIR-V
// compute via the aq_vk module. The device vtable is how Aqueduct routes
// work; layer streaming decides *where* tensors live, not the op itself.
typedef enum {
    AQ_DEVICE_CPU = 0,
    AQ_DEVICE_VULKAN,
} aq_device_kind;

// Op dispatch: implement for new backends. All ops are f32 in v0.1.
typedef struct aq_device_ops {
    // out = a @ b  (2-D matmul; a: MxK row-major, b: KxN row-major, out MxN)
    void (*matmul_f32)(const float *a, const float *b, float *out,
                       int M, int K, int N, int transpose_b);
    // out(K,N) = a(M,K)^T @ b(M,N)  — "transpose-first" matmul for gradients
    void (*matmul_at_b_f32)(const float *a, const float *b, float *out,
                            int M, int K, int N);
    // dst[i] = src[i] * scale (elementwise, n elements)
    void (*scale_f32)(float *dst, const float *src, float scale, size_t n);
    // Horizontal sum
    float (*sum_f32)(const float *x, size_t n);
    // Fused softmax over last dim: x (n_rows x row_len) -> probs
    void (*softmax_f32)(float *x, size_t n_rows, size_t row_len);
    // LayerNorm forward: mean/var over last dim, normalize, scale+shift
    void (*layernorm_f32)(const float *x, const float *gain, const float *bias,
                          float *out, int rows, int dim, float eps);
    // RMSNorm forward
    void (*rmsnorm_f32)(const float *x, const float *gain,
                        float *out, int rows, int dim, float eps);
    // GELU tanh-approx, in place
    void (*gelu_f32)(float *x, size_t n);
    // SiLU in place
    void (*silu_f32)(float *x, size_t n);
    // RoPE: apply rotary position embedding to q,k of one head layout.
    void (*rope_f32)(float *q, float *k, int n_heads, int head_dim, int n_kv_heads,
                     int seq_len, int rope_theta);
    // Elementwise add
    void (*add_f32)(float *dst, const float *a, const float *b, size_t n);
    // Elementwise mul
    void (*mul_f32)(float *dst, const float *a, const float *b, size_t n);
    // x[ids] += y  scatter-add
    void (*index_add_f32)(float *x, const int *ids, const float *y, int n_ids, int inner);
    // Argmax over last dim
    void (*argmax_f32)(const float *x, int rows, int cols, int *out);
    // Silu*gate fused: out = silu(x) * y
    void (*silu_mul_f32)(float *out, const float *x, const float *y, size_t n);
    // Distributed gather of rows: out[i,:] = src[ord[i],:]
    void (*gather_rows_f32)(float *out, const float *src, const int *ord, int rows, int cols);
} aq_device_ops;

struct aq_device {
    aq_device_kind kind;
    const char *name;           // "cpu", "vulkan/llvmpipe", ...
    aq_device_ops ops;
    void *backend;              // aq_vk_ctx for vulkan
    uint64_t tensor_bytes_allocated; // stats
};

// The global CPU device (always available). Call aq_device_cpu() once first.
aq_device *aq_device_cpu(void);
// Try to create a Vulkan device. NULL + errbuf on failure (no loader, no
// ICD, ...). caller frees errbuf content? errbuf is caller-provided array.
aq_device *aq_device_vulkan_try(const char **detail, char *errbuf, size_t errlen);
void       aq_device_destroy(aq_device *dev);

// ------------------------------------------------------------------ tensor
typedef enum { AQ_F32 = 0, AQ_F16 } aq_dtype;

struct aq_tensor {
    int rank;
    int64_t shape[AQ_MAX_RANK];     // elements per dim
    int64_t stride[AQ_MAX_RANK];    // in elements. stride[rank-1] == 1.
    int64_t offset;                 // element offset into storage
    aq_dtype dtype;
    aq_device *dev;                 // where the data lives
    float *data;                    // host-visible pointer (CPU or host-mapped)
    size_t nbytes;                  // storage bytes this tensor owns (0 for views)
    int owns_storage;
    int refcount;                   // simple refcounting for views
    struct aq_tensor *parent;       // non-NULL for views: keeps storage alive
    const char *name;               // optional label, for logs/debug
    void *grad;                     // float* gradient, allocated by autograd
    int requires_grad;
};

// Create a new dense tensor filled with zeros. Storage is budget-accounted.
aq_tensor *aq_t_create(aq_device *dev, int rank, const int64_t *shape);
// Create without zeroing (dirty) for speed.
aq_tensor *aq_t_create_dirty(aq_device *dev, int rank, const int64_t *shape);
// Wrap existing memory (no copy, not owned). data must stay alive.
aq_tensor *aq_t_wrap(aq_device *dev, int rank, const int64_t *shape, float *data);
// Wrap f16 storage: still f32 math, but storage reads use half_to_float.
aq_tensor *aq_t_wrap_f16(aq_device *dev, int rank, const int64_t *shape, void *f16data);
// View sharing storage. Returns tensor with same data, new shape/offset.
aq_tensor *aq_t_view(aq_tensor *t, int rank, const int64_t *shape, const int64_t *offsets);
// 2-D view of storage as (rows, cols) starting at element offset.
aq_tensor *aq_t_view2d(aq_tensor *t, int64_t rows, int64_t cols, int64_t elem_offset);
// Increment refcount; returns t.
aq_tensor *aq_t_retain(aq_tensor *t);
// Drop a reference; frees storage when it hits zero.
void aq_t_free(aq_tensor *t);
size_t aq_t_nbytes_storage(const aq_tensor *t);
int64_t aq_t_numel(const aq_tensor *t);
int     aq_t_is_contiguous(const aq_tensor *t);
// Copy element-by-element from another tensor (auto dequant on read).
int     aq_t_copy_from(aq_tensor *dst, const aq_tensor *src);

// Make a compact copy (materializes views / f16 -> f32).
aq_tensor *aq_t_clone(const aq_tensor *t);

// In-place zero of all elements (respects views/offset).
void aq_t_zero(aq_tensor *t);
// Fill with constant
void aq_t_fill(aq_tensor *t, float v);
// Random normal / uniform via explicit RNG
void aq_t_randn(aq_tensor *t, aq_rng *rng, float mean, float std);
void aq_t_uniform(aq_tensor *t, aq_rng *rng, float lo, float hi);

// ---------------------------------------------------------- shape utilities
// Row-major index -> flat element index (accounts offset).
int64_t aq_t_idx(const aq_tensor *t, ...);          // variadic index
// Total elements across a range of dims (e.g. batch dims).
int64_t aq_t_numel_range(const aq_tensor *t, int from, int to);
// Reshape (contiguous only): returns new view, same storage.
aq_tensor *aq_t_reshape(aq_tensor *t, int rank, const int64_t *shape);
// Permute dims (returns view with new strides). perm[i] = old dim that
// becomes new dim i.
aq_tensor *aq_t_permute(aq_tensor *t, const int *perm);
// Transpose last two dims (view).
aq_tensor *aq_t_transpose2d(aq_tensor *t);
// Slice along dim 0 [lo,hi)
aq_tensor *aq_t_slice_rows(aq_tensor *t, int64_t lo, int64_t hi);

// ------------------------------------------------------------------- ops
// All ops return freshly-allocated outputs (contiguous) unless noted.
// Where an op needs a gradient the autograd layer (aq_autograd.h) wraps
// these raw kernels.

// 2-D matmul of contiguous matrices. a: (M,K) b: (K,N) -> (M,N).
// If transpose_b, b is (N,K) and we compute a @ b^T.
aq_tensor *aq_op_matmul(aq_tensor *a, aq_tensor *b, int transpose_b);
// same but writes into caller-provided out (must be contiguous (M,N))
void aq_op_matmul_out(aq_tensor *a, aq_tensor *b, int transpose_b, aq_tensor *out);
// out(K,N) = a(M,K)^T @ b(M,N)
void aq_op_matmul_at_b(const float *a, const float *b, float *out,
                       int M, int K, int N, aq_device *dev);

// Softmax over the last dimension (in place).
void aq_op_softmax_inplace(aq_tensor *x);
// Cross-entropy against integer targets with optional ignore_index.
// logits: (B,T,V) targets: (B,T). Returns mean loss over non-ignored.
// If grad_out != NULL: writes dL/dlogits into it (softmax - onehot scaled).
// weight_per_pos: optional per-position weight (length = rows), used by RL.
double aq_op_cross_entropy(aq_tensor *logits, const int *targets, int ignore_index,
                           float *grad_out, const double *weight_per_pos);
// LayerNorm / RMSNorm (in place on x, or into out).
void aq_op_layernorm(aq_tensor *x, aq_tensor *gain, aq_tensor *bias,
                     aq_tensor *out, float eps);
void aq_op_rmsnorm(aq_tensor *x, aq_tensor *gain, aq_tensor *out, float eps);
// GELU (tanh approx), SiLU — in place.
void aq_op_gelu(aq_tensor *x);
void aq_op_silu(aq_tensor *x);
// dst = a + b (elementwise; dst may alias a or b)
void aq_op_add(aq_tensor *dst, aq_tensor *a, aq_tensor *b);
void aq_op_mul(aq_tensor *a, aq_tensor *b);
// sum over all elements
double aq_op_sum(aq_tensor *x);
// Copy rows: out[i,:] = src[ord[i],:] for ord of length `rows`.
void aq_op_gather_rows(aq_tensor *out, aq_tensor *src, const int *ord, int rows);
// out = silu(a) * b
void aq_op_silu_mul(aq_tensor *out, aq_tensor *a, aq_tensor *b);
// Argmax along last dim; out has `rows` ints.
void aq_op_argmax(aq_tensor *x, int *out);
// Scale in place
void aq_op_scale(aq_tensor *x, float s);

// f16 conversion helpers (IEEE 754 half). Round-to-nearest-even.
uint16_t aq_f32_to_f16(float f);
float    aq_f16_to_f32(uint16_t h);
// Dequantize helper used by eval paths (see aq_format.h for quant types).
void aq_dequant_row_q8_0(const void *src, float *dst, int n);

// --------------------------------------------------------------- threading
// Global thread pool for CPU kernels (blocked matmul etc.). Default: number
// of online processors. Set 0 or 1 for single-threaded (tests).
int  aq_threads_default(void);
void aq_threads_set(int n);
int  aq_threads_get(void);
// Run fn(opaque) across n_threads, each handling rows [lo,hi) it computes.
typedef void (*aq_parallel_fn)(void *arg, int tid, int64_t lo, int64_t hi);
void aq_parallel_for(int64_t n, int grain, aq_parallel_fn fn, void *arg);

// Multiplies into the global CPU ops table (used by bench and tests).
extern aq_device_ops aq_cpu_ops;
extern aq_device *g_aq_cpu_dev;
// Gathers device list for CLI: fills up to cap entries, returns count.
int aq_device_enumerate(aq_device **out, int cap);

#ifdef __cplusplus
}
#endif
#endif // AQ_TENSOR_H
