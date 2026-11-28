// aq_tensor.c — tensor storage, views, CPU kernels, thread pool.
#define _GNU_SOURCE
#include "aq_tensor.h"
#include "aq_vk.h"
#include <pthread.h>
#include <unistd.h>

// ---------------------------------------------------------------- device
aq_device_ops aq_cpu_ops;
aq_device *g_aq_cpu_dev;

// ---- matmul worker context (function-pointer style, portable C99) ----
typedef struct {
    const float *a, *b; float *out;
    int M, K, N, tb;
} mm_ctx;

static void mm_rows_plain(void *argp, int tid, int64_t lo, int64_t hi) {
    (void)tid;
    mm_ctx *c = (mm_ctx *)argp;
    const int K = c->K, N = c->N;
    const float *a = c->a, *b = c->b;
    float *out = c->out;
    for (int64_t i = lo; i < hi; i++) {
        const float * restrict ar = a + (size_t)i * K;
        float * restrict orow = out + (size_t)i * N;
        memset(orow, 0, sizeof(float) * (size_t)N);
        for (int k = 0; k < K; k++) {
            float av = ar[k];
            const float * restrict br = b + (size_t)k * N;
            for (int j = 0; j < N; j++) orow[j] += av * br[j];
        }
    }
}

static void mm_rows_tb(void *argp, int tid, int64_t lo, int64_t hi) {
    // out(M,N) = a(M,K) @ b^T where b is stored (N,K)
    (void)tid;
    mm_ctx *c = (mm_ctx *)argp;
    const int K = c->K, N = c->N;
    const float *a = c->a, *b = c->b;
    float *out = c->out;
    for (int64_t i = lo; i < hi; i++) {
        const float * restrict ar = a + (size_t)i * K;
        float * restrict orow = out + (size_t)i * N;
        for (int j = 0; j < N; j++) {
            const float * restrict br = b + (size_t)j * K;
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += ar[k] * br[k];
            orow[j] = acc;
        }
    }
}

static void cpu_matmul(const float *a, const float *b, float *out,
                       int M, int K, int N, int tb) {
    if (M <= 0 || N <= 0) return;
    if (K == 0) { memset(out, 0, sizeof(float) * (size_t)M * N); return; }
    mm_ctx c = { a, b, out, M, K, N, tb };
    // grain 8 rows: amortize dispatch, still fine-grained for small M
    aq_parallel_for(M, 8, tb ? mm_rows_tb : mm_rows_plain, &c);
}

static void mm_rows_atb(void *argp, int tid, int64_t lo, int64_t hi) {
    // out(K,N) += a(M,K)^T @ b(M,N): out[k,n] += sum_m a[m,k] * b[m,n]
    // Accumulation (no zeroing) lets GQA heads and multi-use gradients sum
    // into the same destination buffer.
    (void)tid;
    mm_ctx *c = (mm_ctx *)argp;
    const int M = c->M, K = c->K, N = c->N;
    const float *a = c->a, *b = c->b;
    float *out = c->out;
    for (int64_t k = lo; k < hi; k++) {
        float * restrict orow = out + (size_t)k * N;
        for (int m = 0; m < M; m++) {
            float av = a[(size_t)m * K + k];
            const float * restrict br = b + (size_t)m * N;
            for (int n = 0; n < N; n++) orow[n] += av * br[n];
        }
    }
}

void aq_cpu_matmul_at_b(const float *a, const float *b, float *out,
                        int M, int K, int N);
static void cpu_matmul_at_b(const float *a, const float *b, float *out,
                            int M, int K, int N) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    mm_ctx c = { a, b, out, M, K, N, 0 };
    aq_parallel_for(K, 8, mm_rows_atb, &c);
}

static void cpu_scale(float *dst, const float *src, float s, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = src[i] * s;
}
static float cpu_sum(const float *x, size_t n) {
    double acc = 0;
    for (size_t i = 0; i < n; i++) acc += x[i];
    return (float)acc;
}
static void cpu_softmax(float *x, size_t rows, size_t row_len) {
    if (row_len == 0) return;
    for (size_t r = 0; r < rows; r++) {
        float * restrict row = x + r * row_len;
        float mx = row[0];
        for (size_t i = 1; i < row_len; i++) if (row[i] > mx) mx = row[i];
        double sum = 0;
        for (size_t i = 0; i < row_len; i++) { row[i] = expf(row[i] - mx); sum += row[i]; }
        float inv = (float)(1.0 / (sum + 1e-30));
        for (size_t i = 0; i < row_len; i++) row[i] *= inv;
    }
}
static void ln_rows(void *argp, int tid, int64_t lo, int64_t hi);
typedef struct {
    const float *x, *gain, *bias; float *out; int dim; float eps;
} ln_ctx;

static void cpu_layernorm(const float *x, const float *gain, const float *bias,
                          float *out, int rows, int dim, float eps) {
    ln_ctx c = { x, gain, bias, out, dim, eps };
    aq_parallel_for(rows, 4, ln_rows, &c);
}
static void ln_rows(void *argp, int tid, int64_t lo, int64_t hi) {
    (void)tid;
    ln_ctx *c = (ln_ctx *)argp;
    const int dim = c->dim;
    for (int64_t r = lo; r < hi; r++) {
        const float * restrict xr = c->x + (size_t)r * dim;
        float * restrict orow = c->out + (size_t)r * dim;
        double sum = 0;
        for (int i = 0; i < dim; i++) sum += xr[i];
        float mean = (float)(sum / dim);
        double var = 0;
        for (int i = 0; i < dim; i++) { float d = xr[i] - mean; var += (double)d * d; }
        var /= dim;
        float inv = 1.0f / sqrtf((float)var + c->eps);
        for (int i = 0; i < dim; i++)
            orow[i] = (xr[i] - mean) * inv * c->gain[i] + c->bias[i];
    }
}

typedef struct { const float *x, *gain; float *out; int dim; float eps; } rms_ctx;
static void rms_rows(void *argp, int tid, int64_t lo, int64_t hi) {
    (void)tid;
    rms_ctx *c = (rms_ctx *)argp;
    const int dim = c->dim;
    for (int64_t r = lo; r < hi; r++) {
        const float * restrict xr = c->x + (size_t)r * dim;
        float * restrict orow = c->out + (size_t)r * dim;
        double ms = 0;
        for (int i = 0; i < dim; i++) ms += (double)xr[i] * xr[i];
        float inv = 1.0f / sqrtf((float)(ms / dim) + c->eps);
        for (int i = 0; i < dim; i++) orow[i] = xr[i] * inv * c->gain[i];
    }
}
static void cpu_rmsnorm(const float *x, const float *gain,
                        float *out, int rows, int dim, float eps) {
    rms_ctx c = { x, gain, out, dim, eps };
    aq_parallel_for(rows, 4, rms_rows, &c);
}

static float gelu_tanh(float x) {
    const float kBeta = 0.7978845608028654f; // sqrt(2/pi)
    float x3 = x * x * x;
    float t = tanhf(kBeta * (x + 0.044715f * x3));
    return 0.5f * x * (1.f + t);
}
static float silu(float x) { return x / (1.f + expf(-x)); }

static void cpu_gelu(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = gelu_tanh(x[i]); }
static void cpu_silu(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = silu(x[i]); }
static void cpu_add(float *dst, const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = a[i] + b[i];
}
static void cpu_mul(float *dst, const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = a[i] * b[i];
}
static void cpu_index_add(float *x, const int *ids, const float *y, int n_ids, int inner) {
    for (int r = 0; r < n_ids; r++) {
        float * restrict dst = x + (size_t)ids[r] * inner;
        const float * restrict src = y + (size_t)r * inner;
        for (int i = 0; i < inner; i++) dst[i] += src[i];
    }
}
static void cpu_argmax(const float *x, int rows, int cols, int *out) {
    for (int r = 0; r < rows; r++) {
        const float *row = x + (size_t)r * cols;
        int best = 0; float bv = row[0];
        for (int c = 1; c < cols; c++) if (row[c] > bv) { bv = row[c]; best = c; }
        out[r] = best;
    }
}
static void cpu_silu_mul(float *out, const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = silu(a[i]) * b[i];
}
static void cpu_gather_rows(float *out, const float *src, const int *ord, int rows, int cols) {
    for (int r = 0; r < rows; r++)
        memcpy(out + (size_t)r * cols, src + (size_t)ord[r] * cols, sizeof(float) * (size_t)cols);
}

static void cpu_rope(float *q, float *k, int n_heads, int head_dim, int n_kv_heads,
                     int seq_len, int rope_theta) {
    // q: (seq_len, n_heads, head_dim), k: (seq_len, n_kv_heads, head_dim).
    // Rotary pairs (2i, 2i+1) rotate by t * theta^(-2i/head_dim).
    const float base = (float)rope_theta;
    for (int t = 0; t < seq_len; t++) {
        for (int h = 0; h < n_heads; h++) {
            float *qr = q + ((size_t)t * n_heads + h) * head_dim;
            for (int i = 0; i < head_dim; i += 2) {
                float freq = powf(base, -(float)i / (float)head_dim);
                float ang = (float)t * freq;
                float cs = cosf(ang), sn = sinf(ang);
                float x0 = qr[i], x1 = qr[i + 1];
                qr[i]     = x0 * cs - x1 * sn;
                qr[i + 1] = x0 * sn + x1 * cs;
            }
        }
        for (int h = 0; h < n_kv_heads; h++) {
            float *kr = k + ((size_t)t * n_kv_heads + h) * head_dim;
            for (int i = 0; i < head_dim; i += 2) {
                float freq = powf(base, -(float)i / (float)head_dim);
                float ang = (float)t * freq;
                float cs = cosf(ang), sn = sinf(ang);
                float x0 = kr[i], x1 = kr[i + 1];
                kr[i]     = x0 * cs - x1 * sn;
                kr[i + 1] = x0 * sn + x1 * cs;
            }
        }
    }
}

aq_device *aq_device_cpu(void) {
    if (g_aq_cpu_dev) return g_aq_cpu_dev;
    aq_device *d = (aq_device *)aq_alloc(1, sizeof *d);
    memset(d, 0, sizeof *d);
    d->kind = AQ_DEVICE_CPU;
    d->name = "cpu";
    aq_cpu_ops.matmul_f32     = cpu_matmul;
    aq_cpu_ops.matmul_at_b_f32= cpu_matmul_at_b;
    aq_cpu_ops.scale_f32      = cpu_scale;
    aq_cpu_ops.sum_f32        = cpu_sum;
    aq_cpu_ops.softmax_f32    = cpu_softmax;
    aq_cpu_ops.layernorm_f32  = cpu_layernorm;
    aq_cpu_ops.rmsnorm_f32    = cpu_rmsnorm;
    aq_cpu_ops.gelu_f32       = cpu_gelu;
    aq_cpu_ops.silu_f32       = cpu_silu;
    aq_cpu_ops.rope_f32       = cpu_rope;
    aq_cpu_ops.add_f32        = cpu_add;
    aq_cpu_ops.mul_f32        = cpu_mul;
    aq_cpu_ops.index_add_f32  = cpu_index_add;
    aq_cpu_ops.argmax_f32     = cpu_argmax;
    aq_cpu_ops.silu_mul_f32   = cpu_silu_mul;
    aq_cpu_ops.gather_rows_f32= cpu_gather_rows;
    d->ops = aq_cpu_ops;
    g_aq_cpu_dev = d;
    return d;
}

void aq_device_destroy(aq_device *dev) {
    if (!dev) return;
    if (dev->kind == AQ_DEVICE_VULKAN && dev->backend) aq_vk_destroy((aq_vk_ctx *)dev->backend);
    if (dev == g_aq_cpu_dev) return; // singleton lives forever
    aq_free(dev);
}

int aq_device_enumerate(aq_device **out, int cap) {
    int n = 0;
    if (n < cap) out[n++] = aq_device_cpu();
#if AQ_WITH_VULKAN
    // Vulkan is opt-in per run: only enumerate when AQUEDUCT_DEVICE=vulkan
    // (the dlopen/init path can abort on broken drivers, so we never touch
    // it by surprise). --device vulkan routes here.
    {
        const char *want = getenv("AQUEDUCT_DEVICE");
        if (want && strcmp(want, "vulkan") == 0) {
            char err[256];
            const char *detail = NULL;
            aq_device *vk = aq_device_vulkan_try(&detail, err, sizeof err);
            if (vk) {
                if (n < cap) out[n++] = vk;
                else aq_device_destroy(vk);
            } else {
                AQ_WARN("vulkan unavailable: %s", err);
            }
        }
    }
#endif
    return n;
}

aq_device *aq_device_vulkan_try(const char **detail, char *errbuf, size_t errlen) {
#if AQ_WITH_VULKAN
    return aq_vk_device_try(detail, errbuf, errlen);
#else
    (void)detail;
    if (errbuf && errlen) snprintf(errbuf, errlen,
        "built without Vulkan support (no vulkan/vulkan.h found at build time)");
    return NULL;
#endif
}

// -------------------------------------------------------------- thread pool
typedef struct { pthread_t th; int tid; } pool_thread;

static pthread_mutex_t pool_mu      = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  pool_cv_go   = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  pool_cv_done = PTHREAD_COND_INITIALIZER;
static aq_parallel_fn  pool_fn;
static void           *pool_arg;
static int64_t         pool_n;
static int             pool_grain_v;
static int             pool_nthreads, pool_started;
static int             pool_iteration;
static int             pool_pending;
static int             pool_shutdown;
static pool_thread     pool_threads[256];

static void *pool_worker(void *argp) {
    int tid = *(int *)argp;
    aq_free(argp);
    int seen_iter = -1;
    for (;;) {
        pthread_mutex_lock(&pool_mu);
        while (!pool_shutdown && pool_iteration == seen_iter)
            pthread_cond_wait(&pool_cv_go, &pool_mu);
        if (pool_shutdown) { pthread_mutex_unlock(&pool_mu); return NULL; }
        seen_iter = pool_iteration;
        aq_parallel_fn fn = pool_fn;
        void *farg = pool_arg;
        int64_t n = pool_n, chunk = (n + pool_nthreads - 1) / pool_nthreads;
        if (chunk < pool_grain_v) chunk = pool_grain_v;
        pthread_mutex_unlock(&pool_mu);

        int64_t lo = (int64_t)tid * chunk;
        int64_t hi = AQ_MIN(n, lo + chunk);
        if (lo < hi) fn(farg, tid, lo, hi);

        pthread_mutex_lock(&pool_mu);
        pool_pending--;
        if (!pool_pending) pthread_cond_signal(&pool_cv_done);
        pthread_mutex_unlock(&pool_mu);
    }
}

int aq_threads_default(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

static int g_threads = -1;

void aq_threads_set(int n) {
    if (n < 1) n = 1;
    if (pool_started) {
        AQ_WARN("thread pool already running with %d threads; ignoring set(%d)",
                pool_nthreads, n);
        return;
    }
    g_threads = n;
}

int aq_threads_get(void) { return g_threads < 0 ? aq_threads_default() : g_threads; }

static void pool_ensure(void) {
    pthread_mutex_lock(&pool_mu);
    if (pool_started) { pthread_mutex_unlock(&pool_mu); return; }
    const char *env = getenv("AQUEDUCT_THREADS");
    int nt = g_threads > 0 ? g_threads : (env && atoi(env) > 0 ? atoi(env) : aq_threads_default());
    if (nt > 256) nt = 256;
    if (nt < 1) nt = 1;
    pool_nthreads = nt;
    pool_pending = 0;
    pool_shutdown = 0;
    for (int i = 0; i < nt; i++) {
        int *ta = (int *)aq_alloc(1, sizeof *ta);
        *ta = i;
        pool_threads[i].tid = i;
        pthread_create(&pool_threads[i].th, NULL, pool_worker, ta);
    }
    pool_started = 1;
    pthread_mutex_unlock(&pool_mu);
    AQ_INFO("CPU thread pool: %d threads", pool_nthreads);
}

void aq_parallel_for(int64_t n, int grain, aq_parallel_fn fn, void *arg) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (n <= grain || aq_threads_get() == 1) {
        fn(arg, 0, 0, n);
        return;
    }
    pool_ensure();
    pthread_mutex_lock(&pool_mu);
    pool_fn = pool_fn; // no-op keep
    pool_fn = fn; pool_arg = arg; pool_n = n; pool_grain_v = grain;
    pool_pending = pool_nthreads;
    pool_iteration++;
    pthread_cond_broadcast(&pool_cv_go);
    while (pool_pending > 0) pthread_cond_wait(&pool_cv_done, &pool_mu);
    pthread_mutex_unlock(&pool_mu);
}

// ------------------------------------------------------------------ tensor
static int64_t numel_of(int rank, const int64_t *shape) {
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= shape[i];
    return n;
}

static void fill_strides(int rank, int64_t *stride, const int64_t *shape) {
    int64_t acc = 1;
    for (int i = rank - 1; i >= 0; i--) { stride[i] = acc; acc *= shape[i]; }
}

static aq_tensor *t_new(aq_device *dev, int rank, const int64_t *shape) {
    if (rank < 0 || rank > AQ_MAX_RANK) {
        AQ_ERROR("tensor rank %d out of range (max %d)", rank, AQ_MAX_RANK);
        return NULL;
    }
    aq_tensor *t = (aq_tensor *)aq_alloc(1, sizeof *t);
    memset(t, 0, sizeof *t);
    t->rank = rank;
    t->dtype = AQ_F32;
    t->dev = dev;
    for (int i = 0; i < rank; i++) t->shape[i] = shape[i];
    fill_strides(rank, t->stride, shape);
    t->offset = 0;
    t->refcount = 1;
    return t;
}

aq_tensor *aq_t_create(aq_device *dev, int rank, const int64_t *shape) {
    aq_tensor *t = t_new(dev, rank, shape);
    if (!t) return NULL;
    t->nbytes = (size_t)numel_of(rank, shape) * sizeof(float);
    t->data = (float *)aq_alloc(t->nbytes, 1);
    t->owns_storage = 1;
    return t;
}

aq_tensor *aq_t_create_dirty(aq_device *dev, int rank, const int64_t *shape) {
    aq_tensor *t = t_new(dev, rank, shape);
    if (!t) return NULL;
    t->nbytes = (size_t)numel_of(rank, shape) * sizeof(float);
    t->data = (float *)aq_alloc_dirty(t->nbytes, 1);
    t->owns_storage = 1;
    return t;
}

aq_tensor *aq_t_wrap(aq_device *dev, int rank, const int64_t *shape, float *data) {
    aq_tensor *t = t_new(dev, rank, shape);
    if (!t) return NULL;
    t->data = data;
    t->owns_storage = 0;
    return t;
}

aq_tensor *aq_t_view(aq_tensor *t, int rank, const int64_t *shape, const int64_t *offsets) {
    if (!aq_t_is_contiguous(t)) {
        AQ_ERROR("aq_t_view on non-contiguous tensor not supported");
        return NULL;
    }
    aq_tensor *v = t_new(t->dev, rank, shape);
    if (!v) return NULL;
    int64_t off = t->offset;
    if (offsets)
        for (int i = 0; i < rank; i++) off += offsets[i] * t->stride[i];
    v->offset = off;
    v->data = t->data;
    v->dtype = t->dtype;
    v->owns_storage = 0;
    v->parent = t;            // keep parent alive
    aq_t_retain(t);
    return v;
}

aq_tensor *aq_t_view2d(aq_tensor *t, int64_t rows, int64_t cols, int64_t elem_offset) {
    int64_t shape[2] = {rows, cols};
    aq_tensor *v = aq_t_view(t, 2, shape, NULL);
    if (!v) return NULL;
    v->offset = t->offset + elem_offset;
    v->stride[0] = cols; v->stride[1] = 1;
    return v;
}

aq_tensor *aq_t_retain(aq_tensor *t) { if (t) t->refcount++; return t; }

void aq_t_free(aq_tensor *t) {
    if (!t) return;
    if (--t->refcount > 0) return;
    if (t->owns_storage && t->data) aq_free(t->data);
    aq_free(t->grad);
    if (t->parent) aq_t_free(t->parent);
    aq_free(t);
}

size_t aq_t_nbytes_storage(const aq_tensor *t) { return t->owns_storage ? t->nbytes : 0; }
int64_t aq_t_numel(const aq_tensor *t) { return numel_of(t->rank, t->shape); }

int aq_t_is_contiguous(const aq_tensor *t) {
    int64_t acc = 1;
    for (int i = t->rank - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return 0;
        acc *= t->shape[i];
    }
    return 1;
}

int aq_t_copy_from(aq_tensor *dst, const aq_tensor *src) {
    if (dst->rank != src->rank) return -1;
    for (int i = 0; i < dst->rank; i++)
        if (dst->shape[i] != src->shape[i]) return -1;
    int64_t n = numel_of(dst->rank, dst->shape);
    if (src->dtype == AQ_F32)
        memcpy(dst->data + dst->offset, src->data + src->offset, (size_t)n * 4);
    else {
        const uint16_t *h = (const uint16_t *)(src->data + src->offset);
        for (int64_t i = 0; i < n; i++) dst->data[dst->offset + i] = aq_f16_to_f32(h[i]);
    }
    return 0;
}

aq_tensor *aq_t_clone(const aq_tensor *t) {
    aq_tensor *c = aq_t_create_dirty(t->dev, t->rank, t->shape);
    if (!c) return NULL;
    int64_t n = aq_t_numel(t);
    if (t->dtype == AQ_F32)
        memcpy(c->data, t->data + t->offset, (size_t)n * 4);
    else {
        const uint16_t *h = (const uint16_t *)(t->data + t->offset);
        for (int64_t i = 0; i < n; i++) c->data[i] = aq_f16_to_f32(h[i]);
    }
    return c;
}

void aq_t_zero(aq_tensor *t) {
    if (aq_t_is_contiguous(t))
        memset(t->data + t->offset, 0, (size_t)aq_t_numel(t) * 4);
    else {
        int64_t idx[AQ_MAX_RANK] = {0};
        int64_t n = aq_t_numel(t);
        for (int64_t i = 0; i < n; i++) {
            int64_t off = t->offset;
            for (int d = 0; d < t->rank; d++) off += idx[d] * t->stride[d];
            t->data[off] = 0;
            for (int d = t->rank - 1; d >= 0; d--) {
                if (++idx[d] < t->shape[d]) break;
                idx[d] = 0;
            }
        }
    }
}

void aq_t_fill(aq_tensor *t, float v) {
    int64_t n = aq_t_numel(t);
    for (int64_t i = 0; i < n; i++) t->data[t->offset + i] = v;
}

void aq_t_randn(aq_tensor *t, aq_rng *rng, float mean, float std) {
    int64_t n = aq_t_numel(t);
    for (int64_t i = 0; i < n; i++)
        t->data[t->offset + i] = mean + std * (float)aq_rng_normal(rng);
}

void aq_t_uniform(aq_tensor *t, aq_rng *rng, float lo, float hi) {
    int64_t n = aq_t_numel(t);
    for (int64_t i = 0; i < n; i++)
        t->data[t->offset + i] = lo + (hi - lo) * aq_rng_float(rng);
}

int64_t aq_t_numel_range(const aq_tensor *t, int from, int to) {
    int64_t n = 1;
    for (int i = from; i < to && i < t->rank; i++) n *= t->shape[i];
    return n;
}

aq_tensor *aq_t_reshape(aq_tensor *t, int rank, const int64_t *shape) {
    if (!aq_t_is_contiguous(t)) {
        AQ_ERROR("reshape of non-contiguous tensor");
        return NULL;
    }
    if (numel_of(rank, shape) != aq_t_numel(t)) {
        AQ_ERROR("reshape size mismatch");
        return NULL;
    }
    return aq_t_view(t, rank, shape, NULL);
}

aq_tensor *aq_t_permute(aq_tensor *t, const int *perm) {
    // Build a strided view. Because views need a contiguous parent in the
    // current implementation, we materialize permutes as copies.
    int64_t shape[AQ_MAX_RANK];
    for (int i = 0; i < t->rank; i++) shape[i] = t->shape[perm[i]];
    aq_tensor *out = aq_t_create_dirty(t->dev, t->rank, shape);
    if (!out) return NULL;
    int64_t idx[AQ_MAX_RANK] = {0};
    int64_t n = aq_t_numel(t);
    for (int64_t i = 0; i < n; i++) {
        int64_t src_off = t->offset;
        for (int d = 0; d < t->rank; d++) src_off += idx[perm[d]] * t->stride[perm[d]];
        out->data[i] = t->data[src_off];
        for (int d = t->rank - 1; d >= 0; d--) {
            if (++idx[d] < t->shape[d]) break;
            idx[d] = 0;
        }
    }
    return out;
}

aq_tensor *aq_t_transpose2d(aq_tensor *t) {
    int perm[2] = {1, 0};
    return aq_t_permute(t, perm);
}

aq_tensor *aq_t_slice_rows(aq_tensor *t, int64_t lo, int64_t hi) {
    if (lo < 0 || hi > t->shape[0] || lo >= hi) {
        AQ_ERROR("bad row slice [%lld,%lld) of dim %lld",
                 (long long)lo, (long long)hi, (long long)t->shape[0]);
        return NULL;
    }
    int64_t shape[AQ_MAX_RANK];
    memcpy(shape, t->shape, sizeof shape);
    shape[0] = hi - lo;
    int64_t offs[AQ_MAX_RANK] = {0};
    offs[0] = lo;
    return aq_t_view(t, t->rank, shape, offs);
}

// ------------------------------------------------------------------- ops
aq_tensor *aq_op_matmul(aq_tensor *a, aq_tensor *b, int tb) {
    int64_t M = a->shape[0];
    int64_t N = tb ? b->shape[0] : b->shape[1];
    int64_t shape[2] = {M, N};
    aq_tensor *out = aq_t_create_dirty(a->dev, 2, shape);
    if (!out) return NULL;
    aq_op_matmul_out(a, b, tb, out);
    return out;
}

void aq_op_matmul_out(aq_tensor *a, aq_tensor *b, int tb, aq_tensor *out) {
    int64_t M = a->shape[0], K = a->shape[1];
    int64_t N = tb ? b->shape[0] : b->shape[1];
    a->dev->ops.matmul_f32(a->data + a->offset, b->data + b->offset,
                           out->data + out->offset, (int)M, (int)K, (int)N, tb);
}

void aq_op_matmul_at_b(const float *a, const float *b, float *out,
                       int M, int K, int N, aq_device *dev) {
    dev->ops.matmul_at_b_f32(a, b, out, M, K, N);
}

void aq_op_softmax_inplace(aq_tensor *x) {
    size_t rows = 1, row_len = (size_t)x->shape[x->rank - 1];
    for (int i = 0; i < x->rank - 1; i++) rows *= (size_t)x->shape[i];
    x->dev->ops.softmax_f32(x->data + x->offset, rows, row_len);
}

double aq_op_cross_entropy(aq_tensor *logits, const int *targets, int ignore_index,
                           float *grad_out, const double *weight_per_pos) {
    int V = (int)logits->shape[logits->rank - 1];
    int64_t rows = 1;
    for (int i = 0; i < logits->rank - 1; i++) rows *= logits->shape[i];
    const float *lg = logits->data + logits->offset;
    double total = 0, wsum = 0;
    for (int64_t r = 0; r < rows; r++) {
        int tgt = targets[r];
        if (tgt == ignore_index || tgt < 0) {
            if (grad_out) memset(grad_out + (size_t)r * V, 0, sizeof(float) * (size_t)V);
            continue;
        }
        const float *row = lg + (size_t)r * V;
        float mx = row[0];
        for (int c = 1; c < V; c++) if (row[c] > mx) mx = row[c];
        double lse = 0;
        for (int c = 0; c < V; c++) lse += exp(row[c] - mx);
        lse = log(lse) + mx;
        double w = weight_per_pos ? weight_per_pos[r] : 1.0;
        total += w * (lse - row[tgt]);
        wsum += w;
        if (grad_out) {
            float *grow = grad_out + (size_t)r * V;
            double inv = 1.0 / (lse - mx + 1e-30); // == 1/sum(exp(x-mx))
            for (int c = 0; c < V; c++)
                grow[c] = (float)w * (float)((exp(row[c] - mx) * inv) - (c == tgt ? 1.0 : 0.0));
        }
    }
    return wsum > 0 ? total / wsum : 0.0;
}

void aq_op_layernorm(aq_tensor *x, aq_tensor *gain, aq_tensor *bias,
                     aq_tensor *out, float eps) {
    int dim = (int)x->shape[x->rank - 1];
    int64_t rows = 1;
    for (int i = 0; i < x->rank - 1; i++) rows *= x->shape[i];
    x->dev->ops.layernorm_f32(x->data + x->offset, gain->data + gain->offset,
                              bias->data + bias->offset, out->data + out->offset,
                              (int)rows, dim, eps);
}

void aq_op_rmsnorm(aq_tensor *x, aq_tensor *gain, aq_tensor *out, float eps) {
    int dim = (int)x->shape[x->rank - 1];
    int64_t rows = 1;
    for (int i = 0; i < x->rank - 1; i++) rows *= x->shape[i];
    x->dev->ops.rmsnorm_f32(x->data + x->offset, gain->data + gain->offset,
                            out->data + out->offset, (int)rows, dim, eps);
}

void aq_op_gelu(aq_tensor *x) { x->dev->ops.gelu_f32(x->data + x->offset, (size_t)aq_t_numel(x)); }
void aq_op_silu(aq_tensor *x) { x->dev->ops.silu_f32(x->data + x->offset, (size_t)aq_t_numel(x)); }

void aq_op_add(aq_tensor *dst, aq_tensor *a, aq_tensor *b) {
    a->dev->ops.add_f32(dst->data + dst->offset, a->data + a->offset,
                        b->data + b->offset, (size_t)aq_t_numel(a));
}
void aq_op_mul(aq_tensor *a, aq_tensor *b) {
    a->dev->ops.mul_f32(a->data + a->offset, a->data + a->offset,
                        b->data + b->offset, (size_t)aq_t_numel(a));
}
double aq_op_sum(aq_tensor *x) {
    return x->dev->ops.sum_f32(x->data + x->offset, (size_t)aq_t_numel(x));
}
void aq_op_gather_rows(aq_tensor *out, aq_tensor *src, const int *ord, int rows) {
    src->dev->ops.gather_rows_f32(out->data + out->offset, src->data + src->offset, ord, rows,
                                  (int)src->shape[src->rank - 1]);
}
void aq_op_silu_mul(aq_tensor *out, aq_tensor *a, aq_tensor *b) {
    a->dev->ops.silu_mul_f32(out->data + out->offset, a->data + a->offset,
                             b->data + b->offset, (size_t)aq_t_numel(a));
}
void aq_op_argmax(aq_tensor *x, int *out) {
    int cols = (int)x->shape[x->rank - 1];
    int64_t rows = 1;
    for (int i = 0; i < x->rank - 1; i++) rows *= x->shape[i];
    x->dev->ops.argmax_f32(x->data + x->offset, (int)rows, cols, out);
}
void aq_op_scale(aq_tensor *x, float s) {
    x->dev->ops.scale_f32(x->data + x->offset, x->data + x->offset, s, (size_t)aq_t_numel(x));
}

// ------------------------------------------------------------- f16 helpers
uint16_t aq_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man  = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF)
        return (uint16_t)(sign | 0x7C00 | (man ? 0x200 : 0)); // inf/nan
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000;
        int shift = 14 - exp;
        uint32_t half = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half_man = man >> 13;
    uint32_t rem = man & 0x1FFF;
    uint32_t halfway = 0x1000;
    if (rem > halfway || (rem == halfway && (half_man & 1))) half_man++;
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_man);
}

float aq_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) out = sign;
        else {
            int e = -1; uint32_t m = man;
            do { m <<= 1; e++; } while (!(m & 0x400));
            out = sign | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        out = sign | 0x7F800000 | (man << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f; memcpy(&f, &out, 4);
    return f;
}

void aq_dequant_row_q8_0(const void *src, float *dst, int n) {
    const uint8_t *p = (const uint8_t *)src;
    int blocks = (n + 31) / 32;
    for (int b = 0; b < blocks; b++) {
        uint16_t sh; memcpy(&sh, p, 2);
        float scale = aq_f16_to_f32(sh);
        const int8_t *q = (const int8_t *)(p + 2);
        int cnt = AQ_MIN(32, n - b * 32);
        for (int i = 0; i < cnt; i++) dst[b * 32 + i] = scale * q[i];
        p += 2 + 32;
    }
}

// Public wrapper used by the Vulkan device to route gradient matmuls to
// the verified CPU kernel.
void aq_cpu_matmul_at_b(const float *a, const float *b, float *out,
                        int M, int K, int N) {
    cpu_matmul_at_b(a, b, out, M, K, N);
}
