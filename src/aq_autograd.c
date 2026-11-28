// aq_autograd.c — tape-based reverse-mode autodiff.
#define _GNU_SOURCE
#include "aq_autograd.h"
#include <pthread.h>

// ------------------------------------------------------------------ tape
struct aq_tape {
    aq_node **nodes;
    int len, cap;
    size_t saved_bytes;
    // registry of tensors whose grads the tape owns (for clearing)
    aq_tensor **grad_owners;
    int n_go, cap_go;
    // tensors retained for backward (saved activations). Freed on destroy.
    aq_tensor **owned;
    int n_owned, cap_owned;
};

static aq_tape *g_tape;

aq_tape *aq_tape_create(int capacity_hint) {
    aq_tape *t = (aq_tape *)aq_alloc(1, sizeof *t);
    memset(t, 0, sizeof *t);
    t->cap = capacity_hint > 0 ? capacity_hint : 64;
    t->nodes = (aq_node **)aq_alloc(t->cap, sizeof *t->nodes);
    t->cap_go = 64;
    t->grad_owners = (aq_tensor **)aq_alloc(t->cap_go, sizeof *t->grad_owners);
    t->cap_owned = 64;
    t->owned = (aq_tensor **)aq_alloc(t->cap_owned, sizeof *t->owned);
    return t;
}

void aq_tape_destroy(aq_tape *tape) {
    if (!tape) return;
    for (int i = 0; i < tape->len; i++) {
        aq_node *n = tape->nodes[i];
        aq_free(n->inputs);
        aq_free(n->state);
        aq_free(n);
    }
    aq_free(tape->nodes);
    aq_free(tape->grad_owners);
    for (int i = 0; i < tape->n_owned; i++) aq_t_free(tape->owned[i]);
    aq_free(tape->owned);
    if (g_tape == tape) g_tape = NULL;
    aq_free(tape);
}

void aq_tape_own(aq_tensor *t) {
    if (!g_tape || !t) return;
    for (int i = 0; i < g_tape->n_owned; i++)
        if (g_tape->owned[i] == t) return;
    if (g_tape->n_owned == g_tape->cap_owned) {
        g_tape->cap_owned *= 2;
        g_tape->owned = (aq_tensor **)aq_reallocf(g_tape->owned, g_tape->cap_owned,
                                                  sizeof(aq_tensor *));
    }
    g_tape->owned[g_tape->n_owned++] = aq_t_retain(t);
}

int aq_tape_len(const aq_tape *t) { return t ? t->len : 0; }
size_t aq_tape_saved_bytes(const aq_tape *t) { return t ? t->saved_bytes : 0; }

void aq_tape_set_current(aq_tape *t) { g_tape = t; }
aq_tape *aq_tape_get_current(void) { return g_tape; }

static void tape_register_grad_owner(aq_tape *t, aq_tensor *x) {
    for (int i = 0; i < t->n_go; i++)
        if (t->grad_owners[i] == x) return;
    if (t->n_go == t->cap_go) {
        t->cap_go *= 2;
        t->grad_owners = (aq_tensor **)aq_reallocf(t->grad_owners, t->cap_go, sizeof(aq_tensor *));
    }
    t->grad_owners[t->n_go++] = x;
}

aq_node *aq_tape_record(aq_backward_fn fn, int n_inputs, aq_tensor **inputs,
                        aq_tensor *output, void *state, size_t state_bytes) {
    if (!g_tape) return NULL;
    if (g_tape->len == g_tape->cap) {
        g_tape->cap *= 2;
        g_tape->nodes = (aq_node **)aq_reallocf(g_tape->nodes, g_tape->cap, sizeof(aq_node *));
    }
    aq_node *n = (aq_node *)aq_alloc(1, sizeof *n);
    memset(n, 0, sizeof *n);
    n->backward = fn;
    n->n_inputs = n_inputs;
    if (n_inputs > 0) {
        n->inputs = (aq_tensor **)aq_alloc(n_inputs, sizeof(aq_tensor *));
        memcpy(n->inputs, inputs, sizeof(aq_tensor *) * n_inputs);
    }
    n->output = output;
    n->state = state;
    n->tape = g_tape;
    n->seq = g_tape->len;
    g_tape->saved_bytes += state_bytes;
    g_tape->nodes[g_tape->len++] = n;
    // Every recorded output participates in the chain: mark it so the
    // backward closures write its gradient (leaf params already have it).
    if (output) output->requires_grad = 1;
    if (output && output->requires_grad)
        tape_register_grad_owner(g_tape, output);
    // Retain every referenced tensor for the tape's lifetime: backward
    // closures read their saved pointers (inputs, outputs, state), so the
    // storage must outlive the caller's aq_t_free. The tape releases them
    // all on destroy (saved-activation semantics).
    for (int i = 0; i < n_inputs; i++) aq_tape_own(inputs[i]);
    aq_tape_own(output);
    return n;
}

// ---------------------------------------------------------- grad utilities
float *aq_grad_ensure(aq_tensor *t) {
    if (!t->grad) {
        t->grad = aq_alloc(aq_t_numel(t), sizeof(float));
    }
    return (float *)t->grad;
}

void aq_grad_acc(aq_tensor *t, const float *values, int64_t n) {
    float *g = aq_grad_ensure(t);
    for (int64_t i = 0; i < n; i++) g[i] += values[i];
}

void aq_set_requires_grad(aq_tensor *t, int on) {
    t->requires_grad = on ? 1 : 0;
    if (on && !t->grad) t->grad = aq_alloc(aq_t_numel(t), sizeof(float));
    if (!on && t->grad) { aq_free(t->grad); t->grad = NULL; }
}

void aq_tape_clear_grads(aq_tape *t) {
    if (!t) return;
    for (int i = 0; i < t->n_go; i++) {
        aq_tensor *x = t->grad_owners[i];
        if (x->grad) memset(x->grad, 0, sizeof(float) * (size_t)aq_t_numel(x));
    }
}

void aq_zero_grads_current(void) { aq_tape_clear_grads(g_tape); }

// ---------------------------------------------------------------- backward
void aq_backward(aq_tensor *root) {
    aq_backward_cb(root, NULL, NULL);
}

int aq_backward_cb(aq_tensor *root, void (*pre_node)(void *user, int seq), void *user) {
    aq_tape *t = g_tape;
    if (!t) { AQ_ERROR("aq_backward with no current tape"); return -1; }
    float *rg = aq_grad_ensure(root);
    int64_t n = aq_t_numel(root);
    memset(root->grad, 0, sizeof(float) * (size_t)n);
    for (int64_t i = 0; i < n; i++) rg[i] = 1.0f;   // seed ones

    int root_seq = -1;
    for (int i = t->len - 1; i >= 0; i--) {
        if (t->nodes[i]->output == root) { root_seq = i; break; }
    }
    if (root_seq < 0) {
        // root is a leaf (e.g. loss computed outside tape): nothing to do
        return -1;
    }
    for (int i = root_seq; i >= 0; i--) {
        aq_node *node = t->nodes[i];
        if (pre_node) pre_node(user, i);
        if (!node->output || !node->output->grad) continue;
        node->backward(node);
    }
    return root_seq;
}

int aq_tape_current_len(void) { return g_tape ? g_tape->len : 0; }

// ================================================================== ops
// ------------------------------------------------------------ matmul
// out = a @ b (tb=0: a (M,K) x b (K,N)); (tb=1: a (M,K) x b (N,K)^T)
// Backward accumulates (+=) into existing ga/gb, so gradient flow through
// multiple uses of the same tensor works.
static void bw_matmul(aq_node *node) {
    aq_state_matmul *st = (aq_state_matmul *)node->state;
    aq_tensor *a = st->a, *b = st->b, *out = node->output;
    const float *go = (const float *)out->grad;
    int M = (int)a->shape[0], K = (int)a->shape[1];
    int N = (int)(st->transpose_b ? b->shape[0] : b->shape[1]);

    // dL/da (M,K) += go(M,N) @ b  where b is (K,N)  -> matmul(go, b, tb=0)
    //   tb=0 case: da = go @ b^T? NO — da[m,k] = sum_n go[m,n] * b[k,n],
    //   which is go @ b^T with b stored (K,N): matmul(go, b, tb=1) gives
    //   out[m,k] = sum_n go[m,n] b[k,n]. Correct.
    //   tb=1 case: b stored (N,K), da[m,k] = sum_n go[m,n] b[n,k]
    //   = go @ b with tb=0.
    if (a->requires_grad) {
        float *ga = (float *)aq_grad_ensure(a);
        // temp then +=: device matmuls overwrite, so compute into scratch
        float *tmp = (float *)aq_alloc_dirty((size_t)M * K, 4);
        a->dev->ops.matmul_f32(go, b->data + b->offset, tmp, M, N, K, st->transpose_b ? 0 : 1);
        int64_t na = (int64_t)M * K;
        for (int64_t i = 0; i < na; i++) ga[i] += tmp[i];
        aq_free(tmp);
    }
    if (b->requires_grad) {
        float *gb = (float *)aq_grad_ensure(b);
        // db: tb=0 (b (K,N)): db[k,n] = sum_m a[m,k] go[m,n] = a^T @ go
        //   -> matmul_at_b accumulates: perfect.
        //   tb=1 (b (N,K)): db[n,k] = sum_m go[m,n] a[m,k] = go^T @ a
        //   -> matmul_at_b(go, a) with out (N,K): also accumulates.
        if (st->transpose_b)
            aq_op_matmul_at_b(go, a->data + a->offset, gb, M, N, K, a->dev);
        else
            aq_op_matmul_at_b(a->data + a->offset, go, gb, M, K, N, a->dev);
    }
}

void aq_g_matmul(aq_tensor *out, aq_tensor *a, aq_tensor *b, int transpose_b) {
    aq_op_matmul_out(a, b, transpose_b, out);
    if (!g_tape) return;
    out->requires_grad = 1;
    aq_state_matmul *st = (aq_state_matmul *)aq_alloc(1, sizeof *st);
    st->a = a; st->b = b; st->transpose_b = transpose_b;
    aq_tensor *inputs[2] = {a, b};
    aq_tape_record(bw_matmul, 2, inputs, out, st, sizeof *st);
}

// ---------------------------------------------------------------- add
static void bw_add(aq_node *node) {
    aq_tensor **in = node->inputs;
    aq_tensor *out = node->output;
    int64_t n = aq_t_numel(out);
    if (in[0]->requires_grad)
        aq_grad_acc(in[0], (const float *)out->grad, n);
    if (in[1] && in[1] != in[0]) {
        if (in[1]->requires_grad)
            aq_grad_acc(in[1], (const float *)out->grad, n);
    }
}

void aq_g_add(aq_tensor *dst, aq_tensor *a, aq_tensor *b) {
    aq_op_add(dst, a, b);
    if (!g_tape) return;
    dst->requires_grad = 1;
    aq_tensor *inputs[2] = {a, b};
    aq_tape_record(bw_add, 2, inputs, dst, NULL, 0);
}

aq_tensor *aq_g_add_(aq_tensor *a, aq_tensor *b) {
    aq_tensor *out = aq_t_create(a->dev, a->rank, a->shape);
    aq_g_add(out, a, b);
    return out;
}

// ------------------------------------------------------------- layernorm
static void bw_layernorm(aq_node *node) {
    aq_state_norm *st = (aq_state_norm *)node->state;
    aq_tensor *x = st->x, *gain = st->gain, *out = node->output;
    int dim = (int)x->shape[x->rank - 1];
    int64_t rows = aq_t_numel(x) / dim;
    const float *go = (const float *)out->grad;
    const float *xr = x->data + x->offset;
    const float *gr = gain->data + gain->offset;
    float *gx = x->requires_grad ? (float *)aq_grad_ensure(x) : NULL;
    float *gg = gain->requires_grad ? (float *)aq_grad_ensure(gain) : NULL;
    float *gb = st->bias && st->bias->requires_grad ? (float *)aq_grad_ensure(st->bias) : NULL;

    if (st->rms) {
        for (int64_t r = 0; r < rows; r++) {
            const float *gorow = go + (size_t)r * dim;
            const float *xrow = xr + (size_t)r * dim;
            // rms = sqrt(ms/dim + eps); out = x * inv * gain
            double ms = 0;
            for (int i = 0; i < dim; i++) ms += (double)xrow[i] * xrow[i];
            float rms = sqrtf((float)(ms / dim) + st->eps);
            float inv = 1.0f / rms;
            float c = (float)(ms / dim + st->eps);
            c = 1.0f / (c * rms);   // d inv / d ms part
            // dL/dx = inv*g*go - x * inv^3 * (2/dim) * sum(g*go*x)
            double dot = 0;
            for (int i = 0; i < dim; i++) dot += (double)gorow[i] * gr[i] * xrow[i];
            for (int i = 0; i < dim; i++) {
                float term = gorow[i] * gr[i];
                float gx_i = inv * term - xrow[i] * inv * inv * inv * (float)(2.0 * dot / dim);
                if (gx) gx[(size_t)r * dim + i] += gx_i;
                if (gg) gg[i] += gorow[i] * xrow[i] * inv;
            }
        }
        return;
    }

    for (int64_t r = 0; r < rows; r++) {
        const float *gorow = go + (size_t)r * dim;
        const float *xrow = xr + (size_t)r * dim;
        double sum = 0;
        for (int i = 0; i < dim; i++) sum += xrow[i];
        float mean = (float)(sum / dim);
        double var = 0;
        for (int i = 0; i < dim; i++) { float d = xrow[i] - mean; var += (double)d * d; }
        var /= dim;
        float inv = 1.0f / sqrtf((float)var + st->eps);
        // dx_i = inv * (dxhat_i - mean(dxhat) - xhat_i * mean(dxhat * xhat))
        // where dxhat_i = go_i * gain_i  (standard LayerNorm backward)
        double dot_dxhat_xhat = 0, dot_dxhat = 0;
        for (int i = 0; i < dim; i++) {
            float xhat = (xrow[i] - mean) * inv;
            float dxhat = gorow[i] * gr[i];
            dot_dxhat_xhat += (double)dxhat * xhat;
            dot_dxhat += dxhat;
        }
        for (int i = 0; i < dim; i++) {
            float xhat = (xrow[i] - mean) * inv;
            float dxhat = gorow[i] * gr[i];
            float dx = inv * (dxhat - (float)(dot_dxhat / dim)
                              - xhat * (float)(dot_dxhat_xhat / dim));
            if (gx) gx[(size_t)r * dim + i] += dx;
            if (gg) gg[i] += gorow[i] * xhat;
            if (gb) gb[i] += gorow[i];
        }
    }
}

void aq_g_layernorm(aq_tensor *out, aq_tensor *x, aq_tensor *g, aq_tensor *b, float eps) {
    aq_op_layernorm(x, g, b, out, eps);
    if (!g_tape) return;
    out->requires_grad = 1;
    aq_state_norm *st = (aq_state_norm *)aq_alloc(1, sizeof *st);
    st->x = x; st->gain = g; st->bias = b; st->eps = eps; st->rms = 0;
    aq_tensor *inputs[3] = {x, g, b};
    aq_tape_record(bw_layernorm, b ? 3 : 2, inputs, out, st, sizeof *st);
}

void aq_g_rmsnorm(aq_tensor *out, aq_tensor *x, aq_tensor *g, float eps) {
    aq_op_rmsnorm(x, g, out, eps);
    if (!g->grad) aq_grad_ensure(g);
    if (!g_tape) return;
    out->requires_grad = 1;
    aq_state_norm *st = (aq_state_norm *)aq_alloc(1, sizeof *st);
    st->x = x; st->gain = g; st->bias = NULL; st->eps = eps; st->rms = 1;
    aq_tensor *inputs[2] = {x, g};
    aq_tape_record(bw_layernorm, 2, inputs, out, st, sizeof *st);
}

// ------------------------------------------------------------------ gelu
static float gelu_tanh(float x) {
    const float kBeta = 0.7978845608028654f;
    float x3 = x * x * x;
    float t = tanhf(kBeta * (x + 0.0447f * x3));
    return 0.5f * x * (1.f + t);
}
static float gelu_grad(float x) {
    const float kBeta = 0.7978845608028654f;
    float x3 = x * x * x;
    float inner = kBeta * (x + 0.0447f * x3);
    float t = tanhf(inner);
    float d_inner = kBeta * (1.f + 0.0447f * 3.f * x * x);
    float sech2 = 1.f - t * t;
    return 0.5f * (1.f + t) + 0.5f * x * sech2 * d_inner;
}

static void bw_gelu(aq_node *node) {
    aq_tensor *x = node->inputs[0];
    aq_tensor *out = node->output;
    int64_t n = aq_t_numel(x);
    const float *go = (const float *)out->grad;
    if (!x->requires_grad) return;
    float *gx = (float *)aq_grad_ensure(x);
    const float *xd = x->data + x->offset;
    for (int i = 0; i < n; i++) gx[i] += go[i] * gelu_grad(xd[i]);
}

void aq_g_gelu(aq_tensor *out, aq_tensor *x) {
    // out-of-place gelu
    int64_t n = aq_t_numel(x);
    const float *xd = x->data + x->offset;
    float *od = out->data + out->offset;
    for (int64_t i = 0; i < n; i++) od[i] = gelu_tanh(xd[i]);
    if (!g_tape) return;
    out->requires_grad = 1;
    aq_tensor *inputs[1] = {x};
    aq_tape_record(bw_gelu, 1, inputs, out, NULL, 0);
}

// -------------------------------------------------------------- silu*gate
static void bw_silu_mul(aq_node *node) {
    aq_state_silu_mul *st = (aq_state_silu_mul *)node->state;
    aq_tensor *gate = st->gate, *up = st->up, *out = node->output;
    int64_t n = aq_t_numel(out);
    const float *go = (const float *)out->grad;
    const float *gd = gate->data + gate->offset;
    const float *ud = up->data + up->offset;
    float *ggate = gate->requires_grad ? (float *)aq_grad_ensure(gate) : NULL;
    float *gup   = up->requires_grad ? (float *)aq_grad_ensure(up) : NULL;
    for (int64_t i = 0; i < n; i++) {
        float s = 1.f / (1.f + expf(-gd[i]));
        // d silu(g) = s + g*s*(1-s)
        float dsilu = s + gd[i] * s * (1.f - s);
        if (ggate) ggate[i] += go[i] * dsilu * ud[i];
        if (gup)   gup[i]   += go[i] * (gd[i] * s);
    }
}

void aq_g_silu_mul(aq_tensor *out, aq_tensor *gate, aq_tensor *up) {
    aq_op_silu_mul(out, gate, up);
    if (!g_tape) return;
    out->requires_grad = 1;
    aq_state_silu_mul *st = (aq_state_silu_mul *)aq_alloc(1, sizeof *st);
    st->gate = gate; st->up = up;
    aq_tensor *inputs[2] = {gate, up};
    aq_tape_record(bw_silu_mul, 2, inputs, out, st, sizeof *st);
}

// ---------------------------------------------------------- probe loss
typedef struct { aq_tensor *x, *w; float scale; } probe_state;

static void bw_probe(aq_node *node) {
    probe_state *st = (probe_state *)node->state;
    if (st->x->requires_grad) {
        float *gx = (float *)aq_grad_ensure(st->x);
        const float *wd = st->w->data + st->w->offset;
        int64_t n = aq_t_numel(st->x);
        for (int64_t i = 0; i < n; i++) gx[i] += st->scale * wd[i];
    }
    if (st->w->requires_grad) {
        float *gw = (float *)aq_grad_ensure(st->w);
        const float *xd = st->x->data + st->x->offset;
        int64_t n = aq_t_numel(st->x);
        for (int64_t i = 0; i < n; i++) gw[i] += st->scale * xd[i];
    }
}

aq_tensor *aq_g_probe_loss(aq_tensor *x, aq_tensor *w, float scale) {
    aq_tensor *loss = aq_t_create(x->dev, 1, (int64_t[]){1});
    double s = 0;
    int64_t n = aq_t_numel(x);
    for (int64_t i = 0; i < n; i++)
        s += (double)x->data[x->offset + i] * w->data[w->offset + i];
    loss->data[0] = (float)(scale * s);
    if (g_tape) {
        probe_state *st = (probe_state *)aq_alloc(1, sizeof *st);
        st->x = x; st->w = w; st->scale = scale;
        aq_tensor *inputs[2] = {x, w};
        aq_tape_record(bw_probe, 2, inputs, loss, st, sizeof *st);
    }
    return loss;
}

// ---------------------------------------------------------- cross-entropy
// Forward computes loss and (optionally) writes dL/dlogits into logits->grad
// during backward. We record a node with no real inputs; the state points at
// logits, targets, weights. Because CE is the loss for most training, the
// model wrapper uses this directly.

static void bw_ce(aq_node *node) {
    aq_state_ce *st = (aq_state_ce *)node->state;
    aq_tensor *logits = st->x;
    float *gl = (float *)aq_grad_ensure(logits);
    // grad of mean loss wrt logits = (softmax - onehot) / count * scale
    int V = st->V, rows = st->rows;
    const float *lg = logits->data + logits->offset;
    double wsum = 0;
    for (int r = 0; r < rows; r++) {
        double w = st->weights ? st->weights[r] : 1.0;
        if (st->targets[r] != st->ignore_index && st->targets[r] >= 0) wsum += w;
    }
    if (wsum <= 0) return;
    float norm = (float)(st->loss_scale / wsum);
    for (int r = 0; r < rows; r++) {
        const float *row = lg + (size_t)r * V;
        float *grow = gl + (size_t)r * V;
        int tgt = st->targets[r];
        if (tgt == st->ignore_index || tgt < 0) {
            memset(grow, 0, sizeof(float) * (size_t)V);
            continue;
        }
        float mx = row[0];
        for (int c = 1; c < V; c++) if (row[c] > mx) mx = row[c];
        double lse = 0;
        for (int c = 0; c < V; c++) lse += exp(row[c] - mx);
        double inv = 1.0 / (lse + 1e-30);
        double w = st->weights ? st->weights[r] : 1.0;
        for (int c = 0; c < V; c++) {
            double p = exp(row[c] - mx) * inv;
            grow[c] = (float)(norm * w * (p - (c == tgt ? 1.0 : 0.0)));
        }
    }
}

aq_tensor *aq_g_cross_entropy(aq_tensor *logits, const int *targets,
                              int ignore_index, const double *pos_weights,
                              float loss_scale) {
    // Compute the scalar loss value (forward) using the tensor op.
    // NOTE: aq_op_cross_entropy computes the same thing on rank-(rows,V).
    int V = (int)logits->shape[logits->rank - 1];
    int64_t rows = aq_t_numel(logits) / V;
    double loss = aq_op_cross_entropy(logits, targets, ignore_index, NULL, pos_weights);
    aq_tensor *loss_t = aq_t_create(logits->dev, 1, (int64_t[]){1});
    loss_t->data[0] = (float)loss;
    if (!g_tape) return loss_t;
    aq_state_ce *st = (aq_state_ce *)aq_alloc(1, sizeof *st);
    st->x = logits;
    st->rows = (int)rows; st->V = V;
    st->targets = (int *)aq_alloc(rows, sizeof(int));
    memcpy(st->targets, targets, sizeof(int) * rows);
    if (pos_weights) {
        st->weights = (double *)aq_alloc(rows, sizeof(double));
        memcpy(st->weights, pos_weights, sizeof(double) * rows);
    } else st->weights = NULL;
    st->ignore_index = ignore_index;
    st->loss_scale = loss_scale;
    aq_tensor *inputs[1] = {logits};
    // The loss node has output == loss_t; backward seeds ones and runs bw_ce.
    aq_tape_record(bw_ce, 1, inputs, loss_t, st, sizeof *st);
    return loss_t;
}

void aq_backward_skip_ce(aq_tensor *logits) {
    aq_tape *t = g_tape;
    if (!t) return;
    // find the highest node whose output == logits (the last consumer)
    int root_seq = -1;
    for (int i = t->len - 1; i >= 0; i--) {
        if (t->nodes[i]->output == logits) { root_seq = i; break; }
    }
    if (root_seq < 0) return;
    for (int i = root_seq; i >= 0; i--) {
        aq_node *node = t->nodes[i];
        if (!node->output || !node->output->grad) continue;
        node->backward(node);
    }
}
