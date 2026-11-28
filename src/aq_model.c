// aq_model.c — modules, GPT forward/backward, save/load, optimizers.
#define _GNU_SOURCE
#include "aq_model.h"
#include "aq_stream.h"
#include <inttypes.h>
#include <unistd.h>

// ------------------------------------------------------------- module base
aq_module *aq_module_new(aq_module_kind kind, const char *name) {
    aq_module *m = (aq_module *)aq_alloc(1, sizeof *m);
    memset(m, 0, sizeof *m);
    m->kind = kind;
    snprintf(m->name, sizeof m->name, "%s", name);
    return m;
}

void aq_module_free(aq_module *m) {
    if (!m) return;
    for (int i = 0; i < m->n_children; i++) aq_module_free(m->children[i]);
    aq_free(m->children);
    for (int i = 0; i < m->n_params; i++) aq_t_free(m->params[i].tensor);
    aq_free(m->params);
    aq_free(m);
}

void aq_module_add_param(aq_module *m, const char *name, aq_tensor *t, int trainable) {
    if (m->n_params == m->cap_params) {
        m->cap_params = m->cap_params ? m->cap_params * 2 : 8;
        m->params = (aq_param *)aq_reallocf(m->params, m->cap_params, sizeof(aq_param));
    }
    aq_param *p = &m->params[m->n_params++];
    memset(p, 0, sizeof *p);
    snprintf(p->name, sizeof p->name, "%s", name);
    p->tensor = t;
    p->trainable = trainable;
    if (trainable) aq_set_requires_grad(t, 1);
}

void aq_module_add_child(aq_module *m, aq_module *child) {
    if (m->n_children == m->cap_children) {
        m->cap_children = m->cap_children ? m->cap_children * 2 : 8;
        m->children = (aq_module **)aq_reallocf(m->children, m->cap_children, sizeof(aq_module *));
    }
    m->children[m->n_children++] = child;
    child->parent = m;
}

static aq_module *child_by_seg(aq_module *m, const char *seg, size_t seglen) {
    for (int i = 0; i < m->n_children; i++) {
        if (strlen(m->children[i]->name) == seglen &&
            memcmp(m->children[i]->name, seg, seglen) == 0)
            return m->children[i];
    }
    return NULL;
}

aq_module *aq_module_child(aq_module *m, const char *path) {
    const char *p = path;
    aq_module *cur = m;
    while (*p && cur) {
        const char *dot = strchr(p, '.');
        size_t seglen = dot ? (size_t)(dot - p) : strlen(p);
        cur = child_by_seg(cur, p, seglen);
        p = dot ? dot + 1 : p + seglen;
    }
    return cur;
}

int aq_module_walk_params(aq_module *m, int (*fn)(aq_param *, void *), void *user) {
    for (int i = 0; i < m->n_params; i++) {
        if (fn) {
            int rc = fn(&m->params[i], user);
            if (rc) return rc;
        }
    }
    for (int i = 0; i < m->n_children; i++) {
        int rc = aq_module_walk_params(m->children[i], fn, user);
        if (rc) return rc;
    }
    return 0;
}

// Param lookup: our save format names tensors "<module>.<param>" where the
// module name already embeds its own path ("blk0.q.weight"). The module
// names are unique in the tree, so we scan the whole tree and build
// "<childname>.<paramname>" for each param.
static aq_param *scan_tree(aq_module *m, const char *prefix, const char *target) {
    // check own params: full name is "<prefix><m->name>.<p->name>" but for
    // the root module the prefix is empty and m->name is "gpt" which is NOT
    // part of file names. We handle root by passing prefix "" and skipping
    // the "gpt." component for root children naming below.
    for (int i = 0; i < m->n_params; i++) {
        char full[128];
        if (prefix && *prefix)
            snprintf(full, sizeof full, "%s%s.%s", prefix, m->name, m->params[i].name);
        else if (m->parent)   // non-root without prefix: use own name
            snprintf(full, sizeof full, "%s.%s", m->name, m->params[i].name);
        else                  // root module: params named directly
            snprintf(full, sizeof full, "%s", m->params[i].name);
        if (strcmp(full, target) == 0) return &m->params[i];
    }
    for (int i = 0; i < m->n_children; i++) {
        char next_prefix[128];
        if (prefix && *prefix)
            snprintf(next_prefix, sizeof next_prefix, "%s%s.", prefix, m->name);
        else if (m->parent)
            snprintf(next_prefix, sizeof next_prefix, "%s.", m->name);
        else
            next_prefix[0] = 0;   // root: children names start fresh
        aq_param *hit = scan_tree(m->children[i], next_prefix, target);
        if (hit) return hit;
    }
    return NULL;
}

aq_param *aq_module_param(aq_module *m, const char *path) {
    return scan_tree(m, "", path);
}

typedef struct { int64_t n; } count_ctx;
static int count_fn(aq_param *p, void *user) {
    (void)p; ((count_ctx *)user)->n += aq_t_numel(p->tensor);
    return 0;
}
int64_t aq_module_nparams(aq_module *m) {
    count_ctx c = {0};
    aq_module_walk_params(m, count_fn, &c);
    return c.n;
}

static int bytes_fn(aq_param *p, void *user) {
    *(int64_t *)user += aq_t_numel(p->tensor) * 4;
    return 0;
}
int64_t aq_module_param_bytes(aq_module *m) {
    int64_t b = 0;
    aq_module_walk_params(m, bytes_fn, &b);
    return b;
}

static int zero_grads_fn(aq_param *p, void *user) {
    (void)user;
    if (p->trainable && p->tensor->grad)
        memset(p->tensor->grad, 0, sizeof(float) * (size_t)aq_t_numel(p->tensor));
    return 0;
}
void aq_module_zero_grads(aq_module *m) { aq_module_walk_params(m, zero_grads_fn, NULL); }

static int set_trainable_fn(aq_param *p, void *user) {
    p->trainable = *(int *)user;
    return 0;
}
void aq_module_set_trainable(aq_module *m, int on) {
    aq_module_walk_params(m, set_trainable_fn, &on);
}

static void dump_rec(aq_module *m, FILE *out, int depth) {
    for (int i = 0; i < depth; i++) fputc(' ', out);
    fprintf(out, "%s [kind %d] params=%d children=%d%s%s\n", m->name, m->kind,
            m->n_params, m->n_children,
            m->streamable ? " streamable" : "",
            m->resident ? "" : " (deloaded)");
    for (int i = 0; i < m->n_params; i++)
        fprintf(out, "%*s%s: %lld elems%s\n", depth + 2, "", m->params[i].name,
                (long long)aq_t_numel(m->params[i].tensor),
                m->params[i].trainable ? "" : " (frozen)");
    for (int i = 0; i < m->n_children; i++) dump_rec(m->children[i], out, depth + 2);
}
void aq_module_dump(aq_module *m, FILE *out) { dump_rec(m, out, 0); }

// ---------------------------------------------------------------- linear
aq_linear *aq_linear_new(const char *name, int in, int out, int has_bias, aq_rng *rng) {
    aq_linear *l = (aq_linear *)aq_alloc(1, sizeof *l);
    memset(l, 0, sizeof *l);
    aq_module *base = aq_module_new(AQ_MOD_LINEAR, name);
    memcpy(&l->base, base, sizeof(aq_module));
    aq_free(base);
    l->in = in; l->out = out; l->has_bias = has_bias;
    int64_t wshape[2] = {out, in};
    l->W = aq_t_create_dirty(g_aq_cpu_dev, 2, wshape);
    float std = 1.0f / sqrtf((float)in);
    aq_t_randn(l->W, rng, 0.f, std);
    aq_module_add_param(&l->base, "weight", l->W, 1);
    if (has_bias) {
        int64_t bshape[2] = {1, out};
        l->b = aq_t_create_dirty(g_aq_cpu_dev, 2, bshape);
        aq_t_zero(l->b);
        aq_module_add_param(&l->base, "bias", l->b, 1);
    }
    return l;
}

// bias backward: gb[c] += sum_r go[r,c]
typedef struct { aq_tensor *bias; int rows, cols; } bias_state;

static void bw_bias(aq_node *node) {
    bias_state *st = (bias_state *)node->state;
    aq_tensor *out = node->output;
    if (!st->bias->requires_grad) return;
    float *gb = (float *)aq_grad_ensure(st->bias);
    const float *go = (const float *)out->grad;
    if (!go) return;
    for (int r = 0; r < st->rows; r++)
        for (int c = 0; c < st->cols; c++)
            gb[c] += go[(size_t)r * st->cols + c];
}

static void bias_node_record(aq_tensor *bias, aq_tensor *out, int rows, int cols) {
    bias_state *st = (bias_state *)aq_alloc(1, sizeof *st);
    st->bias = bias; st->rows = rows; st->cols = cols;
    aq_tensor *inputs[1] = {bias};
    // node's "output" is the matmul out (grad source); the node must run
    // AFTER the matmul node when backward walks in reverse, which holds
    // because we record it after aq_g_matmul.
    aq_tape_record(bw_bias, 1, inputs, out, st, sizeof *st);
}

void aq_linear_forward(aq_linear *l, aq_tensor *x, aq_tensor *out) {
    aq_g_matmul(out, x, l->W, 1);   // out = x @ W^T (+ tape node)
    if (l->has_bias) {
        int rows = (int)(aq_t_numel(out) / l->out);
        const float *b = l->b->data + l->b->offset;
        float *od = out->data + out->offset;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < l->out; c++)
                od[(size_t)r * l->out + c] += b[c];
        if (aq_tape_get_current() && l->b->requires_grad)
            bias_node_record(l->b, out, rows, l->out);
    }
}

aq_tensor *aq_linear_forward_(aq_linear *l, aq_tensor *x) {
    int64_t shape[2] = {aq_t_numel(x) / l->in, l->out};
    aq_tensor *out = aq_t_create_dirty(x->dev, 2, shape);
    aq_linear_forward(l, x, out);
    return out;
}

// ---------------------------------------------------------------- embed
aq_embed *aq_embed_new(const char *name, int vocab, int dim, aq_rng *rng) {
    aq_embed *e = (aq_embed *)aq_alloc(1, sizeof *e);
    memset(e, 0, sizeof *e);
    aq_module *base = aq_module_new(AQ_MOD_EMBED, name);
    memcpy(&e->base, base, sizeof(aq_module));
    aq_free(base);
    e->vocab = vocab; e->dim = dim;
    int64_t eshape[2] = {vocab, dim};
    e->E = aq_t_create_dirty(g_aq_cpu_dev, 2, eshape);
    aq_t_randn(e->E, rng, 0.f, 0.02f);
    aq_module_add_param(&e->base, "weight", e->E, 1);
    return e;
}

void aq_embed_backward(aq_embed *e, const int *ids, int n, aq_tensor *gout) {
    if (!e->E->requires_grad || !gout->grad) return;
    float *ge = (float *)aq_grad_ensure(e->E);
    e->E->dev->ops.index_add_f32(ge, ids, (const float *)gout->grad, n, e->dim);
}

// embed tape node
typedef struct { aq_embed *e; int *ids; int n; } embed_state;

static void bw_embed(aq_node *node) {
    embed_state *st = (embed_state *)node->state;
    aq_embed_backward(st->e, st->ids, st->n, node->output);
}

static void embed_node_record(aq_embed *e, const int *ids, int n, aq_tensor *out) {
    embed_state *st = (embed_state *)aq_alloc(1, sizeof *st);
    st->e = e;
    st->ids = (int *)aq_alloc((size_t)n, sizeof(int));
    memcpy(st->ids, ids, sizeof(int) * (size_t)n);
    st->n = n;
    aq_tensor *inputs[1] = {e->E};
    aq_tape_record(bw_embed, 1, inputs, out, st, sizeof *st);
}

void aq_embed_forward(aq_embed *e, const int *ids, int n, aq_tensor *out) {
    float *od = out->data + out->offset;
    const float *ed = e->E->data + e->E->offset;
    for (int i = 0; i < n; i++)
        memcpy(od + (size_t)i * e->dim, ed + (size_t)ids[i] * e->dim,
               sizeof(float) * (size_t)e->dim);
    if (aq_tape_get_current())
        embed_node_record(e, ids, n, out);
}

aq_tensor *aq_embed_forward_(aq_embed *e, const int *ids, int n) {
    int64_t shape[2] = {n, e->dim};
    aq_tensor *out = aq_t_create_dirty(g_aq_cpu_dev, 2, shape);
    aq_embed_forward(e, ids, n, out);
    return out;
}

// ---------------------------------------------------------------- norms
aq_ln *aq_ln_new(const char *name, int dim, float eps, aq_rng *rng) {
    (void)rng;
    aq_ln *ln = (aq_ln *)aq_alloc(1, sizeof *ln);
    memset(ln, 0, sizeof *ln);
    aq_module *base = aq_module_new(AQ_MOD_LN, name);
    memcpy(&ln->base, base, sizeof(aq_module));
    aq_free(base);
    ln->dim = dim; ln->eps = eps;
    int64_t s[2] = {1, dim};
    ln->gain = aq_t_create_dirty(g_aq_cpu_dev, 2, s);
    aq_t_fill(ln->gain, 1.f);
    ln->bias = aq_t_create_dirty(g_aq_cpu_dev, 2, s);
    aq_t_zero(ln->bias);
    aq_module_add_param(&ln->base, "gain", ln->gain, 1);
    aq_module_add_param(&ln->base, "bias", ln->bias, 1);
    return ln;
}

aq_rmsn *aq_rmsn_new(const char *name, int dim, float eps, aq_rng *rng) {
    (void)rng;
    aq_rmsn *rn = (aq_rmsn *)aq_alloc(1, sizeof *rn);
    memset(rn, 0, sizeof *rn);
    aq_module *base = aq_module_new(AQ_MOD_RMSN, name);
    memcpy(&rn->base, base, sizeof(aq_module));
    aq_free(base);
    rn->dim = dim; rn->eps = eps;
    int64_t s[2] = {1, dim};
    rn->gain = aq_t_create_dirty(g_aq_cpu_dev, 2, s);
    aq_t_fill(rn->gain, 1.f);
    aq_module_add_param(&rn->base, "gain", rn->gain, 1);
    return rn;
}

void aq_ln_forward(aq_ln *ln, aq_tensor *x, aq_tensor *out) {
    aq_g_layernorm(out, x, ln->gain, ln->bias, ln->eps);
}
void aq_rmsn_forward(aq_rmsn *rn, aq_tensor *x, aq_tensor *out) {
    aq_g_rmsnorm(out, x, rn->gain, rn->eps);
}

// ---------------------------------------------------------------- GPT
void aq_gpt_config_default(aq_gpt_config *cfg) {
    memset(cfg, 0, sizeof *cfg);
    cfg->n_layer = 4;
    cfg->n_head = 4;
    cfg->n_kv_head = 4;
    cfg->n_embd = 128;
    cfg->vocab = 512;
    cfg->block_size = 256;
    cfg->ffn_mult_num = 4;
    cfg->ffn_mult_den = 1;
    cfg->use_swiglu = 0;
    cfg->use_rmsnorm = 0;
    cfg->tie_embeddings = 1;
    cfg->rope_theta = 10000.f;
    cfg->eps = 1e-5f;
    snprintf(cfg->name, sizeof cfg->name, "aqueduct-tiny");
}

static int head_dim_of(const aq_gpt_config *cfg) { return cfg->n_embd / cfg->n_head; }

aq_gpt *aq_gpt_new(const aq_gpt_config *cfg, aq_rng *rng, aq_device *dev) {
    if (cfg->n_embd % cfg->n_head) {
        AQ_ERROR("n_embd (%d) must be divisible by n_head (%d)", cfg->n_embd, cfg->n_head);
        return NULL;
    }
    (void)dev;
    aq_gpt *g = (aq_gpt *)aq_alloc(1, sizeof *g);
    memset(g, 0, sizeof *g);
    g->cfg = *cfg;
    aq_module *base = aq_module_new(AQ_MOD_MODULE, "gpt");
    memcpy(&g->base, base, sizeof(aq_module));
    aq_free(base);

    g->tok = aq_embed_new("tok_embed", cfg->vocab, cfg->n_embd, rng);
    aq_module_add_child(&g->base, &g->tok->base);

    g->blocks = (aq_block **)aq_alloc(cfg->n_layer, sizeof *g->blocks);
    int hidden = cfg->n_embd * cfg->ffn_mult_num / cfg->ffn_mult_den;
    if (cfg->use_swiglu) hidden = hidden * 2 / 3;
    hidden = AQ_MAX(hidden, 64);
    int hd = head_dim_of(cfg);
    for (int i = 0; i < cfg->n_layer; i++) {
        aq_block *b = (aq_block *)aq_alloc(1, sizeof *b);
        memset(b, 0, sizeof *b);
        aq_module *bbase = aq_module_new(AQ_MOD_BLOCK, "blk");
        memcpy(&b->base, bbase, sizeof(aq_module));
        aq_free(bbase);
        snprintf(b->base.name, sizeof b->base.name, "blk%d", i);
        b->base.streamable = 1;
        b->base.resident = 1;
        b->use_swiglu = cfg->use_swiglu;
        // Child module names are short ("q", "k", ...): the block name
        // "blkN" provides the prefix, so saved file names come out as
        // "blkN.q.weight" (single source of truth: save_tree/scan_tree).
        b->wq = aq_linear_new("q", cfg->n_embd, cfg->n_head * hd, 0, rng);
        b->wk = aq_linear_new("k", cfg->n_embd, cfg->n_kv_head * hd, 0, rng);
        b->wv = aq_linear_new("v", cfg->n_embd, cfg->n_kv_head * hd, 0, rng);
        b->wo = aq_linear_new("o", cfg->n_head * hd, cfg->n_embd, 0, rng);
        if (cfg->use_rmsnorm) {
            b->rms1 = aq_rmsn_new("n1", cfg->n_embd, cfg->eps, rng);
            b->rms2 = aq_rmsn_new("n2", cfg->n_embd, cfg->eps, rng);
        } else {
            b->ln1 = aq_ln_new("n1", cfg->n_embd, cfg->eps, rng);
            b->ln2 = aq_ln_new("n2", cfg->n_embd, cfg->eps, rng);
        }
        b->fc = aq_linear_new("fc", cfg->n_embd, hidden, 0, rng);
        if (cfg->use_swiglu) {
            b->fc2 = aq_linear_new("fc2", cfg->n_embd, hidden, 0, rng);
        }
        b->proj = aq_linear_new("proj", hidden, cfg->n_embd, 0, rng);

        aq_module_add_child(&b->base, &b->wq->base);
        aq_module_add_child(&b->base, &b->wk->base);
        aq_module_add_child(&b->base, &b->wv->base);
        aq_module_add_child(&b->base, &b->wo->base);
        if (b->ln1) aq_module_add_child(&b->base, &b->ln1->base);
        if (b->rms1) aq_module_add_child(&b->base, &b->rms1->base);
        if (b->ln2) aq_module_add_child(&b->base, &b->ln2->base);
        if (b->rms2) aq_module_add_child(&b->base, &b->rms2->base);
        aq_module_add_child(&b->base, &b->fc->base);
        if (b->fc2) aq_module_add_child(&b->base, &b->fc2->base);
        aq_module_add_child(&b->base, &b->proj->base);
        aq_module_add_child(&g->base, &b->base);
        g->blocks[i] = b;
    }
    if (cfg->use_rmsnorm) {
        g->rmsf = aq_rmsn_new("norm_f", cfg->n_embd, cfg->eps, rng);
        aq_module_add_child(&g->base, &g->rmsf->base);
    } else {
        g->lnf = aq_ln_new("norm_f", cfg->n_embd, cfg->eps, rng);
        aq_module_add_child(&g->base, &g->lnf->base);
    }
    if (!cfg->tie_embeddings) {
        g->lm_head = aq_linear_new("lm_head", cfg->n_embd, cfg->vocab, 0, rng);
        aq_module_add_child(&g->base, &g->lm_head->base);
    }
    AQ_INFO("gpt '%s': %d layers, %d heads (%d kv), dim %d, vocab %d, ctx %d "
            "-> %s params (%s f32)",
            cfg->name, cfg->n_layer, cfg->n_head, cfg->n_kv_head, cfg->n_embd,
            cfg->vocab, cfg->block_size,
            aq_fmt_bytes((uint64_t)aq_module_param_bytes(&g->base)),
            aq_fmt_bytes((uint64_t)aq_module_param_bytes(&g->base)));
    return g;
}

void aq_gpt_free(aq_gpt *g) {
    if (!g) return;
    // base is the first member of aq_gpt, so aq_module_free(&g->base) frees
    // the children (each module struct starts with its base) AND g itself.
    // Free the block pointer array first, while g is still valid.
    aq_free(g->blocks);
    aq_module_free(&g->base);
}

// ------------------------------------------ attention (tape-recorded)
// One tape node per block covers: causal-softmax attention + RoPE-identity
// backward (RoPE is orthogonal, so we rotate the gradients back).
// Saves: q, k, v, att probs. Backward computes dq,dk,dv and accumulates
// into q->grad, k->grad, v->grad (which then flow through the recorded
// matmul nodes into wq/wk/wv and xn).

typedef struct {
    aq_tensor *q, *k, *v;
    aq_tensor *att;         // (B*H, T, T) softmax probs
    int B, T, H, HKV, hd;
    float rope_theta;
} attn_state;

static void rope_rotate_back(float *x, int n_heads, int head_dim, int seq_len,
                             double theta) {
    // inverse RoPE = RoPE with negative angles
    const double base = theta;
    for (int t = 0; t < seq_len; t++) {
        for (int h = 0; h < n_heads; h++) {
            float *xr = x + ((size_t)t * n_heads + h) * head_dim;
            for (int i = 0; i < head_dim; i += 2) {
                double freq = pow(base, -(double)i / head_dim);
                double ang = -(double)t * freq;
                float cs = (float)cos(ang), sn = (float)sin(ang);
                float x0 = xr[i], x1 = xr[i + 1];
                xr[i]     = x0 * cs - x1 * sn;
                xr[i + 1] = x0 * sn + x1 * cs;
            }
        }
    }
}

static void bw_attn(aq_node *node) {
    attn_state *st = (attn_state *)node->state;
    aq_tensor *out = node->output;      // attn_out (B*T, H*hd)
    int B = st->B, T = st->T, H = st->H, HKV = st->HKV, hd = st->hd;
    aq_device *dev = out->dev;
    const float *go = (const float *)out->grad;
    if (!go) return;

    float *dq = (float *)aq_alloc_dirty((size_t)B * T * H * hd, 4);
    float *dk = (float *)aq_alloc_dirty((size_t)B * T * HKV * hd, 4);
    float *dv = (float *)aq_alloc_dirty((size_t)B * T * HKV * hd, 4);
    memset(dq, 0, (size_t)B * T * H * hd * 4);
    memset(dk, 0, (size_t)B * T * HKV * hd * 4);
    memset(dv, 0, (size_t)B * T * HKV * hd * 4);
    float *dS = (float *)aq_alloc_dirty((size_t)T * T, 4);
    float *dot = (float *)aq_alloc_dirty((size_t)T * hd, 4);

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int kvh = h % HKV;
            // gather this head's slices into contiguous buffers — the
            // storage layout is (B*T, H, hd), so each token's head slice
            // is strided by H*hd (mirrors the forward's gather)
            float *go_h = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *q_h  = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *k_h  = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *v_h  = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *dq_h = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *dk_h = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *dv_h = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            memset(dq_h, 0, (size_t)T * hd * 4);
            memset(dk_h, 0, (size_t)T * hd * 4);
            memset(dv_h, 0, (size_t)T * hd * 4);
            for (int t = 0; t < T; t++) {
                memcpy(go_h + (size_t)t * hd,
                       go + ((size_t)(b * T + t)) * H * hd + (size_t)h * hd, (size_t)hd * 4);
                memcpy(q_h + (size_t)t * hd,
                       st->q->data + ((size_t)(b * T + t)) * H * hd + (size_t)h * hd, (size_t)hd * 4);
                memcpy(k_h + (size_t)t * hd,
                       st->k->data + ((size_t)(b * T + t)) * HKV * hd + (size_t)kvh * hd, (size_t)hd * 4);
                memcpy(v_h + (size_t)t * hd,
                       st->v->data + ((size_t)(b * T + t)) * HKV * hd + (size_t)kvh * hd, (size_t)hd * 4);
            }
            const float *A = st->att->data + (((size_t)b * H + h) * T) * T;
            // attention scale (matches forward: S = scale * q k^T)
            const float scale = 1.0f / sqrtf((float)hd);

            // dv_h += A^T @ go_h : (T,hd) accumulate
            aq_op_matmul_at_b(A, go_h, dv_h, T, T, hd, dev);

            // G = go_h @ v_h^T : (T,T)
            dev->ops.matmul_f32(go_h, v_h, dS, T, hd, T, 1);
            // softmax backward: dA = A ∘ (G - rowsum(G∘A)) — gradient wrt
            // the SCALED scores S = scale * (q k^T)
            for (int r = 0; r < T; r++) {
                const float *arow = A + (size_t)r * T;
                float *grow = dS + (size_t)r * T;
                double s = 0;
                for (int c = 0; c <= r; c++) s += (double)grow[c] * arow[c];
                for (int c = 0; c <= r; c++)
                    grow[c] = arow[c] * (grow[c] - (float)s);
                for (int c = r + 1; c < T; c++) grow[c] = 0.f;
            }
            // dq_h += (scale*dA) @ k_h  (T,hd); dk_h += (scale*dA)^T @ q_h.
            // Fold the attention scale into dS ONCE so both directions and
            // all GQA heads sharing this kv slice accumulate correctly.
            for (int r = 0; r < T; r++)
                for (int c = 0; c < T; c++)
                    dS[(size_t)r * T + c] *= scale;
            dev->ops.matmul_f32(dS, k_h, dot, T, T, hd, 0);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < hd; i++)
                    dq_h[(size_t)t * hd + i] += dot[(size_t)t * hd + i];
            aq_op_matmul_at_b(dS, q_h, dk_h, T, T, hd, dev);

            // scatter per-head grads back into the (B*T, H, hd) layout.
            // dq is exclusive to this head (memcpy); dk/dv are shared by
            // GQA groups so they must ADD.
            for (int t = 0; t < T; t++) {
                memcpy(dq + ((size_t)(b * T + t)) * H * hd + (size_t)h * hd,
                       dq_h + (size_t)t * hd, (size_t)hd * 4);
                float *dk_dst = dk + ((size_t)(b * T + t)) * HKV * hd + (size_t)kvh * hd;
                float *dv_dst = dv + ((size_t)(b * T + t)) * HKV * hd + (size_t)kvh * hd;
                for (int i = 0; i < hd; i++) {
                    dk_dst[i] += dk_h[(size_t)t * hd + i];
                    dv_dst[i] += dv_h[(size_t)t * hd + i];
                }
            }
            aq_free(go_h); aq_free(q_h); aq_free(k_h); aq_free(v_h);
            aq_free(dq_h); aq_free(dk_h); aq_free(dv_h);
        }
    }
    // undo RoPE on dq, dk (rotate gradients back to pre-RoPE space)
    for (int b = 0; b < B; b++) {
        rope_rotate_back(dq + (size_t)b * T * H * hd, H, hd, T, st->rope_theta);
        rope_rotate_back(dk + (size_t)b * T * HKV * hd, HKV, hd, T, st->rope_theta);
    }
    if (st->q->requires_grad) aq_grad_acc(st->q, dq, (int64_t)B * T * H * hd);
    if (st->k->requires_grad) aq_grad_acc(st->k, dk, (int64_t)B * T * HKV * hd);
    if (st->v->requires_grad) aq_grad_acc(st->v, dv, (int64_t)B * T * HKV * hd);
    aq_free(dq); aq_free(dk); aq_free(dv); aq_free(dS); aq_free(dot);
}

static void attn_node_record(attn_state *st, aq_tensor *out) {
    aq_tensor *inputs[3] = {st->q, st->k, st->v};
    aq_node *node = aq_tape_record(bw_attn, 3, inputs, out, st, sizeof *st);
    (void)node;
}

// The stream engine registers a callback to learn each layer's attn seq.
void aq_gpt_set_layer_tag(aq_gpt *g, void (*cb)(void *, int), void *user) {
    g->layer_tag_cb = cb;
    g->layer_tag_user = user;
}

// residual add recorded on the tape: out = x + branch (OUT OF PLACE — a
// fresh tensor). Backward: gx += go, gbranch += go. Out-of-place is
// essential: saved activations (LN inputs, attention q/k/v) must not be
// mutated by later ops, and each residual needs its own gradient version.
typedef struct { aq_tensor *x; } resid_state;

static void bw_resid(aq_node *node) {
    resid_state *st = (resid_state *)node->state;
    aq_tensor *x = st->x;
    aq_tensor *out = node->output;
    aq_tensor *branch = node->inputs[0];
    if (!out->grad) return;
    if (x->requires_grad)
        aq_grad_acc(x, (const float *)out->grad, aq_t_numel(out));
    if (branch->requires_grad)
        aq_grad_acc(branch, (const float *)out->grad, aq_t_numel(out));
}

static aq_tensor *resid_add(aq_tensor *x, aq_tensor *branch) {
    aq_tensor *out = aq_t_create_dirty(x->dev, x->rank, x->shape);
    aq_op_add(out, x, branch);
    if (aq_tape_get_current()) {
        resid_state *st = (resid_state *)aq_alloc(1, sizeof *st);
        st->x = x;
        aq_tensor *inputs[1] = {branch};
        aq_tape_record(bw_resid, 1, inputs, out, st, sizeof *st);
    }
    return out;
}

// ----------------------------------------------------------- block forward
static aq_tensor *block_forward(aq_gpt *g, aq_block *b, aq_tensor *x, int B, int T, int layer_idx) {
    int H = g->cfg.n_head, HKV = g->cfg.n_kv_head;
    int hd = head_dim_of(&g->cfg);
    int C = g->cfg.n_embd;
    aq_device *dev = x->dev;

    // ---- attention ----
    aq_tensor *xn = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, C});
    if (b->ln1) aq_ln_forward(b->ln1, x, xn);
    else        aq_rmsn_forward(b->rms1, x, xn);

    aq_tensor *q = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, H * hd});
    aq_tensor *k = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, HKV * hd});
    aq_tensor *v = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, HKV * hd});
    aq_linear_forward(b->wq, xn, q);
    aq_linear_forward(b->wk, xn, k);
    aq_linear_forward(b->wv, xn, v);

    // RoPE (position = t within each sequence)
    for (int bb = 0; bb < B; bb++) {
        float *qb = q->data + (size_t)bb * T * H * hd;
        float *kb = k->data + (size_t)bb * T * HKV * hd;
        dev->ops.rope_f32(qb, kb, H, hd, HKV, T, (int)g->cfg.rope_theta);
    }

    // scores + softmax + weighted sum, per (batch, head)
    float scale = 1.0f / sqrtf((float)hd);
    aq_tensor *att = aq_t_create_dirty(dev, 2, (int64_t[]){(int64_t)B * H * T, T});
    aq_tensor *attn_out = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, H * hd});
    for (int bb = 0; bb < B; bb++) {
        for (int h = 0; h < H; h++) {
            int kvh = h % HKV;
            float *qh = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *kh = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            float *vh = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            for (int t = 0; t < T; t++) {
                memcpy(qh + (size_t)t * hd,
                       q->data + ((size_t)(bb * T + t)) * H * hd + (size_t)h * hd,
                       (size_t)hd * 4);
                memcpy(kh + (size_t)t * hd,
                       k->data + ((size_t)(bb * T + t)) * HKV * hd + (size_t)kvh * hd,
                       (size_t)hd * 4);
                memcpy(vh + (size_t)t * hd,
                       v->data + ((size_t)(bb * T + t)) * HKV * hd + (size_t)kvh * hd,
                       (size_t)hd * 4);
            }
            float *S = att->data + (((size_t)bb * H + h) * T) * T;
            dev->ops.matmul_f32(qh, kh, S, T, hd, T, 1);
            for (int r = 0; r < T; r++) {
                float *row = S + (size_t)r * T;
                for (int c = 0; c <= r; c++) row[c] *= scale;
                for (int c = r + 1; c < T; c++) row[c] = -INFINITY;
            }
            dev->ops.softmax_f32(S, T, T);
            float *oh = (float *)aq_alloc_dirty((size_t)T * hd, 4);
            dev->ops.matmul_f32(S, vh, oh, T, T, hd, 0);
            for (int t = 0; t < T; t++)
                memcpy(attn_out->data + ((size_t)(bb * T + t)) * H * hd + (size_t)h * hd,
                       oh + (size_t)t * hd, (size_t)hd * 4);
            aq_free(qh); aq_free(kh); aq_free(vh); aq_free(oh);
        }
    }

    // record attention backward node; retain q,k,v,att for backward (the
    // tape frees them when it is destroyed)
    if (aq_tape_get_current()) {
        attn_state *st = (attn_state *)aq_alloc(1, sizeof *st);
        st->q = q; st->k = k; st->v = v; st->att = att;
        st->B = B; st->T = T; st->H = H; st->HKV = HKV; st->hd = hd;
        st->rope_theta = g->cfg.rope_theta;
        attn_node_record(st, attn_out);
        aq_tape_own(q); aq_tape_own(k); aq_tape_own(v); aq_tape_own(att);
        // tag this node's seq for the layer-streaming backward walk
        if (g->layer_tag_cb)
            g->layer_tag_cb(g->layer_tag_user, aq_tape_current_len() - 1);
    } else {
        aq_t_free(att);
    }

    aq_tensor *att_proj = aq_linear_forward_(b->wo, attn_out);
    aq_tensor *x2 = resid_add(x, att_proj);
    aq_t_free(att_proj);
    aq_t_free(attn_out);
    aq_t_free(q); aq_t_free(k); aq_t_free(v);
    aq_t_free(xn);

    // ---- MLP ----
    aq_tensor *xn2 = aq_t_create_dirty(dev, 2, (int64_t[]){B * T, C});
    if (b->ln2) aq_ln_forward(b->ln2, x2, xn2);
    else        aq_rmsn_forward(b->rms2, x2, xn2);
    aq_tensor *hf = aq_linear_forward_(b->fc, xn2);
    if (b->use_swiglu) {
        aq_tensor *gate = aq_linear_forward_(b->fc2, xn2);
        aq_tensor *act = aq_t_create_dirty(dev, 2, hf->shape);
        aq_g_silu_mul(act, hf, gate);
        aq_t_free(hf); aq_t_free(gate);
        hf = act;
    } else {
        aq_tensor *act = aq_t_create_dirty(dev, 2, hf->shape);
        aq_g_gelu(act, hf);
        aq_t_free(hf);
        hf = act;
    }
    aq_tensor *mproj = aq_linear_forward_(b->proj, hf);
    aq_tensor *x3 = resid_add(x2, mproj);
    aq_t_free(mproj); aq_t_free(hf); aq_t_free(xn2);
    aq_t_free(x2);
    return x3;
}

aq_tensor *aq_block_forward_new(aq_gpt *g, aq_block *b, aq_tensor *x, int B, int T) {
    return block_forward(g, b, x, B, T, b - g->blocks[0]);
}

void aq_block_forward_pub(aq_gpt *g, aq_block *b, aq_tensor *x, int B, int T) {
    // in-place convenience wrapper (returns nothing); the returned tensor
    // from block_forward is freed here — ONLY for inference / no-tape use.
    aq_tensor *out = block_forward(g, b, x, B, T, b - g->blocks[0]);
    // copy back into x for the wrapper contract
    memcpy(x->data + x->offset, out->data + out->offset,
           sizeof(float) * (size_t)aq_t_numel(x));
    aq_t_free(out);
}

void aq_gpt_forward(aq_gpt *g, const int *tokens, int B, int T,
                    aq_tensor *logits_out, const int *targets,
                    aq_tensor **loss_out, int train) {
    (void)train;
    aq_tensor *x = aq_embed_forward_(g->tok, tokens, B * T);
    for (int i = 0; i < g->cfg.n_layer; i++) {
        aq_tensor *xn = block_forward(g, g->blocks[i], x, B, T, i);
        aq_t_free(x);
        x = xn;
    }
    // final norm out-of-place so the saved pre-norm activation keeps its
    // values for backward (in-place would corrupt the saved input)
    aq_tensor *xf = aq_t_create_dirty(x->dev, x->rank, x->shape);
    if (g->lnf) aq_ln_forward(g->lnf, x, xf);
    else        aq_rmsn_forward(g->rmsf, x, xf);
    if (g->cfg.tie_embeddings)
        aq_g_matmul(logits_out, xf, g->tok->E, 1);
    else
        aq_g_matmul(logits_out, xf, g->lm_head->W, 1);
    if (targets && loss_out)
        *loss_out = aq_g_cross_entropy(logits_out, targets, -100, NULL, 1.f);
    aq_t_free(xf);
    aq_t_free(x);
}

void aq_gpt_backward(aq_gpt *g, aq_tensor *loss) {
    (void)g;
    aq_backward(loss);
}

int64_t aq_gpt_nparams(const aq_gpt *g) { return aq_module_nparams((aq_module *)&g->base); }

// --------------------------------------------------------------- save/load
// Build the full dotted name for a param during save (mirrors scan_tree).

static void save_tree(aqt_writer *w, aq_module *m, const char *prefix) {
    char full[160];
    for (int i = 0; i < m->n_params; i++) {
        aq_param *p = &m->params[i];
        if (prefix && *prefix)
            snprintf(full, sizeof full, "%s%s.%s", prefix, m->name, p->name);
        else if (m->parent)
            snprintf(full, sizeof full, "%s.%s", m->name, p->name);
        else
            snprintf(full, sizeof full, "%s", p->name);
        int64_t shape[4];
        for (int d = 0; d < p->tensor->rank && d < 4; d++) shape[d] = p->tensor->shape[d];
        aqt_writer_add(w, full, AQ_QTYPE_F32, p->tensor->rank, shape,
                       p->tensor->data + p->tensor->offset);
    }
    char next[160];
    for (int i = 0; i < m->n_children; i++) {
        if (prefix && *prefix)
            snprintf(next, sizeof next, "%s%s.", prefix, m->name);
        else if (m->parent)
            snprintf(next, sizeof next, "%s.", m->name);
        else
            next[0] = 0;
        save_tree(w, m->children[i], next);
    }
}

int aq_gpt_save(aq_gpt *g, const char *path, const char *meta_extra_json) {
    // streamed models may have layers deloaded (weights on disk, t->data
    // freed): reload everything before walking the tree. This was a
    // heap-use-after-free before v0.2 (found by ASan).
    if (g->stream_engine) {
        struct aq_stream *st = (struct aq_stream *)g->stream_engine;
        int reloaded = 0;
        for (int i = 0; i < g->cfg.n_layer; i++)
            if (!st->layers[i].weights_loaded) {
                extern int aq_stream_layer_load_pub(struct aq_stream *, int);
                aq_stream_layer_load_pub(st, i);
                reloaded++;
            }
        (void)reloaded;
    }
    aqt_writer *w = aqt_writer_begin();
    aq_sb sb; aq_sb_init(&sb);
    aq_sb_addf(&sb, "{\"arch\": \"gpt\", \"n_layer\": %d, \"n_head\": %d, "
               "\"n_kv_head\": %d, \"n_embd\": %d, \"vocab\": %d, "
               "\"block_size\": %d, \"use_swiglu\": %d, \"use_rmsnorm\": %d, "
               "\"tie_embeddings\": %d, \"rope_theta\": %.1f, \"eps\": %g, "
               "\"ffn_mult\": \"%d/%d\", \"aqueduct_version\": \"%s\"",
               g->cfg.n_layer, g->cfg.n_head, g->cfg.n_kv_head, g->cfg.n_embd,
               g->cfg.vocab, g->cfg.block_size, g->cfg.use_swiglu,
               g->cfg.use_rmsnorm, g->cfg.tie_embeddings, g->cfg.rope_theta,
               g->cfg.eps, g->cfg.ffn_mult_num, g->cfg.ffn_mult_den, AQ_VERSION);
    if (meta_extra_json && *meta_extra_json) {
        const char *extra = meta_extra_json;
        if (*extra == '{') extra++;
        size_t el = strlen(extra);
        while (el && (extra[el - 1] == '}' || extra[el - 1] == ' '))
            el--;
        aq_sb_add(&sb, ", ", 2);
        aq_sb_add(&sb, extra, el);
    }
    aq_sb_add(&sb, "}", 1);
    aqt_writer_set_meta(w, aq_sb_cstr(&sb));
    aq_sb_free(&sb);
    save_tree(w, &g->base, "");
    int rc = aqt_writer_finish(w, path);
    aqt_writer_destroy(w);
    return rc;
}

aq_gpt *aq_gpt_load(aqt_file *f, aq_device *dev, char *errbuf, size_t errlen) {
    if (!f->meta_ok) {
        if (errbuf) snprintf(errbuf, errlen, "missing/incomplete metadata (arch params)");
        return NULL;
    }
    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = f->n_layer;
    cfg.n_head = f->n_head;
    cfg.n_kv_head = f->n_kv_head;
    cfg.n_embd = f->n_embd;
    cfg.vocab = f->vocab;
    cfg.block_size = f->block_size;
    cfg.use_swiglu = (int)aqt_meta_get_int(f->meta_json, "use_swiglu", 0);
    cfg.use_rmsnorm = (int)aqt_meta_get_int(f->meta_json, "use_rmsnorm", 0);
    cfg.tie_embeddings = (int)aqt_meta_get_int(f->meta_json, "tie_embeddings", 1);
    aq_rng rng; aq_rng_seed(&rng, 1234);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, dev);
    if (!g) return NULL;
    for (int i = 0; i < aqt_tensor_count(f); i++) {
        const char *name = aqt_tensor_name(f, i);
        aq_param *p = aq_module_param(&g->base, name);
        if (!p) {
            AQ_WARN("aqt: tensor '%s' in file but not in model (skipped)", name);
            continue;
        }
        aq_tensor *t = aqt_read_tensor(f, name, dev);
        if (!t) {
            if (errbuf) snprintf(errbuf, errlen, "failed to read tensor '%s'", name);
            aq_gpt_free(g);
            return NULL;
        }
        if (aq_t_numel(t) != aq_t_numel(p->tensor)) {
            if (errbuf) snprintf(errbuf, errlen, "shape mismatch on '%s'", name);
            aq_t_free(t); aq_gpt_free(g);
            return NULL;
        }
        memcpy(p->tensor->data, t->data, (size_t)aq_t_numel(t) * 4);
        aq_t_free(t);
    }
    return g;
}

// ---------------------------------------------------------------- optimizer
static int kind_uses_momenta(const aq_optimizer *o) { return o->kind != AQ_OPT_SGD; }

static void collect_params(aq_module *m, aq_param ***arr, int *cap, int *n) {
    for (int i = 0; i < m->n_params; i++) {
        if (!m->params[i].trainable) continue;
        if (*n == *cap) {
            *cap *= 2;
            *arr = (aq_param **)aq_reallocf(*arr, (size_t)*cap, sizeof(aq_param *));
        }
        (*arr)[(*n)++] = &m->params[i];
    }
    for (int i = 0; i < m->n_children; i++)
        collect_params(m->children[i], arr, cap, n);
}

aq_optimizer *aq_opt_new(aq_opt_kind kind, double lr, aq_module *root) {
    aq_optimizer *o = (aq_optimizer *)aq_alloc(1, sizeof *o);
    memset(o, 0, sizeof *o);
    o->kind = kind;
    o->lr = lr;
    o->beta1 = 0.9; o->beta2 = 0.999; o->eps = 1e-8;
    o->weight_decay = (kind == AQ_OPT_ADAMW) ? 0.01 : 0.0;
    o->clip_norm = 1.0;
    // Collect trainable params in true module order (depth-first,
    // children in declaration order). The layer-streaming optimizer relies
    // on each block's params being a CONTIGUOUS range of this list — the
    // previous stack-based collection reversed the order and broke that
    // assumption (NULL derefs in streamed subset steps).
    int cap = 64;
    o->params = (aq_param **)aq_alloc(cap, sizeof(aq_param *));
    o->cap_params = cap;
    int n = 0;
    collect_params(root, &o->params, &cap, &n);
    o->n_params = n;
    o->state = (struct opt_state *)aq_alloc((size_t)(n ? n : 1), sizeof *o->state);
    memset(o->state, 0, (size_t)(n ? n : 1) * sizeof *o->state);
    for (int i = 0; i < n; i++) {
        int64_t cnt = aq_t_numel(o->params[i]->tensor);
        o->state[i].n = cnt;
        if (kind != AQ_OPT_SGD) {
            o->state[i].m = (float *)aq_alloc((size_t)cnt, 4);
            o->state[i].v = (float *)aq_alloc((size_t)cnt, 4);
        }
    }
    AQ_INFO("optimizer: %s lr=%g over %d params (%s)",
            kind == AQ_OPT_SGD ? "sgd" : kind == AQ_OPT_ADAM ? "adam" : "adamw",
            lr, n, aq_fmt_bytes((uint64_t)aq_module_param_bytes(root)));
    return o;
}

void aq_opt_free(aq_optimizer *o) {
    if (!o) return;
    for (int i = 0; i < o->n_params; i++) {
        aq_free(o->state[i].m);
        aq_free(o->state[i].v);
    }
    aq_free(o->state);
    aq_free(o->params);
    aq_free(o);
}

void aq_opt_set_sched(aq_optimizer *o, int sched, int64_t warmup, int64_t total) {
    o->sched = sched;
    o->warmup_steps = warmup;
    o->total_steps = total;
}

double aq_opt_lr_now(const aq_optimizer *o) {
    if (!o->sched) return o->lr;
    int64_t t = o->step;
    if (t < o->warmup_steps)
        return o->lr * (double)(t + 1) / (double)(o->warmup_steps);
    if (t >= o->total_steps) return o->lr * 0.1; // floor: 10% of base
    double prog = (double)(t - o->warmup_steps) /
                  (double)AQ_MAX(1, o->total_steps - o->warmup_steps);
    double cos_factor = 0.5 * (1.0 + cos(M_PI * prog));
    return o->lr * (0.1 + 0.9 * cos_factor);
}

double aq_opt_step(aq_optimizer *o) {
    // global grad norm
    double gnorm_sq = 0;
    for (int i = 0; i < o->n_params; i++) {
        aq_tensor *t = o->params[i]->tensor;
        if (!t->grad) continue;
        int64_t n = aq_t_numel(t);
        const float *g = (const float *)t->grad;
        for (int64_t j = 0; j < n; j++) gnorm_sq += (double)g[j] * g[j];
    }
    double gnorm = sqrt(gnorm_sq);
    float clip_scale = 1.0f;
    if (o->clip_norm > 0 && gnorm > o->clip_norm)
        clip_scale = (float)(o->clip_norm / (gnorm + 1e-6));

    o->step++;
    double lr = aq_opt_lr_now(o);
    double bc1 = 1.0 - pow(o->beta1, (double)o->step);
    double bc2 = 1.0 - pow(o->beta2, (double)o->step);

    int n = o->n_params;
    for (int i = 0; i < n; i++) {
        aq_tensor *t = o->params[i]->tensor;
        if (!t->grad) continue;
        float *w = t->data + t->offset;
        const float *g = (const float *)t->grad;
        int64_t numel = aq_t_numel(t);
        float *m = kind_uses_momenta(o) ? o->state[i].m : NULL;
        float *v = kind_uses_momenta(o) ? o->state[i].v : NULL;
        for (int64_t j = 0; j < numel; j++) {
            double gj = (double)g[j] * clip_scale;
            if (o->weight_decay > 0) gj += o->weight_decay * w[j];
            if (o->kind == AQ_OPT_SGD) {
                w[j] -= (float)(lr * gj);
            } else {
                m[j] = (float)(o->beta1 * m[j] + (1 - o->beta1) * gj);
                v[j] = (float)(o->beta2 * v[j] + (1 - o->beta2) * gj * gj);
                double mh = m[j] / bc1;
                double vh = v[j] / bc2;
                w[j] -= (float)(lr * mh / (sqrt(vh) + o->eps));
            }
        }
    }
    return gnorm;
}

int aq_gpt_save_with_tok(aq_gpt *g, const char *path, aq_tokenizer *tok) {
    if (!tok) return aq_gpt_save(g, path, NULL);
    // save the model, then rebuild the file with tokenizer tensors by
    // loading + re-writing: pragmatic single-pass approach — open the saved
    // file, copy its tensors into a new writer, add tokenizer tensors.
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    if (aq_gpt_save(g, tmp, NULL) != 0) return -1;
    aqt_file f;
    if (aqt_open(&f, tmp) != 0) return -1;
    aqt_writer *w = aqt_writer_begin();
    aqt_writer_set_meta(w, f.meta_json);
    for (int i = 0; i < aqt_tensor_count(&f); i++) {
        const char *name = aqt_tensor_name(&f, i);
        aq_tensor_entry e;
        const void *raw = aqt_raw_bytes(&f, name, &e);
        int64_t shape[4];
        for (int d = 0; d < e.rank; d++) shape[d] = e.dim[d];
        aqt_writer_add_raw(w, name, (aq_qtype)e.qtype, e.rank, shape, raw, e.nbytes);
    }
    aq_tok_save(tok, w);
    int rc = aqt_writer_finish(w, path);
    aqt_writer_destroy(w);
    aqt_close(&f);
    unlink(tmp);
    return rc;
}

// ------------------------------------------------- streamed optimizer passes
// The stream engine steps the optimizer one layer at a time: it loads a
// layer's weights+grads+moments, updates them, spills them back, and frees
// the RAM. aq_opt_step_subset performs the Adam/AdamW/SGD update over the
// param range [from, to) of the optimizer's param list.

static double opt_update_range(aq_optimizer *o, int from, int to) {
    // global grad norm over the range
    double gnorm_sq = 0;
    for (int i = from; i < to; i++) {
        aq_tensor *t = o->params[i]->tensor;
        if (!t->grad) continue;
        int64_t n = aq_t_numel(t);
        const float *g = (const float *)t->grad;
        for (int64_t j = 0; j < n; j++) gnorm_sq += (double)g[j] * g[j];
    }
    double gnorm = sqrt(gnorm_sq);
    float clip_scale = 1.0f;
    if (o->clip_norm > 0 && gnorm > o->clip_norm)
        clip_scale = (float)(o->clip_norm / (gnorm + 1e-6));

    double lr = aq_opt_lr_now(o);
    double bc1 = 1.0 - pow(o->beta1, (double)o->step);
    double bc2 = 1.0 - pow(o->beta2, (double)o->step);
    int use_mom = o->kind != AQ_OPT_SGD;

    for (int i = from; i < to; i++) {
        aq_tensor *t = o->params[i]->tensor;
        if (!t->grad) continue;
        float *w = t->data + t->offset;
        const float *g = (const float *)t->grad;
        int64_t n = aq_t_numel(t);
        float *m = use_mom ? o->state[i].m : NULL;
        float *v = use_mom ? o->state[i].v : NULL;
        if (use_mom && (!m || !v)) {
            int64_t n2 = aq_t_numel(t);
            if (!m) { m = o->state[i].m = (float *)aq_alloc((size_t)n2, 4); }
            if (!v) { v = o->state[i].v = (float *)aq_alloc((size_t)n2, 4); }
        }
        for (int64_t j = 0; j < n; j++) {
            double gj = (double)g[j] * clip_scale;
            if (o->weight_decay > 0) gj += o->weight_decay * w[j];
            if (o->kind == AQ_OPT_SGD) {
                w[j] -= (float)(lr * gj);
            } else {
                m[j] = (float)(o->beta1 * m[j] + (1 - o->beta1) * gj);
                v[j] = (float)(o->beta2 * v[j] + (1 - o->beta2) * gj * gj);
                double mh = m[j] / bc1;
                double vh = v[j] / bc2;
                w[j] -= (float)(lr * mh / (sqrt(vh) + o->eps));
            }
        }
    }
    return gnorm;
}

void aq_opt_begin_pass(aq_optimizer *o) {
    o->step++;   // schedule advances once per pass, not per subset
}

double aq_opt_step_subset(aq_optimizer *o, int from, int to) {
    if (from < 0) from = 0;
    if (to > o->n_params) to = o->n_params;
    if (from >= to) return 0;
    return opt_update_range(o, from, to);
}
