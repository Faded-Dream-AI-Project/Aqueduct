// aq_stream.c — layer-streaming engine implementation.
#define _GNU_SOURCE
#include "aq_stream.h"
#include "aq_autograd.h"
#include <inttypes.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>

// ---------------------------------------------------------------- spill
#define SPILL_MAGIC 0x54504953ULL   // "SIPT"

typedef struct {
    uint64_t magic;
    int64_t  elems;
    uint64_t crc;
} spill_hdr;

int aq_spill_init(aq_spill *s, const char *dir) {
    memset(s, 0, sizeof *s);
    snprintf(s->dir, sizeof s->dir, "%s", dir);
    aq_mkdir_p(dir);
    return 0;
}

void aq_spill_reset(aq_spill *s) {
    // remove all files in the spill dir
    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -f %s/*.spill 2>/dev/null", s->dir);
    if (system(cmd) != 0) { /* best effort */ }
    s->bytes_written = s->bytes_read = 0;
    s->n_files = 0;
}

void aq_spill_destroy(aq_spill *s) {
    aq_spill_reset(s);
}

static void spill_path(char *buf, size_t len, const aq_spill *s, int id) {
    snprintf(buf, len, "%s/%06d.spill", s->dir, id);
}

int aq_spill_write(aq_spill *s, const float *data, int64_t n) {
    spill_hdr h = { SPILL_MAGIC, n, aq_crc64(data, (size_t)n * 4) };
    char path[600];
    int id = s->n_files++;
    spill_path(path, sizeof path, s, id);
    FILE *f = fopen(path, "wb");
    if (!f) {
        AQ_ERROR("spill: cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    fwrite(&h, sizeof h, 1, f);
    if (n > 0) fwrite(data, 4, (size_t)n, f);
    fclose(f);
    s->bytes_written += (uint64_t)n * 4;
    return id;
}

int aq_spill_read(aq_spill *s, int id, float *out, int64_t n) {
    char path[600];
    spill_path(path, sizeof path, s, id);
    FILE *f = fopen(path, "rb");
    if (!f) {
        AQ_ERROR("spill: cannot read %s: %s", path, strerror(errno));
        return -1;
    }
    spill_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != SPILL_MAGIC || h.elems != n) {
        AQ_ERROR("spill: corrupt spill file %s", path);
        fclose(f);
        return -1;
    }
    if (n > 0 && fread(out, 4, (size_t)n, f) != (size_t)n) {
        AQ_ERROR("spill: short read on %s", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    if (aq_crc64(out, (size_t)n * 4) != h.crc) {
        AQ_WARN("spill: CRC mismatch on %s (continuing)", path);
    }
    s->bytes_read += (uint64_t)n * 4;
    return 0;
}

uint64_t aq_spill_file_size(aq_spill *s, int id) {
    char path[600];
    spill_path(path, sizeof path, s, id);
    int64_t sz = aq_file_size(path);
    return sz < 0 ? 0 : (uint64_t)sz;
}

// ------------------------------------------------------------- stream engine
aq_stream *aq_stream_new(aq_gpt *model, uint64_t budget_bytes,
                         const char *spill_dir) {
    aq_stream *st = (aq_stream *)aq_alloc(1, sizeof *st);
    memset(st, 0, sizeof *st);
    st->model = model;
    st->budget_bytes = budget_bytes;
    st->hard_bytes = budget_bytes ? budget_bytes + (512ULL << 20) : 0;
    aq_spill_init(&st->spill, spill_dir ? spill_dir : "/tmp/aqueduct-spill");
    st->n_layers = model->cfg.n_layer;
    st->layers = (struct layer_state *)aq_alloc((size_t)st->n_layers,
                                                sizeof *st->layers);
    memset(st->layers, 0, (size_t)st->n_layers * sizeof *st->layers);
    for (int i = 0; i < st->n_layers; i++) {
        st->layers[i].act_spill_id = -1;
        st->layers[i].dact_spill_id = -1;
        st->layers[i].weights_loaded = 1;
        st->layers[i].grads_loaded = 1;
        st->layers[i].moments_loaded = 1;
    }
    // weights size per layer from the module tree
    for (int i = 0; i < st->n_layers; i++) {
        aq_block *b = model->blocks[i];
        int64_t bytes = 0;
        bytes += aq_t_numel(b->wq->W) * 4;
        bytes += aq_t_numel(b->wk->W) * 4;
        bytes += aq_t_numel(b->wv->W) * 4;
        bytes += aq_t_numel(b->wo->W) * 4;
        bytes += aq_t_numel(b->fc->W) * 4;
        if (b->fc2) bytes += aq_t_numel(b->fc2->W) * 4;
        bytes += aq_t_numel(b->proj->W) * 4;
        if (b->ln1) { bytes += aq_t_numel(b->ln1->gain) * 8; }
        if (b->rms1) { bytes += aq_t_numel(b->rms1->gain) * 4; }
        if (b->ln2) { bytes += aq_t_numel(b->ln2->gain) * 8; }
        if (b->rms2) { bytes += aq_t_numel(b->rms2->gain) * 4; }
        st->layers[i].weights_bytes = bytes;
        st->layers[i].grads_bytes = bytes;      // grads mirror weights
        st->layers[i].moments_bytes = bytes * 2; // adam m + v
    }
    st->mode = aq_stream_auto_mode(model, budget_bytes);
    model->stream_engine = st;   // so save/load paths can reload layers
    AQ_INFO("stream: mode=%s budget=%s layer-bytes(avg)=%s",
            aq_stream_mode_name(st->mode),
            budget_bytes ? aq_fmt_bytes(budget_bytes) : "unlimited",
            aq_fmt_bytes(aq_stream_layer_bytes(model, st->n_layers / 2)));
    return st;
}

void aq_stream_free(aq_stream *st) {
    if (!st) return;
    // make sure all layers are loaded back before the model is freed
    for (int i = 0; i < st->n_layers; i++)
        if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
    aq_spill_destroy(&st->spill);
    aq_free(st->layers);
    aq_free(st);
}

const char *aq_stream_mode_name(aq_stream_mode m) {
    switch (m) {
    case AQ_STREAM_RESIDENT: return "RESIDENT";
    case AQ_STREAM_STREAM:   return "STREAM";
    case AQ_STREAM_ACTCHAIN: return "ACTCHAIN";
    default: return "?";
    }
}

uint64_t aq_stream_layer_bytes(const aq_gpt *model, int layer) {
    // weights only (grads+moments scale the same)
    aq_block *b = model->blocks[layer];
    int64_t bytes = 0;
    bytes += aq_t_numel(b->wq->W) * 4;
    bytes += aq_t_numel(b->wk->W) * 4;
    bytes += aq_t_numel(b->wv->W) * 4;
    bytes += aq_t_numel(b->wo->W) * 4;
    bytes += aq_t_numel(b->fc->W) * 4;
    if (b->fc2) bytes += aq_t_numel(b->fc2->W) * 4;
    bytes += aq_t_numel(b->proj->W) * 4;
    if (b->ln1) bytes += aq_t_numel(b->ln1->gain) * 8;
    if (b->rms1) bytes += aq_t_numel(b->rms1->gain) * 4;
    if (b->ln2) bytes += aq_t_numel(b->ln2->gain) * 8;
    if (b->rms2) bytes += aq_t_numel(b->rms2->gain) * 4;
    return (uint64_t)bytes;
}

uint64_t aq_stream_total_bytes(const aq_gpt *model) {
    uint64_t total = 0;
    for (int i = 0; i < model->cfg.n_layer; i++)
        total += aq_stream_layer_bytes(model, i);
    // embeddings + final norm
    total += (uint64_t)aq_t_numel(model->tok->E) * 4 * 2; // weights+grads
    if (!model->cfg.tie_embeddings)
        total += (uint64_t)aq_t_numel(model->lm_head->W) * 4;
    return total;
}

aq_stream_mode aq_stream_auto_mode(const aq_gpt *model, uint64_t budget) {
    if (!budget) return AQ_STREAM_RESIDENT;
    // training needs ~4x weights (w+g+m+v): use that for the resident check
    uint64_t train_total = 0;
    for (int i = 0; i < model->cfg.n_layer; i++)
        train_total += aq_stream_layer_bytes(model, i) * 4;
    train_total += (uint64_t)aq_t_numel(model->tok->E) * 4 * 4;
    if (train_total <= budget) return AQ_STREAM_RESIDENT;
    // STREAM: one layer fully loaded (4x) + activations fits?
    uint64_t one_layer = aq_stream_layer_bytes(model, 0) * 4;
    // activations: B*T*C per layer boundary; estimate with small batch
    uint64_t act_estimate = (uint64_t)model->cfg.n_embd * model->cfg.block_size * 4 * 8;
    if (one_layer + act_estimate <= budget) return AQ_STREAM_STREAM;
    return AQ_STREAM_ACTCHAIN;
}

// ------------------------------------------------- layer load/deload
// Weight spill layout per layer: one file with all weight tensors
// concatenated in a fixed order (wq, wk, wv, wo, ln/rms gains+biases, fc,
// [fc2], proj). We keep a per-tensor offset table implicit by walking the
// same order on load.
typedef struct {
    aq_tensor **tensors;
    int n;
} layer_tensor_list;

static void layer_weight_list(aq_gpt *g, int layer, layer_tensor_list *out) {
    aq_block *b = g->blocks[layer];
    static aq_tensor *buf[16];
    int n = 0;
    buf[n++] = b->wq->W;
    buf[n++] = b->wk->W;
    buf[n++] = b->wv->W;
    buf[n++] = b->wo->W;
    if (b->ln1) { buf[n++] = b->ln1->gain; buf[n++] = b->ln1->bias; }
    if (b->rms1) buf[n++] = b->rms1->gain;
    if (b->ln2) { buf[n++] = b->ln2->gain; buf[n++] = b->ln2->bias; }
    if (b->rms2) buf[n++] = b->rms2->gain;
    buf[n++] = b->fc->W;
    if (b->fc2) buf[n++] = b->fc2->W;
    buf[n++] = b->proj->W;
    out->tensors = buf;
    out->n = n;
}

// Spill-file id scheme: layer weight files get ids 1000000+layer (kept for
// the whole run), activations 0..999999 (recycled each step), grads
// 2000000+layer*2 / moments 2000001+layer*2.
#define WID(layer)   (1000000 + (layer))
#define GID(layer)   (2000000 + (layer) * 2)
#define MID(layer)   (2000001 + (layer) * 2)

static int write_tensor_list(aq_spill *sp, int forced_id, layer_tensor_list *tl,
                             uint64_t *bytes_out) {
    // single file: [spill_hdr][offsets][data...]
    int64_t total = 0;
    for (int i = 0; i < tl->n; i++) total += aq_t_numel(tl->tensors[i]);
    char path[600];
    snprintf(path, sizeof path, "%s/%06d.spill", sp->dir, forced_id);
    FILE *f = fopen(path, "wb");
    if (!f) {
        AQ_ERROR("spill: cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    spill_hdr h = { SPILL_MAGIC, total, 0 };
    fwrite(&h, sizeof h, 1, f);
    // concat data (crc over data only, computed incrementally)
    uint64_t crc = 0;
    for (int i = 0; i < tl->n; i++) {
        aq_tensor *t = tl->tensors[i];
        int64_t n = aq_t_numel(t);
        crc = aq_crc64_update(crc, t->data + t->offset, (size_t)n * 4);
        fwrite(t->data + t->offset, 4, (size_t)n, f);
    }
    h.crc = crc;
    // rewrite header with crc
    fseek(f, 0, SEEK_SET);
    fwrite(&h, sizeof h, 1, f);
    fclose(f);
    if (bytes_out) *bytes_out = (uint64_t)total * 4;
    sp->bytes_written += (uint64_t)total * 4;
    return 0;
}

static int read_tensor_list(aq_spill *sp, int id, layer_tensor_list *tl) {
    char path[600];
    snprintf(path, sizeof path, "%s/%06d.spill", sp->dir, id);
    FILE *f = fopen(path, "rb");
    if (!f) {
        AQ_ERROR("spill: cannot read %s: %s", path, strerror(errno));
        return -1;
    }
    spill_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != SPILL_MAGIC) {
        fclose(f);
        AQ_ERROR("spill: bad header in %s", path);
        return -1;
    }
    uint64_t crc = 0;
    for (int i = 0; i < tl->n; i++) {
        aq_tensor *t = tl->tensors[i];
        int64_t n = aq_t_numel(t);
        if (fread(t->data + t->offset, 4, (size_t)n, f) != (size_t)n) {
            fclose(f);
            AQ_ERROR("spill: short read in %s", path);
            return -1;
        }
        crc = aq_crc64_update(crc, t->data + t->offset, (size_t)n * 4);
    }
    fclose(f);
    if (crc != h.crc) AQ_WARN("spill: CRC mismatch in %s (continuing)", path);
    sp->bytes_read += (uint64_t)h.elems * 4;
    return 0;
}

int aq_stream_layer_deload(aq_stream *st, int layer) {
    if (layer < 0 || layer >= st->n_layers) return -1;
    struct layer_state *ls = &st->layers[layer];
    if (!ls->weights_loaded) return 0;
    layer_tensor_list tl;
    layer_weight_list(st->model, layer, &tl);
    // save weights (id stable across the run; overwritten on each deload)
    uint64_t moved = 0;
    if (write_tensor_list(&st->spill, WID(layer), &tl, &moved) != 0) return -1;
    // free the RAM: replace tensor storage with a shared dummy page? We
    // cannot free aq_tensor storage without breaking the module tree, so we
    // swap the data pointers to NULL and mark deloaded; all compute paths
    // must load before use (enforced by aq_stream_forward/backward).
    for (int i = 0; i < tl.n; i++) {
        aq_tensor *t = tl.tensors[i];
        if (t->data) {
            aq_free(t->data);
            t->data = NULL;
            t->nbytes = 0;
            t->owns_storage = 0;
        }
    }
    ls->weights_loaded = 0;
    st->deloads++;
    st->bytes_moved_deload += moved;
    aq_memstats ms = aq_memstats_get();
    if (ms.bytes_live > st->peak_live_bytes) st->peak_live_bytes = ms.bytes_live;
    return 0;
}

int aq_stream_layer_load(aq_stream *st, int layer) {
    if (layer < 0 || layer >= st->n_layers) return -1;
    struct layer_state *ls = &st->layers[layer];
    if (ls->weights_loaded) return 0;
    layer_tensor_list tl;
    layer_weight_list(st->model, layer, &tl);
    // reallocate storage and read back
    for (int i = 0; i < tl.n; i++) {
        aq_tensor *t = tl.tensors[i];
        if (!t->data) {
            t->nbytes = (size_t)aq_t_numel(t) * 4;
            t->data = (float *)aq_alloc_dirty(t->nbytes, 1);
            t->owns_storage = 1;
        }
    }
    if (read_tensor_list(&st->spill, WID(layer), &tl) != 0) return -1;
    ls->weights_loaded = 1;
    st->loads++;
    uint64_t moved = 0;
    for (int i = 0; i < tl.n; i++) moved += (uint64_t)aq_t_numel(tl.tensors[i]) * 4;
    st->bytes_moved_load += moved;
    return 0;
}

int aq_stream_grads_spill(aq_stream *st, int layer) {
    if (layer < 0 || layer >= st->n_layers) return -1;
    layer_tensor_list tl;
    layer_weight_list(st->model, layer, &tl);
    // grads live in tensor->grad
    char path[600];
    snprintf(path, sizeof path, "%s/%06d.spill", st->spill.dir, GID(layer));
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int64_t total = 0;
    for (int i = 0; i < tl.n; i++) {
        aq_tensor *t = tl.tensors[i];
        if (t->grad) {
            int64_t n = aq_t_numel(t);
            fwrite(t->grad, 4, (size_t)n, f);
            total += n;
        } else {
            // write zeros so the layout matches
            int64_t n = aq_t_numel(t);
            float *z = (float *)aq_alloc((size_t)n, 4);
            fwrite(z, 4, (size_t)n, f);
            aq_free(z);
            total += n;
        }
    }
    fclose(f);
    st->spill.bytes_written += (uint64_t)total * 4;
    // free grads
    for (int i = 0; i < tl.n; i++) {
        aq_tensor *t = tl.tensors[i];
        if (t->grad) { aq_free(t->grad); t->grad = NULL; }
    }
    st->layers[layer].grads_loaded = 0;
    return 0;
}

int aq_stream_grads_load(aq_stream *st, int layer) {
    if (layer < 0 || layer >= st->n_layers) return -1;
    layer_tensor_list tl;
    layer_weight_list(st->model, layer, &tl);
    char path[600];
    snprintf(path, sizeof path, "%s/%06d.spill", st->spill.dir, GID(layer));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    for (int i = 0; i < tl.n; i++) {
        aq_tensor *t = tl.tensors[i];
        int64_t n = aq_t_numel(t);
        if (!t->grad) t->grad = aq_alloc((size_t)n, 4);
        if (fread(t->grad, 4, (size_t)n, f) != (size_t)n) {
            fclose(f);
            return -1;
        }
    }
    fclose(f);
    st->layers[layer].grads_loaded = 1;
    return 0;
}

// ------------------------------------------------------- streamed forward
// Forward with activation spilling. Each layer's INPUT activation is
// spilled before the layer runs; the tape retains q/k/v/att for backward.
// Weights are deloaded after each layer's forward so the rest of the
// forward (and other layers' compute) runs with only one layer resident.
// The backward walk reloads weights before visiting each layer's nodes.
// Tag hook + layer-seq table: declared before aq_stream_forward uses them.
static int g_attn_seq_of_layer[512];

static void stream_layer_tag_cb(void *user, int seq) {
    aq_stream *st = (aq_stream *)user;
    int layer = st->tag_layer;
    if (layer >= 0 && layer < 512) g_attn_seq_of_layer[layer] = seq;
    st->tag_layer = layer + 1;
}

aq_tensor *aq_stream_forward(aq_stream *st, const int *tokens, int B, int T) {
    aq_gpt *g = st->model;
    if (st->mode == AQ_STREAM_RESIDENT) return NULL;   // use aq_gpt_forward
    // reset layer seq tags and register the tag hook so the backward walk
    // can map node seq -> layer
    for (int i = 0; i < g->cfg.n_layer && i < 512; i++) g_attn_seq_of_layer[i] = -1;
    g->layer_tag_user = st;
    g->layer_tag_cb = stream_layer_tag_cb;
    st->tag_layer = 0;
    aq_tensor *x = aq_embed_forward_(g->tok, tokens, B * T);
    for (int i = 0; i < g->cfg.n_layer; i++) {
        if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
        // spill the layer INPUT (before the layer modifies it in place)
        int64_t n = aq_t_numel(x);
        int id = aq_spill_write(&st->spill, x->data + x->offset, n);
        st->layers[i].act_spill_id = id;
        st->layers[i].act_spilled = 1;
        // run the layer (functional form: new activation tensor each block;
        // the tape keeps them alive for backward)
        aq_tensor *xn = aq_block_forward_new(g, g->blocks[i], x, B, T);
        aq_t_free(x);
        x = xn;
        // deload weights: backward will reload before visiting this layer.
        // Grads/moments stay in RAM (they are per-layer-parallel and the
        // optimizer needs them; ACTCHAIN mode spills those separately).
        aq_stream_layer_deload(st, i);
        aq_stream_check_budget(st);
    }
    return x;
}

// ------------------------------------------------------ streamed backward
// The tape nodes reference weight tensors whose data was deloaded during
// forward. During the backward walk (reverse seq order), reload each layer
// right before its first node executes, and deload the previous layer when
// we cross into an earlier layer's range (ACTCHAIN mode).
//
// Layer ranges: block_forward records, in order: [n1] [q] [k] [v] [ATTN]
// [wo] [resid] [n2] [fc] [act] [proj] [resid]. The ATTN node of layer i is
// tagged during aq_stream_forward (g_attn_seq_of_layer, declared above);
// nodes with seq in [attn_seq[i] - 4, attn_seq[i+1] - 4) belong to layer i
// (the four nodes before ATTN are the norm + q/k/v projections of the layer).

void aq_stream_note_attn_node(aq_stream *st, int layer, int seq) {
    (void)st;
    if (layer >= 0 && layer < 512) g_attn_seq_of_layer[layer] = seq;
}

static int layer_of_seq(int seq, int n_layers) {
    for (int i = 0; i < n_layers; i++) {
        int lo = g_attn_seq_of_layer[i];
        if (lo < 0) continue;
        // layer i starts 4 nodes before its ATTN node
        if (seq >= lo - 4) {
            int hi = (i + 1 < n_layers) ? (g_attn_seq_of_layer[i + 1] - 4) : INT_MAX;
            if (seq < hi) return i;
        }
    }
    return -1;   // pre-layer nodes (embeddings) or untagged
}

// Tag hook: the model calls this with the tape seq of each layer's
// attention node. The layer index is tracked by the stream engine itself
// (incremented per block_forward call via st->tag_layer).
// (implementation above, before aq_stream_forward)

typedef struct {
    aq_stream *st;
    int cur_layer;
} bw_walk_ctx;

static void bw_pre_node(void *user, int seq) {
    bw_walk_ctx *c = (bw_walk_ctx *)user;
    aq_stream *st = c->st;
    int layer = layer_of_seq(seq, st->model->cfg.n_layer);
    if (layer == c->cur_layer) return;
    if (layer < 0) return;   // head/norm-f nodes: always resident
    if (st->mode == AQ_STREAM_ACTCHAIN && c->cur_layer >= 0 &&
        st->layers[c->cur_layer].weights_loaded)
        aq_stream_layer_deload(st, c->cur_layer);
    if (!st->layers[layer].weights_loaded)
        aq_stream_layer_load(st, layer);
    c->cur_layer = layer;
}

void aq_backward_with_stream(aq_tensor *loss, aq_stream *st) {
    if (st->mode == AQ_STREAM_RESIDENT) {
        aq_backward(loss);
        return;
    }
    bw_walk_ctx ctx = { st, -1 };
    aq_backward_cb(loss, bw_pre_node, &ctx);
    if (st->mode == AQ_STREAM_ACTCHAIN && ctx.cur_layer >= 0 &&
        st->layers[ctx.cur_layer].weights_loaded)
        aq_stream_layer_deload(st, ctx.cur_layer);
}

void aq_stream_backward(aq_stream *st, aq_tensor *loss, int B, int T) {
    (void)B; (void)T;
    aq_backward_with_stream(loss, st);
}

// ------------------------------------------------------ streamed optimizer
// Spill-file ids for optimizer moments: [mid(layer) + 0/1] for m/v.
// Persistent (like weights): written after each step, read before the next.
static int mid_m(int layer) { return 3000000 + layer * 2; }
static int mid_v(int layer) { return 3000001 + layer * 2; }

// Moment tensor list per layer: the m (and v) buffers of each param of
// block `layer`, in the same order the optimizer collected params
// (aq_opt_new walks the module tree depth-first, so a block's params are a
// contiguous range of o->params — we locate the range by tensor pointer).
static void layer_param_range(aq_stream *st, aq_optimizer *o, int layer,
                              int *from, int *to) {
    aq_gpt *g = st->model;
    // collect the layer's weight tensor pointers
    layer_tensor_list tl;
    layer_weight_list(g, layer, &tl);
    int lo = o->n_params, hi = 0;
    for (int p = 0; p < o->n_params; p++) {
        for (int i = 0; i < tl.n; i++) {
            if (o->params[p]->tensor == tl.tensors[i]) {
                if (p < lo) lo = p;
                if (p + 1 > hi) hi = p + 1;
                break;
            }
        }
    }
    if (lo >= hi) { lo = 0; hi = 0; }
    *from = lo;
    *to = hi;
}

static int moments_spill(aq_stream *st, aq_optimizer *o, int layer) {
    int from, to;
    layer_param_range(st, o, layer, &from, &to);
    if (from >= to) return 0;
    if (o->kind == AQ_OPT_SGD) return 0;   // no moments
    // one file per (m|v) with all params of the layer concatenated
    for (int which = 0; which < 2; which++) {
        char path[600];
        int id = which ? mid_v(layer) : mid_m(layer);
        snprintf(path, sizeof path, "%s/%06d.spill", st->spill.dir, id);
        FILE *f = fopen(path, "wb");
        if (!f) return -1;
        for (int p = from; p < to; p++) {
            int64_t n = aq_t_numel(o->params[p]->tensor);
            float *buf = which ? o->state[p].v : o->state[p].m;
            if (buf) fwrite(buf, 4, (size_t)n, f);
        }
        fclose(f);
    }
    // free the RAM
    for (int p = from; p < to; p++) {
        aq_free(o->state[p].m);
        aq_free(o->state[p].v);
        o->state[p].m = NULL;
        o->state[p].v = NULL;
    }
    st->layers[layer].moments_loaded = 0;
    st->spill.bytes_written += st->layers[layer].moments_bytes;
    return 0;
}

static int moments_load(aq_stream *st, aq_optimizer *o, int layer) {
    int from, to;
    layer_param_range(st, o, layer, &from, &to);
    if (from >= to) return 0;
    if (o->kind == AQ_OPT_SGD) return 0;
    for (int which = 0; which < 2; which++) {
        char path[600];
        int id = which ? mid_v(layer) : mid_m(layer);
        snprintf(path, sizeof path, "%s/%06d.spill", st->spill.dir, id);
        FILE *f = fopen(path, "rb");
        if (!f) {
            // first pass: moments start at zero
            for (int p = from; p < to; p++) {
                int64_t n = aq_t_numel(o->params[p]->tensor);
                float **slot = which ? &o->state[p].v : &o->state[p].m;
                if (!*slot) *slot = (float *)aq_alloc((size_t)n, 4);
            }
            continue;
        }
        for (int p = from; p < to; p++) {
            int64_t n = aq_t_numel(o->params[p]->tensor);
            float **slot = which ? &o->state[p].v : &o->state[p].m;
            if (!*slot) *slot = (float *)aq_alloc((size_t)n, 4);
            if (fread(*slot, 4, (size_t)n, f) != (size_t)n) {
                fclose(f);
                return -1;
            }
        }
        fclose(f);
    }
    st->layers[layer].moments_loaded = 1;
    st->spill.bytes_read += st->layers[layer].moments_bytes;
    return 0;
}

double aq_stream_optimize(aq_stream *st, aq_optimizer *o) {
    if (st->mode == AQ_STREAM_RESIDENT) return aq_opt_step(o);
    // Layer-at-a-time optimizer pass: for each layer, load weights + grads
    // + moments, update just that layer's param range, spill moments +
    // updated weights back, free the RAM. Peak memory stays at ~one layer's
    // training state (the whole point of ACTCHAIN/STREAM).
    aq_opt_begin_pass(o);
    double worst_gnorm = 0;
    int total_from = -1, total_to = -1;
    for (int i = 0; i < st->n_layers; i++) {
        if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
        if (!st->layers[i].grads_loaded) aq_stream_grads_load(st, i);
        if (st->mode == AQ_STREAM_ACTCHAIN)
            moments_load(st, o, i);
        int from, to;
        layer_param_range(st, o, i, &from, &to);
        if (from < to) {
            if (total_from < 0) total_from = from;
            total_to = to;
            double gn = aq_opt_step_subset(o, from, to);
            if (gn > worst_gnorm) worst_gnorm = gn;
        }
        // spill back + deload (weights changed by the update)
        if (st->mode == AQ_STREAM_ACTCHAIN) {
            moments_spill(st, o, i);
            aq_stream_layer_deload(st, i);
        }
    }
    // non-layer params (embeddings, final norm) stay resident and are
    // updated in one tail pass
    if (total_from >= 0)
        aq_opt_step_subset(o, 0, total_from);
    {
        int from, to;
        layer_param_range(st, o, st->n_layers - 1, &from, &to);
        if (to > 0 && to < o->n_params)
            aq_opt_step_subset(o, to, o->n_params);
    }
    // ACTCHAIN: release layer grad RAM too — the next backward reloads and
    // fully rewrites the spill files, so freeing is safe and keeps peak
    // memory at one layer's worth of training state.
    if (st->mode == AQ_STREAM_ACTCHAIN) {
        for (int i = 0; i < st->n_layers; i++)
            if (st->layers[i].grads_loaded) aq_stream_grads_spill(st, i);
    }
    return worst_gnorm;
}

void aq_stream_end_step(aq_stream *st) {
    // recycle only the activation spill files (ids < 1000000); weight and
    // grad spill files (>= 1000000) live across steps
    for (int i = 0; i < st->n_layers; i++) {
        st->layers[i].act_spilled = 0;
        st->layers[i].act_spill_id = -1;
        st->layers[i].dact_spill_id = -1;
    }
    // remove activation files only
    for (int id = 0; id < 1000000; id++) {
        char path[600];
        snprintf(path, sizeof path, "%s/%06d.spill", st->spill.dir, id);
        if (aq_file_exists(path)) {
            unlink(path);
        } else break;   // ids are dense: stop at the first gap
    }
    // reset the allocation counter for activation ids
    st->spill.n_files = st->spill.n_files < 1000000 ? 0 : st->spill.n_files;
}

void aq_stream_stats(const aq_stream *st, char *buf, size_t len) {
    snprintf(buf, len,
             "mode=%s loads=%llu deloads=%llu moved-load=%s moved-deload=%s spill-w=%s spill-r=%s peak=%s",
             aq_stream_mode_name(st->mode),
             (unsigned long long)st->loads,
             (unsigned long long)st->deloads,
             aq_fmt_bytes(st->bytes_moved_load),
             aq_fmt_bytes(st->bytes_moved_deload),
             aq_fmt_bytes(st->spill.bytes_written),
             aq_fmt_bytes(st->spill.bytes_read),
             aq_fmt_bytes(st->peak_live_bytes));
}

int aq_stream_layer_load_pub(aq_stream *st, int layer) {
    return aq_stream_layer_load(st, layer);
}

int aq_stream_load_all(aq_stream *st) {
    int loaded = 0;
    for (int i = 0; i < st->n_layers; i++)
        if (!st->layers[i].weights_loaded) {
            if (aq_stream_layer_load(st, i) != 0) return -1;
            loaded++;
        }
    return loaded;
}

uint64_t aq_stream_check_budget(aq_stream *st) {
    aq_memstats ms = aq_memstats_get();
    if (ms.bytes_live > st->peak_live_bytes) st->peak_live_bytes = ms.bytes_live;
    if (st->budget_bytes && ms.bytes_live > st->budget_bytes) {
        st->warnings++;
        if ((st->warnings & 15) == 1)
            AQ_WARN("stream: live %s exceeds budget %s (warning %d)",
                    aq_fmt_bytes(ms.bytes_live), aq_fmt_bytes(st->budget_bytes),
                    st->warnings);
    }
    return ms.bytes_live;
}
