// aq_model.h — modules and models built on the tensor+autograd core.
// The Module abstraction is deliberately C-struct-based: each module owns
// named parameters; aq_module walks the tree for save/load/optimizer setup
// and, crucially, for LAYER STREAMING (aq_stream.h marks modules as
// loadable/deloadable groups).
#ifndef AQ_MODEL_H
#define AQ_MODEL_H

#include "aq_tensor.h"
#include "aq_autograd.h"
#include "aq_format.h"
#include "aq_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// ------------------------------------------------------------- module base
typedef struct aq_module aq_module;
typedef struct aq_param aq_param;

// A named parameter: weight tensor (+ optional grad slice for LoRA-frozen)
struct aq_param {
    char       name[48];
    aq_tensor *tensor;
    int        trainable;
    // LoRA state (optional; see aq_sft.h — set via aq_lora_attach)
    void      *lora;          // aq_lora_pair* — low-rank adapters
    int        lora_frozen_base; // 1 = base weight gets no updates
};

typedef enum {
    AQ_MOD_MODULE,     // container
    AQ_MOD_LINEAR,
    AQ_MOD_EMBED,
    AQ_MOD_LN,
    AQ_MOD_RMSN,
    AQ_MOD_BLOCK,     // transformer block (container with stream tag)
} aq_module_kind;

struct aq_module {
    aq_module_kind kind;
    char name[48];
    aq_param  *params;     // flat list
    int n_params, cap_params;
    aq_module **children;  // nested modules
    int n_children, cap_children;
    aq_module *parent;

    // --- layer streaming hooks (see aq_stream.h) ---
    // 0 = always resident (embeddings, final norm, lm_head)
    // 1 = streamable (transformer blocks)
    int streamable;
    // Runtime state: 0 = deloaded (weights freed / on disk), 1 = resident
    int resident;
    // Opaque handle used by the streaming engine (spill file offset etc.)
    void *stream_handle;
};

// Create/destroy
aq_module *aq_module_new(aq_module_kind kind, const char *name);
void       aq_module_free(aq_module *m);

// Add a parameter (takes ownership of nothing; tensor refcount++ by caller)
void aq_module_add_param(aq_module *m, const char *name, aq_tensor *t, int trainable);
// Add a child module
void aq_module_add_child(aq_module *m, aq_module *child);

// Look up by dotted path "blocks.3.attn.q" — NULL if missing.
aq_param  *aq_module_param(aq_module *m, const char *path);
aq_module *aq_module_child(aq_module *m, const char *path);

// Iterate all params depth-first (for optimizers, save, zero-grad).
int aq_module_walk_params(aq_module *m, int (*fn)(aq_param *p, void *user), void *user);
// Count total params / bytes
int64_t aq_module_nparams(aq_module *m);
int64_t aq_module_param_bytes(aq_module *m);
// Zero all grads of trainable params
void aq_module_zero_grads(aq_module *m);
// Set trainable flag on all params (used by LoRA freezing)
void aq_module_set_trainable(aq_module *m, int on);
// Print a tree summary (debug)
void aq_module_dump(aq_module *m, FILE *out);

// ---------------------------------------------------------------- linear
// y = x @ W^T + b, W: (out,in), x: (...,in), y: (...,out)
typedef struct {
    aq_module base;
    aq_tensor *W, *b;
    int in, out;
    int has_bias;
} aq_linear;

aq_linear *aq_linear_new(const char *name, int in, int out, int has_bias, aq_rng *rng);
// out must be (n, out_dims) contiguous; x (n,in)
void aq_linear_forward(aq_linear *l, aq_tensor *x, aq_tensor *out);
aq_tensor *aq_linear_forward_(aq_linear *l, aq_tensor *x); // allocates out

// ---------------------------------------------------------------- embed
typedef struct {
    aq_module base;
    aq_tensor *E;       // (vocab, dim)
    int vocab, dim;
} aq_embed;

aq_embed  *aq_embed_new(const char *name, int vocab, int dim, aq_rng *rng);
// out (n, dim) = E[ids]
void aq_embed_forward(aq_embed *e, const int *ids, int n, aq_tensor *out);
aq_tensor *aq_embed_forward_(aq_embed *e, const int *ids, int n);
// Backward: dE += gout^T ids (scatter-add)
void aq_embed_backward(aq_embed *e, const int *ids, int n, aq_tensor *gout);

// ---------------------------------------------------------------- norms
typedef struct {
    aq_module base;
    aq_tensor *gain, *bias;
    int dim;
    float eps;
} aq_ln;   // layernorm

typedef struct {
    aq_module base;
    aq_tensor *gain;
    int dim;
    float eps;
} aq_rmsn;

aq_ln   *aq_ln_new(const char *name, int dim, float eps, aq_rng *rng);
aq_rmsn *aq_rmsn_new(const char *name, int dim, float eps, aq_rng *rng);
void aq_ln_forward(aq_ln *ln, aq_tensor *x, aq_tensor *out);
void aq_rmsn_forward(aq_rmsn *rn, aq_tensor *x, aq_tensor *out);

// ---------------------------------------------------------------- GPT model
// Pre-norm transformer decoder, RoPE, optional GQA, SwiGLU or GELU MLP.
typedef struct {
    int n_layer, n_head, n_kv_head, n_embd, vocab, block_size;
    int ffn_mult_num, ffn_mult_den; // hidden = n_embd * num/den (e.g. 8/3)
    int use_swiglu;                 // 1 = SwiGLU, 0 = GELU MLP
    int use_rmsnorm;                // 1 = RMSNorm (llama-style), 0 = LayerNorm
    int tie_embeddings;             // 1 = share embed/lm_head
    float rope_theta;
    float eps;
    char name[32];
} aq_gpt_config;

typedef struct {
    aq_module base;
    // attention
    aq_linear *wq, *wk, *wv, *wo;
    // norm
    aq_ln   *ln1;         // used when use_rmsnorm=0
    aq_rmsn *rms1;        // used when use_rmsnorm=1
    aq_ln   *ln2;
    aq_rmsn *rms2;
    // mlp
    aq_linear *fc, *fc2, *proj;   // fc2 only for swiglu (gate)
    int use_swiglu;
} aq_block;

typedef struct {
    aq_module base;
    aq_gpt_config cfg;
    aq_embed *tok, *pos;   // pos only when not using RoPE... we always use
    aq_ln   *lnf;
    aq_rmsn *rmsf;
    aq_block **blocks;
    aq_linear *lm_head;    // NULL when tie_embeddings
    // hook used by the layer-streaming engine: called with the tape seq of
    // each layer's attention node during forward (see aq_stream.c)
    void (*layer_tag_cb)(void *user, int seq);
    void *layer_tag_user;
    // layer-streaming engine owning this model (NULL = resident). Set by
    // aq_stream_new; used by aq_gpt_save to reload deloaded layers first.
    struct aq_stream *stream_engine;
    // scratch buffers reused across steps (sized to batch*seq*dim)
    // managed by aq_gpt_ensure_scratch
    void *scratch;
} aq_gpt;

void aq_gpt_config_default(aq_gpt_config *cfg);        // tiny test config
aq_gpt *aq_gpt_new(const aq_gpt_config *cfg, aq_rng *rng, aq_device *dev);
void    aq_gpt_free(aq_gpt *g);

// Forward: tokens (B,T) -> logits (B*T, V) into caller-provided buffer.
// Writes per-position logits. train=1 records autograd tape.
// targets: optional (B*T) int ids for loss; loss_out receives scalar loss.
void aq_gpt_forward(aq_gpt *g, const int *tokens, int B, int T,
                    aq_tensor *logits_out, const int *targets,
                    aq_tensor **loss_out, int train);

// Run one transformer block in-place on x (records tape nodes when a tape
// is current). Used by the plain forward and by the layer-streaming engine.
void aq_block_forward_pub(aq_gpt *g, aq_block *b, aq_tensor *x, int B, int T);
// Functional variant: returns a NEW tensor (the block output); the caller
// owns it. Required for streaming (tape must keep per-block activations).
aq_tensor *aq_block_forward_new(aq_gpt *g, aq_block *b, aq_tensor *x, int B, int T);
// Register the layer-attention-seq callback used by the streaming backward.
void aq_gpt_set_layer_tag(aq_gpt *g, void (*cb)(void *, int), void *user);

// Backward: run aq_backward on the loss (or seed logits grad manually).
void aq_gpt_backward(aq_gpt *g, aq_tensor *loss);

// Total parameter count (including non-trainable)
int64_t aq_gpt_nparams(const aq_gpt *g);

// --------------------------------------------------------------- save/load
// Save model (+ optionally optimizer state) to a .aqt file. meta_extra_json
// is merged into metadata (e.g. tokenizer fields added by the caller).
int  aq_gpt_save(aq_gpt *g, const char *path, const char *meta_extra_json);
// Load architecture from an open .aqt file, weights mmap'd zero-copy when
// possible (q8_0/f16 are dequantized on load in v0.1; f32 stays zero-copy).
aq_gpt *aq_gpt_load(aqt_file *f, aq_device *dev, char *errbuf, size_t errlen);

// ---------------------------------------------------------------- optimizer
typedef enum { AQ_OPT_SGD, AQ_OPT_ADAM, AQ_OPT_ADAMW } aq_opt_kind;
typedef struct aq_optimizer aq_optimizer;

struct aq_optimizer {
    aq_opt_kind kind;
    double lr, beta1, beta2, eps, weight_decay;
    double clip_norm;          // global-norm clip; <=0 disables
    int64_t step;
    // per-parameter optimizer state
    struct opt_state {
        float *m, *v;
        int64_t n;
    } *state;
    int n_state;
    // param references (borrowed)
    aq_param **params;
    int n_params, cap_params;
    // schedule
    int    sched;             // 0 none, 1 cosine with warmup
    int64_t warmup_steps, total_steps;
};

aq_optimizer *aq_opt_new(aq_opt_kind kind, double lr, aq_module *root);
void  aq_opt_free(aq_optimizer *o);
// One update step over all trainable params. Returns grad global norm.
double aq_opt_step(aq_optimizer *o);

// Update step over params[from, to) only (used by the layer-streaming
// engine to step one layer at a time and spill its moments between
// layers). The LR schedule advances once per full pass — call
// aq_opt_begin_pass() before the first subset step of a pass.
void   aq_opt_begin_pass(aq_optimizer *o);
double aq_opt_step_subset(aq_optimizer *o, int from, int to);
void  aq_opt_set_sched(aq_optimizer *o, int sched, int64_t warmup, int64_t total);
double aq_opt_lr_now(const aq_optimizer *o);
// Apply/undo a checkpoint of optimizer state? v0.1: restart optimizer on load.

#ifdef __cplusplus
}
#endif
#endif // AQ_MODEL_H

// Save with the tokenizer embedded (self-contained .aqt).
int aq_gpt_save_with_tok(aq_gpt *g, const char *path, aq_tokenizer *tok);
