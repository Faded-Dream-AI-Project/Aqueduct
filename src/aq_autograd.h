// aq_autograd.h — reverse-mode autodiff tape for Aqueduct.
// Design: static tape + arena. The forward ops record backward closures.
// backward() runs them in reverse. Layer streaming frees the tape per layer
// via aq_tape_mark() / aq_tape_release_upto(), which is what lets Aqueduct
// train models whose full activation set does not fit in RAM.
#ifndef AQ_AUTOGRAD_H
#define AQ_AUTOGRAD_H

#include "aq_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aq_tape aq_tape;

// A node on the tape: one recorded operation.
typedef struct aq_node aq_node;
typedef void (*aq_backward_fn)(aq_node *node);

struct aq_node {
    aq_backward_fn backward;    // adds gradients into parents' .grad
    aq_tensor    **inputs;      // tensors whose .grad will receive gradient
    int            n_inputs;
    aq_tensor     *output;      // the tensor produced by this op
    void          *state;      // op-specific saved data (freed with node)
    aq_tape       *tape;
    int            seq;         // order of recording
};

// Create/destroy a tape. One tape per forward/backward pass.
aq_tape *aq_tape_create(int capacity_hint);
void     aq_tape_destroy(aq_tape *tape);

// Number of recorded ops and bytes held by saved states.
int      aq_tape_len(const aq_tape *t);
size_t   aq_tape_saved_bytes(const aq_tape *t);

// Begin recording into this tape (sets it as current). Nesting is not
// supported: switch tapes only between passes.
void     aq_tape_set_current(aq_tape *t);
aq_tape *aq_tape_get_current(void);

// Record a node. Returns the node, with backward/inputs/output to be filled
// by the op wrapper right after. The node owns `inputs` array (copied).
aq_node *aq_tape_record(aq_backward_fn fn, int n_inputs, aq_tensor **inputs,
                        aq_tensor *output, void *state, size_t state_bytes);

// Retain a tensor for the tape's lifetime (saved activations). The tensor's
// storage is freed when the tape is destroyed. Op wrappers call this on the
// tensors their backward functions need to read.
void aq_tape_own(aq_tensor *t);

// Run backward from `root` (a scalar loss or any tensor; non-scalar roots
// are seeded with ones). Gradients accumulate into tensor->grad.
// Only nodes with seq <= root->seq contribute (topological order).
void aq_backward(aq_tensor *root);

// Stream-aware backward: same as aq_backward, but `pre_node` runs before
// each node executes (in reverse order). The layer-streaming engine uses it
// to reload weights before a layer's nodes run. Returns the root node seq
// (or -1 if the root is not on the tape).
int aq_backward_cb(aq_tensor *root, void (*pre_node)(void *user, int seq), void *user);

// Number of nodes on the current tape.
int aq_tape_current_len(void);

// Free tensor->grad for every tensor recorded on the current tape and drop
// saved states, but keep the tape itself (cheap reuse). Called between
// accumulation steps.
void aq_tape_clear_grads(aq_tape *t);

// Drop references. Tensors produced by autograd ops hold refs to inputs
// only via the tape; when the tape dies, output tensors must stay alive
// through their own refcount.
void aq_tape_release(aq_tape *t);

// ---------------------------------------------------------- grad utilities
// Ensure t->grad exists (zeroed). Returns float* host pointer.
float *aq_grad_ensure(aq_tensor *t);
// t->grad += value (elementwise)
void aq_grad_acc(aq_tensor *t, const float *values, int64_t n);

// ------------------------------------------------------------ tensor views
// Convenience accessors for state saved by ops.
typedef struct {
    aq_tensor *a, *b;   // inputs
    int transpose_b;
} aq_state_matmul;

typedef struct {
    aq_tensor *x;       // input to norm
    aq_tensor *gain;
    aq_tensor *bias;
    float eps;
    int rms;            // 1 = rmsnorm (no mean subtraction, no bias)
} aq_state_norm;

typedef struct {
    int n;              // number of elements
} aq_state_ew;

typedef struct {
    aq_tensor *x;
    int rows, V;        // logits shape
    int *targets;       // copied
    double *weights;    // copied, may be NULL
    int ignore_index;
    float loss_scale;   // extra multiplier (grad accum / RL advantage)
} aq_state_ce;

typedef struct {
    aq_tensor *gate, *up;   // for silu(gate)*up fused backward
} aq_state_silu_mul;

// ---------------------------------------------------------------- ops
// Trainable ops with gradients. All inputs must have requires_grad set if
// you want their .grad populated; outputs always get requires_grad = 1.

void aq_g_matmul(aq_tensor *out, aq_tensor *a, aq_tensor *b, int transpose_b);
void aq_g_add(aq_tensor *dst, aq_tensor *a, aq_tensor *b);        // dst = a+b (returns in dst)
aq_tensor *aq_g_add_(aq_tensor *a, aq_tensor *b);                 // allocates out
void aq_g_layernorm(aq_tensor *out, aq_tensor *x, aq_tensor *g, aq_tensor *b, float eps);
void aq_g_rmsnorm(aq_tensor *out, aq_tensor *x, aq_tensor *g, float eps);
void aq_g_gelu(aq_tensor *out, aq_tensor *x);                     // out-of-place
void aq_g_silu_mul(aq_tensor *out, aq_tensor *gate, aq_tensor *up);
// Cross-entropy: computes softmax CE with grad into logits directly. The
// returned tensor is the scalar loss (rank-1, shape {1}).
aq_tensor *aq_g_cross_entropy(aq_tensor *logits, const int *targets,
                              int ignore_index, const double *pos_weights,
                              float loss_scale);

// Linear-probe loss: L = scale * sum(w * x) — records a tape node so
// backward propagates into x (and w). Used by tests and by the RL
// advantage-weighted objectives.
aq_tensor *aq_g_probe_loss(aq_tensor *x, aq_tensor *w, float scale);

// Backward pass for cross-entropy is fused into forward (writes logits grad
// directly); aq_backward on the loss node then propagates upstream. See
// aq_autograd.c for how the loss is represented (it's a tape node with no
// inputs — grads flow into logits via saved state).

// ---------------------------------------------------------------- utils
// Set/clear requires_grad on a tensor and (re)allocate its grad buffer.
void aq_set_requires_grad(aq_tensor *t, int on);
// Zeros all grads of tensors registered on the tape.
void aq_zero_grads_current(void);

#ifdef __cplusplus
}
#endif
#endif // AQ_AUTOGRAD_H

// Backward that skips cross-entropy nodes (used by the RL weighted-CE path
// where the caller pre-seeds logits->grad manually).
void aq_backward_skip_ce(aq_tensor *logits);
