// aq_stream.h — Aqueduct layer-streaming engine.
//
// THE core idea: a training run holds (a) weights, (b) gradients, (c) Adam
// moments and (d) activations for every layer. On a 4 GB budget the full
// set never fits for "giant" models, so Aqueduct walks the model layer by
// layer and moves each category independently:
//
//   RESIDENT mode  everything fits -> normal backprop, fastest path.
//   STREAM mode    run in passes; for each layer L (in order):
//                    1. ensure L's weights + grads + moments are loaded
//                    2. forward L, spill the layer INPUT activation
//                    3. deload L's weights (free RAM), keep grads+moments
//                    4. after the full forward, walk layers in REVERSE:
//                       reload L, recompute nothing — read the spilled
//                       activation, run L's backward, spill dL/dinput,
//                       deload L.
//                 Peak RAM ~= 1 layer's weights + grads + moments + the
//                 spilled activation edges of all layers.
//   ACTIVATION-CHAIN mode (ultra-low budget): backward needs the layer
//                 input; if even the spill file is too big we recompute
//                 the prefix forward on the fly during backward (slow, O(2x)
//                 forward passes, minimal RAM).
//
// Gradients and moments live in spill files too when needed ("opt-offload"
// in other frameworks). The budget watcher is advisory: it logs and reacts
// at layer boundaries, never mid-kernel.
#ifndef AQ_STREAM_H
#define AQ_STREAM_H

#include "aq_core.h"
#include "aq_tensor.h"
#include "aq_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AQ_STREAM_RESIDENT = 0,   // everything in RAM
    AQ_STREAM_STREAM,         // layer-by-layer weights, spilled activations
    AQ_STREAM_ACTCHAIN,       // + recompute activations during backward
} aq_stream_mode;

typedef struct aq_stream aq_stream;

// Spill space: a directory with one file per spilled segment. Files are
// raw f32 dumps with a small header (magic, elems, crc).
typedef struct {
    char dir[256];
    uint64_t bytes_written, bytes_read;
    int n_files;
} aq_spill;

int  aq_spill_init(aq_spill *s, const char *dir);
void aq_spill_reset(aq_spill *s);           // delete files, zero counters
void aq_spill_destroy(aq_spill *s);

// Spill a buffer out (returns spill file id >= 0) / load it back.
int      aq_spill_write(aq_spill *s, const float *data, int64_t n);
int      aq_spill_read(aq_spill *s, int id, float *out, int64_t n);  // 0 ok
uint64_t aq_spill_file_size(aq_spill *s, int id);

// ------------------------------------------------------------ stream engine
struct aq_stream {
    aq_stream_mode mode;
    uint64_t budget_bytes;       // user budget (weights+grads+moments+act)
    uint64_t hard_bytes;         // hard ceiling (malloc failure territory)
    aq_gpt   *model;
    aq_spill  spill;

    // per-layer state (parallel to model->blocks)
    struct layer_state {
        int      weights_loaded;   // layer params in RAM
        int      grads_loaded;     // param grads in RAM
        int      moments_loaded;   // optimizer moments in RAM
        int      act_spilled;      // input activation spilled to disk
        int64_t  act_spill_id;     // spill file id
        int      dact_spill_id;    // grad-of-input spill file id (-1 none)
        int64_t  weights_bytes, grads_bytes, moments_bytes;
        // activation-chain mode: token range to recompute
    } *layers;
    int n_layers;

    // bookkeeping for logs
    uint64_t loads, deloads;         // layer weight load/deload events
    uint64_t bytes_moved_load, bytes_moved_deload;
    uint64_t peak_live_bytes;        // observed via aq_memstats
    int      warnings;
    int      tag_layer;              // forward-time layer counter for tags
};

// Create the engine for a model. mode can be overridden by the budget
// check in aq_stream_begin_step (auto). budget=0 -> unlimited (RESIDENT).
aq_stream *aq_stream_new(aq_gpt *model, uint64_t budget_bytes,
                         const char *spill_dir);
void       aq_stream_free(aq_stream *st);

// Pick the mode automatically from the model size vs budget:
//   total (weights+grads+moments) fits -> RESIDENT
//   weights of ~1 layer + activations fit -> STREAM
//   else -> ACTCHAIN
aq_stream_mode aq_stream_auto_mode(const aq_gpt *model, uint64_t budget);

// Human names for modes.
const char *aq_stream_mode_name(aq_stream_mode m);

// Estimate bytes needed per layer and total.
uint64_t aq_stream_layer_bytes(const aq_gpt *model, int layer);
uint64_t aq_stream_total_bytes(const aq_gpt *model);

// --- forward/backward wrappers that do the streaming ---
// These drive aq_gpt_forward/block_forward per layer, spilling activations.
// They replace the plain aq_gpt_forward when streaming is active.

// Phase 1: streamed forward. Returns the final hidden state tensor (which
// the caller feeds into the head + loss), or NULL on failure. Each layer's
// INPUT activation is spilled (except layer 0's, which is the embedding and
// cheap to recompute... we still spill it for simplicity).
aq_tensor *aq_stream_forward(aq_stream *st, const int *tokens, int B, int T);

// Phase 2: loss + head backward happens in the caller (norm_f + lm_head are
// always resident). After aq_backward on the loss, call:
void aq_stream_backward(aq_stream *st, aq_tensor *loss, int B, int T);

// Callback-based streamed backward (internal, exported for tests).
void aq_backward_with_stream(aq_tensor *loss, aq_stream *st);
// Tag hook called by the model during forward (layer attn seq). The stream
// engine registers it on the model.
void aq_stream_note_attn_node(aq_stream *st, int layer, int seq);

// Optimizer pass that streams moment files: for each layer, load grads +
// moments, step, write moments back, free. `o` must have been created on
// the model; the stream engine manipulates o->state[i] pointers via
// model param pointers.
double aq_stream_optimize(aq_stream *st, aq_optimizer *o);

// Housekeeping between steps: clear spilled activation ids.
void aq_stream_end_step(aq_stream *st);

// --- individual layer load/deload (the primitives) ---
// Deload: write weights to spill (if not already saved) and free RAM.
// The weights are saved ONCE per training run (they only change via the
// optimizer, which updates them in place when loaded).
// IMPORTANT: deload after optimizer step only, or mark dirty.
int aq_stream_layer_deload(aq_stream *st, int layer);
int aq_stream_layer_load(aq_stream *st, int layer);
// Grad/moment spilling for ultra-low budgets (used in ACTCHAIN).
int aq_stream_grads_spill(aq_stream *st, int layer);
int aq_stream_grads_load(aq_stream *st, int layer);

// Stats string for logs ("loads=12 deloads=12 moved=1.2GiB").
void aq_stream_stats(const aq_stream *st, char *buf, size_t len);

// Ensure every streamable layer's weights are resident (loads any that are
// deloaded). Called by aq_gpt_save so saving never requires the caller to
// know the streaming state.
int aq_stream_load_all(aq_stream *st);

// Budget watchdog: call at layer boundaries. Returns current live bytes.
uint64_t aq_stream_check_budget(aq_stream *st);

#ifdef __cplusplus
}
#endif
#endif // AQ_STREAM_H
