// test_stream.c — layer-streaming engine end-to-end.
// 1. STREAM mode trains correctly (loss drops, matching RESIDENT quality)
// 2. layer load/deload actually happens (counters > 0)
// 3. gradients in STREAM mode match RESIDENT mode exactly
#include "../src/aq_core.h"
#include "../src/aq_tensor.h"
#include "../src/aq_autograd.h"
#include "../src/aq_model.h"
#include "../src/aq_stream.h"
#include <stdio.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("  FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
} while (0)

// run one training step either resident or streamed; returns loss
static double train_step(aq_gpt *g, aq_optimizer *opt, aq_stream *st,
                         const int *tokens, const int *targets, int B, int T) {
    aq_tape *tape = aq_tape_create(512);
    aq_tape_set_current(tape);
    aq_module_zero_grads(&g->base);
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, (int64_t[]){B * T, g->cfg.vocab});
    aq_tensor *loss = NULL;
    if (st) {
        // streamed forward: layer-by-layer with deload/reload
        aq_tensor *x = aq_stream_forward(st, tokens, B, T);
        CHECK(x != NULL, "streamed forward returned hidden state");
        if (!x) { aq_tape_destroy(tape); return -1; }
        // head: final norm + lm head (always resident)
        aq_tensor *xf = aq_t_create_dirty(x->dev, x->rank, x->shape);
        if (g->lnf) aq_ln_forward(g->lnf, x, xf);
        else        aq_rmsn_forward(g->rmsf, x, xf);
        aq_g_matmul(logits, xf, g->cfg.tie_embeddings ? g->tok->E : g->lm_head->W, 1);
        loss = aq_g_cross_entropy(logits, targets, -100, NULL, 1.f);
        aq_t_free(xf);
        aq_t_free(x);
        aq_stream_backward(st, loss, B, T);
    } else {
        aq_gpt_forward(g, tokens, B, T, logits, targets, &loss, 1);
        aq_backward(loss);
    }
    double lv = loss->data[0];
    if (st) aq_stream_optimize(st, opt);
    else    aq_opt_step(opt);
    aq_t_free(loss);
    aq_t_free(logits);
    aq_tape_destroy(tape);
    if (st) aq_stream_end_step(st);
    return lv;
}

int main(void) {
    aq_memstats_init();
    aq_log_level_set(AQ_LOG_WARN);

    // --- config: 4 layers so streaming is meaningful
    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = 4; cfg.n_head = 2; cfg.n_kv_head = 2;
    cfg.n_embd = 16; cfg.vocab = 32; cfg.block_size = 8;

    // toy task
    int B = 2, T = 8;
    int tokens[16], targets[16];
    aq_rng rng; aq_rng_seed(&rng, 77);
    for (int i = 0; i < B * T; i++) tokens[i] = (int)aq_rng_below(&rng, cfg.vocab);
    for (int i = 0; i < B * T; i++) targets[i] = tokens[(i + 1) % (B * T)];

    // ---- 1. gradient equality: STREAM vs RESIDENT on identical weights ----
    printf("test: STREAM gradients match RESIDENT gradients\n");
    aq_rng rng1; aq_rng_seed(&rng1, 42);
    aq_gpt *ga = aq_gpt_new(&cfg, &rng1, aq_device_cpu());
    // save/clone for the second model
    aq_gpt_save(ga, "/tmp/aq_stream_a.aqt", NULL);
    aqt_file fa;
    aqt_open(&fa, "/tmp/aq_stream_a.aqt");
    char errb[256];
    aq_gpt *gb = aq_gpt_load(&fa, aq_device_cpu(), errb, sizeof errb);
    CHECK(gb != NULL, "clone model loaded");

    // budget that forces STREAM: one layer's training state fits, full doesn't
    uint64_t total = aq_stream_total_bytes(ga);
    uint64_t layer_bytes = aq_stream_layer_bytes(ga, 0);
    printf("  model total weights %s, per-layer %s\n",
           aq_fmt_bytes(total), aq_fmt_bytes(layer_bytes));
    uint64_t budget = layer_bytes * 3 / 2 + 65536;   // ~1.5 layers
    aq_stream_mode want = aq_stream_auto_mode(ga, budget);
    printf("  budget %s -> auto mode %s\n", aq_fmt_bytes(budget), aq_stream_mode_name(want));
    CHECK(want == AQ_STREAM_STREAM, "auto mode picks STREAM at 1.5-layer budget");

    aq_optimizer *oa = aq_opt_new(AQ_OPT_ADAMW, 1e-3, &ga->base);
    aq_stream *sa = aq_stream_new(ga, budget, "/tmp/aq-spill-test");
    CHECK(sa->mode == AQ_STREAM_STREAM, "stream engine in STREAM mode");

    // resident reference on the clone
    aq_optimizer *ob = aq_opt_new(AQ_OPT_ADAMW, 1e-3, &gb->base);

    // one step each, compare grads BEFORE the optimizer muddies things:
    // (both start from identical weights)
    aq_tape *ta = aq_tape_create(512);
    aq_tape_set_current(ta);
    aq_tensor *lg = aq_t_create(g_aq_cpu_dev, 2, (int64_t[]){B*T, cfg.vocab});
    aq_tensor *la = NULL;
    aq_tensor *x = aq_stream_forward(sa, tokens, B, T);
    CHECK(x != NULL, "stream forward");
    aq_tensor *xf = aq_t_create_dirty(x->dev, x->rank, x->shape);
    if (ga->lnf) aq_ln_forward(ga->lnf, x, xf);
    else         aq_rmsn_forward(ga->rmsf, x, xf);
    aq_g_matmul(lg, xf, ga->tok->E, 1);
    la = aq_g_cross_entropy(lg, targets, -100, NULL, 1.f);
    aq_stream_backward(sa, la, B, T);
    double loss_stream = la->data[0];

    aq_tape *tb = aq_tape_create(512);
    // run resident on gb with its own tape: switch current tape
    aq_tape_set_current(tb);
    aq_module_zero_grads(&gb->base);
    aq_tensor *lb = NULL;
    aq_gpt_forward(gb, tokens, B, T, lg, targets, &lb, 1);
    aq_backward(lb);
    double loss_res = lb->data[0];

    printf("  loss stream=%.6f resident=%.6f\n", loss_stream, loss_res);
    CHECK(fabs(loss_stream - loss_res) < 1e-5, "forward parity stream vs resident");

    // compare grads on a few params
    const char *names[] = {"tok_embed.weight", "blk0.q.weight", "blk3.proj.weight", "blk2.fc.weight"};
    for (int i = 0; i < 4; i++) {
        aq_param *p1 = aq_module_param(&ga->base, names[i]);
        aq_param *p2 = aq_module_param(&gb->base, names[i]);
        CHECK(p1 && p2, names[i]);
        if (!p1 || !p2) continue;
        int64_t n = AQ_MIN(aq_t_numel(p1->tensor), aq_t_numel(p2->tensor));
        double worst = 0;
        for (int64_t j = 0; j < n; j++) {
            double d = fabs(((float*)p1->tensor->grad)[j] - ((float*)p2->tensor->grad)[j]);
            if (d > worst) worst = d;
        }
        printf("  %-18s grad max diff %.3e\n", names[i], worst);
        CHECK(worst < 1e-4, "stream grad == resident grad");
    }
    char sbuf[256];
    aq_stream_stats(sa, sbuf, sizeof sbuf);
    printf("  stats: %s\n", sbuf);
    CHECK(sa->loads > 0 && sa->deloads > 0, "load/deload events happened");

    aq_t_free(la); aq_t_free(lb); aq_t_free(lg); aq_t_free(xf); aq_t_free(x);
    aq_tape_destroy(ta); aq_tape_destroy(tb);

    // ---- 2. STREAM training converges ----
    printf("test: STREAM training converges\n");
    aq_gpt *g2 = NULL;
    aqt_file f2;
    aq_gpt_save(ga, "/tmp/aq_stream_b.aqt", NULL);
    aqt_open(&f2, "/tmp/aq_stream_b.aqt");
    g2 = aq_gpt_load(&f2, aq_device_cpu(), errb, sizeof errb);
    CHECK(g2 != NULL, "fresh model for training");
    aq_optimizer *o2 = aq_opt_new(AQ_OPT_ADAMW, 3e-3, &g2->base);
    aq_stream *s2 = aq_stream_new(g2, budget, "/tmp/aq-spill-test2");
    double first = -1, last = -1;
    for (int step = 0; step < 100; step++) {
        double lv = train_step(g2, o2, s2, tokens, targets, B, T);
        if (step == 0) first = lv;
        if (step == 99) last = lv;
    }
    printf("  loss: %.4f -> %.4f over 100 steps (STREAM mode)\n", first, last);
    CHECK(last < first * 0.6, "streamed training loss drops 40%+");
    aq_stream_stats(s2, sbuf, sizeof sbuf);
    printf("  stats: %s\n", sbuf);
    CHECK(s2->loads >= 100, "layers reloaded every step (loads counted)");

    // cleanup
    aq_opt_free(oa); aq_opt_free(ob); aq_opt_free(o2);
    aq_stream_free(sa); aq_stream_free(s2);
    aq_gpt_free(ga); aq_gpt_free(gb); aq_gpt_free(g2);
    aqt_close(&fa); aqt_close(&f2);
    unlink("/tmp/aq_stream_a.aqt");
    unlink("/tmp/aq_stream_b.aqt");

    // ---- 3. ACTCHAIN: moment/grad spill path trains correctly ----
    printf("test: ACTCHAIN (moment streaming) converges\n");
    {
        // fresh model (ga was freed by the cleanup above)
        aq_rng rng3; aq_rng_seed(&rng3, 4242);
        aq_gpt *g3 = aq_gpt_new(&cfg, &rng3, aq_device_cpu());
        CHECK(g3 != NULL, "fresh model for ACTCHAIN");
        if (g3) {
            // force ACTCHAIN with an ultra-low budget
            aq_optimizer *o3 = aq_opt_new(AQ_OPT_ADAMW, 3e-3, &g3->base);
            aq_stream *s3 = aq_stream_new(g3, 1, "/tmp/aq-spill-actchain");
            if (s3->mode != AQ_STREAM_ACTCHAIN)
                printf("  note: mode is %s (not ACTCHAIN)\n",
                       aq_stream_mode_name(s3->mode));
            CHECK(s3->mode == AQ_STREAM_ACTCHAIN, "tiny budget picks ACTCHAIN");
            double first = -1, last = -1;
            for (int step = 0; step < 60; step++) {
                double lv = train_step(g3, o3, s3, tokens, targets, B, T);
                if (step == 0) first = lv;
                if (step == 59) last = lv;
            }
            printf("  loss: %.4f -> %.4f over 60 steps (ACTCHAIN)\n", first, last);
            CHECK(last < first * 0.7, "ACTCHAIN training loss drops 30%+");
            char sb3[256];
            aq_stream_stats(s3, sb3, sizeof sb3);
            printf("  stats: %s\n", sb3);
            // spill traffic must be nonzero (moments + grads + weights)
            CHECK(s3->spill.bytes_written > 0, "spill traffic nonzero");
            // save/load must work straight out of a streamed state (the
            // v0.2 UAF fix): layers reload inside aq_gpt_save
            CHECK(aq_gpt_save(g3, "/tmp/aq_stream_c.aqt", NULL) == 0,
                  "save from streamed state");
            aqt_file f3;
            CHECK(aqt_open(&f3, "/tmp/aq_stream_c.aqt") == 0, "reopen saved");
            if (f3.map.addr) {
                aq_gpt *g4 = aq_gpt_load(&f3, aq_device_cpu(), errb, sizeof errb);
                CHECK(g4 != NULL, "load after streamed save");
                if (g4) {
                    aq_param *p1 = aq_module_param(&g3->base, "blk1.q.weight");
                    aq_param *p2 = aq_module_param(&g4->base, "blk1.q.weight");
                    int bad = 0;
                    if (p1 && p2) {
                        int64_t n = AQ_MIN(aq_t_numel(p1->tensor), aq_t_numel(p2->tensor));
                        for (int64_t i = 0; i < n; i++)
                            if (p1->tensor->data[i] != p2->tensor->data[i]) bad++;
                    } else bad = 1;
                    CHECK(bad == 0, "weights round-trip from streamed state");
                    aq_gpt_free(g4);
                }
                aqt_close(&f3);
            }
            unlink("/tmp/aq_stream_c.aqt");
            aq_opt_free(o3);
            aq_stream_free(s3);
            aq_gpt_free(g3);
        }
    }

    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("ALL STREAM TESTS PASSED\n");
    return 0;
}
