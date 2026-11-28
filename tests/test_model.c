// test_model.c — GPT model end-to-end: forward sanity, gradient flow
// through a full block (numeric check), .aqt save/load round-trip, and
// optimizer convergence on a toy task.
#include "../src/aq_core.h"
#include "../src/aq_tensor.h"
#include "../src/aq_autograd.h"
#include "../src/aq_model.h"
#include "../src/aq_format.h"
#include <stdio.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("  FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
} while (0)

// numeric grad of loss w.r.t. one weight, using a fresh no-tape forward
static double numeric_block_grad(aq_gpt *g, const int *tokens, int B, int T,
                                 aq_param *p, int64_t flat_idx, double eps) {
    float *w = p->tensor->data + p->tensor->offset + flat_idx;
    double old = *w;
    // We need a no-tape loss evaluation: temporarily unset the tape.
    aq_tape *saved = aq_tape_get_current();
    aq_tape_set_current(NULL);
    int64_t lshape[2] = { (int64_t)B * T, g->cfg.vocab };
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, lshape);
    int targets[64];
    for (int i = 0; i < B * T; i++) targets[i] = tokens[(i + 1) % (B * T)];
    *w = (float)(old + eps);
    aq_gpt_forward(g, tokens, B, T, logits, targets, NULL, 0);
    double lp = aq_op_cross_entropy(logits, targets, -100, NULL, NULL);
    *w = (float)(old - eps);
    aq_gpt_forward(g, tokens, B, T, logits, targets, NULL, 0);
    double lm = aq_op_cross_entropy(logits, targets, -100, NULL, NULL);
    *w = (float)old;
    aq_t_free(logits);
    aq_tape_set_current(saved);
    return (lp - lm) / (2 * eps);
}

static void test_gpt_block_grads(void) {
    printf("test: full GPT block gradient flow (numeric check)\n");
    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_kv_head = 2;
    cfg.n_embd = 16;
    cfg.vocab = 32;
    cfg.block_size = 8;
    cfg.use_swiglu = 1;      // exercise SwiGLU
    cfg.use_rmsnorm = 1;     // exercise RMSNorm
    aq_rng rng; aq_rng_seed(&rng, 99);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, aq_device_cpu());
    CHECK(g != NULL, "model created");

    int B = 2, T = 8;
    int tokens[16];
    for (int i = 0; i < B * T; i++) tokens[i] = (int)aq_rng_below(&rng, cfg.vocab);
    int targets[16];
    for (int i = 0; i < B * T; i++) targets[i] = tokens[(i + 1) % (B * T)];

    aq_tape *tape = aq_tape_create(256);
    aq_tape_set_current(tape);
    int64_t lshape[2] = { B * T, cfg.vocab };
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, lshape);
    aq_tensor *loss = NULL;
    aq_gpt_forward(g, tokens, B, T, logits, targets, &loss, 1);
    CHECK(loss != NULL, "loss computed");
    printf("  initial loss: %.4f (expect ~ln(%d)=%.3f)\n",
           loss->data[0], cfg.vocab, log(cfg.vocab));
    CHECK(loss->data[0] > 2.0 && loss->data[0] < 6.0, "initial loss near ln(V)");

    aq_backward(loss);
    printf("  tape nodes: %d\n", aq_tape_len(tape));

    // check a sample of gradients: wq weight, fc weight, embed row, norm gain
    const char *names[] = { "blk0.q.weight", "blk0.fc.weight", "blk1.proj.weight",
                            "blk1.o.weight", "tok_embed.weight" };
    double eps = 1e-2;   // block output scale is larger; coarser eps is stable
    for (int ni = 0; ni < 5; ni++) {
        aq_param *p = aq_module_param(&g->base, names[ni]);
        CHECK(p != NULL, names[ni]);
        if (!p) continue;
        int64_t numel = aq_t_numel(p->tensor);
        double worst = 0;
        int checks = 0;
        for (int t = 0; t < 6 && checks < 6; t++) {
            int64_t idx = (int64_t)((t * 7919 + 13) % numel);
            if (!p->tensor->grad) break;
            double analytic = ((float *)p->tensor->grad)[idx];
            double numeric = numeric_block_grad(g, tokens, B, T, p, idx, eps);
            double err = fabs(numeric - analytic) / (fabs(numeric) + 0.05);
            if (err > worst) worst = err;
            checks++;
        }
        printf("  %-18s worst hybrid err: %.2e (%d checks)\n", names[ni], worst, checks);
        CHECK(worst < 0.05, "block gradient matches numeric (<5%)");
    }

    aq_t_free(loss);
    aq_tape_destroy(tape);
    aq_gpt_free(g);
}

static void test_aqt_roundtrip(void) {
    printf("test: .aqt save/load round-trip\n");
    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = 2; cfg.n_head = 2; cfg.n_kv_head = 2;
    cfg.n_embd = 16; cfg.vocab = 32; cfg.block_size = 8;
    aq_rng rng; aq_rng_seed(&rng, 5);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, aq_device_cpu());

    const char *path = "/tmp/aqueduct-test-roundtrip.aqt";
    CHECK(aq_gpt_save(g, path, NULL) == 0, "save .aqt");
    CHECK(aq_file_size(path) > 0, "file exists");

    aqt_file f;
    CHECK(aqt_open(&f, path) == 0, "open .aqt");
    char err[256];
    CHECK(aqt_verify(&f, err, sizeof err) == 0, "CRC verify");
    printf("  tensors: %d, metadata: %.60s...\n", aqt_tensor_count(&f), f.meta_json);

    char errbuf[256];
    aq_gpt *g2 = aq_gpt_load(&f, aq_device_cpu(), errbuf, sizeof errbuf);
    CHECK(g2 != NULL, errbuf[0] ? errbuf : "load .aqt");
    if (g2) {
        // compare a few weights
        aq_param *p1 = aq_module_param(&g->base, "blk1.q.weight");
        aq_param *p2 = aq_module_param(&g2->base, "blk1.q.weight");
        CHECK(p1 && p2, "params found");
        if (p1 && p2) {
            int64_t n = aq_t_numel(p1->tensor);
            int bad = 0;
            for (int64_t i = 0; i < n; i++)
                if (p1->tensor->data[i] != p2->tensor->data[i]) bad++;
            CHECK(bad == 0, "weights identical after round-trip");
        }
        // forward parity: same tokens -> same loss
        int B = 2, T = 8;
        int tokens[16], targets[16];
        aq_rng rng2; aq_rng_seed(&rng2, 42);
        for (int i = 0; i < B * T; i++) tokens[i] = (int)aq_rng_below(&rng2, cfg.vocab);
        for (int i = 0; i < B * T; i++) targets[i] = tokens[(i + 1) % (B * T)];
        int64_t lshape[2] = { B * T, cfg.vocab };
        aq_tape_set_current(NULL);
        aq_tensor *lg1 = aq_t_create(g_aq_cpu_dev, 2, lshape);
        aq_tensor *lg2 = aq_t_create(g_aq_cpu_dev, 2, lshape);
        aq_gpt_forward(g, tokens, B, T, lg1, targets, NULL, 0);
        aq_gpt_forward(g2, tokens, B, T, lg2, targets, NULL, 0);
        double l1 = aq_op_cross_entropy(lg1, targets, -100, NULL, NULL);
        double l2 = aq_op_cross_entropy(lg2, targets, -100, NULL, NULL);
        printf("  loss parity: %.6f vs %.6f\n", l1, l2);
        CHECK(fabs(l1 - l2) < 1e-5, "forward parity after round-trip");
        aq_t_free(lg1); aq_t_free(lg2);
        aq_gpt_free(g2);
    }
    aqt_close(&f);
    aq_gpt_free(g);
    unlink(path);
}

static void test_training_converges(void) {
    printf("test: training reduces loss on a toy task\n");
    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = 2; cfg.n_head = 2; cfg.n_kv_head = 2;
    cfg.n_embd = 32; cfg.vocab = 32; cfg.block_size = 8;
    cfg.use_swiglu = 0;
    cfg.use_rmsnorm = 0;
    aq_rng rng; aq_rng_seed(&rng, 1);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, aq_device_cpu());

    // toy task: learn the fixed sequence 1,2,3,...,16,1,2,3...
    int B = 4, T = 8;
    int tokens[32], targets[32];
    for (int i = 0; i < B * T; i++) tokens[i] = (i % 16) + 1;
    for (int i = 0; i < B * T; i++) targets[i] = tokens[i] == 16 ? 1 : tokens[i] + 1;

    aq_optimizer *opt = aq_opt_new(AQ_OPT_ADAMW, 3e-3, &g->base);
    int64_t lshape[2] = { B * T, cfg.vocab };
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, lshape);

    double first_loss = -1, last_loss = -1;
    int steps = 120;
    for (int step = 0; step < steps; step++) {
        aq_tape *tape = aq_tape_create(512);
        aq_tape_set_current(tape);
        aq_module_zero_grads(&g->base);
        aq_tensor *loss = NULL;
        aq_gpt_forward(g, tokens, B, T, logits, targets, &loss, 1);
        double lv = loss->data[0];
        if (step == 0) first_loss = lv;
        if (step == steps - 1) last_loss = lv;
        aq_backward(loss);
        double gn = aq_opt_step(opt);
        if (step % 40 == 0)
            printf("  step %3d: loss %.4f  gnorm %.3f\n", step, lv, gn);
        aq_t_free(loss);
        aq_tape_destroy(tape);
    }
    printf("  loss: %.4f -> %.4f over %d steps\n", first_loss, last_loss, steps);
    CHECK(last_loss < first_loss * 0.6, "loss drops by 40%+");

    aq_opt_free(opt);
    aq_t_free(logits);
    aq_gpt_free(g);
}

int main(void) {
    aq_memstats_init();
    aq_log_level_set(AQ_LOG_WARN);
    test_gpt_block_grads();
    test_aqt_roundtrip();
    test_training_converges();
    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("ALL MODEL TESTS PASSED\n");
    return 0;
}
