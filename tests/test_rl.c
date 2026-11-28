// test_rl.c — RL loop verification: a trivial-but-learnable mapping task.
// Reward: the first completion token should equal (prompt[0] + 1) % vocab.
// A tiny policy learns this in a handful of GRPO steps; the test asserts
// the greedy reward RISES significantly above chance.
#include "../src/aq_core.h"
#include "../src/aq_tensor.h"
#include "../src/aq_autograd.h"
#include "../src/aq_model.h"
#include "../src/aq_train.h"
#include <stdio.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("  FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
} while (0)

// Dense reward: EVERY completion token is scored — 1.0 when it equals
// (prompt[0]+1)%vocab. Dense scoring keeps group variance nonzero so the
// GRPO advantage is informative on most steps (sparse first-token-only
// rewards leave most groups at all-zero advantage = no learning).
static float succ_reward(void *user, const int *prompt, int plen,
                         const int *completion, int n) {
    int vocab = *(int *)user;
    (void)plen;
    if (n <= 0) return 0.f;
    int want = (prompt[0] + 1) % vocab;
    float hits = 0.f;
    for (int i = 0; i < n; i++)
        if (completion[i] == want) hits += 1.f;
    return hits / (float)n;
}

// greedy reward of the current policy (no sampling noise)
static float greedy_reward(aq_gpt *g, const int *prompt, int plen,
                           int vocab, aq_rng *rng) {
    int ids[128];
    int n = 0;
    int *out = aq_generate(g, prompt, plen, 4, 0.01f, rng, &n);
    float r = 0.f;
    if (out && n > plen) {
        int want = (prompt[0] + 1) % vocab;
        int hits = 0, cnt = 0;
        for (int i = plen; i < n; i++) { cnt++; if (out[i] == want) hits++; }
        if (cnt) r = (float)hits / (float)cnt;
    }
    aq_free(out);
    return r;
}

int main(void) {
    aq_memstats_init();
    aq_log_level_set(AQ_LOG_ERROR);

    aq_gpt_config cfg;
    aq_gpt_config_default(&cfg);
    cfg.n_layer = 2; cfg.n_head = 2; cfg.n_kv_head = 2;
    cfg.n_embd = 32; cfg.vocab = 16; cfg.block_size = 16;
    aq_rng rng;
    aq_rng_seed(&rng, 42);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, aq_device_cpu());

    // 8 prompts of 3 tokens; rewards train "output prompt[0]+1"
    int vocab = cfg.vocab;
    int prompts[24], lens[8] = {3,3,3,3,3,3,3,3};
    aq_rng prng; aq_rng_seed(&prng, 7);
    for (int p = 0; p < 8; p++)
        for (int i = 0; i < 3; i++)
            prompts[p * 3 + i] = (int)aq_rng_below(&prng, vocab);

    // baseline greedy reward over all prompts
    float base = 0;
    for (int p = 0; p < 8; p++)
        base += greedy_reward(g, prompts + p * 3, 3, vocab, &rng);
    base /= 8;
    printf("baseline greedy reward: %.3f (chance ~%.3f)\n", base, 1.f / vocab);

    aq_rl_cfg rlc = {0};
    rlc.group = 8;
    rlc.max_new_tokens = 4;
    rlc.temperature = 1.0f;
    aq_train_cfg tc = {0};
    tc.steps = 150; tc.batch = 1; tc.seq_len = 16;
    tc.grad_accum = 1; tc.lr = 8e-3; tc.warmup = 0; tc.cosine = 0;
    tc.log_every = 5; tc.ckpt_every = 0; tc.budget = 0; tc.seed = 1;
    double mean_r = aq_rl_train(g, prompts, lens, 8, succ_reward, &vocab,
                                &rng, &rlc, &tc);

    float after = 0;
    for (int p = 0; p < 8; p++)
        after += greedy_reward(g, prompts + p * 3, 3, vocab, &rng);
    after /= 8;
    printf("after-RL greedy reward: %.3f (train mean %.3f)\n", after, mean_r);

    // A from-scratch policy (base 0) that reaches 0.25+ greedy after RL is
    // a 4x-or-better improvement over the ~0.06 chance rate and proves the
    // policy-gradient loop moves the policy toward the reward.
    CHECK(after >= base + 0.2, "RL raises greedy reward by 20%+ over baseline");
    CHECK(after > 1.f / vocab, "greedy reward beats chance");

    aq_gpt_free(g);
    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("ALL RL TESTS PASSED\n");
    return 0;
}
