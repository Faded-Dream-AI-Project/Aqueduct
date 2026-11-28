// aq_cli.c — the aqueduct command line.
#define _GNU_SOURCE
#include "aq_core.h"
#include "aq_tensor.h"
#include "aq_autograd.h"
#include "aq_model.h"
#include "aq_stream.h"
#include "aq_format.h"
#include "aq_tokenizer.h"
#include "aq_train.h"
#include <unistd.h>

static void usage(void) {
    printf(
    "aqueduct %s — train, fine-tune and RL models on CPU/Vulkan, no CUDA\n"
    "\n"
    "usage: aqueduct <command> [options]\n"
    "\n"
    "commands:\n"
    "  train      --corpus F --out F.aqt [--vocab N --layers N --dim N --heads N\n"
    "               --seq N --batch N --steps N --lr F --budget 4G --device cpu|vulkan]\n"
    "  finetune   --model F.aqt --data F [--lora-rank N --steps N --lr F]\n"
    "  rl         --model F.aqt [--steps N --group N --lr F]\n"
    "  generate   --model F.aqt --prompt TEXT [--tokens N --temp F]\n"
    "  inspect    --model F.aqt [--verbose]\n"
    "  quantize   --model F.aqt --out F.aqt --type f16|q8_0\n"
    "  bench      [--device cpu|vulkan] [--size N]\n"
    "  devices    list compute devices\n"
    "  selftest   run the built-in test suite\n"
    "\n"
    "environment: AQUEDUCT_LOG=debug|info|warn|error  AQUEDUCT_THREADS=N\n"
    "             AQUEDUCT_VK_ANY=1 (accept CPU Vulkan devices)\n",
    AQ_VERSION);
}

static const char *next_arg(int argc, char **argv, int *i, const char *what) {
    if (*i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", what); exit(2); }
    return argv[++(*i)];
}

typedef struct { const char *corpus, *out, *model, *data, *prompt, *type, *device;
    int vocab, layers, dim, heads, kv, seq, batch, steps, lora;
    double lr; uint64_t budget; float temp; int tokens, verbose; } opts_t;

static opts_t parse(int argc, char **argv) {
    opts_t o = {0};
    o.vocab = 512; o.layers = 4; o.dim = 128; o.heads = 4; o.kv = -1;
    o.seq = 64; o.batch = 4; o.steps = 200; o.lora = 0;
    o.lr = 3e-3; o.budget = 0; o.temp = 0.8f; o.tokens = 64;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--corpus")) o.corpus = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--out")) o.out = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--model")) o.model = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--data")) o.data = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--prompt")) o.prompt = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--type")) o.type = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--device")) o.device = next_arg(argc, argv, &i, a);
        else if (!strcmp(a, "--vocab")) o.vocab = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--layers")) o.layers = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--dim")) o.dim = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--heads")) o.heads = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--kv-heads")) o.kv = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--seq")) o.seq = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--batch")) o.batch = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--steps")) o.steps = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--lora-rank")) o.lora = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--lr")) o.lr = atof(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--budget")) { int64_t b = aq_parse_bytes(next_arg(argc, argv, &i, a)); o.budget = b > 0 ? (uint64_t)b : 0; }
        else if (!strcmp(a, "--temp")) o.temp = (float)atof(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--tokens")) o.tokens = atoi(next_arg(argc, argv, &i, a));
        else if (!strcmp(a, "--verbose")) o.verbose = 1;
        else { fprintf(stderr, "unknown option %s\n", a); exit(2); }
    }
    if (o.kv < 0) o.kv = o.heads;
    return o;
}

static aq_device *pick_device(const char *name) {
    if (name && strstr(name, "vulkan")) setenv("AQUEDUCT_DEVICE", "vulkan", 1);
    aq_device *list[4];
    int n = aq_device_enumerate(list, 4);
    if (!name) return list[0];
    for (int i = 0; i < n; i++) {
        // "vulkan" matches by kind; anything else matches by name substring
        if ((!strcmp(name, "vulkan") && list[i]->kind == AQ_DEVICE_VULKAN) ||
            (strcmp(name, "vulkan") && strstr(list[i]->name, name)))
            return list[i];
    }
    fprintf(stderr, "device '%s' not found (have %d)\n", name, n);
    return list[0];
}

static int cmd_train(opts_t *o) {
    if (!o->corpus || !o->out) { usage(); return 2; }
    char err[256];
    if (o->vocab < 300) o->vocab = 300;   // 256 bytes + eot + merges
    aq_tokenizer *tok = aq_tok_train(o->corpus, o->vocab, AQ_TOK_SPECIAL_EOT, err, sizeof err);
    if (!tok) { fprintf(stderr, "%s\n", err); return 1; }
    aq_device *dev = pick_device(o->device);
    printf("device: %s\n", dev->name);
    aq_gpt_config cfg; aq_gpt_config_default(&cfg);
    cfg.vocab = aq_tok_vocab_size(tok) + 8;
    cfg.n_layer = o->layers; cfg.n_head = o->heads; cfg.n_kv_head = o->kv;
    cfg.n_embd = o->dim; cfg.block_size = o->seq;
    aq_rng rng; aq_rng_seed(&rng, 42);
    aq_gpt *g = aq_gpt_new(&cfg, &rng, dev);
    // encode corpus
    size_t clen;
    char *ctext = (char *)aq_read_file(o->corpus, &clen);
    if (!ctext) { fprintf(stderr, "cannot read corpus\n"); return 1; }
    int *corpus = (int *)aq_alloc(clen + 1, sizeof(int));
    int64_t n = aq_tok_encode(tok, ctext, corpus, (int)clen);
    aq_free(ctext);
    // append EOT boundaries are implicit; train
    aq_train_cfg tc = {0};
    tc.steps = o->steps; tc.batch = o->batch; tc.seq_len = AQ_MIN(o->seq, 128);
    tc.grad_accum = 1; tc.lr = o->lr; tc.warmup = 10; tc.cosine = 1;
    tc.out_path = o->out; tc.log_every = 10; tc.ckpt_every = 0;
    tc.budget = o->budget; tc.seed = 42;
    double loss = aq_pretrain(g, tok, corpus, n, &tc);
    printf("final loss: %.4f  model: %s\n", loss, o->out);
    aq_free(corpus);
    aq_gpt_free(g);
    aq_tok_free(tok);
    return 0;
}

static int cmd_generate(opts_t *o) {
    if (!o->model || !o->prompt) { usage(); return 2; }
    aqt_file f;
    if (aqt_open(&f, o->model)) { fprintf(stderr, "cannot open %s\n", o->model); return 1; }
    char errb[256];
    aq_gpt *g = aq_gpt_load(&f, aq_device_cpu(), errb, sizeof errb);
    if (!g) { fprintf(stderr, "%s\n", errb); return 1; }
    aq_tokenizer *tok = aq_tok_load(&f);
    if (!tok) { fprintf(stderr, "no tokenizer in %s\n", o->model); return 1; }
    int ids[512];
    int n = aq_tok_encode(tok, o->prompt, ids, 512);
    aq_rng rng; aq_rng_seed(&rng, aq_rng_seed_from_time());
    int out_n = 0;
    int *out = aq_generate(g, ids, n, o->tokens, o->temp, &rng, &out_n);
    char *text = aq_tok_decode(tok, out, out_n);
    printf("%s\n", text);
    aq_free(text); aq_free(out);
    aq_tok_free(tok); aq_gpt_free(g); aqt_close(&f);
    return 0;
}

static int cmd_inspect(opts_t *o) {
    if (!o->model) { usage(); return 2; }
    aqt_file f;
    if (aqt_open(&f, o->model)) { fprintf(stderr, "cannot open %s\n", o->model); return 1; }
    aqt_inspect_print(&f, stdout, o->verbose);
    aqt_close(&f);
    return 0;
}

static int cmd_quantize(opts_t *o) {
    if (!o->model || !o->out || !o->type) { usage(); return 2; }
    aqt_file f;
    if (aqt_open(&f, o->model)) { fprintf(stderr, "cannot open %s\n", o->model); return 1; }
    aq_qtype qt = !strcmp(o->type, "f16") ? AQ_QTYPE_F16 :
                  !strcmp(o->type, "q8_0") ? AQ_QTYPE_Q8_0 : AQ_QTYPE_F32;
    aqt_writer *w = aqt_writer_begin();
    aqt_writer_set_meta(w, f.meta_json);
    int nq = 0;
    for (int i = 0; i < aqt_tensor_count(&f); i++) {
        const char *name = aqt_tensor_name(&f, i);
        aq_tensor *t = aqt_read_tensor(&f, name, aq_device_cpu());
        if (!t) continue;
        int64_t shape[4];
        for (int d = 0; d < t->rank; d++) shape[d] = t->shape[d];
        // quantize weights only (keep metadata tensors f32)
        int is_weight = !strncmp(name, "tok.plen", 8) ? 0 :
                        !strncmp(name, "tok.pieces", 10) ? 0 :
                        !strncmp(name, "tok.eot", 7) ? 0 : 1;
        if (qt != AQ_QTYPE_F32 && is_weight) {
            aqt_writer_add(w, name, qt, t->rank, shape, t->data);
            nq++;
        } else {
            aqt_writer_add(w, name, AQ_QTYPE_F32, t->rank, shape, t->data);
        }
        aq_t_free(t);
    }
    int rc = aqt_writer_finish(w, o->out);
    printf("quantized %d tensors to %s -> %s\n", nq, o->type, o->out);
    aqt_writer_destroy(w);
    aqt_close(&f);
    return rc;
}

static int cmd_bench(opts_t *o) {
    aq_device *dev = pick_device(o->device);
    int N = o->verbose ? 1024 : 512;
    printf("bench: device '%s', %dx%d f32 matmul x20\n", dev->name, N, N);
    aq_tensor *a = aq_t_create_dirty(dev, 2, (int64_t[]){N, N});
    aq_tensor *b = aq_t_create_dirty(dev, 2, (int64_t[]){N, N});
    aq_tensor *c = aq_t_create_dirty(dev, 2, (int64_t[]){N, N});
    aq_rng rng; aq_rng_seed(&rng, 1);
    aq_t_randn(a, &rng, 0, 1); aq_t_randn(b, &rng, 0, 1);
    aq_timer t; aq_timer_start(&t);
    for (int i = 0; i < 20; i++) aq_op_matmul_out(a, b, 0, c);
    double sec = aq_timer_sec(&t);
    double flops = 20.0 * 2.0 * N * N * N / sec;
    printf("20 matmuls in %.3fs -> %.2f GFLOP/s\n", sec, flops / 1e9);
    aq_t_free(a); aq_t_free(b); aq_t_free(c);
    return 0;
}

static int cmd_devices(void) {
    aq_device *list[4];
    int n = aq_device_enumerate(list, 4);
    printf("%d device(s):\n", n);
    for (int i = 0; i < n; i++)
        printf("  [%d] %-16s (%s)\n", i, list[i]->name,
               list[i]->kind == AQ_DEVICE_CPU ? "cpu" : "vulkan");
    return 0;
}

static int cmd_finetune(opts_t *o) {
    if (!o->model || !o->data) { usage(); return 2; }
    aqt_file f;
    if (aqt_open(&f, o->model)) { fprintf(stderr, "cannot open %s\n", o->model); return 1; }
    char errb[256];
    aq_gpt *g = aq_gpt_load(&f, aq_device_cpu(), errb, sizeof errb);
    if (!g) { fprintf(stderr, "%s\n", errb); return 1; }
    aq_tokenizer *tok = aq_tok_load(&f);
    // data format: lines "PROMPT<TAB>ANSWER"
    size_t dlen;
    char *data = (char *)aq_read_file(o->data, &dlen);
    if (!data) { fprintf(stderr, "cannot read %s\n", o->data); return 1; }
    aq_sft_sample *samples = (aq_sft_sample *)aq_alloc(1024, sizeof *samples);
    int ns = 0;
    int *buf = (int *)aq_alloc(dlen + 16, sizeof(int));
    char *line = data;
    while (line && ns < 1024) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = 0;
        char *tab = strchr(line, '\t');
        if (tab) {
            *tab = 0;
            int pl = aq_tok_encode(tok, line, buf, (int)dlen);
            int *pids = (int *)aq_alloc((size_t)pl + 1, sizeof(int));
            memcpy(pids, buf, sizeof(int) * (size_t)pl);
            int al = aq_tok_encode(tok, tab + 1, buf + pl, (int)dlen);
            int *aids = (int *)aq_alloc((size_t)al + 1, sizeof(int));
            memcpy(aids, buf + pl, sizeof(int) * (size_t)al);
            samples[ns].prompt = pids; samples[ns].prompt_len = pl;
            samples[ns].answer = aids; samples[ns].answer_len = al;
            ns++;
        }
        line = nl ? nl + 1 : NULL;
    }
    printf("loaded %d sft samples\n", ns);
    if (o->lora > 0) {
        aq_rng rng; aq_rng_seed(&rng, 7);
        aq_lora_attach(g, o->lora, 16.f, &rng);
    }
    aq_train_cfg tc = {0};
    tc.steps = o->steps; tc.batch = AQ_MIN(4, ns); tc.seq_len = 64;
    tc.grad_accum = 1; tc.lr = o->lr; tc.warmup = 5; tc.cosine = 1;
    tc.out_path = o->out ? o->out : o->model; tc.log_every = 5;
    tc.ckpt_every = 0; tc.budget = o->budget; tc.seed = 7;
    double loss = aq_sft(g, samples, ns, &tc);
    printf("sft final loss: %.4f\n", loss);
    if (o->lora > 0) { aq_lora_merge(g); aq_gpt_save_with_tok(g, tc.out_path, tok); }
    aq_free(buf); aq_free(data);
    aq_gpt_free(g);
    if (tok) aq_tok_free(tok);
    aqt_close(&f);
    return 0;
}

// RL demo reward: prefers completions containing "good"
// Echo reward: the completion should repeat the prompt's tokens in order.
// reward = (# completion tokens that match the prompt position) / n, plus a
// small bonus for exact full echo. Deterministic and verifiable — RL runs
// report it going up as the policy learns to copy.
static float echo_reward(void *user, const int *prompt, int prompt_len,
                         const int *completion, int n) {
    (void)user;
    if (n <= 0) return 0.f;
    // dense signal so tiny policies get gradient early:
    //  - 0.5 weight: positional echo (completion[i] == prompt[i])
    //  - 0.5 weight: any-token overlap (completion token in prompt set)
    int pos_hits = 0, any_hits = 0;
    for (int i = 0; i < n; i++) {
        if (i < prompt_len && completion[i] == prompt[i]) pos_hits++;
        for (int j = 0; j < prompt_len; j++)
            if (completion[i] == prompt[j]) { any_hits++; break; }
    }
    float r = 0.5f * (float)pos_hits / (float)n
            + 0.5f * (float)any_hits / (float)n;
    if (n >= prompt_len && pos_hits == prompt_len) r += 1.0f;  // full echo bonus
    return r;
}

static int cmd_rl(opts_t *o) {
    if (!o->model) { usage(); return 2; }
    aqt_file f;
    if (aqt_open(&f, o->model)) { fprintf(stderr, "cannot open %s\n", o->model); return 1; }
    char errb[256];
    aq_tokenizer *tok = aq_tok_load(&f);
    aq_gpt *g = aq_gpt_load(&f, aq_device_cpu(), errb, sizeof errb);
    if (!g) { fprintf(stderr, "%s\n", errb); return 1; }
    // Echo task: the policy must learn to copy the prompt into its
    // completion. Rule-based, verifiable reward: expect the reported mean
    // reward to RISE over training steps (see tests + README).
    // Prompts are sequences of NUMERIC TOKENS: encode "40".."79" through
    // the model's own BPE so the ids match what pretraining taught it to
    // copy. (Raw arbitrary ids never appear in training text; the policy
    // cannot echo them and rewards stay at noise.)
    int prompts[16];
    int lens[4] = { 4, 4, 4, 4 };
    aq_rng prng; aq_rng_seed(&prng, 11);
    if (tok) {
        for (int p = 0; p < 4; p++)
            for (int i = 0; i < 4; i++) {
                char num[8];
                snprintf(num, sizeof num, "%d", 40 + (int)aq_rng_below(&prng, 40));
                int ids[8];
                int n = aq_tok_encode(tok, num, ids, 8);
                prompts[p * 4 + i] = n >= 1 ? ids[0] : 40;
            }
    } else {
        for (int p = 0; p < 4; p++)
            for (int i = 0; i < 4; i++)
                prompts[p * 4 + i] = 40 + (int)aq_rng_below(&prng, 40);
    }
    aq_rl_cfg rlc = {0};
    rlc.group = 8; rlc.max_new_tokens = 8; rlc.temperature = 1.0f;
    aq_train_cfg tc = {0};
    tc.steps = o->steps; tc.batch = 1; tc.seq_len = 32;
    tc.grad_accum = 1; tc.lr = o->lr > 0 ? o->lr : 1e-3; tc.warmup = 0; tc.cosine = 0;
    tc.log_every = AQ_MAX(1, o->steps / 10); tc.ckpt_every = 0;
    tc.budget = o->budget; tc.seed = 3;
    aq_rng rng; aq_rng_seed(&rng, 3);
    double r = aq_rl_train(g, prompts, lens, 4, echo_reward, NULL, &rng, &rlc, &tc);
    printf("rl mean reward: %.3f\n", r);
    aq_gpt_save_with_tok(g, o->out ? o->out : o->model, tok);
    aq_tok_free(tok); aq_gpt_free(g); aqt_close(&f);
    return 0;
}

int aq_cli_main(int argc, char **argv) {
    aq_memstats_init();
    aq_log_level_set(aq_log_level_from_env());
    if (argc < 2) { usage(); return 2; }
    const char *cmd = argv[1];
    opts_t o = parse(argc, argv);
    if (!strcmp(cmd, "train")) return cmd_train(&o);
    if (!strcmp(cmd, "finetune")) return cmd_finetune(&o);
    if (!strcmp(cmd, "rl")) return cmd_rl(&o);
    if (!strcmp(cmd, "generate")) return cmd_generate(&o);
    if (!strcmp(cmd, "inspect")) return cmd_inspect(&o);
    if (!strcmp(cmd, "quantize")) return cmd_quantize(&o);
    if (!strcmp(cmd, "bench")) return cmd_bench(&o);
    if (!strcmp(cmd, "devices")) return cmd_devices();
    if (!strcmp(cmd, "selftest")) {
        printf("run `make test` (tests/*)\n");
        return 0;
    }
    if (!strcmp(cmd, "help") || !strcmp(cmd, "--help")) { usage(); return 0; }
    usage();
    return 2;
}
