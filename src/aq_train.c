// aq_train.c — pretraining, SFT+LoRA, RL (REINFORCE/GRPO), generation.
#define _GNU_SOURCE
#include "aq_train.h"
#include <unistd.h>

// ------------------------------------------------------------- helpers
static double run_batch(aq_gpt *g, aq_stream *st, aq_optimizer *opt,
                        const int *tokens, const int *targets,
                        int B, int T, double *grad_norm) {
    aq_tape *tape = aq_tape_create(1024);
    aq_tape_set_current(tape);
    aq_module_zero_grads(&g->base);
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, (int64_t[]){B * T, g->cfg.vocab});
    aq_tensor *loss = NULL;
    double lv;
    if (st) {
        aq_tensor *x = aq_stream_forward(st, tokens, B, T);
        if (!x) { aq_tape_destroy(tape); aq_t_free(logits); return -1; }
        aq_tensor *xf = aq_t_create_dirty(x->dev, x->rank, x->shape);
        if (g->lnf) aq_ln_forward(g->lnf, x, xf);
        else        aq_rmsn_forward(g->rmsf, x, xf);
        aq_g_matmul(logits, xf, g->cfg.tie_embeddings ? g->tok->E : g->lm_head->W, 1);
        loss = aq_g_cross_entropy(logits, targets, -100, NULL, 1.f);
        aq_t_free(xf); aq_t_free(x);
        aq_stream_backward(st, loss, B, T);
    } else {
        aq_gpt_forward(g, tokens, B, T, logits, targets, &loss, 1);
        aq_backward(loss);
    }
    lv = loss->data[0];
    double gn = st ? aq_stream_optimize(st, opt) : aq_opt_step(opt);
    if (grad_norm) *grad_norm = gn;
    aq_t_free(loss); aq_t_free(logits);
    aq_tape_destroy(tape);
    if (st) aq_stream_end_step(st);
    return lv;
}

// forward-only loss (for eval / RL logprobs)
static double eval_loss(aq_gpt *g, const int *tokens, const int *targets,
                        int B, int T) {
    aq_tape *saved = aq_tape_get_current();
    aq_tape_set_current(NULL);
    aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, (int64_t[]){B * T, g->cfg.vocab});
    aq_gpt_forward(g, tokens, B, T, logits, targets, NULL, 0);
    double lv = aq_op_cross_entropy(logits, targets, -100, NULL, NULL);
    aq_t_free(logits);
    aq_tape_set_current(saved);
    return lv;
}

// ------------------------------------------------------------ pretrain
double aq_pretrain(aq_gpt *g, aq_tokenizer *tok, const int *corpus,
                   int64_t corpus_len, const aq_train_cfg *c) {
    aq_rng rng; aq_rng_seed(&rng, (uint64_t)c->seed);
    aq_optimizer *opt = aq_opt_new(AQ_OPT_ADAMW, c->lr, &g->base);
    if (c->cosine) aq_opt_set_sched(opt, 1, c->warmup, c->steps);
    aq_stream *st = NULL;
    if (c->budget) {
        st = aq_stream_new(g, c->budget, "/tmp/aqueduct-spill");
        if (st->mode == AQ_STREAM_RESIDENT) { aq_stream_free(st); st = NULL; }
    }
    int B = c->batch, T = c->seq_len;
    int64_t usable = corpus_len - T - 1;
    if (usable < B * T) {
        AQ_ERROR("corpus too small (%lld tokens) for batch %dx%d",
                 (long long)corpus_len, B, T);
        if (st) aq_stream_free(st);
        return -1;
    }
    int *tokens = (int *)aq_alloc((size_t)B * T, sizeof(int));
    int *targets = (int *)aq_alloc((size_t)B * T, sizeof(int));
    aq_timer tmr; aq_timer_start(&tmr);
    double lv = -1;
    for (int step = 0; step < c->steps; step++) {
        for (int ga = 0; ga < c->grad_accum; ga++) {
            for (int b = 0; b < B; b++) {
                int64_t off = (int64_t)aq_rng_below(&rng, (uint32_t)usable);
                for (int t = 0; t < T; t++) {
                    tokens[b * T + t] = corpus[off + t];
                    targets[b * T + t] = corpus[off + t + 1];
                }
            }
            double gn;
            lv = run_batch(g, st, opt, tokens, targets, B, T, &gn);
        }
        if (c->log_every && step % c->log_every == 0) {
            double ips = (step + 1) / aq_timer_sec(&tmr);
            aq_memstats ms = aq_memstats_get();
            AQ_INFO("step %d/%d loss %.4f lr %.2e (%.1f steps/s, mem peak %s)",
                    step, c->steps, lv, aq_opt_lr_now(opt), ips,
                    aq_fmt_bytes(ms.bytes_peak));
        }
        if (c->ckpt_every && c->out_path && step > 0 &&
            step % c->ckpt_every == 0) {
            // reload all layers before saving (streamed weights live on disk)
            if (st) for (int i = 0; i < g->cfg.n_layer; i++)
                if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
            char ck[512];
            snprintf(ck, sizeof ck, "%s.step%d", c->out_path, step);
            aq_gpt_save(g, ck, NULL);
        }
    }
    if (st) for (int i = 0; i < g->cfg.n_layer; i++)
        if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
    double final = eval_loss(g, tokens, targets, B, T);
    if (c->out_path) {
        // save with tokenizer metadata so the .aqt is self-contained
        aqt_writer *w = aqt_writer_begin();
        aq_sb sb; aq_sb_init(&sb);
        aq_sb_addf(&sb, "{\"arch\": \"gpt\", \"n_layer\": %d, \"n_head\": %d, "
                   "\"n_kv_head\": %d, \"n_embd\": %d, \"vocab\": %d, "
                   "\"block_size\": %d, \"use_swiglu\": %d, \"use_rmsnorm\": %d, "
                   "\"tie_embeddings\": %d, \"rope_theta\": %.1f, \"eps\": %g, "
                   "\"ffn_mult\": \"%d/%d\", \"aqueduct_version\": \"%s\", "
                   "\"tokenizer\": \"bpe\", \"tok_vocab\": %d",
                   g->cfg.n_layer, g->cfg.n_head, g->cfg.n_kv_head, g->cfg.n_embd,
                   g->cfg.vocab, g->cfg.block_size, g->cfg.use_swiglu,
                   g->cfg.use_rmsnorm, g->cfg.tie_embeddings, g->cfg.rope_theta,
                   g->cfg.eps, g->cfg.ffn_mult_num, g->cfg.ffn_mult_den,
                   AQ_VERSION, tok ? aq_tok_vocab_size(tok) : 0);
        aq_sb_add(&sb, "}", 1);
        // reuse aq_gpt_save but append tokenizer tensors: simplest is to
        // call aq_gpt_save with the meta, then reopen and add? The writer
        // builds from scratch; instead we replicate: call aq_gpt_save
        // (it writes meta) then append tok via a second pass is complex.
        // v0.1: save tokenizer into the same writer by extending aq_gpt_save
        // — done via tok param below.
        aq_sb_free(&sb);
        (void)w;
        aq_gpt_save_with_tok(g, c->out_path, tok);
    }
    AQ_INFO("pretrain done: final eval loss %.4f", final);
    aq_free(tokens); aq_free(targets);
    if (st) aq_stream_free(st);
    aq_opt_free(opt);
    return final;
}

// ------------------------------------------------------------------ SFT
double aq_sft(aq_gpt *g, const aq_sft_sample *samples, int n_samples,
              const aq_train_cfg *c) {
    aq_rng rng; aq_rng_seed(&rng, (uint64_t)c->seed);
    aq_optimizer *opt = aq_opt_new(AQ_OPT_ADAMW, c->lr, &g->base);
    if (c->cosine) aq_opt_set_sched(opt, 1, c->warmup, c->steps);
    aq_stream *st = NULL;
    if (c->budget) {
        st = aq_stream_new(g, c->budget, "/tmp/aqueduct-spill-sft");
        if (st->mode == AQ_STREAM_RESIDENT) { aq_stream_free(st); st = NULL; }
    }
    int B = c->batch, T = c->seq_len;
    int *tokens = (int *)aq_alloc((size_t)B * T, sizeof(int));
    int *targets = (int *)aq_alloc((size_t)B * T, sizeof(int));
    double lv = -1;
    for (int step = 0; step < c->steps; step++) {
        aq_tape *tape = aq_tape_create(1024);
        aq_tape_set_current(tape);
        aq_module_zero_grads(&g->base);
        double loss_sum = 0;
        int counted = 0;
        for (int ga = 0; ga < c->grad_accum; ga++) {
            for (int b = 0; b < B; b++) {
                const aq_sft_sample *s = &samples[aq_rng_below(&rng, (uint32_t)n_samples)];
                int plen = AQ_MIN(s->prompt_len, T - 1);
                int alen = AQ_MIN(s->answer_len, T - plen);
                for (int t = 0; t < T; t++) {
                    tokens[b * T + t] = t < plen ? s->prompt[t]
                                    : (t < plen + alen ? s->answer[t - plen] : 0);
                    targets[b * T + t] = t < plen ? -100     // mask prompt
                                    : (t < plen + alen - 1 ? s->answer[t - plen + 1] : -100);
                }
            }
            aq_tensor *logits = aq_t_create(g_aq_cpu_dev, 2, (int64_t[]){B * T, g->cfg.vocab});
            aq_tensor *loss = NULL;
            if (st) {
                aq_tensor *x = aq_stream_forward(st, tokens, B, T);
                aq_tensor *xf = aq_t_create_dirty(x->dev, x->rank, x->shape);
                if (g->lnf) aq_ln_forward(g->lnf, x, xf);
                else        aq_rmsn_forward(g->rmsf, x, xf);
                aq_g_matmul(logits, xf, g->cfg.tie_embeddings ? g->tok->E : g->lm_head->W, 1);
                loss = aq_g_cross_entropy(logits, targets, -100, NULL, 1.f);
                aq_t_free(xf); aq_t_free(x);
                aq_stream_backward(st, loss, B, T);
            } else {
                aq_gpt_forward(g, tokens, B, T, logits, targets, &loss, 1);
                aq_backward(loss);
            }
            loss_sum += loss->data[0];
            counted++;
            aq_t_free(loss); aq_t_free(logits);
        }
        if (st) aq_stream_optimize(st, opt); else aq_opt_step(opt);
        lv = loss_sum / AQ_MAX(1, counted);
        if (c->log_every && step % c->log_every == 0)
            AQ_INFO("sft step %d/%d loss %.4f", step, c->steps, lv);
        aq_tape_destroy(tape);
        if (st) aq_stream_end_step(st);
    }
    if (st) for (int i = 0; i < g->cfg.n_layer; i++)
        if (!st->layers[i].weights_loaded) aq_stream_layer_load(st, i);
    if (c->out_path) aq_gpt_save(g, c->out_path, NULL);
    aq_free(tokens); aq_free(targets);
    if (st) aq_stream_free(st);
    aq_opt_free(opt);
    return lv;
}

// ------------------------------------------------------------------ LoRA
typedef struct {
    aq_linear *host;
    aq_tensor *A;    // (rank, in)
    aq_tensor *B;    // (out, rank)
    int rank;
    float alpha;
} aq_lora_pair;

int aq_lora_attach(aq_gpt *g, int rank, float alpha, aq_rng *rng) {
    int n = 0;
    for (int i = 0; i < g->cfg.n_layer; i++) {
        aq_block *b = g->blocks[i];
        aq_linear *targets[] = { b->wq, b->wk, b->wv, b->wo, b->fc, b->proj, b->fc2 };
        for (unsigned t = 0; t < sizeof targets / sizeof targets[0]; t++) {
            aq_linear *l = targets[t];
            if (!l) continue;
            aq_lora_pair *p = (aq_lora_pair *)aq_alloc(1, sizeof *p);
            p->host = l; p->rank = rank; p->alpha = alpha;
            p->A = aq_t_create_dirty(g_aq_cpu_dev, 2, (int64_t[]){rank, l->in});
            aq_t_randn(p->A, rng, 0.f, 1.f / rank);
            p->B = aq_t_create_dirty(g_aq_cpu_dev, 2, (int64_t[]){l->out, rank});
            aq_t_zero(p->B);   // start as identity: zero effect
            aq_set_requires_grad(p->A, 1);
            aq_set_requires_grad(p->B, 1);
            l->base.stream_handle = p;   // reuse the stream handle slot
            // freeze the base weight
            aq_param *pw = aq_module_param(&l->base, "weight");
            if (pw) { pw->trainable = 0; aq_set_requires_grad(pw->tensor, 0); }
            n++;
        }
    }
    AQ_INFO("lora: %d adapters (rank %d, alpha %.1f)", n, rank, alpha);
    return n;
}

void aq_lora_merge(aq_gpt *g) {
    for (int i = 0; i < g->cfg.n_layer; i++) {
        aq_block *b = g->blocks[i];
        aq_linear *targets[] = { b->wq, b->wk, b->wv, b->wo, b->fc, b->proj, b->fc2 };
        for (unsigned t = 0; t < sizeof targets / sizeof targets[0]; t++) {
            aq_linear *l = targets[t];
            if (!l || !l->base.stream_handle) continue;
            aq_lora_pair *p = (aq_lora_pair *)l->base.stream_handle;
            float scale = p->alpha / p->rank;
            // W += scale * B @ A
            for (int o = 0; o < l->out; o++)
                for (int in = 0; in < l->in; in++) {
                    float d = 0;
                    for (int r = 0; r < p->rank; r++)
                        d += p->B->data[(size_t)o * p->rank + r] *
                             p->A->data[(size_t)r * l->in + in];
                    l->W->data[(size_t)o * l->in + in] += scale * d;
                }
            aq_t_free(p->A); aq_t_free(p->B);
            aq_free(p);
            l->base.stream_handle = NULL;
        }
    }
}

void aq_lora_detach(aq_gpt *g) {
    for (int i = 0; i < g->cfg.n_layer; i++) {
        aq_block *b = g->blocks[i];
        aq_linear *targets[] = { b->wq, b->wk, b->wv, b->wo, b->fc, b->proj, b->fc2 };
        for (unsigned t = 0; t < sizeof targets / sizeof targets[0]; t++) {
            aq_linear *l = targets[t];
            if (!l || !l->base.stream_handle) continue;
            aq_lora_pair *p = (aq_lora_pair *)l->base.stream_handle;
            aq_t_free(p->A); aq_t_free(p->B);
            aq_free(p);
            l->base.stream_handle = NULL;
        }
    }
    aq_module_set_trainable(&g->base, 1);
}

// ------------------------------------------------------------------- RL
// Roll out one completion with temperature sampling; returns ids + logprob
// path handled by re-scoring below (simpler + exact).
static int rollout(aq_gpt *g, const int *prompt, int plen, int max_new,
                   float temp, aq_rng *rng, int *out_ids) {
    int n = plen;
    memcpy(out_ids, prompt, sizeof(int) * (size_t)plen);
    if (n >= g->cfg.block_size) return n;
    aq_tape_set_current(NULL);
    while (n < plen + max_new && n < g->cfg.block_size) {
        aq_tensor *logits = aq_t_create(g_aq_cpu_dev,
                                        2, (int64_t[]){n, g->cfg.vocab});
        aq_gpt_forward(g, out_ids, 1, n, logits, NULL, NULL, 0);
        const float *row = logits->data + (size_t)(n - 1) * g->cfg.vocab;
        int next;
        if (temp <= 0.01f) {
            next = 0;
            for (int v = 1; v < g->cfg.vocab; v++) if (row[v] > row[next]) next = v;
        } else {
            // softmax sample
            float mx = row[0];
            for (int v = 1; v < g->cfg.vocab; v++) if (row[v] > mx) mx = row[v];
            double sum = 0;
            float *p = (float *)aq_alloc(g->cfg.vocab, 4);
            for (int v = 0; v < g->cfg.vocab; v++) {
                p[v] = expf((row[v] - mx) / temp);
                sum += p[v];
            }
            double r = aq_rng_double(rng) * sum;
            next = g->cfg.vocab - 1;
            for (int v = 0; v < g->cfg.vocab; v++) {
                r -= p[v];
                if (r <= 0) { next = v; break; }
            }
            aq_free(p);
        }
        out_ids[n++] = next;
        aq_t_free(logits);
    }
    return n;
}

double aq_rl_train(aq_gpt *g, const int *prompts, const int *prompt_lens,
                   int n_prompts, aq_reward_fn reward, void *reward_user,
                   aq_rng *rng, const aq_rl_cfg *rc, const aq_train_cfg *c) {
    aq_optimizer *opt = aq_opt_new(AQ_OPT_ADAMW, c->lr, &g->base);
    aq_stream *st = NULL;
    if (c->budget) {
        st = aq_stream_new(g, c->budget, "/tmp/aqueduct-spill-rl");
        if (st->mode == AQ_STREAM_RESIDENT) { aq_stream_free(st); st = NULL; }
    }
    int G = rc->group;
    int maxT = rc->max_new_tokens + 64;
    int *ids = (int *)aq_alloc((size_t)G * maxT, sizeof(int));
    int lens[AQ_MAX(1, 64)];
    double *adv = (double *)aq_alloc((size_t)G, sizeof(double));
    double ret_mean = 0;
    int n_updates = 0;
    for (int step = 0; step < c->steps; step++) {
        int pi = (int)aq_rng_below(rng, (uint32_t)n_prompts);
        const int *prompt = prompts;
        int plen = 0;
        for (int i = 0; i < pi; i++) plen += prompt_lens[i];
        prompt = prompts + plen;
        plen = prompt_lens[pi];
        // roll out G completions
        double rs[64];
        int gn = AQ_MIN(G, 64);
        for (int k = 0; k < gn; k++) {
            lens[k] = rollout(g, prompt, plen, rc->max_new_tokens,
                              rc->temperature, rng, ids + (size_t)k * maxT);
            rs[k] = reward(reward_user, prompt, plen,
                           ids + (size_t)k * maxT + plen, lens[k] - plen);
            if (getenv("AQ_RL_TRACE"))
                fprintf(stderr, "[rl] prompt=%d,%d,%d,%d rollout%d len=%d: %d %d %d %d\n",
                        prompt[0], prompt[1], prompt[2], prompt[3], k, lens[k],
                        lens[k] > plen ? ids[(size_t)k*maxT+plen] : -1,
                        lens[k] > plen+1 ? ids[(size_t)k*maxT+plen+1] : -1,
                        lens[k] > plen+2 ? ids[(size_t)k*maxT+plen+2] : -1,
                        lens[k] > plen+3 ? ids[(size_t)k*maxT+plen+3] : -1);
        }
        double mean = 0;
        for (int k = 0; k < gn; k++) mean += rs[k];
        mean /= gn;
        double var = 0;
        for (int k = 0; k < gn; k++) var += (rs[k] - mean) * (rs[k] - mean);
        var /= gn;
        double std = sqrt(var);
        int nonzero_adv = 0;
        for (int k = 0; k < gn; k++) {
            adv[k] = (rs[k] - mean) / (std + 1e-4);
            if (rs[k] != mean) nonzero_adv++;
        }
        if (getenv("AQ_RL_TRACE"))
            fprintf(stderr, "[rl] step %d: mean=%.3f std=%.3f nonzero_adv=%d/%d\n",
                    step, mean, std, nonzero_adv, gn);
        ret_mean += mean;
        n_updates++;
        // advantage-weighted CE update: sample level, position weight = adv
        // (normalized per group; positive adv pushes up, negative pushes
        // down via negative weights — implemented as loss scale)
        for (int k = 0; k < gn; k++) {
            if (lens[k] - plen < 2) continue;
            aq_tape *tape = aq_tape_create(512);
            aq_tape_set_current(tape);
            aq_module_zero_grads(&g->base);
            int T = AQ_MIN(lens[k], g->cfg.block_size);
            const int *tokk = ids + (size_t)k * maxT;
            aq_tensor *logits = aq_t_create(g_aq_cpu_dev,
                                            2, (int64_t[]){T, g->cfg.vocab});
            int *tg = (int *)aq_alloc((size_t)T, sizeof(int));
            double *w = (double *)aq_alloc((size_t)T, sizeof(double));
            for (int t = 0; t < T; t++) {
                tg[t] = t + 1 < T ? tokk[t + 1] : -100;
                w[t] = (t >= plen) ? adv[k] : 0.0;   // only completion tokens
            }
            // weighted CE via the existing op: positive weights only support
            // push-down? Our bw_ce multiplies grad by w — negative w gives
            // the REINFORCE negative-gradient effect directly.
            aq_tensor *loss = NULL;
            aq_gpt_forward(g, tokk, 1, T, logits, tg, &loss, 1);
            // recompute with weights: emulate by scaling logits grad path —
            // simplest correct route: recompute loss value with weights
            double lv = aq_op_cross_entropy(logits, tg, -100, NULL, NULL);
            (void)lv;
            // record weighted CE: use probe-style manual: seed logits->grad
            aq_set_requires_grad(logits, 1);
            // build weighted (softmax - onehot) grad
            float *gbuf = (float *)aq_grad_ensure(logits);
            for (int t = 0; t < T; t++) {
                const float *row = logits->data + (size_t)t * g->cfg.vocab;
                float mx = row[0];
                for (int v = 1; v < g->cfg.vocab; v++) if (row[v] > mx) mx = row[v];
                double lse = 0;
                for (int v = 0; v < g->cfg.vocab; v++) lse += exp(row[v] - mx);
                for (int v = 0; v < g->cfg.vocab; v++) {
                    double p = exp(row[v] - mx) / (lse + 1e-30);
                    gbuf[(size_t)t * g->cfg.vocab + v] =
                        (float)w[t] * (float)(p - (v == tg[t] ? 1.0 : 0.0));
                }
            }
            // run all nodes except the CE one: walk manually from the last
            // non-CE node (the CE node would overwrite logits->grad).
            // Gradients ACCUMULATE across the group; one optimizer step per
            // group (below) — per-sample steps overcorrect and collapse the
            // policy (seen as reward -> 0 with zero group variance).
            aq_backward_skip_ce(logits);
            aq_free(tg); aq_free(w);
            aq_t_free(logits);
            aq_tape_destroy(tape);
        }
        aq_opt_step(opt);   // one step per group, on accumulated gradients
        if (c->log_every && step % c->log_every == 0) {
            // greedy evaluation: argmax rollout of the FIRST prompt measures
            // the policy itself (no sampling noise)
            int eids[512];
            int en = rollout(g, prompts, prompt_lens[0],
                             rc->max_new_tokens, 0.01f, rng, eids);
            float er = reward(reward_user, prompts, prompt_lens[0],
                              eids + prompt_lens[0], en - prompt_lens[0]);
            AQ_INFO("rl step %d/%d mean reward %.3f (std %.3f) greedy %.3f",
                    step, c->steps, mean, std, er);
        }
        if (st) aq_stream_end_step(st);
    }
    double out = n_updates ? ret_mean / n_updates : 0;
    AQ_INFO("rl done: mean reward %.3f", out);
    aq_free(ids); aq_free(adv);
    if (st) aq_stream_free(st);
    aq_opt_free(opt);
    return out;
}

// ------------------------------------------------------------- generation
int *aq_generate(aq_gpt *g, const int *prompt, int prompt_len,
                 int max_new_tokens, float temperature, aq_rng *rng,
                 int *out_n) {
    int cap = prompt_len + max_new_tokens;
    int *ids = (int *)aq_alloc((size_t)cap, sizeof(int));
    int n = rollout(g, prompt, prompt_len, max_new_tokens, temperature, rng, ids);
    *out_n = n;
    return ids;
}
