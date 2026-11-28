// aq_train.h — pretraining, fine-tuning (SFT + LoRA), RL (REINFORCE/GRPO),
// and text generation. Everything drives the stream engine when a budget
// is set, so the same code trains 4 GB or 400 GB models.
#ifndef AQ_TRAIN_H
#define AQ_TRAIN_H
#include "aq_core.h"
#include "aq_tensor.h"
#include "aq_autograd.h"
#include "aq_model.h"
#include "aq_stream.h"
#include "aq_tokenizer.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int steps, batch, seq_len, grad_accum;
    double lr;
    int warmup;                 // steps
    int cosine;                 // 1 = cosine decay after warmup
    const char *out_path;       // checkpoint .aqt
    int log_every, ckpt_every;
    uint64_t budget;            // 0 = RESIDENT
    int seed;
} aq_train_cfg;

// Train a fresh model on a token corpus (single int array + len).
// Returns final loss; -1 on failure. Model is saved (with tokenizer) to
// out_path.
double aq_pretrain(aq_gpt *g, aq_tokenizer *tok, const int *corpus,
                   int64_t corpus_len, const aq_train_cfg *c);

// ----- SFT: supervised fine-tuning with prompt masking -----
// samples: prompt/answer token pairs; loss only on answer tokens.
typedef struct {
    const int *prompt; int prompt_len;
    const int *answer; int answer_len;
} aq_sft_sample;

double aq_sft(aq_gpt *g, const aq_sft_sample *samples, int n_samples,
              const aq_train_cfg *c);

// ----- LoRA -----
// Attach low-rank adapters to all attention+MLP projections; freeze base.
int  aq_lora_attach(aq_gpt *g, int rank, float alpha, aq_rng *rng);
// Merge adapters into base weights (for export/inference).
void aq_lora_merge(aq_gpt *g);
void aq_lora_detach(aq_gpt *g);

// ----- RL -----
// REINFORCE with group-relative advantage (GRPO-style): roll out G
// completions per prompt, score with a reward function, advantage =
// (r - mean(r)) / (std + eps), update via advantage-weighted token CE.
// The scorer sees BOTH the prompt and the completion (standard for
// verifiable/reward-model scorers).
typedef float (*aq_reward_fn)(void *user, const int *prompt, int prompt_len,
                              const int *completion, int completion_len);

typedef struct {
    int group;              // G: completions per prompt
    int max_new_tokens;
    double beta;            // KL penalty (0 = off, v0.1 unused)
    float temperature;
} aq_rl_cfg;

double aq_rl_train(aq_gpt *g, const int *prompts, const int *prompt_lens,
                   int n_prompts, aq_reward_fn reward, void *reward_user,
                   aq_rng *rng, const aq_rl_cfg *rc, const aq_train_cfg *c);

// ----- generation -----
// Greedy or temperature-sampled generation. Returns malloc'd ids (len via
// *out_n).
int *aq_generate(aq_gpt *g, const int *prompt, int prompt_len,
                 int max_new_tokens, float temperature, aq_rng *rng,
                 int *out_n);

#ifdef __cplusplus
}
#endif
#endif
