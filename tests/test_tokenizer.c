// test_tokenizer.c — BPE training, encode/decode round-trip, .aqt storage.
#include "../src/aq_core.h"
#include "../src/aq_tensor.h"
#include "../src/aq_tokenizer.h"
#include "../src/aq_format.h"
#include <stdio.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("  FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
} while (0)

int main(void) {
    aq_memstats_init();
    aq_log_level_set(AQ_LOG_WARN);

    // build a small corpus
    const char *corpus_path = "/tmp/aq_tok_corpus.txt";
    FILE *f = fopen(corpus_path, "wb");
    for (int i = 0; i < 200; i++) {
        fputs("the quick brown fox jumps over the lazy dog\n", f);
        fputs("aqueduct streams layers through memory like water through a channel\n", f);
        fputs("the model trains layer by layer and learns to predict the next token\n", f);
    }
    fclose(f);

    char err[256];
    printf("test: BPE training\n");
    aq_tokenizer *tk = aq_tok_train(corpus_path, 400, AQ_TOK_SPECIAL_EOT,
                                    err, sizeof err);
    CHECK(tk != NULL, err[0] ? err : "tokenizer trained");
    if (!tk) return 1;
    printf("  vocab: %d pieces\n", aq_tok_vocab_size(tk));
    CHECK(aq_tok_vocab_size(tk) > 256, "merges created");
    CHECK(aq_tok_eot_id(tk) == 256, "<eot> id 256");

    printf("test: encode/decode round-trip\n");
    const char *texts[] = {
        "the quick brown fox",
        "aqueduct streams layers",
        "layer by layer training",
        "xyzzy qq uncommon bytES",
    };
    for (int i = 0; i < 4; i++) {
        int ids[256];
        int n = aq_tok_encode(tk, texts[i], ids, 256);
        CHECK(n > 0, "encoded non-empty");
        char *back = aq_tok_decode(tk, ids, n);
        printf("  \"%s\" -> %d tokens -> \"%s\"\n", texts[i], n, back);
        CHECK(strcmp(back, texts[i]) == 0, "decode(encode(x)) == x");
        aq_free(back);
        // compression sanity: common words should be 1-2 tokens
        if (i == 0) CHECK(n <= 8, "common words compress to few tokens");
    }

    printf("test: tokenizer survives .aqt round-trip\n");
    aqt_writer *w = aqt_writer_begin();
    aqt_writer_set_meta(w, "{\"arch\": \"tok\"}");
    CHECK(aq_tok_save(tk, w) == 0, "tokenizer saved");
    CHECK(aqt_writer_finish(w, "/tmp/aq_tok.aqt") == 0, "file written");
    aqt_writer_destroy(w);
    aqt_file af;
    CHECK(aqt_open(&af, "/tmp/aq_tok.aqt") == 0, "file opened");
    aq_tokenizer *tk2 = aq_tok_load(&af);
    CHECK(tk2 != NULL, "tokenizer loaded");
    if (tk2) {
        CHECK(aq_tok_vocab_size(tk2) == aq_tok_vocab_size(tk), "vocab size matches");
        int ids[256], ids2[256];
        const char *t = "the quick brown fox jumps over the lazy dog";
        int n1 = aq_tok_encode(tk, t, ids, 256);
        int n2 = aq_tok_encode(tk2, t, ids2, 256);
        CHECK(n1 == n2, "same token count");
        int same = n1 == n2;
        for (int i = 0; i < n1 && same; i++) same = ids[i] == ids2[i];
        CHECK(same, "same token ids after round-trip");
        aq_tok_free(tk2);
    }
    aqt_close(&af);

    aq_tok_free(tk);
    unlink(corpus_path);
    unlink("/tmp/aq_tok.aqt");
    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("ALL TOKENIZER TESTS PASSED\n");
    return 0;
}
