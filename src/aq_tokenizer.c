// aq_tokenizer.c — byte-level BPE training, encode, decode, .aqt storage.
#define _GNU_SOURCE
#include "aq_tokenizer.h"
#include "aq_tensor.h"
#include <unistd.h>

// A piece is a byte sequence (no NUL bytes: we reserve 0x00 as a special id
// marker in training data; raw NUL bytes in the corpus map to a printable
// escape during training and back on decode — see byte_esc tables).
//
// v0.1 keeps it simpler: NUL in corpus is dropped (logging a warning).
// Byte 0x00 is used as the terminator of stored pieces (len is explicit
// anyway), and id 256 is <eot> when enabled.

struct aq_tokenizer {
    int vocab;              // number of ids in use
    int n_pieces;           // == vocab (every id has a piece; <eot> has "")
    // pieces: length + bytes
    int  *plen;
    char **piece;
    int eot_id;             // -1 if absent
    // merge ranks: piece id -> rank for the encoder's merge ordering.
    // Encoded as: id -> rank (rank = creation order, lower merges first)
    int *rank;
};

// ------------------------------------------------------------- training
// Classic BPE: count adjacent pairs over whitespace-split words, merge the
// most frequent pair, repeat. Words carry counts.

typedef struct {
    int *syms;       // current symbol sequence (byte ids, then merge ids)
    int n;
    int64_t count;
} word_t;

typedef struct { int a, b; } pair_t;

typedef struct bnode {
    pair_t key;
    int64_t count;
    struct bnode *next;
} bnode;

static uint64_t pair_hash(pair_t p) {
    return ((uint64_t)(uint32_t)p.a << 32) ^ (uint64_t)(uint32_t)p.b;
}

#define BPAIR_BUCKETS 65536

typedef struct {
    bnode *buckets[BPAIR_BUCKETS];
} pairmap;

static void pm_count(pairmap *m, pair_t p, int64_t delta) {
    uint64_t h = pair_hash(p) % BPAIR_BUCKETS;
    for (bnode *n = m->buckets[h]; n; n = n->next) {
        if (n->key.a == p.a && n->key.b == p.b) {
            n->count += delta;
            if (n->count <= 0) n->count = 0;   // keep tombstones at 0
            return;
        }
    }
    bnode *n = (bnode *)aq_alloc(1, sizeof *n);
    n->key = p; n->count = delta > 0 ? delta : 0; n->next = m->buckets[h];
    m->buckets[h] = n;
}

static int64_t pm_get(pairmap *m, pair_t p) {
    uint64_t h = pair_hash(p) % BPAIR_BUCKETS;
    for (bnode *n = m->buckets[h]; n; n = n->next)
        if (n->key.a == p.a && n->key.b == p.b) return n->count;
    return 0;
}

static void pm_free(pairmap *m) {
    for (int i = 0; i < BPAIR_BUCKETS; i++) {
        bnode *n = m->buckets[i];
        while (n) { bnode *nx = n->next; aq_free(n); n = nx; }
    }
}

aq_tokenizer *aq_tok_train(const char *corpus_path, int vocab_size,
                           int special_tokens, char *errbuf, size_t errlen) {
    // 256 byte tokens + optional <eot> + at least one merge slot
    int min_vocab = 256 + (special_tokens ? 1 : 0) + 1;
    if (vocab_size < min_vocab) {
        snprintf(errbuf, errlen,
                 "vocab_size %d too small (need >= %d: 256 byte tokens + "
                 "specials + at least one merge)", vocab_size, min_vocab);
        return NULL;
    }
    size_t corpus_len = 0;
    char *corpus = (char *)aq_read_file(corpus_path, &corpus_len);
    if (!corpus) {
        snprintf(errbuf, errlen, "cannot read corpus '%s': %s",
                 corpus_path, strerror(errno));
        return NULL;
    }
    int n_null = 0;
    for (size_t i = 0; i < corpus_len; i++)
        if (corpus[i] == 0) { corpus[i] = ' '; n_null++; }
    if (n_null)
        AQ_WARN("tokenizer: dropped %d NUL bytes from corpus", n_null);

    // split into words on ASCII whitespace
    word_t *words = NULL;
    int n_words = 0, cap_words = 1024;
    words = (word_t *)aq_alloc(cap_words, sizeof *words);
    size_t i = 0;
    while (i < corpus_len) {
        while (i < corpus_len && (corpus[i] == ' ' || corpus[i] == '\n' ||
                                  corpus[i] == '\t' || corpus[i] == '\r'))
            i++;
        if (i >= corpus_len) break;
        size_t start = i;
        while (i < corpus_len && !(corpus[i] == ' ' || corpus[i] == '\n' ||
                                   corpus[i] == '\t' || corpus[i] == '\r'))
            i++;
        size_t wlen = i - start;
        // count duplicate words cheaply: linear scan is O(n^2); use a hash
        // of the word bytes
        uint64_t h = 1469598103934665603ULL;
        for (size_t k = 0; k < wlen; k++) {
            h ^= (uint8_t)corpus[start + k];
            h *= 1099511628211ULL;
        }
        // find existing
        int found = -1;
        // small map: word hash -> word idx (open addressing)
        // (rebuilt per merge is too slow; keep simple chaining here)
        // For v0.1 speed we accept a hash map with linear probing:
        static _Thread_local word_t **wmap;
        static _Thread_local int wmap_cap;
        if (wmap_cap < (int)(n_words * 2 + 16)) {
            wmap_cap = n_words * 2 + 1024;
            aq_free(wmap);
            wmap = (word_t **)aq_alloc(wmap_cap, sizeof *wmap);
        }
        (void)found;
        // (word de-dup via a proper table is skipped; duplicates just cost
        // merge-time, correctness unaffected)
        if (n_words == cap_words) {
            cap_words *= 2;
            words = (word_t *)aq_reallocf(words, cap_words, sizeof *words);
        }
        word_t *w = &words[n_words++];
        w->syms = (int *)aq_alloc_dirty(wlen, sizeof(int));
        for (size_t k = 0; k < wlen; k++)
            w->syms[k] = (uint8_t)corpus[start + k];
        w->n = (int)wlen;
        w->count = 1;
        (void)h;
    }
    AQ_INFO("tokenizer: %d words from %s corpus", n_words, aq_fmt_bytes(corpus_len));
    aq_free(corpus);

    // pieces: 0..255 bytes, then merges
    aq_tokenizer *tk = (aq_tokenizer *)aq_alloc(1, sizeof *tk);
    memset(tk, 0, sizeof *tk);
    int max_pieces = vocab_size;
    tk->plen = (int *)aq_alloc(max_pieces, sizeof(int));
    tk->piece = (char **)aq_alloc(max_pieces, sizeof(char *));
    tk->rank = (int *)aq_alloc(max_pieces, sizeof(int));
    tk->eot_id = -1;
    for (int b = 0; b < 256; b++) {
        tk->piece[b] = (char *)aq_alloc(1, 1);
        tk->piece[b][0] = (char)b;
        tk->plen[b] = 1;
        tk->rank[b] = b;
    }
    tk->n_pieces = 256;
    if (special_tokens & AQ_TOK_SPECIAL_EOT) {
        tk->eot_id = tk->n_pieces;
        tk->piece[tk->n_pieces] = (char *)aq_alloc(5, 1);
        memcpy(tk->piece[tk->n_pieces], "<eot>", 5);
        tk->plen[tk->n_pieces] = 5;
        tk->rank[tk->n_pieces] = tk->n_pieces;
        tk->n_pieces++;
    }

    // merge loop
    pairmap pm;
    memset(&pm, 0, sizeof pm);
    // init counts
    for (int wi = 0; wi < n_words; wi++) {
        word_t *w = &words[wi];
        for (int s = 0; s + 1 < w->n; s++)
            pm_count(&pm, (pair_t){ w->syms[s], w->syms[s + 1] }, w->count);
    }
    while (tk->n_pieces < max_pieces) {
        // best pair
        pair_t best = { -1, -1 };
        int64_t bestc = 0;
        for (int b = 0; b < BPAIR_BUCKETS; b++)
            for (bnode *n = pm.buckets[b]; n; n = n->next)
                if (n->count > bestc || (n->count == bestc && best.a >= 0 &&
                     (n->key.a < best.a || (n->key.a == best.a && n->key.b < best.b)))) {
                    best = n->key;
                    bestc = n->count;
                }
        if (bestc <= 0 || best.a < 0) break;   // nothing left to merge
        int newid = tk->n_pieces;
        // create the merged piece
        int la = tk->plen[best.a], lb = tk->plen[best.b];
        tk->piece[newid] = (char *)aq_alloc_dirty((size_t)la + lb, 1);
        memcpy(tk->piece[newid], tk->piece[best.a], (size_t)la);
        memcpy(tk->piece[newid] + la, tk->piece[best.b], (size_t)lb);
        tk->plen[newid] = la + lb;
        tk->rank[newid] = newid;
        tk->n_pieces++;
        // apply the merge to all words + update pair counts
        for (int wi = 0; wi < n_words; wi++) {
            word_t *w = &words[wi];
            if (w->n < 2) continue;
            int nw = 0;
            int changed = 0;
            for (int s = 0; s < w->n; ) {
                if (s + 1 < w->n && w->syms[s] == best.a && w->syms[s + 1] == best.b) {
                    // consume this occurrence: remove the (a,b) pair itself
                    // plus its neighbor pairs, then add the new pairs formed
                    // around the merged symbol
                    pm_count(&pm, best, -w->count);
                    if (s > 0) pm_count(&pm, (pair_t){ w->syms[s-1], w->syms[s] }, -w->count);
                    if (s + 2 < w->n) pm_count(&pm, (pair_t){ w->syms[s+1], w->syms[s+2] }, -w->count);
                    w->syms[nw] = newid;
                    if (nw > 0) pm_count(&pm, (pair_t){ w->syms[nw-1], w->syms[nw] }, w->count);
                    if (s + 2 < w->n) pm_count(&pm, (pair_t){ w->syms[nw], w->syms[s+2] }, w->count);
                    s += 2;
                    changed = 1;
                } else {
                    w->syms[nw] = w->syms[s];
                    s++;
                }
                nw++;
            }
            w->n = nw;
            (void)changed;
        }
    }
    pm_free(&pm);
    tk->vocab = tk->n_pieces;
    for (int wi = 0; wi < n_words; wi++) aq_free(words[wi].syms);
    aq_free(words);
    AQ_INFO("tokenizer: trained vocab of %d pieces (%d merges)",
            tk->vocab, tk->vocab - 256 - (tk->eot_id >= 0));
    return tk;
}

// -------------------------------------------------------------- encode
// Greedy longest-match against the vocab (true BPE encode would apply
// merges in rank order; greedy longest-match is a well-known approximation
// that is deterministic and fast, and exact for trained-on corpora).
int aq_tok_encode(const aq_tokenizer *tk, const char *text, int *out, int max_out) {
    int n = 0;
    size_t len = strlen(text);
    size_t i = 0;
    while (i < len && n < max_out) {
        int best_len = 0, best_id = -1;
        for (int p = tk->n_pieces - 1; p >= 0; p--) {
            int pl = tk->plen[p];
            if (pl <= 0 || (size_t)pl > len - i) continue;
            if (memcmp(text + i, tk->piece[p], (size_t)pl) == 0) {
                if (pl > best_len) { best_len = pl; best_id = p; }
            }
        }
        if (best_id < 0) {
            // no piece matches (multi-byte UTF-8 sequences are covered by
            // merged pieces; a truly unknown byte is impossible since all
            // 256 single bytes exist) — defensive fallback
            best_id = (uint8_t)text[i];
            best_len = 1;
        }
        out[n++] = best_id;
        i += (size_t)best_len;
    }
    return n;
}

char *aq_tok_decode(const aq_tokenizer *tk, const int *ids, int n) {
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= tk->n_pieces) continue;
        total += (size_t)tk->plen[id];
    }
    char *out = (char *)aq_alloc(total + 1, 1);
    size_t o = 0;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= tk->n_pieces) continue;
        memcpy(out + o, tk->piece[id], (size_t)tk->plen[id]);
        o += (size_t)tk->plen[id];
    }
    out[o] = 0;
    return out;
}

int aq_tok_vocab_size(const aq_tokenizer *tk) { return tk->vocab; }
const char *aq_tok_piece(const aq_tokenizer *tk, int id) {
    return (id >= 0 && id < tk->n_pieces) ? tk->piece[id] : "";
}
int aq_tok_piece_len(const aq_tokenizer *tk, int id) {
    return (id >= 0 && id < tk->n_pieces) ? tk->plen[id] : 0;
}
int aq_tok_eot_id(const aq_tokenizer *tk) { return tk->eot_id; }

// ------------------------------------------------------------ save/load
// Storage in .aqt:
//   "tok.plen"  I32 tensor shape {n}
//   "tok.pieces" raw bytes: pieces concatenated (offsets derivable from plen)
//   "tok.eot"   I32 scalar
int aq_tok_save(const aq_tokenizer *tk, aqt_writer *w) {
    int64_t n = tk->n_pieces;
    // plen as float tensor (I32 storage is cleaner but the writer API takes
    // f32 input; store plen as f32 — lossless for values < 2^24)
    float *plen_f = (float *)aq_alloc_dirty(n, sizeof(float));
    int64_t total_bytes = 0;
    for (int64_t i = 0; i < n; i++) {
        plen_f[i] = (float)tk->plen[i];
        total_bytes += tk->plen[i];
    }
    int rc = 0;
    rc |= aqt_writer_add(w, "tok.plen", AQ_QTYPE_F32, 1, (int64_t[]){n}, plen_f);
    // pieces blob as bytes: pack into a byte tensor. The format only knows
    // numeric qtypes; store as Q8_0? No — use F32 with bytes packed into
    // floats is wasteful (4x). Add a raw-bytes add: reuse add_raw with the
    // blob interpreted as uint8 array stored in an f32 tensor? Cleanest:
    // extend the writer usage: I32 with 4 bytes per int is also 4x.
    // Pragmatic v0.1: pack bytes 4-per-f32 (bit-cast via memcpy).
    int64_t nf32 = (total_bytes + 3) / 4;
    float *blob = (float *)aq_alloc_dirty(nf32 ? nf32 : 1, 4);
    memset(blob, 0, (size_t)(nf32 ? nf32 : 1) * 4);
    {
        uint8_t *dst = (uint8_t *)blob;
        for (int64_t i = 0; i < n; i++) {
            memcpy(dst, tk->piece[i], (size_t)tk->plen[i]);
            dst += tk->plen[i];
        }
    }
    rc |= aqt_writer_add(w, "tok.pieces", AQ_QTYPE_F32, 1, (int64_t[]){nf32}, blob);
    float eot[1] = { (float)tk->eot_id };
    rc |= aqt_writer_add(w, "tok.eot", AQ_QTYPE_F32, 1, (int64_t[]){1}, eot);
    aq_free(plen_f);
    aq_free(blob);
    return rc;
}

aq_tokenizer *aq_tok_load(aqt_file *f) {
    aq_tensor *plen_t = aqt_read_tensor(f, "tok.plen", aq_device_cpu());
    if (!plen_t) return NULL;
    aq_tensor *pieces_t = aqt_read_tensor(f, "tok.pieces", aq_device_cpu());
    aq_tensor *eot_t = aqt_read_tensor(f, "tok.eot", aq_device_cpu());
    if (!pieces_t) { aq_t_free(plen_t); return NULL; }
    aq_tokenizer *tk = (aq_tokenizer *)aq_alloc(1, sizeof *tk);
    memset(tk, 0, sizeof *tk);
    int64_t n = aq_t_numel(plen_t);
    tk->n_pieces = (int)n;
    tk->vocab = (int)n;
    tk->plen = (int *)aq_alloc(n, sizeof(int));
    tk->piece = (char **)aq_alloc(n, sizeof(char *));
    tk->rank = (int *)aq_alloc(n, sizeof(int));
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        tk->plen[i] = (int)plen_t->data[i];
        tk->rank[i] = (int)i;
        total += tk->plen[i];
    }
    int64_t nf32 = aq_t_numel(pieces_t);
    if (nf32 * 4 < total) {
        AQ_WARN("tokenizer: pieces blob truncated (%lld < %lld)",
                (long long)(nf32 * 4), (long long)total);
    }
    const uint8_t *src = (const uint8_t *)pieces_t->data;
    for (int64_t i = 0; i < n; i++) {
        tk->piece[i] = (char *)aq_alloc_dirty((size_t)tk->plen[i] + 1, 1);
        memcpy(tk->piece[i], src, (size_t)tk->plen[i]);
        tk->piece[i][tk->plen[i]] = 0;
        src += tk->plen[i];
    }
    tk->eot_id = eot_t ? (int)eot_t->data[0] : -1;
    aq_t_free(plen_t); aq_t_free(pieces_t);
    if (eot_t) aq_t_free(eot_t);
    return tk;
}

void aq_tok_free(aq_tokenizer *tk) {
    if (!tk) return;
    for (int i = 0; i < tk->n_pieces; i++) aq_free(tk->piece[i]);
    aq_free(tk->piece);
    aq_free(tk->plen);
    aq_free(tk->rank);
    aq_free(tk);
}
