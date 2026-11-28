// aq_tokenizer.h — byte-level BPE tokenizer for Aqueduct.
// Vocabulary is stored inside the .aqt file (tensor blocks + metadata), so
// a model file is fully self-contained: weights + tokenizer.
#ifndef AQ_TOKENIZER_H
#define AQ_TOKENIZER_H

#include "aq_core.h"
#include "aq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aq_tokenizer aq_tokenizer;

// Train a byte-level BPE vocab of `vocab_size` merges from a UTF-8 corpus.
// Byte-level: the initial alphabet is the 256 byte values represented with
// a printable mapping (GPT-2 style 'Ā'..'ÿ' is NOT used; we keep raw bytes
// in piece storage and handle printing via escape when needed).
aq_tokenizer *aq_tok_train(const char *corpus_path, int vocab_size,
                           int special_tokens, char *errbuf, size_t errlen);

// Byte fallback level for encode of unknown sequences.
#define AQ_TOK_SPECIAL_NONE   0
#define AQ_TOK_SPECIAL_EOT    1   // adds <eot> (end of text) as id 256

aq_tokenizer *aq_tok_load(aqt_file *f);          // from an open .aqt
int           aq_tok_save(const aq_tokenizer *tk, aqt_writer *w); // add to writer
void          aq_tok_free(aq_tokenizer *tk);

// Encode UTF-8 text into ids (returned in caller buffer; returns count).
// out must have room for strlen(text)+1 ids.
int  aq_tok_encode(const aq_tokenizer *tk, const char *text, int *out, int max_out);
// Decode ids back to bytes. Returns malloc'd NUL-terminated string.
char *aq_tok_decode(const aq_tokenizer *tk, const int *ids, int n);

int         aq_tok_vocab_size(const aq_tokenizer *tk);
const char *aq_tok_piece(const aq_tokenizer *tk, int id);   // raw bytes, may embed NULs? (no: byte-level pieces exclude NUL)
int         aq_tok_piece_len(const aq_tokenizer *tk, int id);
int         aq_tok_eot_id(const aq_tokenizer *tk);

// Serialize/deserialize vocab for .aqt storage:
// stored as one I32 tensor "tok.ids" (parent ids for merge tree) and one
// raw byte blob tensor "tok.pieces" (length-prefixed pieces).
// Handled internally by aq_tok_save/aq_tok_load.

#ifdef __cplusplus
}
#endif
#endif // AQ_TOKENIZER_H
