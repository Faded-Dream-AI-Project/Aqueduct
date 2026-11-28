// aq_format.h — the .aqt (Aqueduct) model container format.
//
// A .aqt file is a single self-describing file:
//
//   [header 64 bytes]
//   [metadata JSON, UTF-8, length in header, NUL-padded to 8]
//   [tensor directory: n_tensors * 64 bytes]
//   [tensor data blocks, 8-byte aligned, each with CRC64]
//
// The header doubles as a "span table": offsets are absolute, so a reader
// can mmap the whole file and construct tensors pointing directly into the
// mapping (zero-copy load). Quantized tensors store their own block scales.
//
// Tensor dtypes: f32, f16, q8_0 (32-value blocks, f16 scale, symmetric).
//
// The metadata JSON carries architecture + tokenizer + training state so a
// .aqt is fully self-contained: model + tokenizer + optimizer state.
#ifndef AQ_FORMAT_H
#define AQ_FORMAT_H

#include "aq_core.h"
#include "aq_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AQ_FILE_MAGIC   0x5451414953455A41ULL   // "AQSEZAQT" little-endian "AQSE" reversed
#define AQ_FORMAT_VERSION 1

// The real magic bytes at offset 0: "AQUEDUCT" + version + flags.
static const uint8_t AQ_MAGIC8[8] = { 'A','Q','U','E','D','U','C','T' };

typedef enum {
    AQ_QTYPE_F32 = 0,
    AQ_QTYPE_F16 = 1,
    AQ_QTYPE_Q8_0 = 2,     // 32-value blocks: [f16 scale][32 int8]
    AQ_QTYPE_I32  = 3,     // raw int32 (token ids)
    AQ_QTYPE_I64  = 4,     // raw int64 (optimizer step counts)
} aq_qtype;

typedef struct {
    char     name[32];      // tensor name, NUL-padded
    uint8_t  qtype;         // aq_qtype
    uint8_t  rank;
    uint16_t _pad0;
    uint32_t dim[4];        // shape (row-major), dims above 4 flattened
    uint64_t offset;        // absolute byte offset of data
    uint64_t nbytes;        // stored bytes
    uint64_t crc;           // CRC-64/XZ of the stored bytes
} aq_tensor_entry;          // 80 bytes exactly

typedef struct {
    uint8_t  magic[8];      // "AQUEDUCT"
    uint32_t version;       // AQ_FORMAT_VERSION
    uint32_t flags;         // bit0: little-endian (always 1), others reserved
    uint32_t n_tensors;
    uint32_t meta_len;      // JSON metadata length in bytes
    uint64_t data_start;    // absolute offset where tensor data begins
    uint64_t total_size;    // file size in bytes
    uint64_t aqt_crc;       // CRC64 over everything after the header
    uint32_t header_crc;    // CRC32 of the header with crc fields zeroed
    uint32_t _pad;
} aq_file_header;           // 56 bytes exactly

// ------------------------------------------- writer: build a .aqt in memory
typedef struct aqt_writer aqt_writer;

aqt_writer *aqt_writer_begin(void);
// Add a tensor (copies data; quantizes if qtype says so). dims > 4 rejected.
int aqt_writer_add(aqt_writer *w, const char *name, aq_qtype qt,
                   int rank, const int64_t *shape, const void *data_f32);
// Add raw bytes as-is (already encoded; e.g. re-adding a stored tensor).
int aqt_writer_add_raw(aqt_writer *w, const char *name, aq_qtype qt,
                       int rank, const int64_t *shape,
                       const void *bytes, size_t nbytes);
// Set the metadata JSON (replaces previous).
int aqt_writer_set_meta(aqt_writer *w, const char *json);
// Finish: compute CRCs, write file. Returns 0 on success.
int aqt_writer_finish(aqt_writer *w, const char *path);
void aqt_writer_destroy(aqt_writer *w);

// -------------------------------------------- reader: mmap a .aqt file
typedef struct {
    aq_mmap          map;
    aq_file_header   hdr;
    aq_tensor_entry *entries;   // points into the mapping
    char            *meta_json; // NUL-terminated view into the mapping
    // parsed common metadata fields (from meta_json)
    char     arch[32];          // "gpt" expected
    int      n_layer, n_head, n_kv_head, n_embd, vocab, block_size;
    int      token_normalizer;  // AQ_TOK_NORM_* from aq_tokenizer.h
    int      meta_ok;
} aqt_file;

int  aqt_open(aqt_file *f, const char *path);          // 0 on success
void aqt_close(aqt_file *f);

// Number of bytes needed to store `n` values of `qt` (per-tensor).
size_t aq_qtype_bytes(aq_qtype qt, size_t n);

// Materialize tensor `name` as a dense f32 tensor (dequantizing q8_0/f16).
// Returns NULL if missing. Single tensor -> use aqt_read_tensor.
aq_tensor *aqt_read_tensor(aqt_file *f, const char *name, aq_device *dev);
// Read raw stored bytes for a tensor (no dequant); returns pointer into the
// mapping + entry info via out params. NULL if missing.
const void *aqt_raw_bytes(aqt_file *f, const char *name,
                          aq_tensor_entry *out_entry);

// Iterate all tensor names (index order). Returns NULL past the end.
const char *aqt_tensor_name(aqt_file *f, int idx);
int         aqt_tensor_count(aqt_file *f);

// Verify all CRCs (slow: reads the whole file). 0 = all good.
int aqt_verify(aqt_file *f, char *errbuf, size_t errlen);

// Human-readable summary for `aqueduct inspect`.
void aqt_inspect_print(aqt_file *f, FILE *out, int verbose);

// Quantize an f32 buffer to q8_0 (returns malloc'd buffer + size via out).
// scale = amax / 127 per 32-value block.
void *aq_quantize_q8_0(const float *x, size_t n, size_t *out_nbytes);

// Dequantize a full q8_0 buffer into f32 (n values).
void aq_dequantize_q8_0(const void *src, float *dst, size_t n);

// Store/parse a tiny JSON metadata document (we need only string/int lookups).
// Returns malloc'd value of key (string) or NULL; ints via aq_meta_get_int.
char *aqt_meta_get_str(const char *json, const char *key);
int64_t aqt_meta_get_int(const char *json, const char *key, int64_t def);
// Set or replace a top-level "key": value pair in the JSON text (returns
// newly allocated string, caller frees).
char *aqt_meta_set(const char *json, const char *key, const char *value);

#ifdef __cplusplus
}
#endif
#endif // AQ_FORMAT_H
