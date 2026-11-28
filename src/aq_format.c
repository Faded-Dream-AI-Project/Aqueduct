// aq_format.c — .aqt container read/write, quantization, tiny JSON metadata.
#define _GNU_SOURCE
#include "aq_format.h"
#include <inttypes.h>

// static asserts on struct sizes (C99: negative-array trick)
typedef char aq_static_assert_header56[(sizeof(aq_file_header) == 56) ? 1 : -1];
typedef char aq_static_assert_entry80[(sizeof(aq_tensor_entry) == 80) ? 1 : -1];

// ------------------------------------------------------------- quantization
void *aq_quantize_q8_0(const float *x, size_t n, size_t *out_nbytes) {
    size_t blocks = (n + 31) / 32;
    size_t bytes = blocks * 34;   // 2-byte f16 scale + 32 int8
    uint8_t *buf = (uint8_t *)aq_alloc_dirty(bytes, 1);
    for (size_t b = 0; b < blocks; b++) {
        const float *blk = x + b * 32;
        size_t cnt = AQ_MIN(32, n - b * 32);
        float amax = 1e-9f;
        for (size_t i = 0; i < cnt; i++) {
            float a = fabsf(blk[i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 127.0f;
        uint16_t h = aq_f32_to_f16(scale);
        memcpy(buf + b * 34, &h, 2);
        int8_t *q = (int8_t *)(buf + b * 34 + 2);
        float inv = 1.0f / scale;
        for (size_t i = 0; i < cnt; i++) {
            int v = (int)lroundf(blk[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[i] = (int8_t)v;
        }
    }
    *out_nbytes = bytes;
    return buf;
}

void aq_dequantize_q8_0(const void *src, float *dst, size_t n) {
    const uint8_t *p = (const uint8_t *)src;
    size_t blocks = (n + 31) / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t h; memcpy(&h, p + b * 34, 2);
        float scale = aq_f16_to_f32(h);
        const int8_t *q = (const int8_t *)(p + b * 34 + 2);
        size_t cnt = AQ_MIN(32, n - b * 32);
        for (size_t i = 0; i < cnt; i++) dst[b * 32 + i] = scale * q[i];
    }
}

size_t aq_qtype_bytes(aq_qtype qt, size_t n) {
    switch (qt) {
    case AQ_QTYPE_F32:  return n * 4;
    case AQ_QTYPE_F16:  return n * 2;
    case AQ_QTYPE_Q8_0: return ((n + 31) / 32) * 34;
    case AQ_QTYPE_I32:  return n * 4;
    case AQ_QTYPE_I64:  return n * 8;
    default: return 0;
    }
}

// ------------------------------------------------------------------ writer
typedef struct {
    char name[32];
    aq_qtype qt;
    int rank;
    int64_t shape[4];
    void *bytes;
    size_t nbytes;
    uint64_t dir_offset;   // absolute file offset (computed in finish)
} wtensor;

struct aqt_writer {
    wtensor *tensors;
    size_t len, cap;
    char *meta_json;
};

aqt_writer *aqt_writer_begin(void) {
    aqt_writer *w = (aqt_writer *)aq_alloc(1, sizeof *w);
    memset(w, 0, sizeof *w);
    w->cap = 16;
    w->tensors = (wtensor *)aq_alloc(w->cap, sizeof *w->tensors);
    return w;
}

int aqt_writer_add_raw(aqt_writer *w, const char *name, aq_qtype qt,
                       int rank, const int64_t *shape,
                       const void *bytes, size_t nbytes) {
    if (w->len == w->cap) {
        w->cap *= 2;
        w->tensors = (wtensor *)aq_reallocf(w->tensors, w->cap, sizeof *w->tensors);
    }
    wtensor *t = &w->tensors[w->len++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->qt = qt; t->rank = rank; t->nbytes = nbytes;
    for (int i = 0; i < rank && i < 4; i++) t->shape[i] = shape[i];
    t->bytes = aq_alloc_dirty(nbytes, 1);
    memcpy(t->bytes, bytes, nbytes);
    return 0;
}

int aqt_writer_add(aqt_writer *w, const char *name, aq_qtype qt,
                   int rank, const int64_t *shape, const void *data_f32) {
    if (rank < 1 || rank > 4) {
        AQ_ERROR("aqt: rank %d out of range for tensor '%s'", rank, name);
        return -1;
    }
    int64_t n = 1;
    for (int i = 0; i < rank; i++) {
        if (shape[i] < 1) { AQ_ERROR("aqt: bad shape for '%s'", name); return -1; }
        n *= shape[i];
    }
    const float *x = (const float *)data_f32;
    if (qt == AQ_QTYPE_F32)
        return aqt_writer_add_raw(w, name, qt, rank, shape, x, (size_t)n * 4);
    if (qt == AQ_QTYPE_F16) {
        uint16_t *h = (uint16_t *)aq_alloc_dirty(n, 2);
        for (int64_t i = 0; i < n; i++) h[i] = aq_f32_to_f16(x[i]);
        int rc = aqt_writer_add_raw(w, name, qt, rank, shape, h, (size_t)n * 2);
        aq_free(h);
        return rc;
    }
    if (qt == AQ_QTYPE_Q8_0) {
        size_t nb;
        void *q = aq_quantize_q8_0(x, (size_t)n, &nb);
        int rc = aqt_writer_add_raw(w, name, qt, rank, shape, q, nb);
        aq_free(q);
        return rc;
    }
    AQ_ERROR("aqt: unsupported qtype %d for tensor '%s'", qt, name);
    return -1;
}

int aqt_writer_set_meta(aqt_writer *w, const char *json) {
    if (w->meta_json) aq_free(w->meta_json);
    w->meta_json = aq_strdup(json);
    return 0;
}

int aqt_writer_finish(aqt_writer *w, const char *path) {
    // layout: header(64) + meta(len) + pad8 + dir(64*n) + data blocks
    size_t meta_len = w->meta_json ? strlen(w->meta_json) + 1 : 2;
    size_t meta_padded = (meta_len + 7) & ~(size_t)7;
    size_t dir_off = 64 + meta_padded;
    size_t data_off = dir_off + sizeof(aq_tensor_entry) * w->len;
    // pad data to 8
    data_off = (data_off + 7) & ~(size_t)7;

    aq_file_header h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, AQ_MAGIC8, 8);
    h.version = AQ_FORMAT_VERSION;
    h.flags = 1; // little-endian
    h.n_tensors = (uint32_t)w->len;
    h.meta_len = (uint32_t)meta_padded;
    h.data_start = data_off;

    // compute tensor data layout
    uint64_t off = data_off;
    for (size_t i = 0; i < w->len; i++) {
        wtensor *t = &w->tensors[i];
        off = (off + 7) & ~(uint64_t)7;
        t->shape[0] = t->shape[0]; // keep
        off += t->nbytes;
    }
    h.total_size = off;

    // Write via FILE* to keep it simple and portable.
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        AQ_ERROR("aqt: cannot open '%s' for writing: %s", path, strerror(errno));
        return -1;
    }

    // header first (crc fields filled later); physically padded to 64 bytes
    // so offsets in the directory are stable regardless of struct size
    fwrite(&h, sizeof h, 1, fp);
    static const uint8_t hdr_pad[8] = {0};
    if (sizeof h < 64) fwrite(hdr_pad, 1, 64 - sizeof h, fp);

    // metadata JSON padded with zeros
    {
        char *meta = (char *)aq_alloc(meta_padded, 1);
        if (w->meta_json) memcpy(meta, w->meta_json, strlen(w->meta_json) + 1);
        else meta[0] = '{', meta[1] = '}';
        fwrite(meta, 1, meta_padded, fp);
        aq_free(meta);
    }

    // tensor directory — single source of truth for offsets
    uint64_t toff = data_off;
    for (size_t i = 0; i < w->len; i++) {
        wtensor *t = &w->tensors[i];
        toff = (toff + 7) & ~(uint64_t)7;
        t->dir_offset = toff;
        aq_tensor_entry e;
        memset(&e, 0, sizeof e);
        snprintf(e.name, sizeof e.name, "%s", t->name);
        e.qtype = (uint8_t)t->qt;
        e.rank = (uint8_t)t->rank;
        for (int d = 0; d < 4; d++) e.dim[d] = (uint32_t)(d < t->rank ? t->shape[d] : 1);
        e.offset = toff;
        e.nbytes = t->nbytes;
        e.crc = aq_crc64(t->bytes, t->nbytes);
        fwrite(&e, sizeof e, 1, fp);
        toff += t->nbytes;
    }

    // tensor data — written exactly at the offsets computed in the
    // directory loop above (they are authoritative)
    long cur = ftell(fp);
    for (size_t i = 0; i < w->len; i++) {
        // pad from current position to this tensor's directory offset
        long want = (long)w->tensors[i].dir_offset;
        if (want > cur) {
            static const uint8_t zeros[16] = {0};
            fwrite(zeros, 1, (size_t)(want - cur), fp);
        } else if (want < cur) {
            AQ_ERROR("aqt internal: tensor %zu offset regressed (%ld < %ld)",
                     i, want, cur);
            fclose(fp);
            return -1;
        }
        fwrite(w->tensors[i].bytes, 1, w->tensors[i].nbytes, fp);
        cur = ftell(fp);
    }

    // final size + crc over everything after header
    long total = ftell(fp);
    h.total_size = (uint64_t)total;
    // header CRC over bytes [12..64): everything except magic(8) + header_crc field
    // Simpler and self-consistent: CRC64 of the header with the crc fields zeroed.
    aq_file_header htmp = h;
    htmp.aqt_crc = 0; htmp.header_crc = 0;
    h.header_crc = (uint32_t)(aq_crc64(&htmp, sizeof htmp) & 0xFFFFFFFFu);
    // full-file CRC: reopen and stream. We instead compute incrementally by
    // reading the file we just wrote (simple, one extra pass).
    fflush(fp);
    fclose(fp);

    FILE *fr = fopen(path, "rb");
    if (!fr) return -1;
    uint64_t crc = 0;
    // CRC over metadata + directory + data (i.e. everything after header)
    fseek(fr, 64, SEEK_SET);
    char buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, fr)) > 0)
        crc = aq_crc64_update(crc, buf, r);
    fclose(fr);
    h.aqt_crc = crc;

    // rewrite the header with the final CRCs (header is 64 bytes on disk:
    // struct + padding)
    FILE *fw = fopen(path, "r+b");
    if (!fw) return -1;
    fwrite(&h, sizeof h, 1, fw);
    if (sizeof h < 64) fwrite(hdr_pad, 1, 64 - sizeof h, fw);
    fclose(fw);
    AQ_INFO("aqt: wrote %s (%s, %zu tensors, meta %zu B)",
            path, aq_fmt_bytes(h.total_size), w->len, meta_padded);
    return 0;
}

void aqt_writer_destroy(aqt_writer *w) {
    if (!w) return;
    for (size_t i = 0; i < w->len; i++) aq_free(w->tensors[i].bytes);
    aq_free(w->tensors);
    if (w->meta_json) aq_free(w->meta_json);
    aq_free(w);
}

// ------------------------------------------------------------------ reader
int aqt_open(aqt_file *f, const char *path) {
    memset(f, 0, sizeof *f);
    if (aq_mmap_open(&f->map, path) != 0) {
        AQ_ERROR("aqt: cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    if (f->map.size < 64) { aqt_close(f); return -1; }
    memcpy(&f->hdr, f->map.addr, sizeof(aq_file_header));
    if (memcmp(f->hdr.magic, AQ_MAGIC8, 8) != 0) {
        aqt_close(f);
        AQ_ERROR("aqt: '%s' is not an AQUEDUCT file", path);
        return -1;
    }
    if (f->hdr.version != AQ_FORMAT_VERSION) {
        aqt_close(f);
        AQ_ERROR("aqt: version %u unsupported (expected %d)", f->hdr.version, AQ_FORMAT_VERSION);
        return -1;
    }
    // bounds checks
    uint64_t need = 64ULL + f->hdr.meta_len + 80ULL * f->hdr.n_tensors;
    if (f->map.size < need || f->hdr.data_start > f->map.size) {
        aqt_close(f);
        AQ_ERROR("aqt: '%s' truncated (size %llu < needed %llu)",
                 path, (unsigned long long)f->map.size, (unsigned long long)need);
        return -1;
    }
    f->entries = (aq_tensor_entry *)((char *)f->map.addr + 64 + f->hdr.meta_len);
    f->meta_json = (char *)f->map.addr + 64;
    // header CRC check
    aq_file_header htmp = f->hdr;
    htmp.aqt_crc = 0; htmp.header_crc = 0;
    uint32_t hcrc = (uint32_t)(aq_crc64(&htmp, sizeof htmp) & 0xFFFFFFFFu);
    if (hcrc != f->hdr.header_crc) {
        AQ_WARN("aqt: header CRC mismatch (corrupt file?)");
    }
    // parse common metadata
    if (f->meta_json && f->meta_json[0] == '{') {
        char *arch = aqt_meta_get_str(f->meta_json, "arch");
        if (arch) { snprintf(f->arch, sizeof f->arch, "%s", arch); aq_free(arch); }
        f->n_layer     = (int)aqt_meta_get_int(f->meta_json, "n_layer", 0);
        f->n_head      = (int)aqt_meta_get_int(f->meta_json, "n_head", 0);
        f->n_kv_head   = (int)aqt_meta_get_int(f->meta_json, "n_kv_head", f->n_head);
        f->n_embd      = (int)aqt_meta_get_int(f->meta_json, "n_embd", 0);
        f->vocab       = (int)aqt_meta_get_int(f->meta_json, "vocab", 0);
        f->block_size  = (int)aqt_meta_get_int(f->meta_json, "block_size", 0);
        f->meta_ok = (f->n_layer > 0 && f->n_embd > 0 && f->vocab > 0);
    }
    return 0;
}

void aqt_close(aqt_file *f) {
    aq_mmap_close(&f->map);
    memset(f, 0, sizeof *f);
}

const char *aqt_tensor_name(aqt_file *f, int idx) {
    if (idx < 0 || idx >= (int)f->hdr.n_tensors) return NULL;
    return f->entries[idx].name;
}

int aqt_tensor_count(aqt_file *f) { return (int)f->hdr.n_tensors; }

const void *aqt_raw_bytes(aqt_file *f, const char *name, aq_tensor_entry *out_entry) {
    for (uint32_t i = 0; i < f->hdr.n_tensors; i++) {
        if (strcmp(f->entries[i].name, name) == 0) {
            if (out_entry) *out_entry = f->entries[i];
            return (uint8_t *)f->map.addr + f->entries[i].offset;
        }
    }
    return NULL;
}

aq_tensor *aqt_read_tensor(aqt_file *f, const char *name, aq_device *dev) {
    aq_tensor_entry e;
    const void *raw = aqt_raw_bytes(f, name, &e);
    if (!raw) return NULL;
    int64_t shape[4];
    int rank = e.rank;
    for (int i = 0; i < rank; i++) shape[i] = e.dim[i];
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= shape[i];
    aq_tensor *t = aq_t_create(dev, rank, shape);
    switch ((aq_qtype)e.qtype) {
    case AQ_QTYPE_F32:
        memcpy(t->data, raw, (size_t)n * 4);
        break;
    case AQ_QTYPE_F16: {
        const uint16_t *h = (const uint16_t *)raw;
        for (int64_t i = 0; i < n; i++) t->data[i] = aq_f16_to_f32(h[i]);
        break;
    }
    case AQ_QTYPE_Q8_0:
        aq_dequantize_q8_0(raw, t->data, (size_t)n);
        break;
    case AQ_QTYPE_I32: {
        const int32_t *iv = (const int32_t *)raw;
        for (int64_t i = 0; i < n; i++) t->data[i] = (float)iv[i];
        break;
    }
    default:
        aq_t_free(t);
        return NULL;
    }
    // verify per-tensor CRC (cheap: one pass over the block)
    if (aq_crc64(raw, e.nbytes) != e.crc) {
        AQ_WARN("aqt: CRC mismatch on tensor '%s' — data may be corrupt", name);
    }
    return t;
}

int aqt_verify(aqt_file *f, char *errbuf, size_t errlen) {
    for (uint32_t i = 0; i < f->hdr.n_tensors; i++) {
        aq_tensor_entry *e = &f->entries[i];
        const uint8_t *p = (const uint8_t *)f->map.addr + e->offset;
        if (e->offset + e->nbytes > f->map.size) {
            if (errbuf) snprintf(errbuf, errlen, "tensor '%s' out of file bounds", e->name);
            return -1;
        }
        if (aq_crc64(p, e->nbytes) != e->crc) {
            if (errbuf) snprintf(errbuf, errlen, "tensor '%s' CRC mismatch", e->name);
            return -1;
        }
    }
    return 0;
}

void aqt_inspect_print(aqt_file *f, FILE *out, int verbose) {
    size_t total_data = 0, total_logical = 0;
    fprintf(out, "AQT file v%u — %u tensors, file size %s\n",
            f->hdr.version, f->hdr.n_tensors, aq_fmt_bytes(f->map.size));
    if (f->meta_json) fprintf(out, "metadata: %s\n", f->meta_json);
    fprintf(out, "%-34s %-6s %-30s %10s %10s\n", "TENSOR", "TYPE", "SHAPE", "BYTES", "CRC-OK");
    static const char *qtn[] = {"f32", "f16", "q8_0", "i32", "i64"};
    for (uint32_t i = 0; i < f->hdr.n_tensors; i++) {
        aq_tensor_entry *e = &f->entries[i];
        char shapebuf[64] = "";
        int64_t n = 1;
        for (int d = 0; d < e->rank; d++) {
            char one[16];
            snprintf(one, sizeof one, "%s%u", d ? "x" : "", e->dim[d]);
            strncat(shapebuf, one, sizeof shapebuf - strlen(shapebuf) - 1);
            n *= e->dim[d];
        }
        int crc_ok = 0;
        if (e->offset + e->nbytes <= f->map.size)
            crc_ok = aq_crc64((uint8_t *)f->map.addr + e->offset, e->nbytes) == e->crc;
        fprintf(out, "%-34s %-6s %-30s %10llu %10s\n",
                e->name, qtn[e->qtype % 5], shapebuf,
                (unsigned long long)e->nbytes, crc_ok ? "yes" : "NO");
        total_data += e->nbytes;
        total_logical += (size_t)n * (e->qtype == AQ_QTYPE_F32 ? 4 : e->qtype == AQ_QTYPE_F16 ? 2 : e->qtype == AQ_QTYPE_Q8_0 ? 1 : 4);
    }
    fprintf(out, "total stored: %s\n", aq_fmt_bytes(total_data));
    if (verbose && total_logical > 0)
        fprintf(out, "approx logical f32 size: %s (%.1f%% of f32)\n",
                aq_fmt_bytes(total_logical), 100.0 * (double)total_data / (double)total_logical);
}

// ------------------------------------------------------ tiny JSON metadata
// We control both writer and reader, so a scanner (not a full parser) is
// fine: top-level flat object of "key": number / "key": "string" / bool.
// For tokenizer vocab we use an array of strings under "vocab" — see the
// tokenizer module, which stores its pieces in tensor blocks instead.

static const char *json_find_key(const char *json, const char *key) {
    if (!json) return NULL;
    size_t klen = strlen(key);
    const char *p = json;
    while ((p = strstr(p, key)) != NULL) {
        // must be preceded by '"' and followed by '"'
        if (p > json && p[-1] == '"' && p[klen] == '"') {
            // find the colon after the closing quote
            const char *q = p + klen + 1;
            while (*q == ' ' || *q == '\t') q++;
            if (*q == ':') return q + 1;
        }
        p += 1;
    }
    return NULL;
}

char *aqt_meta_get_str(const char *json, const char *key) {
    const char *v = json_find_key(json, key);
    if (!v) return NULL;
    while (*v == ' ' || *v == '\t') v++;
    if (*v != '"') return NULL;
    v++;
    aq_sb sb; aq_sb_init(&sb);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            switch (v[1]) {
            case 'n': aq_sb_add(&sb, "\n", 1); break;
            case 't': aq_sb_add(&sb, "\t", 1); break;
            case 'r': aq_sb_add(&sb, "\r", 1); break;
            case '"': aq_sb_add(&sb, "\"", 1); break;
            case '\\': aq_sb_add(&sb, "\\", 1); break;
            case 'u': {
                // \uXXXX — encode as UTF-8 (BMP only)
                unsigned cp = 0;
                for (int i = 2; i <= 5; i++) {
                    char c = v[i];
                    cp <<= 4;
                    if (c >= '0' && c <= '9') cp |= (unsigned)(c - '0');
                    else if (c >= 'a' && c <= 'f') cp |= (unsigned)(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') cp |= (unsigned)(c - 'A' + 10);
                    else break;
                }
                char u8[5];
                int ul = 0;
                if (cp < 0x80) { u8[0] = (char)cp; ul = 1; }
                else if (cp < 0x800) {
                    u8[0] = (char)(0xC0 | (cp >> 6)); u8[1] = (char)(0x80 | (cp & 0x3F)); ul = 2;
                } else {
                    u8[0] = (char)(0xE0 | (cp >> 12)); u8[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    u8[2] = (char)(0x80 | (cp & 0x3F)); ul = 3;
                }
                aq_sb_add(&sb, u8, (size_t)ul);
                v += 6;
                continue;
            }
            default: aq_sb_add(&sb, v + 1, 1); break;
            }
            v += 2;
        } else {
            aq_sb_add(&sb, v, 1);
            v++;
        }
    }
    const char *c = aq_sb_cstr(&sb);
    if (!c || !sb.len) { aq_sb_free(&sb); return NULL; }
    // transfer ownership of the string builder buffer
    char *out = sb.buf;
    return out;
}

int64_t aqt_meta_get_int(const char *json, const char *key, int64_t def) {
    const char *v = json_find_key(json, key);
    if (!v) return def;
    while (*v == ' ' || *v == '\t') v++;
    return strtoll(v, NULL, 10);
}

char *aqt_meta_set(const char *json, const char *key, const char *value) {
    // Replace or append "key": value in a flat top-level object.
    // `value` must already be JSON-encoded (quoted if a string).
    aq_sb sb; aq_sb_init(&sb);
    const char *found = json_find_key(json, key);
    if (found) {
        // copy up to the key's opening quote
        const char *kq = found - 1;
        while (kq > json && *kq != '"') kq--;   // back up to opening quote of key
        aq_sb_add(&sb, json, (size_t)(kq - json));
        aq_sb_addf(&sb, "\"%s\": %s", key, value);
        // skip the old value: scan to the next , or }
        while (*found == ' ') found++;
        int in_str = 0;
        while (*found) {
            if (!in_str && (*found == ',' || *found == '}')) break;
            if (*found == '"') in_str = !in_str;
            found++;
        }
        if (*found == ',') { aq_sb_add(&sb, ",", 1); aq_sb_add(&sb, found + 1, strlen(found + 1)); }
        else if (*found == '}') { aq_sb_add(&sb, "", 0); aq_sb_add(&sb, found, strlen(found)); }
    } else {
        // append before the closing brace
        size_t len = strlen(json);
        if (len == 0 || json[len - 1] != '}') {
            aq_sb_addf(&sb, "{\"%s\": %s}", key, value);
        } else {
            aq_sb_add(&sb, json, len - 1);
            if (len > 2) aq_sb_add(&sb, ", ", 2);
            aq_sb_addf(&sb, "\"%s\": %s}", key, value);
        }
    }
    return sb.buf;
}
