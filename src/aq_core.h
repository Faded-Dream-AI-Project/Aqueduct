// aq_core.h — Aqueduct foundation: allocation with budget accounting,
// logging, timing, mmap, dynamic arrays, string builder, tiny JSON writer.
// Everything here is plain C99 + POSIX. No external dependencies.
#ifndef AQ_CORE_H
#define AQ_CORE_H

// Expose POSIX APIs (timespec, mmap, localtime_r) to every consumer of this
// header, regardless of their own feature macros.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------- versions
#define AQ_VERSION      "0.1.0"
#define AQ_GIT_BRANCH   "main"

// ------------------------------------------------------------------- utils
#define AQ_MIN(a,b) ((a) < (b) ? (a) : (b))
#define AQ_MAX(a,b) ((a) > (b) ? (a) : (b))
#define AQ_CLAMP(x,lo,hi) AQ_MAX(lo, AQ_MIN(hi, (x)))
#define AQ_ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define AQ_UNUSED(x) (void)(x)

// Die with a formatted message. Used for programming errors / OOM only.
void aq_die(const char *fmt, ...);

// Install SIGSEGV/SIGABRT handler printing a backtrace (used by tests).
void aq_crash_handler_install(void);

// ------------------------------------------------------------------ timing
typedef struct { struct timespec t0; } aq_timer;
void        aq_timer_start(aq_timer *t);
double      aq_timer_sec(const aq_timer *t);      // elapsed seconds
uint64_t    aq_timer_ms(const aq_timer *t);       // elapsed milliseconds
uint64_t    aq_utc_ms(void);                      // wall clock, for logs
const char *aq_eta_str(double seconds);           // "3h12m05s" style, static buf

// ----------------------------------------------------------------- logging
// Level filter via env AQUEDUCT_LOG (debug|info|warn|error), default info.
typedef enum { AQ_LOG_DEBUG = 0, AQ_LOG_INFO, AQ_LOG_WARN, AQ_LOG_ERROR } aq_log_level;
void aq_log(aq_log_level lvl, const char *file, int line, const char *fmt, ...);
void aq_log_level_set(aq_log_level lvl);
aq_log_level aq_log_level_from_env(void);

#define AQ_DEBUG(fmt, ...) aq_log(AQ_LOG_DEBUG, __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define AQ_INFO(fmt,  ...) aq_log(AQ_LOG_INFO,  __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define AQ_WARN(fmt,  ...) aq_log(AQ_LOG_WARN,  __FILE__, __LINE__, fmt, ##__VA_ARGS__)
#define AQ_ERROR(fmt, ...) aq_log(AQ_LOG_ERROR, __FILE__, __LINE__, fmt, ##__VA_ARGS__)

// -------------------------------------------------------- memory accounting
// Every significant allocation in Aqueduct goes through aq_alloc/aq_free so
// the layer-streaming engine can see how close it is to the user's budget.
// Small scratch allocs (< AQ_SMALL_LIMIT bytes) bypass accounting but are
// still tracked in a total for diagnostics.
typedef struct {
    uint64_t bytes_live;        // live accounted bytes
    uint64_t bytes_peak;        // high-water mark
    uint64_t small_live;        // live unaccounted (< small limit) bytes
    uint64_t total_allocs;
    uint64_t total_frees;
    uint64_t os_page_size;
} aq_memstats;

void        aq_memstats_init(void);
aq_memstats aq_memstats_get(void);
uint64_t    aq_mem_rss_bytes(void);       // resident set size via /proc
uint64_t    aq_mem_page_size(void);

// Aligned allocation (32B: enough for AVX in any ymm config).
// AQUEDUCT_DEBUG_MEM=1 fills freed/alloc'd memory with poison patterns and
// checks canaries on free to catch use-after-free / overflow in tests.
void *aq_alloc(size_t nmemb, size_t size);
void *aq_alloc_dirty(size_t nmemb, size_t size);  // no zeroing, for speed
void *aq_reallocf(void *p, size_t nmemb, size_t size); // frees on failure
void  aq_free(void *p);                            // NULL-safe
// Mark an allocation as "scratch" — excluded from the budget counter but
// still counted in small_live. Use for short-lived temporaries.
void  aq_alloc_mark_scratch(void *p);
char *aq_strdup(const char *s);
char *aq_strndup(const char *s, size_t n);

// -------------------------------------------------------------- file utils
// Read an entire file (binary). Returns malloc'd buffer, sets *out_size.
// Dies only on OOM; returns NULL (with *out_size=0) if the file is missing
// or unreadable (errno set).
void *aq_read_file(const char *path, size_t *out_size);
int   aq_write_file(const char *path, const void *data, size_t size);
int   aq_file_exists(const char *path);
int   aq_mkdir_p(const char *path);        // mkdir -p
int64_t aq_file_size(const char *path);    // -1 on error

// mmap a file read-only. Returns MAP_FAILED-like NULL on error. Always
// page-aligned. Use aq_unmap to release.
typedef struct {
    void   *addr;
    size_t  size;
    int     fd;      // kept open for mmap lifetime (or -1)
} aq_mmap;
int  aq_mmap_open(aq_mmap *m, const char *path);   // 0 on success
void aq_mmap_close(aq_mmap *m);
int  aq_msync_range(void *addr, size_t len);
// Copy-on-write mapping of a file we intend to modify in place regions of.
int  aq_mmap_open_cow(aq_mmap *m, const char *path);

// --------------------------------------------------------------- dyn arrays
#define AQ_DYN_ARR(type) \
    struct { type *data; size_t len, cap; }

#define aq_dyn_push(arr, item) do { \
    if ((arr)->len >= (arr)->cap) { \
        (arr)->cap = (arr)->cap ? (arr)->cap * 2 : 16; \
        (arr)->data = aq_reallocf((arr)->data, (arr)->cap, sizeof(*(arr)->data)); \
    } \
    (arr)->data[(arr)->len++] = (item); \
} while (0)

#define aq_dyn_free(arr) do { aq_free((arr)->data); (arr)->data = NULL; (arr)->len = (arr)->cap = 0; } while (0)

// ------------------------------------------------------------ string builder
typedef struct { char *buf; size_t len, cap; } aq_sb;
void  aq_sb_init(aq_sb *sb);
void  aq_sb_free(aq_sb *sb);
void  aq_sb_addf(aq_sb *sb, const char *fmt, ...);
void  aq_sb_add(aq_sb *sb, const char *s, size_t n);
const char *aq_sb_cstr(aq_sb *sb);   // NUL-terminates, returns internal buf

// ------------------------------------------------------------- tiny bit i/o
// LSB-first bit writer/reader used by q8_0 packing and tokenizer storage.
typedef struct { uint8_t *buf; size_t cap, bytepos; uint32_t acc; int nbits; } aq_bitwr;
void aq_bitwr_init(aq_bitwr *w, uint8_t *buf, size_t cap);
void aq_bitwr_put(aq_bitwr *w, uint32_t bits, int n);   // n <= 24
size_t aq_bitwr_flush(aq_bitwr *w);                      // pad to byte, return bytes

typedef struct { const uint8_t *buf; size_t size, bytepos; uint32_t acc; int nbits; } aq_bitrd;
void    aq_bitrd_init(aq_bitrd *r, const uint8_t *buf, size_t size);
uint32_t aq_bitrd_get(aq_bitrd *r, int n);               // n <= 24

// ------------------------------------------------------------------- crc64
// CRC-64/XZ (ECMA polynomial, reflected) — file/table checksums in .aqt.
uint64_t aq_crc64(const void *data, size_t n);
uint64_t aq_crc64_update(uint64_t crc, const void *data, size_t n);

// ------------------------------------------------------------------- RNG
// xoshiro256** — fast, good quality; seeded from splitmix64. Explicit state
// so runs are reproducible regardless of thread scheduling.
typedef struct { uint64_t s[4]; } aq_rng;
void    aq_rng_seed(aq_rng *r, uint64_t seed);
uint64_t aq_rng_u64(aq_rng *r);
uint32_t aq_rng_u32(aq_rng *r);
double   aq_rng_double(aq_rng *r);            // [0,1)
float    aq_rng_float(aq_rng *r);             // [0,1)
double   aq_rng_normal(aq_rng *r);            // N(0,1), Box-Muller cached
uint32_t aq_rng_below(aq_rng *r, uint32_t n); // unbiased [0,n)
uint64_t aq_rng_seed_from_time(void);

// -------------------------------------------------------------- misc helpers
// Case-insensitive has-prefix / equals for CLI parsing.
int  aq_istarts(const char *s, const char *prefix);
int  aq_ieq(const char *a, const char *b);
// Parse "4G", "512M", "1.5GiB", plain bytes. Returns -1 on error.
int64_t aq_parse_bytes(const char *s);
// Human-readable bytes: "1.50 GiB" (static buffer, 4 rotating).
const char *aq_fmt_bytes(uint64_t bytes);
// Simple monotonic counters exported for the bench command.
void   aq_stat_add(const char *name, double value);
double aq_stat_get(const char *name);
void   aq_stats_reset(void);

#ifdef __cplusplus
}
#endif
#endif // AQ_CORE_H
