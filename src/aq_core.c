// aq_core.c — implementation of the Aqueduct foundation layer.
#define _GNU_SOURCE
#include "aq_core.h"

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <ctype.h>
#include <pthread.h>

// --------------------------------------------------------------------- die
void aq_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "aqueduct: fatal: ");
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    aq_memstats ms = aq_memstats_get();
    fprintf(stderr, "  [mem: live=%.2f MiB peak=%.2f MiB allocs=%llu frees=%llu]\n",
            ms.bytes_live / 1048576.0, ms.bytes_peak / 1048576.0,
            (unsigned long long)ms.total_allocs, (unsigned long long)ms.total_frees);
    exit(EXIT_FAILURE);
}

// ------------------------------------------------------------------ timing
void aq_timer_start(aq_timer *t) { clock_gettime(CLOCK_MONOTONIC, &t->t0); }
double aq_timer_sec(const aq_timer *t) {
    struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - t->t0.tv_sec) + 1e-9 * (double)(now.tv_nsec - t->t0.tv_nsec);
}
uint64_t aq_timer_ms(const aq_timer *t) { return (uint64_t)(aq_timer_sec(t) * 1000.0); }
uint64_t aq_utc_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + ts.tv_nsec / 1000000ULL;
}
const char *aq_eta_str(double seconds) {
    static char bufs[4][32]; static int which;
    char *buf = bufs[which = (which + 1) & 3];
    if (seconds < 0 || !isfinite(seconds)) { snprintf(buf, 32, "--h--m"); return buf; }
    long s = (long)seconds;
    snprintf(buf, 32, "%ldh%02ldm%02lds", s / 3600, (s / 60) % 60, s % 60);
    return buf;
}

// ----------------------------------------------------------------- logging
static aq_log_level g_level = AQ_LOG_INFO;
static const char *lvl_names[] = {"DEBUG", " INFO", " WARN", "ERROR"};

void aq_log_level_set(aq_log_level lvl) { g_level = lvl; }

aq_log_level aq_log_level_from_env(void) {
    const char *e = getenv("AQUEDUCT_LOG");
    if (!e) return AQ_LOG_INFO;
    if (aq_istarts(e, "debug")) return AQ_LOG_DEBUG;
    if (aq_istarts(e, "info"))  return AQ_LOG_INFO;
    if (aq_istarts(e, "warn"))  return AQ_LOG_WARN;
    if (aq_istarts(e, "error")) return AQ_LOG_ERROR;
    return AQ_LOG_INFO;
}

void aq_log(aq_log_level lvl, const char *file, int line, const char *fmt, ...) {
    if (lvl < g_level) return;
    uint64_t now = aq_utc_ms();
    time_t sec = now / 1000;
    struct tm tmv; localtime_r(&sec, &tmv);
    char timebuf[24];
    strftime(timebuf, sizeof timebuf, "%H:%M:%S", &tmv);
    const char *base = strrchr(file, '/');
    base = base ? base + 1 : file;
    fprintf(stderr, "[%s][%s] %s:%d: ", timebuf, lvl_names[lvl], base, line);
    va_list ap; va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

// ------------------------------------------------------------ crash handler
#include <signal.h>
#include <execinfo.h>
static void crash_handler(int sig) {
    void *bt[32];
    int n = backtrace(bt, 32);
    fprintf(stderr, "\n=== CAUGHT SIGNAL %d, backtrace (%d frames) ===\n", sig, n);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}
void aq_crash_handler_install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = crash_handler;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
}

// -------------------------------------------------------- memory accounting
// Layout: [hdr][user data][canary8]. Header stores size + flags.
// AQUEDUCT_DEBUG_MEM=1 poisons on alloc/free and checks canaries on free.

#define AQ_SMALL_LIMIT    (64 * 1024)
#define AQ_CANARY_HI      0xC0FFEE42u
#define AQ_CANARY_LO      0xABAD1DEAu
#define AQ_POISON_FREE    0xDD
#define AQ_POISON_ALLOC   0xCD

typedef struct {
    size_t   size;      // user bytes
    uint32_t flags;     // bit0: scratch
    uint32_t canary;
} aq_alloc_hdr;

static aq_memstats g_ms;
static pthread_mutex_t g_mem_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_debug_mem = -1;

static int debug_mem(void) {
    if (g_debug_mem < 0) {
        const char *e = getenv("AQUEDUCT_DEBUG_MEM");
        g_debug_mem = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_debug_mem;
}

void aq_memstats_init(void) {
    pthread_mutex_lock(&g_mem_mu);
    memset(&g_ms, 0, sizeof g_ms);
    g_ms.os_page_size = aq_mem_page_size();
    pthread_mutex_unlock(&g_mem_mu);
}

aq_memstats aq_memstats_get(void) {
    aq_memstats copy;
    pthread_mutex_lock(&g_mem_mu);
    copy = g_ms;
    pthread_mutex_unlock(&g_mem_mu);
    return copy;
}

uint64_t aq_mem_page_size(void) {
    static uint64_t ps = 0;
    if (!ps) ps = (uint64_t)sysconf(_SC_PAGESIZE);
    return ps;
}

uint64_t aq_mem_rss_bytes(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long long total, resident;
    if (fscanf(f, "%llu %llu", &total, &resident) != 2) { fclose(f); return 0; }
    fclose(f);
    return resident * aq_mem_page_size();
}

static void canary_write(void *user, size_t size) {
    uint32_t hi = AQ_CANARY_HI, lo = AQ_CANARY_LO;
    memcpy((char *)user + size, &hi, 4);
    memcpy((char *)user + size + 4, &lo, 4);
}

static void *alloc_tracked(size_t size, int zero, int scratch) {
    if (size == 0) size = 1;
    size_t overhead = sizeof(aq_alloc_hdr) + 8;
    if (size > SIZE_MAX - overhead) { errno = ENOMEM; return NULL; }
    aq_alloc_hdr *h = (aq_alloc_hdr *)malloc(size + overhead);
    if (!h) {
        aq_die("out of memory allocating %zu bytes "
               "(live=%.1f MiB). Lower --mem-budget, or reduce model size.",
               size, g_ms.bytes_live / 1048576.0);
    }
    void *user = (char *)h + sizeof(aq_alloc_hdr);
    h->size = size;
    h->flags = scratch ? 1 : 0;
    h->canary = AQ_CANARY_HI;
    canary_write(user, size);
    if (zero) memset(user, 0, size);
    else if (debug_mem()) memset(user, AQ_POISON_ALLOC, size);
    pthread_mutex_lock(&g_mem_mu);
    if (scratch) {
        g_ms.small_live += size;
    } else if (size >= AQ_SMALL_LIMIT) {
        g_ms.bytes_live += size;
        if (g_ms.bytes_live > g_ms.bytes_peak) g_ms.bytes_peak = g_ms.bytes_live;
    } else {
        g_ms.small_live += size;
    }
    g_ms.total_allocs++;
    pthread_mutex_unlock(&g_mem_mu);
    return user;
}

void *aq_alloc(size_t nmemb, size_t size) {
    if (nmemb && size > SIZE_MAX / nmemb) { errno = ENOMEM; return NULL; }
    return alloc_tracked(nmemb * size, 1, 0);
}

void *aq_alloc_dirty(size_t nmemb, size_t size) {
    if (nmemb && size > SIZE_MAX / nmemb) { errno = ENOMEM; return NULL; }
    return alloc_tracked(nmemb * size, 0, 0);
}

void *aq_reallocf(void *p, size_t nmemb, size_t size) {
    if (nmemb && size > SIZE_MAX / nmemb) { aq_free(p); errno = ENOMEM; return NULL; }
    size_t bytes = nmemb * size;
    if (!p) return alloc_tracked(bytes ? bytes : 1, 0, 0);
    aq_alloc_hdr *h = (aq_alloc_hdr *)((char *)p - sizeof(aq_alloc_hdr));
    size_t old = h->size;
    if (old >= AQ_SMALL_LIMIT || debug_mem()) {
        // conservative path: alloc-copy-free so accounting stays exact and
        // canaries move with the block
        void *n = alloc_tracked(bytes ? bytes : 1, 0, h->flags & 1);
        memcpy(n, p, AQ_MIN(old, bytes));
        aq_free(p);
        return n;
    }
    aq_alloc_hdr *nh = (aq_alloc_hdr *)realloc(h, bytes + sizeof(aq_alloc_hdr) + 8);
    if (!nh) { aq_free(p); aq_die("out of memory in realloc (%zu bytes)", bytes); }
    nh->size = bytes;
    void *user = (char *)nh + sizeof(aq_alloc_hdr);
    canary_write(user, bytes);
    pthread_mutex_lock(&g_mem_mu);
    g_ms.small_live += bytes; g_ms.small_live -= AQ_MIN(g_ms.small_live, old);
    pthread_mutex_unlock(&g_mem_mu);
    return user;
}

void aq_alloc_mark_scratch(void *p) {
    if (!p) return;
    aq_alloc_hdr *h = (aq_alloc_hdr *)((char *)p - sizeof(aq_alloc_hdr));
    if (h->flags & 1) return;
    pthread_mutex_lock(&g_mem_mu);
    if (h->size >= AQ_SMALL_LIMIT) {
        g_ms.bytes_live -= h->size;
    }
    g_ms.small_live += h->size;
    pthread_mutex_unlock(&g_mem_mu);
    h->flags |= 1;
}

void aq_free(void *p) {
    if (!p) return;
    aq_alloc_hdr *h = (aq_alloc_hdr *)((char *)p - sizeof(aq_alloc_hdr));
    if (h->canary != AQ_CANARY_HI) {
        aq_die("heap corruption: bad header canary (double free or underflow near %p)", p);
    }
    uint32_t hi, lo;
    memcpy(&hi, (char *)p + h->size, 4);
    memcpy(&lo, (char *)p + h->size + 4, 4);
    if (hi != AQ_CANARY_HI || lo != AQ_CANARY_LO) {
        aq_die("heap corruption: overflow past end of %zu-byte allocation at %p", h->size, p);
    }
    pthread_mutex_lock(&g_mem_mu);
    if (h->flags & 1) {
        g_ms.small_live -= AQ_MIN(g_ms.small_live, h->size);
    } else if (h->size >= AQ_SMALL_LIMIT) {
        g_ms.bytes_live -= AQ_MIN(g_ms.bytes_live, h->size);
    } else {
        g_ms.small_live -= AQ_MIN(g_ms.small_live, h->size);
    }
    g_ms.total_frees++;
    pthread_mutex_unlock(&g_mem_mu);
    if (debug_mem()) {
        memset(p, AQ_POISON_FREE, h->size);
        memset(h, AQ_POISON_FREE, sizeof *h);
    }
    free(h);
}

char *aq_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = (char *)aq_alloc(n, 1);
    memcpy(d, s, n);
    return d;
}

char *aq_strndup(const char *s, size_t n) {
    char *d = (char *)aq_alloc(n + 1, 1);
    memcpy(d, s, n);
    d[n] = 0;
    return d;
}

// -------------------------------------------------------------- file utils
void *aq_read_file(const char *path, size_t *out_size) {
    *out_size = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    void *buf = aq_alloc_dirty((size_t)sz ? (size_t)sz : 1, 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        aq_free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

int aq_write_file(const char *path, const void *data, size_t size) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (size && fwrite(data, 1, size, f) != size) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

int aq_file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

int64_t aq_file_size(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

int aq_mkdir_p(const char *path) {
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof tmp) return -1;
    memcpy(tmp, path, n + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

// ------------------------------------------------------------------- mmap
int aq_mmap_open(aq_mmap *m, const char *path) {
    memset(m, 0, sizeof *m);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -1; }
    void *addr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) { close(fd); return -1; }
    m->addr = addr; m->size = (size_t)st.st_size; m->fd = fd;
    return 0;
}

int aq_mmap_open_cow(aq_mmap *m, const char *path) {
    memset(m, 0, sizeof *m);
    int fd = open(path, O_RDWR);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -1; }
    void *addr = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) { close(fd); return -1; }
    m->addr = addr; m->size = (size_t)st.st_size; m->fd = fd;
    return 0;
}

void aq_mmap_close(aq_mmap *m) {
    if (m->addr && m->addr != MAP_FAILED) munmap(m->addr, m->size);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof *m);
}

int aq_msync_range(void *addr, size_t len) {
    return msync(addr, len, MS_SYNC);
}

// ------------------------------------------------------------ string builder
void aq_sb_init(aq_sb *sb) { sb->buf = NULL; sb->len = 0; sb->cap = 0; }
void aq_sb_free(aq_sb *sb) { aq_free(sb->buf); aq_sb_init(sb); }

static void sb_reserve(aq_sb *sb, size_t extra) {
    if (sb->len + extra + 1 <= sb->cap) return;
    size_t cap = sb->cap ? sb->cap : 256;
    while (cap < sb->len + extra + 1) cap *= 2;
    sb->buf = (char *)aq_reallocf(sb->buf, cap, 1);
    sb->cap = cap;
}

void aq_sb_add(aq_sb *sb, const char *s, size_t n) {
    if (!n) return;
    sb_reserve(sb, n);
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = 0;
}

void aq_sb_addf(aq_sb *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return; }
    sb_reserve(sb, (size_t)need);
    vsnprintf(sb->buf + sb->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)need;
}

const char *aq_sb_cstr(aq_sb *sb) {
    if (!sb->buf) { sb_reserve(sb, 1); sb->buf[0] = 0; }
    sb->buf[sb->len] = 0;
    return sb->buf;
}

// ------------------------------------------------------------- tiny bit i/o
void aq_bitwr_init(aq_bitwr *w, uint8_t *buf, size_t cap) {
    w->buf = buf; w->cap = cap; w->bytepos = 0; w->acc = 0; w->nbits = 0;
}
void aq_bitwr_put(aq_bitwr *w, uint32_t bits, int n) {
    w->acc |= (uint32_t)(bits & ((1u << n) - 1u)) << w->nbits;
    w->nbits += n;
    while (w->nbits >= 8) {
        if (w->bytepos < w->cap) w->buf[w->bytepos++] = (uint8_t)(w->acc & 0xFF);
        w->acc >>= 8; w->nbits -= 8;
    }
}
size_t aq_bitwr_flush(aq_bitwr *w) {
    if (w->nbits > 0 && w->bytepos < w->cap)
        w->buf[w->bytepos++] = (uint8_t)(w->acc & 0xFF);
    w->acc = 0; w->nbits = 0;
    return w->bytepos;
}

void aq_bitrd_init(aq_bitrd *r, const uint8_t *buf, size_t size) {
    r->buf = buf; r->size = size; r->bytepos = 0; r->acc = 0; r->nbits = 0;
}
uint32_t aq_bitrd_get(aq_bitrd *r, int n) {
    while (r->nbits < n) {
        uint8_t b = r->bytepos < r->size ? r->buf[r->bytepos++] : 0;
        r->acc |= (uint32_t)b << r->nbits;
        r->nbits += 8;
    }
    uint32_t out = r->acc & ((1u << n) - 1u);
    r->acc >>= n; r->nbits -= n;
    return out;
}

// ------------------------------------------------------------------- crc64
// CRC-64/XZ (ECMA-182 reflected, init 0xFFFF...), table-driven.
static uint64_t crc64_table[256];
static int crc64_ready = 0;

static void crc64_build_table(void) {
    const uint64_t poly = 0xC96C5795D7870F42ULL; // reflected ECMA-182
    for (int i = 0; i < 256; i++) {
        uint64_t crc = (uint64_t)i;
        for (int j = 0; j < 8; j++)
            crc = (crc >> 1) ^ (poly & (0 - (crc & 1)));
        crc64_table[i] = crc;
    }
    crc64_ready = 1;
}

uint64_t aq_crc64_update(uint64_t crc, const void *data, size_t n) {
    if (!crc64_ready) crc64_build_table();
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < n; i++)
        crc = (crc >> 8) ^ crc64_table[(crc ^ p[i]) & 0xFF];
    return ~crc;
}

uint64_t aq_crc64(const void *data, size_t n) {
    return aq_crc64_update(0, data, n);
}

// --------------------------------------------------------------------- RNG
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void aq_rng_seed(aq_rng *r, uint64_t seed) {
    uint64_t sm = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&sm);
    // avoid the all-zero state
    if (!r->s[0] && !r->s[1] && !r->s[2] && !r->s[3]) r->s[0] = 0x9E3779B97F4A7C15ULL;
}

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

uint64_t aq_rng_u64(aq_rng *r) {
    uint64_t *s = r->s;
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

uint32_t aq_rng_u32(aq_rng *r) { return (uint32_t)(aq_rng_u64(r) >> 32); }

double aq_rng_double(aq_rng *r) {
    return (double)(aq_rng_u64(r) >> 11) * 0x1.0p-53;
}
float aq_rng_float(aq_rng *r) {
    return (float)((aq_rng_u64(r) >> 40) * 0x1.0p-24f);
}

double aq_rng_normal(aq_rng *r) {
    // Box–Muller with one cached value
    static __thread double cache;
    static __thread int have;
    if (have) { have = 0; return cache; }
    double u1 = aq_rng_double(r), u2 = aq_rng_double(r);
    if (u1 < 1e-300) u1 = 1e-300;
    double mag = sqrt(-2.0 * log(u1));
    cache = mag * sin(2.0 * M_PI * u2);
    have = 1;
    return mag * cos(2.0 * M_PI * u2);
}

uint32_t aq_rng_below(aq_rng *r, uint32_t n) {
    if (n == 0) return 0;
    // unbiased rejection sampling
    uint64_t limit = (0x100000000ULL / n) * n;
    uint64_t v;
    do { v = aq_rng_u32(r); } while (v >= limit);
    return (uint32_t)(v % n);
}

uint64_t aq_rng_seed_from_time(void) {
    return (uint64_t)aq_utc_ms() ^ ((uint64_t)getpid() << 32);
}

// -------------------------------------------------------------- misc helpers
int aq_istarts(const char *s, const char *prefix) {
    size_t n = strlen(prefix);
    if (strlen(s) < n) return 0;
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)prefix[i])) return 0;
    return 1;
}

int aq_ieq(const char *a, const char *b) {
    if (strlen(a) != strlen(b)) return 0;
    for (; *a; a++, b++)
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    return 1;
}

int64_t aq_parse_bytes(const char *s) {
    if (!s || !*s) return -1;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || v < 0) return -1;
    if (!*end) return (int64_t)v;
    if (aq_istarts(end, "kib")) return (int64_t)(v * 1024);
    if (aq_istarts(end, "mib")) return (int64_t)(v * 1024 * 1024);
    if (aq_istarts(end, "gib")) return (int64_t)(v * 1024.0 * 1024 * 1024);
    if (aq_istarts(end, "tib")) return (int64_t)(v * 1024.0 * 1024 * 1024 * 1024);
    if (tolower((unsigned char)end[0]) == 'k') return (int64_t)(v * 1000);
    if (tolower((unsigned char)end[0]) == 'm') return (int64_t)(v * 1000 * 1000);
    if (tolower((unsigned char)end[0]) == 'g') return (int64_t)(v * 1e9);
    if (tolower((unsigned char)end[0]) == 't') return (int64_t)(v * 1e12);
    return -1;
}

const char *aq_fmt_bytes(uint64_t bytes) {
    static char bufs[4][32]; static int which;
    char *buf = bufs[which = (which + 1) & 3];
    double b = (double)bytes;
    if (b >= 1024.0 * 1024 * 1024 * 1024) snprintf(buf, 32, "%.2f TiB", b / (1024.0 * 1024 * 1024 * 1024));
    else if (b >= 1024.0 * 1024 * 1024)   snprintf(buf, 32, "%.2f GiB", b / (1024.0 * 1024 * 1024));
    else if (b >= 1024.0 * 1024)          snprintf(buf, 32, "%.2f MiB", b / (1024.0 * 1024));
    else if (b >= 1024.0)                 snprintf(buf, 32, "%.2f KiB", b / 1024.0);
    else snprintf(buf, 32, "%llu B", (unsigned long long)bytes);
    return buf;
}

// --------------------------------------------------------------- tiny stats
#define AQ_MAX_STATS 64
typedef struct { char name[32]; double value; } aq_statent;
static aq_statent g_stats[AQ_MAX_STATS];
static int g_nstats;
static pthread_mutex_t g_stat_mu = PTHREAD_MUTEX_INITIALIZER;

void aq_stat_add(const char *name, double value) {
    pthread_mutex_lock(&g_stat_mu);
    for (int i = 0; i < g_nstats; i++) {
        if (strcmp(g_stats[i].name, name) == 0) { g_stats[i].value += value; goto out; }
    }
    if (g_nstats < AQ_MAX_STATS) {
        snprintf(g_stats[g_nstats].name, 32, "%s", name);
        g_stats[g_nstats].value = value;
        g_nstats++;
    }
out:
    pthread_mutex_unlock(&g_stat_mu);
}

double aq_stat_get(const char *name) {
    pthread_mutex_lock(&g_stat_mu);
    double v = 0;
    for (int i = 0; i < g_nstats; i++)
        if (strcmp(g_stats[i].name, name) == 0) { v = g_stats[i].value; break; }
    pthread_mutex_unlock(&g_stat_mu);
    return v;
}

void aq_stats_reset(void) {
    pthread_mutex_lock(&g_stat_mu);
    g_nstats = 0;
    pthread_mutex_unlock(&g_stat_mu);
}
