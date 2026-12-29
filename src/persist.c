/* Saving an HNSW index to disk and loading it back with mmap.
 *
 * File layout (all integers little-endian, as written by x86/ARM):
 *   header (vs_file_header, 136 bytes)
 *   vectors      n * dim float32
 *   levels       n int32
 *   links0       n * (M0 + 1) int32          [count, id, id, ...] per node
 *   upper_index  n int64                     offset into upper (in int32s), -1 if level 0
 *   upper        sum(level * (M + 1)) int32  levels 1..L of each node, back to back
 *   deleted      n uint8                     1 = deleted (format version 2, Day 5)
 * Every section starts at a 64-byte-aligned offset, so the mapped arrays are aligned. */
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "hnsw_internal.h"

#define VS_MAGIC "VSHNSW01"
#define VS_FORMAT_VERSION 2
#define ALIGN 64

_Static_assert(sizeof(int) == sizeof(int32_t), "levels are stored as int32");

typedef struct {
    char magic[8];
    uint64_t version, dim, metric, M, M0, ef_construction, n;
    int64_t entry_point, max_level;
    uint64_t off_vectors, off_levels, off_links0, off_upper_index, off_upper;
    uint64_t upper_len;        /* number of int32s in the upper section */
    uint64_t file_size;        /* total bytes, to catch truncated files */
    uint64_t off_deleted;      /* version 2: one byte per node */
} vs_file_header;

static uint64_t align_up(uint64_t x) { return (x + ALIGN - 1) / ALIGN * ALIGN; }

/* Write zero bytes until the file position reaches off. */
static int pad_to(FILE *f, uint64_t off) {
    long pos = ftell(f);
    if (pos < 0 || (uint64_t)pos > off) return -1;
    static const char zeros[ALIGN] = {0};
    uint64_t gap = off - (uint64_t)pos;
    return gap && fwrite(zeros, 1, gap, f) != gap ? -1 : 0;
}

/* fwrite that accepts count == 0 with a NULL pointer (an empty index has no arrays). */
static int write_all(const void *ptr, size_t size, size_t count, FILE *f) {
    return count == 0 || fwrite(ptr, size, count, f) == count;
}

static int save_locked(const vs_hnsw *h, const char *path);

int vs_hnsw_save(const vs_hnsw *h, const char *path) {
    if (!h || !path) return -1;
    /* Read lock: searches may continue while saving, adds and deletes wait. */
    pthread_rwlock_rdlock((pthread_rwlock_t *)&h->lock);
    int rc = save_locked(h, path);
    pthread_rwlock_unlock((pthread_rwlock_t *)&h->lock);
    return rc;
}

static int save_locked(const vs_hnsw *h, const char *path) {
    uint64_t n = h->n, upper_len = 0;
    for (uint64_t i = 0; i < n; i++) upper_len += (uint64_t)h->levels[i] * (uint64_t)(h->M + 1);

    vs_file_header hd = {0};
    memcpy(hd.magic, VS_MAGIC, 8);
    hd.version = VS_FORMAT_VERSION;
    hd.dim = (uint64_t)h->dim;
    hd.metric = (uint64_t)h->metric;
    hd.M = (uint64_t)h->M;
    hd.M0 = (uint64_t)h->M0;
    hd.ef_construction = (uint64_t)h->ef_construction;
    hd.n = n;
    hd.entry_point = h->entry_point;
    hd.max_level = h->max_level;
    hd.off_vectors = align_up(sizeof hd);
    hd.off_levels = align_up(hd.off_vectors + n * hd.dim * sizeof(float));
    hd.off_links0 = align_up(hd.off_levels + n * sizeof(int32_t));
    hd.off_upper_index = align_up(hd.off_links0 + n * (hd.M0 + 1) * sizeof(int32_t));
    hd.off_upper = align_up(hd.off_upper_index + n * sizeof(int64_t));
    hd.upper_len = upper_len;
    hd.off_deleted = align_up(hd.off_upper + upper_len * sizeof(int32_t));
    hd.file_size = hd.off_deleted + n;

    /* Write next to the target, then rename: readers see the old file or the new one, never half. */
    size_t plen = strlen(path);
    char *tmp = malloc(plen + 5);
    if (!tmp) return -1;
    memcpy(tmp, path, plen);
    memcpy(tmp + plen, ".tmp", 5);

    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); return -1; }
    int ok = fwrite(&hd, sizeof hd, 1, f) == 1;
    ok = ok && pad_to(f, hd.off_vectors) == 0
            && write_all(h->vectors, sizeof(float), n * hd.dim, f);
    ok = ok && pad_to(f, hd.off_levels) == 0
            && write_all(h->levels, sizeof(int32_t), n, f);
    ok = ok && pad_to(f, hd.off_links0) == 0
            && write_all(h->links0, sizeof(int32_t), n * (hd.M0 + 1), f);
    ok = ok && pad_to(f, hd.off_upper_index) == 0;
    int64_t at = 0;
    for (uint64_t i = 0; ok && i < n; i++) {
        int64_t idx = h->levels[i] > 0 ? at : -1;
        ok = fwrite(&idx, sizeof idx, 1, f) == 1;
        at += (int64_t)h->levels[i] * (h->M + 1);
    }
    ok = ok && pad_to(f, hd.off_upper) == 0;
    for (uint64_t i = 0; ok && i < n; i++) {
        size_t cnt = (size_t)h->levels[i] * (size_t)(h->M + 1);
        if (cnt) ok = fwrite(h->upper[i], sizeof(int32_t), cnt, f) == cnt;
    }
    ok = ok && pad_to(f, hd.off_deleted) == 0 && write_all(h->deleted, 1, n, f);
    ok = ok && fflush(f) == 0 && fsync(fileno(f)) == 0;   /* on disk before the rename */
    ok = (fclose(f) == 0) && ok;
    if (ok) ok = rename(tmp, path) == 0;
    if (!ok) remove(tmp);
    free(tmp);
    return ok ? 0 : -1;
}

/* off + len must fit inside a file of size `size`, without integer overflow. */
static int fits(uint64_t off, uint64_t len, uint64_t size) {
    return off <= size && len <= size - off;
}

vs_hnsw *vs_hnsw_load(const char *path) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(vs_file_header)) { close(fd); return NULL; }
    uint64_t size = (uint64_t)st.st_size;
    void *base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);                                    /* the mapping stays valid after close */
    if (base == MAP_FAILED) return NULL;

    /* Never trust a file: check every number before using it as a size or an offset. */
    const vs_file_header *hd = base;
    const char *b = base;
    int ok = memcmp(hd->magic, VS_MAGIC, 8) == 0 && hd->version == VS_FORMAT_VERSION
          && hd->file_size == size
          && hd->dim > 0 && hd->dim <= 65536
          && (hd->metric == VS_L2 || hd->metric == VS_COSINE)
          && hd->M >= 2 && hd->M <= 1024 && hd->M0 == 2 * hd->M
          && hd->n <= (uint64_t)INT32_MAX
          && (hd->n == 0 ? hd->entry_point == -1 : (hd->entry_point >= 0 && (uint64_t)hd->entry_point < hd->n))
          && hd->max_level >= -1 && hd->max_level < 64;
    uint64_t n = ok ? hd->n : 0;
    ok = ok && fits(hd->off_vectors, n * hd->dim * sizeof(float), size)
            && fits(hd->off_levels, n * sizeof(int32_t), size)
            && fits(hd->off_links0, n * (hd->M0 + 1) * sizeof(int32_t), size)
            && fits(hd->off_upper_index, n * sizeof(int64_t), size)
            && fits(hd->off_upper, hd->upper_len * sizeof(int32_t), size)
            && fits(hd->off_deleted, n, size)
            && hd->off_vectors % ALIGN == 0 && hd->off_levels % ALIGN == 0
            && hd->off_links0 % ALIGN == 0 && hd->off_upper_index % ALIGN == 0
            && hd->off_upper % ALIGN == 0;

    vs_hnsw *h = ok ? calloc(1, sizeof *h) : NULL;
    if (h) {
        vs_lock_init(&h->lock);
        h->upper = n ? calloc(n, sizeof(int32_t *)) : NULL;
    }
    if (!h || (n && !h->upper)) {
        if (h) { pthread_rwlock_destroy(&h->lock); free(h); }
        munmap(base, size);
        return NULL;
    }

    h->dim = (int)hd->dim;
    h->metric = (vs_metric)hd->metric;
    h->M = (int)hd->M;
    h->M0 = (int)hd->M0;
    h->ef_construction = (int)hd->ef_construction;
    h->n = h->cap = n;
    h->entry_point = hd->entry_point;
    h->max_level = (int)hd->max_level;
    h->vectors = (float *)(b + hd->off_vectors);
    h->levels = (int *)(b + hd->off_levels);
    h->links0 = (int32_t *)(b + hd->off_links0);
    h->deleted = (uint8_t *)(b + hd->off_deleted);
    for (uint64_t i = 0; ok && i < n; i++) {
        if (h->deleted[i] > 1) ok = 0;            /* flags must be exactly 0 or 1 */
        h->n_deleted += h->deleted[i];
    }
    h->mapped = 1;
    h->map_base = base;
    h->map_len = size;

    /* Rebuild the per-node pointers into the upper section, checking each block fits. */
    const int64_t *uidx = (const int64_t *)(b + hd->off_upper_index);
    int32_t *upper = (int32_t *)(b + hd->off_upper);
    for (uint64_t i = 0; ok && i < n; i++) {
        int L = h->levels[i];
        if (L < 0 || L > h->max_level) { ok = 0; break; }
        if (L == 0) { ok = uidx[i] == -1; continue; }
        uint64_t need = (uint64_t)L * (uint64_t)(h->M + 1);
        ok = uidx[i] >= 0 && (uint64_t)uidx[i] <= hd->upper_len && need <= hd->upper_len - (uint64_t)uidx[i];
        if (ok) h->upper[i] = upper + uidx[i];
    }
    /* Finally check the graph itself: counts in range, ids valid, no self or duplicate links. */
    if (!ok || (n && (h->levels[h->entry_point] != h->max_level || vs_hnsw_check(h) != 0))) {
        vs_hnsw_free(h);                          /* unmaps and frees the pointer table */
        return NULL;
    }
    return h;
}
