#include "ds4_expert_fp4_gpu.h"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <json-c/json.h>
#include <time.h>

static uint64_t bench_ns_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t g_bench_xfer_h2d_ns;
static uint64_t g_bench_xfer_d2h_ns;
static uint64_t g_bench_quant_ns;
static uint64_t g_bench_gemm_ns;
static uint64_t g_bench_convert_ns;
static uint64_t g_bench_cache_hit_ns;
static uint64_t g_bench_cache_miss_ns;
static int g_bench_cache_hits;
static int g_bench_cache_misses;
static uint64_t g_bench_total_ns;
static int g_bench_calls;

static inline size_t fp4_weight_bytes(int rows, int cols) {
    return (size_t)rows * (cols / 2);
}

static inline size_t fp4_scale_bytes(int rows, int cols) {
    return (size_t)rows * (cols / DS4_EXPERT_FP4_BLOCK);
}

static size_t get_available_ram_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    size_t avail = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        size_t val;
        if (sscanf(line, "MemAvailable: %zu kB", &val) == 1) {
            avail = val / 1024;
            break;
        }
    }
    fclose(f);
    return avail;
}

static size_t get_total_ram_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    size_t total = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        size_t val;
        if (sscanf(line, "MemTotal: %zu kB", &val) == 1) {
            total = val / 1024;
            break;
        }
    }
    fclose(f);
    return total;
}

static size_t get_available_vram_mb(void) {
    size_t free_vram = 0, total_vram = 0;
    cudaError_t err = cudaMemGetInfo(&free_vram, &total_vram);
    if (err != cudaSuccess) return 0;
    return free_vram / (1024 * 1024);
}

static size_t get_total_vram_mb(void) {
    size_t free_vram = 0, total_vram = 0;
    cudaError_t err = cudaMemGetInfo(&free_vram, &total_vram);
    if (err != cudaSuccess) return 0;
    return total_vram / (1024 * 1024);
}

static size_t per_expert_bytes(void) {
    return fp4_weight_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K) +
           fp4_scale_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K) +
           fp4_weight_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K) +
           fp4_scale_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K) +
           fp4_weight_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K) +
           fp4_scale_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K);
}

static int auto_gpu_cache_capacity(int total_experts) {
    size_t vram_total = get_total_vram_mb();
    size_t vram_avail = get_available_vram_mb();
    if (vram_total == 0) return 512;
    size_t vram_reserve_mb = 4096;
    if (vram_total > 32768) vram_reserve_mb = 6144;
    size_t usable_mb = 0;
    if (vram_avail > vram_reserve_mb) {
        usable_mb = vram_avail - vram_reserve_mb;
    } else if (vram_total > vram_reserve_mb + 2048) {
        usable_mb = vram_total - vram_reserve_mb - 2048;
    } else {
        usable_mb = 2048;
    }
    size_t per_mb = per_expert_bytes() / (1024 * 1024);
    if (per_mb == 0) per_mb = 1;
    int cap = (int)(usable_mb / per_mb);
    if (cap < 64) cap = 64;
    if (cap > total_experts) cap = total_experts;
    return cap;
}

static int auto_cpu_cache_capacity(int total_experts) {
    size_t ram_total = get_total_ram_mb();
    size_t ram_avail = get_available_ram_mb();
    if (ram_total == 0) return 2048;
    size_t ram_reserve_mb = 8192;
    if (ram_total > 65536) ram_reserve_mb = 16384;
    if (ram_total > 131072) ram_reserve_mb = 24576;
    size_t usable_mb = 0;
    if (ram_avail > ram_reserve_mb) {
        usable_mb = ram_avail - ram_reserve_mb;
    } else if (ram_total > ram_reserve_mb + 4096) {
        usable_mb = (ram_total - ram_reserve_mb) * 2 / 3;
    } else {
        usable_mb = 4096;
    }
    size_t per_mb = per_expert_bytes() / (1024 * 1024);
    if (per_mb == 0) per_mb = 1;
    int cap = (int)(usable_mb / per_mb);
    if (cap < 256) cap = 256;
    if (cap > total_experts) cap = total_experts;
    return cap;
}

static int gpu_cache_insert(ds4_expert_official_ctx *ctx, int layer, int expert);

typedef struct { char shard[256]; } shard_entry;

typedef void (*ds4_fp4_gemm_fn)(const void *a, const void *b, void *c,
                                const void *scales_a, const void *scales_b,
                                int64_t M, int64_t N, int64_t K);
typedef void (*ds4_act_quant_fn)(void *x, void *y, void *s,
                                  int64_t M, int64_t N, int block_size);

static bool mmap_shard(ds4_mmap_shard *s, const char *path) {
    strncpy(s->path, path, sizeof(s->path) - 1);
    s->fd = open(path, O_RDONLY);
    if (s->fd < 0) return false;
    struct stat st;
    if (fstat(s->fd, &st) != 0) { close(s->fd); s->fd = -1; return false; }
    s->map_size = (uint64_t)st.st_size;
    s->map = (const uint8_t *)mmap(NULL, (size_t)s->map_size, PROT_READ, MAP_PRIVATE, s->fd, 0);
    if (s->map == MAP_FAILED) { close(s->fd); s->fd = -1; return false; }
    return true;
}

static void unmap_shard(ds4_mmap_shard *s) {
    if (s->map && s->map != MAP_FAILED) munmap((void *)s->map, (size_t)s->map_size);
    if (s->fd >= 0) close(s->fd);
    s->map = NULL; s->fd = -1;
}

static int find_or_add_shard(const char *shard_name,
                              shard_entry **unique_shards, int *n_unique, int *cap) {
    for (int s = 0; s < *n_unique; s++) {
        if (strcmp((*unique_shards)[s].shard, shard_name) == 0) return s;
    }
    if (*n_unique >= *cap) {
        *cap = *cap * 2 + 16;
        *unique_shards = (shard_entry *)realloc(*unique_shards, (size_t)*cap * sizeof(shard_entry));
    }
    int idx = *n_unique;
    strncpy((*unique_shards)[idx].shard, shard_name, 255);
    (*unique_shards)[idx].shard[255] = '\0';
    (*n_unique)++;
    return idx;
}

static inline uint16_t f32_to_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    u = (u + 0x8000) & 0xFFFF0000u;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4);
    return f;
}

static const uint8_t *mmap_ptr(ds4_expert_official_ctx *ctx, const ds4_expert_loc *loc) {
    if (!loc->weight_bytes || loc->shard_idx < 0 || loc->shard_idx >= ctx->n_shards) return NULL;
    return ctx->shards[loc->shard_idx].map;
}

static int gpu_cache_find(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int total = ctx->n_layers * ctx->n_experts;
    if (layer < 0 || layer >= ctx->n_layers || expert < 0 || expert >= ctx->n_experts) return -1;
    int key = layer * ctx->n_experts + expert;
    if (key >= total) return -1;
    int slot = ctx->gpu_cache_map[key];
    if (slot >= 0 && slot < ctx->gpu_cache_size && ctx->gpu_cache[slot].valid &&
        ctx->gpu_cache[slot].layer == layer && ctx->gpu_cache[slot].expert == expert) {
        return slot;
    }
    return -1;
}

static int gpu_cache_evict_lfu(ds4_expert_official_ctx *ctx) {
    uint64_t min_freq = UINT64_MAX;
    int min_idx = -1;
    for (int i = 0; i < ctx->gpu_cache_size; i++) {
        if (ctx->gpu_cache[i].valid && ctx->gpu_cache[i].freq < min_freq) {
            min_freq = ctx->gpu_cache[i].freq;
            min_idx = i;
        }
    }
    if (min_idx < 0) return -1;
    ds4_expert_gpu_cache_entry *e = &ctx->gpu_cache[min_idx];
    int key = e->layer * ctx->n_experts + e->expert;
    ctx->gpu_cache_map[key] = -1;
    e->valid = false;
    return min_idx;
}

static void cpu_cache_free_entry(ds4_expert_cpu_cache_entry *e) {
    free(e->gate_weight); e->gate_weight = NULL;
    free(e->gate_scale); e->gate_scale = NULL;
    free(e->up_weight); e->up_weight = NULL;
    free(e->up_scale); e->up_scale = NULL;
    free(e->down_weight); e->down_weight = NULL;
    free(e->down_scale); e->down_scale = NULL;
    e->valid = false;
    e->layer = -1;
    e->expert = -1;
}

static int cpu_cache_find(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int total = ctx->n_layers * ctx->n_experts;
    if (layer < 0 || layer >= ctx->n_layers || expert < 0 || expert >= ctx->n_experts) return -1;
    int key = layer * ctx->n_experts + expert;
    if (key >= total) return -1;
    int slot = ctx->cpu_cache_map[key];
    if (slot >= 0 && slot < ctx->cpu_cache_size && ctx->cpu_cache[slot].valid &&
        ctx->cpu_cache[slot].layer == layer && ctx->cpu_cache[slot].expert == expert) {
        return slot;
    }
    return -1;
}

static int cpu_cache_evict_lfu(ds4_expert_official_ctx *ctx) {
    uint64_t min_freq = UINT64_MAX;
    int min_idx = -1;
    for (int i = 0; i < ctx->cpu_cache_size; i++) {
        if (ctx->cpu_cache[i].valid && ctx->cpu_cache[i].freq < min_freq) {
            min_freq = ctx->cpu_cache[i].freq;
            min_idx = i;
        }
    }
    if (min_idx < 0) return -1;
    ds4_expert_cpu_cache_entry *e = &ctx->cpu_cache[min_idx];
    int key = e->layer * ctx->n_experts + e->expert;
    ctx->cpu_cache_map[key] = -1;
    cpu_cache_free_entry(e);
    return min_idx;
}

static int cpu_cache_insert(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int slot;
    if (ctx->cpu_cache_size < ctx->cpu_cache_capacity) {
        slot = ctx->cpu_cache_size;
        ctx->cpu_cache_size++;
    } else {
        slot = cpu_cache_evict_lfu(ctx);
        if (slot < 0) return -1;
    }

    int idx = layer * ctx->n_experts + expert;
    ds4_expert_layer_experts *le = &ctx->layers[idx];
    const uint8_t *base = mmap_ptr(ctx, &le->gate);
    if (!base) return -1;

    ds4_expert_cpu_cache_entry *e = &ctx->cpu_cache[slot];

    size_t gate_fp4 = fp4_weight_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K);
    size_t gate_sc = fp4_scale_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K);
    size_t up_fp4 = fp4_weight_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K);
    size_t up_sc = fp4_scale_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K);
    size_t down_fp4 = fp4_weight_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K);
    size_t down_sc = fp4_scale_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K);

    e->gate_weight = (uint8_t *)malloc(gate_fp4);
    e->gate_scale = (uint8_t *)malloc(gate_sc);
    e->up_weight = (uint8_t *)malloc(up_fp4);
    e->up_scale = (uint8_t *)malloc(up_sc);
    e->down_weight = (uint8_t *)malloc(down_fp4);
    e->down_scale = (uint8_t *)malloc(down_sc);

    if (!e->gate_weight || !e->gate_scale || !e->up_weight || !e->up_scale ||
        !e->down_weight || !e->down_scale) {
        cpu_cache_free_entry(e);
        return -1;
    }

    const uint8_t *gate_base = mmap_ptr(ctx, &le->gate);
    const uint8_t *up_base = mmap_ptr(ctx, &le->up);
    const uint8_t *down_base = mmap_ptr(ctx, &le->down);

    if (le->gate.weight_bytes) memcpy(e->gate_weight, gate_base + le->gate.weight_offset, le->gate.weight_bytes);
    if (le->gate.scale_bytes) memcpy(e->gate_scale, gate_base + le->gate.scale_offset, le->gate.scale_bytes);
    if (le->up.weight_bytes) memcpy(e->up_weight, up_base + le->up.weight_offset, le->up.weight_bytes);
    if (le->up.scale_bytes) memcpy(e->up_scale, up_base + le->up.scale_offset, le->up.scale_bytes);
    if (le->down.weight_bytes) memcpy(e->down_weight, down_base + le->down.weight_offset, le->down.weight_bytes);
    if (le->down.scale_bytes) memcpy(e->down_scale, down_base + le->down.scale_offset, le->down.scale_bytes);

    e->layer = layer;
    e->expert = expert;
    e->freq = 1;
    e->valid = true;
    ctx->cpu_cache_map[idx] = slot;
    return slot;
}

static ds4_expert_cpu_cache_entry *cpu_cache_get(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int slot = cpu_cache_find(ctx, layer, expert);
    if (slot >= 0) {
        ctx->cpu_cache[slot].freq++;
        ctx->cpu_cache_hits++;
        return &ctx->cpu_cache[slot];
    }
    ctx->cpu_cache_misses++;
    slot = cpu_cache_insert(ctx, layer, expert);
    if (slot < 0) return NULL;
    return &ctx->cpu_cache[slot];
}

typedef struct {
    int layer;
    int expert;
    uint64_t freq;
} ds4_cache_record;

static int cache_record_cmp_freq_desc(const void *a, const void *b) {
    const ds4_cache_record *ra = (const ds4_cache_record *)a;
    const ds4_cache_record *rb = (const ds4_cache_record *)b;
    if (rb->freq > ra->freq) return 1;
    if (rb->freq < ra->freq) return -1;
    return 0;
}

static void cache_idx_path(const char *model_dir, char *out, size_t out_size) {
    const char *idx_dir = getenv("DS4_CACHE_IDX_DIR");
    if (idx_dir && idx_dir[0]) {
        snprintf(out, out_size, "%s/.ds4_expert_cache_idx", idx_dir);
    } else {
        snprintf(out, out_size, "%s/.ds4_expert_cache_idx", model_dir);
    }
}

static void cache_save_to_disk(ds4_expert_official_ctx *ctx) {
    char path[1024];
    cache_idx_path(ctx->model_dir, path, sizeof(path));

    int max_records = ctx->gpu_cache_size + ctx->cpu_cache_size;
    if (max_records <= 0) return;

    ds4_cache_record *records = (ds4_cache_record *)malloc((size_t)max_records * sizeof(ds4_cache_record));
    if (!records) return;

    int n = 0;
    uint64_t *freq_map = (uint64_t *)calloc((size_t)ctx->n_layers * ctx->n_experts, sizeof(uint64_t));
    if (!freq_map) { free(records); return; }

    for (int i = 0; i < ctx->gpu_cache_size; i++) {
        if (ctx->gpu_cache[i].valid) {
            int key = ctx->gpu_cache[i].layer * ctx->n_experts + ctx->gpu_cache[i].expert;
            if (key >= 0 && key < ctx->n_layers * ctx->n_experts) {
                if (ctx->gpu_cache[i].freq > freq_map[key])
                    freq_map[key] = ctx->gpu_cache[i].freq;
            }
        }
    }
    for (int i = 0; i < ctx->cpu_cache_size; i++) {
        if (ctx->cpu_cache[i].valid) {
            int key = ctx->cpu_cache[i].layer * ctx->n_experts + ctx->cpu_cache[i].expert;
            if (key >= 0 && key < ctx->n_layers * ctx->n_experts) {
                if (ctx->cpu_cache[i].freq > freq_map[key])
                    freq_map[key] = ctx->cpu_cache[i].freq;
            }
        }
    }

    for (int il = 0; il < ctx->n_layers; il++) {
        for (int ie = 0; ie < ctx->n_experts; ie++) {
            int key = il * ctx->n_experts + ie;
            if (freq_map[key] > 0) {
                records[n].layer = il;
                records[n].expert = ie;
                records[n].freq = freq_map[key];
                n++;
            }
        }
    }
    free(freq_map);

    if (n == 0) { free(records); return; }

    qsort(records, (size_t)n, sizeof(ds4_cache_record), cache_record_cmp_freq_desc);

    FILE *f = fopen(path, "wb");
    if (!f) { free(records); return; }

    const char magic[9] = "DS4FP4C1";
    uint32_t version = 1;
    uint32_t count = (uint32_t)n;

    fwrite(magic, 1, 8, f);
    fwrite(&version, sizeof(uint32_t), 1, f);
    fwrite(&count, sizeof(uint32_t), 1, f);

    for (int i = 0; i < n; i++) {
        fwrite(&records[i].layer, sizeof(int32_t), 1, f);
        fwrite(&records[i].expert, sizeof(int32_t), 1, f);
        fwrite(&records[i].freq, sizeof(uint64_t), 1, f);
    }

    fclose(f);
    free(records);
    fprintf(stderr, "ds4: official: saved %d cache records to %s\n", n, path);
}

static int cache_load_from_disk(ds4_expert_official_ctx *ctx) {
    char path[1024];
    cache_idx_path(ctx->model_dir, path, sizeof(path));

    FILE *f = fopen(path, "rb");
    if (!f) return 0;

    char magic[8] = {0};
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "DS4FP4C1", 8) != 0) {
        fclose(f); return 0;
    }

    uint32_t version = 0;
    if (fread(&version, sizeof(uint32_t), 1, f) != 1 || version != 1) {
        fclose(f); return 0;
    }

    uint32_t count = 0;
    if (fread(&count, sizeof(uint32_t), 1, f) != 1) {
        fclose(f); return 0;
    }

    ds4_cache_record *records = (ds4_cache_record *)malloc((size_t)count * sizeof(ds4_cache_record));
    if (!records) { fclose(f); return 0; }

    for (uint32_t i = 0; i < count; i++) {
        if (fread(&records[i].layer, sizeof(int32_t), 1, f) != 1 ||
            fread(&records[i].expert, sizeof(int32_t), 1, f) != 1 ||
            fread(&records[i].freq, sizeof(uint64_t), 1, f) != 1) {
            count = i;
            break;
        }
    }
    fclose(f);

    int cpu_loaded = 0;
    int gpu_loaded = 0;
    int cpu_limit = ctx->cpu_cache_capacity;
    int gpu_limit = ctx->gpu_cache_capacity;

    for (uint32_t i = 0; i < count; i++) {
        int il = records[i].layer;
        int ie = records[i].expert;
        if (il < 0 || il >= ctx->n_layers || ie < 0 || ie >= ctx->n_experts) continue;

        if (cpu_loaded < cpu_limit) {
            int slot = cpu_cache_find(ctx, il, ie);
            if (slot < 0) {
                slot = cpu_cache_insert(ctx, il, ie);
                if (slot >= 0) {
                    ctx->cpu_cache[slot].freq = records[i].freq;
                    cpu_loaded++;
                }
            }
        }

        if (gpu_loaded < gpu_limit) {
            int slot = gpu_cache_find(ctx, il, ie);
            if (slot < 0) {
                slot = gpu_cache_insert(ctx, il, ie);
                if (slot >= 0) {
                    ctx->gpu_cache[slot].freq = records[i].freq;
                    gpu_loaded++;
                }
            }
        }

        if (cpu_loaded >= cpu_limit && gpu_loaded >= gpu_limit) break;
    }

    free(records);
    fprintf(stderr, "ds4: official: loaded %d cache records from %s (cpu=%d, gpu=%d preloaded)\n",
            count, path, cpu_loaded, gpu_loaded);
    return cpu_loaded + gpu_loaded;
}

static void upload_from_cpu_cache(ds4_expert_gpu_cache_entry *ge,
                                   ds4_expert_cpu_cache_entry *ce) {
    if (ce->gate_weight && ge->d_gate_weight)
        cudaMemcpy(ge->d_gate_weight, ce->gate_weight,
                   fp4_weight_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K), cudaMemcpyHostToDevice);
    if (ce->gate_scale && ge->d_gate_scale)
        cudaMemcpy(ge->d_gate_scale, ce->gate_scale,
                   fp4_scale_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K), cudaMemcpyHostToDevice);
    if (ce->up_weight && ge->d_up_weight)
        cudaMemcpy(ge->d_up_weight, ce->up_weight,
                   fp4_weight_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K), cudaMemcpyHostToDevice);
    if (ce->up_scale && ge->d_up_scale)
        cudaMemcpy(ge->d_up_scale, ce->up_scale,
                   fp4_scale_bytes(DS4_EXPERT_UP_N, DS4_EXPERT_UP_K), cudaMemcpyHostToDevice);
    if (ce->down_weight && ge->d_down_weight)
        cudaMemcpy(ge->d_down_weight, ce->down_weight,
                   fp4_weight_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K), cudaMemcpyHostToDevice);
    if (ce->down_scale && ge->d_down_scale)
        cudaMemcpy(ge->d_down_scale, ce->down_scale,
                   fp4_scale_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K), cudaMemcpyHostToDevice);
}

static int gpu_cache_insert(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int slot;
    if (ctx->gpu_cache_size < ctx->gpu_cache_capacity) {
        slot = ctx->gpu_cache_size;
        ctx->gpu_cache_size++;
    } else {
        slot = gpu_cache_evict_lfu(ctx);
        if (slot < 0) return -1;
    }

    ds4_expert_gpu_cache_entry *e = &ctx->gpu_cache[slot];

    if (!e->d_gate_weight) {
        size_t gate_up_fp4 = fp4_weight_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K);
        size_t gate_up_sc = fp4_scale_bytes(DS4_EXPERT_GATE_N, DS4_EXPERT_GATE_K);
        size_t down_fp4 = fp4_weight_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K);
        size_t down_sc = fp4_scale_bytes(DS4_EXPERT_DOWN_N, DS4_EXPERT_DOWN_K);
        cudaMalloc(&e->d_gate_weight, gate_up_fp4);
        cudaMalloc(&e->d_gate_scale, gate_up_sc);
        cudaMalloc(&e->d_up_weight, gate_up_fp4);
        cudaMalloc(&e->d_up_scale, gate_up_sc);
        cudaMalloc(&e->d_down_weight, down_fp4);
        cudaMalloc(&e->d_down_scale, down_sc);
    }

    ds4_expert_cpu_cache_entry *ce = cpu_cache_get(ctx, layer, expert);
    if (ce) {
        upload_from_cpu_cache(e, ce);
    }

    e->layer = layer;
    e->expert = expert;
    e->freq = 1;
    e->valid = true;
    int idx = layer * ctx->n_experts + expert;
    ctx->gpu_cache_map[idx] = slot;
    return slot;
}

static ds4_expert_gpu_cache_entry *gpu_cache_get(ds4_expert_official_ctx *ctx, int layer, int expert) {
    int slot = gpu_cache_find(ctx, layer, expert);
    if (slot >= 0) {
        ctx->gpu_cache[slot].freq++;
        ctx->gpu_cache_hits++;
        return &ctx->gpu_cache[slot];
    }
    ctx->gpu_cache_misses++;
    slot = gpu_cache_insert(ctx, layer, expert);
    if (slot < 0) return NULL;
    return &ctx->gpu_cache[slot];
}

bool ds4_expert_official_init(ds4_expert_official_ctx *ctx, const char *model_dir,
                               void *fp4_gemm_gate, void *fp4_gemm_up, void *fp4_gemm_down,
                               void *act_quant) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->fp4_gemm_gate_fn = fp4_gemm_gate;
    ctx->fp4_gemm_up_fn = fp4_gemm_up;
    ctx->fp4_gemm_down_fn = fp4_gemm_down;
    ctx->act_quant_fn = act_quant;

    if (!fp4_gemm_gate || !fp4_gemm_up || !fp4_gemm_down || !act_quant) {
        fprintf(stderr, "ds4: official: missing kernel functions\n");
        return false;
    }

    strncpy(ctx->model_dir, model_dir, sizeof(ctx->model_dir) - 1);
    ctx->model_dir[sizeof(ctx->model_dir) - 1] = '\0';

    ctx->n_layers = 44;
    ctx->n_experts = 256;
    ctx->layers = (ds4_expert_layer_experts *)calloc(
        (size_t)ctx->n_layers * ctx->n_experts, sizeof(ds4_expert_layer_experts));
    if (!ctx->layers) return false;

    int total = ctx->n_layers * ctx->n_experts;
    size_t per_mb = per_expert_bytes() / (1024 * 1024);
    if (per_mb == 0) per_mb = 1;

    size_t vram_total = get_total_vram_mb();
    size_t vram_avail = get_available_vram_mb();
    size_t ram_total = get_total_ram_mb();
    size_t ram_avail = get_available_ram_mb();

    fprintf(stderr, "ds4: official: system resources: RAM %.1fGB (avail %.1fGB), VRAM %.1fGB (avail %.1fGB)\n",
            ram_total / 1024.0, ram_avail / 1024.0, vram_total / 1024.0, vram_avail / 1024.0);

    const char *gpu_cap_env = getenv("DS4_EXPERT_CACHE_SIZE");
    if (gpu_cap_env && gpu_cap_env[0]) {
        ctx->gpu_cache_capacity = atoi(gpu_cap_env);
        fprintf(stderr, "ds4: official: gpu_cache manually set to %d (env DS4_EXPERT_CACHE_SIZE)\n",
                ctx->gpu_cache_capacity);
    } else {
        ctx->gpu_cache_capacity = auto_gpu_cache_capacity(total);
        fprintf(stderr, "ds4: official: gpu_cache auto-configured to %d (~%zuMB)\n",
                ctx->gpu_cache_capacity, ctx->gpu_cache_capacity * per_mb);
    }
    if (ctx->gpu_cache_capacity < 1) ctx->gpu_cache_capacity = 1;
    if (ctx->gpu_cache_capacity > total) ctx->gpu_cache_capacity = total;

    size_t gpu_cache_need_mb = (size_t)ctx->gpu_cache_capacity * per_mb;
    if (gpu_cache_need_mb > vram_avail && gpu_cache_need_mb > vram_total * 3 / 4) {
        fprintf(stderr, "ds4: official: WARNING gpu_cache %d experts needs %zuMB but only %zuMB VRAM available "
                "(total %zuMB). Consider reducing DS4_EXPERT_CACHE_SIZE.\n",
                ctx->gpu_cache_capacity, gpu_cache_need_mb, vram_avail, vram_total);
    }

    const char *cpu_cap_env = getenv("DS4_EXPERT_CPU_CACHE_SIZE");
    if (cpu_cap_env && cpu_cap_env[0]) {
        ctx->cpu_cache_capacity = atoi(cpu_cap_env);
        fprintf(stderr, "ds4: official: cpu_cache manually set to %d (env DS4_EXPERT_CPU_CACHE_SIZE)\n",
                ctx->cpu_cache_capacity);
    } else {
        ctx->cpu_cache_capacity = auto_cpu_cache_capacity(total);
        fprintf(stderr, "ds4: official: cpu_cache auto-configured to %d (~%zuMB, %.1fGB)\n",
                ctx->cpu_cache_capacity, ctx->cpu_cache_capacity * per_mb,
                ctx->cpu_cache_capacity * per_mb / 1024.0);
    }
    if (ctx->cpu_cache_capacity < 0) ctx->cpu_cache_capacity = 0;
    if (ctx->cpu_cache_capacity > total) ctx->cpu_cache_capacity = total;

    size_t cpu_cache_need_mb = (size_t)ctx->cpu_cache_capacity * per_mb;
    if (cpu_cache_need_mb > ram_avail && cpu_cache_need_mb > ram_total * 3 / 4) {
        fprintf(stderr, "ds4: official: WARNING cpu_cache %d experts needs %zuMB but only %zuMB RAM available "
                "(total %zuMB). Consider reducing DS4_EXPERT_CPU_CACHE_SIZE.\n",
                ctx->cpu_cache_capacity, cpu_cache_need_mb, ram_avail, ram_total);
    }

    ctx->gpu_cache = (ds4_expert_gpu_cache_entry *)calloc(
        (size_t)ctx->gpu_cache_capacity, sizeof(ds4_expert_gpu_cache_entry));
    ctx->gpu_cache_map = (int *)malloc((size_t)total * sizeof(int));
    for (int i = 0; i < total; i++) ctx->gpu_cache_map[i] = -1;
    ctx->gpu_cache_size = 0;
    ctx->gpu_cache_hits = 0;
    ctx->gpu_cache_misses = 0;

    ctx->cpu_cache = (ds4_expert_cpu_cache_entry *)calloc(
        (size_t)ctx->cpu_cache_capacity, sizeof(ds4_expert_cpu_cache_entry));
    ctx->cpu_cache_map = (int *)malloc((size_t)total * sizeof(int));
    for (int i = 0; i < total; i++) ctx->cpu_cache_map[i] = -1;
    ctx->cpu_cache_size = 0;
    ctx->cpu_cache_hits = 0;
    ctx->cpu_cache_misses = 0;

    for (int i = 0; i < ctx->cpu_cache_capacity; i++) {
        ctx->cpu_cache[i].layer = -1;
        ctx->cpu_cache[i].expert = -1;
    }

    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    FILE *f = fopen(idx_path, "r");
    if (!f) { fprintf(stderr, "ds4: official: cannot open %s\n", idx_path); return false; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *json_buf = (char *)malloc(fsize + 1);
    if (fread(json_buf, 1, fsize, f) != (size_t)fsize) { fclose(f); free(json_buf); return false; }
    json_buf[fsize] = '\0';
    fclose(f);

    json_object *root = json_tokener_parse(json_buf);
    free(json_buf);
    if (!root) { fprintf(stderr, "ds4: official: json parse failed\n"); return false; }

    json_object *wm = NULL;
    json_object_object_get_ex(root, "weight_map", &wm);
    if (!wm) { json_object_put(root); return false; }

    shard_entry *unique_shards = NULL;
    int n_unique = 0, shard_cap = 0;
    for (int il = 0; il < ctx->n_layers; il++) {
        for (int ie = 0; ie < ctx->n_experts; ie++) {
            const char *wtypes[] = {"w1", "w3", "w2"};
            for (int w = 0; w < 3; w++) {
                char wkey[256];
                snprintf(wkey, sizeof(wkey), "layers.%d.ffn.experts.%d.%s.weight", il, ie, wtypes[w]);
                json_object *val = json_object_object_get(wm, wkey);
                if (!val) continue;
                const char *shard_name = json_object_get_string(val);
                if (!shard_name) continue;
                find_or_add_shard(shard_name, &unique_shards, &n_unique, &shard_cap);
            }
        }
    }

    ctx->shards = (ds4_mmap_shard *)calloc(n_unique, sizeof(ds4_mmap_shard));
    ctx->n_shards = n_unique;
    for (int s = 0; s < n_unique; s++) {
        char full_path[1024];
        snprintf(full_path, sizeof(full_path), "%s/%s", model_dir, unique_shards[s].shard);
        if (!mmap_shard(&ctx->shards[s], full_path)) {
            fprintf(stderr, "ds4: official: failed to mmap %s\n", full_path);
        }
    }

    fprintf(stderr, "ds4: official: mmap'd %d shards, building expert index...\n", n_unique);

    for (int s = 0; s < n_unique; s++) {
        if (!ctx->shards[s].map) continue;
        const uint8_t *map = ctx->shards[s].map;
        uint64_t map_size = ctx->shards[s].map_size;
        if (map_size < 8) continue;
        uint64_t hdr_size;
        memcpy(&hdr_size, map, 8);
        if (hdr_size > map_size - 8) continue;
        char *hdr_json = (char *)malloc((size_t)hdr_size + 1);
        memcpy(hdr_json, map + 8, (size_t)hdr_size);
        hdr_json[hdr_size] = '\0';
        json_object *shard_hdr = json_tokener_parse(hdr_json);
        free(hdr_json);
        if (!shard_hdr) continue;
        json_object_object_foreach(shard_hdr, key, val) {
            if (strncmp(key, "layers.", 7) != 0) continue;
            if (strstr(key, ".ffn.experts.") == NULL) continue;
            bool is_weight = strstr(key, ".weight") != NULL;
            bool is_scale = strstr(key, ".scale") != NULL;
            if (!is_weight && !is_scale) continue;
            int il = -1, ie = -1;
            char wtype[16] = {0};
            if (sscanf(key, "layers.%d.ffn.experts.%d.%15s", &il, &ie, wtype) != 3) continue;
            if (il < 0 || il >= ctx->n_layers || ie < 0 || ie >= ctx->n_experts) continue;
            int w_idx = -1;
            if (strncmp(wtype, "w1", 2) == 0) w_idx = 0;
            else if (strncmp(wtype, "w3", 2) == 0) w_idx = 1;
            else if (strncmp(wtype, "w2", 2) == 0) w_idx = 2;
            if (w_idx < 0) continue;
            json_object *do_arr = json_object_object_get(val, "data_offsets");
            if (!do_arr || json_object_array_length(do_arr) < 2) continue;
            uint64_t off0 = (uint64_t)json_object_get_int64(json_object_array_get_idx(do_arr, 0));
            uint64_t off1 = (uint64_t)json_object_get_int64(json_object_array_get_idx(do_arr, 1));
            int eidx = il * ctx->n_experts + ie;
            ds4_expert_loc *loc = NULL;
            if (w_idx == 0) loc = &ctx->layers[eidx].gate;
            else if (w_idx == 1) loc = &ctx->layers[eidx].up;
            else loc = &ctx->layers[eidx].down;
            loc->shard_idx = s;
            if (is_weight) {
                loc->weight_offset = 8 + hdr_size + off0;
                loc->weight_bytes = off1 - off0;
            } else {
                loc->scale_offset = 8 + hdr_size + off0;
                loc->scale_bytes = off1 - off0;
            }
        }
        json_object_put(shard_hdr);
    }

    json_object_put(root);
    free(unique_shards);

    cudaError_t err;
    err = cudaMalloc(&ctx->d_act_fp8, DS4_EXPERT_GATE_K);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_act_scale, DS4_EXPERT_GATE_K / DS4_EXPERT_ACT_BLOCK);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_output_bf16, DS4_EXPERT_DOWN_N * sizeof(uint16_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_x_bf16, DS4_EXPERT_GATE_K * sizeof(uint16_t));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_mid_bf16, DS4_EXPERT_DOWN_K * sizeof(uint16_t));
    if (err != cudaSuccess) goto fail;

    cudaMallocHost(&ctx->h_x_bf16, DS4_EXPERT_GATE_K * sizeof(uint16_t));
    cudaMallocHost(&ctx->h_y_bf16, DS4_EXPERT_DOWN_N * sizeof(uint16_t));

    cache_load_from_disk(ctx);

    ctx->initialized = true;
    fprintf(stderr, "ds4: official: expert FP4 GEMM initialized "
            "(%d layers, %d experts, %d shards, "
            "gpu_cache=%d(~%zuMB), cpu_cache=%d(~%zuMB, %.1fGB))\n",
            ctx->n_layers, ctx->n_experts, ctx->n_shards,
            ctx->gpu_cache_capacity, (size_t)ctx->gpu_cache_capacity * per_mb,
            ctx->cpu_cache_capacity, (size_t)ctx->cpu_cache_capacity * per_mb,
            (size_t)ctx->cpu_cache_capacity * per_mb / 1024.0);
    return true;
fail:
    fprintf(stderr, "ds4: official: GPU alloc failed: %s\n", cudaGetErrorString(err));
    return false;
}

void ds4_expert_official_cleanup(ds4_expert_official_ctx *ctx) {
    if (ctx->initialized && ctx->model_dir[0]) {
        cache_save_to_disk(ctx);
    }

    if (ctx->gpu_cache) {
        for (int i = 0; i < ctx->gpu_cache_size; i++) {
            ds4_expert_gpu_cache_entry *e = &ctx->gpu_cache[i];
            if (e->d_gate_weight) cudaFree(e->d_gate_weight);
            if (e->d_gate_scale) cudaFree(e->d_gate_scale);
            if (e->d_up_weight) cudaFree(e->d_up_weight);
            if (e->d_up_scale) cudaFree(e->d_up_scale);
            if (e->d_down_weight) cudaFree(e->d_down_weight);
            if (e->d_down_scale) cudaFree(e->d_down_scale);
        }
        free(ctx->gpu_cache);
    }
    if (ctx->gpu_cache_map) free(ctx->gpu_cache_map);

    if (ctx->cpu_cache) {
        for (int i = 0; i < ctx->cpu_cache_size; i++) {
            if (ctx->cpu_cache[i].valid) {
                cpu_cache_free_entry(&ctx->cpu_cache[i]);
            }
        }
        free(ctx->cpu_cache);
    }
    if (ctx->cpu_cache_map) free(ctx->cpu_cache_map);

    if (ctx->d_act_fp8) cudaFree(ctx->d_act_fp8);
    if (ctx->d_act_scale) cudaFree(ctx->d_act_scale);
    if (ctx->d_output_bf16) cudaFree(ctx->d_output_bf16);
    if (ctx->d_x_bf16) cudaFree(ctx->d_x_bf16);
    if (ctx->d_mid_bf16) cudaFree(ctx->d_mid_bf16);
    if (ctx->h_x_bf16) cudaFreeHost(ctx->h_x_bf16);
    if (ctx->h_y_bf16) cudaFreeHost(ctx->h_y_bf16);
    for (int s = 0; s < ctx->n_shards; s++) unmap_shard(&ctx->shards[s]);
    free(ctx->shards);
    free(ctx->layers);

    if (ctx->gpu_cache_hits + ctx->gpu_cache_misses > 0) {
        fprintf(stderr, "ds4: official: gpu_cache hits=%llu misses=%llu hit_rate=%.1f%%\n",
                (unsigned long long)ctx->gpu_cache_hits, (unsigned long long)ctx->gpu_cache_misses,
                100.0 * ctx->gpu_cache_hits / (ctx->gpu_cache_hits + ctx->gpu_cache_misses));
    }
    if (ctx->cpu_cache_hits + ctx->cpu_cache_misses > 0) {
        fprintf(stderr, "ds4: official: cpu_cache hits=%llu misses=%llu hit_rate=%.1f%%\n",
                (unsigned long long)ctx->cpu_cache_hits, (unsigned long long)ctx->cpu_cache_misses,
                100.0 * ctx->cpu_cache_hits / (ctx->cpu_cache_hits + ctx->cpu_cache_misses));
    }
    if (g_bench_calls > 0) {
        double total_ms = g_bench_total_ns / 1e6;
        double per_call_us = (g_bench_total_ns / (double)g_bench_calls) / 1e3;
        fprintf(stderr, "ds4: official: perf breakdown (%d calls, %.1fms total, %.1fus/call):\n",
                g_bench_calls, total_ms, per_call_us);
        fprintf(stderr, "  cache_hit:    %6.1fms (%5.1f%%, %d hits, %.1fus/hit)\n",
                g_bench_cache_hit_ns / 1e6, 100.0 * g_bench_cache_hit_ns / g_bench_total_ns,
                g_bench_cache_hits, (g_bench_cache_hit_ns / (double)g_bench_cache_hits) / 1e3);
        if (g_bench_cache_misses > 0)
            fprintf(stderr, "  cache_miss:   %6.1fms (%5.1f%%, %d misses, %.1fus/miss)\n",
                    g_bench_cache_miss_ns / 1e6, 100.0 * g_bench_cache_miss_ns / g_bench_total_ns,
                    g_bench_cache_misses, (g_bench_cache_miss_ns / (double)g_bench_cache_misses) / 1e3);
        fprintf(stderr, "  f32<>bf16:    %6.1fms (%5.1f%%)\n",
                g_bench_convert_ns / 1e6, 100.0 * g_bench_convert_ns / g_bench_total_ns);
        fprintf(stderr, "  H→D xfer:    %6.1fms (%5.1f%%)\n",
                g_bench_xfer_h2d_ns / 1e6, 100.0 * g_bench_xfer_h2d_ns / g_bench_total_ns);
        fprintf(stderr, "  D→H xfer:    %6.1fms (%5.1f%%)\n",
                g_bench_xfer_d2h_ns / 1e6, 100.0 * g_bench_xfer_d2h_ns / g_bench_total_ns);
        fprintf(stderr, "  act_quant:   %6.1fms (%5.1f%%)\n",
                g_bench_quant_ns / 1e6, 100.0 * g_bench_quant_ns / g_bench_total_ns);
        fprintf(stderr, "  fp4_gemm:    %6.1fms (%5.1f%%)\n",
                g_bench_gemm_ns / 1e6, 100.0 * g_bench_gemm_ns / g_bench_total_ns);
    }

    memset(ctx, 0, sizeof(*ctx));
}

void ds4_expert_official_gate_up(
    ds4_expert_official_ctx *ctx,
    float *gate_out, float *up_out,
    const float *x, int in_dim,
    int layer, int expert_id) {
    if (!ctx->initialized || layer >= ctx->n_layers || expert_id >= ctx->n_experts) return;

    uint64_t t0 = bench_ns_now();

    uint64_t t1 = bench_ns_now();
    ds4_expert_gpu_cache_entry *ce = gpu_cache_get(ctx, layer, expert_id);
    uint64_t t2 = bench_ns_now();
    if (ce) {
        g_bench_cache_hit_ns += t2 - t1;
        g_bench_cache_hits++;
    } else {
        g_bench_cache_miss_ns += t2 - t1;
        g_bench_cache_misses++;
        return;
    }

    for (int i = 0; i < in_dim; i++) ctx->h_x_bf16[i] = f32_to_bf16(x[i]);
    uint64_t t3 = bench_ns_now();
    g_bench_convert_ns += t3 - t2;

    cudaMemcpy(ctx->d_x_bf16, ctx->h_x_bf16, (size_t)in_dim * sizeof(uint16_t), cudaMemcpyHostToDevice);
    uint64_t t4 = bench_ns_now();
    g_bench_xfer_h2d_ns += t4 - t3;

    ds4_act_quant_fn aq = (ds4_act_quant_fn)ctx->act_quant_fn;
    aq(ctx->d_x_bf16, ctx->d_act_fp8, ctx->d_act_scale, 1, (int64_t)in_dim, DS4_EXPERT_ACT_BLOCK);
    uint64_t t5 = bench_ns_now();
    g_bench_quant_ns += t5 - t4;

    ds4_fp4_gemm_fn gemm_gate = (ds4_fp4_gemm_fn)ctx->fp4_gemm_gate_fn;
    ds4_fp4_gemm_fn gemm_up = (ds4_fp4_gemm_fn)ctx->fp4_gemm_up_fn;

    gemm_gate(ctx->d_act_fp8, ce->d_gate_weight, ctx->d_output_bf16,
              ctx->d_act_scale, ce->d_gate_scale, 1, DS4_EXPERT_GATE_N, in_dim);
    uint64_t t6 = bench_ns_now();
    g_bench_gemm_ns += t6 - t5;

    cudaMemcpy(ctx->h_y_bf16, ctx->d_output_bf16, DS4_EXPERT_GATE_N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    uint64_t t7 = bench_ns_now();
    g_bench_xfer_d2h_ns += t7 - t6;

    for (int i = 0; i < DS4_EXPERT_GATE_N; i++) gate_out[i] = bf16_to_f32(ctx->h_y_bf16[i]);
    uint64_t t8 = bench_ns_now();
    g_bench_convert_ns += t8 - t7;

    gemm_up(ctx->d_act_fp8, ce->d_up_weight, ctx->d_output_bf16,
            ctx->d_act_scale, ce->d_up_scale, 1, DS4_EXPERT_UP_N, in_dim);
    uint64_t t9 = bench_ns_now();
    g_bench_gemm_ns += t9 - t8;

    cudaMemcpy(ctx->h_y_bf16, ctx->d_output_bf16, DS4_EXPERT_UP_N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    uint64_t t10 = bench_ns_now();
    g_bench_xfer_d2h_ns += t10 - t9;

    for (int i = 0; i < DS4_EXPERT_UP_N; i++) up_out[i] = bf16_to_f32(ctx->h_y_bf16[i]);
    uint64_t t11 = bench_ns_now();
    g_bench_convert_ns += t11 - t10;

    g_bench_total_ns += t11 - t0;
    g_bench_calls++;
}

void ds4_expert_official_down(
    ds4_expert_official_ctx *ctx,
    float *down_out,
    const float *x, int in_dim,
    int layer, int expert_id) {
    if (!ctx->initialized || layer >= ctx->n_layers || expert_id >= ctx->n_experts) return;

    uint64_t t0 = bench_ns_now();

    uint64_t t1 = bench_ns_now();
    ds4_expert_gpu_cache_entry *ce = gpu_cache_get(ctx, layer, expert_id);
    uint64_t t2 = bench_ns_now();
    if (ce) {
        g_bench_cache_hit_ns += t2 - t1;
        g_bench_cache_hits++;
    } else {
        g_bench_cache_miss_ns += t2 - t1;
        g_bench_cache_misses++;
        return;
    }

    for (int i = 0; i < in_dim; i++) ctx->h_x_bf16[i] = f32_to_bf16(x[i]);
    uint64_t t3 = bench_ns_now();
    g_bench_convert_ns += t3 - t2;

    cudaMemcpy(ctx->d_mid_bf16, ctx->h_x_bf16, (size_t)in_dim * sizeof(uint16_t), cudaMemcpyHostToDevice);
    uint64_t t4 = bench_ns_now();
    g_bench_xfer_h2d_ns += t4 - t3;

    ds4_act_quant_fn aq = (ds4_act_quant_fn)ctx->act_quant_fn;
    aq(ctx->d_mid_bf16, ctx->d_act_fp8, ctx->d_act_scale, 1, (int64_t)in_dim, DS4_EXPERT_ACT_BLOCK);
    uint64_t t5 = bench_ns_now();
    g_bench_quant_ns += t5 - t4;

    ds4_fp4_gemm_fn gemm_down = (ds4_fp4_gemm_fn)ctx->fp4_gemm_down_fn;
    gemm_down(ctx->d_act_fp8, ce->d_down_weight, ctx->d_output_bf16,
              ctx->d_act_scale, ce->d_down_scale, 1, DS4_EXPERT_DOWN_N, in_dim);
    uint64_t t6 = bench_ns_now();
    g_bench_gemm_ns += t6 - t5;

    cudaMemcpy(ctx->h_y_bf16, ctx->d_output_bf16, DS4_EXPERT_DOWN_N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    uint64_t t7 = bench_ns_now();
    g_bench_xfer_d2h_ns += t7 - t6;

    for (int i = 0; i < DS4_EXPERT_DOWN_N; i++) down_out[i] = bf16_to_f32(ctx->h_y_bf16[i]);
    uint64_t t8 = bench_ns_now();
    g_bench_convert_ns += t8 - t7;

    g_bench_total_ns += t8 - t0;
    g_bench_calls++;
}
