#ifndef DS4_EXPERT_FP4_GPU_H
#define DS4_EXPERT_FP4_GPU_H

#include <stdbool.h>
#include <stdint.h>

#define DS4_EXPERT_N_EXPERTS  256
#define DS4_EXPERT_GATE_N     2048
#define DS4_EXPERT_GATE_K     4096
#define DS4_EXPERT_UP_N       2048
#define DS4_EXPERT_UP_K       4096
#define DS4_EXPERT_DOWN_N     4096
#define DS4_EXPERT_DOWN_K     2048
#define DS4_EXPERT_FP4_BLOCK  32
#define DS4_EXPERT_ACT_BLOCK  128

#define DS4_EXPERT_GPU_CACHE_MAX   11264
#define DS4_EXPERT_CPU_CACHE_MAX   11264

typedef struct {
    int shard_idx;
    uint64_t weight_offset;
    uint64_t weight_bytes;
    uint64_t scale_offset;
    uint64_t scale_bytes;
} ds4_expert_loc;

typedef struct {
    ds4_expert_loc gate;
    ds4_expert_loc up;
    ds4_expert_loc down;
} ds4_expert_layer_experts;

typedef struct {
    int fd;
    const uint8_t *map;
    uint64_t map_size;
    char path[1024];
} ds4_mmap_shard;

typedef struct {
    int layer;
    int expert;
    uint64_t freq;
    bool valid;
    void *d_gate_weight;
    void *d_gate_scale;
    void *d_up_weight;
    void *d_up_scale;
    void *d_down_weight;
    void *d_down_scale;
} ds4_expert_gpu_cache_entry;

typedef struct {
    int layer;
    int expert;
    bool valid;
    uint64_t freq;
    uint8_t *gate_weight;
    uint8_t *gate_scale;
    uint8_t *up_weight;
    uint8_t *up_scale;
    uint8_t *down_weight;
    uint8_t *down_scale;
} ds4_expert_cpu_cache_entry;

typedef struct {
    ds4_expert_layer_experts *layers;
    int n_layers;
    int n_experts;

    ds4_mmap_shard *shards;
    int n_shards;
    char model_dir[1024];

    ds4_expert_gpu_cache_entry *gpu_cache;
    int gpu_cache_capacity;
    int gpu_cache_size;
    int *gpu_cache_map;
    uint64_t gpu_cache_hits;
    uint64_t gpu_cache_misses;

    ds4_expert_cpu_cache_entry *cpu_cache;
    int cpu_cache_capacity;
    int cpu_cache_size;
    int *cpu_cache_map;
    uint64_t cpu_cache_hits;
    uint64_t cpu_cache_misses;

    void *d_act_fp8;
    void *d_act_scale;
    void *d_output_bf16;
    void *d_x_bf16;
    void *d_mid_bf16;

    uint16_t *h_x_bf16;
    uint16_t *h_y_bf16;

    void *fp4_gemm_gate_fn;
    void *fp4_gemm_up_fn;
    void *fp4_gemm_down_fn;
    void *act_quant_fn;

    bool initialized;
} ds4_expert_official_ctx;

#ifdef __cplusplus
extern "C" {
#endif

bool ds4_expert_official_init(ds4_expert_official_ctx *ctx, const char *model_dir,
                               void *fp4_gemm_gate, void *fp4_gemm_up, void *fp4_gemm_down,
                               void *act_quant);
void ds4_expert_official_cleanup(ds4_expert_official_ctx *ctx);

void ds4_expert_official_gate_up(
    ds4_expert_official_ctx *ctx,
    float *gate_out, float *up_out,
    const float *x, int in_dim,
    int layer, int expert_id);

void ds4_expert_official_down(
    ds4_expert_official_ctx *ctx,
    float *down_out,
    const float *x, int in_dim,
    int layer, int expert_id);

#ifdef __cplusplus
}
#endif

#endif
