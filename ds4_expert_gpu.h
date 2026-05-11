#ifndef DS4_EXPERT_GPU_H
#define DS4_EXPERT_GPU_H

#include <stdbool.h>
#include <stdint.h>

#define DS4_EXPERT_GPU_WEIGHT_BUF_SIZE  (8 * 1024 * 1024)
#define DS4_EXPERT_GPU_WEIGHT2_BUF_SIZE (8 * 1024 * 1024)
#define DS4_EXPERT_GPU_XQ_BUF_SIZE      (16 * 1024)
#define DS4_EXPERT_GPU_OUTPUT_BUF_SIZE   (64 * 1024)

#define DS4_EXPERT_GPU_DEFAULT_SLOTS    500
#define DS4_EXPERT_GPU_MAX_SLOTS        2048
#define DS4_EXPERT_GPU_GATE_ROW_BYTES   528
#define DS4_EXPERT_GPU_UP_ROW_BYTES     528
#define DS4_EXPERT_GPU_DOWN_ROW_BYTES   1344
#define DS4_EXPERT_GPU_GATE_SIZE        ((uint64_t)4096 * 528)
#define DS4_EXPERT_GPU_UP_SIZE          ((uint64_t)4096 * 528)
#define DS4_EXPERT_GPU_DOWN_SIZE        ((uint64_t)2048 * 1344)
#define DS4_EXPERT_GPU_SLOT_SIZE        (DS4_EXPERT_GPU_GATE_SIZE + DS4_EXPERT_GPU_UP_SIZE + DS4_EXPERT_GPU_DOWN_SIZE)

typedef struct {
    int layer;
    int expert_id;
    uint32_t freq;
    bool valid;
    uint8_t uploaded;
} ds4_expert_cache_slot;

typedef struct {
    void *d_weight_buf;
    void *d_weight2_buf;
    void *d_xq_buf;
    float *d_output_buf;
    float *d_output2_buf;
    float *h_gate_buf;
    float *h_up_buf;
    float *h_down_buf;
    bool xq_uploaded;
    bool initialized;

    uint8_t *d_expert_cache;
    ds4_expert_cache_slot *cache_slots;
    int *cache_hash;
    int cache_hash_size;
    uint32_t cache_generation;
    int n_cache_slots;
    uint64_t cache_hits;
    uint64_t cache_misses;
} ds4_expert_gpu_ctx;

#ifdef __cplusplus
extern "C" {
#endif

bool ds4_expert_gpu_init(ds4_expert_gpu_ctx *ctx, int n_cache_slots);
void ds4_expert_gpu_cleanup(ds4_expert_gpu_ctx *ctx);

void ds4_expert_upload_xq(ds4_expert_gpu_ctx *ctx, const void *xq, int n_blocks);

void ds4_expert_iq2_xxs_pair_dot_gpu(
    ds4_expert_gpu_ctx *ctx,
    float *gate_out,
    float *up_out,
    const void *gate_weight,
    const void *up_weight,
    uint64_t gate_row_bytes,
    uint64_t up_row_bytes,
    int n_blocks,
    int out_dim);

void ds4_expert_q2_k_dot_gpu(
    ds4_expert_gpu_ctx *ctx,
    float *out,
    const void *weight,
    uint64_t row_bytes,
    int n_blocks,
    int out_dim);

void ds4_expert_iq2_xxs_pair_dot_cached(
    ds4_expert_gpu_ctx *ctx,
    float *gate_out,
    float *up_out,
    const void *gate_weight_cpu,
    const void *up_weight_cpu,
    uint64_t gate_row_bytes,
    uint64_t up_row_bytes,
    int n_blocks,
    int out_dim,
    int layer,
    int expert_id);

void ds4_expert_q2_k_dot_cached(
    ds4_expert_gpu_ctx *ctx,
    float *out,
    const void *weight_cpu,
    uint64_t row_bytes,
    int n_blocks,
    int out_dim,
    int layer,
    int expert_id);

void ds4_expert_cache_stats(ds4_expert_gpu_ctx *ctx);

void ds4_expert_cache_preload(
    ds4_expert_gpu_ctx *ctx,
    const void *model_ptr,
    const void *layer_weights_ptr,
    int n_layers,
    int n_experts_per_layer,
    const void *gate_exps_offset,
    const void *up_exps_offset,
    const void *down_exps_offset);

#ifdef __cplusplus
}
#endif

#endif
