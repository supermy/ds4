#ifndef DS4_SPARSE_ATTN_GPU_H
#define DS4_SPARSE_ATTN_GPU_H

#include <stdbool.h>
#include <stdint.h>

#define DS4_SPARSE_ATTN_HEAD      64
#define DS4_SPARSE_ATTN_HEAD_DIM  512
#define DS4_SPARSE_ATTN_MAX_RAW   128
#define DS4_SPARSE_ATTN_MAX_COMP  4096
#define DS4_SPARSE_ATTN_MAX_TOPK  (DS4_SPARSE_ATTN_MAX_RAW + DS4_SPARSE_ATTN_MAX_COMP)

typedef struct {
    void *d_kv_bf16;
    void *d_q_bf16;
    void *d_o_bf16;
    void *d_attn_sink_fp32;
    void *d_topk_idxs_i32;

    uint16_t *h_q_bf16;
    uint16_t *h_kv_bf16;
    uint16_t *h_o_bf16;
    float *h_attn_sink_fp32;
    int32_t *h_topk_idxs_i32;

    void *sparse_attn_fn;

    int n_layers;
    bool initialized;
} ds4_sparse_attn_ctx;

#ifdef __cplusplus
extern "C" {
#endif

bool ds4_sparse_attn_init(ds4_sparse_attn_ctx *ctx, int n_layers, void *sparse_attn_fn);
void ds4_sparse_attn_cleanup(ds4_sparse_attn_ctx *ctx);

void ds4_sparse_attn_decode(
    ds4_sparse_attn_ctx *ctx,
    float *out_heads,
    const float *q,
    const float *raw_kv, uint32_t n_raw,
    const float *comp_kv, uint32_t n_comp,
    const bool *comp_allowed,
    const float *attn_sinks,
    int layer);

#ifdef __cplusplus
}
#endif

#endif
