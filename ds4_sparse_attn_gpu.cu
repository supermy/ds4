#include "ds4_sparse_attn_gpu.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

typedef void (*ds4_sparse_attn_fn)(const void *q, const void *kv,
                                    void *o, const void *attn_sink,
                                    const void *topk_idxs,
                                    int64_t b, int64_t m, int64_t n,
                                    int64_t h, int64_t d, int64_t topk,
                                    float scale);

bool ds4_sparse_attn_init(ds4_sparse_attn_ctx *ctx, int n_layers, void *sparse_attn_fn) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->n_layers = n_layers;
    ctx->sparse_attn_fn = sparse_attn_fn;

    if (!sparse_attn_fn) {
        fprintf(stderr, "ds4: sparse_attn: no kernel function\n");
        return false;
    }

    size_t max_kv_rows = DS4_SPARSE_ATTN_MAX_RAW + DS4_SPARSE_ATTN_MAX_COMP;
    size_t kv_bytes = max_kv_rows * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(uint16_t);
    size_t q_bytes = DS4_SPARSE_ATTN_HEAD * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(uint16_t);
    size_t o_bytes = q_bytes;
    size_t sink_bytes = DS4_SPARSE_ATTN_HEAD * sizeof(float);
    size_t idx_bytes = DS4_SPARSE_ATTN_MAX_TOPK * sizeof(int32_t);

    cudaError_t err;
    err = cudaMalloc(&ctx->d_kv_bf16, kv_bytes);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_q_bf16, q_bytes);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_o_bf16, o_bytes);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_attn_sink_fp32, sink_bytes);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_topk_idxs_i32, idx_bytes);
    if (err != cudaSuccess) goto fail;

    cudaMallocHost(&ctx->h_q_bf16, q_bytes);
    cudaMallocHost(&ctx->h_kv_bf16, kv_bytes);
    cudaMallocHost(&ctx->h_o_bf16, o_bytes);
    cudaMallocHost(&ctx->h_attn_sink_fp32, sink_bytes);
    cudaMallocHost(&ctx->h_topk_idxs_i32, idx_bytes);

    ctx->initialized = true;
    fprintf(stderr, "ds4: sparse_attn: GPU initialized (kv=%zuMB, q=%zuKB)\n",
            kv_bytes / (1024 * 1024), q_bytes / 1024);
    return true;
fail:
    fprintf(stderr, "ds4: sparse_attn: GPU alloc failed: %s\n", cudaGetErrorString(err));
    return false;
}

void ds4_sparse_attn_cleanup(ds4_sparse_attn_ctx *ctx) {
    if (ctx->d_kv_bf16) cudaFree(ctx->d_kv_bf16);
    if (ctx->d_q_bf16) cudaFree(ctx->d_q_bf16);
    if (ctx->d_o_bf16) cudaFree(ctx->d_o_bf16);
    if (ctx->d_attn_sink_fp32) cudaFree(ctx->d_attn_sink_fp32);
    if (ctx->d_topk_idxs_i32) cudaFree(ctx->d_topk_idxs_i32);
    if (ctx->h_q_bf16) cudaFreeHost(ctx->h_q_bf16);
    if (ctx->h_kv_bf16) cudaFreeHost(ctx->h_kv_bf16);
    if (ctx->h_o_bf16) cudaFreeHost(ctx->h_o_bf16);
    if (ctx->h_attn_sink_fp32) cudaFreeHost(ctx->h_attn_sink_fp32);
    if (ctx->h_topk_idxs_i32) cudaFreeHost(ctx->h_topk_idxs_i32);
    memset(ctx, 0, sizeof(*ctx));
}

void ds4_sparse_attn_decode(
    ds4_sparse_attn_ctx *ctx,
    float *out_heads,
    const float *q,
    const float *raw_kv, uint32_t n_raw,
    const float *comp_kv, uint32_t n_comp,
    const bool *comp_allowed,
    const float *attn_sinks,
    int layer) {
    if (!ctx->initialized) return;

    const uint32_t n_total = n_raw + n_comp;
    if (n_total == 0) return;

    for (uint32_t h = 0; h < DS4_SPARSE_ATTN_HEAD; h++) {
        const float *qh = q + (uint64_t)h * DS4_SPARSE_ATTN_HEAD_DIM;
        uint16_t *q_bf16 = ctx->h_q_bf16 + (uint64_t)h * DS4_SPARSE_ATTN_HEAD_DIM;
        for (uint32_t d = 0; d < DS4_SPARSE_ATTN_HEAD_DIM; d++) {
            q_bf16[d] = f32_to_bf16(qh[d]);
        }
    }

    for (uint32_t r = 0; r < n_raw; r++) {
        const float *kv_row = raw_kv + (uint64_t)r * DS4_SPARSE_ATTN_HEAD_DIM;
        uint16_t *dst = ctx->h_kv_bf16 + (uint64_t)r * DS4_SPARSE_ATTN_HEAD_DIM;
        for (uint32_t d = 0; d < DS4_SPARSE_ATTN_HEAD_DIM; d++) {
            dst[d] = f32_to_bf16(kv_row[d]);
        }
    }
    for (uint32_t r = 0; r < n_comp; r++) {
        const float *kv_row = comp_kv + (uint64_t)r * DS4_SPARSE_ATTN_HEAD_DIM;
        uint16_t *dst = ctx->h_kv_bf16 + (uint64_t)(n_raw + r) * DS4_SPARSE_ATTN_HEAD_DIM;
        for (uint32_t d = 0; d < DS4_SPARSE_ATTN_HEAD_DIM; d++) {
            dst[d] = f32_to_bf16(kv_row[d]);
        }
    }

    int32_t *idxs = ctx->h_topk_idxs_i32;
    uint32_t idx_count = 0;
    for (uint32_t r = 0; r < n_raw; r++) {
        idxs[idx_count++] = (int32_t)r;
    }
    for (uint32_t r = 0; r < n_comp; r++) {
        if (comp_allowed && !comp_allowed[r]) continue;
        idxs[idx_count++] = (int32_t)(n_raw + r);
    }

    if (idx_count == 0) {
        memset(out_heads, 0, (size_t)DS4_SPARSE_ATTN_HEAD * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(float));
        return;
    }

    for (uint32_t h = 0; h < DS4_SPARSE_ATTN_HEAD; h++) {
        ctx->h_attn_sink_fp32[h] = attn_sinks[h];
    }

    cudaMemcpy(ctx->d_q_bf16, ctx->h_q_bf16,
               (size_t)DS4_SPARSE_ATTN_HEAD * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(uint16_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_kv_bf16, ctx->h_kv_bf16,
               (size_t)n_total * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(uint16_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_attn_sink_fp32, ctx->h_attn_sink_fp32,
               (size_t)DS4_SPARSE_ATTN_HEAD * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_topk_idxs_i32, ctx->h_topk_idxs_i32,
               (size_t)idx_count * sizeof(int32_t),
               cudaMemcpyHostToDevice);

    ds4_sparse_attn_fn fn = (ds4_sparse_attn_fn)ctx->sparse_attn_fn;
    float scale = 1.0f / sqrtf((float)DS4_SPARSE_ATTN_HEAD_DIM);

    fn(ctx->d_q_bf16, ctx->d_kv_bf16, ctx->d_o_bf16,
       ctx->d_attn_sink_fp32, ctx->d_topk_idxs_i32,
       1, 1, (int64_t)n_total,
       DS4_SPARSE_ATTN_HEAD, DS4_SPARSE_ATTN_HEAD_DIM, (int64_t)idx_count,
       scale);

    cudaMemcpy(ctx->h_o_bf16, ctx->d_o_bf16,
               (size_t)DS4_SPARSE_ATTN_HEAD * DS4_SPARSE_ATTN_HEAD_DIM * sizeof(uint16_t),
               cudaMemcpyDeviceToHost);

    for (uint32_t h = 0; h < DS4_SPARSE_ATTN_HEAD; h++) {
        float *oh = out_heads + (uint64_t)h * DS4_SPARSE_ATTN_HEAD_DIM;
        const uint16_t *src = ctx->h_o_bf16 + (uint64_t)h * DS4_SPARSE_ATTN_HEAD_DIM;
        for (uint32_t d = 0; d < DS4_SPARSE_ATTN_HEAD_DIM; d++) {
            oh[d] = bf16_to_f32(src[d]);
        }
    }
}
