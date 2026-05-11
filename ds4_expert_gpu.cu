#include "ds4_expert_gpu.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#define QK_K 256

__constant__ uint8_t c_kmask_iq2xs[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

__constant__ uint8_t c_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

__constant__ uint64_t c_iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

struct cuda_block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};

__device__ __forceinline__ float f16_to_f32_gpu(uint16_t h) {
    __half hp;
    memcpy(&hp, &h, sizeof(hp));
    return __half2float(hp);
}

__device__ void load_aux32_from_qs(const uint16_t *q2, uint32_t aux32[2]) {
    const uint8_t *p = (const uint8_t *)q2;
    aux32[0] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    aux32[1] = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
}

__device__ void iq2_xxs_dot_block(
    const uint16_t *q2, const int8_t *q8,
    int32_t *bsum) {
    uint32_t aux32[2];
    load_aux32_from_qs(q2, aux32);
    const uint8_t *aux8 = (const uint8_t *)aux32;

    uint32_t ls = 2 * (aux32[1] >> 28) + 1;
    int32_t sumi = 0;

    for (int l = 0; l < 4; l += 2) {
        uint32_t sign_idx0 = (aux32[1] >> (7 * l)) & 127;
        uint32_t sign_idx1 = (aux32[1] >> (7 * (l + 1))) & 127;

        const uint8_t *grid0 = (const uint8_t *)(c_iq2xxs_grid + aux8[l]);
        const uint8_t *grid1 = (const uint8_t *)(c_iq2xxs_grid + aux8[l + 1]);
        const uint8_t signs0 = c_ksigns_iq2xs[sign_idx0];
        const uint8_t signs1 = c_ksigns_iq2xs[sign_idx1];

        const int8_t *q8p = q8 + (l >> 1) * 16;
        for (int k = 0; k < 8; k++) {
            int v0 = (int)grid0[k];
            if (signs0 & c_kmask_iq2xs[k]) v0 = -v0;
            sumi += v0 * (int)q8p[k];

            int v1 = (int)grid1[k];
            if (signs1 & c_kmask_iq2xs[k]) v1 = -v1;
            sumi += v1 * (int)q8p[8 + k];
        }
    }
    *bsum += sumi * (int32_t)ls;
}

__global__ void iq2_xxs_pair_vec_dot_kernel(
    float * __restrict__ gate_output,
    float * __restrict__ up_output,
    const uint8_t * __restrict__ gate_weight,
    const uint8_t * __restrict__ up_weight,
    const uint8_t * __restrict__ xq_data,
    uint64_t gate_row_bytes,
    uint64_t up_row_bytes,
    int n_blocks,
    int n_rows)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    if (row >= n_rows) return;

    const uint8_t *gate_row = gate_weight + (uint64_t)row * gate_row_bytes;
    const uint8_t *up_row = up_weight + (uint64_t)row * up_row_bytes;
    const uint8_t *xq_row = xq_data;

    float gate_sumf = 0.0f;
    float up_sumf = 0.0f;

    for (int i = lane; i < n_blocks; i += 32) {
        const uint8_t *gate_blk = gate_row + (uint64_t)i * 66;
        const uint8_t *up_blk = up_row + (uint64_t)i * 66;
        const uint8_t *y_blk = xq_row + (uint64_t)i * 292;

        uint16_t gate_d_h;
        memcpy(&gate_d_h, gate_blk, 2);
        uint16_t up_d_h;
        memcpy(&up_d_h, up_blk, 2);
        float y_d;
        memcpy(&y_d, y_blk, 4);

        const float gate_d = f16_to_f32_gpu(gate_d_h) * y_d;
        const float up_d   = f16_to_f32_gpu(up_d_h) * y_d;
        const int8_t *q8_base = (const int8_t *)(y_blk + 4);

        int32_t gate_bsum = 0;
        int32_t up_bsum = 0;

        const uint16_t *gate_qs = (const uint16_t *)(gate_blk + 2);
        const uint16_t *up_qs = (const uint16_t *)(up_blk + 2);

        for (int ib32 = 0; ib32 < (QK_K / 32); ib32++) {
            const int8_t *q8 = q8_base + ib32 * 32;
            iq2_xxs_dot_block(gate_qs + ib32 * 4, q8, &gate_bsum);
            iq2_xxs_dot_block(up_qs + ib32 * 4, q8, &up_bsum);
        }

        gate_sumf += gate_d * (float)gate_bsum;
        up_sumf += up_d * (float)up_bsum;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sumf += __shfl_down_sync(0xffffffff, gate_sumf, offset);
        up_sumf += __shfl_down_sync(0xffffffff, up_sumf, offset);
    }

    if (lane == 0) {
        gate_output[row] = 0.125f * gate_sumf;
        up_output[row] = 0.125f * up_sumf;
    }
}

__global__ void q2_k_vec_dot_kernel(
    float * __restrict__ output,
    const uint8_t * __restrict__ weight,
    const uint8_t * __restrict__ xq_data,
    uint64_t row_bytes,
    int n_blocks,
    int n_rows)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    if (row >= n_rows) return;

    const uint8_t *w_row = weight + (uint64_t)row * row_bytes;

    float sumf = 0.0f;

    for (int i = lane; i < n_blocks; i += 32) {
        const uint8_t *blk = w_row + (uint64_t)i * 84;
        const uint8_t *sc = blk;
        const uint8_t *q2 = blk + 16;
        uint16_t d_h, dmin_h;
        memcpy(&d_h, blk + 80, 2);
        memcpy(&dmin_h, blk + 82, 2);

        const uint8_t *y_blk = xq_data + (uint64_t)i * 292;
        float y_d;
        memcpy(&y_d, y_blk, 4);
        const int8_t *q8 = (const int8_t *)(y_blk + 4);
        const int16_t *bsums = (const int16_t *)(y_blk + 260);

        int summs = 0;
        for (int j = 0; j < 16; j++) {
            summs += (int)bsums[j] * (int)(sc[j] >> 4);
        }

        const float dall = y_d * f16_to_f32_gpu(d_h);
        const float dmin = y_d * f16_to_f32_gpu(dmin_h);

        int isum = 0;
        int is = 0;
        const uint8_t *q2p = q2;
        const int8_t *q8p = q8;
        for (int k = 0; k < (QK_K / 128); k++) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int d0 = sc[is++] & 0x0f;
                int isuml0 = 0;
                for (int e = 0; e < 16; e++) {
                    isuml0 += ((q2p[e] >> shift) & 3) * (int)q8p[e];
                }
                isum += d0 * isuml0;

                int d1 = sc[is++] & 0x0f;
                int isuml1 = 0;
                for (int e = 0; e < 16; e++) {
                    isuml1 += ((q2p[e + 16] >> shift) & 3) * (int)q8p[e + 16];
                }
                isum += d1 * isuml1;

                shift += 2;
                q8p += 32;
            }
            q2p += 32;
        }
        sumf += dall * (float)isum - dmin * (float)summs;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_down_sync(0xffffffff, sumf, offset);
    }

    if (lane == 0) {
        output[row] = sumf;
    }
}

static int cache_hash_key(ds4_expert_gpu_ctx *ctx, int layer, int expert_id) {
    return ((layer * 256 + expert_id) * 2654435761u) % ctx->cache_hash_size;
}

static int cache_lookup(ds4_expert_gpu_ctx *ctx, int layer, int expert_id) {
    int h = cache_hash_key(ctx, layer, expert_id);
    for (int probe = 0; probe < ctx->cache_hash_size; probe++) {
        int idx = (h + probe) % ctx->cache_hash_size;
        int slot = ctx->cache_hash[idx];
        if (slot < 0) return -1;
        if (ctx->cache_slots[slot].valid &&
            ctx->cache_slots[slot].layer == layer &&
            ctx->cache_slots[slot].expert_id == expert_id) {
            ctx->cache_slots[slot].freq++;
            return slot;
        }
    }
    return -1;
}

static int cache_evict_slot(ds4_expert_gpu_ctx *ctx) {
    uint32_t min_freq = UINT32_MAX;
    int victim = -1;
    for (int i = 0; i < ctx->n_cache_slots; i++) {
        if (!ctx->cache_slots[i].valid) return i;
        if (ctx->cache_slots[i].freq < min_freq) {
            min_freq = ctx->cache_slots[i].freq;
            victim = i;
        }
    }
    if (victim >= 0) {
        int h = cache_hash_key(ctx, ctx->cache_slots[victim].layer, ctx->cache_slots[victim].expert_id);
        for (int probe = 0; probe < ctx->cache_hash_size; probe++) {
            int idx = (h + probe) % ctx->cache_hash_size;
            if (ctx->cache_hash[idx] == victim) {
                ctx->cache_hash[idx] = -1;
                break;
            }
        }
        ctx->cache_slots[victim].valid = false;
    }
    return victim;
}

static int cache_insert(ds4_expert_gpu_ctx *ctx, int layer, int expert_id) {
    int slot = cache_evict_slot(ctx);
    if (slot < 0) return -1;

    uint32_t avg_freq = 0;
    int count = 0;
    for (int i = 0; i < ctx->n_cache_slots; i++) {
        if (ctx->cache_slots[i].valid) {
            avg_freq += ctx->cache_slots[i].freq;
            count++;
        }
    }
    ctx->cache_slots[slot].layer = layer;
    ctx->cache_slots[slot].expert_id = expert_id;
    ctx->cache_slots[slot].freq = count > 0 ? (avg_freq / count) : 1;
    ctx->cache_slots[slot].valid = true;
    ctx->cache_slots[slot].uploaded = 0;

    int h = cache_hash_key(ctx, layer, expert_id);
    for (int probe = 0; probe < ctx->cache_hash_size; probe++) {
        int idx = (h + probe) % ctx->cache_hash_size;
        if (ctx->cache_hash[idx] < 0) {
            ctx->cache_hash[idx] = slot;
            break;
        }
    }
    return slot;
}

static void cache_upload_expert(ds4_expert_gpu_ctx *ctx, int slot,
                                 const void *gate_cpu, const void *up_cpu, const void *down_cpu) {
    uint8_t *slot_base = ctx->d_expert_cache + (uint64_t)slot * DS4_EXPERT_GPU_SLOT_SIZE;
    if (gate_cpu) {
        cudaMemcpyAsync(slot_base, gate_cpu, DS4_EXPERT_GPU_GATE_SIZE, cudaMemcpyHostToDevice);
        ctx->cache_slots[slot].uploaded |= 1;
    }
    if (up_cpu) {
        cudaMemcpyAsync(slot_base + DS4_EXPERT_GPU_GATE_SIZE, up_cpu, DS4_EXPERT_GPU_UP_SIZE, cudaMemcpyHostToDevice);
        ctx->cache_slots[slot].uploaded |= 2;
    }
    if (down_cpu) {
        cudaMemcpyAsync(slot_base + DS4_EXPERT_GPU_GATE_SIZE + DS4_EXPERT_GPU_UP_SIZE,
                         down_cpu, DS4_EXPERT_GPU_DOWN_SIZE, cudaMemcpyHostToDevice);
        ctx->cache_slots[slot].uploaded |= 4;
    }
    cudaDeviceSynchronize();
}

bool ds4_expert_gpu_init(ds4_expert_gpu_ctx *ctx, int n_cache_slots) {
    memset(ctx, 0, sizeof(*ctx));

    if (n_cache_slots <= 0) n_cache_slots = DS4_EXPERT_GPU_DEFAULT_SLOTS;
    if (n_cache_slots > DS4_EXPERT_GPU_MAX_SLOTS) n_cache_slots = DS4_EXPERT_GPU_MAX_SLOTS;

    cudaError_t err;

    err = cudaMalloc(&ctx->d_weight_buf, DS4_EXPERT_GPU_WEIGHT_BUF_SIZE);
    if (err != cudaSuccess) { fprintf(stderr, "ds4: expert gpu: malloc weight: %s\n", cudaGetErrorString(err)); return false; }

    err = cudaMalloc(&ctx->d_weight2_buf, DS4_EXPERT_GPU_WEIGHT2_BUF_SIZE);
    if (err != cudaSuccess) { fprintf(stderr, "ds4: expert gpu: malloc weight2: %s\n", cudaGetErrorString(err)); cudaFree(ctx->d_weight_buf); return false; }

    err = cudaMalloc(&ctx->d_xq_buf, DS4_EXPERT_GPU_XQ_BUF_SIZE);
    if (err != cudaSuccess) { fprintf(stderr, "ds4: expert gpu: malloc xq: %s\n", cudaGetErrorString(err)); cudaFree(ctx->d_weight_buf); cudaFree(ctx->d_weight2_buf); return false; }

    err = cudaMalloc(&ctx->d_output_buf, DS4_EXPERT_GPU_OUTPUT_BUF_SIZE);
    if (err != cudaSuccess) { fprintf(stderr, "ds4: expert gpu: malloc output: %s\n", cudaGetErrorString(err)); cudaFree(ctx->d_weight_buf); cudaFree(ctx->d_weight2_buf); cudaFree(ctx->d_xq_buf); return false; }

    err = cudaMalloc(&ctx->d_output2_buf, DS4_EXPERT_GPU_OUTPUT_BUF_SIZE);
    if (err != cudaSuccess) { fprintf(stderr, "ds4: expert gpu: malloc output2: %s\n", cudaGetErrorString(err)); cudaFree(ctx->d_weight_buf); cudaFree(ctx->d_weight2_buf); cudaFree(ctx->d_xq_buf); cudaFree(ctx->d_output_buf); return false; }

    ctx->h_gate_buf = (float *)malloc(2048 * sizeof(float));
    ctx->h_up_buf   = (float *)malloc(2048 * sizeof(float));
    ctx->h_down_buf = (float *)malloc(4096 * sizeof(float));
    if (!ctx->h_gate_buf || !ctx->h_up_buf || !ctx->h_down_buf) {
        fprintf(stderr, "ds4: expert gpu: malloc host buffers failed\n");
        cudaFree(ctx->d_weight_buf); cudaFree(ctx->d_weight2_buf);
        cudaFree(ctx->d_xq_buf); cudaFree(ctx->d_output_buf); cudaFree(ctx->d_output2_buf);
        free(ctx->h_gate_buf); free(ctx->h_up_buf); free(ctx->h_down_buf);
        return false;
    }

    uint64_t cache_bytes = (uint64_t)n_cache_slots * DS4_EXPERT_GPU_SLOT_SIZE;
    err = cudaMalloc(&ctx->d_expert_cache, cache_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "ds4: expert gpu: malloc expert cache (%d slots, %llu MB): %s\n",
                n_cache_slots, (unsigned long long)(cache_bytes / (1024*1024)), cudaGetErrorString(err));
        ctx->d_expert_cache = NULL;
        ctx->n_cache_slots = 0;
    } else {
        ctx->n_cache_slots = n_cache_slots;
        ctx->cache_hash_size = n_cache_slots * 2;
        if (ctx->cache_hash_size < 1024) ctx->cache_hash_size = 1024;
        ctx->cache_slots = (ds4_expert_cache_slot *)calloc(n_cache_slots, sizeof(ds4_expert_cache_slot));
        ctx->cache_hash = (int *)malloc(ctx->cache_hash_size * sizeof(int));
        for (int i = 0; i < ctx->cache_hash_size; i++) ctx->cache_hash[i] = -1;
        fprintf(stderr, "ds4: expert gpu: expert cache: %d slots, %llu MB, hash %d\n",
                n_cache_slots, (unsigned long long)(cache_bytes / (1024*1024)), ctx->cache_hash_size);
    }

    ctx->initialized = true;
    size_t total_vram = DS4_EXPERT_GPU_WEIGHT_BUF_SIZE + DS4_EXPERT_GPU_WEIGHT2_BUF_SIZE +
                        DS4_EXPERT_GPU_XQ_BUF_SIZE + 2 * DS4_EXPERT_GPU_OUTPUT_BUF_SIZE +
                        cache_bytes;
    fprintf(stderr, "ds4: expert gpu: initialized (%llu MB VRAM)\n",
            (unsigned long long)(total_vram / (1024 * 1024)));
    return true;
}

void ds4_expert_gpu_cleanup(ds4_expert_gpu_ctx *ctx) {
    if (!ctx->initialized) return;
    cudaFree(ctx->d_weight_buf);
    cudaFree(ctx->d_weight2_buf);
    cudaFree(ctx->d_xq_buf);
    cudaFree(ctx->d_output_buf);
    cudaFree(ctx->d_output2_buf);
    free(ctx->h_gate_buf);
    free(ctx->h_up_buf);
    free(ctx->h_down_buf);
    if (ctx->d_expert_cache) cudaFree(ctx->d_expert_cache);
    free(ctx->cache_slots);
    free(ctx->cache_hash);
    ctx->initialized = false;
}

void ds4_expert_upload_xq(ds4_expert_gpu_ctx *ctx, const void *xq, int n_blocks) {
    if (!ctx->initialized) return;
    const uint64_t xq_total = (uint64_t)n_blocks * sizeof(cuda_block_q8_K);
    cudaMemcpy(ctx->d_xq_buf, xq, xq_total, cudaMemcpyHostToDevice);
    ctx->xq_uploaded = true;
}

static void iq2_xxs_pair_dot_gpu_ptrs(
    ds4_expert_gpu_ctx *ctx,
    float *gate_out, float *up_out,
    const uint8_t *d_gate, const uint8_t *d_up,
    uint64_t gate_row_bytes, uint64_t up_row_bytes,
    int n_blocks, int out_dim)
{
    const uint64_t out_total = (uint64_t)out_dim * sizeof(float);

    int warps_per_block = 4;
    int block_size = warps_per_block * 32;
    int grid_size = (out_dim + warps_per_block - 1) / warps_per_block;

    iq2_xxs_pair_vec_dot_kernel<<<grid_size, block_size>>>(
        ctx->d_output_buf, ctx->d_output2_buf,
        d_gate, d_up,
        (const uint8_t *)ctx->d_xq_buf,
        gate_row_bytes, up_row_bytes, n_blocks, out_dim);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ds4: expert gpu: iq2_xxs kernel launch failed: %s\n", cudaGetErrorString(err));
        return;
    }

    cudaMemcpy(gate_out, ctx->d_output_buf, out_total, cudaMemcpyDeviceToHost);
    cudaMemcpy(up_out, ctx->d_output2_buf, out_total, cudaMemcpyDeviceToHost);
}

static void q2_k_dot_gpu_ptrs(
    ds4_expert_gpu_ctx *ctx,
    float *out,
    const uint8_t *d_weight,
    uint64_t row_bytes,
    int n_blocks, int out_dim)
{
    const uint64_t out_total = (uint64_t)out_dim * sizeof(float);

    int warps_per_block = 4;
    int block_size = warps_per_block * 32;
    int grid_size = (out_dim + warps_per_block - 1) / warps_per_block;

    q2_k_vec_dot_kernel<<<grid_size, block_size>>>(
        ctx->d_output_buf,
        d_weight,
        (const uint8_t *)ctx->d_xq_buf,
        row_bytes, n_blocks, out_dim);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ds4: expert gpu: q2_k kernel launch failed: %s\n", cudaGetErrorString(err));
        return;
    }

    cudaMemcpy(out, ctx->d_output_buf, out_total, cudaMemcpyDeviceToHost);
}

void ds4_expert_iq2_xxs_pair_dot_gpu(
    ds4_expert_gpu_ctx *ctx,
    float *gate_out,
    float *up_out,
    const void *gate_weight,
    const void *up_weight,
    uint64_t gate_row_bytes,
    uint64_t up_row_bytes,
    int n_blocks,
    int out_dim)
{
    if (!ctx->initialized) return;

    const uint64_t gate_total = (uint64_t)out_dim * gate_row_bytes;
    const uint64_t up_total = (uint64_t)out_dim * up_row_bytes;

    cudaMemcpyAsync(ctx->d_weight_buf, gate_weight, gate_total, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_weight2_buf, up_weight, up_total, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    iq2_xxs_pair_dot_gpu_ptrs(ctx, gate_out, up_out,
                               (const uint8_t *)ctx->d_weight_buf,
                               (const uint8_t *)ctx->d_weight2_buf,
                               gate_row_bytes, up_row_bytes, n_blocks, out_dim);
}

void ds4_expert_q2_k_dot_gpu(
    ds4_expert_gpu_ctx *ctx,
    float *out,
    const void *weight,
    uint64_t row_bytes,
    int n_blocks,
    int out_dim)
{
    if (!ctx->initialized) return;

    const uint64_t weight_total = (uint64_t)out_dim * row_bytes;

    cudaMemcpyAsync(ctx->d_weight_buf, weight, weight_total, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    q2_k_dot_gpu_ptrs(ctx, out, (const uint8_t *)ctx->d_weight_buf, row_bytes, n_blocks, out_dim);
}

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
    int expert_id)
{
    if (!ctx->initialized) return;

    if (ctx->n_cache_slots == 0) {
        ds4_expert_iq2_xxs_pair_dot_gpu(ctx, gate_out, up_out, gate_weight_cpu, up_weight_cpu,
                                          gate_row_bytes, up_row_bytes, n_blocks, out_dim);
        return;
    }

    int slot = cache_lookup(ctx, layer, expert_id);
    if (slot >= 0 && (ctx->cache_slots[slot].uploaded & 3) == 3) {
        ctx->cache_hits++;
        uint8_t *slot_base = ctx->d_expert_cache + (uint64_t)slot * DS4_EXPERT_GPU_SLOT_SIZE;
        iq2_xxs_pair_dot_gpu_ptrs(ctx, gate_out, up_out,
                                   slot_base, slot_base + DS4_EXPERT_GPU_GATE_SIZE,
                                   gate_row_bytes, up_row_bytes, n_blocks, out_dim);
    } else {
        ctx->cache_misses++;
        if (slot < 0) slot = cache_insert(ctx, layer, expert_id);
        if (slot < 0) {
            ds4_expert_iq2_xxs_pair_dot_gpu(ctx, gate_out, up_out, gate_weight_cpu, up_weight_cpu,
                                              gate_row_bytes, up_row_bytes, n_blocks, out_dim);
            return;
        }
        cache_upload_expert(ctx, slot, gate_weight_cpu, up_weight_cpu, NULL);
        uint8_t *slot_base = ctx->d_expert_cache + (uint64_t)slot * DS4_EXPERT_GPU_SLOT_SIZE;
        iq2_xxs_pair_dot_gpu_ptrs(ctx, gate_out, up_out,
                                   slot_base, slot_base + DS4_EXPERT_GPU_GATE_SIZE,
                                   gate_row_bytes, up_row_bytes, n_blocks, out_dim);
    }
}

void ds4_expert_q2_k_dot_cached(
    ds4_expert_gpu_ctx *ctx,
    float *out,
    const void *weight_cpu,
    uint64_t row_bytes,
    int n_blocks,
    int out_dim,
    int layer,
    int expert_id)
{
    if (!ctx->initialized) return;

    if (ctx->n_cache_slots == 0) {
        ds4_expert_q2_k_dot_gpu(ctx, out, weight_cpu, row_bytes, n_blocks, out_dim);
        return;
    }

    int slot = cache_lookup(ctx, layer, expert_id);
    if (slot >= 0 && (ctx->cache_slots[slot].uploaded & 4)) {
        ctx->cache_hits++;
        uint8_t *d_down = ctx->d_expert_cache + (uint64_t)slot * DS4_EXPERT_GPU_SLOT_SIZE +
                          DS4_EXPERT_GPU_GATE_SIZE + DS4_EXPERT_GPU_UP_SIZE;
        q2_k_dot_gpu_ptrs(ctx, out, d_down, row_bytes, n_blocks, out_dim);
    } else {
        ctx->cache_misses++;
        if (slot < 0) slot = cache_insert(ctx, layer, expert_id);
        if (slot < 0) {
            ds4_expert_q2_k_dot_gpu(ctx, out, weight_cpu, row_bytes, n_blocks, out_dim);
            return;
        }
        cache_upload_expert(ctx, slot, NULL, NULL, weight_cpu);
        uint8_t *d_down = ctx->d_expert_cache + (uint64_t)slot * DS4_EXPERT_GPU_SLOT_SIZE +
                          DS4_EXPERT_GPU_GATE_SIZE + DS4_EXPERT_GPU_UP_SIZE;
        q2_k_dot_gpu_ptrs(ctx, out, d_down, row_bytes, n_blocks, out_dim);
    }
}

void ds4_expert_cache_stats(ds4_expert_gpu_ctx *ctx) {
    if (!ctx->initialized || ctx->n_cache_slots == 0) return;
    uint64_t total = ctx->cache_hits + ctx->cache_misses;
    float hit_rate = total > 0 ? (float)ctx->cache_hits / (float)total * 100.0f : 0.0f;
    fprintf(stderr, "ds4: expert cache: hits=%llu misses=%llu hit_rate=%.1f%%\n",
            (unsigned long long)ctx->cache_hits, (unsigned long long)ctx->cache_misses, hit_rate);
}
