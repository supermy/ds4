#include "ds4_gpu_weights.h"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_string(const char *p, const char *end, char *out, int max_len) {
    if (p >= end || *p != '"') return NULL;
    p++;
    int i = 0;
    while (p < end && *p != '"' && i < max_len - 1) {
        if (*p == '\\' && p + 1 < end) {
            p++;
            if (*p == 'n') out[i++] = '\n';
            else if (*p == 't') out[i++] = '\t';
            else if (*p == '\\') out[i++] = '\\';
            else if (*p == '"') out[i++] = '"';
            else out[i++] = *p;
        } else {
            out[i++] = *p;
        }
        p++;
    }
    out[i] = '\0';
    if (p < end && *p == '"') p++;
    return p;
}

static const char *parse_int64(const char *p, const char *end, int64_t *out) {
    *out = 0;
    int neg = 0;
    if (p < end && *p == '-') { neg = 1; p++; }
    while (p < end && *p >= '0' && *p <= '9') {
        *out = *out * 10 + (*p - '0');
        p++;
    }
    if (neg) *out = -*out;
    return p;
}

static int st_dtype_to_enum(const char *dtype) {
    if (strcmp(dtype, "F8_E4M3") == 0 || strcmp(dtype, "F8_E4M3FNUZ") == 0) return DS4_DTYPE_FP8_E4M3;
    if (strcmp(dtype, "F8_E8M0") == 0 || strcmp(dtype, "U8_E8M0") == 0) return DS4_DTYPE_UE8M0;
    if (strcmp(dtype, "BF16") == 0) return DS4_DTYPE_BF16;
    if (strcmp(dtype, "F16") == 0) return DS4_DTYPE_F16;
    if (strcmp(dtype, "F32") == 0) return DS4_DTYPE_FP32;
    if (strcmp(dtype, "F64") == 0) return DS4_DTYPE_FP32;
    if (strcmp(dtype, "I32") == 0) return DS4_DTYPE_I32;
    if (strcmp(dtype, "I64") == 0) return DS4_DTYPE_I32;
    if (strcmp(dtype, "U8") == 0 || strcmp(dtype, "BOOL") == 0) return DS4_DTYPE_U8;
    if (strcmp(dtype, "I8") == 0) return DS4_DTYPE_U8;
    return DS4_DTYPE_U8;
}

static bool parse_safetensors_header(const uint8_t *map, uint64_t map_size,
                                      ds4_gpu_tensor *tensors, char **keys,
                                      int *n_tensors_out, uint64_t *data_start_out) {
    if (map_size < 8) return false;

    uint64_t header_size = 0;
    memcpy(&header_size, map, 8);

    if (header_size > map_size - 8) {
        fprintf(stderr, "ds4: gpu weights: header too large (%llu)\n", (unsigned long long)header_size);
        return false;
    }

    const char *hdr = (const char *)(map + 8);
    const char *hdr_end = hdr + header_size;
    uint64_t data_start = 8 + header_size;
    *data_start_out = data_start;

    const char *p = skip_ws(hdr, hdr_end);
    if (p >= hdr_end || *p != '{') return false;
    p++;

    int n = 0;
    char key_buf[512];
    char dtype_buf[32];

    while (p < hdr_end && n < DS4_GPU_MAX_TENSORS) {
        p = skip_ws(p, hdr_end);
        if (p >= hdr_end) break;
        if (*p == '}') break;
        if (*p == ',') { p++; p = skip_ws(p, hdr_end); }

        p = parse_string(p, hdr_end, key_buf, sizeof(key_buf));
        if (!p) return false;

        p = skip_ws(p, hdr_end);
        if (p >= hdr_end || *p != ':') return false;
        p++;
        p = skip_ws(p, hdr_end);

        if (strncmp(key_buf, "__metadata__", 13) == 0 ||
            (p < hdr_end && *p != '{')) {
            while (p < hdr_end && *p != ',' && *p != '}') p++;
            continue;
        }

        if (p >= hdr_end || *p != '{') {
            while (p < hdr_end && *p != ',' && *p != '}') p++;
            continue;
        }
        p++;

        int64_t offsets[2] = {0, 0};
        int n_offsets = 0;
        int n_dims = 0;
        int64_t dims[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        dtype_buf[0] = '\0';

        while (p < hdr_end) {
            p = skip_ws(p, hdr_end);
            if (p >= hdr_end) break;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; p = skip_ws(p, hdr_end); }

            char field[32];
            p = parse_string(p, hdr_end, field, sizeof(field));
            if (!p) return false;

            p = skip_ws(p, hdr_end);
            if (p >= hdr_end || *p != ':') return false;
            p++;
            p = skip_ws(p, hdr_end);

            if (strcmp(field, "dtype") == 0) {
                p = parse_string(p, hdr_end, dtype_buf, sizeof(dtype_buf));
                if (!p) return false;
            } else if (strcmp(field, "shape") == 0) {
                if (p >= hdr_end || *p != '[') return false;
                p++;
                while (p < hdr_end) {
                    p = skip_ws(p, hdr_end);
                    if (p >= hdr_end) break;
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; p = skip_ws(p, hdr_end); }
                    if (n_dims < 8) {
                        p = parse_int64(p, hdr_end, &dims[n_dims]);
                        n_dims++;
                    } else {
                        while (p < hdr_end && *p != ',' && *p != ']') p++;
                    }
                }
            } else if (strcmp(field, "data_offsets") == 0) {
                if (p >= hdr_end || *p != '[') return false;
                p++;
                while (p < hdr_end && n_offsets < 2) {
                    p = skip_ws(p, hdr_end);
                    if (p >= hdr_end) break;
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; p = skip_ws(p, hdr_end); }
                    p = parse_int64(p, hdr_end, &offsets[n_offsets]);
                    n_offsets++;
                }
                while (p < hdr_end && *p != ']') p++;
                if (p < hdr_end && *p == ']') p++;
            } else {
                while (p < hdr_end && *p != ',' && *p != '}') {
                    if (*p == '"') {
                        p++;
                        while (p < hdr_end && *p != '"') {
                            if (*p == '\\' && p + 1 < hdr_end) p++;
                            p++;
                        }
                        if (p < hdr_end) p++;
                    } else if (*p == '[') {
                        int depth = 1;
                        p++;
                        while (p < hdr_end && depth > 0) {
                            if (*p == '[') depth++;
                            else if (*p == ']') depth--;
                            p++;
                        }
                    } else {
                        p++;
                    }
                }
            }
        }

        if (n_offsets == 2 && dtype_buf[0] != '\0') {
            ds4_gpu_tensor *t = &tensors[n];
            keys[n] = strdup(key_buf);
            t->dtype = st_dtype_to_enum(dtype_buf);
            t->ndim = n_dims > 4 ? 4 : n_dims;
            for (int d = 0; d < t->ndim; d++) t->shape[d] = dims[d];
            for (int d = t->ndim; d < 4; d++) t->shape[d] = 1;
            t->bytes = (uint64_t)(offsets[1] - offsets[0]);
            t->d_data = (void *)(uintptr_t)(data_start + offsets[0]);
            n++;
        }
    }

    *n_tensors_out = n;
    return true;
}

bool ds4_gpu_weights_load(ds4_gpu_weights_ctx *ctx, const char *safetensors_path) {
    memset(ctx, 0, sizeof(*ctx));

    ctx->fd = open(safetensors_path, O_RDONLY);
    if (ctx->fd < 0) {
        fprintf(stderr, "ds4: gpu weights: cannot open: %s\n", safetensors_path);
        return false;
    }

    struct stat st;
    if (fstat(ctx->fd, &st) != 0) { close(ctx->fd); ctx->fd = -1; return false; }
    ctx->map_size = (uint64_t)st.st_size;

    ctx->map = (const uint8_t *)mmap(NULL, (size_t)ctx->map_size,
                                      PROT_READ, MAP_PRIVATE, ctx->fd, 0);
    if (ctx->map == MAP_FAILED) {
        fprintf(stderr, "ds4: gpu weights: mmap failed\n");
        close(ctx->fd); ctx->fd = -1;
        return false;
    }

    uint64_t data_start = 0;
    if (!parse_safetensors_header(ctx->map, ctx->map_size,
                                   ctx->tensors, ctx->keys, &ctx->n_tensors, &data_start)) {
        fprintf(stderr, "ds4: gpu weights: failed to parse safetensors header\n");
        munmap((void *)ctx->map, (size_t)ctx->map_size);
        close(ctx->fd);
        ctx->fd = -1;
        ctx->map = NULL;
        return false;
    }

    fprintf(stderr, "ds4: gpu weights: uploading %d tensors to GPU...\n", ctx->n_tensors);
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double t0 = ts.tv_sec + ts.tv_nsec * 1e-9;

    for (int i = 0; i < ctx->n_tensors; i++) {
        ds4_gpu_tensor *t = &ctx->tensors[i];
        uint64_t file_offset = (uint64_t)(uintptr_t)t->d_data;
        const void *host_ptr = ctx->map + file_offset;

        cudaError_t err = cudaMalloc(&t->d_data, (size_t)t->bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "ds4: gpu weights: cudaMalloc failed for %s (%llu bytes): %s\n",
                    ctx->keys[i], (unsigned long long)t->bytes, cudaGetErrorString(err));
            t->d_data = NULL;
            continue;
        }

        err = cudaMemcpy(t->d_data, host_ptr, (size_t)t->bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            fprintf(stderr, "ds4: gpu weights: cudaMemcpy failed for %s: %s\n",
                    ctx->keys[i], cudaGetErrorString(err));
            cudaFree(t->d_data);
            t->d_data = NULL;
            continue;
        }

        ctx->total_vram += t->bytes;
    }

    clock_gettime(CLOCK_MONOTONIC, &ts);
    double t1 = ts.tv_sec + ts.tv_nsec * 1e-9;

    int uploaded = 0;
    for (int i = 0; i < ctx->n_tensors; i++) {
        if (ctx->tensors[i].d_data) uploaded++;
    }

    fprintf(stderr, "ds4: gpu weights: uploaded %d/%d tensors, %.2f GB VRAM, %.2f s\n",
            uploaded, ctx->n_tensors, (double)ctx->total_vram / (1024.0 * 1024.0 * 1024.0),
            t1 - t0);

    ctx->initialized = true;
    return true;
}

void ds4_gpu_weights_cleanup(ds4_gpu_weights_ctx *ctx) {
    if (!ctx->initialized && ctx->fd < 0) return;

    for (int i = 0; i < ctx->n_tensors; i++) {
        if (ctx->tensors[i].d_data) {
            cudaFree(ctx->tensors[i].d_data);
            ctx->tensors[i].d_data = NULL;
        }
        if (ctx->keys[i]) {
            free(ctx->keys[i]);
            ctx->keys[i] = NULL;
        }
    }

    if (ctx->map && ctx->map != MAP_FAILED) {
        munmap((void *)ctx->map, (size_t)ctx->map_size);
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
    }

    memset(ctx, 0, sizeof(*ctx));
}

void *ds4_gpu_weights_find(const ds4_gpu_weights_ctx *ctx, const char *key) {
    if (!ctx->initialized) return NULL;
    for (int i = 0; i < ctx->n_tensors; i++) {
        if (strcmp(ctx->keys[i], key) == 0) {
            return ctx->tensors[i].d_data;
        }
    }
    return NULL;
}

void *ds4_gpu_weights_find_layer(const ds4_gpu_weights_ctx *ctx, int layer, const char *suffix) {
    char key[512];
    snprintf(key, sizeof(key), "layers.%d.%s", layer, suffix);
    return ds4_gpu_weights_find(ctx, key);
}

void ds4_gpu_weights_summary(const ds4_gpu_weights_ctx *ctx) {
    if (!ctx->initialized) {
        fprintf(stderr, "ds4: gpu weights: not loaded\n");
        return;
    }
    fprintf(stderr, "ds4: gpu weights summary: %d tensors, %.2f GB VRAM\n",
            ctx->n_tensors, (double)ctx->total_vram / (1024.0 * 1024.0 * 1024.0));

    uint64_t fp8_bytes = 0, bf16_bytes = 0, ue8m0_bytes = 0, other_bytes = 0;
    for (int i = 0; i < ctx->n_tensors; i++) {
        switch (ctx->tensors[i].dtype) {
            case DS4_DTYPE_FP8_E4M3: fp8_bytes += ctx->tensors[i].bytes; break;
            case DS4_DTYPE_BF16:     bf16_bytes += ctx->tensors[i].bytes; break;
            case DS4_DTYPE_UE8M0:    ue8m0_bytes += ctx->tensors[i].bytes; break;
            default:                 other_bytes += ctx->tensors[i].bytes; break;
        }
    }
    fprintf(stderr, "  FP8 E4M3: %.2f GB, UE8M0: %.2f GB, BF16: %.2f GB, Other: %.2f GB\n",
            (double)fp8_bytes / 1e9, (double)ue8m0_bytes / 1e9,
            (double)bf16_bytes / 1e9, (double)other_bytes / 1e9);
}

static inline uint16_t f32_to_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x8000) & 0xFFFF0000u;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

bool ds4_fp8_gemm_init(ds4_fp8_gemm_ctx *ctx, ds4_act_quant_fn act_quant) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->act_quant = act_quant;

    const int64_t MAX_IN_DIM = 8192;
    const int64_t MAX_OUT_DIM = 129280;

    cudaError_t err;
    err = cudaMalloc(&ctx->d_x_fp8, MAX_IN_DIM);
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_x_scale, (MAX_IN_DIM / 128));
    if (err != cudaSuccess) goto fail;
    err = cudaMalloc(&ctx->d_c_bf16, MAX_OUT_DIM * sizeof(uint16_t));
    if (err != cudaSuccess) goto fail;

    ctx->bufs_ready = true;
    fprintf(stderr, "ds4: FP8 GEMM buffers allocated on GPU\n");
    return true;

fail:
    fprintf(stderr, "ds4: FP8 GEMM buffer allocation failed\n");
    ds4_fp8_gemm_cleanup(ctx);
    return false;
}

void ds4_fp8_gemm_cleanup(ds4_fp8_gemm_ctx *ctx) {
    if (ctx->d_x_fp8) { cudaFree(ctx->d_x_fp8); ctx->d_x_fp8 = NULL; }
    if (ctx->d_x_scale) { cudaFree(ctx->d_x_scale); ctx->d_x_scale = NULL; }
    if (ctx->d_c_bf16) { cudaFree(ctx->d_c_bf16); ctx->d_c_bf16 = NULL; }
    ctx->bufs_ready = false;
}

static inline uint8_t f32_to_fp8_e4m3(float v) {
    if (v == 0.0f) return 0;
    uint32_t u;
    memcpy(&u, &v, 4);
    uint32_t sign = (u >> 24) & 0x80;
    int32_t f32_exp = ((u >> 23) & 0xFF) - 127;
    uint32_t f32_mant = u & 0x7FFFFF;
    if (f32_exp > 8) return sign | 0x7E;
    if (f32_exp < -6) return sign;
    int32_t fp8_exp = f32_exp + 7;
    uint32_t fp8_mant = (f32_mant >> 20) & 0x07;
    if (f32_mant & 0x80000) {
        fp8_mant++;
        if (fp8_mant > 7) {
            fp8_mant = 0;
            fp8_exp++;
            if (fp8_exp > 14) return sign | 0x7E;
        }
    }
    return (uint8_t)(sign | (fp8_exp << 3) | fp8_mant);
}

static inline uint8_t f32_to_e8m0(float v) {
    if (v <= 0) return 0;
    uint32_t u;
    memcpy(&u, &v, 4);
    uint32_t biased_exp = (u >> 23) & 0xFF;
    uint32_t mant = u & 0x7FFFFF;
    if (mant) biased_exp++;
    if (biased_exp < 1) return 0;
    if (biased_exp > 254) return 254;
    return (uint8_t)biased_exp;
}

static void cpu_act_quant_fp8(const float *x, uint8_t *x_fp8, uint8_t *x_scale,
                               int64_t M, int64_t K, int block_size) {
    const int n_blocks = (int)((K + block_size - 1) / block_size);
    for (int64_t m = 0; m < M; m++) {
        for (int b = 0; b < n_blocks; b++) {
            float amax = 0.0f;
            int start = b * block_size;
            int end = start + block_size;
            if (end > K) end = (int)K;
            for (int i = start; i < end; i++) {
                float ax = fabsf(x[m * K + i]);
                if (ax > amax) amax = ax;
            }
            if (amax < 1e-4f) amax = 1e-4f;
            float scale = amax / 448.0f;
            x_scale[m * n_blocks + b] = f32_to_e8m0(scale);
            float inv_scale = 1.0f / scale;
            for (int i = start; i < end; i++) {
                float q = x[m * K + i] * inv_scale;
                q = fmaxf(-448.0f, fminf(448.0f, q));
                x_fp8[m * K + i] = f32_to_fp8_e4m3(q);
            }
        }
    }
}

bool ds4_fp8_gemm_matvec(ds4_fp8_gemm_ctx *gemm_ctx,
                          float *out,
                          const float *x, int64_t in_dim, int64_t out_dim,
                          const void *d_weight, const void *d_weight_scale,
                          ds4_fp8_gemm_fn gemm_fn) {
    if (!gemm_ctx || !gemm_ctx->bufs_ready || !gemm_fn || !d_weight || !d_weight_scale)
        return false;

    const int64_t M = 1;
    const int64_t K = in_dim;
    const int64_t N = out_dim;
    const int64_t n_scale_blocks = (K + 127) / 128;

    uint8_t *h_x_fp8 = (uint8_t *)malloc((size_t)K);
    uint8_t *h_x_scale = (uint8_t *)malloc((size_t)n_scale_blocks);
    if (!h_x_fp8 || !h_x_scale) { free(h_x_fp8); free(h_x_scale); return false; }

    cpu_act_quant_fp8(x, h_x_fp8, h_x_scale, M, K, 128);

    cudaMemcpy(gemm_ctx->d_x_fp8, h_x_fp8, (size_t)K, cudaMemcpyHostToDevice);
    cudaMemcpy(gemm_ctx->d_x_scale, h_x_scale, (size_t)n_scale_blocks, cudaMemcpyHostToDevice);
    free(h_x_fp8);
    free(h_x_scale);

    gemm_fn(gemm_ctx->d_x_fp8, d_weight, gemm_ctx->d_c_bf16, gemm_ctx->d_x_scale, d_weight_scale, M, N, K);

    uint16_t *c_bf16 = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    if (!c_bf16) return false;
    cudaMemcpy(c_bf16, gemm_ctx->d_c_bf16, (size_t)N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    for (int64_t i = 0; i < N; i++) {
        out[i] = bf16_to_f32(c_bf16[i]);
    }
    free(c_bf16);
    return true;
}
