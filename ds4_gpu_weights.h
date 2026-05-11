#ifndef DS4_GPU_WEIGHTS_H
#define DS4_GPU_WEIGHTS_H

#include <stdbool.h>
#include <stdint.h>

#define DS4_GPU_MAX_LAYERS 64
#define DS4_GPU_MAX_TENSORS 4096

enum ds4_fp8_dtype {
    DS4_DTYPE_FP8_E4M3 = 0,
    DS4_DTYPE_BF16     = 1,
    DS4_DTYPE_FP32     = 2,
    DS4_DTYPE_U8       = 3,
    DS4_DTYPE_I32      = 4,
    DS4_DTYPE_F16      = 5,
    DS4_DTYPE_UE8M0    = 6,
};

typedef struct {
    void *d_data;
    uint64_t bytes;
    int dtype;
    int ndim;
    int64_t shape[4];
} ds4_gpu_tensor;

typedef struct {
    ds4_gpu_tensor tensors[DS4_GPU_MAX_TENSORS];
    char *keys[DS4_GPU_MAX_TENSORS];
    int n_tensors;

    int fd;
    const uint8_t *map;
    uint64_t map_size;

    uint64_t total_vram;
    bool initialized;
} ds4_gpu_weights_ctx;

typedef void (*ds4_fp8_gemm_fn)(const void *a, const void *b, void *c, const void *scales_a, const void *scales_b, int64_t M, int64_t N, int64_t K);
typedef void (*ds4_act_quant_fn)(void *x, void *y, void *s, int64_t M, int64_t N, int block_size);

typedef struct {
    void *d_x_fp8;
    void *d_x_scale;
    void *d_c_bf16;
    bool bufs_ready;
    ds4_act_quant_fn act_quant;
} ds4_fp8_gemm_ctx;

#ifdef __cplusplus
extern "C" {
#endif

bool ds4_gpu_weights_load(ds4_gpu_weights_ctx *ctx, const char *safetensors_path);
void ds4_gpu_weights_cleanup(ds4_gpu_weights_ctx *ctx);
void *ds4_gpu_weights_find(const ds4_gpu_weights_ctx *ctx, const char *key);
void *ds4_gpu_weights_find_layer(const ds4_gpu_weights_ctx *ctx, int layer, const char *suffix);
void ds4_gpu_weights_summary(const ds4_gpu_weights_ctx *ctx);

bool ds4_fp8_gemm_init(ds4_fp8_gemm_ctx *ctx, ds4_act_quant_fn act_quant);
void ds4_fp8_gemm_cleanup(ds4_fp8_gemm_ctx *ctx);
bool ds4_fp8_gemm_matvec(ds4_fp8_gemm_ctx *gemm_ctx,
                          float *out,
                          const float *x, int64_t in_dim, int64_t out_dim,
                          const void *d_weight, const void *d_weight_scale,
                          ds4_fp8_gemm_fn gemm_fn);

#ifdef __cplusplus
}
#endif

#endif
