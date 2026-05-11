#ifndef DS4_TL_KERNELS_H
#define DS4_TL_KERNELS_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    void *handle_act_quant;
    void *handle_fp8_gemm_q_a;
    void *handle_fp8_gemm_q_b;
    void *handle_fp8_gemm_kv;
    void *handle_fp8_gemm_output_a;
    void *handle_fp8_gemm_output_b;
    void *handle_fp8_gemm_se_gate;
    void *handle_fp8_gemm_se_up;
    void *handle_fp8_gemm_se_down;
    void *handle_fp8_gemm_output_head;
    void *handle_hc_split_sinkhorn;
    void *handle_sparse_attn;
    void *handle_fp4_gemm_expert_gate;
    void *handle_fp4_gemm_expert_up;
    void *handle_fp4_gemm_expert_down;

    void (*act_quant)(void *x, void *y, void *s,
                      int64_t M, int64_t N, int block_size);

    void (*fp8_gemm_q_a)(const void *a, const void *b, void *c,
                          const void *scales_a, const void *scales_b,
                          int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_q_b)(const void *a, const void *b, void *c,
                          const void *scales_a, const void *scales_b,
                          int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_kv)(const void *a, const void *b, void *c,
                         const void *scales_a, const void *scales_b,
                         int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_output_a)(const void *a, const void *b, void *c,
                               const void *scales_a, const void *scales_b,
                               int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_output_b)(const void *a, const void *b, void *c,
                               const void *scales_a, const void *scales_b,
                               int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_se_gate)(const void *a, const void *b, void *c,
                              const void *scales_a, const void *scales_b,
                              int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_se_up)(const void *a, const void *b, void *c,
                            const void *scales_a, const void *scales_b,
                            int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_se_down)(const void *a, const void *b, void *c,
                              const void *scales_a, const void *scales_b,
                              int64_t M, int64_t N, int64_t K);

    void (*fp8_gemm_output_head)(const void *a, const void *b, void *c,
                                  const void *scales_a, const void *scales_b,
                                  int64_t M, int64_t N, int64_t K);

    void (*hc_split_sinkhorn)(const void *mixes, const void *hc_scale,
                               const void *hc_base,
                               void *pre, void *post, void *comb,
                               int64_t n, int hc, int iters, float eps);

    void (*sparse_attn)(const void *q, const void *kv,
                         void *o, const void *attn_sink,
                         const void *topk_idxs,
                         int64_t b, int64_t m, int64_t n,
                         int64_t h, int64_t d, int64_t topk,
                         float scale);

    void (*fp4_gemm_expert_gate)(const void *a, const void *b, void *c,
                                  const void *scales_a, const void *scales_b,
                                  int64_t M, int64_t N, int64_t K);
    void (*fp4_gemm_expert_up)(const void *a, const void *b, void *c,
                                const void *scales_a, const void *scales_b,
                                int64_t M, int64_t N, int64_t K);
    void (*fp4_gemm_expert_down)(const void *a, const void *b, void *c,
                                  const void *scales_a, const void *scales_b,
                                  int64_t M, int64_t N, int64_t K);

    bool loaded;
} ds4_tl_kernels;

bool ds4_tl_kernels_load(ds4_tl_kernels *k, const char *dir);
void ds4_tl_kernels_unload(ds4_tl_kernels *k);

#endif
