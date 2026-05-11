#include "ds4_tl_kernels.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *load_so(const char *dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    void *h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) fprintf(stderr, "ds4: tl: %s: %s\n", path, dlerror());
    return h;
}

static void *load_sym(void *h, const char *name) {
    if (!h) return NULL;
    void *s = dlsym(h, name);
    if (!s) fprintf(stderr, "ds4: tl: symbol %s: %s\n", name, dlerror());
    return s;
}

static void *load_tvm_runtime(void) {
    const char *paths[] = {
        "/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib/libtvm_ffi.so",
        "/usr/local/lib/python3.12/dist-packages/tilelang/lib/libtvm.so",
        NULL,
    };
    for (int i = 0; paths[i]; i++) {
        void *h = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (!h) {
            fprintf(stderr, "ds4: tl: %s: %s\n", paths[i], dlerror());
            return NULL;
        }
    }
    return (void *)1;
}

bool ds4_tl_kernels_load(ds4_tl_kernels *k, const char *dir) {
    memset(k, 0, sizeof(*k));

    if (!load_tvm_runtime()) {
        fprintf(stderr, "ds4: tl: failed to load TVM runtime\n");
        return false;
    }

    k->handle_act_quant        = load_so(dir, "libact_quant.so");
    k->handle_fp8_gemm_q_a     = load_so(dir, "libfp8_gemm_q_a.so");
    k->handle_fp8_gemm_q_b     = load_so(dir, "libfp8_gemm_q_b.so");
    k->handle_fp8_gemm_kv      = load_so(dir, "libfp8_gemm_kv.so");
    k->handle_fp8_gemm_output_a = load_so(dir, "libfp8_gemm_output_a.so");
    k->handle_fp8_gemm_output_b = load_so(dir, "libfp8_gemm_output_b.so");
    k->handle_fp8_gemm_se_gate  = load_so(dir, "libfp8_gemm_se_gate.so");
    k->handle_fp8_gemm_se_up    = load_so(dir, "libfp8_gemm_se_up.so");
    k->handle_fp8_gemm_se_down  = load_so(dir, "libfp8_gemm_se_down.so");
    k->handle_fp8_gemm_output_head = load_so(dir, "libfp8_gemm_output_head.so");
    k->handle_hc_split_sinkhorn = load_so(dir, "libhc_split_sinkhorn.so");
    k->handle_sparse_attn       = load_so(dir, "libsparse_attn.so");
    k->handle_fp4_gemm_expert_gate = load_so(dir, "libfp4_gemm_expert_gate.so");
    k->handle_fp4_gemm_expert_up   = load_so(dir, "libfp4_gemm_expert_up.so");
    k->handle_fp4_gemm_expert_down = load_so(dir, "libfp4_gemm_expert_down.so");

    k->act_quant            = load_sym(k->handle_act_quant, "__tvm_ffi_main");
    k->fp8_gemm_q_a         = load_sym(k->handle_fp8_gemm_q_a, "__tvm_ffi_main");
    k->fp8_gemm_q_b         = load_sym(k->handle_fp8_gemm_q_b, "__tvm_ffi_main");
    k->fp8_gemm_kv          = load_sym(k->handle_fp8_gemm_kv, "__tvm_ffi_main");
    k->fp8_gemm_output_a    = load_sym(k->handle_fp8_gemm_output_a, "__tvm_ffi_main");
    k->fp8_gemm_output_b    = load_sym(k->handle_fp8_gemm_output_b, "__tvm_ffi_main");
    k->fp8_gemm_se_gate     = load_sym(k->handle_fp8_gemm_se_gate, "__tvm_ffi_main");
    k->fp8_gemm_se_up       = load_sym(k->handle_fp8_gemm_se_up, "__tvm_ffi_main");
    k->fp8_gemm_se_down     = load_sym(k->handle_fp8_gemm_se_down, "__tvm_ffi_main");
    k->fp8_gemm_output_head = load_sym(k->handle_fp8_gemm_output_head, "__tvm_ffi_main");
    k->hc_split_sinkhorn    = load_sym(k->handle_hc_split_sinkhorn, "__tvm_ffi_main");
    k->sparse_attn          = load_sym(k->handle_sparse_attn, "__tvm_ffi_main");
    k->fp4_gemm_expert_gate = load_sym(k->handle_fp4_gemm_expert_gate, "__tvm_ffi_main");
    k->fp4_gemm_expert_up   = load_sym(k->handle_fp4_gemm_expert_up, "__tvm_ffi_main");
    k->fp4_gemm_expert_down = load_sym(k->handle_fp4_gemm_expert_down, "__tvm_ffi_main");

    k->loaded = k->fp8_gemm_q_b != NULL;
    if (k->loaded) {
        fprintf(stderr, "ds4: TileLang GPU kernels loaded from %s\n", dir);
    }
    return k->loaded;
}

void ds4_tl_kernels_unload(ds4_tl_kernels *k) {
    if (k->handle_act_quant) dlclose(k->handle_act_quant);
    if (k->handle_fp8_gemm_q_a) dlclose(k->handle_fp8_gemm_q_a);
    if (k->handle_fp8_gemm_q_b) dlclose(k->handle_fp8_gemm_q_b);
    if (k->handle_fp8_gemm_kv) dlclose(k->handle_fp8_gemm_kv);
    if (k->handle_fp8_gemm_output_a) dlclose(k->handle_fp8_gemm_output_a);
    if (k->handle_fp8_gemm_output_b) dlclose(k->handle_fp8_gemm_output_b);
    if (k->handle_fp8_gemm_se_gate) dlclose(k->handle_fp8_gemm_se_gate);
    if (k->handle_fp8_gemm_se_up) dlclose(k->handle_fp8_gemm_se_up);
    if (k->handle_fp8_gemm_se_down) dlclose(k->handle_fp8_gemm_se_down);
    if (k->handle_fp8_gemm_output_head) dlclose(k->handle_fp8_gemm_output_head);
    if (k->handle_hc_split_sinkhorn) dlclose(k->handle_hc_split_sinkhorn);
    if (k->handle_sparse_attn) dlclose(k->handle_sparse_attn);
    if (k->handle_fp4_gemm_expert_gate) dlclose(k->handle_fp4_gemm_expert_gate);
    if (k->handle_fp4_gemm_expert_up) dlclose(k->handle_fp4_gemm_expert_up);
    if (k->handle_fp4_gemm_expert_down) dlclose(k->handle_fp4_gemm_expert_down);
    memset(k, 0, sizeof(*k));
}
