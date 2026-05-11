"""AOT compile TileLang kernels with correct dimensions.

GGUF weight shapes are (in_dim, out_dim).
fp8_gemm: C[M,N] = A[M,K] @ B[N,K]^T
  B shape = (N, K) = (out_dim, in_dim) = W^T

For each non-expert matmul:
  q_a:   x[1,4096] @ W[4096,1024] -> y[1,1024]  => A[M=1,K=4096] B[N=1024,K=4096]
  q_b:   x[1,1024] @ W[1024,32768] -> y[1,32768] => A[M=1,K=1024] B[N=32768,K=1024]
  kv:    x[1,4096] @ W[4096,512] -> y[1,512]     => A[M=1,K=4096] B[N=512,K=4096]
  out_a: x[1,32768] @ W[4096,8192] -> y[1,8192]  => A[M=1,K=4096] B[N=8192,K=4096]  (grouped)
  out_b: x[1,8192] @ W[8192,4096] -> y[1,4096]   => A[M=1,K=8192] B[N=4096,K=8192]
  se_gate: x[1,4096] @ W[4096,2048] -> y[1,2048] => A[M=1,K=4096] B[N=2048,K=4096]
  se_up:   x[1,4096] @ W[4096,2048] -> y[1,2048] => A[M=1,K=4096] B[N=2048,K=4096]
  se_down: x[1,2048] @ W[2048,4096] -> y[1,4096] => A[M=1,K=2048] B[N=4096,K=2048]
  output:  x[1,4096] @ W[4096,129280] -> y[1,129280] => A[M=1,K=4096] B[N=129280,K=4096]
"""

import importlib.util
import os
import sys

import tilelang
import tilelang.language as T

tilelang.set_log_level("WARNING")

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(OUTPUT_DIR)


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location(
        "kernel", os.path.join(WORKSPACE, "reference", "kernel.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _aot_compile(kernel, out_path):
    compiled = tilelang.compile(kernel.prim_func, execution_backend="tvm_ffi")
    compiled.export_library(out_path)
    print(f"compiled -> {out_path}")


# (name, N, K) for fp8_gemm_kernel(N, K)
# N = output_dim, K = input_dim (B matrix is [N, K])
FP8_GEMM_CONFIGS = [
    ("q_a", 1024, 4096),
    ("q_b", 32768, 1024),
    ("kv", 512, 4096),
    ("output_a", 8192, 4096),
    ("output_b", 4096, 8192),
    ("se_gate", 2048, 4096),
    ("se_up", 2048, 4096),
    ("se_down", 4096, 2048),
    ("output_head", 129280, 4096),
]


def compile_act_quant():
    kernel_mod = _load_kernel_module()
    N = 4096
    block_size = 128
    kernel = kernel_mod.act_quant_kernel(
        N, block_size, in_dtype="bfloat16", out_dtype="float8_e4m3fn",
        scale_dtype="float8_e8m0fnu", round_scale=True, inplace=False,
    )
    _aot_compile(kernel, os.path.join(OUTPUT_DIR, "libact_quant.so"))


def compile_fp8_gemm():
    kernel_mod = _load_kernel_module()
    for name, N, K in FP8_GEMM_CONFIGS:
        kernel = kernel_mod.fp8_gemm_kernel(
            N, K, out_dtype="bfloat16", accum_dtype="float32", scale_dtype="float8_e8m0fnu",
        )
        _aot_compile(kernel, os.path.join(OUTPUT_DIR, f"libfp8_gemm_{name}.so"))


def compile_hc_split_sinkhorn():
    kernel_mod = _load_kernel_module()
    hc = 4
    sinkhorn_iters = 20
    eps = 1e-6
    kernel = kernel_mod.hc_split_sinkhorn_kernel(hc, sinkhorn_iters, eps)
    _aot_compile(kernel, os.path.join(OUTPUT_DIR, "libhc_split_sinkhorn.so"))


def compile_sparse_attn():
    kernel_mod = _load_kernel_module()
    h = 64
    d = 512
    kernel = kernel_mod.sparse_attn_kernel(h, d)
    _aot_compile(kernel, os.path.join(OUTPUT_DIR, "libsparse_attn.so"))


def compile_fp4_gemm():
    import tilelang.language as T
    from tilelang import PassConfigKey

    pass_configs = {
        PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }

    FP8 = "float8_e4m3fn"
    FP4 = "float4_e2m1fn"
    BF16 = "bfloat16"
    FP32 = "float32"

    FP4_GEMM_CONFIGS = [
        ("expert_gate", 2048, 4096),
        ("expert_up", 2048, 4096),
        ("expert_down", 4096, 2048),
    ]

    for name, N, K in FP4_GEMM_CONFIGS:
        act_group_size = 128
        weight_group_size = 32
        block_M = 32
        block_N = 128
        block_K = 32
        n_sub = act_group_size // block_K

        @tilelang.jit(pass_configs=pass_configs)
        def make_fp4_kernel(N_val=N, K_val=K):
            M = T.symbolic("M")

            @T.prim_func
            def fp4_gemm_kernel_(
                A: T.Tensor[(M, K_val), FP8],
                B: T.Tensor[(N_val, K_val), FP4],
                C: T.Tensor[(M, N_val), BF16],
                scales_a: T.Tensor[(M, T.ceildiv(K_val, act_group_size)), FP32],
                scales_b: T.Tensor[(N_val, T.ceildiv(K_val, weight_group_size)), FP32],
            ):
                with T.Kernel(T.ceildiv(N_val, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
                    A_shared = T.alloc_shared((block_M, block_K), FP8)
                    B_fp4_shared = T.alloc_shared((block_N, block_K), FP4)
                    B_shared = T.alloc_shared((block_N, block_K), FP8)
                    C_shared = T.alloc_shared((block_M, block_N), BF16)
                    C_local = T.alloc_fragment((block_M, block_N), FP32)
                    C_local_accum = T.alloc_fragment((block_M, block_N), FP32)
                    scale_a_frag = T.alloc_fragment((block_M,), FP32)
                    scale_b_frag = T.alloc_fragment((block_N,), FP32)
                    T.use_swizzle(panel_size=10)
                    T.clear(C_local)
                    T.clear(C_local_accum)
                    K_iters = T.ceildiv(K_val, block_K)
                    for k in T.Pipelined(K_iters, num_stages=2):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[bx * block_N, k * block_K], B_fp4_shared, disable_tma=True)
                        for i, j in T.Parallel(block_N, block_K):
                            B_shared[i, j] = T.Cast(FP8, T.Cast(FP32, B_fp4_shared[i, j]))
                        for i in T.Parallel(block_N):
                            scale_b_frag[i] = T.Cast(FP32, scales_b[bx * block_N + i, k])
                        for i in T.Parallel(block_M):
                            scale_a_frag[i] = T.Cast(FP32, scales_a[by * block_M + i, k // n_sub])
                        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                        for i, j in T.Parallel(block_M, block_N):
                            C_local_accum[i, j] += C_local[i, j] * scale_a_frag[i] * scale_b_frag[j]
                        T.clear(C_local)
                    T.copy(C_local_accum, C_shared)
                    T.copy(C_shared, C[by * block_M, bx * block_N])
            return fp4_gemm_kernel_

        kernel = make_fp4_kernel()
        _aot_compile(kernel, os.path.join(OUTPUT_DIR, f"libfp4_gemm_{name}.so"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "act_quant":
        compile_act_quant()
    elif cmd == "fp8_gemm":
        compile_fp8_gemm()
    elif cmd == "fp4_gemm":
        compile_fp4_gemm()
    elif cmd == "hc":
        compile_hc_split_sinkhorn()
    elif cmd == "sparse_attn":
        compile_sparse_attn()
    elif cmd == "all":
        compile_act_quant()
        compile_fp8_gemm()
        compile_fp4_gemm()
        compile_hc_split_sinkhorn()
        compile_sparse_attn()
    else:
        print(f"unknown: {cmd}")
        sys.exit(1)
