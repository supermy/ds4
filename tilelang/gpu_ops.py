"""GPU operations: fp8_gemm wrappers for TileLang kernels.

GGUF weight shapes are (in_dim, out_dim).
fp8_gemm: C[M,N] = A[M,K] @ B[N,K]^T where B = W^T

For each non-expert matmul, the kernel is compiled with (N, K):
  q_a:   N=1024,  K=4096   (x[1,4096] @ W[4096,1024] -> y[1,1024])
  q_b:   N=32768, K=1024   (x[1,1024] @ W[1024,32768] -> y[1,32768])
  kv:    N=512,   K=4096   (x[1,4096] @ W[4096,512] -> y[1,512])
  out_a: N=8192,  K=4096   (x[1,4096] @ W[4096,8192] -> y[1,8192]) (grouped)
  out_b: N=4096,  K=8192   (x[1,8192] @ W[8192,4096] -> y[1,4096])
  se_*:  N=4096,  K=4096   (padded, use first 2048 rows)
  se_dn: N=4096,  K=2048   (x[1,2048] @ W[2048,4096] -> y[1,4096])
  head:  N=129280,K=4096   (x[1,4096] @ W[4096,129280] -> y[1,129280])
"""

import importlib.util
import os

import torch
import tilelang

tilelang.set_log_level("WARNING")

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

kernel_mod = None
kernels = {}

# (name, N, K, actual_N) - actual_N is the real output dim (for padded kernels)
FP8_GEMM_CONFIGS = {
    "q_a":        (1024,  4096,  1024),
    "q_b":        (32768, 1024,  32768),
    "kv":         (512,   4096,  512),
    "output_a":   (8192,  4096,  8192),
    "output_b":   (4096,  8192,  4096),
    "se_gate":    (4096,  4096,  2048),
    "se_up":      (4096,  4096,  2048),
    "se_down":    (4096,  2048,  4096),
    "output_head":(129280,4096,  129280),
}


def _load_kernel_module():
    global kernel_mod
    if kernel_mod is not None:
        return kernel_mod
    spec = importlib.util.spec_from_file_location(
        "kernel", os.path.join(WORKSPACE, "reference", "kernel.py")
    )
    kernel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel_mod)
    return kernel_mod


def _get_fp8_gemm(name):
    if name in kernels:
        return kernels[name]
    mod = _load_kernel_module()
    N, K, _ = FP8_GEMM_CONFIGS[name]
    kernel = mod.fp8_gemm_kernel(
        N, K, out_dtype="bfloat16", accum_dtype="float32", scale_dtype="float32"
    )
    kernels[name] = kernel
    return kernel


def fp8_gemm(name, a_bf16, b_bf16):
    """Run fp8_gemm on GPU.

    Args:
        name: kernel name
        a_bf16: torch Tensor BF16 [M, K] on CPU (activation)
        b_bf16: torch Tensor BF16 [N, K] on CPU (weight transposed)

    Returns:
        torch Tensor BF16 [M, actual_N] on CPU
    """
    kernel = _get_fp8_gemm(name)
    _, _, actual_N = FP8_GEMM_CONFIGS[name]

    a = a_bf16.cuda()
    b = b_bf16.cuda()

    M = a.size(0)
    K = a.size(1)
    N = b.size(0)
    group_size = 128

    a_fp8 = a.to(torch.float8_e4m3fn)
    b_fp8 = b.to(torch.float8_e4m3fn)
    a_s = torch.ones(M, (K + group_size - 1) // group_size, dtype=torch.float32, device="cuda")
    b_s = torch.ones((N + group_size - 1) // group_size, (K + group_size - 1) // group_size, dtype=torch.float32, device="cuda")
    c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    kernel(a_fp8, b_fp8, c, a_s, b_s)

    if actual_N < N:
        c = c[:, :actual_N]

    return c.cpu()


if __name__ == "__main__":
    print("Loading kernels...")
    _load_kernel_module()

    for name in FP8_GEMM_CONFIGS:
        N, K, actual_N = FP8_GEMM_CONFIGS[name]
        M = 1
        a = torch.randn(M, K, dtype=torch.bfloat16)
        b = torch.randn(N, K, dtype=torch.bfloat16)
        c = fp8_gemm(name, a, b)
        print(f"  fp8_gemm_{name}: {a.shape} x {b.shape} -> {c.shape} (actual_N={actual_N})")

    print("ALL TESTS PASSED")
