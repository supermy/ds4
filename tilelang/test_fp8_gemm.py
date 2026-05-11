"""Test fp8_gemm kernel with random data."""
import importlib.util
import torch
import tilelang

spec = importlib.util.spec_from_file_location("kernel", "reference/kernel.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

M, N, K = 1, 32768, 4096
kernel = mod.fp8_gemm_kernel(N, K, out_dtype="bfloat16", accum_dtype="float32", scale_dtype="float32")

a_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
b_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
a = a_bf16.to(torch.float8_e4m3fn)
b = b_bf16.to(torch.float8_e4m3fn)
c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
a_s = torch.ones(M, (K + 127) // 128, dtype=torch.float32, device="cuda")
b_s = torch.ones((N + 127) // 128, (K + 127) // 128, dtype=torch.float32, device="cuda")

kernel(a, b, c, a_s, b_s)
print(f"output shape: {c.shape}, dtype: {c.dtype}, norm: {c.float().norm():.4f}")
print("SUCCESS")
