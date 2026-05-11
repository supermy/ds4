"""Test fp8_gemm AOT kernel via ctypes to verify parameter order and precision."""
import torch
import ctypes
import sys
import os

def test_fp8_gemm():
    K, N = 4096, 1024
    M = 1

    torch.manual_seed(42)
    x_bf16 = torch.randn(M, K, dtype=torch.bfloat16).cuda()
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16).cuda()

    ref = x_bf16.float() @ w_bf16.T.float()

    x_abs = x_bf16.float().abs().reshape(M, K // 128, 128).amax(dim=-1)
    x_scale_e8m0 = (x_abs / 448.0).to(torch.float8_e8m0fnu).view(torch.uint8)
    x_fp8 = (x_bf16.float() / x_scale_e8m0.float()).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)

    w_abs = w_bf16.float().abs().reshape(N, K // 128, 128).amax(dim=-1)
    w_scale_e8m0 = (w_abs / 448.0).to(torch.float8_e8m0fnu).view(torch.uint8)
    w_fp8 = (w_bf16.float() / w_scale_e8m0.float()).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)

    c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    print(f"x_fp8: {x_fp8.shape} {x_fp8.dtype}")
    print(f"x_scale: {x_scale_e8m0.shape} {x_scale_e8m0.dtype}")
    print(f"w_fp8: {w_fp8.shape} {w_fp8.dtype}")
    print(f"w_scale: {w_scale_e8m0.shape} {w_scale_e8m0.dtype}")
    print(f"c: {c.shape} {c.dtype}")

    sys.path.insert(0, "reference")
    import kernel as kernel_mod

    fp8_gemm_k = kernel_mod.fp8_gemm_kernel(N, K, scale_dtype="float8_e8m0fnu")

    print("\n--- Test 1: A, B, C, scales_a, scales_b (prim_func order) ---")
    try:
        c1 = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        fp8_gemm_k(x_fp8.view(torch.float8_e4m3fn), w_fp8.view(torch.float8_e4m3fn),
                    c1, x_scale_e8m0.view(torch.float8_e8m0fnu), w_scale_e8m0.view(torch.float8_e8m0fnu))
        diff = (ref - c1.float()).abs()
        print(f"Max diff: {diff.max().item():.4f}, Mean diff: {diff.mean().item():.4f}")
        print(f"Relative error: {(diff / (ref.abs() + 1e-6)).mean().item():.6f}")
    except Exception as e:
        print(f"FAILED: {e}")

    print("\n--- Test 2: A, scales_a, B, scales_b, C (old C order) ---")
    try:
        c2 = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        fp8_gemm_k(x_fp8.view(torch.float8_e4m3fn), x_scale_e8m0.view(torch.float8_e8m0fnu),
                    w_fp8.view(torch.float8_e4m3fn), w_scale_e8m0.view(torch.float8_e8m0fnu), c2)
        diff = (ref - c2.float()).abs()
        print(f"Max diff: {diff.max().item():.4f}, Mean diff: {diff.mean().item():.4f}")
        print(f"Relative error: {(diff / (ref.abs() + 1e-6)).mean().item():.6f}")
    except Exception as e:
        print(f"FAILED: {e}")

    print("\n--- Test 3: Use act_quant for activation quant ---")
    try:
        x_fp8_aq, x_scale_aq = kernel_mod.act_quant(x_bf16, block_size=128, scale_dtype=torch.float8_e8m0fnu)
        print(f"x_fp8_aq: {x_fp8_aq.shape} {x_fp8_aq.dtype}")
        print(f"x_scale_aq: {x_scale_aq.shape} {x_scale_aq.dtype}")

        c3 = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        fp8_gemm_k(x_fp8_aq, w_fp8.view(torch.float8_e4m3fn), c3,
                    x_scale_aq, w_scale_e8m0.view(torch.float8_e8m0fnu))
        diff = (ref - c3.float()).abs()
        print(f"Max diff: {diff.max().item():.4f}, Mean diff: {diff.mean().item():.4f}")
        print(f"Relative error: {(diff / (ref.abs() + 1e-6)).mean().item():.6f}")
    except Exception as e:
        print(f"FAILED: {e}")

    print("\n--- Test 4: Use act_quant for both activation and weight ---")
    try:
        x_fp8_aq, x_scale_aq = kernel_mod.act_quant(x_bf16, block_size=128, scale_dtype=torch.float8_e8m0fnu)
        w_fp8_aq, w_scale_aq = kernel_mod.act_quant(w_bf16, block_size=128, scale_dtype=torch.float8_e8m0fnu)
        print(f"w_scale_aq: {w_scale_aq.shape} {w_scale_aq.dtype}")

        c4 = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        fp8_gemm_k(x_fp8_aq, w_fp8_aq, c4, x_scale_aq, w_scale_aq)
        diff = (ref - c4.float()).abs()
        print(f"Max diff: {diff.max().item():.4f}, Mean diff: {diff.mean().item():.4f}")
        print(f"Relative error: {(diff / (ref.abs() + 1e-6)).mean().item():.6f}")
    except Exception as e:
        print(f"FAILED: {e}")

if __name__ == "__main__":
    test_fp8_gemm()
