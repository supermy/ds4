# 专家 MoE GPU 加速方案分析

## 当前瓶颈

专家 MoE 占 decode 时间 **88%**（~500ms/token），是绝对瓶颈。

专家权重格式：
- `ffn_gate_exps`: IQ2_XXS (2.06 bpw), shape [256, 4096, 2048]
- `ffn_up_exps`: IQ2_XXS (2.06 bpw), shape [256, 4096, 2048]
- `ffn_down_exps`: Q2_K (2.75 bpw), shape [256, 2048, 4096]

每次 decode 激活 6/256 个 expert，每个 expert 做 3 次 matvec。

---

## 方案 A：cuBLAS BF16 matmul

### 流程
```
GGUF IQ2_XXS/Q2_K block → CPU 反量化 → BF16 vector → cudaMemcpy → GPU cuBLAS gemv → cudaMemcpy → CPU
```

### 可行性分析

| 维度 | 评估 |
|------|------|
| **实现复杂度** | 低。cuBLAS 是成熟 API，只需调用 `cublasGemmEx` |
| **GPU 内存需求** | 低。BF16 激活向量只需 ~8KB，权重通过 PCIe 零拷贝访问 |
| **数据传输** | 每层 6 expert × 3 matvec = 18 次 CPU→GPU→CPU 传输 |
| **PCIe 带宽** | 18 × (8KB + 8KB) = 288KB/层 × 43 层 = 12MB/token，~0.2ms |
| **GPU 计算** | cuBLAS BF16 gemv: ~0.01ms/matvec |
| **CPU 反量化** | IQ2_XXS: ~0.5ms/matvec（当前瓶颈） |

### 性能预估

| 步骤 | 当前 CPU | 方案 A GPU |
|------|---------|-----------|
| 反量化 IQ2_XXS→BF16 | ~0.5 ms | ~0.5 ms (CPU) |
| cudaMemcpy H2D | 0 | ~0.01 ms |
| cuBLAS gemv | ~0.5 ms | ~0.01 ms |
| cudaMemcpy D2H | 0 | ~0.01 ms |
| **单 matvec** | **~1.0 ms** | **~0.53 ms** |
| **43层×6expert×3matvec** | **~774 ms** | **~410 ms** |

**加速比**: ~1.9x（CPU 反量化仍是瓶颈）

### 问题

**CPU 反量化仍是瓶颈**。IQ2_XXS 反量化复杂度高，每个 block 需要查表、位操作、缩放。

---

## 方案 B：在线反量化→FP8→fp8_gemm

### 流程
```
GGUF IQ2_XXS/Q2_K → GPU kernel 反量化 → FP8 → fp8_gemm → BF16 output
```

### 可行性分析

| 维度 | 评估 |
|------|------|
| **实现复杂度** | 高。需要写 CUDA kernel 反量化 IQ2_XXS/Q2_K |
| **GPU 内存需求** | 中。需要 FP8 中间缓冲区 ~4KB/expert |
| **融合潜力** | 高。反量化+FP8量化+fp8_gemm 可融合为单 kernel |
| **TileLang 支持** | 需要自定义 kernel，官方无 IQ2_XXS/Q2_K 反量化 |

### 性能预估

假设 GPU 反量化 + FP8 量化 + fp8_gemm 融合：

| 步骤 | 时间 |
|------|------|
| GPU 反量化 IQ2_XXS→BF16 | ~0.05 ms |
| GPU BF16→FP8 量化 | ~0.01 ms |
| GPU fp8_gemm | ~0.01 ms |
| **单 matvec 融合** | **~0.07 ms** |
| **43层×6×3** | **~54 ms** |

**加速比**: ~14x（相比 CPU 774ms）

### 问题

1. **需要自定义 CUDA kernel**：IQ2_XXS/Q2_K 反量化逻辑复杂
2. **TileLang 不原生支持**：需要手写 CUDA 或用 TileLang DSL 实现

---

## 方案 C：FP4 GEMM（官方 kernel）

### 流程
```
GGUF IQ2_XXS/Q2_K → CPU/GPU 反量化 → BF16 → FP4 量化 → fp4_gemm
```

### 可行性分析

官方 `fp4_gemm` 需要：
- 激活：FP8 (per-128 block scale)
- 权重：FP4 (per-32 E8M0 scale)

专家权重在 GGUF 中是 IQ2_XXS/Q2_K，不是 FP4。需要：
1. 离线转换 GGUF → FP4 格式（需要新工具）
2. 或在线反量化→BF16→FP4（开销大）

### 性能预估

| 步骤 | 时间 |
|------|------|
| GPU 反量化→BF16 | ~0.05 ms |
| GPU BF16→FP4 量化 | ~0.02 ms |
| GPU fp4_gemm | ~0.005 ms |
| **单 matvec** | **~0.075 ms** |
| **43层×6×3** | **~58 ms** |

**加速比**: ~13x

### 问题

1. **需要离线模型转换**：GGUF → FP4 格式
2. **或在线量化开销**：BF16→FP4 量化有额外开销
3. **TileLang fp4_gemm 已编译**：但 N=2048 编译失败，需要 workaround

---

## 方案对比

| 方案 | 加速比 | 实现复杂度 | GPU 内存 | 依赖 |
|------|--------|-----------|---------|------|
| A: cuBLAS BF16 | 1.9x | 低 | 低 | cuBLAS |
| B: FP8 融合 | 14x | 高 | 中 | 自定义 CUDA |
| C: FP4 GEMM | 13x | 中 | 中 | 模型转换/自定义量化 |

---

## 推荐方案

### 短期（快速收益）：方案 A + 优化反量化

1. **优化 CPU 反量化**：SIMD/多线程加速 IQ2_XXS/Q2_K 反量化
2. **cuBLAS BF16 gemv**：GPU 计算部分
3. **预期加速**: 2-3x

### 中期（最大收益）：方案 B 自定义 CUDA kernel

1. **写 CUDA kernel**：IQ2_XXS/Q2_K 反量化 + BF16→FP8 量化 + fp8_gemm 融合
2. **或用 TileLang DSL**：定义反量化+量化+gemm 融合 kernel
3. **预期加速**: 10-15x

### 长期（最佳）：离线模型转换

1. **转换工具**：GGUF IQ2_XXS/Q2_K → FP4/FP8 格式
2. **直接加载 FP4 权重**：无需在线反量化
3. **预期加速**: 15-20x

---

## 下一步建议

**立即可做**：优化 CPU 反量化（SIMD），预期 2x 加速

**需要开发**：
1. CUDA kernel: `iq2_xxs_dequant_fp8_kernel` + `q2_k_dequant_fp8_kernel`
2. 融合 kernel: `dequant_quant_gemm_fused`

是否继续实现方案 A（cuBLAS BF16）作为快速优化？
