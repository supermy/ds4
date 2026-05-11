# DS4 TileLang 本地推理后端实现规范

基于 DeepSeek 官方推理代码 (`reference/kernel.py`, `reference/model.py`)、
现有 CPU 参考后端（`ds4.c` 中 `generate_raw_swa_cpu` 等函数）和 Metal 后端实现。

## 1. 目标

在 CUDA Docker 环境中，使用 TileLang 后端加载 GGUF 模型文件，完成端到端推理。
两条推理路径（prefill + decode）能跑通并产出正确 token。

## 2. 参考架构

### 2.1 DeepSeek 官方推理架构 (reference/)

官方推理使用 **Safetensors + BF16/FP8/FP4** 格式，核心内核：

| 内核 | 文件 | 功能 |
|------|------|------|
| `act_quant` | kernel.py:40-125 | BF16→FP8 块量化 (block_size=128)，支持 inplace 量化+反量化 |
| `fp4_act_quant` | kernel.py:128-200 | BF16→FP4 块量化 (block_size=32)，用于 Indexer |
| `fp8_gemm` | kernel.py:203-273 | FP8×FP8 矩阵乘法，per-128 block scale |
| `fp4_gemm` | kernel.py:441-535 | FP8×FP4 矩阵乘法，act per-128 scale + weight per-32 E8M0 scale |
| `sparse_attn` | kernel.py:276-368 | 稀疏注意力：index gather + online softmax + attn_sink |
| `hc_split_sinkhorn` | kernel.py:371-438 | HC Sinkhorn 归一化：pre/post/comb 分裂 |

### 2.2 官方模型前向传播 (reference/model.py)

```
Transformer.forward(input_ids, start_pos):
  h = embed(input_ids)                          # [b,s,d]
  h = h.unsqueeze(2).repeat(1,1,hc_mult,1)      # [b,s,hc,d] HC-expand

  for layer in layers:                           # 43 layers
    # --- HC Pre (Attention) ---
    residual = h
    h_flat = h.flatten(2).float()
    rsqrt = rsqrt(h_flat².mean(-1) + eps)
    mixes = linear(h_flat, hc_attn_fn) * rsqrt   # [b,s,mix_hc]
    pre, post, comb = hc_split_sinkhorn(mixes, hc_attn_scale, hc_attn_base, hc_mult, iters, eps)
    h = sum(pre.unsqueeze(-1) * residual, dim=2)  # [b,s,d] HC weighted sum

    # --- Attention ---
    h = attn_norm(h)
    qr = q_norm(wq_a(h))                         # LoRA Q: [b,s,1024]
    q = wq_b(qr).unflatten(-1, (heads,head_dim))  # [b,s,h,d]
    q *= rsqrt(q².mean(-1) + eps)                 # head RMS norm
    apply_rotary_emb(q[...,-rd:], freqs_cis)

    kv = kv_norm(wkv(h))                          # [b,s,d]
    apply_rotary_emb(kv[...,-rd:], freqs_cis)
    act_quant(kv[...,:-rd], 64, inplace=True)     # FP8-simulate non-rope dims

    # KV cache store + compressor + indexer
    topk_idxs = window_topk + compress_topk

    o = sparse_attn(q, kv, attn_sink, topk_idxs, scale)
    apply_rotary_emb(o[...,-rd:], freqs_cis, inverse=True)

    # --- Attention Output (grouped LoRA) ---
    o = o.view(b,s,groups,-1)
    wo_a = wo_a.weight.view(groups, lora_rank, -1)
    o = einsum("bsgd,grd->bsgr", o, wo_a)        # [b,s,groups,lora_rank]
    h = wo_b(o.flatten(2))                         # [b,s,d]

    # --- HC Post (Attention) ---
    h = post.unsqueeze(-1)*h.unsqueeze(-2) + sum(comb.unsqueeze(-1)*residual.unsqueeze(-2), dim=2)
    # h: [b,s,hc,d]

    # --- HC Pre (FFN) ---
    residual = h
    (same as HC Pre Attention but with hc_ffn_fn/scale/base)
    h = sum(pre.unsqueeze(-1) * residual, dim=2)   # [b,s,d]

    # --- FFN (MoE) ---
    h = ffn_norm(h)
    weights, indices = gate(h, input_ids)          # top-k routing
    y = sum(expert_i(h) * weight_i)                # routed experts
    y += shared_expert(h)                           # + shared expert
    h = y

    # --- HC Post (FFN) ---
    (same as HC Post Attention but with ffn post/comb)

  # --- Output Head ---
  h_flat = h.flatten(2).float()
  rsqrt = rsqrt(h_flat².mean(-1) + eps)
  mixes = linear(h_flat, hc_head_fn) * rsqrt
  pre = sigmoid(mixes * hc_head_scale + hc_head_base) + eps
  h = sum(pre.unsqueeze(-1) * h, dim=2)            # [b,s,d]
  logits = linear(norm(h)[:,-1].float(), head.weight)
```

### 2.3 官方量化格式 (Safetensors)

| 权重 | 量化 | 说明 |
|------|------|------|
| wq_a, wkv, norms | BF16 | 无量化 |
| wq_b, head | FP8 (e4m3) | per-128 block scale (E8M0) |
| wo_a | BF16 (fused) | 原始 FP8，convert.py 中融合 scale 后转 BF16 |
| wo_b | BF16 | 无量化 |
| experts (routed) | FP4 (e2m1) 或 FP8 | per-32 E8M0 scale |
| shared_expert | BF16 | 无量化 |
| hc_fn, hc_scale, hc_base | FP32 | HC 参数 |
| compressor wkv/wgate | FP32 | 压缩器参数 |
| compressor ape | FP32 | 位置编码 |

### 2.4 GGUF vs Safetensors 量化差异

| 方面 | 官方 (Safetensors) | GGUF (本项目) |
|------|-------------------|--------------|
| 权重格式 | FP8/FP4/BF16 | Q8_0/IQ2_XXS/Q2_K/F16/F32 |
| 激活量化 | FP8 (per-128 block) | 无 (F32) |
| KV 量化 | FP8-simulate (inplace) | FP8 (自定义格式) |
| 模型加载 | safetensors 直接加载 | mmap + GGUF 解析 |
| 分布式 | 支持 TP | 单 GPU |

### 2.5 GGUF 模型实际量化类型映射

模型文件名 `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf`
编码了各组件的量化类型：

| GGUF tensor | 量化类型 | 大小/层 | 分类 |
|-------------|----------|---------|------|
| `token_embd.weight` | IQ2_XXS | ~0.7 GB | 全局 |
| `output.weight` | Q8_0 | ~0.5 GB | 全局 |
| `blk.*.ffn_gate_exps.weight` | IQ2_XXS | ~528 MB | **专家** |
| `blk.*.ffn_up_exps.weight` | IQ2_XXS | ~528 MB | **专家** |
| `blk.*.ffn_down_exps.weight` | Q2_K | ~704 MB | **专家** |
| `blk.*.attn_q_b.weight` | Q8_0 | ~33 MB | 非专家 |
| `blk.*.attn_output_a.weight` | Q8_0 | ~266 MB | 非专家 |
| `blk.*.ffn_gate_shexp.weight` | Q8_0 | ~8 MB | 非专家 |
| `blk.*.ffn_up_shexp.weight` | Q8_0 | ~8 MB | 非专家 |
| `blk.*.ffn_down_shexp.weight` | Q8_0 | ~8 MB | 非专家 |
| `blk.*.attn_kv.weight` | F16 | ~4 MB | 非专家 |
| `blk.*.attn_q_a.weight` | F16 | ~8 MB | 非专家 |
| `blk.*.attn_norm.weight` | F32 | <1 MB | 非专家 |
| `blk.*.hc_attn_fn.weight` | F32 | <1 MB | 非专家 |
| `blk.*.hc_attn_scale.weight` | F32 | <1 MB | 非专家 |
| `blk.*.hc_attn_base.weight` | F32 | <1 MB | 非专家 |
| `blk.*.attn_compressor_*` | F32 | ~2 MB | 非专家 |

**43 层汇总**：

| 类别 | GGUF 总大小 | 占比 |
|------|-----------|------|
| 专家 (routed) | **~75.7 GB** | **93%** |
| 非专家 (attention + shared + HC) | **~17.5 GB** | 7% |
| 全局 (embed + output) | ~2 GB | - |

**注意**: 以上映射需在 Phase 1 中通过 `gguf_type_name()` 从实际模型文件验证。

## 3. 环境约束

| 项目 | 值 |
|------|-----|
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM, SM120 (Blackwell) |
| Docker 镜像 | `nvcr.io/nvidia/pytorch:25.05-py3` |
| 模型文件 | `/mnt/shared_data/models/antirez-ds4-macos/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf` (81 GB) |
| TileLang | >= 0.1.9 (Docker 内安装) |
| TileKernels | `github.com/deepseek-ai/TileKernels` (参考，Phase 2 可选) |
| CUDA | >= 13.1 (Docker 镜像内) |
| SM 架构 | SM120 (Blackwell)，兼容 TileLang/TileKernels |

### 3.1 VRAM 预算

- 权重: 0 GB (cudaHostRegister pinned memory, PCIe 零拷贝)
- KV Cache: ~1.5 GB (43 层 × 2 × 32768 × 576 × FP8)
- 压缩 KV: ~0.4 GB
- 激活 scratch: ~0.5 GB
- **总计**: ~2.4 GB VRAM → 16 GB 足够

### 3.2 性能预期

- PCIe 5.0 x16 带宽: ~64 GB/s (RTX 5060 Ti)
- Decode 速度预估: 1-5 tok/s (CPU fallback), 10-20 tok/s (非专家 GPU + 专家 CPU)
- Prefill 速度: 取决于 batch size 和序列长度

## 4. 实施策略

### 4.1 两阶段实施

**阶段 1: 复用现有 CPU 推理路径 (MVP)**

核心思路：`ds4_engine_generate_argmax` 中，非 Metal 后端已经走
`generate_raw_swa_cpu` 路径（内部调用 `forward_token_raw_swa_cpu_decode_scratch`
和 `prefill_layer_major_cpu`）。Phase 1 只需：

1. 添加 `DS4_BACKEND_TILELANG` 枚举值和 CLI 集成
2. 确保 `ds4_engine_generate_argmax` 在 TileLang 后端下走现有 CPU 路径
3. 在 Docker 中编译运行，验证端到端推理正确

**关键发现**：现有代码 `ds4_engine_generate_argmax` 的 else 分支已经处理非 Metal 后端：
```c
if (e->backend == DS4_BACKEND_METAL) {
    return generate_metal_graph_raw_swa(...);
}
return generate_raw_swa_cpu(...);  // TileLang 自动走这里
```

因此 Phase 1 **不需要修改 session API**，不需要新增 `ds4_kv_cache`/`ds4_cpu_decode_scratch`
到 `ds4_session`。`generate_raw_swa_cpu` 内部自行分配和管理这些资源。

**阶段 2: 非专家 GPU 加速 + 专家 CPU (混合推理)**

核心策略：**GGUF 统一加载，非专家权重走 GPU，专家权重走 CPU**。

```
每层 forward pass:
  HC pre/post     → GPU (hc_split_sinkhorn)     [小权重, F32]
  Attention       → GPU (fp8_gemm + sparse_attn) [Q8_0→BF16→FP8]
  FFN MoE routing → CPU (layer_routed_moe_one)   [IQ2_XXS/Q2_K, 已有]
  FFN MoE experts → CPU (IQ2_XXS/Q2_K matvec)    [占 93% 权重, 保持现有]
  Shared expert   → GPU (fp8_gemm)               [Q8_0→BF16→FP8]
```

**为什么不把专家也搬上 GPU？**

| 方案 | 复杂度 | 需要移植的内核 | 性能预期 |
|------|--------|--------------|---------|
| 非专家 GPU + 专家 CPU | 低 | 4 个 (fp8_gemm, sparse_attn, hc, act_quant) | 10-20 tok/s |
| 全部 GPU | 高 | 7+ 个 (含 fp4_gemm, MoE 自定义) | 30-80 tok/s |

专家权重占 93% 但每次只激活 6/256 个 expert，CPU matvec 开销可控。
先做低复杂度方案跑通，后续再考虑全部 GPU。

### 4.2 现有 CPU 后端可复用代码

| 功能 | 函数 | 位置 | 状态 |
|------|------|------|------|
| GGUF 加载 | `model_open()` | ds4.c:1174 | ✅ 直接复用 |
| 权重绑定 | `weights_bind()` | ds4.c:2429 | ✅ 直接复用 |
| Q8_0 matvec | `matvec_q8_0()` | ds4.c:3345 | ✅ Phase 1 复用, Phase 2 替换为 GPU |
| IQ2_XXS pair dot | `ds4_vec_dot_iq2_xxs_pair_q8_K()` | ds4.c:1757 | ✅ 始终 CPU |
| Q2_K dot | `ds4_vec_dot_q2_K_q8_K()` | ds4.c:1548 | ✅ 始终 CPU |
| F16 matvec | `matvec_f16()` | ds4.c:2620 | ✅ Phase 1 复用, Phase 2 替换为 GPU |
| F32 matvec | `matvec_f32()` | ds4.c | ✅ Phase 1 复用, Phase 2 替换为 GPU |
| HC Sinkhorn | `hc_split_sinkhorn_one()` | ds4.c:4037 | ✅ Phase 1 复用, Phase 2 替换为 GPU |
| RMSNorm | `rms_norm_*()` | ds4.c | ✅ 始终 CPU (权重小, 非瓶颈) |
| RoPE | `rope_tail_layer_inplace()` | ds4.c | ✅ 始终 CPU (权重小, 非瓶颈) |
| MoE routing | `layer_routed_moe_one()` | ds4.c | ✅ 始终 CPU (专家权重 IQ2_XXS/Q2_K) |
| CPU generate | `generate_raw_swa_cpu()` | ds4.c:~15300 | ✅ Phase 1 复用 |
| CPU decode | `forward_token_raw_swa_cpu_decode_scratch()` | ds4.c:7380 | ✅ Phase 1 复用 |
| CPU prefill | `prefill_layer_major_cpu()` | ds4.c:7432 | ✅ Phase 1 复用 |
| Tokenizer | `ds4_tokenize_text()` | ds4.c:13963 | ✅ 直接复用 |
| Sampling | `sample_full_vocab()` | ds4.c:14232 | ✅ 直接复用 |

### 4.3 需要新增的代码 (Phase 1)

| 功能 | 文件 | 说明 | 改动量 |
|------|------|------|--------|
| `DS4_BACKEND_TILELANG` 枚举 | ds4.h | 在 `ds4_backend` 枚举中添加 | 1 行 |
| `ds4_backend_name()` | ds4.c | 添加 `backend == DS4_BACKEND_TILELANG ? "tilelang"` 分支 | 2 行 |
| `parse_backend()` | ds4_cli.c | 添加 `"tilelang"` 解析，否则 `exit(2)` | 2 行 |
| `usage()` | ds4_cli.c | 添加 tilelang 说明 | 1 行 |
| Makefile | Makefile | Linux 编译路径（已有 `-lm -pthread`，Phase 1 不需 `-ldl`） | ~5 行 |
| Dockerfile | Dockerfile | Docker 环境 | ~5 行 |
| run_docker.sh | run_docker.sh | Docker 启动脚本 | ~5 行 |

**不需要修改的代码**（TileLang 自动走现有 CPU 路径）：

| 函数 | 原因 |
|------|------|
| `ds4_engine_generate_argmax` | else 分支已走 `generate_raw_swa_cpu`，TileLang 自动匹配 |
| `ds4_engine_open` | 非 Metal 自动走 CPU mmap，TileLang 自动匹配 |
| `ds4_context_memory_estimate` | `DS4_NO_METAL` 版本已 `(void)backend`，忽略后端参数 |
| `generate_raw_swa_cpu` | 内部自行分配 `ds4_kv_cache` + `ds4_cpu_decode_scratch` |

**Phase 1 总改动量**: ~20 行

### 4.4 内核映射: Metal → TileLang (Phase 2)

**非专家权重 → GPU (TileLang)**：

| 计算步骤 | Metal Shader | TileLang 内核 | 说明 |
|---------|-------------|--------------|------|
| Q/KV 投影 | dense.metal | fp8_gemm | Q8_0→BF16→FP8, F16→BF16→FP8 |
| Attention | flash_attn.metal | sparse_attn | 稀疏注意力 decode |
| Output 投影 | dense.metal | fp8_gemm | Q8_0→BF16→FP8 |
| Shared expert | dense.metal | fp8_gemm | Q8_0→BF16→FP8 |
| HC Sinkhorn | dsv4_hc.metal | hc_split_sinkhorn | F32 权重 |
| KV 量化 | dsv4_kv.metal | act_quant | BF16→FP8 |
| Output head | dense.metal | fp8_gemm | Q8_0→BF16→FP8 |

**专家权重 → CPU (现有代码)**：

| 计算步骤 | 函数 | 量化格式 | 说明 |
|---------|------|---------|------|
| MoE routing | `layer_routed_moe_one()` | IQ2_XXS/Q2_K | 保持现有 CPU 路径 |
| Expert gate | `ds4_vec_dot_iq2_xxs_pair_q8_K()` | IQ2_XXS | 保持现有 CPU 路径 |
| Expert up | `ds4_vec_dot_iq2_xxs_pair_q8_K()` | IQ2_XXS | 保持现有 CPU 路径 |
| Expert down | `ds4_vec_dot_q2_K_q8_K()` | Q2_K | 保持现有 CPU 路径 |

### 4.5 量化格式支持路线

| 格式 | Phase 1 (全 CPU) | Phase 2 (非专家 GPU + 专家 CPU) |
|------|-----------------|-------------------------------|
| F32 | ✅ 已有 | CPU (HC/norm, 权重小) |
| F16 | ✅ 已有 | CPU→BF16→FP8→GPU (attn_q_a, attn_kv) |
| Q8_0 | ✅ 已有 | CPU 反量化→BF16→FP8→GPU (attn_q_b, attn_output_a, shared_expert, output) |
| IQ2_XXS | ✅ 已有 | **始终 CPU** (专家权重, 占 93%) |
| Q2_K | ✅ 已有 | **始终 CPU** (专家权重) |
| FP8 (e4m3) | 不需要 | 移植官方 fp8_gemm (非专家 matmul) |

Phase 2 非专家在线反量化流程：
```
GGUF Q8_0 block → CPU 反量化 → BF16 vector → act_quant → FP8 → fp8_gemm (GPU)
GGUF F16 block  → CPU 转换  → BF16 vector → act_quant → FP8 → fp8_gemm (GPU)
```

Phase 2 专家权重保持 CPU 路径：
```
GGUF IQ2_XXS block → ds4_vec_dot_iq2_xxs_pair_q8_K() → F32 result (CPU)
GGUF Q2_K block    → ds4_vec_dot_q2_K_q8_K()          → F32 result (CPU)
```

**优点**：
- 不需要修改 GGUF 模型文件
- 不需要 Safetensors 文件
- 不需要移植 fp4_gemm（专家保持 CPU）
- 非专家 GPU 加速覆盖 attention decode 瓶颈
- 代码改动最小

### 4.6 性能分析

Decode 阶段各步骤时间占比（CPU 基线）：

| 步骤 | 时间占比 | Phase 2 方案 |
|------|---------|-------------|
| Attention (Q/KV/O 投影) | ~30% | GPU fp8_gemm (~10x 加速) |
| Attention (sparse_attn) | ~10% | GPU sparse_attn (~5x 加速) |
| HC Sinkhorn | ~5% | GPU hc_split_sinkhorn (~5x 加速) |
| FFN MoE (routed experts) | ~40% | CPU (保持不变) |
| FFN Shared expert | ~5% | GPU fp8_gemm (~10x 加速) |
| 其他 (norm, rope, etc.) | ~10% | CPU (保持不变) |

**预估加速**：Attention+HC+Shared 占 ~50%，GPU 加速 ~8x → 整体 ~2-3x 提升
**Phase 2 预估速度**：1-5 tok/s × 2-3x = **3-15 tok/s**

## 5. 核心差距与修复方案

### 5.1 缺少 DS4_BACKEND_TILELANG 枚举 (Critical)

**现状**: `ds4_backend` 枚举只有 `DS4_BACKEND_METAL` 和 `DS4_BACKEND_CPU`
**方案**: 添加 `DS4_BACKEND_TILELANG`，修改 `ds4_backend_name()`、CLI 解析、engine open 逻辑
**改动**: ds4.h 1 行，ds4_cli.c ~5 行

### 5.2 Makefile 缺少 TileLang 编译路径 (High)

**现状**: Makefile 只有 Darwin（Metal）和 Linux（`DS4_NO_METAL`）两条路径
**方案**: 添加 `DS4_BACKEND_TILELANG` 编译选项，Linux 下链接 `-lm -lpthread -ldl`
**改动**: Makefile ~5 行

### 5.3 Session API 在 DS4_NO_METAL 下不可用 (Medium)

**现状**: `ds4_session_sync` 和 `ds4_session_eval` 在 `DS4_NO_METAL` 编译路径下直接返回错误。
但 Phase 1 使用 `ds4_engine_generate_argmax` → `generate_raw_swa_cpu` 路径，不经过 session API，
因此 **Phase 1 不需要修复此问题**。

**Phase 2 方案**: 在引入 GPU 内核时，为 TileLang 后端实现 session 级别的推理路径：
- `ds4_session` 新增 `ds4_kv_cache`、`ds4_cpu_decode_scratch` 字段
  （已有 `logits`、`checkpoint`、`checkpoint_valid`）
- `ds4_session_sync`: 调用 `prefill_layer_major_cpu()` 进行 prefill
- `ds4_session_eval`: 调用 `forward_token_raw_swa_cpu_decode_scratch()` 进行 decode

### 5.4 无 TileLang GPU 内核 (Medium)

**现状**: 所有计算走 CPU fallback
**方案**: Phase 2 移植 4 个核心内核（fp8_gemm, sparse_attn, hc_split_sinkhorn, act_quant），
仅加速非专家计算，专家保持 CPU

## 6. 官方内核移植计划 (Phase 2)

### 6.1 需要移植的内核 (按优先级)

1. **fp8_gemm** (kernel.py:203-273) — 最高优先级，替代非专家 Q8_0/F16 matmul
2. **sparse_attn** (kernel.py:276-368) — 高优先级，替代 CPU attention decode
3. **hc_split_sinkhorn** (kernel.py:371-438) — 高优先级，替代 CPU HC
4. **act_quant** (kernel.py:40-125) — 中优先级，在线 BF16→FP8 量化

**不需要移植的内核**：
- ~~fp4_gemm~~ — 专家权重保持 CPU IQ2_XXS/Q2_K，不需要 FP4
- ~~fp4_act_quant~~ — 不需要 FP4 量化

### 6.2 AOT 编译流程

```
tilelang/kernel.py → @tilelang.jit → .so 文件 → dlopen → C 函数指针
```

1. 将官方 `kernel.py` 中的内核函数复制到 `tilelang/` 目录
2. 使用 `tilelang.compile()` AOT 编译为 .so
3. 在 C 层通过 `dlopen` 加载 .so（纯 C，不引入 C++ 依赖）
4. 通过函数指针调用 GPU 内核

### 6.3 在线反量化集成 (非专家权重)

Phase 2 中，非专家的 Q8_0/F16 权重需要在线转换为 FP8 才能喂给 fp8_gemm：

```
C 层调用流程（非专家 matmul）：
1. 从 GGUF mmap 读取 Q8_0/F16 block
2. CPU 反量化为 BF16 vector（复用现有 dequantize 代码）
3. 调用 act_quant .so 将 BF16→FP8（GPU 加速量化）
4. 调用 fp8_gemm .so 执行 FP8×FP8 矩阵乘法
5. 返回 BF16 结果
```

```
C 层调用流程（专家 matmul，保持不变）：
1. 从 GGUF mmap 读取 IQ2_XXS/Q2_K block
2. CPU matvec（复用现有 ds4_vec_dot_iq2_xxs_pair_q8_K / ds4_vec_dot_q2_K_q8_K）
3. 返回 F32 结果
```

### 6.4 TileKernels 库集成

TileKernels 提供了更完整的内核集合：
- `mhc/`: Sinkhorn, expand, pre/post, norm_fn
- `moe/`: top-k gate, expand/reduce, scoring
- `quant/`: FP8/FP4/E5M6 量化, SwiGLU+量化融合
- `transpose/`: 批量转置

RTX 5060 Ti 为 SM120 (Blackwell)，TileKernels 兼容。Phase 2 可选集成 TileKernels
以获得更完整的内核集合和更好的性能。

## 7. Docker 环境搭建

### 7.1 Dockerfile

```dockerfile
FROM nvcr.io/nvidia/pytorch:25.05-py3
RUN pip install tilelang>=0.1.9
WORKDIR /workspace
```

### 7.2 运行命令

```bash
docker run --gpus all --rm -it \
  -v /data/ai/ds4:/workspace \
  -v /mnt/shared_data/models:/models:ro \
  nvcr.io/nvidia/pytorch:25.05-py3 bash
```

## 8. 验收标准

| # | 标准 | 优先级 | Phase |
|---|------|--------|-------|
| V1 | Docker 内 `make ds4` 编译成功 | P0 | 1 |
| V2 | `./ds4 --backend tilelang -m MODEL -p "Hello"` 不崩溃 | P0 | 1 |
| V3 | 输出 token 与 macOS CPU 路径前 5 个一致 | P0 | 1 |
| V4 | Decode 速度 > 1 tok/s (CPU fallback) | P1 | 1 |
| V5 | TileLang GPU 内核 AOT 编译成功 | P1 | 2 |
| V6 | Decode 速度 > 5 tok/s (非专家 GPU + 专家 CPU) | P2 | 2 |
| V7 | Prefill 批处理功能正确 | P2 | 2 |
