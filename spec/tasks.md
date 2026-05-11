# DS4 TileLang 本地推理后端 - 任务分解

## Phase 1: 复用现有 CPU 推理路径 (MVP)

核心思路：`ds4_engine_generate_argmax` 的 else 分支已处理非 Metal 后端，
TileLang 后端自动走 `generate_raw_swa_cpu` 路径。Phase 1 只需添加枚举 + CLI + 编译。

### TA.1 Docker 环境搭建
- **文件**: `Dockerfile`, `run_docker.sh`
- **描述**: 基于 `nvcr.io/nvidia/pytorch:25.05-py3` 创建推理测试环境
- **子任务**:
  - TA.1.1 创建 Dockerfile，安装 tilelang>=0.1.9
  - TA.1.2 创建 run_docker.sh（--gpus all, 挂载源码和模型）
  - TA.1.3 Docker 内 `make ds4` 编译成功
  - TA.1.4 Docker 内 `nvidia-smi` 和 `nvcc --version` 可用
- **依赖**: 无
- **验收**: Docker 内 `./ds4 --backend tilelang --help` 不崩溃

### TA.2 添加 DS4_BACKEND_TILELANG 枚举和 CLI
- **文件**: `ds4.h`, `ds4_cli.c`, `ds4.c`
- **描述**: 添加 TileLang 后端枚举值和命令行支持
- **子任务**:
  - TA.2.1 在 `ds4.h` 的 `ds4_backend` 枚举中添加 `DS4_BACKEND_TILELANG`
  - TA.2.2 修改 `ds4.c` 的 `ds4_backend_name()`：添加 `backend == DS4_BACKEND_TILELANG` 分支返回 "tilelang"（当前只判断 Metal，否则返回 "cpu"）
  - TA.2.3 修改 `ds4_cli.c` 的 `parse_backend()`：添加 `"tilelang"` 解析（当前不识别会 `exit(2)`）
  - TA.2.4 在 `ds4_cli.c` 的 `usage()` 中添加 tilelang 说明
- **依赖**: 无
- **验收**: `./ds4 --backend tilelang --help` 显示 tilelang 选项
- **无需修改**: `ds4_engine_generate_argmax`（else 自动走 CPU）、`ds4_engine_open`（非 Metal 自动走 CPU mmap）、`ds4_context_memory_estimate`（`DS4_NO_METAL` 版本已 `(void)backend`）

### TA.3 Makefile TileLang 编译路径
- **文件**: `Makefile`
- **描述**: 添加 Linux + TileLang 后端编译路径
- **子任务**:
  - TA.3.1 添加 `DS4_BACKEND_TILELANG` 编译宏（与 `DS4_NO_METAL` 共存）
  - TA.3.2 Linux 下编译 ds4.o 时定义 `DS4_BACKEND_TILELANG`
  - TA.3.3 链接时已有 `-lm -pthread`，Phase 1 不需 `-ldl`（Phase 2 dlopen 时再添加）
  - TA.3.4 确保 `ds4_metal.m` 不参与 Linux 编译（已有逻辑）
- **依赖**: TA.2
- **验收**: Docker 内 `make ds4` 编译成功，无 Metal 依赖

### TA.4 端到端推理测试
- **文件**: 无新文件
- **描述**: 在 Docker 中运行完整推理
- **子任务**:
  - TA.4.1 Docker 内编译 `make ds4`
  - TA.4.2 运行 `./ds4 --backend tilelang -m MODEL -p "Hello" -n 10`
  - TA.4.3 验证输出 token 非乱码
  - TA.4.4 与 macOS CPU 路径对比前 5 个 token
  - TA.4.5 验证量化类型映射表（§2.5）与实际 GGUF 文件一致
- **依赖**: TA.1, TA.2, TA.3
- **验收**: 前 5 个 token 与 macOS CPU 路径一致

**说明**: Phase 1 不需要修改 session API，不需要修改 `ds4_session` 结构体。
`ds4_engine_generate_argmax` 的 else 分支已经走 `generate_raw_swa_cpu`，
TileLang 后端自动复用此路径。

## Phase 2: 非专家 GPU 加速 + 专家 CPU (混合推理)

核心策略：GGUF 统一加载，非专家权重走 GPU (TileLang)，专家权重走 CPU (现有代码)。
专家权重占 93% 但每次只激活 6/256 个 expert，CPU matvec 开销可控。

### TB.1 移植 fp8_gemm 内核
- **文件**: `tilelang/fp8_gemm.py`
- **描述**: 移植官方 `reference/kernel.py:203-273` 的 FP8×FP8 GEMM 内核，用于非专家 matmul
- **子任务**:
  - TB.1.1 复制官方 `fp8_gemm_kernel` 到 `tilelang/fp8_gemm.py`
  - TB.1.2 AOT 编译为 .so（目标 SM120）
  - TB.1.3 C 层 dlopen 加载 + 函数指针
  - TB.1.4 实现在线反量化 Q8_0→BF16→FP8，替换非专家 CPU matmul
    - attn_q_b (Q8_0), attn_output_a (Q8_0), shared_expert (Q8_0), output (Q8_0)
    - attn_q_a (F16), attn_kv (F16)
- **依赖**: TA.4
- **验收**: 非专家 fp8_gemm 输出与 CPU fallback 一致

### TB.2 移植 sparse_attn 内核
- **文件**: `tilelang/sparse_attn.py`
- **描述**: 移植官方 `reference/kernel.py:276-368` 的稀疏注意力内核
- **子任务**:
  - TB.2.1 复制官方 `sparse_attn_kernel` 到 `tilelang/sparse_attn.py`
  - TB.2.2 AOT 编译为 .so
  - TB.2.3 C 层 dlopen 加载
  - TB.2.4 替换 CPU attention decode
- **依赖**: TA.4
- **验收**: sparse_attn 输出与 CPU fallback 一致

### TB.3 移植 hc_split_sinkhorn 内核
- **文件**: `tilelang/hc_split_sinkhorn.py`
- **描述**: 移植官方 `reference/kernel.py:371-438` 的 HC Sinkhorn 内核
- **子任务**:
  - TB.3.1 复制官方 `hc_split_sinkhorn_kernel`
  - TB.3.2 AOT 编译为 .so
  - TB.3.3 C 层 dlopen 加载
  - TB.3.4 替换 CPU HC
- **依赖**: TA.4
- **验收**: HC 输出与 CPU fallback 一致

### TB.4 移植 act_quant 内核
- **文件**: `tilelang/act_quant.py`
- **描述**: 移植官方 `reference/kernel.py:40-125` 的 FP8 块量化内核
- **子任务**:
  - TB.4.1 复制官方 `act_quant_kernel`
  - TB.4.2 AOT 编译为 .so
  - TB.4.3 C 层 dlopen 加载
  - TB.4.4 实现在线 BF16→FP8 量化，供 fp8_gemm 使用
- **依赖**: TA.4
- **验收**: KV 量化输出与 CPU fallback 一致

### TB.5 Session API 支持
- **文件**: `ds4.c`
- **描述**: 为 TileLang 后端实现 session 级别的推理路径（供 server 模式使用）
- **子任务**:
  - TB.5.1 `ds4_session` 新增 `ds4_kv_cache`、`ds4_cpu_decode_scratch` 字段
  - TB.5.2 `ds4_session_create` TileLang 后端下分配 CPU KV cache + scratch
  - TB.5.3 `ds4_session_sync` 调用 `prefill_layer_major_cpu()` / `forward_token_raw_swa_cpu_decode_scratch()`
  - TB.5.4 `ds4_session_eval` 调用 `forward_token_raw_swa_cpu_decode_scratch()`
- **依赖**: TA.4
- **验收**: server 模式下 TileLang 后端可用

### TB.6 混合推理端到端测试
- **文件**: 无新文件
- **描述**: 测试非专家 GPU + 专家 CPU 混合推理
- **子任务**:
  - TB.6.1 测量 decode 速度（目标 > 5 tok/s）
  - TB.6.2 测量 prefill 吞吐量
  - TB.6.3 测量 GPU 显存使用
  - TB.6.4 与纯 CPU fallback 对比
  - TB.6.5 验证专家 CPU 路径 (IQ2_XXS/Q2_K) 正确性
- **依赖**: TB.1-TB.4
- **验收**: Decode 速度 > 5 tok/s，输出与 CPU fallback 一致

## 依赖关系图

```
Phase 1:
  TA.1 (Docker) ──────────────────┐
  TA.2 (枚举+CLI) ── TA.3 (Make) ─┼── TA.4 (e2e)
                                   │

Phase 2:
  TA.4 ──┬── TB.1 (fp8_gemm, 非专家)
         ├── TB.2 (sparse_attn)
         ├── TB.3 (hc_split_sinkhorn)
         ├── TB.4 (act_quant)
         ├── TB.5 (session API)
         └──────────────────────────── TB.6 (混合推理 e2e)

  专家权重始终走 CPU: layer_routed_moe_one() + IQ2_XXS/Q2_K matvec
```
