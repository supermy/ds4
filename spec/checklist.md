# DS4 TileLang 本地推理后端 - 实施清单

## Phase 1: 复用现有 CPU 推理路径 (MVP)

### Docker 环境
- [ ] Dockerfile 创建（基于 nvcr.io/nvidia/pytorch:25.05-py3）
- [ ] tilelang>=0.1.9 安装
- [ ] run_docker.sh 创建（--gpus all, 挂载源码和模型）
- [ ] Docker 内 `make ds4` 编译成功
- [ ] Docker 内 `nvidia-smi` 可用
- [ ] Docker 内 `./ds4 --backend tilelang --help` 不崩溃

### 后端枚举和 CLI
- [ ] `ds4_backend` 枚举添加 `DS4_BACKEND_TILELANG` (ds4.h)
- [ ] `ds4_backend_name()` 添加 TileLang 分支 (ds4.c，当前只判断 Metal 否则返回 "cpu")
- [ ] `parse_backend()` 添加 "tilelang" 解析 (ds4_cli.c，当前不识别会 exit(2))
- [ ] `usage()` 添加 tilelang 说明 (ds4_cli.c)

### Makefile 编译路径
- [ ] `DS4_BACKEND_TILELANG` 编译宏添加
- [ ] Linux 下 ds4.o 定义 `DS4_BACKEND_TILELANG`
- [ ] 链接已有 `-lm -pthread`，Phase 1 不需 `-ldl`
- [ ] `ds4_metal.m` 不参与 Linux 编译（已有逻辑）

### 端到端测试
- [ ] Docker 内 `./ds4 --backend tilelang -m MODEL -p "Hello" -n 10` 不崩溃
- [ ] 输出 10 个 token，内容合理（非乱码）
- [ ] 前 5 个 token 与 macOS CPU 路径一致
- [ ] 量化类型映射表与实际 GGUF 文件一致
- [ ] Decode 速度 > 1 tok/s

**注**: Phase 1 不需要修改 session API。`ds4_engine_generate_argmax` 的 else 分支
已自动走 `generate_raw_swa_cpu`，TileLang 后端无需额外代码。

## Phase 2: 非专家 GPU 加速 + 专家 CPU (混合推理)

### fp8_gemm 移植（非专家 matmul）
- [ ] 官方 `fp8_gemm_kernel` 复制到 `tilelang/fp8_gemm.py`
- [ ] AOT 编译为 .so 成功（目标 SM120）
- [ ] C 层 dlopen 加载 + 函数指针
- [ ] 在线反量化 Q8_0→BF16→FP8 实现（attn_q_b, attn_output_a, shared_expert, output）
- [ ] 在线转换 F16→BF16→FP8 实现（attn_q_a, attn_kv）
- [ ] 替换非专家 CPU matmul 为 fp8_gemm
- [ ] fp8_gemm 输出与 CPU fallback 一致

### sparse_attn 移植
- [ ] 官方 `sparse_attn_kernel` 复制到 `tilelang/sparse_attn.py`
- [ ] AOT 编译为 .so 成功
- [ ] C 层 dlopen 加载
- [ ] 替换 CPU attention decode
- [ ] sparse_attn 输出与 CPU fallback 一致

### hc_split_sinkhorn 移植
- [ ] 官方 `hc_split_sinkhorn_kernel` 复制到 `tilelang/hc_split_sinkhorn.py`
- [ ] AOT 编译为 .so 成功
- [ ] C 层 dlopen 加载
- [ ] 替换 CPU HC
- [ ] HC 输出与 CPU fallback 一致

### act_quant 移植
- [ ] 官方 `act_quant_kernel` 复制到 `tilelang/act_quant.py`
- [ ] AOT 编译为 .so 成功
- [ ] C 层 dlopen 加载
- [ ] 在线 BF16→FP8 量化实现
- [ ] KV 量化输出与 CPU fallback 一致

### 专家 CPU 路径（保持不变）
- [ ] IQ2_XXS expert matvec 正确（`ds4_vec_dot_iq2_xxs_pair_q8_K()`）
- [ ] Q2_K expert matvec 正确（`ds4_vec_dot_q2_K_q8_K()`）
- [ ] MoE routing 正确（`layer_routed_moe_one()`）

### Session API 支持
- [ ] `ds4_session` 新增 `ds4_kv_cache`、`ds4_cpu_decode_scratch` 字段
- [ ] `ds4_session_create` TileLang 后端下分配 CPU KV cache + scratch
- [ ] `ds4_session_sync` 调用 `prefill_layer_major_cpu()` / `forward_token_raw_swa_cpu_decode_scratch()`
- [ ] `ds4_session_eval` 调用 `forward_token_raw_swa_cpu_decode_scratch()`
- [ ] server 模式下 TileLang 后端可用

### 混合推理性能验证
- [ ] Decode 速度 > 5 tok/s
- [ ] Prefill 吞吐量记录
- [ ] GPU 显存使用 < 12 GB
- [ ] 长文本生成（100+ token）质量合理
- [ ] 专家 CPU 路径输出与纯 CPU 一致
