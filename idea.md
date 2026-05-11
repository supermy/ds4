# 目标：c+TileLang后端使用真实模型进行推理测试

### 技术方案
#### tilelang 与metal 平替的推理引擎；
#### TileLang（Python）将算子编译成共享库（.so），然后在 C/C++ 中通过 dlopen / dlsym 或 TVM 的 C++ Runtime API 加载执行。
##### 官方推理代码reference
    参考 https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash/tree/master/inference 与目录metal ;实现本地tilelang后端推理

### 权重策略 

如果显存足够专家全部加载到显存，如果内存足够，将专家权重加载到CPU缓存。内存显存资源不足走缓存。

专家权重常驻CPU,非专家权重常驻GPU,GPU实现专家权重LFU缓存，所有推理计算都在GPU进行。

GPU缓存命中 → 直接计算（最快）
     ↓ 未命中
CPU缓存命中 → cudaMemcpy上传GPU（无磁盘I/O）
     ↓ 未命中
mmap磁盘读取 → 写入CPU缓存 → 上传GPU（最慢，仅首次访问）

#### 专家权重：官方FP4格式 + mmap + CPU LFU缓存 + GPU LFU缓存
- 官方safetensors中专家权重为FP4(E2M1)格式，打包为I8类型存储（2值/字节）
- 权重shape: w1/w3=[2048, 4096]FP4, w2=[4096, 2048]FP4
- Scale格式: F8_E8M0, block_size=32
- 150GB+专家权重通过mmap按需加载，不占用物理内存
- CPU LFU缓存（自动检测容量，96GB RAM约6239个专家），缓存命中时避免磁盘读取
- GPU LFU缓存（自动检测容量，16GB VRAM约968个专家），缓存命中时避免CPU→GPU传输
- 数据流：GPU缓存命中 → 直接计算；GPU未命中 → CPU缓存命中 → 上传GPU；CPU未命中 → mmap读取 → 写入CPU缓存 → 上传GPU
- FP8激活 × FP4权重 融合GEMM（tilelang fp4_gemm_kernel）

#### 非专家权重：官方FP8格式常驻GPU
- 从官方safetensors提取FP8权重，通过TileLang fp8_gemm计算
- 环境变量: DS4_FP8_WEIGHTS=/path/to/fp8_weights

#### 性能对比（RTX 5060 Ti 16GB）
| 路径 | Prefill (t/s) | Generation (t/s) | GPU命中率 | CPU命中率 |
|------|:---:|:---:|:---:|:---:|
| CPU IQ2_XXS/Q2_K | 2.28 | 2.01 | - | - |
| FP4 冷启动（无缓存文件） | 0.85 | 1.49 | 32.5% | 87.3% |
| FP4 热启动（加载缓存文件） | **2.24** | **3.07** | **83.2%** | **99.9%** |
| FP4 + GPU sparse_attn | 1.11 | 2.07 | 54.1% | 100.0% |

#### 性能瓶颈分析
- Expert cache miss（权重上传）占 69.8% — 最大瓶颈，每次miss需~750μs上传13MB权重
- fp4_gemm 占 10.4% — GPU计算本身已接近最优
- act_quant 占 9.8% — 激活量化kernel
- 数据传输占 9.2% — 每次expert调用3次cudaMemcpy
- Attention 在 CPU 上占比很小，不是当前瓶颈

#### GPU稀疏注意力（实验性，默认关闭）
- TileLang sparse_attn_kernel 已编译集成，通过 DS4_SPARSE_ATTN=1 启用
- 当前架构下CPU→GPU→CPU传输开销抵消GPU计算加速（每层5次cudaMemcpy）
- 需要将整个推理流程搬到GPU（Q/KV/O常驻GPU）才能真正受益
- 环境变量: DS4_SPARSE_ATTN=1 启用GPU稀疏注意力

#### 环境变量配置
- DS4_FP4_MODEL_DIR: 官方safetensors目录路径（启用FP4专家路径）
- DS4_EXPERT_CACHE_SIZE: GPU LFU缓存大小（自动检测，可手动覆盖）
- DS4_EXPERT_CPU_CACHE_SIZE: CPU LFU缓存大小（自动检测，可手动覆盖）
- DS4_FP8_WEIGHTS: 非专家FP8权重路径
- DS4_NO_EXPERT_GPU: 禁用旧expert GPU模块
- DS4_CACHE_IDX_DIR: 缓存索引文件保存目录（默认为model_dir，只读时需指定可写目录）
- DS4_SPARSE_ATTN: 启用GPU稀疏注意力（实验性，默认关闭）

#### 缓存自动配置策略
- 启动时自动检测系统RAM/VRAM，按可用资源计算最优缓存容量
- GPU缓存：VRAM总量 - 预留(4~6GB) → 按每专家12MB计算容量
- CPU缓存：RAM总量 - 预留(8~24GB) → 按每专家12MB计算容量
- 资源不足时显示WARNING提示，建议减小缓存大小
- 环境变量手动设置优先，覆盖自动检测结果
- 示例（96GB RAM + 16GB VRAM）：GPU缓存968专家，CPU缓存6239专家

#### 利用大内存建立fp4专家lfu缓存，实现常用专家权重常驻内存。减少磁盘读取次数。
- 两级缓存架构：GPU LFU（热数据直接计算）+ CPU LFU（温数据避免磁盘I/O）
- 每个专家 ~12MB，自动检测按可用资源最大化缓存容量
- GPU缓存未命中时优先查CPU缓存，命中则直接memcpy→cudaMemcpy，无需磁盘读取
- CPU缓存未命中时从mmap读取并写入CPU缓存，后续访问不再触发磁盘I/O

#### 应用退出时候fp4专家缓存序号保存磁盘，应用启动的时候检查加载。
- 退出时合并GPU+CPU缓存条目，按访问频率降序排序，保存到 `.ds4_expert_cache_idx` 文件
- 启动时读取缓存文件，按频率降序预加载到CPU缓存和GPU缓存
- 文件格式：二进制（Magic+Version+Count+记录数组），每条记录16字节(layer+expert+freq)
- 热启动效果：GPU命中率 32.5%→83.2%，CPU命中率 87.3%→99.9%，Generation 1.49→3.07 t/s
- 缓存文件默认保存在model_dir下，只读文件系统时通过 DS4_CACHE_IDX_DIR 指定可写目录

#### 真实模型路径：
##### 官方：/data/ai/models/dsv4/
##### 量化：/mnt/shared_data/models/antirez-ds4-macos/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf
#### 量化：/mnt/shared_data/models/antirez-ds4-macos/DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf

### 开发环境
#### CUDA 推理测试环境使用docker：镜像文件image，nvcr.io/nvidia/pytorch:25.05-py3；
#### 已经配置容器 ds4-dev ;测试环境：docker exec -it ds4-dev bash
#### 系统ubuntu 内存96G gpu:nvidia RTX5060Ti 16GB
