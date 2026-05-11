# ds4.c

`ds4.c` 是一个专为 DeepSeek V4 Flash 设计的轻量级原生推理引擎。它刻意保持狭窄的定位：不是通用 GGUF 运行器，不是其他运行时的封装，也不是框架。核心路径是 DeepSeek V4 Flash 专用的 Metal 图执行器，包含 DS4 特定的模型加载、提示词渲染、KV 状态管理和服务器 API 胶水代码。

本项目的存在离不开 **llama.cpp 和 GGML**，请务必阅读致谢章节，感谢 Georgi Gerganov 和所有其他贡献者。

回到本项目本身。为什么我们认为 DeepSeek V4 Flash 是一个值得拥有独立引擎的特殊模型？因为与其他强大的小型稠密模型相比，我们发现：

1. DeepSeek V4 Flash 由于活跃参数更少，推理速度更快。
2. 在思考模式下（如果避免 *max thinking*），它生成的思考部分比其他模型短得多，很多情况下仅为其他模型的 1/5，而且关键是，思考部分长度与**问题复杂度成正比**。这使得 DeepSeek V4 Flash 在启用思考时仍然可用，而其他模型在相同条件下几乎无法使用。
3. 模型支持 **100 万 token** 的上下文窗口。
4. 由于参数量巨大（284B），在知识边缘采样时表现出更强的知识储备。
5. 英语和意大利语写作质量显著更好，*感觉*接近前沿模型。
6. KV 缓存压缩率极高，支持本地计算机上的长上下文推理和**磁盘 KV 缓存持久化**。
7. 在特殊量化方式下，2-bit 量化也能良好工作，可在 128GB 内存的 MacBook 上运行。
8. 我们预期 DeepSeek 未来会发布**更新版本的 V4 Flash**，比当前版本更好。

关于本项目的几个重要说明：

* 本地推理领域有许多优秀的项目，但新模型不断发布，注意力总是被下一个要实现的模型吸引。本项目采取了刻意的窄赌注：一次一个模型，官方向量验证（使用官方实现获取的 logits），长上下文测试，以及足够的 Agent 集成来验证其是否真正可用。具体模型可能随格局变化而改变，但约束不变：在高端个人机器或 Mac Studio（128GB 内存起步）上进行可信的本地推理。
* 本软件在 **GPT 5.5 的强力辅助**下开发，人类主导创意、测试和调试。我们公开说明这一点，因为这影响了项目的构建方式。如果你不接受 AI 辅助开发的代码，本软件不适合你。下方的致谢同样重要：没有 `llama.cpp` 和 GGML（主要由手写完成），本项目不会存在。
* 本实现基于这样一个理念：像 DeepSeek V4 这样的压缩 KV 缓存和现代 MacBook 的快速 SSD 应该改变我们"KV 缓存属于内存"的观念。**KV 缓存实际上应该是磁盘的一等公民**。
* 我们的愿景是本地推理应该是三件事协同工作的整体：A) 带有 HTTP API 的推理引擎 + B) 专门为特定引擎和假设条件打造的 GGUF + C) 与编程 Agent 实现的测试和验证。本推理引擎只能使用项目提供的 GGUF 文件运行，并在不同上下文大小下与官方获取的 logits 进行测试。本项目存在是因为我们想让一个本地模型端到端地感觉完整，而不仅仅是可运行。不过目前代码仍是 alpha 质量，可能还未达到目标。
* 本项目**仅支持 Metal**，未来可能实现 CUDA 支持？也许，但不会更多。CPU 路径仅用于正确性检查，但**警告：当前 macOS 版本的虚拟内存实现存在 bug，如果尝试运行 CPU 代码会导致内核崩溃**。记住？软件太烂了。我无法修复 CPU 推理来避免崩溃，因为每次都要重启电脑，这不好玩。如果你有胆量，欢迎来帮忙。

## 致谢 llama.cpp 和 GGML

`ds4.c` 不链接 GGML，但它**的存在得益于 llama.cpp 项目开创的道路，以及在那里发展起来的内核、量化格式、GGUF 生态和来之不易的工程知识**。我们感谢并 indebted 于 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 及其贡献者。他们的实现、内核、测试和设计选择是构建 DeepSeek V4 Flash 专用推理路径的重要参考。部分源码级别的代码在 MIT 许可下保留或改编：GGUF 量化布局和表、CPU 量化/点积逻辑，以及某些 Metal 内核。因此，并且因为我们真诚地感激，我们在 `LICENSE` 文件中保留了 GGML 作者的版权声明。

## 编译

### 系统要求

| 要求 | 说明 |
|------|------|
| 操作系统 | macOS（Apple Silicon），Linux 仅支持无 Metal 的 CPU 模式 |
| 编译器 | C 编译器（cc/clang），Objective-C 编译器（macOS Metal 支持） |
| 内存 | 最低 128GB（2-bit 量化），推荐 256GB+（4-bit 量化） |
| GPU | Apple Silicon 内置 GPU（Metal 支持） |
| 磁盘 | q2 模型约 81GB，q4 模型约 153GB |

### 编译步骤

1. **下载模型权重**（二选一）：

```sh
./download_model.sh q2   # 128 GB 内存的机器
./download_model.sh q4   # 256 GB 及以上内存的机器
```

下载脚本从 `https://huggingface.co/antirez/deepseek-v4-gguf` 下载，文件存储在 `./gguf/` 目录下，使用 `curl -C -` 支持断点续传，并更新 `./ds4flash.gguf` 符号链接指向所选的 q2/q4 模型。公开下载不需要认证，但如果提供了 `--token TOKEN`、`HF_TOKEN` 环境变量或本地 Hugging Face token 缓存，则会使用认证。

可选下载 MTP 推测解码组件：

```sh
./download_model.sh mtp
```

MTP 可与 q2 和 q4 配合使用，但必须通过 `--mtp` 显式启用。当前 MTP/推测解码路径仍为实验性质：经过正确性门控，目前最多提供轻微加速，尚非有意义的生成速度提升。

2. **编译**：

```sh
make
```

编译将生成两个可执行文件：

| 可执行文件 | 说明 |
|-----------|------|
| `ds4` | CLI 交互工具 |
| `ds4-server` | HTTP 服务器 |

3. **编译选项**：

Makefile 支持通过环境变量自定义编译：

```sh
# 自定义编译器
CC=clang make

# 自定义编译标志
CFLAGS="-O3 -ffast-math -mcpu=native -Wall -Wextra -std=c99" make

# 自定义链接库
LDLIBS="-lm -pthread" make
```

4. **其他编译目标**：

```sh
make ds4_native    # 编译无 Metal 支持的纯 CPU 版本
make ds4_test      # 编译测试运行器
make test          # 编译并运行测试
make clean         # 清理编译产物
```

5. **验证编译**：

```sh
./ds4 --help
./ds4-server --help
```

`./ds4flash.gguf` 是两个可执行文件使用的默认模型路径。使用 `-m` 可选择 `./gguf/` 中的其他支持的 GGUF 文件。

### 编译架构说明

```
编译产物依赖关系：

ds4            ← ds4_cli.o + linenoise.o + ds4.o + ds4_metal.o
ds4-server     ← ds4_server.o + ds4.o + ds4_metal.o
ds4_native     ← ds4_cli_native.o + linenoise.o + ds4_native.o（无 Metal）
ds4_test       ← ds4_test.o + ds4.o + ds4_metal.o

macOS 链接库：-lm -pthread -framework Foundation -framework Metal
Linux 链接库：-lm -pthread（无 Metal，定义 DS4_NO_METAL）
```

## 推理速度

以下为单次运行 Metal CLI 数据，使用 `--ctx 32768`、`--nothink`、贪婪解码、`-n 256`。短提示为普通意大利语小故事提示，长提示测试分块预填充加长上下文解码。Q4 需要更大内存的机器类别，因此 M3 Max Q4 数据为 `N/A`。

| 机器 | 量化 | 提示词 | 预填充 | 生成 |
|------|------|-------:|-------:|-----:|
| MacBook Pro M3 Max, 128 GB | q2 | 短 | 58.52 t/s | 26.68 t/s |
| MacBook Pro M3 Max, 128 GB | q2 | 11709 tokens | 250.11 t/s | 21.47 t/s |
| MacBook Pro M3 Max, 128 GB | q4 | 短 | N/A | N/A |
| MacBook Pro M3 Max, 128 GB | q4 | 长 | N/A | N/A |
| Mac Studio M3 Ultra, 512 GB | q2 | 短 | 84.43 t/s | 36.86 t/s |
| Mac Studio M3 Ultra, 512 GB | q2 | 11709 tokens | 468.03 t/s | 27.39 t/s |
| Mac Studio M3 Ultra, 512 GB | q4 | 短 | 78.95 t/s | 35.50 t/s |
| Mac Studio M3 Ultra, 512 GB | q4 | 12018 tokens | 448.82 t/s | 26.62 t/s |

## CLI 使用

单次提示：

```sh
./ds4 -p "用一段话解释 Redis Streams。"
```

不带 `-p` 启动交互式提示：

```sh
./ds4
ds4>
```

交互式 CLI 是真正的多轮 DS4 对话。它保持渲染的聊天记录和活跃的 Metal KV 检查点，因此每轮对话都扩展前一轮的对话。常用命令：`/help`、`/think`、`/think-max`、` @$_`、`/ctx N`、`/read FILE` 和 `/quit`。Ctrl+C 中断当前生成并返回 `ds4>`。

CLI 默认启用思考模式。使用 ` @$_` 或 `--nothink` 获取直接回答。`--mtp MTP.gguf --mtp-draft 2` 启用可选的 MTP 推测路径；它仅对贪婪解码有用，目前使用置信度门控（`--mtp-margin`）来避免慢速部分接受，应视为实验性的轻微加速路径。

## 服务器

启动本地 OpenAI/Anthropic 兼容服务器：

```sh
./ds4-server --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

服务器仅支持 Metal。它在内存中保持一个可变的图/KV 检查点，因此无状态客户端重新发送更长版本的相同提示时，可以复用共享前缀，而不是从 token 0 开始预填充。

请求解析和套接字运行在客户端线程中，但推理本身通过一个 Metal 工作线程串行化。当前服务器不会将多个独立请求批量处理；并发请求在单个活跃图/会话上排队等待。

支持的端点：

- `GET /v1/models`
- `GET /v1/models/deepseek-v4-flash`
- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /v1/messages`

`/v1/chat/completions` 接受标准的 OpenAI 风格参数：`messages`、`max_tokens`/`max_completion_tokens`、`temperature`、`top_p`、`top_k`、`min_p`、`seed`、`stream`、`stream_options.include_usage`、`tools` 和 `tool_choice`。工具模式被渲染为 DeepSeek 的 DSML 工具格式，生成的 DSML 工具调用被映射回 OpenAI 工具调用。

`/v1/messages` 是 Anthropic 兼容端点，用于 Claude Code 风格的客户端。它接受 `system`、`messages`、`tools`、`tool_choice`、`max_tokens`、`temperature`、`top_p`、`top_k`、`stream`、`stop_sequences` 和思考控制。工具使用以 Anthropic `tool_use` 块返回。

两个 API 都支持 SSE 流式输出。在思考模式下，推理内容以原生 API 格式流式输出，而不是混入最终文本。

最小 OpenAI 示例：

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"deepseek-v4-flash",
    "messages":[{"role":"user","content":"列出三个 Redis 设计原则。"}],
    "stream":true
  }'
```

### Agent 客户端使用

`ds4-server` 可被使用 OpenAI 兼容聊天补全的本地编程 Agent 使用。先启动服务器，并将客户端上下文限制设为不高于启动服务器时的 `--ctx` 值：

```sh
./ds4-server --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

你可以使用更大的上下文和更大的缓存。100 万 token 的完整上下文大约使用 26GB 内存（仅压缩索引器就约 22GB），因此请根据系统配置合理的上下文大小。在 128GB 内存的机器上运行 2-bit 量化（已经 81GB），26GB 可能太多，100~300k token 的上下文窗口更明智。

下方配置中的 `384000` 输出限制避免了 token 上限问题，因为该模型能够生成非常长的回复（最多 384k token）。服务器在配置的上下文窗口满时仍会停止。

**opencode** 配置，添加到 `~/.config/opencode/opencode.json`：

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "ds4": {
      "name": "ds4.c (local)",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "dsv4-local"
      },
      "models": {
        "deepseek-v4-flash": {
          "name": "DeepSeek V4 Flash (ds4.c local)",
          "limit": {
            "context": 100000,
            "output": 384000
          }
        }
      }
    }
  },
  "agent": {
    "ds4": {
      "description": "DeepSeek V4 Flash served by local ds4-server",
      "model": "ds4/deepseek-v4-flash",
      "temperature": 0
    }
  }
}
```

**Pi** 配置，添加到 `~/.pi/agent/models.json`：

```json
{
  "providers": {
    "ds4": {
      "name": "ds4.c local",
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "dsv4-local",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsStrictMode": false,
        "thinkingFormat": "deepseek",
        "requiresReasoningContentOnAssistantMessages": true
      },
      "models": [
        {
          "id": "deepseek-v4-flash",
          "name": "DeepSeek V4 Flash (ds4.c local)",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": null,
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh"
          },
          "input": ["text"],
          "contextWindow": 100000,
          "maxTokens": 384000,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

可选：在 `~/.pi/agent/settings.json` 中设为默认 Pi 模型：

```json
{
  "defaultProvider": "ds4",
  "defaultModel": "deepseek-v4-flash"
}
```

**Claude Code** 配置，使用 Anthropic 兼容端点。创建 `~/bin/claude-ds4` 包装脚本：

```sh
#!/bin/sh
unset ANTHROPIC_API_KEY

export ANTHROPIC_BASE_URL="${DS4_ANTHROPIC_BASE_URL:-http://127.0.0.1:8000}"
export ANTHROPIC_AUTH_TOKEN="${DS4_API_KEY:-dsv4-local}"
export ANTHROPIC_MODEL="deepseek-v4-flash"

export ANTHROPIC_CUSTOM_MODEL_OPTION="deepseek-v4-flash"
export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="DeepSeek V4 Flash local ds4"
export ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION="ds4.c local GGUF"

export ANTHROPIC_DEFAULT_SONNET_MODEL="deepseek-v4-flash"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="deepseek-v4-flash"
export ANTHROPIC_DEFAULT_OPUS_MODEL="deepseek-v4-flash"
export CLAUDE_CODE_SUBAGENT_MODEL="deepseek-v4-flash"

export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=600000

exec "$HOME/.local/bin/claude" "$@"
```

Claude Code 可能会发送一个很大的初始提示（通常约 25k token），然后才开始做有用的工作。保持启用 `--kv-disk-dir`：在第一次昂贵的预填充后，磁盘 KV 缓存让后续的续接或重启的会话可以复用已保存的前缀，而不是重新处理整个提示。

## 思考模式

DeepSeek V4 Flash 具有非思考、思考和 Think Max 三种模式。服务器默认为思考模式。`reasoning_effort=max` 请求 Think Max，但仅在上下文大小足够满足模型卡推荐时才应用；较小的上下文会回退到普通思考。OpenAI 的 `reasoning_effort=xhigh` 仍映射为普通思考，而非 Think Max。

要获取直接回复，使用 `thinking: {"type":"disabled"}`、`think:false`，或非思考模型别名如 `deepseek-chat`。

## 磁盘 KV 缓存

聊天/补全 API 是无状态的：Agent 客户端通常每次请求都重新发送整个对话。`ds4-server` 通过将渲染的 token 流与缓存的前缀进行比较来处理这个问题。内存中的活跃检查点覆盖当前会话；磁盘 KV 缓存使有用的前缀能够在会话切换和服务器重启后存活。

由于内存原因，当前只有一个活跃的 KV 缓存在内存中。当一个新的不相关会话替换它时，旧的检查点只有在写入磁盘 KV 缓存后才能在不重新处理的情况下恢复。换句话说，内存缓存处理活跃会话；磁盘缓存是不同会话的恢复机制。

启用方式：

```sh
./ds4-server --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

缓存键是精确 token ID 的 SHA1 哈希，而非原始文本。每个 token ID 以小端 32 位整数哈希，文件命名为 `<sha1>.kv`。文件有意使用普通的 `read`/`write` I/O 写入，而非 `mmap`，这样恢复缓存条目不会给已经映射了模型的进程增加更多虚拟内存映射。

磁盘上的缓存文件结构：

```text
KVC 固定头部，48 字节
u32 rendered_text_bytes
rendered_text_bytes 字节的 UTF-8 token 文本
DS4 会话载荷，来自 KVC 头部的 payload_bytes
```

固定头部为小端序：

```text
偏移  类型    说明
0     u8[3]   魔数 = "KVC"
3     u8      版本 = 1
4     u8      路由专家量化位数，当前为 2 或 4
5     u8      保存原因：0 未知，1 冷启动，2 续接，3 淘汰，4 关闭
6     u8[2]   保留
8     u32     缓存 token 数量
12    u32     命中次数
16    u32     快照写入时的上下文大小
20    u8[4]   保留
24    u64     创建 Unix 时间
32    u64     最后使用 Unix 时间
40    u64     DS4 会话载荷字节数
```

渲染文本是缓存 token 前缀的分词器解码文本。它仅用于可观察性，方便人类在不解码 token ID 的情况下检查缓存目录。它不作为键使用，加载时也不被信任；加载后，存储的检查点 token 仍须与传入请求的前缀匹配。

DS4 会话载荷以 13 个小端序 `u32` 字段开头：

```text
偏移  说明
0     魔数 = "DSV4"
1     载荷版本 = 1
2     保存的上下文大小
3     预填充块大小
4     原始 KV 环容量
5     原始滑动窗口长度
6     压缩 KV 容量
7     检查点 token 数量
8     层数
9     原始/头 KV 维度
10    索引器头维度
11    词汇表大小
12    下面序列化的活跃原始行数
```

然后存储：

- `u32[token_count]` 检查点 token ID
- `float32[vocab_size]` 检查点之后的下一个 token 的 logits
- `u32[layer_count]` 压缩注意力行数
- `u32[layer_count]` ratio-4 索引器行数
- 每层：活跃的原始滑动窗口 KV 行，按逻辑位置顺序而非物理环顺序写入
- 压缩层：活跃的压缩 KV 行和压缩器前沿张量
- ratio-4 压缩层：活跃的索引器压缩行和索引器前沿张量

logits 是来自宿主 `ds4_session` 缓冲区的原始 IEEE-754 `float32` 值。它们紧跟检查点 token 保存，以便加载的快照可以直接采样或从精确的下一个 token 分布继续，而无需运行额外的解码步骤。MTP 草稿 logits/状态不会被持久化；加载磁盘检查点后，草稿状态会失效，并通过正常生成重建。

张量载荷是 DS4 特定的 KV/会话状态，不是通用的推理图转储。它预期仅在兼容的 `ds4.c` 构建之间可移植。

缓存在四个时刻存储检查点：

- `cold`：长首次提示到达稳定前缀后，生成之前。
- `continued`：预填充或生成按配置间隔推进活跃对话时。
- `evict`：不相关请求替换内存中活跃会话之前。
- `shutdown`：服务器正常退出时。

冷保存有意修剪少量 token 后缀并对齐到预填充块边界。这避免了未来请求在同一提示后追加文本时常见的 BPE 边界重新分词不匹配。默认值较为保守：存储至少 512 token 的前缀，冷保存提示最多 30000 token，修剪 32 个尾部 token，对齐到 2048 token 块。重要参数：

- `--kv-cache-min-tokens`
- `--kv-cache-cold-max-tokens`
- `--kv-cache-continued-interval-tokens`
- `--kv-cache-boundary-trim-tokens`
- `--kv-cache-boundary-align-tokens`

默认情况下，如果 token 前缀匹配，检查点可以在 2-bit 和 4-bit 路由专家变体之间复用。使用 `--kv-cache-reject-different-quant` 可仅限相同量化复用。

缓存目录是可丢弃的。如果行为可疑，停止服务器并删除它。你可以使用 hexdump 检查缓存内容，因为 KV 缓存文件包含缓存的原始提示。

## 后端

默认后端为 Metal：

```sh
./ds4 -p "Hello" --metal
```

还有 CPU 参考/调试路径：

```sh
./ds4 -p "Hello" --cpu
```

不要将 CPU 路径视为生产目标。服务器仅支持 Metal，优化实现位于 Metal 图路径中。未来可能改变。

## 测试向量

`tests/test-vectors` 包含从官方 DeepSeek V4 Flash API 捕获的短上下文和长上下文续接向量。请求使用 `deepseek-v4-flash`、贪婪解码、禁用思考，以及 API 暴露的最大 `top_logprobs` 切片。本地向量使用 `./ds4 --dump-logprobs` 生成，按 token 字节比较，因此分词器/模板或注意力回归在成为长生成失败之前就能被发现。

所有项目测试由 C 运行器驱动：

```sh
make test                  # ./ds4_test --all
./ds4_test --logprob-vectors
./ds4_test --server
```

## 项目结构

```
ds4.c/
├── ds4.c              # 核心引擎（16,677 行）：模型加载、CPU 推理、Metal 图调度、会话、分词器
├── ds4.h              # 公共 API 头文件
├── ds4_cli.c          # CLI 交互界面（1,289 行）
├── ds4_server.c       # HTTP 服务器（7,672 行）：OpenAI/Anthropic API、磁盘 KV 缓存
├── ds4_metal.h        # Metal API 头文件
├── ds4_metal.m        # Objective-C Metal 运行时桥接（~14,400 行）
├── metal/             # Metal 计算着色器（19 个文件，~7,000+ 行）
│   ├── dense.metal    # 密集矩阵乘法
│   ├── flash_attn.metal # FlashAttention 内核
│   ├── moe.metal      # MoE 专家内核
│   ├── dsv4_hc.metal  # Hyper-Connection 内核
│   ├── dsv4_misc.metal # 索引器/路由/混合注意力
│   ├── dsv4_kv.metal  # KV 缓存管理
│   ├── dsv4_rope.metal # 部分 RoPE + YaRN
│   ├── norm.metal     # RMSNorm
│   └── ...            # 其他辅助内核
├── linenoise.c        # 行编辑库（2,380 行）
├── linenoise.h        # 行编辑库头文件
├── tests/             # 测试
│   ├── ds4_test.c     # 测试运行器（666 行）
│   └── test-vectors/  # 官方 logprob 向量
├── Makefile           # 构建配置
├── download_model.sh  # 模型下载脚本
├── AGENT.md           # Agent 开发指南
└── LICENSE            # MIT 许可证
```

## 模型权重

本实现仅适用于为本项目发布的 DeepSeek V4 Flash GGUF 文件。它不是通用 GGUF 加载器，任意的 DeepSeek/GGUF 文件不会有引擎期望的张量布局、量化组合、元数据或可选的 MTP 状态。这里提供的 2-bit 量化不是开玩笑：它们表现良好，在编程 Agent 下工作正常，能可靠地调用工具。2-bit 量化使用非常不对称的量化策略：仅路由 MoE 专家被量化，up/gate 使用 `IQ2_XXS`，down 使用 `Q2_K`。它们占模型空间的绝大部分：其他组件（共享专家、投影、路由）保持不变以保证质量。

| 量化 | 文件大小 | 适用机器 |
|------|---------|---------|
| q2 | ~81 GB | 128 GB 内存的 MacBook |
| q4 | ~153 GB | 256 GB 及以上内存的机器 |
| mtp | ~3.5 GB | 可选推测解码组件 |

## 许可证

MIT License。详见 [LICENSE](LICENSE) 文件。
