我来对这个项目进行全面分析。让我先探索项目结构和关键文件。
        
            
toolName: view_folder
            
status: success
          
/Users/moyong/project/ai/ds4
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/README.md
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/README.md
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.h
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/Makefile
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/AGENT.md
          

        
            
toolName: no_need_execute
            
status: no_need_execute
          
          

        
            
toolName: no_need_execute
            
status: no_need_execute
          
          

        
            
toolName: no_need_execute
            
status: no_need_execute
          
          

        
            
toolName: no_need_execute
            
status: no_need_execute
          
          
I'll start by examining the file size and reading it in parallel chunks to understand the full structure.
        
            
toolName: view_folder
            
status: success
          
/Users/moyong/project/ai/ds4
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: file_search
            
status: failed
          
file_pattern: **/*.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_cli.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/tests/ds4_test.c
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(typedef |struct |enum )
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/linenoise.c
          

        
            
toolName: view_files
            
status: failed
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_metal.m
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/linenoise.h
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_metal.h
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(typedef|struct|#define|#include|static|void |int |float |char |size_t |long |unsigned )
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/download_model.sh
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(static )?(void|int|char|long|size_t|bool|ssize_t|curl|json|DS4|ds4|http|kv|stream|anthropic|openai)\w*\s+\w+\(
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(typedef struct|struct )
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(static )?(void|int|float|char|size_t|long|unsigned|bool|struct|DS4|ds4) \w+
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^//\s*={3,}|^/\*.*\*/|^\s*#\s*(ifdef|ifndef|endif|define|include)
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^//.*===|^/\*.*===|^#pragma mark
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^#include
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          
Now let me read the section headers and more of the file structure in parallel:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Here is a comprehensive analysis of each file:

---

## 1. [ds4_cli.c](file:///Users/moyong/project/ai/ds4/ds4_cli.c) -- CLI Interface

**Total lines: 1289**

### Major Functional Areas

| Area | Lines | Description |
|---|---|---|
| Data structures & signal handling | 1-66 | `cli_generation_options`, `cli_config` structs; SIGINT handler for Ctrl+C |
| Usage/help text | 67-171 | Comprehensive `usage()` function printing all CLI flags and modes |
| Argument parsing helpers | 173-209 | `parse_int`, `parse_u64`, `parse_float_range`, `parse_backend` |
| Context & think-mode utilities | 211-246 | `log_context_memory`, `cli_effective_think_mode`, `cli_warn_think_max_downgraded`, `cli_now_sec` |
| Prefill progress display | 250-287 | `cli_prefill_progress` struct and callback for streaming progress bars |
| Token printer (thinking formatting) | 289-416 | `token_printer` struct; handles `<think&gt;`/`</think&gt;` tag detection, grey coloring, pending buffer for partial matches |
| Prompt building & generation | 418-751 | `build_prompt`, `run_sampled_generation` (with MTP speculative decoding), `run_logprob_dump` (JSON output), `run_generation` (dispatch to diagnostic or generation modes) |
| JSON serialization | 533-598 | `json_utf8_valid`, `json_write_string`, `json_write_token` for logprob dump output |
| Interactive REPL | 754-1097 | `repl_chat` struct, `tokens_insert`/`tokens_remove`, Think Max prefix management, `run_chat_turn` (KV cache continuation), `run_repl` (main loop with linenoise) |
| Option parsing & main | 1099-1289 | `need_arg`, `read_prompt_file`, `parse_options`, `main` |

### Key Functions

- **[main](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L1267)** -- Entry point; parses options, opens engine, dispatches to inspect/REPL/generation.
- **[parse_options](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L1154)** -- Full CLI argument parser (~110 lines) covering model, backend, MTP, generation, and diagnostic flags.
- **[run_repl](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L1000)** -- Interactive chat loop using linenoise; handles `/help`, `/think`, `/think-max`, `/nothink`, `/ctx`, `/read`, `/quit` commands.
- **[run_chat_turn](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L874)** -- One interactive turn: appends user/assistant markers, syncs KV cache (reusing cached prefix), runs speculative or normal decode, handles interrupt rollback.
- **[run_sampled_generation](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L427)** -- One-shot generation with sampling; supports MTP speculative decoding when temperature is 0.
- **[run_logprob_dump](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L600)** -- Dumps greedy top-k logprobs as JSON for each step.
- **[token_printer_process](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L336)** -- Streaming token output with `<think&gt;`/`</think&gt;` detection, grey coloring for thinking content, and pending-buffer logic for partial tags.
- **[repl_chat_apply_max_prefix](file:///Users/moyong/project/ai/ds4/ds4_cli.c#L818)** -- Inserts/removes the Think Max prefix in the transcript, invalidating the session when changed.

---

## 2. [tests/ds4_test.c](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c) -- Test Runner

**Total lines: 666**

### Major Functional Areas

| Area | Lines | Description |
|---|---|---|
| Test infrastructure & engine management | 1-44 | `#define DS4_SERVER_TEST`, engine caching (`test_engine_fast`/`test_engine_quality`), `test_get_engine`, `test_close_engines` |
| Utility helpers | 42-224 | `test_round_up_u64`, `test_float_to_f16`, file I/O (`test_read_file`), `test_count_substr`, hex conversion, token byte comparison, long-prefill progress callback |
| Long-context security continuation test | 226-289 | `test_long_security_continuation` -- regression test for long-context repetition failure |
| Logprob vector testing infrastructure | 291-475 | `test_vec_case`/`test_vec_step`/`test_vec_top` structs, vector file parser, `test_logprob_vector_case`, `test_official_logprob_vectors` |
| Tool call quality test | 477-556 | `test_tool_call_quality_one`/`test_tool_call_quality` -- verifies model emits valid DSML tool calls |
| Metal kernel regression test | 71-147 | `test_metal_f16_matvec_fast_nr0_4` -- isolated F16 matmul numeric regression |
| Test dispatch & main | 560-666 | `ds4_test_entry` table, `test_run_entry`, `main` with `--all`, `--list`, individual test flags |

### Key Functions

- **[main](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c#L620)** -- Test runner entry; supports `--all` (default), `--list`, or individual test flags.
- **[test_long_security_continuation](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c#L226)** -- Long-context regression: loads a 30k+ token prompt, generates 700 tokens, verifies exactly one `</think&gt;` and expected content ("arbitrary file", "most critical security issue").
- **[test_official_logprob_vectors](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c#L455)** -- Reads `.vec` fixture files, compares selected tokens and top-k logprobs against reference values (tolerance: 4.0 logprob delta).
- **[test_tool_call_quality](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c#L549)** -- Sends a tool-call request JSON, verifies the model produces a `list_files` tool call in both fast and quality paths.
- **[test_metal_f16_matvec_fast_nr0_4](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c#L71)** -- Metal kernel numeric regression: F16 matrix-vector multiply, max absolute error must be < 0.02.

### Test Entries Table

| Flag | Name | Description |
|---|---|---|
| `--long-context` | long-context | Long Metal continuation regression |
| `--tool-call-quality` | tool-call-quality | Model emits valid DSML tool calls |
| `--logprob-vectors` | logprob-vectors | Official API top-logprob vector comparison |
| `--metal-kernels` | metal-kernels | Isolated Metal kernel numeric regressions |
| `--server` | server | Server parser/rendering/cache unit tests |

---

## 3. [linenoise.c](file:///Users/moyong/project/ai/ds4/linenoise.c) -- Line Editing Library

**Total lines: 2380**

This is a customized fork of Salvatore Sanfilippo's (antirez) linenoise library with significant enhancements for UTF-8, grapheme cluster support, and paste folding.

### Major Functional Areas

| Area | Lines | Description |
|---|---|---|
| License & comments | 1-104 | BSD license, escape sequence reference |
| UTF-8 support | 147-484 | `utf8ByteLen`, `utf8DecodeChar`, `utf8DecodePrev`, grapheme cluster handling (`isVariationSelector`, `isSkinToneModifier`, `isZWJ`, `isRegionalIndicator`, `isCombiningMark`, `isGraphemeExtend`), `utf8PrevCharLen`, `utf8NextCharLen`, `utf8CharWidth`, `ansiEscapeLen`, `utf8StrWidth`, `utf8SingleCharWidth` |
| Terminal raw mode | 534-694 | `enableRawMode`, `disableRawMode`, `getCursorPosition`, `getColumns`, `linenoiseClearScreen`, `linenoiseBeep` |
| Completion system | 703-848 | `freeCompletions`, `refreshLineWithCompletion`, `completeLine`, callback registration (`linenoiseSetCompletionCallback`, etc.), `linenoiseAddCompletion` |
| Append buffer & fold system | 850-1171 | `struct abuf`, `struct linenoiseFold`/`linenoiseFolds`, fold rendering (`linenoiseRenderBuffer`), fold management (`linenoiseFoldAdd`, `linenoiseFoldClear`, `linenoiseFoldRemove`, `linenoiseRangeOverlapsFold`, `linenoiseAdjustFoldsAfterInsert`/`Delete`), `linenoiseBuildHistoryFold` |
| Line refresh (display) | 1173-1449 | `refreshShowHints`, `refreshSingleLine`, `refreshMultiLine`, `refreshLineWithFlags`, `refreshLine`, `linenoiseHide`, `linenoiseShow` |
| Edit operations | 1450-1660 | `linenoiseEditGrow`, `linenoiseEditInsertNoRefresh`, `linenoiseEditInsert`, cursor movement (`linenoiseEditMoveLeft`/`Right`/`Home`/`End`), `linenoiseEditHistoryNext`, `linenoiseEditDelete`, `linenoiseEditBackspace`, `linenoiseEditDeletePrevWord` |
| Multiplexed API | 1661-2117 | `linenoiseEditStart`, `linenoiseEditFeed` (main key dispatch), `linenoiseEditStop`, `linenoiseBlockingEdit` |
| Paste handling | 1726-1853 | `pasteBufferReserve`, `pasteBufferAppend`, `linenoiseEditPaste` (bracketed paste with CR/CRLF normalization and folding) |
| High-level API | 2119-2237 | `linenoisePrintKeyCodes`, `linenoiseReadLine`, `linenoiseNoTTY`, `linenoise`, `linenoiseFree` |
| History management | 2239-2380 | `freeHistory`, `linenoiseAtExit`, `linenoiseHistoryAdd`, `linenoiseHistorySetMaxLen`, `linenoiseHistorySave`, `linenoiseHistoryLoad` |

### Key Functions

- **[linenoise](file:///Users/moyong/project/ai/ds4/linenoise.c#L2204)** -- Main blocking API entry point; dispatches to TTY or non-TTY paths.
- **[linenoiseEditFeed](file:///Users/moyong/project/ai/ds4/linenoise.c#L1875)** -- Core key dispatch loop: handles Enter, Ctrl+C, Ctrl+D, backspace, arrow keys, escape sequences, UTF-8 input, Ctrl+U/K/A/E/L/W, tab completion, and bracketed paste.
- **[linenoiseEditStart](file:///Users/moyong/project/ai/ds4/linenoise.c#L1685)** -- Initializes edit state, enters raw mode, shows prompt.
- **[linenoiseEditPaste](file:///Users/moyong/project/ai/ds4/linenoise.c#L1776)** -- Reads bracketed paste until ESC[201~, normalizes CR/CRLF to LF, folds long/multiline pastes.
- **[linenoiseRenderBuffer](file:///Users/moyong/project/ai/ds4/linenoise.c#L998)** -- Produces the display version of the edit buffer, replacing folded ranges with `[... N pasted lines/chars ...]` markers.
- **[utf8StrWidth](file:///Users/moyong/project/ai/ds4/linenoise.c#L439)** -- Calculates display width of a UTF-8 string, handling CJK (2-col), emoji, ZWJ sequences, and ANSI escapes (0-width).
- **[refreshSingleLine](file:///Users/moyong/project/ai/ds4/linenoise.c#L1224)** / **[refreshMultiLine](file:///Users/moyong/project/ai/ds4/linenoise.c#L1312)** -- Low-level terminal refresh with horizontal scrolling, cursor positioning, and hint display.

### Notable Customizations vs. Upstream Linenoise

1. **Grapheme cluster support** -- Full ZWJ, variation selector, skin tone, regional indicator, and combining mark handling for correct cursor movement and display width.
2. **Paste folding** -- Long or multiline pasted text is collapsed into `[... N pasted lines ...]` display markers while preserving the real bytes in the edit buffer.
3. **Bracketed paste mode** -- Enables ESC[2004h bracketed paste, reads until ESC[201~.
4. **Dynamic buffer growth** -- `linenoiseEditGrow` with exponential growth up to `LINENOISE_MAX_LINE` (1 MiB).
5. **Test mode** -- `LINENOISE_ASSUME_TTY` and `LINENOISE_COLS` environment variables for pipe-based testing.

---

## 4. [linenoise.h](file:///Users/moyong/project/ai/ds4/linenoise.h) -- Header

**Total lines: 120**

### Key Contents

- **`linenoiseState` struct** (lines 55-76) -- Full edit state including `fold_count`, `fold_start[]`, `fold_end[]` arrays for the paste-folding feature.
- **`linenoiseCompletions` struct** (lines 78-81) -- Completion list type.
- **Non-blocking API**: `linenoiseEditStart`, `linenoiseEditFeed`, `linenoiseEditStop`, `linenoiseHide`, `linenoiseShow`
- **Blocking API**: `linenoise`, `linenoiseFree`
- **Completion API**: `linenoiseSetCompletionCallback`, `linenoiseSetHintsCallback`, `linenoiseSetFreeHintsCallback`, `linenoiseAddCompletion`
- **History API**: `linenoiseHistoryAdd`, `linenoiseHistorySetMaxLen`, `linenoiseHistorySave`, `linenoiseHistoryLoad`
- **Utilities**: `linenoiseClearScreen`, `linenoiseSetMultiLine`, `linenoisePrintKeyCodes`, `linenoiseMaskModeEnable`, `linenoiseMaskModeDisable`
- **Constants**: `LINENOISE_MAX_FOLDS` = 16, `linenoiseEditMore` sentinel

---

## 5. [download_model.sh](file:///Users/moyong/project/ai/ds4/download_model.sh) -- Model Download Script

**Total lines: 134**

### Functionality

Downloads DeepSeek V4 Flash GGUF model files from Hugging Face (`antirez/deepseek-v4-gguf`).

### Three Download Targets

| Target | File | Size | Description |
|---|---|---|---|
| `q2` | `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf` | ~81 GB | 2-bit routed experts; for 128 GB RAM machines |
| `q4` | `DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf` | ~153 GB | 4-bit routed experts; for 256+ GB RAM |
| `mtp` | `DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf` | ~3.5 GB | Optional speculative decoding component |

### Key Functions

- **[download_one](file:///Users/moyong/project/ai/ds4/download_model.sh#L95)** -- Downloads a single file using `curl` with resume support (`-C -`), optional Bearer token authentication, and `.part` temporary file pattern.
- **Token resolution** -- Uses `--token` argument, then `HF_TOKEN` env var, then `~/.cache/huggingface/token` file.
- **Symlink creation** -- After q2/q4 download, creates `./ds4flash.gguf -> gguf/<model>` so the default `ds4 -p "Hello"` works without specifying `--model`.

---

## Summary Table

| File | Lines | Role |
|---|---|---|
| `ds4_cli.c` | 1289 | CLI interface: one-shot generation, interactive REPL, diagnostic modes, logprob dumps |
| `tests/ds4_test.c` | 666 | Test runner: long-context regression, logprob vectors, tool-call quality, Metal kernel regression |
| `linenoise.c` | 2380 | Line editing library with UTF-8/grapheme support, paste folding, bracketed paste, completion |
| `linenoise.h` | 120 | Public API header for linenoise |
| `download_model.sh` | 134 | Hugging Face model downloader (q2/q4/mtp targets) |
        
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_folder
            
status: success
          
/Users/moyong/project/ai/ds4/metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_metal.m
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          
Now let me read all the .metal files to understand their kernel functions:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/argsort.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/bin.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/concat.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/cpy.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/dense.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/dsv4_hc.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/dsv4_kv.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/dsv4_misc.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/dsv4_rope.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/flash_attn.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/get_rows.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/glu.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/moe.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/norm.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/repeat.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/set_rows.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/softmax.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/sum_rows.metal
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/metal/unary.metal
          
Now let me get the total line count and read the remaining critical sections:
        
            
toolName: search_by_regex
            
status: success
          
query: .
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now let me read the remaining portions of the file to get the full picture:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^static (void|bool|int|char|long|size_t|const|double|ssize_t|uint64_t|uint32_t|uint8_t|openai|anthropic|kv_|server_|trace_)
          
Now let me get the remaining sections and the end of the file:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now let me read more of the runtime bridge file to understand key functions:
        
            
toolName: search_by_regex
            
status: success
          
query: ^(int|void|ds4_metal_tensor|static) ds4_metal_
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(int|bool|void|ds4_|const char|uint32_t) ds4_
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^static id<MTLComputePipelineState> ds4_metal_create_pipeline
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^static (void|bool|int|char|long|size_t|const|double|ssize_t|uint64_t|uint32_t|uint8_t|openai|anthropic|kv_|server_|trace_)
          

        
            
toolName: search_by_regex
            
status: success
          
query: ds4_metal_init
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^(int|void) (main|ds4_server_test)
          

        
            
toolName: search_by_regex
            
status: success
          
query: .
          
Now I have comprehensive information about all the Metal kernel files and the runtime bridge. Here is the full analysis:

---

## Comprehensive Summary of the DS4 Metal Compute Layer

### Overview

The DS4 Metal compute layer is a custom GPU inference engine for a DeepSeek V4-style large language model. It implements the entire transformer inference pipeline -- from token embedding through attention, Mixture-of-Experts (MoE) FFN, and Hyper-Connection (HC) residual streams -- as Metal compute shaders running on Apple Silicon GPUs. The architecture is organized as a set of `.metal` shader files (the compute kernels) and an Objective-C runtime bridge ([ds4_metal.m](file:///Users/moyong/project/ai/ds4/ds4_metal.m) / [ds4_metal.h](file:///Users/moyong/project/ai/ds4/ds4_metal.h)) that manages GPU resources, command encoding, and tensor lifetimes.

---

### Metal Kernel Files

#### 1. [argsort.metal](file:///Users/moyong/project/ai/ds4/metal/argsort.metal) (~266 lines)

**Computation:** Bitonic sort and merge sort for float rows producing index outputs. Used for top-k selection in router and compressed-attention indexer.

**Key kernels:**
- `kernel_argsort_f32_i32_desc` -- Bitonic sort of one float row into descending index order
- `kernel_argsort_merge_f32_i32_desc` -- Merges sorted index runs for top-k over router/compressed-attention score rows

---

#### 2. [bin.metal](file:///Users/moyong/project/ai/ds4/metal/bin.metal) (~192 lines)

**Computation:** Generic binary elementwise operations (add, subtract, multiply, divide) with broadcast support. Specialized via function constants for each operation and broadcast mode.

**Key kernels:**
- `kernel_bin_fuse_f32_f32_f32` -- F32 binary op with compile-time operation selection (add/mul/scalar-mul/row-div)

---

#### 3. [concat.metal](file:///Users/moyong/project/ai/ds4/metal/concat.metal) (~62 lines)

**Computation:** Concatenates two float tensors along a specified dimension. Used for assembling attention inputs.

**Key kernels:**
- `kernel_concat` -- Concatenation along any dimension

---

#### 4. [cpy.metal](file:///Users/moyong/project/ai/ds4/metal/cpy.metal) (~57 lines)

**Computation:** Typed copy/conversion between tensor layouts. Used for F32/F16 format conversions at graph boundaries (KV/cache packing, compressor pooling).

**Key kernels:**
- `kernel_cpy_f32_f32` -- F32 to F32 copy
- `kernel_cpy_f32_f16` -- F32 to F16 conversion
- `kernel_cpy_f16_f32` -- F16 to F32 conversion

---

#### 5. [dense.metal](file:///Users/moyong/project/ai/ds4/metal/dense.metal) (~1121 lines)

**Computation:** Dense matrix-vector and matrix-matrix multiplication kernels. This is the workhorse for all linear projections (Q/K/V, output, shared expert, compressor projections). Supports Q8_0 quantized, F16, and F32 weight formats. Includes decode-time matvec, small-batch prompt matvec (2-8 tokens), and tiled prefill matmul using simdgroup matrix operations.

**Key kernels:**
- `kernel_mul_mv_q8_0_f32` -- Decode Q8_0 matrix-vector multiply
- `kernel_dsv4_shared_gate_up_swiglu_q8_0` -- Fused shared-expert gate/up Q8_0 matvec + SwiGLU activation
- `kernel_mul_mv_f32_f32` / `kernel_mul_mv_f16_f32` -- Dense F32/F16 decode matvec
- `kernel_mul_mv_f32_f32_4` / `kernel_mul_mv_f16_f32_4` -- Vectorized dense matvec with float4/half4 loads
- `kernel_mul_mv_f16_f32_pair_4` -- Paired F16 matvec (two same-shaped projections from one input, used for compressor KV + score)
- `kernel_mul_mv_f32_f32_short` / `kernel_mul_mv_f16_f32_short` -- Scalar fallback for tiny matvecs
- `kernel_mul_mv_ext_f16_f32_r1_{2..5}` / `kernel_mul_mv_ext_q8_0_f32_r1_{2..5}` -- Small-batch prompt matvec for 2-5 tokens
- `kernel_mul_mm_f16_f32` / `kernel_mul_mm_q8_0_f32` -- Tiled matrix-matrix multiply for prefill batches >8 tokens

---

#### 6. [dsv4_hc.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_hc.metal) (~861 lines)

**Computation:** Hyper-Connection (HC) kernels. DS4 uses 4 parallel residual streams (HC=4) instead of the standard single residual. These kernels split the HC mixer into pre-weights, post-gates, and a Sinkhorn-normalized combination matrix; reduce four HC streams into a single sublayer input; and expand sublayer outputs back into four HC streams. Includes decode-time fusions that combine matvec + HC expand into single dispatches.

**Key kernels:**
- `kernel_dsv4_hc_split_sinkhorn` -- Splits HC mixer row into pre/post/comb weights with Sinkhorn normalization (HC=4 specialized path)
- `kernel_dsv4_hc_split_weighted_sum` -- Fused decode HC split + pre-weighted HC reduction
- `kernel_dsv4_hc_split_weighted_sum_norm4` -- Fused decode HC split + weighted sum + RMSNorm (the normal release decode path)
- `kernel_dsv4_hc_expand` -- Expands embedding-sized block back into HC channels (generic)
- `kernel_dsv4_hc_expand4` -- HC=4 specialization of expand
- `kernel_dsv4_shared_down_hc_expand4_q8_0` -- Fused shared-expert down projection + HC expand (FFN tail fusion)
- `kernel_dsv4_q8_hc_expand4_q8_0` -- Fused attention output projection + HC expand (attention tail fusion)
- `kernel_dsv4_hc_weighted_sum` -- Reduces HC channels to normal embedding row with learned pre-weights

---

#### 7. [dsv4_kv.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_kv.metal) (~227 lines)

**Computation:** KV cache management kernels. Implements FP8 (E4M3FN) quantization/dequantization for the non-RoPE portion of KV rows, the ratio-4 compressor state shift, and the single-token compressor frontier update.

**Key kernels:**
- `kernel_dsv4_fp8_kv_quantize_f32` -- FP8 E4M3FN quantize/dequantize round-trip for non-RoPE KV prefix
- `kernel_dsv4_kv_fp8_store_f32` -- Fused FP8 round-trip + F16-rounded raw-cache row write (decode KV finalizer)
- `kernel_dsv4_ratio4_shift_f32` -- Shifts ratio-4 compressor state halves after emitting a compressed row
- `kernel_dsv4_compressor_store_one` -- Single-token compressor frontier update (writes KV + score state directly)

---

#### 8. [dsv4_misc.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_misc.metal) (~1043 lines)

**Computation:** DS4-specific miscellaneous kernels: indexer scoring, top-k mask construction, router selection/normalization, indexed mixed attention (the core sparse attention path for decode), and tiled prefill indexer scoring.

**Key kernels:**
- `kernel_dsv4_indexer_score_one_direct` -- Decode-only ratio-4 indexer score builder (one token, fused head scoring)
- `kernel_dsv4_router_weights_one` -- Decode router weight normalization for one token
- `kernel_dsv4_router_finalize_one` -- Decode router top-k selection with optional hash routing
- `kernel_dsv4_topk_mask` -- Fills compressed-attention mask with -inf
- `kernel_dsv4_topk_mask_scatter` -- Enables selected top-k rows in the mask
- `kernel_dsv4_sort_i32_rows_asc` -- Sorts selected compressed rows by row ID
- `kernel_dsv4_indexed_mixed_attention_heads8` -- Ratio-4 indexed mixed attention (8 heads per threadgroup, decode)
- `kernel_dsv4_indexed_mixed_attention_heads8_rb4` -- Decode specialization staging 4 rows at once
- `kernel_dsv4_indexer_scores_tiled_f32` / `kernel_dsv4_indexer_scores_tiled` -- Tiled prefill score builder (F32 and half-precision Q/K staging)
- `kernel_dsv4_indexer_weighted_sum` -- Collapses per-head indexer scores into one score per compressed row
- `kernel_dsv4_softmax_pool` -- Fused softmax-weighted pooling of compressed KV rows

---

#### 9. [dsv4_rope.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_rope.metal) (~155 lines)

**Computation:** DeepSeek V4's partial Rotary Position Embedding (RoPE). The no-position prefix is copied unchanged; only the rotated tail is transformed using YaRN scaling for extended context.

**Key kernels:**
- `kernel_dsv4_rope_tail_f32` -- Applies partial RoPE with YaRN scaling (supports NeoX and GPT-NeoX modes)

---

#### 10. [flash_attn.metal](file:///Users/moyong/project/ai/ds4/metal/flash_attn.metal) (~1426 lines)

**Computation:** FlashAttention kernels for both prefill (batched multi-query) and decode (single-query vector). Implements tiled QK/V computation with online softmax, ALiBi bias, attention sinks, logit softcap, and optional KV padding. The prefill kernel uses simdgroup matrix multiply for large batch sizes; the decode kernel uses a vectorized single-query path with split-K reduction for long contexts.

**Key kernels:**
- `kernel_flash_attn_ext_pad` -- Pads final partial K/V/mask cache block
- `kernel_flash_attn_ext_blk` -- Mask scan to mark entirely masked/zero blocks
- `kernel_flash_attn_ext_f16_dk512_dv512` -- Prefill FlashAttention for 512-wide F16 K/V rows
- `kernel_flash_attn_ext_vec_f16_dk512_dv512` -- Decode FlashAttention for 512-wide F16 K/V rows
- `kernel_flash_attn_ext_vec_reduce` -- Reduces split-K decode partials into final attention result

---

#### 11. [get_rows.metal](file:///Users/moyong/project/ai/ds4/metal/get_rows.metal) (~54 lines)

**Computation:** Gathers embedding/table rows by integer indices. Used for token embeddings and small indexed tables (router/hash lookup).

**Key kernels:**
- `kernel_get_rows_f32` -- F32 row gather
- `kernel_get_rows_f16` -- F16 to F32 row gather
- `kernel_get_rows_i32` -- I32 row gather

---

#### 12. [glu.metal](file:///Users/moyong/project/ai/ds4/metal/glu.metal) (~36 lines)

**Computation:** SwiGLU activation for the FFN inner state: `silu(gate) * up`. Used between gate/up expert matmuls and the down projection.

**Key kernels:**
- `kernel_swiglu_f32` -- SwiGLU activation

---

#### 13. [moe.metal](file:///Users/moyong/project/ai/ds4/metal/moe.metal) (~1737 lines)

**Computation:** Routed Mixture-of-Experts kernels. The largest and most complex kernel file. Implements quantized expert matmuls for Q8_0, Q2_K, Q4_K, and IQ2_XXS formats, with decode-time expert selection via id tensors, paired gate/up projections, fused SwiGLU activation, and batched prefill MoE with expert-major work mapping and tiled simdgroup matmul.

**Key kernels:**
- `kernel_dsv4_moe_swiglu_weight` / `kernel_dsv4_moe_swiglu_weight_f16` -- Routed MoE activation with clamping and route-weight scaling
- `kernel_mul_mv_id_q8_0_f32` / `kernel_mul_mv_id_q2_K_f32` / `kernel_mul_mv_id_q4_K_f32` / `kernel_mul_mv_id_iq2_xxs_f32` -- Decode expert matvec with id-based expert selection
- `kernel_mul_mv_id_iq2_xxs_pair_f32` -- Paired IQ2_XXS gate/up projection
- `kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32` -- Fused IQ2_XXS paired gate/up + SwiGLU (release decode path)
- `kernel_mul_mv_id_q4_K_pair_f32` -- Paired Q4_K gate/up projection
- `kernel_mul_mv_id_q4_K_pair_swiglu_f32` -- Fused Q4_K paired gate/up + SwiGLU
- `kernel_mul_mv_id_q2_K_sum6_f32` / `kernel_mul_mv_id_q4_K_sum6_f32` -- Sum-over-6-experts down projection (decode)
- `kernel_dsv4_attn_out_low_q8_0_f32` -- Attention output low-rank projection (block-diagonal group mapping)
- `kernel_mul_mm_id_map0_ne20_{1..22}` -- Expert-major work map builder for batched MoE
- `kernel_mul_mm_id_{q8_0,q2_K,q4_K,iq2_xxs}_{f32,f16}` -- Batched prefill MoE tiled matmul

---

#### 14. [norm.metal](file:///Users/moyong/project/ai/ds4/metal/norm.metal) (~153 lines)

**Computation:** RMSNorm kernels with optional weight multiplication. Includes a fused Q/KV dual-normalization kernel that normalizes both the Q-LoRA row and KV row in a single dispatch.

**Key kernels:**
- `kernel_rms_norm_f32_4` -- Plain RMSNorm (no weight)
- `kernel_rms_norm_mul_f32_4` -- RMSNorm with learned weight multiply
- `kernel_dsv4_qkv_rms_norm_f32_4` -- Fused Q + KV RMSNorm with weights

---

#### 15. [repeat.metal](file:///Users/moyong/project/ai/ds4/metal/repeat.metal) (~52 lines)

**Computation:** Repeats a source row into the HC channel dimension. Used when the token embedding must become an HC activation block before layer 0.

**Key kernels:**
- `kernel_repeat_f32` -- F32 repeat for HC expansion

---

#### 16. [set_rows.metal](file:///Users/moyong/project/ai/ds4/metal/set_rows.metal) (~55 lines)

**Computation:** Scatters rows into the KV cache by token position. Used after Q/K/V preparation so decode and later prefill chunks can attend to previous tokens.

**Key kernels:**
- `kernel_set_rows_f32_i32` -- F32/I32 scatter for KV-cache writes

---

#### 17. [softmax.metal](file:///Users/moyong/project/ai/ds4/metal/softmax.metal) (~241 lines)

**Computation:** Row softmax with optional ALiBi bias and mask. Used in the compressor pooling compatibility path for the single-compressor-row case.

**Key kernels:**
- `kernel_soft_max_f32` -- Scalar F32 row softmax
- `kernel_soft_max_f32_4` -- Vectorized float4 row softmax

---

#### 18. [sum_rows.metal](file:///Users/moyong/project/ai/ds4/metal/sum_rows.metal) (~102 lines)

**Computation:** Row reduction to sum or mean. Used to preserve the compressor-pooling graph boundary in the single-compressor-row case.

**Key kernels:**
- `kernel_sum_rows_f32_f32` -- F32 row sum/mean reduction

---

#### 19. [unary.metal](file:///Users/moyong/project/ai/ds4/metal/unary.metal) (~312 lines)

**Computation:** Generic unary elementwise operations selected by function constants. Supports 30+ operations (sigmoid, SiLU, softplus, sqrt, clamp, scale, fill, GELU, etc.). Also includes a fused softplus+sqrt kernel for the decode router probability transform.

**Key kernels:**
- `kernel_unary_f32_f32` / `kernel_unary_f32_f32_4` / `kernel_unary_f16_f16` -- Generic unary ops via function constants
- `kernel_dsv4_softplus_sqrt_f32_4` -- Fused softplus + sqrt for decode router logit transformation

---

### Metal Runtime Bridge

#### [ds4_metal.h](file:///Users/moyong/project/ai/ds4/ds4_metal.h) (~789 lines)

The public C header defines the API surface. Key sections:

1. **Tensor & Command Management** (lines 16-35): Opaque `ds4_metal_tensor` type, alloc/free/view/read/write/copy, and command buffer begin/flush/end/synchronize.

2. **Model Weight Mapping** (lines 37-41): `ds4_metal_set_model_map` / `ds4_metal_set_model_map_range` -- maps model weights into GPU-visible memory (up to 16 views, max ~704 MB per tensor).

3. **Embeddings & Indexer** (lines 42-118): Token embedding into HC state, indexer scoring (single-token, prefill, decode-batch), and top-k mask construction.

4. **Dense Projections, Norms, RoPE, KV** (lines 120-291): Q8_0/F16/F32 matmul, shared-expert gate/up+SwiGLU, F16 paired matmul, RMSNorm (plain, weighted, fused Q/KV), head RMSNorm, FP8 KV quantize, RoPE tail, KV store operations.

5. **KV Compression & Attention** (lines 292-548): Compressor update/store/prefill (including ratio-4 replay and state), attention decode/prefill heads (raw, mixed, indexed, static-mixed, masked-mixed), attention output projection (grouped low-rank + Q8_0 batch).

6. **Router, MoE, HC** (lines 549-788): SwiGLU, add, router select (single/batch with hash mode), routed MoE (single/batch), HC split/weighted-sum/expand (with fusions for decode).

#### [ds4_metal.m](file:///Users/moyong/project/ai/ds4/ds4_metal.m) (~14,400+ lines)

The Objective-C implementation. Key architectural patterns:

- **Global State** (lines 33-182): Singleton `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, command buffer/encoder, pipeline state cache, model buffer cache, and a large set of pre-allocated scratch buffers for intermediate computations (flash attention, compressor, router, indexer, MoE, etc.).

- **Pipeline Management** (line 2642+): `ds4_metal_init` creates the Metal device, compiles all `.metal` files into a single library, and creates ~100+ `MTLComputePipelineState` objects. Pipelines are cached by name and reused across inference calls.

- **Tensor System** (lines 3748+): `DS4MetalTensor` wraps an `MTLBuffer` with offset/bytes/owner metadata. Tensors are device-resident across the entire prefill/decode sequence. Views allow offset-based sub-tensors without copies.

- **Command Batching** (lines 3875+): `ds4_metal_begin_commands` / `ds4_metal_flush_commands` / `ds4_metal_end_commands` manage command buffer lifecycle. Multiple kernel dispatches are batched into a single command buffer and submitted together for GPU efficiency.

- **Model Weight Views** (lines 4340+): Model weights are mmap'd and wrapped as `MTLBuffer` objects using `newBufferWithBytesNoCopy:length:options:deallocator:`. Up to 16 views are supported, enabling the model to exceed single-buffer size limits.

- **Kernel Dispatch Helpers** (throughout): Each public API function (e.g., `ds4_metal_matmul_q8_0_tensor`) encodes the appropriate kernel with its arguments, sets threadgroup sizes, and dispatches. Many functions include logic to select between decode (matvec) and prefill (matmul) paths based on token count.

---

### Architectural Summary

The DS4 Metal compute layer implements a **DeepSeek V4-style transformer** with these distinctive features:

| Feature | Implementation |
|---|---|
| **Hyper-Connections (HC=4)** | 4 parallel residual streams per layer, Sinkhorn-normalized mixing, fused split+reduce+norm kernels for decode |
| **Compressed Attention** | Ratio-4 KV compression with rolling state, sparse indexer (64 heads, 128-dim), top-k row selection, indexed mixed attention |
| **Mixture-of-Experts** | 6 selected experts per token, Q2_K/Q4_K/IQ2_XXS quantized weights, fused gate/up+SwiGLU, batched prefill with expert-major mapping |
| **FP8 KV Cache** | E4M3FN quantization for non-RoPE KV prefix, fused FP8 round-trip + F16 raw-cache write |
| **Partial RoPE** | Only the tail dimensions receive rotary embeddings; the no-position prefix is copied unchanged |
| **Attention Sinks** | Learnable sink values integrated into FlashAttention online softmax |
| **Decode Fusions** | Multiple kernels fuse matvec + HC expand, shared-down + HC expand, HC split + weighted sum + RMSNorm to minimize dispatch overhead |

The total Metal shader code spans approximately **7,000+ lines** across 19 files, with the runtime bridge adding another **14,400+ lines** of Objective-C glue. The system is designed for Apple Silicon GPU execution, making heavy use of simdgroup matrix operations, threadgroup shared memory, and function-constant-based kernel specialization.
        
          

        
            
toolName: search_by_regex
            
status: failed
          
query: \n
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^static (void|bool|int|char|long|size_t|const|double|ssize_t|uint64_t|uint32_t|uint8_t|openai|anthropic|kv_|server_|trace_)
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          
Now let me read the last portion of the file and the key struct definitions:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now let me get the total line count and check the end of the file:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4_server.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: search_by_regex
            
status: success
          
query: ^
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now let me read the weight binding structures and the key struct at line 1838:
        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now I have a comprehensive understanding of the file. Here is the full analysis:

---

## Comprehensive Analysis of [ds4_server.c](file:///Users/moyong/project/ai/ds4/ds4_server.c)

### 1. Total Lines of Code

**7,672 lines** (the file ends at line 7672).

---

### 2. Major Sections / Functional Areas

The file is organized into these major functional areas:

| Section | Lines | Description |
|---------|-------|-------------|
| **Includes & Globals** | 1-51 | Standard library includes, signal handler, global stop flag |
| **Utility / Foundation** | 53-437 | `buf` dynamic buffer, `xmalloc`/`xrealloc`/`xstrdup`, JSON parser (hand-written recursive descent) |
| **Request Data Structures & Parsing** | 439-1889 | `request`, `chat_msg`, `tool_call`, `stop_list`, OpenAI/Anthropic request parsers, DSML rendering |
| **OpenAI Chat/Completion Request Parsing** | 1890-2427 | `parse_chat_request`, `parse_anthropic_request`, `parse_completion_request` |
| **Network I/O & HTTP** | 2427-2516 | `send_all`, `json_escape`, `json_escape_n`, `json_escape_fragment_n` |
| **DSML Tool Call Parsing** | 2517-2791 | `tool_calls_started/finished`, `dsml_unescape_text`, `dsml_attr`, `parse_generated_message`, JSON output helpers |
| **HTTP Response & SSE Streaming** | 2792-2931 | `http_response`, `http_error`, `sse_headers`, `sse_chunk`, `sse_done`, `sse_chat_finish` |
| **OpenAI Structured Streaming** | 2932-3440 | `openai_stream`, `openai_tool_stream` state machines, incremental tool-call delta emission |
| **Anthropic Structured Streaming** | 3441-3927 | `anthropic_stream`, content block management, `anthropic_sse_*` functions, `anthropic_final_response` |
| **Server Core & Job Queue** | 3928-3993 | `server` struct, `job` struct, worker thread infrastructure |
| **Disk KV Cache** | 3995-4739 | SHA1 implementation, file I/O, cache eviction, store/load/refresh logic |
| **Trace Diagnostics** | 4741-5033 | `trace_cache_diag`, `trace_begin/piece/event/finish` for debugging cache misses |
| **Generation Engine** | 5035-5745 | `generate_job` -- the main inference loop: prefill, decode, stop detection, tool-call detection, streaming |
| **Job Queue & Worker Thread** | 5747-5787 | `enqueue`, `dequeue`, `worker_main` |
| **HTTP Server** | 5789-6061 | `http_request`, `read_http_request`, `client_main`, `listen_on`, socket configuration |
| **CLI & Main** | 6063-6418 | `server_config`, `parse_options`, `usage`, `main` (production) |
| **Unit Tests** | 6419-7672 | `#ifdef DS4_SERVER_TEST` block with ~30 test functions |

---

### 3. Key Data Structures

| Structure | Line | Purpose |
|-----------|------|---------|
| [buf](file:///Users/moyong/project/ai/ds4/ds4_server.c#L53-L57) | 53 | Dynamic byte buffer (ptr/len/cap) -- the foundational string builder |
| [req_kind](file:///Users/moyong/project/ai/ds4/ds4_server.c#L439-L442) | 439 | Enum: `REQ_CHAT`, `REQ_COMPLETION` |
| [api_style](file:///Users/moyong/project/ai/ds4/ds4_server.c#L444-L447) | 444 | Enum: `API_OPENAI`, `API_ANTHROPIC` |
| [tool_call](file:///Users/moyong/project/ai/ds4/ds4_server.c#L449-L453) | 449 | Single tool invocation: id, name, arguments |
| [tool_calls](file:///Users/moyong/project/ai/ds4/ds4_server.c#L455-L459) | 455 | Dynamic array of `tool_call` |
| [tool_schema_order](file:///Users/moyong/project/ai/ds4/ds4_server.c#L461-L466) | 461 | Tool name + ordered property names (for schema-ordered output) |
| [tool_schema_orders](file:///Users/moyong/project/ai/ds4/ds4_server.c#L468-L472) | 468 | Dynamic array of `tool_schema_order` |
| [chat_msg](file:///Users/moyong/project/ai/ds4/ds4_server.c#L474-L480) | 474 | Chat message: role, content, reasoning, tool_call_id, calls |
| [chat_msgs](file:///Users/moyong/project/ai/ds4/ds4_server.c#L482-L486) | 482 | Dynamic array of `chat_msg` |
| [stop_list](file:///Users/moyong/project/ai/ds4/ds4_server.c#L488-L493) | 488 | Stop sequences with max_len for streaming holdback |
| [request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L495-L514) | 495 | Parsed API request: kind, api, prompt tokens, model, stops, sampling params, stream flags, think mode |
| [json_arg / json_args](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1600-L1611) | 1600 | Parsed JSON object key-value pairs with type tracking |
| [openai_stream_mode](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2932-L2937) | 2932 | Enum: THINKING, TEXT, TOOL, SUPPRESS |
| [openai_tool_stream_state](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2939-L2945) | 2939 | Enum for DSML-to-JSON tool streaming FSM |
| [openai_tool_stream](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2947-L2961) | 2947 | State for streaming DSML tool calls as OpenAI JSON deltas |
| [openai_stream](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2963-L2971) | 2963 | Top-level OpenAI streaming state machine |
| [anthropic_stream_mode](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3569-L3573) | 3569 | Enum: THINKING, TEXT, SUPPRESS |
| [anthropic_block_type](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3575-L3579) | 3575 | Enum: NONE, THINKING, TEXT |
| [anthropic_stream](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3581-L3590) | 3581 | Anthropic streaming state machine |
| [kv_entry](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3930-L3943) | 3930 | Disk cache entry: SHA1, path, quant bits, token count, hit count, timestamps, sizes |
| [kv_cache_options](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3945-L3951) | 3945 | Cache tuning: min_tokens, cold_max, continued interval, boundary trim/align |
| [kv_disk_cache](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3953-L3963) | 3953 | Full disk cache state: enabled flag, dir, budget, entries, options |
| [server](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3965-L3981) | 3965 | Central server state: engine, session, KV cache, mutexes, job queue, trace file |
| [job](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3986-L3993) | 3986 | Stack-owned per-request job: fd, request, done flag, mutex/cond |
| [sha1_ctx](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4095-L4100) | 4095 | Hand-rolled SHA1 hash context |
| [kv_cache_reason](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4044-L4050) | 4044 | Enum: UNKNOWN, COLD, CONTINUED, EVICT, SHUTDOWN |
| [trace_cache_diag](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4760-L4769) | 4760 | Cache miss diagnostic: token window around first mismatch |
| [server_prefill_progress](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5035-L5046) | 5035 | Prefill progress tracking for logging |
| [thinking_state](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5096-L5100) | 5096 | Tracks whether the model is inside a thinking block |
| [http_request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5789-L5794) | 5789 | Parsed HTTP request: method, path, body |
| [server_config](file:///Users/moyong/project/ai/ds4/ds4_server.c#L6063-L6074) | 6063 | CLI-parsed configuration |

---

### 4. Major Functions and Approximate Line Ranges

#### Foundation & JSON Parser (Lines 42-437)
| Function | Lines | Description |
|----------|-------|-------------|
| [stop_signal_handler](file:///Users/moyong/project/ai/ds4/ds4_server.c#L42) | 42-51 | SIGINT/SIGTERM handler |
| [buf_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L90) | 90-139 | Dynamic buffer operations: reserve, append, putc, puts, printf, take, free |
| [json_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L141) | 141-437 | Hand-written JSON parser: ws, lit, string, number, int, bool, skip, raw_value, content |

#### Request Structures & Lifecycle (Lines 439-630)
| Function | Lines | Description |
|----------|-------|-------------|
| [tool_call_free/calls_free/push](file:///Users/moyong/project/ai/ds4/ds4_server.c#L516) | 516-535 | Tool call memory management |
| [chat_msg_free/msgs_free/push](file:///Users/moyong/project/ai/ds4/ds4_server.c#L537) | 537-558 | Chat message memory management |
| [request_init / request_free](file:///Users/moyong/project/ai/ds4/ds4_server.c#L608) | 608-630 | Request initialization with DeepSeek API defaults |

#### API Parsing & Thinking Mode (Lines 632-734)
| Function | Lines | Description |
|----------|-------|-------------|
| [parse_reasoning_effort_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L637) | 637-660 | Parse reasoning effort from string/JSON |
| [parse_thinking_control_value](file:///Users/moyong/project/ai/ds4/ds4_server.c#L662) | 662-699 | Parse OpenAI thinking control object |
| [parse_output_config_effort](file:///Users/moyong/project/ai/ds4/ds4_server.c#L701) | 701-733 | Parse Anthropic output_config.effort |

#### Stop Sequences & Streaming Safety (Lines 743-898)
| Function | Lines | Description |
|----------|-------|-------------|
| [stop_list_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L743) | 743-821 | Stop sequence management and stream-safe length calculation |
| [utf8_stream_safe_len](file:///Users/moyong/project/ai/ds4/ds4_server.c#L836) | 836-858 | UTF-8 boundary-safe streaming length |

#### Tool Schema & Message Parsing (Lines 893-1248)
| Function | Lines | Description |
|----------|-------|-------------|
| [parse_function_call](file:///Users/moyong/project/ai/ds4/ds4_server.c#L893) | 893-940 | Parse OpenAI function_call from JSON |
| [parse_tool_calls_value](file:///Users/moyong/project/ai/ds4/ds4_server.c#L941) | 941-1000 | Parse OpenAI tool_calls array |
| [parse_schema_properties](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1037) | 1037-1085 | Extract property order from JSON schema |
| [parse_tools_value](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1138) | 1138-1170 | Parse OpenAI tools array |
| [parse_messages](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1171) | 1171-1248 | Parse OpenAI messages array |

#### Anthropic API Parsing (Lines 1251-1572)
| Function | Lines | Description |
|----------|-------|-------------|
| [parse_anthropic_content_block](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1261) | 1261-1385 | Parse Anthropic content blocks (text, tool_use, tool_result, thinking) |
| [parse_anthropic_messages](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1421) | 1421-1481 | Parse Anthropic messages array |
| [parse_anthropic_system](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1527) | 1527-1572 | Parse Anthropic system prompt |

#### DSML Rendering (Lines 1573-1889)
| Function | Lines | Description |
|----------|-------|-------------|
| [append_tools_prompt_text](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1573) | 1573-1596 | Render tool schemas into system prompt |
| [json_args_parse](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1638) | 1638-1681 | Parse JSON object into ordered key-value list |
| [append_dsml_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1683) | 1683-1793 | DSML XML escaping and rendering helpers |
| [render_chat_prompt_text](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1803) | 1803-1884 | **Core prompt renderer**: converts chat messages to DS4 DSML format |

#### Top-Level Request Parsers (Lines 1890-2427)
| Function | Lines | Description |
|----------|-------|-------------|
| [parse_chat_request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L1890) | 1890-2054 | Parse OpenAI `/v1/chat/completions` body |
| [parse_anthropic_request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2055) | 2055-2249 | Parse Anthropic `/v1/messages` body |
| [parse_completion_request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2280) | 2280-2427 | Parse OpenAI `/v1/completions` body |

#### Network I/O & JSON Escaping (Lines 2427-2516)
| Function | Lines | Description |
|----------|-------|-------------|
| [send_all](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2427) | 2427-2453 | Reliable full send with poll-based stall timeout |
| [json_escape / json_escape_n / json_escape_fragment_n](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2454) | 2454-2516 | JSON string escaping for output |

#### DSML Output Parsing (Lines 2517-2791)
| Function | Lines | Description |
|----------|-------|-------------|
| [tool_calls_started / tool_calls_finished](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2517) | 2517-2527 | Detect DSML tool-call block boundaries in generated text |
| [dsml_unescape_text](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2543) | 2543-2569 | Unescape DSML XML entities |
| [dsml_attr](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2570) | 2570-2582 | Extract XML attribute from tag string |
| [split_reasoning_content](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2597) | 2597-2612 | Split generated text at `</think` boundary into reasoning + content |
| [parse_generated_message](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2614) | 2614-2742 | **Core output parser**: extract content, reasoning, and tool calls from model output |
| [append_tool_calls_json](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2750) | 2750-2791 | Serialize tool calls to OpenAI JSON format |

#### HTTP & SSE Infrastructure (Lines 2792-2931)
| Function | Lines | Description |
|----------|-------|-------------|
| [http_response / http_error](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2792) | 2792-2821 | Send HTTP responses |
| [sse_headers / sse_chunk / sse_done / sse_chat_finish](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2822) | 2822-2931 | SSE streaming primitives |

#### OpenAI Structured Streaming (Lines 2932-3440)
| Function | Lines | Description |
|----------|-------|-------------|
| [openai_stream_start](file:///Users/moyong/project/ai/ds4/ds4_server.c#L2973) | 2973-2977 | Initialize OpenAI streaming state |
| [sse_chat_tool_call_start_delta](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3006) | 3006-3024 | Emit tool-call header SSE delta |
| [openai_tool_stream_init](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3138) | 3138-3171 | Initialize DSML tool streaming FSM |
| [openai_tool_stream_update](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3246) | 3246-3321 | Drive DSML-to-JSON tool streaming FSM |
| [openai_sse_stream_update](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3322) | 3322-3403 | Top-level OpenAI streaming: thinking/text/tool mode switching |
| [openai_sse_finish_live](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3404) | 3404-3431 | Finalize OpenAI streaming with tool-call blocks |
| [final_response](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3441) | 3441-3477 | Non-streaming OpenAI final JSON response |

#### Anthropic Streaming (Lines 3478-3927)
| Function | Lines | Description |
|----------|-------|-------------|
| [anthropic_final_response](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3539) | 3539-3556 | Non-streaming Anthropic JSON response |
| [anthropic_sse_start_live](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3592) | 3592-3611 | Start Anthropic SSE stream |
| [anthropic_sse_stream_update](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3745) | 3745-3823 | Drive Anthropic thinking/text streaming |
| [anthropic_sse_tool_blocks_live](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3825) | 3825-3866 | Emit Anthropic tool_use content blocks |
| [anthropic_sse_finish_live](file:///Users/moyong/project/ai/ds4/ds4_server.c#L3880) | 3880-3894 | Finalize Anthropic SSE stream |

#### KV Disk Cache (Lines 3995-4739)
| Function | Lines | Description |
|----------|-------|-------------|
| [sha1_*](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4106) | 4106-4211 | Hand-rolled SHA1 implementation |
| [kv_cache_refresh](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4337) | 4337-4352 | Scan cache directory and rebuild in-memory index |
| [kv_cache_evict](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4400) | 4400-4432 | Evict lowest-value entries when over budget |
| [kv_cache_store_live_prefix](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4518) | 4518-4637 | Write a KV checkpoint to disk |
| [kv_cache_try_load](file:///Users/moyong/project/ai/ds4/ds4_server.c#L4678) | 4678-4739 | Attempt to load a matching disk checkpoint |

#### Generation Engine (Lines 5258-5745)
| Function | Lines | Description |
|----------|-------|-------------|
| [generate_job](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5258) | 5258-5745 | **The main inference loop**: cache lookup, prefill, token-by-token decode, stop/tool detection, streaming output |

#### Server Infrastructure (Lines 5747-6418)
| Function | Lines | Description |
|----------|-------|-------------|
| [enqueue / dequeue](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5747) | 5747-5773 | Thread-safe job queue |
| [worker_main](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5775) | 5775-5787 | Worker thread: dequeue and generate |
| [read_http_request](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5828) | 5828-5874 | Read and parse HTTP request from socket |
| [client_main](file:///Users/moyong/project/ai/ds4/ds4_server.c#L5943) | 5943-6018 | Client thread: read request, parse, enqueue, wait for completion |
| [main](file:///Users/moyong/project/ai/ds4/ds4_server.c#L6297) | 6297-6418 | Production main: signal setup, engine init, accept loop, graceful shutdown |

---

### 5. Interesting Patterns & Architectural Decisions

**1. Single-Worker Architecture with Stack-Owned Jobs**
The server uses exactly one inference worker thread that owns the `ds4_session` (and thus all live KV cache state). Client threads parse requests and enqueue `job` structs that are **stack-allocated** on the client thread. The worker signals completion via per-job mutex/condvar. This avoids heap allocation per request and keeps all graph mutations in one thread, eliminating the need for locking around the Metal session.

**2. Hand-Written JSON Parser**
Rather than using a JSON library, the file contains a complete recursive-descent JSON parser (~300 lines). It is intentionally selective: it extracts only fields that affect model semantics, rendering, streaming, or cache keys, and skips unknown extension fields. This keeps the binary dependency-free and avoids allocating full JSON DOMs.

**3. Hand-Rolled SHA1**
The KV cache keys are SHA1 hashes of token ID sequences. The SHA1 implementation is embedded directly (~100 lines) rather than depending on OpenSSL or CommonCrypto. This is used for cache file naming and integrity.

**4. DSML (DeepSeek Markup Language) as Internal Format**
The server uses a custom XML-like markup called DSML (with `|DSML|` delimiters using fullwidth pipe characters) to encode tool calls in the model's prompt and output. This is distinct from the JSON format that OpenAI/Anthropic clients expect. The server performs bidirectional translation: JSON-to-DSML when rendering prompts, and DSML-to-JSON when parsing model output.

**5. Schema-Ordered Tool Arguments**
Tool call arguments are reordered to match the property order in the tool's JSON schema. This is tracked via `tool_schema_order` structs extracted during request parsing. The reordering is applied both when rendering DSML prompts and when serializing JSON output, ensuring the model sees a consistent parameter order that matches what the client will send back.

**6. Streaming FSMs for Tool Calls**
Both OpenAI and Anthropic streaming use finite state machines (`openai_tool_stream` and `anthropic_stream`) to translate the model's DSML output into API-compliant streaming JSON in real time. These FSMs handle partial tags, UTF-8 boundaries, DSML entity escaping, and parameter-by-parameter emission of tool arguments as JSON deltas.

**7. Three-Tier KV Cache Strategy**
The KV cache has three lookup levels: (1) in-memory checkpoint comparison (fastest), (2) disk cache load (SHA1-based file lookup), (3) cold prefill (full recompute). Cache stores happen at four trigger points: cold (long first prompt prefix), continued (interval-based during generation), evict (before replacing the live session), and shutdown.

**8. Canonicalization After Tool Calls**
After a tool-call finish, the server re-renders the tool-call output in canonical form and re-tokenizes it. If the canonical form differs from what the model actually generated, the session is rewound and re-synced. This prevents future cache misses caused by the model generating slightly different DSML formatting than what the next request's prompt renderer would produce.

**9. Non-Blocking Client Sockets After Enqueue**
Client sockets are set to non-blocking mode once the request is queued to the worker. The comment explains that a blocked socket would block every other request since the single worker writes streaming responses directly. Slow clients are failed rather than back-pressuring the model.

**10. Dual Main Functions via Preprocessor**
The file has two `main()` functions: one at line 6297 (production, guarded by `#ifndef DS4_SERVER_TEST`) and one at line 7661 (test harness, guarded by `#ifndef DS4_SERVER_TEST_NO_MAIN`). The test section (lines 6419-7672) contains approximately 30 unit tests covering JSON parsing, DSML rendering, streaming FSMs, stop lists, KV cache eviction, and thinking state tracking.

**11. No External Dependencies**
The entire server is self-contained in a single C file with only POSIX and standard library includes. No curl, no JSON library, no HTTP framework. This is a deliberate choice for minimalism and build simplicity on macOS with Metal.

**12. Thinking Mode Integration**
The server deeply integrates DeepSeek's thinking mode (`DS4_THINK_NONE/HIGH/MAX`). In thinking mode, sampling parameters are overridden to temperature=1, top_p=1, no top_k, no min_p (matching the official API). The `thinking_state` struct tracks whether the model is currently inside a `<think` block by maintaining a small tail buffer of recent characters.
        
          

        
            
toolName: view_files
            
status: success
          
            
filePath: /Users/moyong/project/ai/ds4/ds4.c
          
Now I have a comprehensive understanding of the file. Let me compile the full analysis.

---

## Comprehensive Analysis of `/Users/moyong/project/ai/ds4/ds4.c`

### 1. Total Lines of Code

**16,677 lines** (the file contains 16,677 lines based on the last read at line 16,677).

### 2. Major Sections / Functional Areas

The file is organized into 21 clearly delineated sections, each marked with `/* =====...=====` banner comments:

| # | Lines | Section Name | Description |
|---|-------|-------------|-------------|
| 1 | 1-72 | **Preamble & Constants** | File header, includes, `#define` constants (RMS eps, RoPE freq, expert weight scale, SwiGLU clamp, reasoning effort prefix) |
| 2 | 73-114 | **Fixed DeepSeek V4 Flash Shape** | Hardcoded model architecture constants (43 layers, 4096 embed, 129280 vocab, 64 heads, 256 experts, etc.) |
| 3 | 115-373 | **GGUF Quant Block Formats** | Quantized tensor block structs (Q2_K, Q4_K, Q8_K, IQ2_XXS) and the IQ2_XXS dequantization lookup tables |
| 4 | 374-803 | **Shared Helpers, Allocation Guards, Threads, Cursor Reads** | Fatal error helpers, allocation guard system, pthread worker pool (`ds4_thread_pool`), GGUF byte cursor, `ds4_layer_compress_ratio()` |
| 5 | 804-1354 | **GGUF Parsing and Model Mapping** | GGUF type info table, `ds4_model`/`ds4_tensor`/`ds4_kv` structs, metadata parsing, tensor directory parsing, `model_open()` with mmap, `model_summary()`, `model_warm_weights()` |
| 6 | 1355-1837 | **Scalar Conversion and Quantized Tensor Kernels** | `f16_to_f32`, `f32_to_f16`, FP8 KV quantize, `ds4_quantize_row_q8_K`, `ds4_vec_dot_q2_K_q8_K`, `ds4_vec_dot_iq2_xxs_pair_q8_K` (NEON-optimized where available) |
| 7 | 1838-2534 | **Fixed Weight Binding and Model Validation** | `ds4_layer_weights`, `ds4_weights`, `ds4_mtp_weights` structs; metadata validation, config validation, `weights_bind()`, `mtp_weights_bind()`, `weights_free()`, `embed_token_f16()` |
| 8 | 2535-3516 | **CPU Dense Matvec Kernels** | `rms_norm_*`, `matvec_f16`, `matvec_f16_serial`, `matvec_q8_0` (and pair/batch/grouped variants), `matvec_f32`, `matvec_any`, decode scratch management |
| 9 | 3517-4024 | **CPU Expert Matvec Kernels** | `matvec_iq2_xxs_expert_pair_prequant`, `matvec_iq2_xxs_experts_mid_prequant`, `matvec_q2_k_expert`, `matvec_q2_k_experts_accum_prequant`, batched expert kernels for prefill, `sum_down_pairs` |
| 10 | 4025-4434 | **Hyper-Connection Transforms** | `hc_split_sinkhorn_one`, `hc_pre_from_state_one`, `hc_post_one`, batched HC pre/post/combine, `hc_pre_norm_batch` |
| 11 | 4435-4853 | **Attention Projections, RoPE, and Attention Output** | Q projection (low-rank with LoRA), KV projection, RoPE (`rope_tail_layer_inplace`), sink-aware attention scoring, grouped LoRA output projection |
| 12 | 4854-5858 | **Mixture-of-Experts FFN** | `swiglu`, `layer_shared_ffn_one`, hash-based expert routing, top-k routing, `layer_routed_moe_one`, batched FFN for prefill, `layer_ffn_shared_batch` |
| 13 | 5859-7729 | **KV Cache, Compressors, and CPU Layer Execution** | `ds4_layer_cache`, `ds4_kv_cache`, decode scratch arena, KV compression, indexer attention, full CPU decode/prefill layer loop, `cpu_decode_one`, `cpu_prefill_tokens` |
| 14 | 7730-7782 | **Metal Reference Comparison Helpers** | `max_abs_diff`, `rms_abs_diff`, `argmax_f32` (diagnostic only) |
| 15 | 7783-8086 | **Metal Release Graph State** | `ds4_metal_graph` struct definition, persistent KV state tensors, speculative decoding scratch, prefill batch tensors |
| 16 | 8087-8192 | **Metal Diagnostic Dump Hooks** | Environment-variable-controlled tensor dump for debugging Metal vs CPU divergence |
| 17 | 8193-8548 | **Metal Release Graph Allocation** | `metal_graph_alloc_raw_cap` -- allocates all Metal graph tensors for a given context size |
| 18 | 8549-9631 | **Metal Decode Release Helpers and Reference Fallbacks** | Fused vs unfused Metal decode paths, environment-variable-controlled fallback to reference kernels, `metal_graph_encode_token_raw_swa`, `metal_graph_encode_mtp_token` |
| 19 | 9632-10234 | **Metal Diagnostic Comparisons** | `metal_graph_trace_layer_stages` -- per-layer CPU vs Metal comparison for testing |
| 20 | 10235-13408 | **Metal Release Decode and Prefill** | `metal_graph_encode_token_raw_swa` (full decode), `metal_graph_prefill_chunked_range` (batched prefill), Metal graph encode/decode layer loop, MTP draft on Metal |
| 21 | 13409-14675 | **Tokenizer and Chat Prompt Encoding** | `ds4_vocab` struct, GPT-2 byte-level BPE tokenizer, open-addressed hash tables, `ds4_tokenize_text`, `ds4_encode_chat_prompt`, sampling (`sample_full_vocab`, `sample_argmax`, `sample_top_k`) |
| 22 | 14676-14788 | **Engine API and Process Lock** | `ds4_engine` struct, `ds4_engine_open`, `ds4_engine_close`, single-instance lock via `flock`, backend selection |
| 23 | 14789-15002 | **Session Snapshot Payloads** | `ds4_session` struct, `ds4_spec_frontier`, checkpoint save/load, speculative frontier snapshot/restore/commit |
| 24 | 15003-16677 | **Session API and Speculative Decoding** | `ds4_session_create`, `ds4_session_sync`, `ds4_session_eval`, `ds4_session_eval_speculative_argmax` (MTP speculative decode state machine), `ds4_session_invalidate`, `ds4_session_rewind` |

### 3. Key Data Structures

| Structure | Line | Purpose |
|-----------|------|---------|
| `block_q2_K` | 128 | Q2_K quantized block (84 bytes, 256 elements) |
| `block_q4_K` | 135 | Q4_K quantized block (144 bytes) |
| `block_q8_K` | 142 | Q8_K activation block (292 bytes) |
| `block_iq2_xxs` | 148 | IQ2_XXS quantized block (66 bytes) |
| `ds4_str` | 386 | Non-owning string view (ptr + len) |
| `ds4_cursor` | 393 | Byte cursor for GGUF parsing (base + size + pos + error) |
| `ds4_thread_pool` | 596 | Persistent pthread worker pool with generation-based dispatch |
| `ds4_kv` | 878 | GGUF metadata key-value entry |
| `ds4_tensor` | 884 | GGUF tensor descriptor (name, dims, type, offsets) |
| `ds4_model` | 895 | Mapped GGUF file (fd, mmap, metadata, tensor directory) |
| `ds4_layer_weights` | 1838 | Per-layer weight pointers (HC, attention, compressor, indexer, FFN, MoE) -- 35 tensor pointers |
| `ds4_weights` | 1876 | Top-level weight table (token embedding, output, 43 layer weight sets) |
| `ds4_mtp_weights` | 1886 | Multi-token prediction draft weights |
| `ds4_layer_cache` | 5869 | Per-layer CPU KV cache (raw SWA, compressed, indexer) |
| `ds4_kv_cache` | 5887 | Full CPU KV cache (43 layers) |
| `ds4_metal_graph` | 7792 | Metal GPU graph state (decode tensors, per-layer KV caches, prefill batch, MTP scratch) |
| `ds4_vocab` | 13518 | Tokenizer vocabulary (token strings, special IDs, hash tables) |
| `ds4_engine` | 13532 | Engine instance (model, vocab, weights, backend, MTP config) |
| `ds4_session` | 14770 | Inference session (engine, Metal graph, checkpoint, logits, MTP state) |
| `ds4_spec_frontier` | 15003 | Speculative decode frontier (per-layer compressed row counts for rollback) |

### 4. Major Functions and Approximate Line Ranges

#### GGUF Loading & Model
| Function | Lines | Description |
|----------|-------|-------------|
| `iq2xxs_signed_grid_init` | 303-373 | Initialize IQ2_XXS dequantization lookup table |
| `parse_metadata` | 1093-1119 | Parse GGUF metadata key-value table |
| `parse_tensors` | 1123-1173 | Parse GGUF tensor directory |
| `model_open` | 1174-1220 | mmap the GGUF file, parse header/metadata/tensors |
| `model_summary` | 1226-1327 | Print model size and tensor summary |
| `model_warm_weights` | 1328-1354 | Prefetch model pages into page cache |

#### Quantized Kernels
| Function | Lines | Description |
|----------|-------|-------------|
| `ds4_quantize_row_q8_K` | 1508-1547 | Quantize float row to Q8_K blocks |
| `ds4_vec_dot_q2_K_q8_K` | 1548-1756 | Q2_K x Q8_K dot product (NEON-optimized) |
| `ds4_vec_dot_iq2_xxs_pair_q8_K` | 1757-1837 | Paired IQ2_XXS x Q8_K dot product |

#### Weight Binding & Validation
| Function | Lines | Description |
|----------|-------|-------------|
| `weights_bind` | 2429-2487 | Bind all 43 layers of weight tensors by name |
| `mtp_weights_bind` | 2489-2529 | Bind MTP draft model weights |
| `config_validate_model` | 2343-2428 | Validate model metadata matches fixed DS4 shape |
| `weights_validate_layout` | 2136-2206 | Validate tensor shapes and quant types |

#### CPU Dense Matvec
| Function | Lines | Description |
|----------|-------|-------------|
| `matvec_f16` | 2620-2635 | F16 matrix-vector multiply (parallel) |
| `matvec_q8_0` | 3345-3349 | Q8_0 matrix-vector multiply (dispatch) |
| `matvec_any` | 3350-3358 | Dispatch F32/F16/Q8_0 matvec by type |
| `matmul_q8_0_batch` | 3276-3296 | Batched Q8_0 matrix-matrix multiply |
| `matvec_q8_0_grouped_rows` | 3396-3434 | Grouped-row Q8_0 matvec for LoRA output |

#### CPU Expert Kernels
| Function | Lines | Description |
|----------|-------|-------------|
| `matvec_iq2_xxs_expert_pair_prequant` | 3626-3653 | Paired IQ2_XXS expert gate+up projection |
| `matvec_iq2_xxs_experts_mid_prequant` | 3696-3740 | All selected experts' SwiGLU mid computation |
| `matvec_q2_k_experts_accum_prequant` | 3813-3853 | Accumulated Q2_K expert down projections |

#### Hyper-Connection
| Function | Lines | Description |
|----------|-------|-------------|
| `hc_split_sinkhorn_one` | 4037-4100 | Sinkhorn-normalized HC control projection |
| `hc_pre_from_state_one` | ~4100-4180 | HC pre-transform: reduce 4-stream to single input |
| `hc_post_one` | ~4180-4230 | HC post-transform: expand back to 4-stream state |

#### Attention
| Function | Lines | Description |
|----------|-------|-------------|
| `layer_q_projection_normed_one` | 4447-4464 | Low-rank Q projection with head RMSNorm |
| `layer_kv_projection_normed_one` | 4484-4520 | Single KV head projection + norm |
| `rope_tail_layer_inplace` | ~4540-4640 | YaRN RoPE with layer-specific frequency base |
| `layer_attention_one` | ~4720-4850 | Sink-aware attention over raw + compressed KV |
| `layer_attention_output_one` | ~4750-4850 | Grouped LoRA output projection |

#### MoE FFN
| Function | Lines | Description |
|----------|-------|-------------|
| `layer_shared_ffn_one` | 4880-4937 | Shared expert SwiGLU MLP |
| `layer_routed_moe_one` | ~5050-5200 | Routed expert selection + IQ2_XXS gate/up + Q2_K down |
| `layer_ffn_shared_batch` | 5713-5858 | Batched FFN for prefill (shared + routed) |

#### CPU Decode/Prefill
| Function | Lines | Description |
|----------|-------|-------------|
| `cpu_decode_scratch_init` | 5901-5960 | Allocate reusable decode scratch arena |
| `cpu_decode_one` | ~7200-7600 | Full single-token CPU decode through all 43 layers |
| `cpu_prefill_tokens` | ~7600-7730 | Batched CPU prefill |

#### Metal Graph
| Function | Lines | Description |
|----------|-------|-------------|
| `metal_graph_alloc_raw_cap` | 8199-8548 | Allocate all Metal graph tensors |
| `metal_graph_encode_token_raw_swa` | 10246-11000 | Full Metal decode (hot path) |
| `metal_graph_prefill_chunked_range` | ~11000-12000 | Batched Metal prefill |
| `metal_graph_encode_mtp_token` | ~12000-12500 | MTP draft token on Metal |

#### Tokenizer
| Function | Lines | Description |
|----------|-------|-------------|
| `ds4_tokenize_text` | 13963-14000 | GPT-2 BPE tokenization |
| `ds4_encode_chat_prompt` | 14026-14060 | Chat template encoding with special tokens |
| `ds4_chat_append_message` | 14039-14060 | Append user/assistant message to token stream |

#### Sampling
| Function | Lines | Description |
|----------|-------|-------------|
| `sample_full_vocab` | 14232-14320 | Temperature, top-p, min-p sampling over full vocab |
| `sample_top_k` | ~14320-14420 | Top-k sampling |

#### Engine & Session API
| Function | Lines | Description |
|----------|-------|-------------|
| `ds4_engine_open` | 15679-15755 | Open engine: mmap model, bind weights, init Metal |
| `ds4_engine_close` | 15759-15772 | Close engine, release all resources |
| `ds4_session_create` | 15773-15803 | Create session with Metal graph allocation |
| `ds4_session_sync` | 15855-15948 | Sync session to prompt (prefix reuse or cold prefill) |
| `ds4_session_eval` | 16060-16062 | Single-token decode |
| `ds4_session_eval_speculative_argmax` | 16071-16656 | MTP speculative decode state machine |
| `ds4_session_save_payload` / `ds4_session_load_payload` | 15127-15456 | Checkpoint save/restore |

### 5. Interesting Patterns and Architectural Decisions

**A. "Vertical" single-file architecture.** The file header explicitly states this is "deliberately vertical" -- it owns GGUF loading, the fixed tensor layout, CPU reference kernels, the Metal graph driver, and tokenizer wiring all in one translation unit. This eliminates ABI boundaries and allows the compiler to inline across what would normally be module boundaries.

**B. Fixed model shape, not configurable.** The model architecture is hardcoded as an enum at line 82-105 (43 layers, 4096 embed dim, 256 experts, etc.). Every validation step is designed to fail early if a GGUF does not match. This is a deliberate trade-off: no generality, but the entire inference path can use fixed-size arrays and skip all dynamic shape logic.

**C. mmap-based weight loading with zero-copy Metal buffers.** The GGUF file is mmaped once; tensor data stays in the kernel page cache. Metal wraps slices of the mapping as no-copy MTLBuffers. The `model_prefetch_cpu_mapping` function uses `POSIX_MADV_WILLNEED` to avoid late page faults during CPU decode.

**D. Dual backend: CPU reference + Metal GPU.** The CPU path serves as the correctness reference. The Metal path is the production backend. Diagnostic comparison functions (`metal_graph_trace_layer_stages`) can run both paths and compare outputs. Environment variables like `DS4_METAL_DISABLE_HC_FUSION` allow falling back from fused Metal kernels to unfused reference kernels.

**E. Hyper-Connection (HC) streams.** DeepSeek V4 Flash uses 4 parallel HC streams per token instead of a single residual stream. Before each sublayer (attention or FFN), a learned Sinkhorn-normalized projection reduces the 4-stream state to a single input. After the sublayer, post-gates and a combine matrix expand back. This is a novel architectural feature specific to this model.

**F. Attention compression with indexer.** Layers alternate between no compression (layers 0-1), ratio-4 compression with an indexer (even layers >= 2), and ratio-128 compression without an indexer (odd layers >= 3). The indexer uses a separate small attention head to select which compressed rows to attend to, enabling very long context windows.

**G. Sliding window attention (SWA).** Raw KV cache uses a fixed 128-token sliding window. Compressed KV rows extend the effective context far beyond the window.

**H. MTP (Multi-Token Prediction) speculative decoding.** The engine implements a full speculative decode state machine: the MTP block drafts tokens, the target model verifies them in a batch, and a frontier snapshot/restore mechanism allows rolling back on misprediction. The `spec_frontier_snapshot`/`spec_frontier_restore`/`spec_frontier_commit_prefix1` functions manage this carefully.

**I. Persistent thread pool with generation-based dispatch.** The `ds4_thread_pool` at line 596 uses a generation counter rather than per-task condition variables. Workers wait for a generation change, grab their row range, and signal completion. This avoids the overhead of creating/joining threads per operation.

**J. NEON intrinsics throughout.** ARM NEON is used extensively for F16 conversion, dot products, AXPY, RMSNorm, and quantized dot products. The code has scalar fallbacks for non-ARM platforms.

**K. Single-instance process lock.** `g_ds4_lock_fd` uses `flock()` to prevent running two ds4 processes simultaneously, since the model can map tens of GiB and a stale second run could cause VM panics.

**L. Environment-variable-driven diagnostics.** A large number of `getenv()` calls control debug behavior: `DS4_METAL_GRAPH_DUMP_PREFIX`, `DS4_METAL_DISABLE_*_FUSION`, `DS4_PREFILL_PROFILE_DETAIL`, `DS4_MTP_*`, etc. This allows production builds to carry full diagnostic capability without separate debug builds.

**M. Decode scratch arena.** The `ds4_cpu_decode_scratch` struct pre-allocates all temporary buffers needed for single-token generation, so the hot decode loop never calls `malloc`. This makes generation deterministic from the VM's perspective and makes accidental hot-loop allocations visible.

**N. Session checkpointing with prefix reuse.** `ds4_session_sync` implements smart prefix matching: if the new prompt extends an existing checkpoint, only the suffix is prefilled. This is critical for the server/REPL use case where conversations are resent in full.
        
          

        
            
toolName: todo_write
            
status: success
          
Todos updated: 2 items
          

        
            
toolName: todo_write
            
status: success
          
Todos updated: 2 items
          
# ds4.c 项目全面分析

## 一、项目概述

**ds4.c** 是一个专为 **DeepSeek V4 Flash** 大语言模型设计的原生推理引擎，由 antirez（Salvatore Sanfilippo，Redis 作者）开发。它不是通用 GGUF 运行器，而是一个高度特化的、面向 Apple Silicon 的 Metal GPU 推理引擎。

### 核心定位

| 特性 | 说明 |
|------|------|
| 目标模型 | DeepSeek V4 Flash（284B 参数 MoE 模型） |
| 运行平台 | macOS Apple Silicon（Metal GPU），CPU 仅作参考/调试 |
| 最低内存 | 128GB（2-bit 量化），256GB+（4-bit 量化） |
| 上下文窗口 | 最高 100 万 tokens |
| 开发方式 | GPT 5.5 辅助开发，人类主导设计/测试/调试 |

---

## 二、项目规模

| 文件 | 行数 | 角色 |
|------|------|------|
| [ds4.c](file:///Users/moyong/project/ai/ds4/ds4.c) | **16,677** | 核心引擎：模型加载、CPU 推理、Metal 图调度、会话管理、分词器、采样 |
| [ds4_server.c](file:///Users/moyong/project/ai/ds4/ds4_server.c) | **7,672** | HTTP 服务器：OpenAI/Anthropic API、SSE 流式、DSML 工具调用、磁盘 KV 缓存 |
| [ds4_metal.m](file:///Users/moyong/project/ai/ds4/ds4_metal.m) | **~14,400** | Objective-C Metal 运行时桥接 |
| [ds4_cli.c](file:///Users/moyong/project/ai/ds4/ds4_cli.c) | **1,289** | CLI 交互界面、REPL |
| [linenoise.c](file:///Users/moyong/project/ai/ds4/linenoise.c) | **2,380** | 行编辑库（antirez 自研，增强 UTF-8/图素簇支持） |
| metal/*.metal（19 个文件） | **~7,000+** | Metal 计算着色器 |
| [ds4.h](file:///Users/moyong/project/ai/ds4/ds4.h) | **160** | 公共 API 头文件 |
| [ds4_metal.h](file:///Users/moyong/project/ai/ds4/ds4_metal.h) | **~789** | Metal API 头文件 |
| [tests/ds4_test.c](file:///Users/moyong/project/ai/ds4/tests/ds4_test.c) | **666** | 测试运行器 |
| **总计** | **~51,000+** | |

---

## 三、架构设计

### 3.1 整体架构图

```
┌─────────────────────────────────────────────────────────┐
│                    客户端层                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐   │
│  │ ds4 CLI  │  │ ds4-     │  │ Agent 客户端          │   │
│  │ (REPL)   │  │ server   │  │ (opencode/Pi/Claude) │   │
│  └────┬─────┘  └────┬─────┘  └──────────┬───────────┘   │
│       │              │                    │               │
│       │     ┌────────┴────────┐   HTTP   │               │
│       │     │ OpenAI API      │◄─────────┘               │
│       │     │ Anthropic API   │                           │
│       │     │ DSML 工具调用    │                           │
│       │     │ SSE 流式输出     │                           │
│       │     │ 磁盘 KV 缓存     │                           │
│       │     └────────┬────────┘                           │
├───────┼──────────────┼────────────────────────────────────┤
│       │     公共 API 层 (ds4.h)                           │
│       ▼              ▼                                    │
│  ┌──────────────────────────────────────────────────┐     │
│  │              ds4_engine / ds4_session             │     │
│  │  ┌─────────────┐  ┌──────────────┐               │     │
│  │  │ GGUF 加载    │  │ 分词器 (BPE) │               │     │
│  │  │ mmap 映射    │  │ 聊天模板渲染  │               │     │
│  │  └─────────────┘  └──────────────┘               │     │
│  │  ┌─────────────┐  ┌──────────────┐               │     │
│  │  │ 会话同步     │  │ 采样/推测解码 │               │     │
│  │  │ 前缀复用     │  │ MTP 投机执行  │               │     │
│  │  └─────────────┘  └──────────────┘               │     │
│  └──────────────────┬───────────────────────────────┘     │
├─────────────────────┼─────────────────────────────────────┤
│              推理后端层                                    │
│       ┌─────────────┴──────────────┐                     │
│       ▼                            ▼                     │
│  ┌─────────────┐           ┌──────────────┐              │
│  │ CPU 参考    │           │ Metal GPU    │              │
│  │ (调试用)    │           │ (生产路径)    │              │
│  │ NEON 优化   │           │ simdgroup    │              │
│  └─────────────┘           │ 融合内核      │              │
│                            └──────┬───────┘              │
├───────────────────────────────────┼───────────────────────┤
│                          Metal 内核层                      │
│  ┌────────┬────────┬────────┬────────┬──────────┐        │
│  │dense   │flash_  │moe     │dsv4_hc │dsv4_misc │        │
│  │matmul  │attn    │experts │hyper-  │indexer/  │        │
│  │        │        │        │connect │router    │        │
│  └────────┴────────┴────────┴────────┴──────────┘        │
│  ┌────────┬────────┬────────┬────────┬──────────┐        │
│  │norm    │rope    │kv      │softmax │unary/bin │        │
│  │rmsnorm │YaRN    │FP8量化 │        │元素运算   │        │
│  └────────┴────────┴────────┴────────┴──────────┘        │
└───────────────────────────────────────────────────────────┘
```

### 3.2 核心设计哲学

1. **垂直单文件架构** — [ds4.c](file:///Users/moyong/project/ai/ds4/ds4.c) 将 GGUF 加载、CPU 内核、Metal 图驱动、分词器、采样全部放在一个翻译单元中，消除 ABI 边界，允许跨模块内联优化。

2. **固定模型形状** — 模型架构参数硬编码（43 层、4096 嵌入维度、256 专家等），不做动态形状推导，所有验证步骤在加载时即失败。

3. **零拷贝 mmap 权重加载** — GGUF 文件通过 mmap 映射，Metal 通过 `newBufferWithBytesNoCopy` 直接包装映射切片，避免额外拷贝。

4. **Metal-only 生产路径** — CPU 路径仅作正确性参考，服务器仅使用 Metal 后端。

5. **磁盘 KV 缓存作为一等公民** — 核心创新：KV 缓存不仅存在内存中，更持久化到 SSD，使长上下文会话可以在重启后恢复。

---

## 四、DeepSeek V4 Flash 模型特有实现

### 4.1 Hyper-Connection (HC=4)

DeepSeek V4 Flash 使用 **4 条并行残差流**（而非传统的单残差流）：

```
输入 → [HC Split + Sinkhorn 归一化] → 4流 → 加权求和 → 子层输入
子层输出 → [HC Expand] → 4流 → 下一层
```

Metal 实现中大量使用**融合内核**减少 dispatch 开销：
- `hc_split + weighted_sum + RMSNorm` 三合一融合
- `shared_down + hc_expand` 融合
- `attention_output + hc_expand` 融合

### 4.2 压缩注意力 + 索引器

| 层类型 | 层范围 | 压缩比 | 索引器 |
|--------|--------|--------|--------|
| 无压缩 | 0-1 | 1:1 | 无 |
| ratio-4 + 索引器 | 偶数层 ≥ 2 | 4:1 | 64 头 128 维 |
| ratio-128 无索引器 | 奇数层 ≥ 3 | 128:1 | 无 |

原始 KV 缓存使用 128 token 滑动窗口，压缩 KV 行将有效上下文扩展到百万 token。

### 4.3 MoE（混合专家）

- 256 个路由专家，每 token 选择 **6 个**
- 共享专家始终激活
- 量化策略：路由专家 IQ2_XXS/Q2_K（2-bit）或 Q4_K（4-bit），其余组件 Q8_0/F16
- Metal 内核实现融合 gate/up + SwiGLU 激活

### 4.4 FP8 KV 缓存

非 RoPE 部分的 KV 使用 E4M3FN FP8 量化，大幅减少内存占用。

### 4.5 部分 RoPE + YaRN 扩展

只有 KV 向量的尾部维度应用旋转位置编码，前缀部分直接复制，使用 YaRN 缩放支持超长上下文。

---

## 五、服务器架构

### 5.1 单 Worker 线程模型

```
客户端线程1 ──┐
客户端线程2 ──┤──→ 任务队列 ──→ 单 Worker 线程（持有 ds4_session）
客户端线程3 ──┘        ↑              │
                      │              ↓
               互斥锁+条件变量    Metal 推理
                                  │
                          SSE 流式响应 ──→ 客户端 socket
```

- 客户端线程解析请求、入队，Worker 串行执行推理
- 任务结构体**栈分配**在客户端线程上，避免堆分配
- 客户端 socket 在入队后设为非阻塞，慢客户端直接失败

### 5.2 双 API 兼容

| API | 端点 | 特点 |
|-----|------|------|
| OpenAI | `/v1/chat/completions`, `/v1/completions` | 标准 chat/completion 接口 |
| Anthropic | `/v1/messages` | Claude Code 兼容 |

### 5.3 DSML 工具调用

模型内部使用自定义 XML 标记语言（DSML，使用全角管道符 `｜DSML｜` 分隔），服务器进行双向翻译：
- **输入**：JSON 工具定义 → DSML 渲染到 prompt
- **输出**：模型 DSML 输出 → JSON 工具调用响应

### 5.4 三级 KV 缓存查找

```
请求到达 → 内存检查点匹配？ → 命中：仅处理后缀
              ↓ 未命中
         磁盘 SHA1 查找？ → 命中：加载检查点 + 处理后缀
              ↓ 未命中
         冷启动预填充（全量计算）
```

缓存保存触发点：`cold`（长 prompt 前缀）、`continued`（间隔保存）、`evict`（会话替换前）、`shutdown`（关闭时）。

---

## 六、Metal 内核层

### 6.1 内核清单

| 文件 | 行数 | 功能 |
|------|------|------|
| [dense.metal](file:///Users/moyong/project/ai/ds4/metal/dense.metal) | ~1,121 | 密集矩阵乘法（Q8_0/F16/F32，decode matvec + prefill matmul） |
| [moe.metal](file:///Users/moyong/project/ai/ds4/metal/moe.metal) | ~1,737 | MoE 专家内核（IQ2_XXS/Q2_K/Q4_K 量化，融合 SwiGLU） |
| [flash_attn.metal](file:///Users/moyong/project/ai/ds4/metal/flash_attn.metal) | ~1,426 | FlashAttention（prefill 批量 + decode 单查询） |
| [dsv4_misc.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_misc.metal) | ~1,043 | 索引器评分、路由选择、混合注意力 |
| [dsv4_hc.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_hc.metal) | ~861 | Hyper-Connection 内核（Sinkhorn、融合 split+norm+expand） |
| [unary.metal](file:///Users/moyong/project/ai/ds4/metal/unary.metal) | ~312 | 一元运算（30+ 种：sigmoid、SiLU、GELU 等） |
| [argsort.metal](file:///Users/moyong/project/ai/ds4/metal/argsort.metal) | ~266 | 双调排序（top-k 选择） |
| [softmax.metal](file:///Users/moyong/project/ai/ds4/metal/softmax.metal) | ~241 | 行 softmax |
| [dsv4_kv.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_kv.metal) | ~227 | KV 缓存管理（FP8 量化、压缩器状态） |
| [bin.metal](file:///Users/moyong/project/ai/ds4/metal/bin.metal) | ~192 | 二元运算（add/mul/div + 广播） |
| [dsv4_rope.metal](file:///Users/moyong/project/ai/ds4/metal/dsv4_rope.metal) | ~155 | 部分 RoPE + YaRN |
| [norm.metal](file:///Users/moyong/project/ai/ds4/metal/norm.metal) | ~153 | RMSNorm（含融合 Q/KV 双归一化） |
| [其余 6 个文件](file:///Users/moyong/project/ai/ds4/metal/) | ~316 | concat、cpy、get_rows、glu、repeat、set_rows、sum_rows |

### 6.2 关键优化

- **simdgroup 矩阵乘法**：prefill 路径使用 Apple Silicon 的 simdgroup 硬件加速
- **decode 融合内核**：将 matvec + HC expand、shared_down + HC expand 等多步操作合并为单次 dispatch
- **split-K reduction**：decode FlashAttention 使用 split-K 并行 + 归约，优化长上下文性能
- **FP8 KV 量化**：E4M3FN 格式减少 KV 缓存内存占用

---

## 七、推理性能

| 机器 | 量化 | Prompt | Prefill | Generation |
|------|------|--------|---------|------------|
| MacBook Pro M3 Max 128GB | q2 | 短 | 58.52 t/s | 26.68 t/s |
| MacBook Pro M3 Max 128GB | q2 | 11709 tokens | 250.11 t/s | 21.47 t/s |
| Mac Studio M3 Ultra 512GB | q2 | 短 | 84.43 t/s | 36.86 t/s |
| Mac Studio M3 Ultra 512GB | q2 | 11709 tokens | 468.03 t/s | 27.39 t/s |
| Mac Studio M3 Ultra 512GB | q4 | 短 | 78.95 t/s | 35.50 t/s |
| Mac Studio M3 Ultra 512GB | q4 | 12018 tokens | 448.82 t/s | 26.62 t/s |

---

## 八、测试体系

| 测试类型 | 命令 | 说明 |
|----------|------|------|
| 官方 logprob 向量 | `./ds4_test --logprob-vectors` | 与官方 API 输出的 top-k logprob 对比（容差 4.0） |
| 长上下文回归 | `./ds4_test --long-context` | 30k+ token prompt 生成验证 |
| 工具调用质量 | `./ds4_test --tool-call-quality` | 验证模型输出有效 DSML 工具调用 |
| Metal 内核回归 | `./ds4_test --metal-kernels` | F16 matmul 数值精度（最大误差 < 0.02） |
| 服务器单元测试 | `./ds4_test --server` | JSON 解析、DSML 渲染、流式 FSM、缓存淘汰 |

---

## 九、独特亮点

1. **磁盘 KV 缓存** — 将 KV 缓存视为"磁盘一等公民"而非纯内存数据，利用现代 MacBook 的快速 SSD，使长上下文会话可跨重启恢复。

2. **2-bit 量化可用** — 非对称量化策略：仅路由专家使用 IQ2_XXS/Q2_K，其余组件保持 Q8_0/F16，在 128GB 机器上实现可用质量。

3. **思考模式自适应** — DeepSeek V4 Flash 的思考长度与问题复杂度成正比（约 1/5 于其他模型），使思考模式在本地推理中实际可用。

4. **零外部依赖** — 整个项目不依赖任何第三方库，JSON 解析器、SHA1 实现、HTTP 服务器全部手写。

5. **单实例锁** — 使用 `flock()` 防止多进程同时运行，避免 macOS 内核 VM 崩溃。

6. **环境变量诊断** — 大量 `getenv()` 控制调试行为（如 `DS4_METAL_DISABLE_HC_FUSION`），生产构建即可进行完整诊断。

7. **推测解码（MTP）** — 实现完整的 Multi-Token Prediction 投机解码状态机，含前沿快照/回滚机制，目前为实验性功能。