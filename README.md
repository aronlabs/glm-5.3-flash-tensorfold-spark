# GLM-5.3-Flash (EXL3 2.33bpw + DFlash2) on a Single NVIDIA DGX Spark — Benchmarks & Settings

> **Attribution:** The single-Spark serving recipe, its 58 engine patches, the `EXL3-2.33bpw` checkpoint, and the `local-coding-eval` Suite 12 benchmark harness used here are all authored by **[Mia's AI Lab](https://github.com/MiaAI-Lab)** ([@MiaAI_lab](https://x.com/MiaAI_lab) · [Hugging Face](https://huggingface.co/Mia-AiLab)):
> - **Recipe:** [MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark) (run stock and unmodified at commit [`6b32fca`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark/commit/6b32fca))
> - **Checkpoint:** [Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw) (revision `e6fd4917c3bf`)
> - **Coding Eval Suite:** [MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval) (commit [`80e940c7`](https://github.com/MiaAI-Lab/local-coding-eval/commit/80e940c7824e16d1f8b748e868a9273cc8078d13))
>
> Upstream engine and model authors: **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** ([@ashhart](https://github.com/ashhart), commit `81de26f6`), **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** by **Z.ai**, **[GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)** by **Inco AI**, **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by **turboderp**, and **NVIDIA CUDA**. See [Credits](#credits) for full attributions and licenses.

This repository adds no patches to Mia's AI Lab's recipe. It documents my **2026-12-08 / 2026-12-09** single-Spark deployment, throughput/prefill/cache benchmarks, reasoning-effort probe, **Mia's `local-coding-eval` Suite 12** head-to-head results against `Cyber-Frost-35B-FP8`, and the exact client settings I am currently running in `omp`, `dsh`, and `opencode`.

---

## Hardware & Server Configuration (Stock Recipe)

| Setting | Value |
|---|---|
| **Hardware** | 1× NVIDIA DGX Spark (`GB10`, `sm_121`, `aarch64`, `121.7 GiB` unified RAM, CUDA 13.0, Driver `580.178.04`) |
| **Recipe** | [MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark) @ `6b32fca` (stock defaults, no `.env` or `scripts/local.sh`) |
| **Engine Image** | `tensorfold-glm53-spark:9eeccbe5d48b` (TensorFold `81de26f6` + 58 engine patches, Zig `0.17.0`, `sm_121`, `WITH_VIDEO=1`) |
| **Checkpoint** | `CYBER=0` — `Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw` (`e6fd4917c3bf`, `quant path: mcg (dense: mm8)`) |
| **Drafter** | `incoai/GLM-5.3-Flash-DFlash2` (`bf582e4eacc1`, 4-bit, `0.60 GiB`, CC BY-NC-ND 4.0) |
| **Memory Footprint** | `97.09 GiB` model + `7.39 GiB` KV pool + `1.0 GiB` prompt cache (`CACHE_FIRST=1`, `HOST_CACHE_GIB=0`, `6.5 GiB` reserve) |
| **KV Cache & Context** | `2,226` FP8 pages × 512 rows = `1,139,712` shared tokens across `PARALLEL=4`, max single-request context **`786,432` (`768K`)** |
| **Max Output / Modalities** | `32,768` max output tokens · `text`, `image`, `video` (`VISION=1`, `VISION_MAX_IMAGES=50`) |
| **Cold Load & Stability** | `100.2 s` cold load (first-start digest included); `7.4 GiB` RAM free under load (`0` memguard trips over 2+ hours of continuous benchmarking); GPU `59–64 °C` at `2184 MHz` |

### Quick Start (Server)

```sh
git clone https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark.git
cd GLM-5.3-Flash-Single-DGX-Spark
./start.sh
```

---

## Throughput, Prefill & Prompt Cache Benchmarks (2026-12-08)

Measured from a separate Linux client on gigabit LAN against `http://<SPARK_IP>:8888/v1` using [`scripts/bench_glm53.py`](scripts/bench_glm53.py). Raw JSON: [`results/throughput_prefill_2026-12-08.json`](results/throughput_prefill_2026-12-08.json).

### Decode Concurrency Sweep — Prose (`temp=0.7`, `top_k=20`, `max_tokens=512`)

| Mode | Concurrency | Aggregate tok/s (wall) | Per-stream tok/s | Mean TTFT |
|---|---:|---:|---:|---:|
| **Thinking ON** | **×1** | **32.7** | 32.6 | 387 ms |
| **Thinking ON** | **×2** | **45.7** | 23.6 | 530 ms |
| **Thinking ON** | **×3** | **55.9** | 19.6 | 673 ms |
| **Thinking ON** | **×4** | **63.9** | 17.0 | 860 ms |
| **Thinking OFF** | **×1** | **30.7** | 30.6 | 328 ms |
| **Thinking OFF** | **×2** | **43.2** | 22.6 | 486 ms |
| **Thinking OFF** | **×3** | **51.1** | 18.4 | 649 ms |
| **Thinking OFF** | **×4** | **60.3** | 15.6 | 816 ms |

- **Single-stream Rust code (`1,024 tok`, `temp=0.7`, `top_k=20`):** `31.0 tok/s` (`307 ms` TTFT) with thinking ON; **`38.6 tok/s`** (`239 ms` TTFT) with thinking OFF.
- **DFlash2 acceptance (from `/metrics` after the sweep):** `5,534 / 8,425` (**65.7%** accepted).

### Prefill Sweep (`temp=0`, thinking OFF, unique nonce per run)

| Target Context | Actual Prompt Tokens | Prefill tok/s | TTFT |
|---|---:|---:|---:|
| **4K** | 3,959 | **1,234.0** | 3.21 s |
| **8K** | 7,940 | **1,277.1** | 6.22 s |
| **16K** | 15,850 | **1,306.3** | 12.13 s |
| **32K** | 31,847 | **1,313.1** | 24.25 s |
| **64K** | 63,318 | **1,317.0** | 48.08 s |

### Prompt Cache Prefix Reuse (~16K)

- Cold ~16K prompt: `TTFT = 12.16 s` (`cached = 0`)
- Warm follow-up sharing the prefix: `TTFT = 1.41 s` (`cached = 14,336` tokens restored) — **8.6× speedup**.

---

## Coding Evaluation: Mia's `local-coding-eval` Suite 12

Evaluated with **[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** (`80e940c7`, isolated `bench-runner:latest` Docker grading sandbox) at `--reasoning-effort high`, matching my prior `Cyber-Frost-35B-FP8` run on the same DGX Spark. Raw JSONL:
- [`results/suite12/glm_53_flash_exl3_high.jsonl`](results/suite12/glm_53_flash_exl3_high.jsonl)
- [`results/suite12/cyber_frost_35b_fp8_high.jsonl`](results/suite12/cyber_frost_35b_fp8_high.jsonl)

### Core 6 Matched Tasks (vs. Mia's Published Baselines + Local `Cyber-Frost-35B-FP8`)

| Arm | Full Pass | Hidden Tests | Total Time | Comp. Tokens |
|---|---:|---:|---:|---:|
| `arm_f_sonnet55_high` *(cloud reference)* | 5/6 | 37/38 (97.4%) | 4.4m | — |
| `arm_d_magic_medium` *(Inkling + v6h + consensus proxy)* | 5/6 | 37/38 (97.4%) | 89.5m | 369,766 |
| **`glm_53_flash_exl3_high`** *(stock, no proxy)* | **2/6** | **34/38 (89.5%)** | **53.4m** | **101,147** |
| `cyber_frost_35b_fp8_high` *(stock, no proxy)* | 3/6 | 30/38 (78.9%)\* | 22.1m | 90,794 |
| `arm_e_stock_medium` *(Inkling stock)* | 2/6 | 29/38 (76.3%) | 34.1m | 119,948 |
| `arm_b_v6h_magic` *(Inkling + proxy `xhigh`)* | 2/6 | 22/38 (57.9%) | 195.4m | 777,599 |
| `arm_a_baseline` *(Inkling stock `xhigh`)* | 0/6 | 10/38 (26.3%)\* | 51.5m | 132,002 |

*\*`compare.py` displays `30/34` for `cyber_frost_35b_fp8_high` and `10/34` for `arm_a_baseline` because `ss_be_cron_parser` hit the 32K token cap with empty output and pytest reported 2 collection errors instead of 6 tests; both are normalized here to the true 38-test Core 6 denominator.*

### Full 12-Task Head-to-Head: `GLM-5.3-Flash` vs `Cyber-Frost-35B-FP8` (`--reasoning-effort high`)

| Task | Kind | `GLM-5.3-Flash` (`high`) | `Cyber-Frost-35B-FP8` (`high`) | Notes |
|---|---|---|---|---|
| `be_ledger_api` | BE Agentic | **PASS 10/10** (`521s`, 18t) | **PASS 10/10** (`175s`, 15t) | Both clean |
| `be_dag_scheduler` | BE Agentic | FAIL 5/6 (`1,110s`, 25t) | **PASS 6/6** (`132s`, 11t) | Cyber-Frost win |
| `be_rbac_query` | BE Agentic | **PASS 6/6** (`229s`, 9t) | **PASS 6/6** (`108s`, 10t) | Both clean |
| `fe_datagrid` | FE Agentic | FAIL 5/6 (`192s`, 16t) | FAIL 5/6 (`407s`, 25t) | Tie (`GLM` 2.1× faster) |
| `fe_optimistic_store` | FE Agentic | FAIL 3/4 (`248s`, 18t)\* | FAIL 3/4 (`121s`, 25t)\* | Same 1 ambiguous spec test as Sonnet 5.5 |
| `fe_command_palette` | FE Agentic | **PASS 4/4** (`475s`, 24t) | FAIL 0/4 (`390s`, 25t) | **Big GLM win** |
| `ss_be_cron_parser` | BE Single-Shot | FAIL **5/6** (`904s`, stop) | FAIL 0/6 (`384s`, length) | GLM near-pass vs CF length cap |
| `ss_be_lsm_kv` | BE Single-Shot | FAIL 3/4 (`272s`, stop) | **PASS 4/4** (`195s`, stop) | Cyber-Frost win |
| `ss_be_rate_limiter` | BE Single-Shot | FAIL 3/4 (`110s`, stop) | **PASS 4/4** (`78s`, stop) | Cyber-Frost win |
| `ss_fe_vdom_diff` | FE Single-Shot | **PASS 2/2** (`693s`, stop) | **PASS 2/2** (`101s`, stop) | Both clean |
| `ss_fe_reactive_signals` | FE Single-Shot | FAIL 0/3 (`1,154s`, length) | FAIL 0/3 (`432s`, length) | Both hit `32,768` token cap |
| `ss_fe_css_selector` | FE Single-Shot | **PASS 2/2** (`664s`, stop) | FAIL 1/2 (`334s`, stop) | **GLM win** |
| **Agentic Subtotal (6)** | 3 BE + 3 FE | **3/6 full · 33/36 (91.7%)** | **3/6 full · 30/36 (83.3%)** | GLM +3 hidden tests |
| **Single-Shot Subtotal (6)** | 3 BE + 3 FE | **2/6 full · 15/21 (71.4%)** | **3/6 full · 11/21 (52.4%)** | GLM +4 hidden tests |
| **ALL 12 TOTAL** | **Suite 12** | **5/12 · 48/57 (84.2%) · 109.6m · 212.3K tok** | **6/12 · 41/57 (71.9%) · 47.6m · 206.1K tok** | **GLM +12.3 pp tests**, CF 2.3× faster |

- **Tool calling & prompt caching:** `0` API/tool-call errors across all 12 tasks (`110` agentic turns); **82.0%** prompt-cache hit rate across the 6 agentic repos (`913,408 / 1,114,076` prompt tokens cached; median TTFT `1.25–1.64 s`).
- **Takeaway:** `GLM-5.3-Flash` is now my **live default on DGX Spark** for daily coding (`omp`, `dsh`, `opencode`), with `Cyber-Frost-35B-FP8` kept staged on disk (~90 s swap) whenever I need 6-stream parallel agent swarms.

---

## Reasoning Effort Probe: Why **`high`** Is My Always-On Default

Live probe on `GLM-5.3-Flash` (`temp=0`, `max_tokens=2048`, concise Python palindrome function + edge-case check). TensorFold exposes **3 real effort levels** (`low`, `high`, `max`) plus `off` (`none`):

| Request Setting | Server Behavior | Wall Time | Completion Tokens | Reasoning Chars | Answer Chars | Finish |
|---|---|---:|---:|---:|---:|---|
| `enable_thinking: false` | Thinking disabled | 16.0 s | 767 | 0 | 2,642 | `stop` |
| `reasoning_effort: "none"` | Identical to `enable_thinking: false` | 16.0 s | 767 | 0 | 2,642 | `stop` |
| `reasoning_effort: "low"` | Minimal thinking | 7.8 s | 414 | 0 | 1,379 | `stop` |
| `reasoning_effort: "medium"` | **Aliases to `high`** (byte-identical) | 11.9 s | 586 | 114 | 1,904 | `stop` |
| **`reasoning_effort: "high"`** | **Balanced thinking (recommended default)** | **11.9 s** | **586** | **114** | **1,904** | **`stop`** |
| `reasoning_effort: "max"` | Heavy overthinking | 43.2 s | 2,048 | 6,102 | 0 | `length` |
| `reasoning_effort: "xhigh"` | **Aliases to `max`** (byte-identical) | 43.2 s | 2,048 | 6,102 | 0 | `length` |

- **Use `high` as the always-on default** for coding and agentic sessions: stays tight on simple prompts (`114` reasoning chars) while expanding cleanly on multi-file tasks (`91.7%` agentic Suite 12 score).
- **Use `low`** for mechanical edit appliers / fast workers (`patch-applier`, `fast_worker`) and **`off` / `none`** for commits and tiny helper tasks.
- **Avoid `max` / `xhigh` as a default:** even simple prompts can burn the entire output budget inside `<think>`. Reserve `max` for explicit deep-review roles (`judge_deep`, `slow`).

---

## Current Client Settings (`omp`, `dsh`, `opencode`)

Sanitized versions of my live harness configs are included under [`configs/`](configs/):

| Harness | Config File | Key Settings |
|---|---|---|
| **`omp`** | [`configs/omp-models.yml`](configs/omp-models.yml), [`configs/omp-config.yml`](configs/omp-config.yml) | Default `dgx-spark/GLM-5.3-Flash:high` (`786,432` ctx, `32,768` max output); `plan`/`worker`/`advisor`/`vision` = `:high`, `fast_worker` = `:low`, `smol`/`tiny`/`commit`/`judge` = `:off`, `judge_deep`/`slow` = `:xhigh` (-> `max`); `task.maxConcurrency: 4` (matches `PARALLEL=4`); OpenRouter `deepseek/deepseek-v4.1-flash-1017` fallback. |
| **`dsh`** | [`configs/dsh-cordis.patch.yml`](configs/dsh-cordis.patch.yml) | Default `dgx-spark/GLM-5.3-Flash` (`reasoningEffort: high`) in both `web` and `headless` profiles; `maxActiveSubagents: 4`; `compaction-basic` `thresholdRatio: 0.60` (~`472K` of `786K`). |
| **`opencode`** | [`configs/opencode.json`](configs/opencode.json), [`configs/opencode-patch-applier.md`](configs/opencode-patch-applier.md) | Default `dgx-spark/GLM-5.3-Flash` (`reasoningEffort: "high"`, variants `low`/`high`/`max`/`off` where `off` maps to `"none"`, `supportsPromptCacheKey: true`); `patch-applier` subagent pinned to `dgx-spark/GLM-5.3-Flash` (`variant: low`). |

---

## Credits

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)** ([@MiaAI_lab](https://x.com/MiaAI_lab) · [Hugging Face](https://huggingface.co/Mia-AiLab)): authored the single-Spark serving recipe [MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark) (`6b32fca`) and its GB10 `sm_121` engine patches (`0001`–`0058`), quantized and published [Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw), and authored the [MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval) Suite 12 benchmark harness.
- **Ash Hart** ([@ashhart](https://github.com/ashhart)) and contributors: authored **[TensorFold](https://github.com/ashhart/TensorFold)** (commit `81de26f6`), the native Zig/CUDA inference engine, EXL3 kernels, speculative verification, and OpenAI-compatible API.
- **Upstream recipe contributors** credited in Mia's AI Lab's recipe: **[@SvangenStudios](https://github.com/SvangenStudios)** (patch `0007`) and **[@tfolkman](https://github.com/tfolkman)** (log-follower descriptor handling).
- **[Z.ai](https://huggingface.co/zai-org/GLM-5.3-Flash)**: authored the base **GLM-5.3-Flash** model architecture and weights (MIT).
- **[Inco AI](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)**: authored the **GLM-5.3-Flash-DFlash2** speculative drafter weights (CC BY-NC-ND 4.0, non-commercial research & evaluation).
- **turboderp**: authored **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (EXL3 quantization format, MIT).
- **Build & runtime toolchain:** **[NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit)** and its container images, **[Zig](https://ziglang.org)**, **[xgrammar](https://github.com/mlc-ai/xgrammar)**, **libjpeg-turbo**, and **libwebp**.

## License

The documentation, sanitized configs, and [`scripts/bench_glm53.py`](scripts/bench_glm53.py) in this repository are released under the [MIT License](LICENSE). Mia's AI Lab's recipe ([Apache 2.0](https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark/blob/main/LICENSE)), TensorFold, GLM-5.3-Flash (MIT), and GLM-5.3-Flash-DFlash2 (CC BY-NC-ND 4.0) remain under their own respective licenses.
