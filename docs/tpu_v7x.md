# TPU v7x (Ironwood) Optimization Guide & Benchmarks / TPU v7x 硬件架构与优化指南

> Looking for multi-host **`v7x-16` (`2×2×2`, 2 hosts × 8 TensorCores)** sharding strategies, GKE deployment best practices, and 16-core benchmarks? See [**`docs/tpu_v7x_16.md`**](./tpu_v7x_16.md). / 查看双机 **`v7x-16`（`2×2×2`，16 逻辑核）** 分片策略、GKE 多机最佳实践与实测台账，请见 [**`docs/tpu_v7x_16.md`**](./tpu_v7x_16.md)。

## 1. Hardware Architecture & Device Accounting / 硬件架构与 Device 计数口径

Understanding the physical vs. logical topology of **TPU v7x (Ironwood)** is essential for interpreting multi-device benchmarks, memory capacity, and kernel tiling:
理解 **TPU v7x (Ironwood)** 的物理拓扑与逻辑 Device 映射关系，是分析多设备性能、HBM 容量与算子分块的基础：

| Metric / 指标 | TPU v7x Specification / TPU v7x 规格 | Notes for `diffusers-tpu` / 代码与配置要点 |
| :--- | :--- | :--- |
| **Chip vs. TensorCore (Device)** | **1 physical chip = 2 TensorCores = 2 logical devices (ranks)**<br>1 个物理 Chip 含 2 个独立 TensorCore，软件栈（JAX / `torch_tpu`）将每个 TensorCore 视为 1 个独立 Device（或 1 个进程 Rank） | **`v7x-8` = 4 physical chips = 8 TensorCores (8 devices / 8 ranks)**<br>`TORCH_TPU_TOPOLOGY="2,2,1,2"`（`2×2×1` 物理 chip 网格 × 每 chip `2` 个 core） |
| **HBM Capacity & Bandwidth** | **192 GiB HBM3e per physical chip** (**~95 GiB usable per TensorCore device**)<br>每物理 Chip 192 GiB HBM3e（每个逻辑 Device / TensorCore 可用约 **95 GiB**） | 无需 `--offload`：单个逻辑 Device（95 GiB）即可完整常驻 35B DiT 权重；在 `v7x-8` 上可同时常驻完整 DiT + 8-way TP 分片 Qwen3-VL Text Encoder（`7.3 GiB/device`）+ VAE Decoder |
| **MXU Systolic Array** | **`256 × 256` per TensorCore** (`bf16` / `fp8` E4M3 / `int8`)<br>每个 TensorCore 配备 **`256 × 256`** 脉动阵列（与 TPU v6e Trillium 相同，区别于 v4/v5e/v5p 的 `128 × 128`） | 矩阵乘（MatMul / Pallas FlashAttention / SwiGLU FFN）的序列分块（`block_q=2048`, `block_kv=4096`, 2-Slab 切分点 `S0=49152=192×256`）均需对齐 **`256`** 的整数倍，避免尾块填充浪费 MXU 周期 |
| **VPU 2D Register Tile Layout** | **`(8, 128)` (`8 sublanes × 128 lanes`)**<br>向量处理单元（VPU）与 HBM 2D 切片的基础寄存器布局为 `8 × 128` | 逐元素归一化（RMSNorm）与 RoPE 若作用在 `(B, S, H=7, D=128)` 上，次末维 `H=7 < 8` 会触发跨 sublane 广播拷贝；提前转置为 `(B, H, S, D)` 可使最内两维 `(S, 128)` 对齐 `(8, 128)` VPU 寄存器布局 |
| **Scoped VMEM Capacity** | **64 MiB per TensorCore** (`--xla_tpu_scoped_vmem_limit_kib=65536`) | 允许更大的 Pallas FlashAttention 分块（`BQ=2048, BKV=4096`）与多层算子融合驻留片上 VMEM |
| **SparseCore (SC)** | Dedicated SparseCores per chip for embedding / gather / scatter & optional collective offload | 支持异步 DMA 与特定集合通信卸载，但对规则稠密 All-Gather/All-Reduce 需结合 `LIBTPU_INIT_ARGS` 实测取舍 |

---

## 2. `torch_tpu` Optimization Ledger on `v7x-8` / `v7x-8` 上的 `torch_tpu` 阶梯优化台账

Workload / 测试负载：**Pika-H3-Flex 6-step text-to-video with audio (`t2va`, `768×1344`, `345` frames, `14.4 s` clip)** on **TPU `v7x-8` (4 chips / 8 TensorCore devices)**, warm steady-state request (`run 1` of `--runs 2`).
测试任务：在 **TPU `v7x-8`（4 物理 Chip / 8 TensorCore Devices）** 上运行 Pika-H3-Flex 6 步带音轨文生视频（`t2va`, `768×1344`, `345` 帧），统计 `--runs 2` 的第二次热请求（`run 1`）端到端墙钟时间与阶段拆解。

| Stage / 阶段 | Optimization Summary / 核心优化机制 | **`run 1` Total** | `text_encoder` | **`denoise/other`** | **`vae_decode` (slowest)** | Decode & Host Sub-timings (`rank 0`) | Pixel Verification (`vs ref`) | Commit / Env Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| **Step 01 Baseline** | 8-device TP Text Encoder + Resident VAE + `aot_group=10` | **`48.1 s`**<br>*(slowest `49.2s`)* | `1.8 ~ 3.2 s` | `34.4 ~ 34.7 s` | `8.9 ~ 11.6 s` | • TPU decode `3.9s` + `/dev/shm` `2.0s`<br>• 8-rank CPU blend & round-trip to TPU `3.0~5.7s` | Reference (`ref`) | `567ac8d` |
| **Step 02 Trial**<br>*(Rejected)* | Per-linear sequence chunking (`DT_TP_CHUNKS=2/4/8` in `tp_h3.py`) | `c=2`: `44.2 s`<br>`c=4`: `46.9 s`<br>`c=8`: `47.3 s` | `1.2 ~ 1.5 s` | `c=2`: `34.2 s`<br>`c=4`: **`36.5 s`**<br>`c=8`: **`36.5 s`** | `9.0 ~ 10.1 s` | • Single linear (`1.09~1.88ms`) too small to hide `9.0ms` AR<br>• Two `torch.cat` copies add **`+9.88 ms/block`**; `103989/4=25998` breaks `256×256` MXU alignment | `PSNR 19.5~22.1 dB` | ❌ Rejected |
| **Step 04 (`old`)** | Raw 16-bit `bf16` (`t.view(int16)`) exchange over `/dev/shm` | **`44.3 s`** | `1.4 s` | `34.2 s` | **`9.0 s`** | • `gather`: `2.0 -> 1.8s`<br>• `blend`: `2.9s` (still round-trips to TPU) | **`identical=True`** | `c841add` |
| **Step 04 (`base`)** | Host postprocessing (`DT_DECODE_HOST_POST=1`) + Rank 0-only 32-thread blend (`DT_DECODE_RANK0_ONLY=1`) | **`40.3 ~ 42.2 s`** | `1.2 ~ 2.6 s` | `33.2 ~ 33.6 s` | **`6.0 s`** | • `gather`: `1.8 ~ 1.9s`<br>• `blend`: `0.2s`<br>• `postprocess 0.2s + to np 0.9~1.0s` | **`identical=True`** | `c841add` |
| **+ Opt-1**<br>(`DT_OPT1=1`) | **Pipelined `/dev/shm` write inside decode loop + Rank 0 in-RAM keep + 8-thread parallel read + 32-thread `bf16` permute & zero-copy `.numpy()`** | **`38.1 s`**<br>*(`-2.2~4.1 s`)* | `1.2 s` | **`32.4 s`** | **`4.7 s`**<br>*(`-1.3 s`)* | • `gather`: `1.9s ->` **`0.5 s`** (`-1.4s`)<br>• `blend`: **`0.2 s`**<br>• `postprocess 0.2s + to np` **`0.0 s`** (`-1.0s`) | **`identical=True`**<br>`max\|d\|=0` | `8de71db`<br>*(Default on)* |
| **+ Opt-2**<br>(`DT_RESIDENT_TEXT=1`) | **Keep 8-way TP sharded Text Encoder (`7.3 GiB/device`) resident in v7x's 95 GiB HBM (`--no-offload`), skipping per-request 369-tensor CPU↔TPU transfers & `tt_compile.clear_cache()`** | **`35.7 s`**<br>*(`-2.4 s`)* | `1.2 s` | **`29.8 s`**<br>*(`-2.6 s`)* | **`4.7 s`** | • `gather`: **`0.6 s`**<br>• `blend`: **`0.2 s`**<br>• `postprocess 0.2s + to np` **`0.0 s`** | **`identical=True`**<br>`max\|d\|=0` | `8de71db`<br>*(Default on v7x)* |
| **+ Opt-3**<br>(`DT_DECODE_TAIL_SPLIT=1`) | **Split the 4 tail decode chunks (`16..19` of 20) 50/50 across all 8 devices (Ranks `0..3` top 14 tiles, Ranks `4..7` bottom 14 tiles, stitched on TPU)** | **`35.1 s`**<br>*(`-0.6 s`)* | `1.2 s` | **`29.8 s`** | **`4.1 s`**<br>*(other 7 devices `3.9s`)* | • `tail-chunk 16 (1/2 tiles)`: **`0.9 s`**<br>• `gather`: **`0.3 s`**<br>• `blend`: **`0.2 s`**<br>• `postprocess 0.2s + to np` **`0.0 s`** | **`identical=True`**<br>`max\|d\|=0` | `8de71db` / `91d89fe`<br>*(Default on)* |
| **+ Opt-4 + Opt-5a**<br>(`DT_FUSED_RES_MOD=1`<br>`DT_BHSD_ROPE=1`) | **Denoise block optimizations (100% bit-identical):**<br>1. `by_runs_add`: fuse `residual + gate * x` before `index_copy`, saving two `1.06 GB` full-sequence HBM writes/block;<br>2. Transpose Q/K/V to `(B, H, S, D)` immediately after `unflatten` to align `(S, 128)` with the `(8, 128)` VPU tile before `norm_q/k` and RoPE, dropping `.contiguous()` | **`34.6 s`** (`0.0.51`)<br>**`32.6 s`** (`0.0.52`, `33.4 s` 3-run mean) | `1.4 s` (`0.0.51`)<br>**`0.4 s`** (`0.0.52`) | **`29.2 s`** (`0.0.51`)<br>**`29.3 s`** (`0.0.52`) | **`4.1 s`** (`0.0.51`)<br>**`2.9 s`** (`0.0.52`) | • `tail-chunk 16`: **`0.9 s`**<br>• `gather`: **`0.3 s`**<br>• `blend`: **`0.2 s`**<br>• `postprocess 0.2s + to np` **`0.0 s`** | **`identical=True`**<br>`max\|d\|=0`<br>`mean\|d\|=0.0000` | `1016192`<br>*(Bit-exact)* |
| **+ Opt-5b (Default)**<br>(`DT_BHSD_ROPE=full`) | Replace `chunk+cat` RoPE with 128-lane MXU matmul `x * cos128 + (x @ R) * sin128` + `libtpu 0.0.52` + single-compile `AotBlocks` (`1dbdde3`) | **`34.3 s`** (`0.0.51`)<br>**`32.1 s`** (`0.0.52`, `32.5 s` 3-run mean; cold compile `121.3 -> 94.7 ->` **`69.6 s`**) | `1.2 s` (`0.0.51`)<br>**`0.4 s`** (`0.0.52`) | **`29.0 s`** (`0.0.51`)<br>**`28.9 s`** (`0.0.52`) | **`4.1 s`** (`0.0.51`)<br>**`2.9 s`** (`0.0.52`) | Same as above | `identical=False`<br>`PSNR=19.2 dB` | `1016192` / `1dbdde3`<br>*(Default on)* |
| **+ Opt-6 (2-Slab Pipe)**<br>(`DT_POST_ATTN_PIPE=1`) | **2-Slab Post-Attention Sub-block Pipeline (`S0 = 49152 = 192×256`):**<br>Split `to_out -> AR1 -> gate_msa -> norm2 -> mod_mlp -> SwiGLU FFN -> AR2 -> gate_mlp` at `S0=49152` (aligned to `256×256` MXU and `4096`), overlapping `AR1(1)` with `Slab 0 norm2+FFN` and `AR2(0)` with `Slab 1 norm2+FFN` (100% video rows, zero `index_copy`), with only 1 `torch.cat` per block | **`32.0 s`** (`0.0.51`)<br>**`29.5 s`** (`0.0.52`, `30.4 s` 3-run mean; `31.7 s` w/ text-bucket `256`) | **`1.1 s`** (`0.0.51`)<br>**`0.4 s`** (`0.0.52`) | **`26.8 s`** (`0.0.51`)<br>**`26.3 s`** (`0.0.52`, `4.38s/step`) | **`4.1 s`** (`0.0.51`)<br>**`2.9 s`** (`0.0.52`) | • `tail-chunk 16`: **`0.9 s`**<br>• `gather`: **`0.3 s`**<br>• `blend`: **`0.2 s`**<br>• `postprocess 0.2s + to np` **`0.0 s`** | `identical=False`<br>`mean\|d\|=9.90`<br>`PSNR=21.8 dB`<br>*(1-ULP bf16 tile rounding)* | `52aba21` / `4492ce4`<br>(`DT_POST_ATTN_PIPE=1`) |
| **+ Opt-7 (`TpuFastLinear`)**<br>(`--pretranspose`<br>`--qk-fp8` / `--fp8`) | **On-TPU BF16 weight pre-transposition `(in, out)` (`TpuFastLinear.forward_local` composable with `DT_POST_ATTN_PIPE=1` in `segmented_mod_tt` & `text_bucket_tt`) + `--qk-fp8` + opt-in native `torch._scaled_mm` W8A8/W8A16 FP8** (all 50 blocks / 350 linears; `adaln_proj` preserved in BF16; also wired into `torchtpu_h3_image.py`). Text-bucket `256` (`S=104,222`, `2048×4096`):<br>• `T0` BF16 baseline: `31.7 s` (`run 0 = 67.0 s`)<br>• **`T1` BF16 `--pretranspose`**: **`30.2 s`** (`-1.5 s` lossless, `run 0 = 62.4 s`)<br>• **`T5` BF16 `--pretranspose --qk-fp8`**: **`29.8 s`** (`-1.9 s`, `run 0 = 61.5 s`)<br>• `T4` `--fp8 --qk-fp8` (native `torch._scaled_mm`, 1-chip `1.42×` `10.82 -> 7.62 ms`, half DiT weight HBM): `31.9 s` (`32.1 s` via `jax_op` with `0.7 s` warm `DT_AOT_PERSIST`, `max\|d\|=0`) | **`30.2 s`** *(BF16 pret)*<br>**`29.8 s`** *(+ `--qk-fp8`)*<br>`31.9 s` *(FP8 W8A8)* | **`0.4 s`** | **`26.5 s`** *(T5)* | **`2.9 s`** | Same as above | CPU FP32 `max\|d\|=0.0`<br>`torch._scaled_mm` `cos=0.999921`<br>AOT cold/warm `max\|d\|=0`<br>5-frame strips verified | Route E1<br>(`--pretranspose` default on `v7x`) |

---

## 3. JAX & `torchax` Benchmarks on TPU v7x (1, 2, 4, 8 Devices) / JAX 与 `torchax` 在 v7x 上的性能

### 3.1 Pika-H3-Flex (6 steps, with audio) — JAX (`--fp8 --qk-fp8 --adaln-host`)

| Workflow & Resolution | 1 device (0.5 chip) | 2 devices (1 chip) | 4 devices (2 chips) | 8 devices / `v7x-8` (4 chips) |
| :--- | :---: | :---: | :---: | :---: |
| **text-to-video, `768×1344`, 345 frames** | **192.7 s** (`179.5 + 12.1`) | **101.4 s** (`91.1 + 9.2`) | **56.6 s** (`49.5 + 6.7`) | **23.1 s** FP8 / **23.5 s** BF16 JAX / **22.9 s** BF16 `torch_tpu` (`libtpu 0.0.55`, 2026-12-23; was `24.6 / 29.3 s`) |
| **reference-to-video, `768×1344`, 345 frames** | — | — | — | **33.1 s** (`29.0 + 3.6`) |
| **text-to-video, `480×832`, 362 frames (15 s)** | — | — | — | **8.4 s** (`6.1 + 2.0`) |
| **text-to-video, `480×832`, 141 frames (6 s)** | **12.4 s** (`9.4 + 2.1`) | — | — | **3.1 s** (`2.2 + 0.8`) |

> **Comparison across backends on `v7x-8` (`768×1344`, 345 frames, Pika-H3-Flex `t2va`, `libtpu 0.0.52`)**:
> - **JAX (`--fp8 --qk-fp8 --adaln-host`, `2048×4096`)**: **`24.6 s`** (`denoise 21.7 s` = `3.62 s/step` + `vae_decode 2.5 s`, `33.8 GiB` total across 8 chips). Attention (`300` calls × `55.68 ms` = `16.7 s`) accounts for **77%** of denoise.
>   - *Data-driven drops on 768p 345f (`S=103,973`)*: `5888×2048` Splash tiles spill VMEM in the 50-block graph without global `scoped_vmem=65536` (`24.6 -> 27.7 s`, `+3.1 s` -> keep `2048×4096`); `DT_STREAM_SHARD=whole + --attn-keep-heads + DT_SWIGLU_INTERLEAVE=1` hurts long 104k-row video (`24.6 -> 35.4 s`, `+10.8 s` -> image-only).
> - **`torch_tpu` (`--post-attn-pipe`, text-bucket `256`, `2048×4096`)**: **`31.7 s`** BF16 baseline -> **`30.2 s`** lossless BF16 `--pretranspose` (`-1.5 s`) -> **`29.8 s`** BF16 `--pretranspose --qk-fp8` (`-1.9 s`); opt-in native `torch._scaled_mm` `--fp8 --qk-fp8` `31.9 s` (half DiT weight HBM, `0.7 s` warm `DT_AOT_PERSIST`, bit-exact `max|d|=0`). (Without text-bucket `256`: `29.5 s` steady-state.)
> - **`torch_tpu` (`bf16`, default `DT_BHSD_ROPE=full`, no pipe)**: **`32.1 s`** steady-state (`32.5 s` 3-run mean; `34.3 s` on `libtpu 0.0.51`).
> - **`torch_tpu` (`bf16`, bit-identical `DT_BHSD_ROPE=1`)**: **`32.6 s`** steady-state (`33.4 s` 3-run mean; `34.6 s` on `libtpu 0.0.51`).

### 3.2 MiniMax-H3 (`768×1344`, 345 frames, 20 steps) — `libtpu 0.0.55` + SparseCore + `TP-QKV / FSDP` + `Q-Slab` (2026-12-21)

Upgrading to **`libtpu 0.0.55`** and enabling SparseCore collective offload (disabling windowed einsum + enabling SC `all_reduce` / `all_gather` / `2d_all_gather` / `dense_all_to_all` + the 5 LHS/SparseCore concurrency scheduler flags) together with **`Q-slab k=6` + `TP-QKV / block-level FSDP` + `SLAB_CARRY`** delivers large gains across all three backends on `v7x-8` (warm unprofiled wall-clock):

升级至 **`libtpu 0.0.55`** 并开启 SparseCore 集合通信卸载（关闭 windowed einsum + 开启 `all_reduce`/`all_gather`/`2d_all_gather`/`dense_all_to_all` 的 SparseCore 卸载与 5 项 LHS/SparseCore 调度参数）配合 **`Q-slab k=6` + `TP-QKV / 块级 FSDP` + `SLAB_CARRY`** 后，三大后端在 `v7x-8` 上均取得显著加速（热请求墙钟）：

| Backend / 后端 | Configuration / 优化配置 | Total (`run 1` / warm) | Breakdown (`denoise + decode`) | Speedup vs Baseline | Notes / Quality |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **JAX** | `libtpu 0.0.52` baseline (`run_h3_jax.sh --segments`) | `80.2 s` *(prior `90.3 s` CLI / `88.0 s` server)* | `76.7 + 2.6 s` | `1.000×` | Reference (`DiT_W 43.0 s`) |
| **JAX** | `libtpu 0.0.55` + SparseCore/LHS flags | `78.5 s` | `75.4 + 2.6 s` | `1.022×` | `PSNR 19.65 dB` (`DiT_W 32.3 s`) |
| **JAX** | + `DT_JAX_QKV_MODE=fsdp`, `DT_JAX_QSLAB=2`, `DT_JAX_SLAB_CARRY=1` | `73.4 s` | `70.1 + 2.6 s` | `1.093×` | `PSNR 19.55 dB` |
| **JAX** | + `DT_JAX_QKV_MODE=whole`, `DT_JAX_QSLAB=6`, `DT_JAX_SLAB_CARRY=1` (2× SC `AR`) | `72.6 s` | `69.1 + 2.3 s` | `1.105×` | `PSNR 21.60 dB` |
| **JAX (Lossless Champion)** | + **`DT_JAX_QKV_MODE=tp`, `DT_JAX_QSLAB=6`, `DT_JAX_SLAB_CARRY=1`** | **`70.4 s`** | **`66.5 + 2.6 s`** | **`1.139×`** *(`1.25–1.28×` vs `88.0–90.3 s`)* | `PSNR 20.75 dB` (`DiT_W 72.8 s`); `whole k=6 --fp8 --qk-fp8` regressed to `98.9 s` (`jax_dit.py` auto-skips Q-slab on quantized weights) |
| **JAX (Lossy Champion)** | Champion + `--lossy` (`--cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6`, `sdpa_sparse.for_slab`) | **`22.4 s`** | **`17.6 + 2.6 s`** | **`1.429×`** *(vs `32.0 s` CLI; `1.263×` vs `28.3 s` server)* | `DiT_W 89.7 s` |
| **`torch_tpu`** | Prior baseline (`libtpu 0.0.52`, 2-slab `DT_POST_ATTN_PIPE=1`, text-bucket `256`) | `85.1 s` *(lossy `26.9 s`)* | — | `1.000×` | Reference (`93.0 / 29.9 s` w/o pipe) |
| **`torch_tpu` (SC `AR`)** | `libtpu 0.0.55` + `Q-slab k=6` + `SLAB_CARRY` + 2× SC `AR` (`aot-group 10`, `--pretranspose`) | **`76.6 s`** | — | **`1.111×`** | Compile `47.3 s`, `run 0 = 135.6 s` |
| **`torch_tpu` (`DT_TT_FSDP=1`)** | `libtpu 0.0.55` + `DT_TT_FSDP=1` (`TP-QKV + block FSDP`, zero `AR`, `k=6`, `--no-pretranspose`) | **`76.7 s`** *(`aot-group 10`)*<br>**`77.1 s`** *(`aot-group 5`)* | — | **`1.110×`**<br>**`1.104×`** | `aot-group 5` cuts compile to **`29.7 s`** (`run 0 = 110.5 s` vs `137.1 s` at `aot-group 10`) |
| **`torch_tpu` (Lossy Champion)** | `DT_TT_FSDP=1` + `k=6` + `SPARSE_SLAB_OPS` (`aot-group 5`, `--cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6`) | **`24.2 s`** | **`21.5 + 2.7 s`** | **`1.112×`** *(vs `26.9 s`)* | Beats prior JAX server (`28.3 s`) by `-4.1 s` |
| **`torchax`** | `libtpu 0.0.55` + SparseCore/LHS flags + `pad2048` + `block_kv=4096` + `DT_QK_BARRIER=0` | **`81.7 s`** | `decode.video 3.2 s` | **`1.573×`** *(vs prior `128.5 s`)* | Warmup/compile `183.8 s` |
| **JAX (2026-12-23 BF16)** | + static `fixed-m` (`static_m` + `Q`-scale fold) + `kv_mask_last_only` + local `shard_map` VAE (`1024×1024`, `ov32`, `flat + pb=0`) | **`68.3 s`** | **`65.7 + 1.2 s`** | **`1.174×`** *(`1.32×` vs `90.3 s`)* | `aud -53 dBFS`, `nan=0` (`pb=2` regresses to `69.0–69.5 s` on `v7x-8`) |
| **JAX (2026-12-23 `--qk-fp8`)** | Same + `--qk-fp8` (`flat + pb=0`) | **`66.4 s`** | **`63.7 + 1.2 s`** | **`1.208×`** | `aud -53 dBFS`, `nan=0` |
| **`torch_tpu` (2026-12-23 BF16)** | + `AdaLN precomp` + `static_m` + `kv_mask_last_only` + `align256` + `split ff_proj` + BHSD 64-lane VAE (`ov32`, `uint8`) + compiled audio (`tail8k`, `aot-group 10`) | **`67.8 s`** *(`67.9 s` `COMPILE_SHELL=1`; `68.9 s` `aot-group 5`)* | `nan=0` | **`1.255×`** *(vs `85.1 s`)* | Beats native JAX BF16 (`68.3 s`) by `-0.5 s` |
| **`torch_tpu` (2026-12-23 `--qk-fp8`)** | Same + `DT_OURS_QK_FP8=1` + `DT_TT_COMPILE_SHELL=1` (`tail8k`, `aot-group 10`) | **`66.1 s`** *(`66.4 s` `flat`)* | `nan=0` | **`1.287×`** *(vs `85.1 s`)* | New overall lossless-step record across all backends (`-0.3 s` vs JAX `--qk-fp8`) |
| **`torch_tpu` (2026-12-23 Lossy)** | Same + `DT_VAE_ALIGN_SEQ=8` + `DT_VAE_COMPILE_UINT8=1` + `DT_TT_SHARD_TAIL=1` + `--cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6` (`aot-group 10`; `--sparse-topk` also wired) | **`19.5 s`** *(was `19.6 s`)* | `nan=0`, aud `-55.4/-55.8 dBFS` | **`1.379×`** *(vs `26.9 s`)* | Sub-20 s 768p 14.4 s audio-video, `nan=0` |
| **`torch_tpu` (2026-12-23 `ref2va` & `Pika`)** | Same `DT_TT_FSDP=1` + `COMPILE_SHELL=1` (`aot-group 10`, `tail8k`) | `ref2va` **`87.3 s`** / lossy **`27.7 s`**<br>`Pika` BF16 **`22.9 s`** | `ref2va` lossy `24.7 + 3.0 s` | `1.10×` / `1.15×` / `1.29×` | All `nan=0`; `Pika` BF16 beats JAX FP8 (`23.1 s`) |
| **JAX (2026-12-23 Full Matrix)** | Same (`flat + pb=0`, local `shard_map` VAE `1.2 s`, `libtpu 0.0.55`) | `t2va` lossy **`21.0 s`**<br>`ref2va` **`86.1 s`** / lossy **`30.3 s`**<br>`Pika` **`23.5 s`** BF16 / **`23.1 s`** FP8<br>**`Agnes-MoE` `69.3 s`** | `dec = 1.2 s` across all runs | `ref2va` lossy **`1.74×`** *(vs `52.6 s`)*; `Agnes` **`1.14×`** *(vs `79.2 s`)* | All `nan=0`, audio `-29` to `-63 dBFS` |
| **`jax_server` (2026-12-23 Resident)** | `DT_VAE_LOCAL_SHARD_MAP=1` + Q-slab + `kv_mask_last_only` (`--no-audio`) | `t2va` **`69.5 s`** / lossy **`20.1 s`**<br>`ref2va` **`87.6 s`** | `dec = 1.4 s` | `1.27×` / `1.41×` *(vs `88.0 / 28.3 s`)* | Zero reload across warm requests |
| **`torchax` (2026-12-23)** | `--native-dit` (`FULL_LANE_ROPE` + `optimize_for_inference` + `segments` + local VAE) / pure traced | **`68.5 s`** / **`78.2 s`** | `decode.video 1.5 s` | **`1.88×`** / **`1.64×`** *(vs `128.5 s`)* | `--native-dit` within `0.2 s` of native JAX (`68.3 s`), warmup `136.3 s` |

JAX `(denoise + video decode)` splits (2/4-device measured 2026-11-04; 8-device 2026-12-23, `libtpu 0.0.55`): `t2va` lossy — 2 dev `111.1 s` (`93.9 + 12.9`), 4 dev `68.5 s` (`54.0 + 9.7`), 8 dev `21.0 s` (`17.4 + 1.2`); `t2va` lossless — 2 dev `305.8 s` (`289.0 + 12.8`), 4 dev `170.3 s` (`156.6 + 9.6`), 8 dev `68.3 s` (`65.7 + 1.2`); `ref2va` lossy — 2 dev `137.4 s` (`119.1 + 12.8`), 4 dev `83.0 s` (`67.6 + 9.7`), 8 dev `30.3 s` (`26.5 + 1.2`); `ref2va` lossless — 8 dev `86.1 s` (`83.5 + 1.2`, was `101.9 s`).

### 3.3 MiniMax-H3 FP8 W8A8, Splash Tile/Scheduler & Pallas `to_out` (2026-12-25–31) / FP8 W8A8、Splash 分块/调度与 Pallas `to_out`

Measured on `v7x-8` (`768×1344`, 345 frames, `--steps 20` = 19 denoising steps, with audio, all `nan=0`) using `jax 0.12.1` (Python 3.12), `torch-tpu 0.2.0` (Python 3.14), and `libtpu 0.0.55`. Unless noted, JAX rows use `DT_KEEP_DIT=1` + `libtcmalloc` + `--runs 2` (video decode `1.3 s`), and `torch_tpu` rows report warm `run 1` (or best of warm `run 1–2` where noted) with `DT_AOT_GROUP=10 DT_VAE_TILE_BATCH=6` (and `DT_TT_FP8_JAX_OP=1` for FP8 W8A8, now the default). PSNR and DINOv2 are scored against the same-backend BF16 reference.

测于 `v7x-8`（`768×1344`、345 帧、`--steps 20` 即 19 步去噪、含音频、全部 `nan=0`），`jax 0.12.1`（Python 3.12）、`torch-tpu 0.2.0`（Python 3.14）、`libtpu 0.0.55`。除注明外，JAX 行开启 `DT_KEEP_DIT=1` + `libtcmalloc` + `--runs 2`（视频解码 `1.3 s`），`torch_tpu` 行为稳态 `run 1`（注明处为 `run 1–2` 最优；`DT_AOT_GROUP=10 DT_VAE_TILE_BATCH=6`，FP8 W8A8 开启 `DT_TT_FP8_JAX_OP=1`，现已默认开启）。PSNR 与 DINOv2 均对比同后端 BF16 参考。

**Dense & ablation progression (JAX and `torch_tpu`) / 稠密与逐步消融**

| Backend & Mode | Config | E2E | Denoise | PSNR | DINOv2 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| JAX BF16 | 2026-12-25, without `DT_KEEP_DIT` | 69.2 s | — | — | — | Prior 2026-12-23: `68.3 s` |
| JAX BF16 | `DT_KEEP_DIT=1` base (`2048×4096`) | 68.0 s | 66.4 s | ref | ref | — |
| JAX BF16 | `+ fo1 + SM_LLO=no_lp` (`kv=4096`) | 66.9 s | 65.3 s | 19.90 dB | 0.9823 | `DT_SPLASH_STATIC_M_FIXED_ONLY=1` |
| JAX BF16 | `+ sm=10240` (`hyb=4096`) | 65.4 s | 63.8 s | 17.52 dB | 0.9469 | — |
| JAX BF16 | `+ hyb=5120` | 65.1 s | 63.5 s | 17.39 dB | 0.9482 | — |
| JAX BF16 | `+ cond` | 65.1 s | 63.4 s | 19.78 dB | 0.9814 | `218` overlays / `64.26 MiB` |
| JAX BF16 | `+ DT_QKV_BF16_W3D=1` | **64.7 s** | **63.2 s** | 17.56 dB | 0.9675 | `194` overlays / `62.30 MiB` |
| JAX FP8 + QK-FP8 | 2026-12-25, without `DT_KEEP_DIT` | 63.3 s | 59.9 s | 15.01 dB | 0.9332 | Prior `--qk-fp8`-only: `66.4 s` |
| JAX FP8 + QK-FP8 | `DT_KEEP_DIT=1` (`oq=0`) | 61.5 s | 59.9 s | — | — | — |
| JAX FP8 + QK-FP8 | `+ DT_JAX_ULY_O_QUANT=1` | 61.1 s | 59.5 s | — | — | Now default |
| JAX FP8 + QK-FP8 | `+ DT_QKV_FP8_LAYOUT=w3d` | 60.6 s | 58.9 s | 15.73 dB | 0.9404 | — |
| JAX FP8 + QK-FP8 | `+ sm=10240, hyb=5120` (`bq=2048`) | 59.5 s | 57.9 s | 14.37 dB | 0.9304 | `252` overlays / `82.10 MiB` |
| JAX FP8 + QK-FP8 | `+ cond` (single add vs `59.5 s`) | 59.4 s | 57.8 s | 15.37 dB | 0.9344 | — |
| JAX FP8 + QK-FP8 | `+ qasym` (single add vs `59.5 s`) | 59.4 s | 57.8 s | 15.56 dB | 0.9434 | `104448`-specific slab sizes |
| JAX FP8 + QK-FP8 | `+ DT_TO_OUT_FP8_PALLAS=1` (single add) | 59.0 s | 57.4 s | 15.12 dB | 0.9190 | `235` overlays / `76.95 MiB` |
| JAX FP8 + QK-FP8 | `+ cond + qasym + DT_TO_OUT_FP8_PALLAS=1` | 58.8 s | 57.2 s | 14.87 dB | 0.9371 | `289` overlays / `100.36 MiB` (2026-12-31: `58.7 / 58.8 s`) |
| JAX FP8 + QK-FP8 | `+ k=7` (replaces `qasym`, 2026-12-31) | **58.5 s** | **56.9 s** | 15.86 dB | 0.9393 | `104448`-specific; runs `58.5 / 58.5 s`, `-53 dBFS` |
| JAX FP8 + QK-FP8 | `+ --xla_tpu_enable_offloading_copy_to_sparsecore=false` (2026-12-31) | **58.5 s** | **56.9 s** | 14.87 dB | 0.9371 | Keeps `k=6 qasym`; runs `58.5 / 58.5 s`, `-53 dBFS` |
| JAX FP8 + QK-FP8 | Rejected: `bq=3072, sm=(3072,10240,5120)` | 64.4 s | 62.8 s | — | — | `2446` overlays / `1.05 GiB` |
| JAX FP8 + BF16-QK | `--fp8`, `oq=1 + w3d + fo1 + no_lp + sm=10240, hyb=4096` | **60.5 s** | 58.9 s | 15.86 dB | 0.9434 | No `--qk-fp8` |
| `torch_tpu` BF16 | Base (`30/50` `static_m`) | 68.2 s | — | ref | ref | Prior `67.8 s`; 2026-12-25 `68.1 s` |
| `torch_tpu` BF16 | `+ perblk + fo1 + no_lp + sm=10240, hyb=5120` | 65.7 s | — | 24.64 dB | 0.9924 | `40/50` `static_m` |
| `torch_tpu` BF16 | `+ cond + COND_KVLEN=1 + DT_QKV_BF16_W3D=1` | **65.5 s** | — | 22.60 dB | 0.9869 | `40/50` `static_m` |
| `torch_tpu` QK-FP8 | 2026-12-25 (`--qk-fp8` only) | 66.4 s | — | 13.63 dB | 0.9480 | Prior 2026-12-23: `66.1 s` |
| `torch_tpu` FP8 + QK-FP8 | Base (`20/50` `static_m`) | 61.3 s | — | 14.12 dB | 0.9484 | PSNR/DINO from 2026-12-25 run |
| `torch_tpu` FP8 + QK-FP8 | `+ DT_TT_PER_BLOCK_STATIC_M=1` | 61.1 s | — | — | — | `38/50` `static_m` |
| `torch_tpu` FP8 + QK-FP8 | `+ perblk + w3d` | 60.6 s | — | — | — | — |
| `torch_tpu` FP8 + QK-FP8 | `+ perblk + sm=10240, hyb=5120` | 60.1 s | — | — | — | — |
| `torch_tpu` FP8 + QK-FP8 | `+ perblk + w3d + sm=10240, hyb=5120` | 59.5 s | — | — | — | `38/50` `static_m` |
| `torch_tpu` FP8 + QK-FP8 | `+ cond + DT_SPLASH_COND_KVLEN=1` | **59.4 s** | — | 13.99 dB | 0.9446 | `38/50` `static_m` |

**Lossy (`--cache-threshold 0.20`) / 有损加速**

| Backend & Precision | Sparse Config | Dense Steps | E2E | Denoise | PSNR | DINOv2 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| JAX BF16 | `--sparse-window 16` | 6 | **19.2 s** | 17.6 s | 14.13 dB | 0.9146 | `21.5 s` without `DT_KEEP_DIT` |
| JAX BF16 | `--sparse-topk 0.25` | 6 | **17.6 s** | 16.0 s | 14.14 dB | 0.9164 | `20.0 s` without `DT_KEEP_DIT` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.30` | 6 | 21.3 s | 15.0 s | 13.16 dB | 0.9029 | Without `DT_KEEP_DIT` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.25` (`DT_KEEP_DIT=1`) | 6 | 15.8 s | 14.2 s | — | — | `19.6 s` without `DT_KEEP_DIT` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.25` (`+ oq1 + w3d + sm10k`) | 6 | 15.2 s | 13.6 s | 12.88 dB | 0.8912 | `hyb=5120` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.25` (full combo) | 6 | **15.0 s** | **13.4 s** | 13.18 dB | 0.8972 | `+ cond + qasym + Pallas to_out` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.20` (`DT_KEEP_DIT=1`) | 6 | 15.3 s | 13.7 s | 13.14 dB | 0.9049 | `18.8 s` without `DT_KEEP_DIT` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.20` (`+ oq1 + w3d + sm10k`) | 6 | 14.8 s | 13.2 s | 12.88 dB | 0.8906 | `hyb=5120` |
| JAX FP8 + QK-FP8 | `--sparse-topk 0.20` (full combo) | 6 | **14.6 s** | **13.0 s** | 13.22 dB | 0.9010 | `+ cond + qasym + Pallas to_out` |
| `torch_tpu` BF16 | `--sparse-window 16` | 6 | **19.4 s** | — | 15.67 dB | 0.9442 | 2026-12-25 |
| `torch_tpu` BF16 | `--sparse-topk 0.30` | 6 | 18.7 s | — | 15.65 dB | 0.9466 | 2026-12-25 |
| `torch_tpu` BF16 | `--sparse-topk 0.25` | 6 | **17.9 s** | — | 15.70 dB | 0.9472 | 2026-12-25 |
| `torch_tpu` QK-FP8 | `--sparse-topk 0.25` | 6 | 17.5 s | — | 14.15 dB | 0.9272 | `run 2` (best of `r1–r2`: `17.6 / 17.5 s`) |
| `torch_tpu` FP8 + QK-FP8 | `--sparse-topk 0.25` (base) | 6 | 15.7 s | — | 14.30 dB | 0.9128 | 2026-12-25 |
| `torch_tpu` FP8 + QK-FP8 | `--sparse-topk 0.25` (tuned) | 6 | **15.3 s** | — | 13.76 dB | 0.9082 | `perblk + w3d + sm10k + hyb5k` |
| `torch_tpu` FP8 + QK-FP8 | `--sparse-topk 0.20` (base) | 6 | 15.2 s | — | 14.29 dB | 0.9124 | `run 2` (best of `r1–r2`: `15.3 / 15.2 s`) |
| `torch_tpu` FP8 + QK-FP8 | `--sparse-topk 0.20` (base) | 4 | **13.1 s** | — | 13.97 dB | 0.9151 | 2026-12-25 |

**Key notes & XProf summary (JAX FP8 step 8)**

- **Step-time breakdown**: `3146.97 -> 3042.22 -> 3000.74 ms/step` (`-146.23 ms/step`, `-2.78 s` over 19 steps), raising `Splash + MXU linear` from `93.03% -> 94.51% -> 95.32%` of DiT module wall (`3000.46 ms/step`, excluding `0.283 ms` scheduler ops; `140.47 ms/step` / `2.67 s` remaining). `DT_QKV_FP8_LAYOUT=w3d` removed `37.93 ms/step` of QKV double-transpose copies and fused `250/300` `V` `dynamic-update-slice` ops; `DT_TO_OUT_FP8_PALLAS=1` kept `300/300` outputs in VMEM (`to_out` `amax + quant + copy` `27.56 -> 5.03 ms/step`, `Wo` `31.35 -> 27.67 ms/step`); `DT_SPLASH_FIXED_ONLY=cond` took the fixed-only branch on `522/576` (`90.6%`) hybrid slab-cores (`9/12` blocks at 100%).
- **Why `sm=10240` with `bq=2048` (not `12288` or `bq=3072`)**: in standalone microbenchmarks larger tiles such as `(3072, 10240, bkvc=5120)` look slightly faster, but in full-graph E2E compilation on `v7x-8` the compiled overlay size jumped from `~79–82 MiB` (`252` overlays) to `1.05 GiB` (`2446` overlays), regressing denoise by `+3.9 s` (`58.9 -> 62.8 s`; E2E `+3.8 s`, `60.6 -> 64.4 s`). Keeping `bq=2048` and `sm=10240` avoids that overlay bloat and keeps a clean `kv % bkv` tail (JAX padded seq len `104448`, trimmed K/V `103973`, `103973 % 10240 = 1573`; `torch_tpu` `104192 % 10240 = 1792 >= 256`, so set `DT_SPLASH_MAX_PAD=256`). `12288` was tested in the standalone microbenchmark only on `v7x-8` and showed no gain over `10240`.
- **Hybrid blocks stay on default LP**: `DT_SPLASH_SM_LLO` applies only to the fixed-only `head_dim=128` branch; hybrid and VAE attention always keep `XLA_TPU_FORCE_LP_LLO_SCHEDULER=True` (disabling LP on large hybrid tiles can exceed VMEM).
- **`DT_KEEP_DIT=1` + `libtcmalloc`**: `v7x-8` has 95 GiB HBM/device, so keeping the DiT resident avoids `jax.clear_caches()` and `malloc_trim(0)` teardown overhead inside the timed request (`-1.8 s` on dense FP8, `-3.5` to `-3.8 s` on `--sparse-topk`).
- **`DT_JAX_QSLAB_SIZES` & sparse runs**: `14336,16384,16384,18432,18432,20480` (`k=6 qasym`) and `10240,12288,14336,14336,16384,18432,18432` (`k=7`, drops the 20,480-token slab SparseCore copy stall for `58.8 -> 58.5 s` without changing `LIBTPU_INIT_ARGS`) both sum to `104448` and are specific to `768×1344` 345-frame `t2va` (omit for other lengths). Appending `--xla_tpu_enable_offloading_copy_to_sparsecore=false` to `LIBTPU_INIT_ARGS` achieves the same `58.5 s` (`56.9 s` denoise) on `k=6 qasym` with identical `mean` (`166.67`), PSNR and DINOv2 to the `58.8 s` baseline. For `--sparse-topk`, keep `--block-kv 4096` and pass `DT_SPLASH_HYB_BKV=5120` plus `DT_SPLASH_COND_DENSE_ONLY=1` so only dense steps change. `scripts/run_h3_jax.sh` and `scripts/run_h3_torchtpu.sh` already set `--xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true` by default; keep it alongside the SparseCore/LHS flags from §4 if overriding `LIBTPU_INIT_ARGS`.

```bash
# Optional: preload libtcmalloc if installed (run_h3_torchtpu.sh auto-preloads it when present):
# export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4

# JAX H3-Video FP8 + QK-FP8 (58.5 s; DT_JAX_ULY_O_QUANT defaults to 1)
DT_KEEP_DIT=1 DT_JAX_QSLAB=7 DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 \
  DT_JAX_QSLAB_ALIGN=2048 DT_JAX_QSLAB_SIZES=10240,12288,14336,14336,16384,18432,18432 \
  DT_QKV_FP8_LAYOUT=w3d DT_TO_OUT_FP8_PALLAS=1 \
  DT_SPLASH_SM_BKV=10240 DT_SPLASH_SM_BKVC=10240 \
  DT_SPLASH_FIXED_ONLY=cond \
  bash scripts/run_h3_jax.sh t2va --runs 2 --block-q 2048 --block-kv 5120 --fp8 --qk-fp8

# JAX H3-Video FP8 lossy topk 0.20 (14.6 s; keep --block-kv 4096 and add DT_SPLASH_COND_DENSE_ONLY=1)
DT_KEEP_DIT=1 DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 \
  DT_JAX_QSLAB_ALIGN=2048 DT_JAX_QSLAB_SIZES=14336,16384,16384,18432,18432,20480 \
  DT_QKV_FP8_LAYOUT=w3d DT_TO_OUT_FP8_PALLAS=1 \
  DT_SPLASH_SM_BKV=10240 DT_SPLASH_HYB_BKV=5120 \
  DT_SPLASH_FIXED_ONLY=cond DT_SPLASH_COND_DENSE_ONLY=1 \
  bash scripts/run_h3_jax.sh t2va --runs 2 --fp8 --qk-fp8 --block-kv 4096 \
  --cache-threshold 0.20 --sparse-topk 0.20 --sparse-dense-steps 6

# JAX H3-Video BF16 lossless (64.7 s)
DT_KEEP_DIT=1 DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 \
  DT_JAX_QSLAB_ALIGN=2048 DT_QKV_BF16_W3D=1 \
  DT_SPLASH_STATIC_M_FIXED_ONLY=1 DT_SPLASH_SM_LLO=no_lp \
  DT_SPLASH_SM_BKV=10240 DT_SPLASH_HYB_BKV=5120 \
  DT_SPLASH_FIXED_ONLY=cond \
  bash scripts/run_h3_jax.sh t2va --runs 2

# torch_tpu H3-Video FP8 + QK-FP8 (59.4 s; keep DT_AOT_PERSIST non-empty)
TORCH_TPU_TOPOLOGY="2,2,1,2" DT_AOT_GROUP=10 DT_VAE_TILE_BATCH=6 \
  DT_TT_FP8_JAX_OP=1 DT_TT_PER_BLOCK_STATIC_M=1 DT_QKV_FP8_LAYOUT=w3d \
  DT_OURS_BQ=2048 DT_POST_ATTN_ALIGN=2048 \
  DT_SPLASH_SM_BKV=10240 DT_SPLASH_HYB_BKV=5120 \
  DT_SPLASH_MAX_PAD=256 DT_SPLASH_FIXED_ONLY=cond DT_SPLASH_COND_KVLEN=1 \
  bash scripts/run_h3_torchtpu.sh t2va --runs 2 --fp8 --qk-fp8

# torch_tpu H3-Video BF16 lossless (65.5 s)
TORCH_TPU_TOPOLOGY="2,2,1,2" DT_AOT_GROUP=10 DT_VAE_TILE_BATCH=6 \
  DT_TT_PER_BLOCK_STATIC_M=1 DT_QKV_BF16_W3D=1 \
  DT_SPLASH_STATIC_M_FIXED_ONLY=1 DT_SPLASH_SM_LLO=no_lp \
  DT_SPLASH_SM_BKV=10240 DT_SPLASH_HYB_BKV=5120 \
  DT_SPLASH_MAX_PAD=256 DT_SPLASH_FIXED_ONLY=cond DT_SPLASH_COND_KVLEN=1 \
  bash scripts/run_h3_torchtpu.sh t2va --runs 2
```

---

## 4. TPU v7x Runtime & XLA Flags (`LIBTPU_INIT_ARGS`) Exploration / v7x 编译与运行时 Flag 探索与实测对比

### 4.1 Key XLA / `libtpu` & Runtime Flags on TPU v7x

| Flag / Environment Variable | Target Subsystem | Explored Behavior & Impact on TPU v7x | Status |
| :--- | :--- | :--- | :---: |
| `--xla_tpu_dvfs_p_state=7` | Clock / DVFS | Locks TPU v7x TensorCore frequency to highest P-state (`p_state=7`). | Enabled by default across all 3 backends |
| `--xla_tpu_enable_latency_hiding_scheduler=true` | XLA Latency Hiding Scheduler (LHS) | Schedules async collectives and DMA copies across independent compute instructions. On `v7x` (`libtpu 0.0.51+`), LHS + `DT_SPMD_SAFE=1` already executes `all-reduce` asynchronously on the ICI stream without extra collective flags. | Enabled by default across all 3 backends |
| `--xla_tpu_enable_async_collective_fusion=true`<br>`--xla_tpu_enable_async_collective_fusion_multiple_steps=true`<br>`--xla_tpu_overlap_compute_collective_tc=true`<br>`--xla_tpu_enable_ici_ag_pipelining=true` | Async Collective Fusion & TensorCore Overlap | Helps `JAX` / `torchax` whole-model SPMD graphs fuse multi-step collectives. On `torch_tpu`, unsplit `to_out -> AR1 -> norm2 -> FFN -> AR2` has a strict data dependency, so compiler flags alone cannot overlap `AR1`/`AR2` with `FFN` (`denoise/other` stays `29.2 s`); requires `DT_POST_ATTN_PIPE=1` (`26.8 s`). Note: `--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true` must be omitted as it aborts PjRt initialization on TPU v6e. | Enabled in `JAX` & `torchax`; paired with SparseCore offload on `libtpu 0.0.55+` |
| `--xla_tpu_aggressive_opt_barrier_removal=ENABLED` | Barrier Removal | Removes optimization barriers to allow more aggressive instruction reordering (`32.0 -> 31.9 s` with `DT_POST_ATTN_PIPE=1`), but alters `bf16` reduction order and breaks bit-identical output on the unsplit path (`identical=True -> False, PSNR=20.3 dB`). | Enabled in `torchax`; omitted in `torch_tpu` to preserve bit-exact default |
| `--xla_tpu_scoped_vmem_limit_kib=65536` | Scoped VMEM Allocation | Raises per-fusion scoped VMEM limit to 64 MiB (matching v7x's 64 MiB VMEM per TensorCore). Setting it globally in `torchax` or `torch_tpu` slows down the 3D VAE decoder (`7.8 -> 12.2 s` in `torchax`) or eager-mode Qwen3-VL text encoder (`1.4 -> 4.2 s` in `torch_tpu`). In `torchax_pipeline.py`, it is scoped per-program to the DiT only. | Scoped to DiT in `torchax`; global `65536` in `JAX`; default in `torch_tpu` |
| `--xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000`<br>`--xla_tpu_enable_sparse_core_collective_offload_{all_reduce,all_gather,2d_all_gather,dense_all_to_all}=true`<br>`--xla_tpu_enable_concurrent_sparse_core_offloading=true`<br>`--xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true`<br>`--xla_tpu_scheduler_using_real_cost_model=true`<br>`--xla_tpu_use_aggressive_scheduling=true`<br>`--xla_tpu_enable_scheduler_memory_pressure_tracking=true` | SparseCore Collective Offload & LHS Scheduler (`libtpu 0.0.55+`) | Disables windowed einsum and offloads ICI `all_reduce`, `all_gather`, and `all_to_all` collectives onto SparseCore concurrently with TensorCore SplashAttention/MXU compute. Paired with `Q-slab k=6` + `TP-QKV / FSDP`, unlocks major speedups across JAX (`80.2 -> 70.4 s`), `torch_tpu` (`85.1 -> 76.6–77.1 s`), and `torchax` (`128.5 -> 81.7 s`) on `v7x-8` (and all three backends on `v6e-8`). | Enabled by default in `run_h3_{jax,torchax,torchtpu}.sh` |
| `TPU_PREMAPPED_BUFFER_SIZE` | Host-to-Device PCIe/DMA Premapped Buffer | Default `0` caps H2D transfer bandwidth at `5.4 GB/s` (vs `26.1 GB/s` at `>=64 GiB`). `torchtpu_h3.py` automatically sets this to `min(192 GiB, RAM / 2 / local_ranks)`. | Auto-configured in `torchtpu_h3.py` |
| `DT_SPMD_SAFE=1` | `torch_tpu` `SplitCompiler` | By default `torch_tpu` splits the compiled FX graph at every collective (`all_reduce`), exposing ~11 ms per collective. Wrapping `_flat_group` in `torch.tpu.distributed.spmd_safe` compiles all 10 grouped blocks and their 20 `all_reduce`s into a single XLA HLO graph. | Enabled by default in `run_h3_torchtpu.sh` |
| `DT_OURS_BQ=2048` / `DT_OURS_BKV=4096` | Pallas FlashAttention Tiling | Matches TPU v7x's `256×256` MXU (`2048 = 8×256`, `4096 = 16×256`) and 64 MiB VMEM. | Enabled by default in `run_h3_torchtpu.sh` & `JAX` |

### 4.2 Measured `LIBTPU_INIT_ARGS` Ablation on `v7x-8` (`torch_tpu`, Pika 768p 345f `t2va`)

| `LIBTPU_INIT_ARGS` Profile | `DT_POST_ATTN_PIPE` | **`run 1` Total** | `text_encoder` | **`denoise/other`** | `vae_decode` | Pixel Verification (`vs ref`) | Conclusion |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`BASE_FLAGS` (Default in `torchtpu_h3.py`)**<br>`p_state=7`, `lhs=true`, `spmd_rng_unsafe=true`, `dot_strength_reduction=true` | `0` (Default) | **`34.6 s`** | `1.4 s` | **`29.2 s`** | `4.1 s` | **`identical=True`** (`max\|d\|=0`) | **Best bit-identical default** |
| **`BASE_FLAGS` + `DT_POST_ATTN_PIPE=1`** | `1` (2-Slab) | **`32.0 s`** | **`1.1 s`** | **`26.8 s`** | `4.1 s` | `PSNR = 21.8 dB` (`mean\|d\|=9.90`) | **Best fast pipeline (`-2.6 s`)** |
| **`FLAGS_ASYNC_TC` (`torchax` / `JAX` extended flags)**<br>`+ async_collective_fusion`, `overlap_compute_collective_tc`, `ici_ag_pipelining`, `lhs_prioritize_async_depth`, `aggressive_opt_barrier_removal`, `scoped_vmem=65536` | `0` | `37.4 s` | `4.2 s` *(eager regression)* | `29.2 s` *(no gain)* | `4.0 s` | `identical=False`, `PSNR = 20.3 dB` | ❌ Compiler flags alone cannot overlap data-dependent unsplit `AR1`/`AR2`; global `scoped_vmem=65536` slows eager text encoder (`+2.8 s`) and barrier removal breaks bit-exactness |
| **`FLAGS_ASYNC_TC` + `DT_POST_ATTN_PIPE=1`** | `1` (2-Slab) | **`31.9 s`** | `1.2 s` | **`26.6 s`** | `4.1 s` | `identical=False`, `PSNR = 20.2 dB` | Marginal `-0.1 s` over `BASE_FLAGS + PIPE=1`, but lowers PSNR (`21.8 -> 20.2 dB`) |

---

## 5. `MiniMax-H3-Image` (6-Step 2K & 4K) on TPU `v7x-8` vs. GPU Baselines / `MiniMax-H3-Image` 性能对比与优化

`MiniMax-H3-Image` (`MiniMaxAI/MiniMax-H3-Image`) pairs the 33.4B `Qwen3-VL` conditioner (`stop_at_layer=51`) with a 50-layer DiT (`hidden=5376, heads=56×128, ffn=14336`, 6 step-specific output heads `pdd_proj_out.{0..5}`) and a 24-layer 2D ViT tiled VAE decoder (`tile_px=256, overlap_px=64`).

### 5.1 Official GPU Baselines vs. TPU `v7x-8` (6 Steps, CFG-Free)

| Hardware / Stack | Precision | 2K (`2048×2048`) `t2i` | 2K (`2048×2048`) `edit` | 4K (`4736×3552` / `4096×4096`) `t2i` | 4K (`4096×4096`) `edit` | Stage Breakdown (`text + denoise + vae`) / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1 × RTX PRO 6000 Blackwell** (SGLang) | BF16 / FP8 | `3.434 s` / `2.338 s` | — | `18.544 s` / `14.445 s` | — | Warm pipeline median (excl. text encoder) |
| **1 × NVIDIA H200** (SGLang / vLLM-Omni) | BF16 | `1.934 s` (`3.20 s` e2e) | — | `10.133 s` | — | SGLang warm pipeline / vLLM-Omni client e2e |
| **2 × NVIDIA H200** (SGLang Ulysses2 / vLLM-Omni) | BF16 | `1.123 s` (`1.50 s` e2e) | — | `5.465 s` | — | 2-way Ulysses SP / TP |
| **4 × NVIDIA H200** (vLLM-Omni Ulysses SP4) | BF16 | `0.88 s` (`TP4: 1.00 s`) | `1.35 s` | `3.84 s` | — | Resident Qwen3-VL + DiT + VAE |
| **2 × NVIDIA B300** (SGLang Ulysses2) | BF16 | `0.604 s` | `0.931 s` | `2.654 s` | `3.146 s` | Warm pipeline median (excl. text encoder) |
| **TPU `v6e-8` (`JAX` / `torchax` / `torch_tpu`)** | BF16 | `0.63 s` / `0.64 s` / `0.68 s` | `1.15 s` / `1.17 s` / `1.32 s` | `2.77 s` / `2.80 s` / `2.95 s` | `3.38 s` (`JAX`) | Warm e2e (incl. text encode + 6 DiT steps + decode) |
| **TPU `v7x-8` (`JAX`, `DT_STREAM_SHARD=whole`)** | **BF16** | **`0.517 s`** (`0.529 s` e2e) | **`0.770 s`**¹ (`0.909 s` e2e; `0.817 s` warm) | **`2.178 s`** (`2.191 s` e2e) | **`2.505 s`**¹ (`2.653 s` e2e; `2.561 s` warm) | `0.012 s + 0.490 s / 2.103 s + 0.023 s / 0.066 s` |
| **TPU `v7x-8` (`JAX`, sequence-sharded)** | **FP8** | `0.833 s` (`0.852 s` e2e) | `0.929 s`¹ (`1.322 s` e2e) | `3.053 s` (`3.074 s` e2e) | — | `0.019 s + 0.806 s / 2.975 s + 0.024 s / 0.066 s` |
| **TPU `v7x-8` (`torchax`)** | **BF16** | **`0.533 s`** (`0.546 s` e2e) | **`0.792 s`**¹ (`0.933 s` e2e; `0.839 s` warm) | **`2.195 s`** (`2.208 s` e2e) | — | `0.013 s + 0.508 s / 2.115 s + 0.022 s / 0.067 s` |
| **TPU `v7x-8` (`torch_tpu`)** | **BF16** | **`0.551 s`** (`0.578 s` e2e) | **`0.821 s`**¹ (`1.031 s` e2e; `0.903 s` warm) | **`2.284 s`** (`2.309 s` e2e) | — | `0.026 s + 0.524 s / 2.179 s + 0.024 s / 0.092 s` |
| **TPU `v7x-8` (`torch_tpu`, `DT_POST_ATTN_PIPE=1`)** | **BF16** | **`0.551 s`** (`0.578 s` e2e) | — | **`1.951 s`** (`1.977 s` e2e) | — | `0.026 s +` **`1.845 s` (4K)** `+ 0.093 s` |

¹ `denoise + 2D VAE decode` (`0.746 s + 0.024 s = 0.770 s` at 2K edit, `2.442 s + 0.063 s = 2.505 s` at 4K edit on `JAX`; `0.798 s + 0.023 s = 0.821 s` on `torch_tpu`); full end-to-end (`0.909 s` at 2K, `2.653 s` at 4K on `JAX`; `1.031 s` on `torch_tpu`) also includes Qwen3-VL vision+text (`0.092 s` on `JAX`, `0.126 s` on `torch_tpu` with `DT_VIS_COMPILE=1`) and sharded 3D causal reference VAE encoding (`0.045 s` at 2K, `0.055 s` at 4K on `JAX`; `0.072 s` on `torch_tpu`). With `--requests reqs.jsonl` resident serving on `v7x-8`, a new 2048×2048 `t2i` shape compiles and runs in **`7.865 s`** (down from `45.360 s`) and a new `edit` shape in **`10.529 s`** (down from `77.895 s`); warm 2048×2048 `t2i` requests run in **`0.558 s`** (`0.584 s` with `--scan-layers`) and warm one-reference 2048×2048 edits run in **`0.929 s`** (`0.074 s` text + `0.035 s` prepare + `0.776 s` denoise + `0.024 s` decode).

For newer `libtpu 0.0.55` `--ulysses` and FP8 results on `v7x-8` (2K down to `0.252 s`, 4K down to `0.995 s`), see §5.3 below.

### 5.2 `MiniMax-H3-Image` Optimization Progression on `v7x-8`

| Step | Optimization / 核心优化项 | 2K (`2048×2048`) | 4K (`4736×3552` / `4096×4096`) | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **Opt-0** | Initial `JAX` baseline (`--adaln-host` inter-block barrier, unaligned `seq`, sublane RoPE) | `2.202 s` (`FP8: 1.937 s`) | `7.771 s` (`FP8: 6.947 s`) | `1.00×` |
| **Opt-1** | Remove inter-block `optimization_barrier` on 8-device TP (`_tp_size() > 2`) + `--segments` + `--full-lane-rope` + `--pad-sequence-to 128` (sequence-sharded residual stream) | `0.861 s` (`FP8: 0.833 s`) | `3.155 s` (`FP8: 3.053 s`) | `2.56×` (2K) / `2.46×` (4K) |
| **Opt-2** | Whole residual stream (`DT_STREAM_SHARD=whole`) + head-sharded attention output (`DT_ATTN_KEEP_HEADS=1`) + per-chip SwiGLU row interleaving (`DT_SWIGLU_INTERLEAVE=1`) + full-sequence `jnp.where` segmented modulation (`DT_SEGMOD_SELECT_MIN=1`): 2 plain `all_reduce`s and 1 fused residual+norm pass per block | **`0.517 s`** (`0.529 s` e2e; `denoise 0.490 s`) | **`2.178 s`** (`2.191 s` e2e; `denoise 2.103 s`) | **`4.26×` (2K) / `3.57×` (4K)** |
| **Opt-3** | `torchax` hybrid pipeline with custom Pallas Splash Attention + `keep_heads` + `_interleave_swiglu` + `select_min=1` masked segmented modulation + JAX 2D ViT tile-sharded VAE (`0.022 s` at 2K, `0.067 s` at 4K) | `1.057 s` -> **`0.533 s`** (`0.546 s` e2e) | `2.941 s` -> **`2.195 s`** (`2.208 s` e2e) | **`4.13×` (2K) / `3.54×` (4K)** |
| **Opt-4** | Sharded JIT-compiled 3D causal reference VAE encoder (`tiled_encode` with `with_sharding_constraint`: `0.045 s` at 2K, `0.055 s` at 4K) + `jnp.where` segmented modulation + `DT_STREAM_SHARD=whole` in `edit` mode + `--scan-layers` / `--parallel-compile` / scoped VMEM in `--requests` serving (new shape `45.4 ->` **`7.9 s`** `t2i`, `77.9 ->` **`10.5 s`** `edit`; warm `edit` **`0.929 s`**) | `2.787 s` -> **`0.909 s` e2e** (`0.817 s` warm; `denoise+vae` **`0.770 s`**) | `4.37 s` (`v6e-8`) -> **`2.653 s` e2e** (`2.561 s` warm; `denoise+vae` **`2.505 s`**) | **`3.07×` (2K Edit)** |
| **Opt-5** | `torch_tpu` (`libtpu 0.0.52`) 8-rank TP (`AotBlocks(group=10)` single-compile + `tpu:0` device fix + 128-lane BHSD RoPE + `DT_SEGMOD_WHERE=1` + `DT_SEGMOD_F32=1` + compiled 27-layer Qwen3-VL vision tower `DT_VIS_COMPILE=1` (`0.030 s`) + 256-bucket compiled text tower + 2-matmul/2D-FF compiled ViT tile decode `0.024 s` / `0.092 s` + `DT_POST_ATTN_PIPE=1` 2-slab overlap on 4K; `edit` `2.914 ->` **`1.031 s` e2e**, cold start `51.6 ->` **`16.7 s`**) | `1.287 s` -> **`0.578 s` e2e** (`0.551 s` warm, `denoise` **`0.524 s`**, cold `25.8 s`) | `3.709 s` -> **`1.977 s` e2e** (`1.951 s` warm, `denoise` **`1.845 s`**, cold `36.6 s`) | **`3.99×` (2K) / `3.98×` (4K)** |

### 5.3 Ulysses 8, Direct FP8 & 4K Splash Tile Tuning (2026-12-25–31) / Ulysses 8、直连 FP8 与 4K Splash 分块调优

Measured on `v7x-8` (6 steps, end-to-end including text encoding and 2D VAE decode) with `jax 0.12.1` (Python 3.12), `torch-tpu 0.2.0` (Python 3.14), and `libtpu 0.0.55`. `FP8` means `--fp8 --qk-fp8` unless labeled `BF16-QK` (`--fp8` only). For the 2026-12-25 `2048×2048` and `4096×4096` rows, JAX is the 3-run median and `torch_tpu` shows the best single warm run of runs 1–2 (E2E range in Notes); `4736×3552` Ulysses rows show the best single warm run (`--ulysses`, `k=2`, `pad=128`, `torch_tpu` `--aot-group 25`).

测于 `v7x-8`（6 步，端到端含文本编码与 2D VAE 解码），`jax 0.12.1`（Python 3.12）、`torch-tpu 0.2.0`（Python 3.14）、`libtpu 0.0.55`。`FP8` 指 `--fp8 --qk-fp8`（标 `BF16-QK` 的行仅传 `--fp8`）。2026-12-25 的 `2048×2048` 与 `4096×4096` 行中，JAX 为 3 次运行中位数，`torch_tpu` 为 `run 1–2` 中最优单次暖请求（区间见 Notes）；`4736×3552` Ulysses 行为最优单次暖请求（`--ulysses`、`k=2`、`pad=128`，`torch_tpu` `--aot-group 25`）。

**`2048×2048` and `4096×4096` (2026-12-25)**

| Size | Backend | Config | E2E | Pipeline | Denoise | VAE | DINOv2 | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `2048×2048` | JAX | TP8 BF16 | 0.529 s | 0.519 s | 0.499 s | 0.016 s | — | — |
| `2048×2048` | JAX | TP8 FP8 (no-SC) | 0.505 s | — | 0.475 s | — | 0.9812 | — |
| `2048×2048` | JAX | Ulysses `k=1` BF16 (no-SC) | **0.311 s** | 0.300 s | 0.281 s | 0.016 s | 0.9937 | — |
| `2048×2048` | JAX | Ulysses `k=1` FP8 (no-SC) | **0.252 s** | 0.242 s | 0.223 s | 0.015 s | 0.9745 | With SC: `0.261 s` (`den 0.228 s`) |
| `2048×2048` | `torch_tpu` | TP8 BF16 | 0.555 s | — | 0.515 s | — | — | Runs `0.555–0.557 s` |
| `2048×2048` | `torch_tpu` | TP8 FP8 (no-SC) | 0.515 s | — | 0.475 s | — | 0.9821 | Runs `0.515–0.525 s` |
| `2048×2048` | `torch_tpu` | Ulysses `k=1` BF16 | **0.329 s** | 0.306 s | 0.282 s | 0.019 s | 0.9927 | Runs `0.329–0.332 s` |
| `2048×2048` | `torch_tpu` | Ulysses `k=1` FP8 (`JAX_OP=0`) | 0.304 s | — | 0.266 s | — | 0.9841 | Runs `0.304–0.317 s` |
| `2048×2048` | `torch_tpu` | Ulysses `k=1` FP8 (`JAX_OP=1`) | **0.265 s** | 0.249 s | 0.226 s | 0.019 s | 0.9803 | Runs `0.265–0.268 s` |
| `4096×4096` | JAX | TP8 SC `q=2` BF16 | 1.515 s | — | 1.447 s | — | — | `bkv=2048` |
| `4096×4096` | JAX | TP8 SC `q=2` FP8 | 1.473 s | — | 1.404 s | — | 0.9755 | `bkv=2048` |
| `4096×4096` | JAX | Ulysses `k=2` BF16 | **1.205 s** | 1.194 s | 1.139 s | 0.045 s | 0.9974 | `bkv=4096` |
| `4096×4096` | JAX | Ulysses `k=2` FP8 | **1.027 s** | 1.017 s | 0.958 s | 0.046 s | 0.9741 | `bkv=4096` |
| `4096×4096` | `torch_tpu` | Ulysses `k=2` BF16 | **1.209 s** | 1.190 s | 1.108 s | 0.069 s | 0.9931 | Runs `1.209–1.212 s` |
| `4096×4096` | `torch_tpu` | Ulysses `k=2` FP8 | **1.060 s** | 1.041 s | 0.952 s | 0.069 s | 0.9759 | Runs `1.060–1.075 s` |

**`4736×3552` (2026-12-25–31)**

| Backend | Config | E2E | Pipeline | Denoise | VAE | PSNR | DINOv2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| JAX | TP8 BF16 base | 2.222 s | — | 2.151 s | — | — | — |
| JAX | TP8 SC `q=2` BF16 (`bkv=2048`) | 1.515 s | — | 1.446 s | — | — | 0.9990 |
| JAX | TP8 SC `q=2` FP8 (`bkv=4096`) | 1.461 s | — | 1.393 s | — | — | 0.9651 |
| JAX | Ulysses BF16 base (`bkv=4096`) | 1.205 s | 1.194 s | 1.139 s | 0.046 s | 26.96 dB | 0.9971 |
| JAX | Ulysses BF16 (`bkv=5120`, `base`) | 1.184 s | 1.172 s | 1.116 s | 0.046 s | 28.00 dB | 0.9976 |
| JAX | Ulysses BF16 (`fo1 + no_lp, sm=4096×5120`) | 1.166 s | 1.156 s | 1.100 s | 0.045 s | 27.02 dB | 0.9974 |
| JAX | Ulysses BF16 (`fo1 + no_lp + cond, sm=4096×5120`) | **1.162 s** | 1.151 s | **1.096 s** | 0.045 s | 28.19 dB | 0.9975 |
| JAX | Ulysses FP8 + BF16-QK (`fo1 + no_lp, sm=4096×5120`) | 1.007 s | 0.996 s | 0.941 s | 0.045 s | 24.15 dB | 0.9945 |
| JAX | Ulysses FP8 + BF16-QK (`fo1 + no_lp + cond, sm=4096×5120`) | **1.004 s** | 0.993 s | **0.937 s** | 0.046 s | 20.07 dB | 0.9901 |
| JAX | Ulysses FP8 base (`bkv=4096`) | 1.015 s | 1.005 s | 0.950 s | 0.045 s | 16.77 dB | 0.9664 |
| JAX | Ulysses FP8 (`sm=4096×5120, bkvc=2560, hyb=2048×5120`) | **0.995 s** | 0.984 s | **0.928 s** | 0.046 s | 17.21 dB | 0.9688 |
| `torch_tpu` | TP8 SC pipe BF16 | 1.926 s | — | 1.828 s | — | — | — |
| `torch_tpu` | TP8 SC pipe FP8 | 1.841 s | — | 1.741 s | — | — | 0.9621 |
| `torch_tpu` | TP8 SC `q=2` BF16 | 1.502 s | — | 1.400 s | — | — | 0.9983 |
| `torch_tpu` | TP8 SC `q=2` FP8 | 1.455 s | — | 1.359 s | — | — | 0.9668 |
| `torch_tpu` | Ulysses BF16 base (`bkv=4096`) | 1.213 s | 1.196 s | 1.107 s | 0.077 s | 21.07 dB | 0.9937 |
| `torch_tpu` | Ulysses BF16 (`fo1 + no_lp, sm=4096×5120`) | 1.168 s | 1.151 s | 1.069 s | 0.068 s | 25.39 dB | 0.9980 |
| `torch_tpu` | Ulysses BF16 (`fo1 + no_lp + cond, sm=4096×5120`) | **1.166 s** | 1.146 s | **1.069 s** | 0.066 s | 26.74 dB | 0.9986 |
| `torch_tpu` | Ulysses FP8 + BF16-QK (`fo1 + no_lp, sm=4096×5120`) | **1.040 s** | 1.023 s | **0.941 s** | 0.070 s | 19.76 dB | 0.9859 |
| `torch_tpu` | Ulysses FP8 base (`bkv=4096`) | 1.048 s | 1.032 s | 0.951 s | 0.068 s | 16.47 dB | 0.9585 |
| `torch_tpu` | Ulysses FP8 (`sm=4096×5120, bkvc=2560, hyb=2048×5120`) | **1.035 s** | 1.018 s | **0.936 s** | 0.069 s | 16.76 dB | 0.9669 |

- **2K vs 4K settings**: at `2048×2048`, disable SparseCore collective offload (`no-SC`) and use `k=1` (saves `~9 ms` on JAX FP8). At 4K, use `k=2` (on JAX `4736×3552` FP8, `k=1` hit an XLA compiler error on `libtpu 0.0.55`).
- **`DT_TT_FP8_JAX_OP=1` (default since 2026-12-31; set `0` to opt out)**: routes `torch_tpu` W8A8 FP8 linears through direct `lax.dot_general` (`0.304 -> 0.265 s` at 2K, `den 0.266 -> 0.226 s`), covering `TpuFastLinear` (H3, H3-Image, `torchtpu_qwen21.py`), `text_bucket_tt.py`, `moss_image/torch_dit.py`, and `omnivae/torch_dit.py` (with `aot_dit.py` also hashing `models/*/torch_dit.py`; LTX-2.3 and MOVA already used `jax_op`). On a 1-device `v7x-8` compiled 10-op loop (`M=2048, K=4096, N=4096`, `libtpu 0.0.55`, 2026-12-31) across `TpuFastLinear` / `moss_image` / `omnivae`: `torch-tpu 0.2.0` (`torch 2.14.1+cpu`, `jax 0.12.1`) dropped `97.9–98.5 -> 66.4–66.8 us` (`698–702 -> 1028–1035 TFLOPS`, `~1.47×`; unset `67.3–68.7 us`) at `medium` and `98.0–99.1 -> 67.3–67.6 us` (`694–701 -> 1017–1022 TFLOPS`) at `highest`; `torch-tpu 0.3.0` (`torch 2.13.0+cpu`, `jax 0.11.2`, `libtpu 0.0.55` via `TPU_LIBRARY_PATH`) dropped `98.8–105.4 -> 67.6–69.4 us` (`652–696 -> 990–1016 TFLOPS`; unset `67.8–68.6 us`) at `medium` and `97.8–99.2 -> 69.6–69.9 us` (`693–703 -> 983–988 TFLOPS`) at `highest`. All cases had `nan=0`, `eager_vs_comp=0.0` (vs `1.953e-3` with `0`), and `cos=0.999989` (`TpuFastLinear`/`moss_image`, `max_abs=3.906e-3`) / `0.999984` (`omnivae`, `max_abs=4.700e-3`). Standalone fresh-process `AotBlocks` (`DT_AOT_PERSIST`) checks on `v7x-8` (`torch-tpu 0.2.0`, `DT_TT_FP8_JAX_OP` unset) also confirmed self-registration, `serializable=True`, and bit-identical reload (`max_abs=0.0`) for all three classes.
- **4K `no_lp` & `cond` notes**: in the standalone `v7x-8` kernel microbenchmark, `DT_SPLASH_STATIC_M_FIXED_ONLY=1` + `sm=4096×5120` + `DT_SPLASH_SM_LLO=no_lp` measured `0.696 ms` vs `0.769 ms` (`2048×4096`, `fo=0`, `base`, `-9.5%`) and `0.739 ms` (`2048×5120`, `fo=0`, `base`). The 2026-12-31 E2E `no_lp` rows above use `bkvc=5120`, `hyb=2048×5120`, `DT_SPLASH_MAX_PAD=128` (`31/50` `static_m`; all `torch_tpu` runs had `DT_AOT_PERSIST` enabled with `serializable=True`). Warm-run E2E ranges: JAX (runs 0–2 after `--warmup`) BF16 `1.166–1.171 s` (`+cond` `1.162–1.169 s`), FP8 + BF16-QK `1.007–1.015 s` (`+cond` `1.004–1.012 s`; skip `cond` for higher PSNR, `24.15` vs `20.07 dB`); `torch_tpu` (runs 1–2) BF16 `1.168–1.170 s` (`+cond` `1.166–1.166 s`), FP8 + BF16-QK `1.040–1.045 s`. On JAX FP8 + QK-FP8, skip `cond` (`0.996 s`, `den 0.929 s`). The earlier 2026-12-25 `torch_tpu` `4736×3552` Ulysses BF16 run measured `1.208 s` (`pipeline 1.191 s`, `den 1.108 s`, `vae 0.069 s`).

```bash
# Unlike the video launchers, run_h3_image_*.sh do not set the full v7x-8 SparseCore/LHS
# LIBTPU_INIT_ARGS (and run_h3_image_jax.sh adds scoped_vmem_limit_kib=65536), so pass them
# explicitly (matching scripts/run_h3_jax.sh and scripts/run_h3_torchtpu.sh, no scoped_vmem_limit_kib):
FLAGS_JAX="--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true --xla_tpu_enable_async_all_to_all=true --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_dense_all_to_all=true --xla_tpu_enable_concurrent_sparse_core_offloading=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_scheduler_using_real_cost_model=true --xla_tpu_use_aggressive_scheduling=true --xla_tpu_enable_scheduler_memory_pressure_tracking=true"
FLAGS_TT="--slicebuilder_use_insecure_grpc=true --xla_tpu_spmd_rng_bit_generator_unsafe=true --xla_tpu_enable_dot_strength_reduction=true $FLAGS_JAX"

# JAX 4K Ulysses 8 FP8 + QK-FP8 (0.995 s)
LIBTPU_INIT_ARGS="$FLAGS_JAX" \
  DT_SPLASH_KV_MASK_LAST_ONLY=1 DT_JAX_QSLAB=2 DT_JAX_QSLAB_ALIGN=128 \
  DT_SPLASH_SM_BQ=4096 DT_SPLASH_SM_BKV=5120 DT_SPLASH_SM_BKVC=2560 DT_SPLASH_MAX_PAD=128 \
  bash scripts/run_h3_image_jax.sh --size 4736x3552 --pad-sequence-to 128 \
  --block-q 2048 --block-kv 5120 --ulysses --fp8 --qk-fp8 --runs 3

# JAX 4K Ulysses 8 BF16 (1.162 s; add --fp8 for 1.004 s BF16-QK, or drop cond for 1.166 / 1.007 s)
LIBTPU_INIT_ARGS="$FLAGS_JAX" \
  DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 \
  DT_SPLASH_KV_MASK_LAST_ONLY=1 DT_JAX_QSLAB=2 DT_JAX_QSLAB_ALIGN=128 \
  DT_SPLASH_STATIC_M_FIXED_ONLY=1 DT_SPLASH_SM_LLO=no_lp DT_SPLASH_FIXED_ONLY=cond \
  DT_SPLASH_SM_BQ=4096 DT_SPLASH_SM_BKV=5120 DT_SPLASH_SM_BKVC=5120 DT_SPLASH_MAX_PAD=128 \
  bash scripts/run_h3_image_jax.sh --size 4736x3552 --pad-sequence-to 128 \
  --block-q 2048 --block-kv 5120 --ulysses --runs 3

# torch_tpu 4K Ulysses 8 BF16 (1.166 s; keep DT_AOT_PERSIST non-empty;
# drop DT_SPLASH_FIXED_ONLY/DT_SPLASH_COND_KVLEN and add --fp8 for 1.040 s BF16-QK;
# DT_SEGMOD_QSLAB_SIZES=8320,8192 is specific to seq_pad=16512 — omit for arbitrary prompts)
LIBTPU_INIT_ARGS="$FLAGS_TT" TORCH_TPU_TOPOLOGY="2,2,1,2" \
  DT_SPLASH_KV_MASK_LAST_ONLY=1 DT_SPLASH_SPLIT_Q_TAIL=1 \
  DT_SEGMOD_QSLAB=2 DT_SEGMOD_QSLAB_ALIGN=128 DT_TT_IMG_PAD=128 DT_SEGMOD_QSLAB_SIZES=8320,8192 \
  DT_SLAB_CARRY=1 DT_TT_ULY_Q1_BAR=1 DT_TT_ULY_S0_BAR=1 \
  DT_OURS_BQ=2048 DT_OURS_BKV=5120 DT_OURS_KV_BKV=5120 \
  DT_SPLASH_STATIC_M_FIXED_ONLY=1 DT_SPLASH_SM_LLO=no_lp \
  DT_SPLASH_FIXED_ONLY=cond DT_SPLASH_COND_KVLEN=1 \
  DT_SPLASH_SM_BQ=4096 DT_SPLASH_SM_BKV=5120 DT_SPLASH_SM_BKVC=5120 DT_SPLASH_MAX_PAD=128 \
  bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 --aot-group 25 --ulysses --runs 3

# torch_tpu 4K Ulysses 8 FP8 + QK-FP8 (1.035 s; omit DT_SEGMOD_QSLAB_SIZES=8320,8192 for arbitrary prompts)
LIBTPU_INIT_ARGS="$FLAGS_TT" TORCH_TPU_TOPOLOGY="2,2,1,2" DT_TT_FP8_JAX_OP=1 \
  DT_SPLASH_KV_MASK_LAST_ONLY=1 DT_SPLASH_SPLIT_Q_TAIL=1 \
  DT_SEGMOD_QSLAB=2 DT_SEGMOD_QSLAB_ALIGN=128 DT_TT_IMG_PAD=128 DT_SEGMOD_QSLAB_SIZES=8320,8192 \
  DT_SLAB_CARRY=1 DT_TT_ULY_Q1_BAR=1 DT_TT_ULY_S0_BAR=1 \
  DT_OURS_BQ=2048 DT_OURS_BKV=5120 DT_OURS_KV_BKV=5120 \
  DT_SPLASH_SM_BQ=4096 DT_SPLASH_SM_BKV=5120 DT_SPLASH_SM_BKVC=2560 DT_SPLASH_MAX_PAD=128 \
  bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 --aot-group 25 --ulysses --fp8 --qk-fp8 --runs 3
```

---

## 6. `MOSS-Image` (50-Step CFG 3 & 8-Step DMD) on TPU `v7x-8` vs. `v6e-4` & GPU / `MOSS-Image` 性能对比

`MOSS-Image` (`OpenMOSS-Team/MOSS-Image-Base`, 5B 42-layer DiT with 24 heads × 128 dim, `Qwen3.5-9B` hybrid Gated-DeltaNet + full-attention text encoder, and `AutoencoderKLFlux2` VAE) runs on a 2D `("cfg", "tensor")` mesh where the two CFG branches execute side-by-side (`cfg=2`, skipping layer 22 in the unconditional branch via `jnp.where`/`torch.where`), the FFN `ffn_up_gate` is split into separate `ffn_up` and `ffn_gate` linears to eliminate inter-chip collective-permutes, Splash attention uses a single masked loop (`kv_mask_all=True`) for `seq > 8192` (`2048×2048`), and the VAE decoder runs as a native NHWC JAX program (`jax_vae.py`, `9.44 ms` in `fp32` / `8.01 ms` in `bf16` at `1024×1024` across 8 devices vs `122.58 ms` traced through `torchax`).

| Workload / Mode | 1 Device (`v7x` / `v6e`) | 2 Devices (`v7x` / `v6e`) | 4 Devices (`v7x-4` / `v6e-4`) | **8 Devices (`v7x-8` / `v6e-8`)** | GPU Reference | Stage Breakdown on `v7x-8` (`text + denoise + decode`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1024×1024` (50 steps, CFG 3, `--dit torchax`)** | **`9.97 s`** / `13.0 s` | **`4.96 s`** / `5.64 s` | **`2.87 s`** / `4.03 s` | **`2.68 s`** / `2.56 s` | `17.1 s` (H100 diffusers) | `0.021 s + 2.66 s (53.1 ms/step) + 0.02 s` |
| **`1024×1024` (50 steps, CFG 3, `--dit jax`)** | — | — | **`2.70 s`** / `3.96 s` | **`2.58 s`** (cold `27.8 s`) | `17.1 s` (H100 diffusers) | `0.021 s + 2.57 s (51.4 ms/step) + 0.02 s` |
| **`2048×2048` (50 steps, CFG 3, `--dit torchax`)** | **`63.0 s`** / `82.2 s` | **`31.3 s`** / — | **`16.36 s`** / `24.9 s` | **`12.84 s`** / `13.8 s` | `≈139 s` (RTX 5090 DiT only) | `0.021 s + 12.79 s (255.8 ms/step) + 0.05 s` |
| **`2048×2048` (50 steps, CFG 3, `--dit jax`)** | — | — | **`16.24 s`** / `24.48 s` | **`12.74 s`** (cold `42.5 s`) | `≈139 s` (RTX 5090 DiT only) | `0.021 s + 12.69 s (253.8 ms/step) + 0.05 s` |
| **8-Step DMD (`--dmd`, `1024×1024`, no CFG)** | — | — | **`0.61 s`** / `0.48 s` | **`0.38 s`** / `0.46 s` | — | `0.021 s + 0.36 s (45.0 ms/step, tensor=8) + 0.02 s` |
| **8-Step DMD (`--dmd`, `2048×2048`, no CFG)** | — | — | **`2.82 s`** / — | **`1.58 s`** (cold `54.3 s`) | — | `0.021 s + 1.54 s (192.5 ms/step, tensor=8) + 0.05 s` |
| **Resident Serving (`--requests`, `1024×1024`, `--replicas 1`)** | — | — | **`2.89 s`/req** / `4.05 s`/req | **`2.71 s`/req** / `2.43 s`/req | — | `0.03 s text + 2.66 s denoise + 0.02 s decode` (fresh prompt) |
| **Resident Serving (`--requests`, `1024×1024`, `--replicas 2`)** | — | — | **`2.50 s`/img** / `2.85 s`/img | **`1.52 s`/img** (`3.04 s` / batch of 2) | — | Two 4-device (`cfg=2 × tensor=2`) replicas overlapped |
| **Resident Serving (`--requests`, `1024×1024`, `--replicas 4`)** | — | — | — | **`1.28 s`/img** / `1.46 s`/img | — | Four 2-device (`cfg=2 × tensor=1`) replicas (`5.12 s` / batch of 4) |

---

## 7. `torch_tpu` Warm-Start Persistence (`DT_AOT_PERSIST`) on `v7x-8` / 跨进程编译产物持久化与压缩

Measured on `v7x-8` (`torch_tpu 0.2.0`, `libtpu 0.0.52`, fresh OS processes with `/dev/shm/torch_tpu_cache` wiped between runs) using `b9a487b` (`DT_FIXED_TSLOTS=1` + pure-torch Pallas `register_fake`) and `DT_AOT_PERSIST=<dir>` (`0c9d592`, `3dcddf3`, `d6a4afa`), where `aot_compile` + `save_compiled_function` / `load_compiled_function` skips TorchDynamo and AOTAutograd tracing entirely:

| Workload (`v7x-8`, 8 ranks, `DT_SPMD_SAFE=1`) | Cold Compile + Save (`run 0` / `run 1`) | Warm Tier-3 Only (`DT_AOT_PERSIST=OFF`, `run 0` / `run 1`) | **Warm Saved Programs (`DT_AOT_PERSIST=ON`, `run 0` / `run 1`)** | Cross-Process Pixel Check |
| :--- | :---: | :---: | :---: | :---: |
| **`MiniMax-H3` Pika `t2va` (`480×832×121`, 6 steps)** | `35.4 s` / `6.0 s` | `17.0 s` / `4.7 s` | **`6.1 s` / `4.7 s`** (`-10.9 s` / **`2.79×`** faster `run 0`) | **`max\|d\| = 0`** (`sha_eq = True`) |
| **`MiniMax-H3-Image` `2048×2048` (6 steps)** | `40.4 s` / `0.614 s` | `14.6 s` (`denoise 6.69 s`) / `0.613 s` | **`6.74 s`** (`denoise` **`1.29 s`**, **`5.2×`** faster) / `0.610 s` | **`max\|d\| = 0`** (`exact = True`) |
| **`MiniMax-H3-Image` `4736×3552` (6 steps)** | `36.7 s` / `2.365 s` | `27.1 s` (`denoise 8.17 s`) / `2.337 s` | **`18.9 s`** (`denoise` **`2.98 s`**, `+0.77 s` vs `run 1`) / `2.344 s` | **`max\|d\| = 0`** (`exact = True`) |

- **Storage & compression notes (`dedup_stats.py`)**:
  - Sharing one `rank 0` archive across all 8 ranks (`3dcddf3`) cuts `DT_AOT_PERSIST` disk usage by **8×** immediately (`H3 t2va` `829.3 MiB -> 105.5 MiB`; `H3-Image 2K+4K` `2,645.7 MiB -> 330.7 MiB`).
  - Because `save_compiled_function` embeds uncompressed PJRT executable bytes inside a Python pickle, plain `zstd -3` (4 MiB window) only achieves `~4.4×`, whereas **`zstd -3 --long=27`** (128 MiB window) compresses single rank-0 files by **`16×–25×`** (`330.7 MiB -> 13.4 MiB` on `H3-Image 2K+4K`) and **FastCDC `1 KiB` + `zstd --long=27`** compresses cross-shape archives down to **`9.76 MiB`** (`33.9×` on rank-0; `164.9×–329.5×` if per-rank copies were stored).

---

## 8. `MAGI-2-preview` (113.93B Multi-Head Latent MoE + 1080p Refiner) on TPU `v7x-8` / `MAGI-2-preview` 端到端优化台账

Full end-to-end 4-phase optimization of Sand.ai **MAGI-2-preview** (113.93B / 5.95B active Stage 1 Multi-Head Latent MoE DiT with 4-stream mHC + Attention Sink, 6.72B 30-layer Stage 2 1080p Refiner, Qwen3.5-27B text encoder, Wan2.2-TI2V-5B I2V encoder, TurboVAED video decoder, and AutoencoderOobleck stereo audio VAE) across **Native JAX**, **torchax**, and **torch_tpu** on TPU `v7x-8` (`jax 0.12.0.1`, `torch_tpu`, `libtpu 0.0.52`, `94.74 GiB` HBM per logical device).

### 8.1 Stage-by-Stage Optimization Ledger (Phases 1–4)

| Phase / Commit | Stage & Target | Baseline (`v7x-8`) | Optimized (`v7x-8`) | Speedup | Parity / QA Verification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 1** (`dc341a0`) | Stage 0a `Wan2_2_VAEEncoder` (`@jax.jit`) | `70.41 s` cold / `12.58 s` warm eager | **`13.67 s`** cold / **`0.29 s`** cache hit / **`22.7 ms`** warm | **`554×`** warm | `rel_l2 = 1.48e-3` (lossless) |
| **Phase 1** (`dc341a0`) | Stage 0b `Qwen3.5-27B` `--uncond-cache` (default ON) | `20.80 s` per request | **`1.62 ms`** disk cache hit | **`12,840×`** | `max\|d\| = 0.0` (bit-exact) |
| **Phase 1** (`dc341a0`) | Stage 3a `TurboVAED` 8-chip `decode_sharded` (`540p`, 125f) | `1.29 s` warm (1-chip) | **`0.72 s`** warm (8-chip chunk-parallel) | **`1.80×`** | **`identical=True`, `max\|d\|=0`, `PSNR=∞`** |
| **Phase 1** (`dc341a0`) | Stage 3a `TurboVAED` 8-chip `decode_sharded` (`1080p`, 249f) | `11.97 s` warm (1-chip) | **`3.88 s`** warm (8-chip chunk-parallel) | **`3.09×`** | **`identical=True`, `max\|d\|=0`, `PSNR=∞`** |
| **Phase 2** (`e900499`) | Stage 2 `1080p` Refiner (`CP=8`, GQA+W-coal+tail Pallas BF16) | `87.35 s/step` (`437 s` / 5 steps) | **`10.69 s/step`** (`53.97 s` / 5 steps) | **`8.17×`** | 1-step `cos = 0.999998` |
| **Phase 2** (`e900499`) | Stage 2 `1080p` Refiner (**default `DP=2 × CP=4` CFG-parallel BF16**) | `87.35 s/step` (`437 s` / 5 steps) | **`10.56 s/step`** (`53.38 s` / 5 steps) | **`8.27×`** | 1-step `cos = 0.999999`; 5-step vs CP=8 `cos = 0.999985` |
| **Phase 2** (`e900499`) | Stage 2 `1080p` Refiner (opt-in `--refiner-qk-fp8`) | `87.35 s/step` | **`10.15 s/step`** (`50.75 s` / 5 steps warm) | **`8.61×`** | 5-step vs BF16 `cos = 0.998875` |
| **Phase 3** (`53b5c95`) | Stage 1 `540p` 100-step I2V `--lossy` (Audio+Video TeaCache `0.30` + late-step half-seq `cond-only` CFG skip `after=0.65`) | `318–338 s` lossless (`3.18–3.38 s/step`) | **`129.76 s`** (`1.266 s/step` eff.; `29` full + `17` cond-only @ `1.97 s` + `54` cached); warm E2E **`181.23 s`** | **`2.51×–2.61×`** | Case 2 Barista QA vs lossless: Video **`PSNR = 22.62 dB`** (`mean\|d\|=7.60/255`), Dialogue Audio **`-23.1 vs -23.5 dBFS`**, 50 ms speech envelope **corr `0.9793`** |
| **Phase 4** (`ffc4f17`) | Native JAX Resident Server (`jax_server.py`, `--requests` JSONL) | Cold reload per request (`33–320 s` startup + re-JIT) | **All 4 models BF16 resident in `41.80 GiB / 94.74 GiB` HBM/chip** (`33.65 s` warm startup once); req #2 zero-reload via `bind_sample_lens` (`s3v=0.19 s`, `s3a=0.04 s`) | **`316×` s3v / `363×` s3a** warm; **0 s** reload | Verified 2 distinct prompt lengths (`cafe` + `fox`) with zero extra HBM weight copies |
| **Phase 4** (`ffc4f17`) | `torch_tpu` E2E (`run_magi2_torchtpu.sh --prompt --enhance --decode-mp4`) + shared rank-0 `DT_AOT_PERSIST` (`272p FP8`) | `32.57 s` cold compile / `9.18 s` warm Inductor+XLA; manual 3-step CLI | **`1.45 s`** compile via `DT_AOT_PERSIST` (`178 MiB` rank-0 bins: `mm 35M`, `moe 141M`, `post 2.7M`); **`0.717 s/step`** denoise + full MP4 mux | **`22.5×`** vs cold / **`6.3×`** vs warm Inductor+XLA | Identical cross-process latent stats (`video std=1.9196`, `audio std=0.6711`) |
| **Phase 5** (Round 2) | Stage 1 Multi-Head MoE head-loop unroll (`DT_MAGI2_UNROLL_HEADS=1`, default ON) + default `DT_MAGI2_FP8_MODE=w8a16` (`540p`, `S=119,808`) | `3.213 s/step` BF16 / `3.231 s/step` FP8 `w8a8_fp32` | **`2.805 s/step` BF16** (`+14.5%` lossless) / **`2.789 s/step` FP8 `w8a16`** (`42.82 GiB` HBM, `-25 GiB`) | **`1.145×` lossless** / **`1.152×` FP8** | BF16 unroll **`cos=1.000000`, `rel_l2=0.0000`** (bit-exact); FP8 `w8a16` best parity (`video 0.9663`, `audio 0.9727`) |
| **Phase 5** (Round 2) | Stage 1 `540p` 100-step `--lossy --sparse-window 6` (temporal block-sparse Splash+Sink `45.6%` density) across **Native JAX / `torchax` / `torch_tpu`** | `321 s` lossless (`JAX`) / `373 s` (`torchax`) / `355 s` (`torch_tpu`) | **JAX warm `106.28 s`** (`1.063 s/step`, `42.82 GiB` FP8) / **`torchax` warm `106.75 s`** (`1.068 s/step`, `0.4%` vs JAX!) / **`torch_tpu` warm `140.05 s`** (`5.29 s` AOT load) | **`3.02×` JAX / `3.49×` torchax / `2.53×` torch_tpu** | Visual 5-frame QA passed across all 3 backends; JAX `fp8_sw6 vs bf16_sw6` PSNR `25.37 dB` (`frame 0 = 46.78 dB`) |
| **Phase 5** (Round 2) | Stage 2 `1080p` Refiner `--refiner-radius 1,2,2` (75 vs 125 blocks) + **native `torch_tpu` Stage 2 Refiner** (`6.72B`, `DP=2×CP=4`, `DT_AOT_PERSIST`) | JAX `10.37 s/step` (`r=2,2,2`); `torch_tpu` had no Stage 2 Refiner | **JAX `r=1,2,2`: `8.51 s/step`** (`1.22×`, `cos=0.9973`); **Native `torch_tpu` `r=2,2,2`: `11.10 s/step`** (`57.10 s` warm / 5 steps, `1.6 s` AOT load) & **`r=1,2,2`: `9.00 s/step`** (`cos=0.9970`) | **`1.22×–1.23×`** (`r=1,2,2`); `torch_tpu` within `6.5%` of JAX | CPU FP32 `torch_refiner_dit` vs `jax_refiner_dit` `cos=1.000000000` (`max\|d\|=1.13e-6`); TPU zero anomalies |
| **Phase 6** (Route D3) | **`torch_tpu` Stage 1 `540p` speedup**: fused async Q/K/V Ulysses `all_to_all` overlapped w/ `linear_g`, double-buffered async EP (`G=1` default) + bitcast-packed `[idx\|probs]` overlapped w/ `shared_expert` & `ms_shared_expert`, pre-transposed BF16 MoE dense linears (`144` layers), aligned `LIBTPU_INIT_ARGS` (`dvfs_p_state=7` + LHS + async collective fusion + TC overlap) | `3.331 s/step` BF16 / `3.248 s/step` FP8 / `140.05 s` `--lossy --sparse-window 6` | **`2.781 s/step` BF16** (`22.1 s` cold compile) / **`2.772 s/step` FP8** (`24.2 s` cold; `2.769 s/step` `G=12`) — **beats Native JAX!** — **`115.47 s`** 100-step `--lossy --sparse-window 6` (`3.59 s` warm AOT load across 9 `.bin`s; `162.65 s` cold) | **`1.17×–1.20×` lossless**; **`1.21×` vs old TT / `3.07×` vs lossless** | CPU FP32 17/17 exact (`1.19e-7–4.17e-7`); 1-step BF16 parity vs JAX (`video rel_l2=2.18e-2, audio 2.64e-2`); cold vs warm **`cos=1.000000, max\|d\|=0.0`**; crisp 5-frame QA strip & `-24.9 dBFS` audio passed |
| **Phase 7** (Route E3b) | **`torch_tpu` `< 100 s` Stage 1 + `torchax` Stage 2 `1080p` Refiner parity**: `v7x` sparse Splash+Sink tile `1024×1024×512 -> 2048×2048×2048` (`resolve_magi2_sparse_blocks`, preserves `1024×1024×512` on `v6e`), pre-transposed `108` `m=1` attention linears (`252` total), 100% TPU-resident `FlowUniPC` + TeaCache + pre-warmed AOT runners; new **`torchax_refiner_dit.py`** (`--refiner-backend torchax`, `DP=2×CP=4`, `lax.scan` over layers `2..27`) + 10-flag `LIBTPU_INIT_ARGS` in `run_magi2_torchax.sh` | `torch_tpu` `2.772 s` dense / `2.778 s` sparse / `115.47 s` 100-step `--lossy --sparse-window 6`; `torchax` had no Stage 2 Refiner | **`torch_tpu` `2.659 s/step` dense / `2.431 s/step` sparse (`-347 ms/step`) -> `96.74 s`** (`0.967 s/step` eff., `2.80 s` warm `.bin` load, `full 2.660 s / full_sp 2.429 s / cond_sp 1.356 s / cache 0.001 s`, beats prior JAX `106.28 s`!); **`torchax` Stage 2 `1080p` Refiner: `10.71 s/step` BF16 `r=2,2,2` & `8.44 s/step` `--refiner-qk-fp8 --refiner-radius 1,2,2`** (beats JAX `8.51 s/step`!) | **`1.194×` (`-18.73 s`) vs Phase 6 TT** (`3.67×` vs lossless); `torchax` Refiner **parity / `1.01×` vs JAX** | CPU FP32 `FlowUniPC` `< 5e-6`, pretranspose `0.00`, `torchax_refiner` `cos=1.00000000` (`max\|d\|=0.0`); TPU Stage 1 `PSNR=18.18 dB` vs lossless BF16 (`-59.7 dBFS` WAV); TPU Stage 2 `torchax` BF16 **`cos=0.999983`**, fast **`PSNR=27.70 dB`** vs JAX 1080p BF16 (`nan=0`); both 5-frame QA strips crisp |

### 8.2 Three-Backend Stage 1 + Stage 2 Performance Summary (`v7x-8`, 10 s Audio+Video, CFG=2)

| Configuration (`v7x-8`) | Native JAX | `torchax` | `torch_tpu` (`8-rank`, `spmd_safe`) |
| :--- | :---: | :---: | :---: |
| Stage 1 `272p BF16` (`S=29,664`) | `0.960 s/step` | `0.960 s/step` | **`0.923 s/step`** |
| Stage 1 `272p FP8` | — | `0.963 s/step` | **`0.717–0.829 s/step`** (`1.45 s` warm `DT_AOT_PERSIST` compile) |
| Stage 1 `540p BF16` (`S=115k–120k`, lossless, default unrolled MoE) | **`2.805 s/step`** (`67.8 GiB` peak) | **`3.089 s/step`** (`1.21×` vs `3.728 s` pre-flag refresh, `52.1 GiB` HBM) | **`2.781 s/step`** (`1.20×` vs v1, `22.1 s` cold compile) |
| Stage 1 `540p FP8` (`w8a16` default, lossless) | **`2.789 s/step`** (`42.8 GiB` HBM, `-25 GiB`) | **`3.089 s/step`** (`1.21×` vs `3.745 s`, **`31.2 GiB`** HBM) | **`2.659 s/step`** (`252` pre-transposed linears, `22.7 s` cold; `rel_l2=1.97e-2` vs JAX) |
| Stage 1 `540p --lossy` / `--lossy --sparse-window 6` (100 steps warm) | **`106.28 s`** (`1.063 s/step` eff., **`3.02×`**, FP8 `42.8 GiB`; `112.61 s` warm `run 2/2` on `fox` `S=115.7k`) | **`106.75 s`** (`1.068 s/step` eff., **`3.49×`**; `113.06 s` warm `run 2/2` `31.2 GiB` HBM, `0.4%` vs JAX) | **`96.74 s`** (`0.967 s/step` eff., **`3.67×`**, `2.80 s` warm AOT load; `full_sp 2.429 s` w/ `2048³` Splash, `cond_sp 1.356 s`, `cache 0.001 s`) |
| Stage 2 `1080p` Refiner (`6.72B`, 5 steps, `DP=2×CP=4`, `r=2,2,2`) | **`10.56 s/step` BF16** / **`10.15–10.37 s/step` `--refiner-qk-fp8`** | **`10.71 s/step` BF16** (`5.45 s` load, **`cos=0.999983`** vs JAX, `nan=0`) | **`11.10 s/step`** (`57.10 s` warm / 5 steps, `qk_fp8`, `DT_AOT_PERSIST`) |
| Stage 2 `1080p` Refiner (`--refiner-qk-fp8 --refiner-radius 1,2,2`) | **`8.51 s/step`** (`~42.5 s` warm, `cos=0.9973`) | **`8.44 s/step`** (`42.2 s` warm, **`PSNR=27.70 dB`** vs JAX BF16, `nan=0`) | **`9.00 s/step`** (`~46 s` warm, `cos=0.9970`) |

### 8.3 Key Engineering Decisions & Data-Driven Drops / 关键工程决策与实测否决项

- **Stage 2 Refiner Kernel (`jax_refiner_dit.py`)**: Micro-profiling proved legacy `_masked_pallas_block_grid_attention` accounted for **88.5%** (`41.48 s/pass`) of total Refiner time while Dense MatMuls took only `0.51 s/pass` and CP=8 all-to-all took `0.53 s/pass`. Fusing all 4 GQA query heads per KV head (`bq=512`), coalescing 5 contiguous W-blocks per DMA (`bkv=640` via `pl.Element`), keeping tail KV resident in VMEM, adding a dedicated `bkv=1024` tail-Q kernel (`32×` fewer grid steps), and running CFG branches in parallel (`DP=2 × CP=4`) delivered **`8.27×` lossless** speedup (`87.35 -> 10.56 s/step`).
- **Stage 1 Zero-HBM Multi-Length Compilation (`bind_sample_lens`)**: Because MAGI-2 Stage 1 attention has no text pad mask (injecting zero-padded text tokens would corrupt attention), we added `core_fn.bind_sample_lens(sample_lens)` sharing the single resident 113.93B packed parameter state with **zero extra HBM** — powering both Phase 3b half-sequence `cond-only` CFG skip (`1.97 s/step`) and Phase 4 resident multi-request serving (`41.80 GiB` HBM total for all 4 models in BF16).
- **`torch_tpu` `DT_AOT_PERSIST` Closure Hygiene (`torchtpu_magi2.py`)**: Hoisting `_top_run_mm_layer`, `_top_run_moe_layer`, `_top_run_group`, and `_top_run_post` to module top-level (avoiding closures over `self.hooks` / `torch._C._DispatchModule`) enabled clean single-copy rank-0 `.bin` serialization (`178 MiB` total for all 8 ranks), reducing warm cross-process compile from `32.57 s` cold (`9.18 s` warm Inductor/XLA) down to **`1.45 s`** (`3.59 s` for all 9 dense + sparse + cond-only `540p` `.bin` graphs).
- **Intentionally Rejected Optimizations (Measured, Not Worth Keeping)**:
  1. **Refiner Dense MatMul FP8**: Dense MatMuls are only `0.51 s/pass` (`1.1%` of Refiner); FP8 gave `1.03×` total gain -> skipped to preserve lossless BF16.
  2. **Stage 1 Splash Attention `qk_fp8`**: Measured `0.705 s/step` (`8.81 ms/layer`) vs `0.682 s/step` (`8.52 ms/layer`) in BF16 on MHA (`Hq=Hkv=24`) due to Q/K cast overhead -> dropped; kept lossless BF16 Splash (with redundant `jnp.repeat` removed).
  3. **Stage 1 Dense/Attn/Shared `GroupedLinear` FP8**: Measured `0.077 s/step` vs `0.096 s/step` BF16 (only `19 ms/step`, `0.6%`) -> kept lossless BF16.
  4. **Stage 1 `moe_mode=ep` (`ragged_all_to_all`)**: Real-weight 540p 4-step benchmark measured **`4.92 s/step`** vs **`3.45 s/step`** for `moe_mode=ag` (`1.42×` slower on 8-chip ICI due to variable-length routing imbalance + metadata sync) -> kept `ag` as default.
  5. **Stage 1 `torch_tpu` fused multi-head `moe_local_group` `jax_op`**: Measured `3.112 s/step` (`G=12`) / `3.201 s/step` (`G=4`) vs **`2.769–2.772 s/step`** for per-head `moe_local_head` (`+109 ms/step` slower) because 3D inner-axis gathers `x_g[tok_ids, hi, :]` degraded DMA coalescing and a single opaque 12-head `jax_op` prevented XLA's latency-hiding scheduler from pipelining collectives across heads -> dropped; kept per-head `moe_local_head` with `G=1` double-buffered async EP (`2.772 s/step`, `24.2 s` cold compile vs `111.8 s` for `G=12`, and `12×` smaller EP buffer HBM).

---

## 9. `VideoGym-LTX-2.3` (22B Audio-Video DiT) on TPU `v7x-8` / `VideoGym-LTX-2.3` 在 `v7x-8` 上的优化台账

Verified on `v7x-8` (`jax 0.12.0.1`, `diffusers 0.42.0.dev0`, `libtpu 0.0.52`, `94.74 GiB` HBM/device) against the `v6e-8` handoff baseline (`3aa98c9`: `15.03 s` E2E, `481 ms/fwd`, native JAX video decoder) at official model-card settings (`768×512×129 @ 24 fps`, `5.33 s` clip, 30 Euler steps, 4 CFG/STG/Modality rows, `maze_canvas.png`).

### 9.1 Single-Forward DiT Sweep (`rows=4`, `6,528` video + `134` audio + `1,024` text tokens)

| Configuration (`v7x-8` vs `v6e-8`) | Mean / Min (ms/fwd) | DiT HBM | xplane 2-fwd Breakdown (`overlap.py`) | Parity vs `1×8 BF16` |
| :--- | :---: | :---: | :--- | :--- |
| `v6e-8` baseline (`1×8, resident=20`, BF16) | `481.0` | `18.0 GiB` | compute `314`, AG `126` (`0` overlap), idle `35` | — |
| `v7x-8` `1×8, resident=48`, BF16 | **`250.6 / 249.3`** (`1.92×`) | `35.65 GiB` | `window 493: compute 446, comm 0, idle 47` | ref |
| `v7x-8` `2×4, resident=48`, BF16 | `254.8 / 253.4` | `35.64 GiB` | `window 500: compute 444, comm 2, idle 54` | `vid 7.66e-3, aud 1.51e-2` |
| **`v7x-8` `4×2` (`cfg=4, sp=2`), `resident=48`, BF16 (auto default)** | **`207.2 / 206.0`** (**`2.33×`**) | `35.63 GiB` | **`window 407: compute 390 (95.8% util), comm 9, idle 8`** | `vid 7.73e-3, aud 1.90e-2` |
| `v7x-8` `1×8, resident=48`, FP8-W8A8 | `228.9 / 226.4` (`2.10×`) | `18.44 GiB` | — | `vid 2.33e-2, aud 7.26e-2` |
| **`v7x-8` `4×2, resident=48`, FP8-W8A8 (`--fp8`)** | **`184.4 / 182.2`** (**`2.64×`**) | **`18.41 GiB`** | **`window 358: compute 333 (93.0% util), comm 9, idle 16`** | `vid 2.33e-2, aud 7.27e-2` |
| `v7x-8` `4×2, resident=48`, FP8 + `--qk-fp8` | `183.1 / 180.8` | `18.41 GiB` | `-1.3 ms` vs `--fp8` alone (negligible gain) | — |

- **8-virtual-device CPU FP32 exactness**: `1×8` (`vid_rel=2.21e-7`), `2×4` (`2.19e-7`), `4×2` (`2.80e-7`) all match single-device `jax_dit.forward` to FP32 machine epsilon.
- **Why `4×2` (`cfg=4, sp=2`) beats `1×8` by `21%` on `v7x-8` (`250.6 -> 206.0 ms/fwd`, 100% lossless)**:
  1. `mesh_utils.create_device_mesh((4, 2))` places `sp=2` across the **2 logical cores of the same physical `v7x` chip**, keeping all 240 collectives per forward (Ulysses `all_to_all` + `v2a` `pmax`/`psum`) **100% intra-chip** (zero inter-chip ICI during all 48 DiT blocks; `idle` drops `47 -> 8 ms`).
  2. Each core runs `B=1` row instead of `B=4`, cutting redundant audio-stream (`audio_attn1/2`, `audio_ff`, `v2a`) and text K/V projection (`attn2.to_k/v`) compute by **`4×`** (`compute` drops `223 -> 195 ms/fwd`).

### 9.2 Full 30-Step End-to-End Maze Pipeline (`768×512×129 @ 24 fps`, `5.33 s` video + audio)

| Configuration | Warm E2E (s) | Encode (s) | Denoise (30 steps) | Decode (s) | Peak HBM | Load (s) | 30-Step Maze QA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v6e-8` (`3aa98c9`, `1×8, res=20`, BF16) | `15.03` | `0.08` | `14.10` (`0.470/step`) | `0.84` | `27.6 GiB` | — | Maze solved |
| `v7x-8` `1×8, res=48`, BF16 (CPU `uint8` decode) | `8.79` (`1.71×`) | `0.04` | `7.37` (`0.246/step`) | `1.39` | `44.2 GiB` | `48.0` | Ref (`v7x` `1×8`) |
| `v7x-8` `4×2, res=48`, BF16 (CPU `uint8` decode) | `7.19` (`2.09×`) | `0.04` | `6.07` (`0.202/step`) | `1.08` | `44.2 GiB` | `50.7` | **`PSNR = 45.51 dB`** vs `1×8` |
| **`v7x-8` `4×2, res=48`, BF16 (Native JAX auto default, on-TPU `uint8` decode)** | **`6.60`** (**`2.28×`**) | `0.04` | **`6.06`** (`0.202/step`) | **`0.49`** | `44.2 GiB` | `48–51` | **Byte-exact MP4** (`209,797 B`) vs CPU `uint8`; **`45.51 dB`** vs `1×8` |
| **`v7x-8` `4×2, res=48`, `--fp8` (Native JAX, on-TPU FP8 + `uint8` decode)** | **`5.82`** (**`2.58×`**) | `0.04` | **`5.29`** (**`0.176/step`**) | **`0.49`** | **`27.0 GiB`** | **`44.3`** (`4.95×` vs `219 s` CPU quant) | **`PSNR = 40.00 dB`** vs `1×8`; visually indistinguishable maze solve; warm cache `run 0 = 29.64 s` |
| **`v7x-8` `4×2, res=48`, BF16 (`torchax`, `run_ltx2_torchax.sh`)** | **`7.04`** (**`2.13×`**) | `0.04` | **`6.51`** (`0.217/step`) | **`0.49`** | `44.2 GiB` | `50.0` (warm PVC) | **`PSNR = 45.64 dB`** vs JAX `4×2` (`45.47 dB` vs `1×8`); CPU FP32 `max\|d\|=2.68e-7` |
| **`v7x-8` `4×2, res=48`, `--fp8` (`torchax`, `run_ltx2_torchax.sh`)** | **`6.07`** (**`2.48×`**) | `0.04` | **`5.54`** (**`0.185/step`**, `+4.7%` vs JAX) | **`0.49`** | **`27.0 GiB`** | `50.0` | **`PSNR = 40.10 dB`** vs JAX BF16 (`38.26 dB` vs JAX FP8); exact maze solve |
| `v7x-8` `4×2` `torch_tpu` v1 (`0197b68`, BF16 / `--fp8`) | `21.41` / `11.81` denoise | Stage 0 cached | `0.650` / `0.295` s/step | `6.9` (proc) | — | `10.5–10.9` | `38.32 dB` / `36.71 dB` (baseline before v2 compile/pretranspose opt) |
| **`v7x-8` `4×2` `torch_tpu` v2 (`8-rank`, `aot-group=8`, BF16, `DT_AOT_PERSIST`)** | **`8.58` steady** (`11.38` warm-AOT) | Stage 0 cached | **`8.58`** (**`0.285/step`**, **`2.28×`** vs v1; `1.74 s` AOT load) | `6.9` (proc) | — | **`11.61`** | **`PSNR = 38.25 dB`** vs JAX `4×2` (`38.28 dB` vs `1×8`); exact maze solve; `g=8/16/24` all `285–286 ms/step` |
| **`v7x-8` `4×2` `torch_tpu` v2 (`8-rank`, `aot-group=8`, `--fp8`, `DT_AOT_PERSIST`)** | **`7.67` steady** (`11.27` warm-AOT) | Stage 0 cached | **`7.67`** (**`0.255/step`**, **`1.16×`** vs v1; `2.00 s` AOT load) | `6.9` (proc) | — | **`10.84`** | **`PSNR = 36.51 dB`** vs JAX BF16 (`35.66 dB` vs JAX FP8); exact maze solve; CPU FP32 `max\|d\|=5.96e-7` |

- **Decode breakdown (`0.493 s` total in resident JAX/`torchax`)**: native JAX `uint8` video decoder (`jax_vae.make_decoder(..., to_uint8=True)`, cutting PCIe D2H `4×` from `608 -> 152 MB` and eliminating CPU `np.round`) takes **`0.262 s` (`min 0.255 s`, `506 FPS`!)** + torchax audio VAE/vocoder **`0.231 s` (`min 0.230 s`)**.
- **`torchax` `4×2` architecture (`ltx2/torchax_dit.py` + `--dit-backend torchax` + `run_ltx2_torchax.sh`)**: traces pure-PyTorch `LTX2TransformerTorch` through `torchax` inside the exact same single fused 2D `(cfg, sp)` `shard_map` + Pallas `splash.attention` + on-TPU W8A8 FP8 program as Native JAX, reaching **`7.04 s` BF16 (`45.64 dB`)** and **`6.07 s` FP8 (`40.10 dB`, within `4.7%` of Native JAX)**.
- **`torch_tpu` v2 `4×2` architecture (`torchtpu_ltx2.py` + `ltx2/torch_dit.py` + `run_ltx2_torchtpu.sh`)**: consecutive `torchrun` rank pairs `(0,1),(2,3),(4,5),(6,7)` map directly to the 2 cores of each physical `v7x` chip (`sp=2` intra-chip, zero inter-chip collectives across all 48 blocks), fusing Q/K/V into **3 intra-chip collectives/block** (`144`/step vs `240` in JAX). Route D v2 eliminates all per-step eager overhead by compiling `pre` (8 AdaLN embedders + `proj_in`/`audio_proj_in`), `post` (`output_heads`), and on-TPU `x0` guidance + Euler update (`_top_ltx2_euler_step`, zero per-step D2H/H2D), pre-transposing BF16 weights on-TPU to `(in, out)` `torch.matmul` (`-10%` per linear), and running `dense_attention_ltx2_torch` with BF16 MXU `torch.matmul` + FP32 softmax (`-8%` across 240 dense attns/step) — pulling BF16 **`650 -> 285.3 ms/step` (`2.28×`)** and FP8 **`295 -> 255.2 ms/step` (`1.16×`)** while keeping `aot-group=8` as optimal default (`1.74–2.00 s` warm `DT_AOT_PERSIST` load vs `3.58–4.25 s` at `g=16` with identical `0.2%` step latency).

### 9.3 `c947` Open Question on `v7x-8` (`1×8, resident=20`, BF16)

| Experiment (`resident=20` on `v7x-8`) | HLO Collectives | Mean (ms/fwd) | HBM | xplane 2-fwd (`overlap.py`) | Verdict |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Baseline (default flags, 34 `all_gather`/block) | `all-gather=952, all-gather-start=0, all-to-all-start=192` | **`296.3`** (`min 293.8`) | `18.03 GiB` | `window 588: compute 311, comm 549, overlap 287 (92.3%!), exposed 262, idle 14` | **`v7x` backend overlaps 92.3% of compute even without HLO `all-gather-start`** (`+45.7 ms` vs `res=48`, unlike `+126 ms` zero-overlap on `v6e`) |
| Packed `--prefetch` (1 flat `all_gather`/block hoisted to block `i`) | `all-gather=28, all-gather-start=0, all-to-all-start=192` | `413.9` | `22.65 GiB` | `window 817: compute 491, comm 221, overlap 107, exposed 114, idle 213` | **Slower (`+117.6 ms`)**: packing/slicing added `+180 ms` compute & `+200 ms` idle — dropped |
| `--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true` | `FAILED_PRECONDITION` (`only supported on TPU v5e`) | — | — | — | **Unsupported on `v7x` as well as `v6e`** |
| `--xla_tpu_enable_ici_ag_pipelining=true` + prefetch | `all-gather=28, all-gather-start=0` | `414.3` | `22.65 GiB` | No delta | No effect |

---

## 10. `MOVA-720p` (2×14B Dual-Expert Video + Audio DiT) on TPU `v7x-8` / `MOVA-720p` 在 `v7x-8` 上的优化台账

Verified on `v7x-8` (`jax 0.12.0.1`, `libtpu 0.0.52`, `94.74 GiB` HBM/device) against the `v6e-8` baseline (`788 s` E2E, `15.7 s/step`, `25.0 GiB` peak) at official `1280×720×193 @ 24 fps` (`8.04 s` clip + 48 kHz audio, 50 steps, CFG=5, `S_v = 176,400` video tokens where `85.8%` of DiT FLOPs sit in video self-attention).

### 10.1 Progressive Tier 1–3 Optimization Results (`1280×720×193`, 50 steps, `cfg=2 × tensor=4`)

| Configuration (`v7x-8` vs `v6e-8`) | Warm E2E (s) | Encode (s) | Denoise (s) | Decode (`193f 720p + 8s 48kHz`) | Peak HBM | Load (s) | Verification / QA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v6e-8` baseline (`cfg=1×tensor=8`, `resident=False`, BF16) | `788` (`1.00×`) | — | `~785` (`15.7 s/step`) | — | `25.0 GiB` | — | Reference (`README`) |
| **Tier 1 (`v7x-8` auto default, Lossless BF16)**: `cfg=2×tensor=4`, auto `resident=True`, single fused 40L `shard_map`, precomputed sharded RoPE, width-sharded (`160 % 8 == 0`) on-TPU `uint8` Wan2.1 VAE | **`588.1`** (**`1.34×`**) | `0.7` | **`584.7`** (`11.69 s/step`, ~90% `K=128` MXU ceiling) | **`2.6 s`** | `68.4 GiB` | `38.5` | CPU FP32 4-dev `2×2` `shard_map` `dv=4.77e-7, da=3.58e-7`; zero width-shard seams |
| **Tier 2 (`--fp8 --qk-fp8`)**: on-TPU W8A8 E4M3 DiT block linears + E4M3 `qk_fp8` Pallas SplashAttention | **`552.2`** (**`1.43×`**) | `0.7` | **`549.0`** (`10.98 s/step`) | **`2.5 s`** | **`38.5 GiB`** (`-29.9 GiB`) | `43.3` | Sharp 720p visual QA passed; FP8 linear `cos=0.9993` |
| **Tier 3 (`--fp8 --lossy` w/ legacy `1024×1024×512` sparse tiles)**: `--qk-fp8 --sparse-window 12` (`45.7%` density) + audio+video TeaCache (`0.25`, respects high->low noise expert switch; `26` eval / `24` cached) | `249.0` (`3.16×`) | `0.7` | `245.8` (`8.78 s`/sparse step) | `2.5 s` | `38.7 GiB` | `40` | Audio `corr = 0.9546`; visual QA passed |
| **Tier 3 (`--fp8 --lossy`, final `resolve_block_sizes` `5888×2048×2048` tiles)** | **`204.8`** (**`3.85×`**) | **`0.7`** | **`201.4`** (**`4.03 s/step` eff.**, `6.31 s`/sparse step) | **`2.6 s`** | **`38.7 GiB`** | **`40.7`** | **`-44.2 s`** purely from `v7x`-optimal `5888×2048` sparse tiles (`47.7%` density); audio **`corr = 0.9544`**; sharp 5-frame QA passed |
| **Tier 3+ (`--fp8 --lossy --cfg-skip-after 0.60`, Native JAX)** | **`172.5`** (**`4.57×`**) | **`0.7`** | **`169.2`** (`3.38 s/step` eff.; `16` full + `10` `1×8` cond + `24` cached) | **`2.5 s`** | **`39.1 GiB`** | `41` | Zero-HBM `mesh_1x8` late-step `cond-only` CFG skip (`6.3 -> 3.3 s`/step); sharp 5-frame QA passed |
| **Tier 3+ Sub-160 s (`--fp8 --lossy --sparse-dense-steps 4 --cfg-skip-after 0.60`, Native JAX)** | **`159.2`** (**`4.95×`**) | **`0.7`** | **`156.0`** (**`3.12 s/step` eff.**; warm cache `run 0 = 192.0 s`) | **`2.5 s`** | **`39.1 GiB`** | `41` | Pure-conditional tail (`delta_scale=0.0`) preserves **`audio_rms=0.0873`** (ref `0.0885`), **`corr=0.9242`** vs T3 (`0.8877` vs BF16); crisp 5-frame QA passed |
| **`torchax` (`--dit-backend torchax --fp8 --lossy`, `run_mova_torchax.sh`)** | **`204.8`** (**`3.85×`**, **`0.0%` vs JAX**) | **`0.7`** | **`201.6`** (`4.03 s/step` eff.; `--cfg-skip-after 0.60`: **`172.6 s`**, `+0.06%`) | **`2.5 s`** | **`38.8 GiB`** | `43.4` | **`PSNR = 23.35 dB`** vs JAX T3; `audio_rms=0.0885`, **`corr=0.9544`** vs BF16 (**`0.9871`** vs T3); CPU FP32 `dv=4.17e-7, da=2.98e-7`; crisp 5-frame QA passed |
| **Native `torch_tpu` (`8-rank`, `2×4`, `aot-group=5`, `DT_AOT_PERSIST`, `--fp8 --lossy`, `run_mova_torchtpu.sh`)** | **`242.8` denoise** (`~240.4` steady; cold `282.9`) | Stage 0 cached | **`242.8`** (**`3.28×`** vs `v6e-8`; `eval=26, cached=24`; all 8 AOT `.bin`s **`2.39 s`**) | `2.5 s` warm (JAX S3; `107.8 s` fresh cold) | — | **`15.8–16.7`** (`2.5×` vs JAX) | `audio_rms=0.0908`, **`corr=0.9625`** vs JAX BF16 (**`0.9807`** vs JAX T3), `PSNR=17.57 dB` vs BF16; CPU FP32 `dv=2.38e-7, da=2.38e-7`; crisp 5-frame QA passed |

- **Key Findings**:
  1. **Wan2.1 VAE 720p width-sharding + on-TPU `uint8` (`jax_wan_vae.py`)**: 720p latent height `90 % 8 != 0` broke height sharding on 8 chips; auto-switching to `spatial_axis=3` (width `160 % 8 == 0`) with `to_uint8=True` (`NDHWC` on-TPU cast cutting PCIe D2H `4×` from `2.14 GB -> 534 MB`) decodes 193 frames of `1280×720` + 8.04 s 48 kHz audio in **`2.5–2.6 s`** warm.
  2. **Sparse Splash tile sizing matters hugely on `v7x` (`resolve_mova_sparse_blocks`)**: Replacing hardcoded `1024×1024` (`bkvc=512`) tiles with `block_sizes.resolve_block_sizes` (`5888×2048×2048` on `v7x`) cut sparse-step latency from `8.78 s` down to **`6.31 s`** (`-44.2 s` end-to-end) with virtually identical density (`47.7%` vs `45.7%`) and identical audio correlation (`0.9544`).
  3. **Zero-HBM `1×8` Late `cond-only` CFG Skip (`--cfg-skip-after`)**: Because `resident=True` holds all weights replicated `P()` on `v7x-8`, binding `mesh_1x8 = Mesh(mesh.devices.reshape(1, 8), ("cfg", "tensor"))` (`make_cond_step`) shares the exact same HBM weight arrays (`+0.4 GiB` activation delta only), halving per-chip video tokens (`44,100 -> 22,050`) and heads (`10 -> 5`) to cut late sparse steps `6.3 -> 3.3 s`. Using pure conditional velocity (`delta_scale = 0.0`) avoids integrating stale audio CFG deltas (fixing `audio_rms 0.2360 -> 0.0873`, matching ref `0.0885`) and reaches **`159.2 s` (`4.95×` vs `v6e-8`)** with `--sparse-dense-steps 4 --cfg-skip-after 0.60`.
  4. **Zero-overhead `torchax` backend (`mova/torchax_dit.py` + `mova/torch_dit.py`)**: Instantiating `MovaTowerTorch(pretranspose=True)` / `MovaBridgeTorch` meta shells and tracing through `torchax` inside the exact same fused 40-layer `shard_map` + `jax_dit.load_tower/place` (`(in, out)` weights, 0 extra HBM) achieves **`0.0%` overhead** (`204.8 s` vs `204.8 s` Native JAX; `172.6 s` vs `172.5 s` with `--cfg-skip-after 0.60`).
  5. **Native 8-rank `torch_tpu` backend (`torchtpu_mova.py` + `mova/torch_dit.py` + `scripts/run_mova_torchtpu.sh`)**: Runs `2×4` (`cfg=2 × sp=4`) across 8 `torchrun` ranks with fused Q/K/V Ulysses `all_to_all` (1 collective vs 3/block), packed 1-collective `v2a` `all_gather` (saving 60 collectives/step), `AbstractDevice('TPU7x', 1, 'tpu')` Pallas `splash` & `5888×2048` `sparse_splash` `jax_op`, on-TPU patchified sharded latent tokens across all 50 steps (11 MB `cfg_pg` gather only), per-`cfg_rank` `DT_AOT_PERSIST` (`2.39 s` warm load across all 8 `.bin` graphs), and direct streaming safetensors + on-TPU W8A8 FP8 load in **`15.8–16.7 s`** (`2.5×` faster than JAX).
  6. **Local checkpoint directory support**: `mova/pipeline.py` accepts both HuggingFace repo IDs and local directory paths via `--repo`, plus `--encode-only` / `--decode-latents` lightweight Stage 0/3 entrypoints.

---

## 11. `OmniVAE T2AV` (2.6B Bridged Z-Image Audio-Video DiT) on TPU `v7x-8` / `OmniVAE T2AV` 三框架优化台账

Verified on `v7x-8` (`jax 0.12.0.1`, `libtpu 0.0.52`, `torch_tpu`) at official `256×256×121 @ 24 fps` (`5.04 s` video + `48 kHz` audio, 50 steps, `dual` CFG `4.0`, seed `42`, prompt `"A dog barks twice at a passing bicycle on a quiet street."`) against both the `v6e-8` baseline (`3.73 s`, `72 ms/step`) and the original `v7x-8` `1×8` 3-slot baseline (`3.09 s`, `59.2 ms/step`, `decode 0.13 s`).

### 11.1 End-to-End 3-Framework Parity & Optimization Matrix (`v7x-8`)

| Backend & Configuration | Warm E2E (s) | Denoise (s) | Decode (s) | Speedup vs `v7x-8` / `v6e-8` | Video PSNR (vs `O1` BF16) | Audio RMS / 50 ms `env_corr` | Notes / Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v6e-8` baseline (`1×8`, 3-slot `dual`, BF16) | `3.73 s` | `~3.60 s` (`72 ms/step`) | — | `0.83×` / `1.00×` | — | — | Reference (`README`) |
| `v7x-8` original baseline (`1×8`, 3-slot `dual`, BF16) | `3.09 s` | `2.96 s` (`59.2 ms/step`) | `0.13 s` | `1.00×` / `1.21×` | `35.49 dB` *(via MP4)* | `0.1725` / `0.9606` | `simple` baseline: `2.10 s` (`39.2 ms/step`) |
| **`O1` Native JAX Lossless BF16 (`2×4` auto default)**: exact 3->2 `dual` CFG reduction + single fused 18L `shard_map` + `fixed_m` Splash + on-TPU `uint8` Wan2.2 VAE | **`1.52 s`** | **`1.42 s`** (`28.4 ms/step`) | **`0.09 s`** | **`2.03×`** / **`2.45×`** | Ref (`O1`) | `0.1224` / `1.0000` | CPU FP32 `joint_forward_sp`: **`dv=0.0, da=0.0`**; 3->2 identity `5.2e-6`; `simple` also `1.52 s` |
| **`O1q` Native JAX BF16 + `--qk-fp8`** | **`1.47 s`** | **`1.38 s`** (`27.6 ms/step`) | **`0.09 s`** | **`2.10×`** / **`2.54×`** | `25.52 dB` | `0.1229` / **`1.0000`** | Zero-overhead E4M3 Splash Q/K |
| **`O2` Native JAX `--fp8 --qk-fp8`** (454 W8A8 E4M3 linears) | `1.59 s` | `1.49 s` (`29.8 ms/step`) | `0.09 s` | `1.94×` / `2.35×` | `20.45 dB` | `0.1241` / `0.9981` | Halves DiT weight HBM; BF16 faster on small 2.6B linears |
| **`O3c` Native JAX `--lossy`** (default: BF16 + `--qk-fp8` + zero-sync on-TPU `lax.cond` TeaCache `0.10` from step 10 + `1×8` `cond-only` tail `0.72`) | **`1.21 s`** | **`1.11 s`** (`22.2 ms/step` eff., `6` cached) | **`0.09 s`** | **`2.55×`** / **`3.08×`** | `22.62 dB` | `0.1058` / **`0.9993`** | Zero D2H host sync across all 50 steps (`100 FPS` E2E) |
| **`O3a` / `O3b` Native JAX fast `--lossy`** (`thresh=0.12, skip=0.65` / `thresh=0.18, skip=0.60`, `i>=5`) | **`0.91 s`** / **`0.76 s`** | **`0.82 s`** / **`0.66 s`** (`16` / `22` cached) | **`0.09 s`** | **`3.40×–4.07×`** / **`4.10×–4.91×`** | `22.74` / `23.88 dB` | `0.0960` / `0.0899` (`0.9977` / `0.9954`) | Sub-1 s (`133–159 FPS` E2E); softer early-frame detail than `O3c` |
| **`O4` `torchax` Lossless BF16 (`run_omnivae_torchax.sh`)** | **`1.51 s`** | **`1.41 s`** (`28.2 ms/step`) | **`0.09 s`** | **`2.05×`** / **`2.47×`** (**`0.0%`** vs JAX) | **`37.12 dB`** | `0.1228` / **`1.0000`** | CPU FP32 `dv=1.31e-6, da=1.13e-6`; `--lossy` **`1.24 s`** (`PSNR 26.26 dB`, `env_corr 0.9994`, crisp bicycle verified); `--fp8` `1.64 s` |
| **`O6` Native 8-rank `torch_tpu` BF16 (`2×4`, `aot-group=6`, `run_omnivae_torchtpu.sh`)** | **`1.327 s`** denoise *(+`0.09 s` decode)* | **`1.327 s`** (**`26.54 ms/step`**) | `0.09 s` *(5.87 s cold S3)* | **`2.23×` denoise** (**`-6.5%`** faster than JAX!) | **`33.65 dB`** | `0.1222` / **`1.0000`** | CPU FP32 `dv=8.35e-6, da=6.39e-6`; load `12.02 s`; cold compile `34.45 s`; pixel-matched 5-frame strip |
| **`O7` Native 8-rank `torch_tpu` `--fp8 --qk-fp8`** (native `torch._scaled_mm`, `DT_AOT_PERSIST`) | **`1.300 s`** denoise *(+`0.09 s` decode)* | **`1.300 s`** (**`25.99 ms/step`**) | `0.09 s` | **`2.28×` denoise** (**`-14.6%`** faster than JAX FP8!) | `19.19 dB` | `0.1219` / **`0.9984`** | Single-layer W8A8 `4.77e-7`; warm `DT_AOT_PERSIST` `run 0 = 10.31 s`, cold vs warm **`max\|d\|=0` (`exact=True`)** |

- **Key Findings**:
  1. **Exact Algebraic `dual` CFG Reduction (`n=3 -> n=2`)**: In `pipeline.py`'s `dual` CFG (`p[0] + g*(p[1]-p[0]) + g*(p[2]-p[1])`), whenever `modality_guidance == guidance` (default), the middle branch `p[1]` cancels identically to `p[0] + g*(p[2]-p[0])`, cutting DiT compute by `1.5×` with zero quality loss (`max|d| = 5.2e-6` FP32) and mapping cleanly onto a **`2×4` (`cfg=2, tensor=4`)** mesh where `Nv/4 + Lc = 1984 + 64 = 2048` hits exact `8×256` MXU alignment. (Distinct `--modality-guidance` automatically falls back to 3-slot `4×2`.)
  2. **Single Fused 18-Layer `shard_map` + Zero-Caption-Waste Gather**: Replacing ~56 per-attention `shard_map` calls with one `joint_forward_sp` gathers only the `m` video K/V rows per core (4× less caption ICI), runs `a2v` locally with zero communication, and merges `v2a` via 4-way partial-softmax `pmax`/`psum`.
  3. **Zero-Host-Sync On-TPU `jax.lax.cond` TeaCache**: A host `float(_rel_diff(...))` sync inside a 28 ms/step loop stalled the TPU by `+0.30 s` (`1.71 s` slower than lossless `1.52 s`!); moving the TeaCache state machine 100% onto TPU via `jax.lax.cond` eliminated every D2H sync and cut `--lossy` to **`1.21 s`** (calibrated `i>=10`, `PSNR 22.6–26.3 dB`, `env_corr 0.9994`) and **`0.76–0.91 s`** (`133–159 FPS` E2E) at aggressive thresholds.
  4. **Native 8-rank `torch_tpu` beats Native JAX on both BF16 (`26.54` vs `28.4 ms/step`, `PSNR 33.65 dB`, `env_corr 1.0000`) and FP8 (`25.99` vs `29.8 ms/step` via native XLA-fusable `torch._scaled_mm`, bit-exact warm `DT_AOT_PERSIST`)**.

---

## 12. `Qwen-Image-2.1` (7.1B Single-Stream DiT) on TPU `v7x-8` / `Qwen-Image-2.1` 在 `v7x-8` 上的优化台账

Verified on `v7x-8` (`jax 0.12.0.1`, `libtpu 0.0.52`, `torch_tpu`) at `1024×1024`, 20 steps, `seed=42`, prompt `"A red fox sitting in a sunlit autumn forest, detailed fur, cinematic photography"`. Because 8-way Ulysses sequence parallelism replicates the 7.1B DiT weights across chips (`part = 512` rows/chip -> `13.4 GB` BF16 weight reads/step), E4M3 FP8 halves replicated DiT weight HBM (`14.2 -> 7.1 GB/chip`) and accelerates weight-HBM-bound linears on both JAX and `torch_tpu`.

### 12.1 End-to-End `1024×1024` 20-Step Benchmark Matrix (`v7x-8`)

| Backend & Configuration | Cold `run 0` (s) | Warm `run 0` (`DT_AOT_PERSIST`) | Steady `run 1` E2E (s) | Denoise 20 Steps (s) | Text / VAE (s) | PSNR vs Baseline | Notes / Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q0_jax` Native JAX Baseline BF16** (`1024×512` online Splash) | `29.33 s` | — | `0.59 s` | `0.53 s` (`26.5 ms/step`) | `0.03 / 0.03 s` | Ref (`Q0_jax`) | `v6e-8` ref: `0.74 s` |
| **`Q2c_jax` Native JAX BF16 + `--qk-fp8 --fixed-m`** | `29.50 s` | — | `0.57 s` | `0.51 s` (`25.5 ms/step`) | `0.04 / 0.03 s` | **`30.86 dB`** | E4M3 Splash Q/K + single-pass `fixed_m` |
| **`Q2a_jax` Native JAX `--fp8 --qk-fp8`** (32 blocks E4M3 W8A8, shared act quant) | `34.77 s` | — | **`0.50 s`** | **`0.43 s`** (`21.5 ms/step`) | `0.03 / 0.03 s` | `26.52 dB` | Halves DiT weight HBM (`14.2 -> 7.1 GB/chip`) |
| **`Q2b_jax` Native JAX `--fp8 --qk-fp8 --fixed-m`** | `35.44 s` | — | **`0.48 s`** (**`1.23×`**) | **`0.42 s`** (**`21.0 ms/step`**, **`-20.8%`**) | `0.03 / 0.03 s` | **`29.81 dB`** | Sub-half-second E2E (`1.54×` vs `v6e-8`) |
| **`Q0_tt` `torch_tpu` Baseline BF16** (`2048×2048` Splash, 3 QKV `_a2a`, 64/step KV `.clone()`, no `tcmalloc`) | `65.6–70.4 s` | *(broken `self.rank==0` guard)* | `1.06–2.13 s` | `0.73 s` (`36.5 ms/step`) | `0.19 / 0.13 s` | Ref (`Q0_tt`) | `v6e-8` ref: `1.18 s` |
| **`Q1_tt` `torch_tpu` Lossless BF16 Opt** (fused QKV/SwiGLU `TpuFastLinear`, single QKV `_a2a`, cached KV, `1024×512`, rank-agnostic AOT, `libtcmalloc`) | **`19.80 s`** (**`3.3×`**) | — | **`0.91 s`** | **`0.66 s`** (`33.0 ms/step`, **`-9.6%`**) | `0.12 / 0.13 s` | **`46.93 dB`** | CPU parity: fused QKV/SwiGLU **`max\|d\|=0.0`**, fused A2A **`max\|d\|=0.0`** |
| **`Q2_tt` `torch_tpu` `--fp8 --qk-fp8`** (native `torch._scaled_mm`, fused QKV/SwiGLU, `DT_AOT_PERSIST`) | `22.83 s` | **`4.12 s`** (**`16×`** vs `66 s`!) | **`0.89 s`** | **`0.63 s`** (`31.5 ms/step`, **`-13.7%`**) | `0.13 / 0.13 s` | **`26.74 dB`** | Warm vs cold **`PSNR=inf dB, max\|d\|=0.0`**; all 8 ranks load shared `.bin`s (`0.1+1.4+0.8 s`) |

- **Key Findings**:
  1. **Rank-Agnostic `UlyssesGroup` Fixes Multi-Rank `DT_AOT_PERSIST`**: Moving `hidden_states[:, r*part:(r+1)*part]` slicing out of `UlyssesGroup.forward` into `install_ulysses` removed Dynamo's `L['args'][0].rank == 0` guard (which previously crashed ranks `1..7` on warm load) and shrank per-step input clones 8×, dropping cold compile `66 -> 19.8 s` and warm `run 0` to **`4.12 s`** (`16×` faster, bit-exact `max|d|=0.0`).
  2. **Fused QKV/SwiGLU `TpuFastLinear` + Single Packed QKV `_a2a` + Immutable KV Reuse**: Packing Q/K/V into 1 `_a2a` cuts `torch_tpu` Ulysses collectives `128 -> 64`/step, caching immutable prefix K/V eliminates `1,216` redundant eager `.clone()` ops per request, and `1024×512` Splash cuts KV padding on `kv=4120` from `49% -> 11%`. (On JAX GSPMD, keeping Q/K/V `_wsc` separate stays faster — `0.53 s` vs `0.55 s` stacked — because GSPMD overlaps separate collectives with projections, so `DT_QWEN_FUSED_QKV_A2A` defaults to `0` on JAX.)
  3. **Shared-Quantization E4M3 W8A8 FP8**: Quantizing `x` once for `to_q/to_k/to_v` and once for `gate_layer/proj` pushes Native JAX 20-step E2E to **`0.48 s`** (`0.42 s` denoise, `PSNR 29.81 dB`) and `torch_tpu` (`torch._scaled_mm`) to **`0.89 s`** (`0.63 s` denoise) while halving replicated DiT HBM (`14.2 -> 7.1 GB/chip`).

---

## 13. `MOSS-Image` (5B 42-Layer Single-Stream DiT) on TPU `v7x-8` / `MOSS-Image` 三框架优化台账

Verified on `v7x-8` (`jax 0.12.0.1`, `libtpu 0.0.52`, `torch_tpu`) on `OpenMOSS-Team/MOSS-Image-Base` (50 Euler steps, CFG `3.0`, `uncond_skip_layers=(22,)`, `2×4` `cfg=2 × tensor=4` mesh, `seed=42`, prompt `"A cinematic photograph of a vintage tram crossing a misty stone bridge at dawn, warm golden light reflecting on wet cobblestones, ultra detailed"`) at both `1024×1024` (`seq=4160`) and `2048×2048` (`seq=16448`).

### 13.1 End-to-End 3-Framework `1024×1024` & `2048×2048` Benchmark Matrix (`v7x-8`)

| Resolution & Backend | Warm E2E (s) | Denoise 50 Steps (s) | Decode (s) | Speedup vs Baseline | PSNR vs Baseline | Notes / Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1024` `M0_jax` Native JAX Baseline BF16** | `2.58 s` | `2.57 s` (`51.4 ms/step`) | `0.02 s` | `1.00×` | Ref (`M0_1k`) | `torchax` baseline: `2.68 s` (`denoise 2.66 s`) |
| **`1024` `M1_jax` / `M1q_jax` JAX Opt** (precomputed text + full `lax.scan` + `--fixed-m` / `+ --qk-fp8`) | `2.54 s` / `2.53 s` | `2.52 s` / `2.51 s` | `0.02 s` | `1.02×` | **`32.03 dB`** / `23.81 dB` | Precomputed text CPU `max\|d\|=0.0` |
| **`1024` `M3b_jax` Native JAX `--lossy`** (BF16 + `--qk-fp8 --fixed-m` + zero-sync `lax.cond` TeaCache `0.08`, `25/50` cached) | **`1.28 s`** | **`1.26 s`** (`25.2 ms/step` eff.) | `0.02 s` | **`2.02×`** | **`22.37 dB`** | Visually identical tram & wet cobblestones |
| **`1024` `M4_tx` `torchax --qk-fp8 --fixed-m`** | `2.63 s` | `2.62 s` (`52.4 ms/step`) | `0.02 s` | `1.02×` | `23.56 dB` | `0.0%` rewrite |
| **`1024` `M5_tt` Native 8-rank `2×4` `torch_tpu` BF16 `--fixed-m`** (`run_moss_image_torchtpu.sh`) | **`2.324 s`** denoise *(+`0.02 s` decode)* | **`2.324 s`** (**`46.48 ms/step`**) | `0.02 s` | **`1.11×` denoise** (**`-9.6%`** vs JAX!) | `19.28–19.65 dB` | Load `2.99 s`; CPU FP32 `5.96e-7`, 4-way TP `5.96e-7`, TPU step 0 `cos=1.000000` |
| **`1024` `M6_tt` Native 8-rank `2×4` `torch_tpu` `--fp8 --qk-fp8 --fixed-m`** (`torch._scaled_mm`) | **`2.426 s`** denoise *(+`0.02 s` decode)* | **`2.426 s`** (**`48.53 ms/step`**) | `0.02 s` | **`-26.7%`** vs JAX FP8 (`3.31 s`)! | `18.50 dB` | Warm `DT_AOT_PERSIST` `run 0 =` **`4.763 s`**, cold vs warm **`max\|d\|=0.0, exact=True`** |
| **`2048` `M0_jax` Native JAX Baseline BF16** | `12.74 s` | `12.69 s` (`253.8 ms/step`) | `0.05 s` | `1.00×` | Ref (`M0_2k`) | `seq=16448` (`5632×2048` Splash) |
| **`2048` `M1q_jax` Native JAX BF16 + `--qk-fp8 --fixed-m`** | `12.46 s` | `12.41 s` (`248.2 ms/step`) | `0.05 s` | `1.02×` | **`22.38 dB`** | — |
| **`2048` `M3b_jax` Native JAX `--lossy`** (BF16 + `--qk-fp8 --fixed-m` + zero-sync `lax.cond` TeaCache `0.08`, `25/50` cached) | **`6.32 s`** | **`6.27 s`** (`125.4 ms/step` eff.) | `0.05 s` | **`2.02×`** | **`21.73 dB`** | Crisp 2K tram, overhead wires & sunrise mist |
| **`2048` `M5_tt` Native 8-rank `2×4` `torch_tpu` BF16 `--qk-fp8`** (`online` / `--fixed-m`) | **`11.334 s`** denoise *(+`0.05 s` decode)* | **`11.334 s`** (**`226.7 ms/step`**) | `0.05 s` | **`1.12×` denoise** (**`-10.7%`** vs JAX!) | `19.60–19.77 dB` | FP32 `k_mean` eliminates late-step `seq=16448` BF16 sum overflow (`nan=0`) |
| **`2048` `M6_tt` Native 8-rank `2×4` `torch_tpu` `--fp8 --qk-fp8`** (`torch._scaled_mm`) | **`11.834 s`** denoise *(+`0.05 s` decode)* | **`11.834 s`** (**`236.7 ms/step`**) | `0.05 s` | **`-36.4%`** vs JAX FP8 (`18.60 s`)! | `17.76 dB` | Local shard E4M3 act quant avoids `84` row-parallel `all_reduce(max)` collectives/step |

- **Key Findings**:
  1. **Native 8-Rank `2×4` `torch_tpu` Beats Native JAX at Both 1K (`2.324` vs `2.57 s`, `-9.6%`) and 2K (`11.334` vs `12.69 s`, `-10.7%`)**: Pre-computing `text_embedder` once before the 50-step loop, compiling 6-layer groups with distinct 4-arg `_LayerGroupRunner` vs 5-arg `_SkipLayerGroupRunner` (so all 8 ranks share every `DT_AOT_PERSIST` `.bin` with `0.2 s` warm load and `4.763 s` warm `run 0`), and running `_PostCfgEulerRunner` 100% on TPU beats JAX's GSPMD schedule on both resolutions.
  2. **Why `torch_tpu` FP8 Crushes Naive GSPMD FP8 (`2.43` vs `3.31 s` at 1K, `11.83` vs `18.60 s` at 2K)**: For row-parallel `o` and `ffn_down` (`[B, S, 768]` and `[B, S, 2048]` per chip), GSPMD dynamic per-token `max(abs)` across the full hidden dim injects `84` extra `all_reduce(max)` collectives/step, whereas `torch_tpu` quantizes each TP shard locally (zero collective!) and sums BF16 outputs — making `torch_tpu` FP8 `27–36%` faster than JAX FP8 while halving DiT weight HBM. (BF16 remains fastest on 4-way TP 5B weights, so `--lossy` defaults to BF16 + `--qk-fp8 --fixed-m` + TeaCache.)
  3. **FP32 Key-Centering Prevents 2K Late-Step `NaN`**: At `2048×2048` (`seq=16448`), coherent denoised keys at steps `41..49` overflow/drift a BF16 `kh.sum(dim=2)`, causing `fixed_m` Splash to hit `NaN`; accumulating `k_mean` in `float32` (`kh.float().sum(dim=2) / kv_len`) completely eliminates all `NaN`s (`nan=0`) at zero runtime cost.

### 13.2 `libtpu 0.0.55` `torch_tpu` FP8 `jax_op` Re-check (2027-01-01) / `libtpu 0.0.55` `torch_tpu` FP8 复测

Re-run end-to-end on `v7x-8` at `02ce867` with the same prompt, `seed=42`, 50 steps, CFG `3.0`, `uncond_skip_layers=(22,)`, `2×4` mesh (`TORCH_TPU_TOPOLOGY=2,2,1,2`), `--aot-group 6`, and default `_auto_env` `LIBTPU_INIT_ARGS` (matching `scripts/run_moss_image_torchtpu.sh`, sharing one Stage 0 `.npz` per resolution; `--runs 3`, best of `run 1–2`, all `nan=0` / `inf=0`). Stage 1–2 used `torch-tpu 0.2.0`, `torch 2.14.1+cpu`, `jax 0.12.1`, `libtpu 0.0.55` (Python 3.14); Stage 0/3 used `jax 0.12.1`, `libtpu 0.0.55`, `torch 2.10.0+cpu`, `torchax 0.0.13`, `diffusers 0.43.0`, `transformers 5.22.1` (Python 3.12). PSNR and DINOv2 are scored against the same-session `torch_tpu` BF16 row.

在 `v7x-8`（`02ce867`）上用相同 prompt、`seed=42`、50 步、CFG `3.0`、`uncond_skip_layers=(22,)`、`2×4` mesh、`--aot-group 6` 与默认 `_auto_env` `LIBTPU_INIT_ARGS` 复测端到端（每分辨率共用一份 Stage 0 `.npz`，`--runs 3` 取 `run 1–2` 最优，全部 `nan=0` / `inf=0`）。Stage 1–2 为 `torch-tpu 0.2.0`、`torch 2.14.1+cpu`、`jax 0.12.1`、`libtpu 0.0.55`（Python 3.14）；Stage 0/3 为 `jax 0.12.1`、`libtpu 0.0.55`、`torch 2.10.0+cpu`、`torchax 0.0.13`、`diffusers 0.43.0`、`transformers 5.22.1`（Python 3.12）。PSNR 与 DINOv2 对比同场 `torch_tpu` BF16。

| Size | Config | `DT_TT_FP8_JAX_OP` | Warm Denoise (s) | Decode (s) | `run 0` (compile/load, s) | PSNR (dB) | DINOv2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024×1024` | BF16 `--fixed-m` | unset (unused) | 2.326 | 0.015 | 24.54 | Ref | Ref |
| `1024×1024` | `--fp8 --qk-fp8 --fixed-m` | `0` (`_scaled_mm`) | 2.516 | 0.014 | 21.61 | 15.96 | 0.6602 |
| `1024×1024` | `--fp8 --qk-fp8 --fixed-m` | unset (default `1`) | **2.306** | 0.014 | 20.83 | 18.74 | 0.9261 |
| `1024×1024` | `--fp8 --qk-fp8 --fixed-m` (warm AOT) | unset (default `1`) | 2.308 | — | **4.765** | — | — |
| `2048×2048` | BF16 `--qk-fp8` | unset (unused) | **11.107** | 0.048 | 28.74 | Ref | Ref |
| `2048×2048` | `--fp8 --qk-fp8` | `0` (`_scaled_mm`) | 12.088 | 0.050 | 31.89 | 20.49 | 0.9433 |
| `2048×2048` | `--fp8 --qk-fp8` | unset (default `1`) | **11.289** | 0.048 | 30.92 | 20.87 | 0.9350 |

- **Speed**: `run 1–2` spread was `≤ 1 ms` on every row (`1K` default `2.307 / 2.306 s`, `46.13 ms/step`; `2K` default `11.290 / 11.289 s`, `225.78 ms/step`). On `libtpu 0.0.55`, `DT_TT_FP8_JAX_OP=0` regressed vs `libtpu 0.0.52` (`2.426 -> 2.516 s` at 1K, `11.834 -> 12.088 s` at 2K); the default direct `jax_op` cuts FP8 denoise by **`-8.3%`** at 1K (`2.516 -> 2.306 s`, `-4.9%` vs `0.0.52`, slightly ahead of 1K BF16 `2.326 s`) and **`-6.6%`** at 2K (`12.088 -> 11.289 s`, `-4.6%` vs `0.0.52`).
- **AOT persistence & quality**: all cold runs saved `32/32` `serializable=True` programs (4 per rank × 8 ranks); the fresh 8-rank `1K` warm reload loaded all `32` programs with bit-identical latents (`max|d|=0.0`, `cos=1.000000`). Default `1` vs `0`: `17.33 dB / 0.7077` (latent `cos 0.7709`) at 1K and `21.54 dB / 0.9404` (latent `cos 0.9228`) at 2K. All 6 decoded images are clean and artifact-free; `1K` `DT_TT_FP8_JAX_OP=0`'s lower DINOv2 (`0.6602`) is a clean trajectory/composition shift (smaller, more distant tram in heavier mist), while default `1` keeps the BF16 framing closely at both 1K and 2K.

---

## 14. Pallas `QK+PV` Full FP8 SplashAttention (`pv_fp8`) Roofline & Verification on TPU `v7x-8`

Implemented opt-in `pv_fp8: bool = False` across [`diffusers_tpu/kernels/splash.py`](../diffusers_tpu/kernels/splash.py), [`sparse_splash.py`](../diffusers_tpu/kernels/sparse_splash.py), [`fp8_cast.py`](../diffusers_tpu/kernels/fp8_cast.py) (`quantize_v_per_head`), [`fixed_m_bound.py`](../diffusers_tpu/kernels/fixed_m_bound.py) (`FIXED_M_RECENTER_E5M2 = 15.0`, `FIXED_M_SAFE_BOUND_E5M2 = 29.0`), `ours_splash_tt.py` / `sparse_attn_tt.py` (`DT_OURS_PV_FP8=1`), and `--pv-fp8` flags on `MiniMax-H3` and `MOVA`.

- **Architecture**: Per-KV-head dynamic absmax E4M3 quantization of `V` outside `jax.vmap` (halving V HBM→VMEM DMA bytes, scale appended to the unmapped scalar-prefetch `mk_arr` so `dynamic_kv` row 2 is untouched and GQA broadcasts cleanly), paired with **`E5M2` `P` × `E4M3` `V` → `f32` MXU** (`s_curr = exp2(qk - (m - 15.0))`, zero extra full-tile VPU multiply; `2^15` cancels identically in `o / l` and is subtracted from `m_out` in `residual_attention` LSE merges).
- **Functional verification on TPU `v7x-8`** (6/6 modes `nan/inf = 0`, `cos = 0.9930–0.9994` vs BF16 reference): mixed `3 fixed-m + 3 online` dense (`cos=0.999285`), pure online dense (`0.999285`), `dynamic_kv=6000` (`0.999252`), block-sparse (`0.999350`), 2-shard LSE `residual_attention` merge (`0.999289`), and GQA `6Q/2KV` (`0.992952`).

| Shape (`B=1, H=6, D=128`, `2048×4096`, `v7x-8` 1 core) | `BF16` `fixed_m` | `QK-FP8` `fixed_m` | **`QK+PV-FP8` `fixed_m` (`CS <= 29`)** | `QK+PV-FP8` `online` (`CS > 29`) | Notes |
|---|---:|---:|---:|---:|---|
| **MOVA-720p (`S=65,536`)** | `23.22 ms` (`1.00×`) | `22.29 ms` (`1.04×`) | **`19.22 ms` (`1.21×` vs BF16, `1.16×` vs QK-8)** | `26.81 ms` (`0.87×`) | `nan/inf=0`, `cos=0.9927` |
| **MiniMax-H3 (`S=103,976`)** | `57.07 ms` (`1.00×`) | `54.38 ms` (`1.05×`) | **`46.52 ms` (`1.23×` vs BF16, `1.17×` vs QK-8)** | `65.83 ms` (`0.87×`) | `nan/inf=0`, `cos=0.9946` |

- **Key `v7x` Roofline & Real-Model Finding (Why `QK-FP8 + BF16 fixed_m` Remains Default on High-Norm Video DiTs)**:
  1. **Single-pass `fixed_m` unlocks genuine `1.16–1.17×` FP8 PV speedup (`1.21–1.23×` vs BF16)**: Without online `reduce_max`/`alpha` VPU work, BF16 PV MXU is on the critical path, so `E5M2 P × E4M3 V` cuts `22.29 -> 19.22 ms` (`65k`) and `54.38 -> 46.52 ms` (`104k`).
  2. **Online softmax at `D = 128` is VPU-bound**: Adding `f32 -> e5m2` (`~4 ms` at `104k`) to online softmax makes `QK+PV-FP8 online` (`26.81` / `65.83 ms`) slower than `QK-FP8 fixed_m` (`22.29` / `54.38 ms`).
  3. **Exact Cauchy-Schwarz gate (`<= 29.0`) is mandatory for zero-NaN safety**: `E5M2` covers `29.0` normal log2 units (`[2^-14, 2^15]`, vs BF16's `213.0`). Sampling-based tighter `m` heuristics fail on real RoPE video diffusion where unsampled collinear cross-frame patches exceed sampled `max(qk)` and overflow `E5M2` (`57344`) to `+Inf -> NaN`. On uncalibrated real checkpoints, `86%` of `MOVA-720p` heads (`CS = 31–498`) and `83%` of `MiniMax-H3` heads (`CS = 49–5658`) exceed `29.0` and safely route to exact online fallback (`MiniMax-H3` Pika `768p 345f` `t2va` exact-CS `--pv-fp8`: **Native JAX `28.1 s`**, **`torch_tpu` `34.3 s`**, both `nan=0`, `audio_nan=0`, crisp 5-frame QA strips passed, vs `24.6 s` / `29.8 s` `QK-FP8` BF16 `fixed_m`). Thus `--pv-fp8` is strictly opt-in (ideal for low-norm `CS <= 29` or offline-calibrated heads and future `D >= 256` models).


