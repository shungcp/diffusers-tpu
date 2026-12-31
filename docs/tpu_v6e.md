# TPU v6e (Trillium) Optimization Guide & Benchmarks / TPU v6e 硬件架构与优化指南

## 1. Hardware Architecture & Device Accounting / 硬件架构与 Device 计数口径

| Metric / 指标 | TPU v6e (Trillium) Specification / TPU v6e 规格 | Notes for `diffusers-tpu` / 代码与配置要点 |
| :--- | :--- | :--- |
| **Chip vs. TensorCore (Device)** | **1 physical chip = 1 TensorCore = 1 logical device (rank)**<br>每个物理 Chip 含 1 个 TensorCore，对应 1 个逻辑 Device / Rank | **`v6e-8` = 8 physical chips = 8 TensorCores (8 devices / 8 ranks)**<br>`TORCH_TPU_TOPOLOGY="2,4,1"` |
| **HBM Capacity** | **32 GiB HBM2e per chip (device)**<br>每个 Chip / Device 拥有 **32 GiB HBM** | 在 `v6e-8` 上，8-way TP 分片后的 35B DiT（`~7.5 GiB/chip`）与 VAE Decoder 可常驻 HBM（`--no-offload`），但 8-way TP 分片后的 Qwen3-VL Text Encoder（`7.3 GiB/chip`）在编码完成后需通过 `--free-text-after` 释放回主机内存，为 `768p 345f` 去噪激活值腾出 HBM 空间 |
| **MXU Systolic Array** | **`256 × 256` per TensorCore** (`bf16` / `int8`)<br>配备 **`256 × 256`** 脉动阵列（较 v5e 的 `128 × 128` 翻倍） | Pallas FlashAttention 与线性层分块需对齐 `256` 的整数倍（如 `block_q=2048, block_kv=4096`） |
| **VPU 2D Register Tile Layout** | **`(8, 128)` (`8 sublanes × 128 lanes`)** | 与 v7x 相同，逐元素算子与 RoPE 在 `(B, H, S, D=128)` 布局下可直接对齐 `(8, 128)` 寄存器 tile |

---

## 2. Benchmarks on TPU `v6e-8` (8 Chips) / `v6e-8` 性能汇总

### 2.1 MiniMax-H3 — `768×1344`, 345 frames (14.4 s), 20 steps

| Workflow / 模式 | JAX (`libtpu 0.0.55`) | `torchax` (`libtpu 0.0.55`) | `torch_tpu` (`libtpu 0.0.55`) |
| :--- | :---: | :---: | :---: |
| **text-to-video, BF16 lossless / 文生视频, BF16 无损** | **83.2 s** *(opt-in `flat + DT_SPLASH_SM_BKV=8192 + DT_QKV_BF16_W3D=1`, §3.5; default `ramp` **86.0 s**; was `84.7 / 86.5 / 90.2 / 110.0 s`)* | **101.8 s** *(pure traced; **89.4 s** `--native-dit`; was `90.5 / 98.6 s`)* | **83.4 s** *(opt-in `DT_SPLASH_SM_BKV=8192 + DT_QKV_BF16_W3D=1`, `torch-tpu 0.3.0`, §3.5; was `85.5 / 85.8 / 97.5 / 124.0 s`)* |
| **text-to-video, W8A8 `--int8` dense / 文生视频, INT8 稠密** | **76.8 s** *(opt-in `flat + DT_SPLASH_SM_BKV=8192 + DT_QKV_INT8_W3D=1`, §3.5; default `ramp` **81.1 s**; was `77.9 / 80.6 s`)* | **85.6 s** *(`--native-dit`, `DINOv2 0.9437`, `PSNR 15.77 dB`)* | **76.8 s** *(opt-in `DT_SPLASH_SM_BKV=8192 + DT_QKV_INT8_W3D=1`, `torch-tpu 0.3.0`, §3.5; was `78.0 / 79.8 s`)* |
| **text-to-video, BF16 lossy / 文生视频, BF16 有损** | **25.1 s** *(`--sparse-window 16`, `DINOv2 0.9362`)* / **24.4 s** *(`--sparse-topk 0.25`, `den 20.3 s`, `DINOv2 0.9397`)* | 34.8 s | **24.0 s** *(`--sparse-window 16`, `DINOv2 0.9467`)* / **22.3 s** *(`--sparse-topk 0.25`, `DINOv2 0.9443`)* / **21.8 s** *(`--sparse-topk 0.20`, `DINOv2 0.9437`)* |
| **text-to-video, `--int8` lossy / 文生视频, INT8 有损** | **20.6 s** *(`ramp`, `topk 0.25`, `DINOv2 0.9257`)* / **20.0 s** *(`flat`, `topk 0.25`, `DT_JAX_ULY_O_QUANT=1`; was `20.3 s`)* / **19.8 s** *(`flat`, `topk 0.20`, `DINOv2 0.9244`)* | — | **20.0 s** *(`topk 0.25`, `DINOv2 0.9470`, `PSNR 15.63 dB`)* / **19.4 s** *(`topk 0.20`, `DINOv2 0.9461`, `PSNR 15.62 dB`)* |
| **reference-to-video, BF16 lossless / 参考图生视频, BF16 无损** | **110.1 s** *(`--runs 2`, `den 108.2 + dec 1.8 s`; was `111.2 / 139.2 s`)* | 186.7 s | **109.9 s** *(`denoise 107.0 + decode 3.0 s`; was `164.9 s`)* |
| **reference-to-video, W8A8 `--int8` dense / 参考图生视频, INT8 稠密** | **105.1 s** *(`den 103.1 + dec 1.8 s`, `DINOv2 0.9361`, `PSNR 18.03 dB`)* | — | **102.5 s** *(same-run BF16 `113.4 s`; `DINOv2 0.9293`, `PSNR 17.63 dB`)* |
| **reference-to-video, lossy / 参考图生视频, 有损** | **38.4 s** *(BF16 `win16`)* / **28.4 s** *(`--int8` `topk 0.25`, `DINOv2 0.8963`, `PSNR 18.00 dB`)* | 51.6 s | **33.5 s** *(BF16 `win16`)* / **26.3 s** *(`--int8` `topk 0.25`, `DINOv2 0.8889`, `PSNR 15.65 dB`)* |
| **Resident `jax_server` (`t2va` dense / lossy / `ref2va` lossless)** | BF16 **89.6 s** / **26.1 s** / **112.9 s**; `--int8` **84.4 s** / **24.0 s** / — | — | — |

### 2.2 Pika-H3-Flex — 6 steps, `768×1344`, 345 frames (with audio)

| Workflow / 模式 | JAX | `torchax` | `torch_tpu` |
| :--- | :---: | :---: | :---: |
| **text-to-video (`t2va`), BF16 / 文生视频, BF16** | **28.3 s** *(`--runs 2`; was `29.6 / 36.5 s`)* | **38.5 s** | **28.6 s** *(was `28.8 / 46.6 s`)* |
| **text-to-video (`t2va`), W8A8 `--int8` / 文生视频, INT8** | **26.9 s** *(`DINOv2 0.9759`, `PSNR 15.76 dB`)* | — | **26.8 s** *(`DINOv2 0.9821`, `PSNR 16.13 dB`)* |
| **reference-to-video (`ref2va`) / 参考图生视频** | **51.1 s** | — | — |

---

## 3. Recent `torch_tpu` Progression on `v6e-8` / `v6e-8` 上的 `torch_tpu` 优化演进

| Date / Commit | Optimization / 优化项 | Pika 768p `t2va` | H3 20-step Lossy `t2va` | H3 20-step Lossy `ref2va` | Pixel Verification |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2026-11-08** | Baseline with on-host text encoder | `71.1 s` | `52.5 s` | — | Reference |
| **2026-11-08** | 8-chip TP Text Encoder (`--shard-text --free-text-after`) + resident VAE | `51.3 s` | `49.8 s` | `82.2 s` | `DINO 0.967` |
| **2026-11-10** (`c841add`) | Raw `bf16` `/dev/shm` chunk exchange + Rank 0-only 32-thread host postprocessing (`decode: 9.0 -> 6.0 s`) | `48.7 s` | `46.1 ~ 46.3 s` | `79.7 ~ 80.0 s` | **`identical=True`** (`max\|d\|=0`) |
| **2026-11-10** (`91d89fe`) | Pipelined `/dev/shm` writes + 8-thread parallel gather + zero-copy `.numpy()` (`Opt-1`) + 8-rank tail-chunk spatial tile split (`Opt-3`) | **`47.4 s`** | **`44.5 s`** | **`78.0 s`** | **`identical=True`** (`max\|d\|=0`) |
| **2026-11-11** (`1016192`) | Fused `residual + gate * x` in segmented modulation + BHSD-first `norm_q`/`norm_k`/RoPE | **`46.6 s`** | **`43.2 s`** | `78.0 s` (unchanged) | **`identical=True`** |

Start-up (2026-11-18, Pika `t2va` 480x832x121 and `ref2va`, fresh process): two changes, both on by default.

| Change / 改动 | `t2va` cold run 0 / 冷启动 | `t2va` warm run 0 / 暖启动 | `ref2va` cold / 冷启动 | DiT programs / 程序数 | Cache / 缓存 | Output / 输出 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Before / 之前 | 69–71 s | 20–22 s | 106–114 s | 15 | 2.45 GB | — |
| Plain-torch fake for the Pallas attention op (`DT_OURS_FAKE`) | −1.0 s | −0.5 s | — | — | — | bit-identical / 逐位一致 |
| Fixed timestep slots by row role (`DT_FIXED_TSLOTS`) | **42–45 s** | **14–16 s** | **80–86 s** | **7** | **1.41 GB** | DINO 0.977 (padding alone: 0.969) |

`jax_op`'s default fake kernel re-exports the Pallas kernel every time Dynamo traces a call. The first denoising step had one distinct timestep and later steps two, so the time embedding changed shape and torch_tpu compiled (and traced, in every new process) a second copy of each grouped DiT program; giving every row role its own slot keeps one program for all steps. The remaining warm-start gap to run 1 is Dynamo tracing of that program (~5.5 s; PyTorch's AOTAutograd cache flag makes no difference, torch_tpu's own cache already hits).

`jax_op` 的默认 fake 每次 Dynamo 追踪都会把 Pallas kernel 重新导出一遍。第 1 步只有一个不同的时间步、之后两个,时间嵌入形状不同,torch_tpu 给每个分组 DiT 程序多编(新进程里也多追踪)一份;按行的角色固定槽位后,所有步共用一个程序。暖启动与 run 1 剩下的差距是追踪这个程序(约 5.5 秒;打开 PyTorch 的 AOTAutograd 缓存开关没有变化,torch_tpu 自己的缓存已命中)。

Saving the compiled programs (`DT_AOT_PERSIST=<dir>`, off by default): the first process writes each grouped program with `aot_compile` + `save_compiled_function`; later processes load it with `torch.compiler.load_compiled_function`, skipping Dynamo and AOTAutograd. File names hash the shape, torch / torch_tpu versions, every `DT_*` setting, `XLA_FLAGS` / `LIBTPU_INIT_ARGS` and every source under `diffusers_tpu/backends` and `diffusers_tpu/kernels`, so a change writes new files instead of loading a stale program. A narrower hash once reused a stale DiT program whose output differed from a fresh compile (c770–c772); after upgrading anything else (diffusers, torch_tpu internals), clear the directory.

| Fresh process / 新进程 | run 0 | run 1 | Output / 输出 |
| :--- | :---: | :---: | :---: |
| `t2va`, cache only / 只有缓存 | 19.4–21.8 s | 7.7 s | — |
| `t2va`, saved programs / 读存档 | **8.0–9.9 s** | 7.6–8.0 s | bit-identical / 逐位一致 |
| `ref2va`, saved programs / 读存档 | **30.4–31.7 s** | 28.7 s | bit-identical / 逐位一致 |

Rank 0 writes one copy that every rank loads (the per-rank copies differed only in a few bytes). With saved programs the AOTAutograd entries (`TORCHINDUCTOR_CACHE_DIR`) and tier-3's large files are no longer read, so one shape needs only the program files plus tier-3's small files: `t2va` 0.14 + 0.23 = 0.37 GB, `ref2va` 0.12 + 0.43 = 0.54 GB (was 2.45 GB), warm run 0 unchanged and output bit-identical (c681).

把编好的程序存盘(`DT_AOT_PERSIST=<目录>`,默认关):第一个进程用 `aot_compile` + `save_compiled_function` 写下每个分组程序,之后的进程用 `torch.compiler.load_compiled_function` 读回,跳过 Dynamo 和 AOTAutograd。文件名包含形状、torch / torch_tpu 版本、全部 `DT_*` 设置、`XLA_FLAGS` / `LIBTPU_INIT_ARGS` 以及 `diffusers_tpu/backends`、`diffusers_tpu/kernels` 下全部源码的哈希,任一变化都会写新文件,不会读到旧程序。早先哈希范围较窄时,曾复用到一份输出与现编不同的旧 DiT 程序(c770–c772);升级其他依赖(diffusers、torch_tpu 内部)后请清空该目录。rank 0 写一份、所有 rank 共用(各 rank 的副本只差几个字节)。有了存档就不再读 AOTAutograd 条目和 tier-3 的大文件,一个形状只需存档加 tier-3 小文件:`t2va` 0.14 + 0.23 = 0.37 GB,`ref2va` 0.12 + 0.43 = 0.54 GB(原来 2.45 GB),暖启动 run 0 不变、输出逐位一致(c681)。

> **Why `Opt-2` (`DT_RESIDENT_TEXT=1`) is disabled on `v6e-8`**:
> Unlike `v7x-8` (95 GiB HBM per TensorCore device), each `v6e` chip has 32 GiB HBM. Keeping the `7.3 GiB` sharded Text Encoder resident alongside the `7.5 GiB` sharded DiT and VAE leaves insufficient HBM headroom for the `103,989`-token `768p` denoising activations, so `torchtpu_h3.py` enables `DT_RESIDENT_TEXT` automatically only on `v7x` (`TORCH_TPU_TOPOLOGY == "2,2,1,2"`).

### 3.1 SparseCore Collective Offload + `TP-QKV / FSDP` + `Q-Slab` Overlap (2026-12-21, `libtpu 0.0.55`) / SparseCore 通信卸载与 `TP-QKV / FSDP + Q-Slab` 重叠优化

Previously (`libtpu 0.0.52 / 0.0.53`), `--post-attn-pipe` gained nothing on `v6e-8` (`124.6 / 123.1 s` vs `124.8 / 122.7 s`) because default windowed einsum and synchronous TensorCore collectives prevented XLA from overlapping ICI collectives with TensorCore compute.

Upgrading to **`libtpu 0.0.55`** and pairing three mechanisms unlocks near-complete compute/communication overlap across all three backends on `v6e-8` (`768×1344`, 345 frames, 20 steps, warm unprofiled wall-clock):

1. **SparseCore Collective Offload & Scheduler Flags**: disable windowed einsum (`--xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000`), enable SparseCore offload for `all_reduce`, `all_gather`, `2d_all_gather`, and `dense_all_to_all`, enable the 5 LHS/SparseCore concurrency flags (`concurrent_sparse_core_offloading`, `sparse_core_offload_queuing_in_lhs`, `scheduler_using_real_cost_model`, `use_aggressive_scheduling`, `enable_scheduler_memory_pressure_tracking`), and set `--xla_tpu_scoped_vmem_limit_kib=65536`.
2. **TP-QKV + Block-Level FSDP `to_out` / `FFN` (Zero `all_reduce`)**: keep `Q/K/V` in head-sharded TP, gather `to_out` and `FFN` weights once per block on SparseCore (`99.5%` hidden behind compute), and keep `norm1`/`norm2`/segmented modulation/residual updates sharded across `1/8` of the sequence rows. This cuts per-block ICI volume `~3×` (`5.25 GB -> ~1.77 GB/block`) compared to pure Activation TP (`2× all_reduce`), and in `torch_tpu` eliminates the `aot-group 5` SplashAttention regression triggered by SparseCore `all_reduce`.
3. **Q-Slab Attention + Post-Attention Pipelining (`k=6`, `SLAB_CARRY=1`)**: split the padded `Q` sequence into `k=6` aligned slabs (`block_q=2048`) so per-slab `all_to_all` / `all_gather` and post-attention `to_out` + SwiGLU FFN execute behind the next slab's `SplashAttention` (`sdpa_sparse.for_slab` preserves the same overlap in `--lossy` sparse mode).

早期在 `libtpu 0.0.52 / 0.0.53` 下，`--post-attn-pipe` 在 `v6e-8` 上几乎无收益（`124.6 / 123.1 s` vs `124.8 / 122.7 s`），原因是默认的 windowed einsum 与同步 TensorCore 通信阻塞了计算/通信重叠。升级至 **`libtpu 0.0.55`** 并组合以下三项机制后，三大后端在 `v6e-8`（`768×1344`、345 帧、20 步，热请求墙钟）均实现接近硬件算力天花板的重叠效率：

1. **SparseCore 集合通信卸载与调度参数**：关闭 windowed einsum（`threshold=1000000`），开启 `all_reduce`、`all_gather`、`2d_all_gather`、`dense_all_to_all` 的 SparseCore 卸载及 5 项 LHS/SparseCore 并发调度参数，并设置 `scoped_vmem=64 MiB`。
2. **TP-QKV + 块级 FSDP `to_out` / `FFN`（零 `all_reduce`）**：`Q/K/V` 保持按头 TP，每块预先由 SparseCore `all_gather` 汇聚 `to_out` 与 `FFN` 权重（`99.5%` 被计算掩盖），同时 `norm1/norm2`/分段调制/残差更新仅在 `1/8` 序列行上执行；相比纯激活 TP（每块 2 次 `all_reduce`），单块 ICI 通信量降低约 `3×`（`5.25 -> 1.77 GB`），且在 `torch_tpu` 中彻底规避了 SparseCore `all_reduce` 在 `aot-group 5` 下触发的 SplashAttention 性能悬崖。
3. **Q-Slab 注意力与后注意力流水（`k=6` + `SLAB_CARRY=1`）**：将补齐后的 `Q` 序列切为 `k=6` 段对齐 `block_q=2048` 的子块，把每段的 `all_to_all`/`all_gather` 及 `to_out` + SwiGLU FFN 隐藏在后续段的 `SplashAttention` 之后（`--lossy` 稀疏模式下由 `sdpa_sparse.for_slab` 无缝衔接）。

| Backend / 后端 | Configuration / 优化配置 | Total (`run 1` / warm) | Breakdown (`denoise + decode`) | Speedup vs Same-Boot | Quality / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **JAX** | `libtpu 0.0.53.2` baseline (`run_h3_jax.sh`) | `104.6 s` *(prior `110.0 s`)* | `98.9 + 5.0 s` | `1.000×` | Reference (`DiT_W 46.7 s`) |
| **JAX** | `libtpu 0.0.55` + SparseCore/LHS flags + `vmem64` + `--segments` | `97.2 s` | `92.5 + 4.2 s` | `1.076×` | `PSNR 22.53 dB` (`DiT_W 35.6 s`) |
| **JAX** | + `DT_JAX_QKV_MODE=fsdp`, `DT_JAX_QSLAB=2`, `DT_JAX_SLAB_CARRY=1` | `93.2 s` | `88.4 + 4.1 s` | `1.122×` | `PSNR 20.61 dB` |
| **JAX (Champion)** | + **`DT_JAX_QKV_MODE=tp`, `DT_JAX_QSLAB=6`, `DT_JAX_SLAB_CARRY=1`** | **`90.2 s`** | **`85.1 + 4.2 s`** | **`1.160×`** *(`1.220×` vs `110.0 s`)* | `PSNR 22.01 dB`; XProf `89.65 ms/blk`, exposed comms only `2.80 ms/blk` (`3.1%`, **`96.6%`** of compute floor) |
| **JAX (Lossy)** | Champion + `--cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6` | **`28.8 s`** | **`22.7 + 4.2 s`** | **`1.181×`** *(vs `34.0 s`)* | `sdpa_sparse.for_slab` |
| **`torch_tpu`** | `libtpu 0.0.53.2` baseline (`PIPE=0`, `aot-group 10`) | `122.3 s` *(prior `124.0 s`)* | — | `1.000×` | Reference |
| **`torch_tpu`** | `libtpu 0.0.55` + `Q-slab k=6` + `SLAB_CARRY` + 2× SC `AR` + `aot-group 2` | `101.0 s` | — | `1.211×` | `PSNR 23.76 dB` (`aot-group >= 5` regresses to `106.5 s` with SC `AR`) |
| **`torch_tpu` (Champion)** | + **`DT_TT_FSDP=1` (`TP-QKV + block FSDP`, zero `AR`, `k=6`, `aot-group 5`, `--no-pretranspose`)** | **`97.5 s`** | **`94.5 + 3.0 s`** | **`1.254×`** *(`1.272×` vs `124.0 s`)* | Compile `36.5 s`; `PSNR 18.31 dB`; `aot-group 2`: `100.4 s`, `aot-group 10`: `104.7 s`, `--pretranspose`: `98.0 s` |
| **`torch_tpu` (Lossy)** | Champion + `SPARSE_SLAB_OPS` (`--cache-threshold 0.20 --sparse-window 16 --sparse-dense-steps 6`) | **`32.1 s`** | **`29.0 + 3.1 s`** | **`1.231×`** *(vs `39.5 s`)* | Beats prior JAX lossy (`34.0 s`) by `-1.9 s` |
| **`torchax`** | `libtpu 0.0.53.2` baseline (`run_h3_torchax.sh`, `vmem96`, `SC_AG=false`) | `109.0 s` *(prior `110.0 s`)* | `decode 5.4 s` | `1.000×` | Warmup/compile `642.1 s` |
| **`torchax`** | `libtpu 0.0.55` + SparseCore/LHS flags + `vmem64` + `pad2048` + `block_kv=4096` | `104.3 s` | `decode 4.1 s` | `1.045×` | Warmup `187.3 s` (`3.43×` faster compile), `PSNR 19.74 dB` |
| **`torchax` (Pure Traced)** | + **`DT_QK_BARRIER=0`** | **`103.5 s`** | `decode 4.1 s` | **`1.053×`** | Warmup **`187.1 s`**, `PSNR 20.19 dB` |
| **`torchax` (`--native-dit`)** | + **`--native-dit` (`block_kv=4096`, `TP-QKV + FSDP + Q-slab k=6`)** | **`98.6 s`** | `decode 4.1 s` | **`1.105×`** | Warmup **`183.7 s`** |

### 3.2 Pallas Kernel, FSDP Shell & Local VAE Deep-Dive (2026-12-23) / Pallas Kernel、FSDP 外壳与本地 VAE 深度优化

Following XProf microsecond profiling against the measured `77.5–78.4 s` pure SplashAttention + MXU kernel floor on `v6e-8`, a second optimization wave pushed **`torch_tpu` past native JAX across all five video benchmarks** while cutting JAX, `jax_server`, and `torchax` end-to-end latencies simultaneously:

基于 XProf 微秒级剖析（对照 `v6e-8` 上实测 `77.5–78.4 s` 的纯 SplashAttention + MXU 硬件下限），第二轮全栈优化使 **`torch_tpu` 在全部 5 项视频基准上反超原生 JAX**，同时同步压低了 JAX、`jax_server` 与 `torchax` 的端到端耗时：

1. **Static Cauchy-Schwarz `fixed-m` + `Q`-scale folding & `kv_mask_last_only=1`**: replaces per-step `K`-centering and norm reductions on safe blocks (`35/50` group-level, `40/50` with `DT_TT_PER_BLOCK_STATIC_M=1`) and eliminates the `v6e` `block_kv=4096` `has_pad` masking cliff across both dense (`splash.py`) and sparse (`sparse_splash.py`) Pallas kernels (`ref2va` lossy `44.8 -> 33.5 s`).
2. **`torch_tpu` DiT & Outer Shell Cleanup (`DT_TT_ADALN_PRECOMPUTE=1`, `DT_BUCKET_ALIGN_TOTAL=1`, `DT_TT_SPLIT_FF_PROJ=1`, `DT_TT_COMPILE_SHELL=1`)**: removes 13B AdaLN weight reads + 50 AGs/step, aligns total sequence to 256 (`%slice 10016->10014` `0.69 -> 0.00 ms/blk`), splits BF16 `ff_proj` before AG (`4×/blk %copy` `0.59 -> 0.00 ms/blk`), pre-slices `proj_out`/`audio_proj_out`, and fuses head/tail into compiled graphs (`100.0%` TPU duty, `-0.6–0.7 s`).
3. **VAE & Audio Decode Overhaul**: BHSD-first 64-lane matmul RoPE + Pallas `op_vae_sm12` + `DT_VAE_TPU_UINT8=1` (`PSNR 62.60 dB` vs CPU FP32) + `--vae-tile-overlap-px 32` (`PSNR 45.00 dB` vs `64`) + `DT_COMPILE_AUDIO_VAE=1` (`556 ms` eager audio spillover -> `0 ms`) on `torch_tpu` (`decode 3.1 -> 1.9–2.0 s`), and replicated device-local `shard_map` `1024×1024` `static_m=12` VAE across `jax_pipeline`, `jax_server` (`decode 3.8 -> 1.7–1.8 s`), and `torchax` (`decode 9.8 -> 1.9 s`).
4. **Chip-Adaptive Q-Slab Scheduling**: on `v6e-8`, JAX peaks with `DT_JAX_QSLAB_SCHEDULE=ramp` + `DT_JAX_QSLAB_PIPE_BARRIER=2` + `DT_JAX_REPL_X0=1` (**`86.0 s`**, eliminating 31 TC `collective-permute` ops at step entry), while `torch_tpu` peaks with `tail8k` + `DT_TT_QSLAB_PIPE_BARRIER=0` + `DT_TT_SHARD_TAIL=1` + 8-aligned `1797->1800` VAE sequence padding + `DT_VAE_COMPILE_UINT8=1` (**`85.5 s`** `aot-group 10` / **`85.6 s`** `aot-group 5`, `vae_decode 1.8 s`).
5. **Model-Agnostic Online Block-Mean Top-K Sparse Splash (`--sparse-topk`)**: adapted block-mean dynamic sparse attention (inspired by SpargeAttn) onto the TPU Pallas `sparse_splash` kernel (`kv_table_dyn` with per-head dynamic routing tables, XLA CSE-hoisted `k_bar`, mandatory global conditioning + self-diagonal blocks, ascending index sort for `fixed-m` tail safety) across both **JAX** and **`torch_tpu`**. On `v6e-8` (`facebook/dinov2-base` against each backend's BF16 lossless output, `nan=0`), `--sparse-topk` requires zero video-layout hardcoding and achieves a better speed–quality Pareto curve than fixed `--sparse-window 16`:
   - **`torch_tpu`**: `--sparse-window 16` (`47%` KV blocks) **`24.0 s`** (`PSNR 15.51 dB`, `DINOv2 0.9467`) vs `--sparse-topk 0.35` (`35%`) **`23.8 s`** (`0.9437`), `0.30` (`31%`) **`23.3 s`** (`15.54 dB`, `0.9456`), `0.25` (`23%`) **`22.3 s`** (`15.53 dB`, `0.9443`), `0.20` (`19%`) **`21.8 s`** (`15.55 dB`, `0.9437`).
   - **Native JAX**: `--sparse-window 16` (`47%`) **`25.1 s`** (`denoise 22.2 s`, `DINOv2 0.9362`) vs `--sparse-topk 0.40` (`38%` shared) **`25.4 s`** (`0.9397`), `0.35` (`35%` per-head) **`24.8 s`** (`denoise 21.8 s`, `0.9386`), `0.30` (`31%`) `denoise 21.3 s` (`0.9401`), `0.25` (`23%`) **`24.4 s`** (`denoise 20.3 s`, `DINOv2 0.9397`).

| Backend / 后端 | Milestone Configuration / 优化配置 | `t2va` Lossless | `t2va` Lossy | `ref2va` Lossless | `ref2va` Lossy | `Pika-H3-Flex` | Notes / Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`torch_tpu`** | 2026-12-21 baseline (`DT_TT_FSDP=1`, `k=6`, `aot-group 5`) | `97.5 s` | `32.1 s` | `164.9 s` | `57.7 s` | `46.6 s` | Prior `libtpu 0.0.55` |
| **`torch_tpu`** | + `AdaLN precomp` + `static_m` + `kv_mask_last_only` + `align256` + `split ff_proj` + BHSD 64-lane VAE (`ov32`) + compiled audio | `86.6 s` *(`86.4 s` per-blk `static_m`)* | `24.4 s` | `110.3 s` | **`33.5 s`** | `29.0 s` | `nan=0`, `uint8 PSNR 62.60 dB`, `ov32 PSNR 45.00 dB` |
| **`torch_tpu` (Champion)** | + **`DT_TT_COMPILE_SHELL=1`** (`aot-group 5` / `aot-group 10`) | **`85.9 s`** / **`85.8 s`** | **`24.2 s`** | **`109.9 s`** | `34.3 s` | **`28.8 s`** | `100.0%` TPU duty, DiT `83.50 s` (`~7%` from `78.4 s` kernel floor) |
| **JAX (Champion)** | `ramp` + `pb=2` + `static_m` + `kv_mask_last_only` + local `shard_map` VAE (`1024×1024`, `ov32`) | **`86.5 s`** | **`26.1 s`** | **`111.2 s`** | **`38.4 s`** | **`29.6 s`** | Includes prompt/ref encode + audio (`-53` to `-63 dBFS`), `nan=0` |
| **`jax_server` (Resident)** | Q-slab + `kv_mask_last_only` + replicated local `shard_map` VAE (`--no-audio`) | **`89.6 s`** | **`26.1 s`** | **`112.9 s`** | — | — | Warm decode `1.7–1.8 s` (down from `3.8–3.9 s`) |
| **`torchax`** | Pure traced / `--native-dit` (`FULL_LANE_ROPE` + `optimize_for_inference` + `segments` + local VAE) | `101.8 s` / **`90.5 s`** | `34.8 s` | `186.7 s` | `51.6 s` | `38.5 s` | `--native-dit` DiT `84.1 s` + decode `1.9 s` |

### 3.3 W8A8 INT8 Q-Slab FSDP & Multi-Run Tile-Sharded VAE (2026-12-24) / W8A8 INT8 Q-Slab FSDP 与多轮 Tile 分片 VAE

On exact H3 Q-slab GEMM shapes on `v6e`, BF16 reaches `843.5 TFLOPS`, FP8 E4M3 drops to `704.3 TFLOPS` (no native FP8 MXU), and **INT8 reaches `1,380.3 TOPS`** (`1.46×–2.08×` faster). SplashAttention stays in BF16 because `v6e` attention is VPU-bound on `exp` (microbenchmarked INT8 QK `4.54 ms` / QKPV `4.64 ms` vs BF16 `4.38 ms` at `S=53,248`). `--int8` quantizes only the 6 DiT block linears (`to_q/k/v`, `to_out`, `ff.proj`, `ff.out`) with per-output-channel weight scales and per-row dynamic activation scales (`int32` accumulation), keeping text encoder, VAE, audio, and multi-chip `adaln_proj` in BF16.

在 `v6e` 的 H3 Q-slab GEMM 实测中，BF16 为 `843.5 TFLOPS`，FP8 E4M3 反而降至 `704.3 TFLOPS`，而 **INT8 达 `1,380.3 TOPS`**（快 `1.46×–2.08×`）。SplashAttention 保持 BF16（`v6e` 受限于 VPU `exp`，`S=53,248` 下 INT8 QK `4.54 ms` 慢于 BF16 `4.38 ms`）。`--int8` 仅量化每个 DiT block 的 6 个线性层（逐输出通道权重 scale + 逐行动态激活 scale、`int32` 累加），文本编码器、VAE、音频与多卡 `adaln_proj` 保持 BF16。

1. **1-byte pre-AG `h1` + 1-D squeezed scales**: `optimization_barrier` prevents GSPMD from hoisting `all-gather` above `f32 -> s8/fp8` (removing `133.8 ms/step` replicated `convert`), and squeezing `(B, L, 1)` to 1-D (`(B, L)` for `B > 1`) avoids 128-lane TPU padding (`4.08 GB/step` padded zeros). In `torch_tpu`, padding 1-D `f32` scales to a multiple of 256 elements (`1248 -> 1280` on the tail slab) keeps them on async SparseCore AG and eliminates 50× synchronous TC `all-reduce` (`21.69 -> 0.00 ms/step`).
2. **Global `row_amax` & replicated `ff.proj` scales**: under `DT_TT_FSDP=1`, row-parallel `to_out` and `ff.net[2]` sync per-output-channel `amax` across TP ranks at load time so all-gathered weight slices share one exact scale; in JAX, replicating `ff.proj.weight_scale` (`5.6 MB` across 50 blocks) drops 50 synchronous 1-D AGs (exposed AG wait `71.7 -> 0.5 ms/step`, SC0 AG busy `643.8 -> 214.2 ms/step`).
3. **Scale-invariant Q/K + double `bf16` barrier around `swapaxes`**: skipping `x_scale` on Q/K before `RMSNorm` (exact up to `eps=1e-5`) improved `torch_tpu` dense `PSNR 15.67 -> 17.99 dB` (`DINOv2 0.9688 -> 0.9727`, `79.9 -> 79.8 s`). In JAX, placing `bf16` `optimization_barrier`s both before and after `swapaxes(1, 2)` keeps Q/K dots single-output `bf16`, blocks `RMSNorm`'s `f32` hoist across `swapaxes`, and preserves `S_i` on the 8-aligned sublane dim (`denoise 79.6 -> 78.6 s`, `gen 80.6 s` `flat` / `81.1 s` `ramp`). Running `RMSNorm` before `swapaxes` on `(B, L, 7, 128)` regressed both backends (`+2.6 s` `torch_tpu`, `+1.1 s` JAX) and was reverted.
4. **Multi-run tile-sharded VAE on `v6e-8`**: `jax_pipeline.py` previously disabled `decode_tile_shard` for `--runs > 1` on all `<48 GiB` devices (lumping 32 GiB `v6e` with 16 GiB `v5e`). On `v6e-8` with `--adaln-host` (non-MoE), resident DiT + replicated VAE use only `6.5 GiB/chip` (BF16) / `4.3 GiB/chip` (INT8), cutting warm decode from `4.1 -> 1.8 s` (`-2.3 s`). Smaller/16 GiB/MoE configs keep TP decode with `vae_tile_batch=4` (avoiding the `8` OOM).
5. **All-backend parity**: `jax_server --int8` (`84.4 s` dense / `24.0 s` lossy) and `torchax --native-dit --int8` (`85.6 s`, releasing duplicate BF16 `self._params` to save `2.22 GiB/chip`); also added `--vae-tile-overlap-px` alias on `torchax_pipeline.py` (forwarded to `VideoDecoder`). `DT_TT_XBLK_H1_PREFETCH=1` with `--int8` verified neutral (`79.8 s`, identical `PSNR 17.99 dB` / `DINOv2 0.9727`), and `disable_bounds_checks=True` on `splash.py` was neutral (`12.14 -> 12.12 ms`, left off). `torch_tpu` W8A8 `--fp8` inside `DT_TT_FSDP=1` is also wired (`v7x-8` re-benchmark pending).

`torch_tpu --int8` `t2va` lossy sweep (`--cache-threshold 0.20`, `768×1344`, 345f / 14.4 s, single prompt `seed=42`, `nan=0`; `--sparse-dense-steps 6` stays the conservative default — inspect `d4`/`d2` visually on your own prompts):

| Config / 配置 | Warm `run 1` | DINOv2 | PSNR | Audio (dBFS) |
| :--- | :---: | :---: | :---: | :---: |
| BF16 `--sparse-window 16`, `dense-steps 6` (ref) | 24.0 s | 0.9467 | 15.51 dB | — |
| `--int8 --sparse-topk 0.25`, `dense-steps 6` | 20.0 s | 0.9470 | 15.63 dB | -55.1 / -55.6 |
| `--int8 --sparse-topk 0.20`, `dense-steps 6` | 19.4 s | 0.9461 | 15.62 dB | -55.1 / -55.5 |
| `--int8 --sparse-topk 0.15`, `dense-steps 6` | 18.9 s | 0.9445 | 15.61 dB | -55.1 / -55.5 |
| `--int8 --sparse-topk 0.25`, `dense-steps 4` *(same as `5`/`3`)* | 17.3 s | 0.9478 | 15.41 dB | -54.3 / -54.6 |
| `--int8 --sparse-topk 0.20`, `dense-steps 4` | 16.7 s | 0.9471 | 15.36 dB | -54.6 / -54.9 |
| `--int8 --sparse-topk 0.15`, `dense-steps 4` | 16.0 s | 0.9427 | 15.35 dB | -54.2 / -54.7 |
| `--int8 --sparse-topk 0.25`, `dense-steps 2` | 14.6 s | 0.9297 | 14.98 dB | -54.4 / -54.5 |

### 3.4 Per-Branch Splash `block_kv` & Default `DT_JAX_ULY_O_QUANT=1` (2026-12-25) / 分支独立 Splash `block_kv` 与默认 `DT_JAX_ULY_O_QUANT=1`

Measured on `v6e-8` (`768×1344`, 345 frames, 20 steps) with `jax 0.12.1`, `libtpu 0.0.55`, `diffusers 0.43.0`, and `torch-tpu 0.3.0` + `torch 2.15.0+cpu` (`requirements/torchtpu.txt` remains pinned to `0.2.0`). JAX rows use `DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0` (E2E is the best warm run — `run 1` of 2, or `run 2` of 3 for `sm=11264, hyb=5120` — with video decode `1.8 s`, except `1.9 s` for `--int8` `sm=14336`; Denoise shows the best denoise across runs, with all runs in Notes); PSNR and DINOv2 are scored against the same-run JAX BF16 `DT_SPLASH_SM_BKV=0` reference. On `v6e-8`, `static_m` blocks already select the fixed-only Splash kernel by default, so `DT_SPLASH_SM_BKV` widens only the fixed-only branch while keeping hybrid blocks at `4096`.

测于 `v6e-8`（`768×1344`、345 帧、20 步），`jax 0.12.1`、`libtpu 0.0.55`、`torch-tpu 0.3.0` + `torch 2.15.0+cpu`。JAX 行使用 `flat` + `pb=0`（E2E 为最优暖请求，即 2 次中的 `run 1`，`sm=11264, hyb=5120` 为 3 次中的 `run 2`；视频解码 `1.8 s`，`--int8` `sm=14336` 为 `1.9 s`；Denoise 为各次最优去噪，完整记录见 Notes）；`v6e-8` 上 `static_m` block 默认已走 fixed-only Splash 分支，因此 `DT_SPLASH_SM_BKV` 仅放大该分支，hybrid 保持 `4096`。

| Backend & Mode / 后端与模式 | Config / 配置 | E2E | Denoise | PSNR | DINOv2 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| JAX BF16 | `sm=0` (`4096`, ref) | 85.6 s | 83.6 s | ref | ref | Default `ramp` was `86.0 s` |
| JAX BF16 | `DT_SPLASH_SM_BKV=8192` | **84.7 s** | 82.7 s | 23.55 dB | 0.9882 | Recommended (runs `82.7 / 82.8 s`) |
| JAX BF16 | `DT_SPLASH_SM_BKV=10240` | 84.8 s | 82.9 s | 23.56 dB | 0.9893 | — |
| JAX BF16 | `DT_SPLASH_SM_BKV=11264` | 84.6 s | 82.6 s | 21.65 dB | 0.9847 | Runs `82.6 / 82.7 s` |
| JAX BF16 | `DT_SPLASH_SM_BKV=14336` | 87.3 s | 85.2 s | 20.40 dB | 0.9805 | Past program-size cliff |
| JAX `--int8` | `sm=0`, `DT_JAX_ULY_O_QUANT=0` | 78.8 s | 76.9 s | — | — | Prior `flat` `80.6 s`, `ramp` `81.1 s` |
| JAX `--int8` | `sm=0`, `DT_JAX_ULY_O_QUANT=1` | 78.5 s | 76.6 s | 15.39 dB | 0.9437 | Bit-exact vs `oq=0` (`max_abs=0.0`); now default |
| JAX `--int8` | `DT_SPLASH_SM_BKV=8192` | **77.9 s** | 75.9 s | 18.40 dB | 0.9723 | Recommended; program HBM `2.69 GiB/chip` |
| JAX `--int8` | `DT_SPLASH_SM_BKV=10240` | 78.6 s | 76.1 s | — | — | Runs `76.1 / 76.7 s` |
| JAX `--int8` | `DT_SPLASH_SM_BKV=11264` | 78.5 s | 75.8 s | 14.62 dB | 0.9442 | Runs `75.8 / 76.6 s`; `2.69 GiB/chip` |
| JAX `--int8` | `sm=11264`, `hyb=5120` | 77.9 s | 75.8 s | — | — | Runs `75.8 / 76.5 / 75.9 s` |
| JAX `--int8` | `DT_SPLASH_SM_BKV=12288` | 82.3 s | 79.7 s | 16.43 dB | 0.9539 | Runs `79.7 / 80.4 s`; program HBM jumps to `3.47 GiB/chip` |
| JAX `--int8` | `DT_SPLASH_SM_BKV=14336` | 80.9 s | 78.2 s | — | — | Runs `78.2 / 79.0 s`; `dec=1.9 s` |
| JAX `--int8` `topk 0.25` | `DT_JAX_ULY_O_QUANT=0` | 20.1 s | 18.1 s | — | — | Runs `18.2 / 18.1 s` |
| JAX `--int8` `topk 0.25` | `DT_JAX_ULY_O_QUANT=1` | **20.0 s** | 18.0 s | — | — | Bit-exact vs `oq=0` (`max_abs=0.0`) |
| `torch_tpu` `--int8` | `sm=0` (`35/50` `static_m`) | 78.2 s | — | — | — | `DT_AOT_PERSIST=""` (see note) |
| `torch_tpu` `--int8` | `DT_SPLASH_SM_BKV=8192` | **78.0 s** | — | — | — | `DT_AOT_PERSIST=""` (see note) |

- **Why `8192` (and not `>= 12288`)**: between `11264` and `12288`, compiled program HBM observed in full-graph E2E jumps from `2.69` to `3.47 GiB/chip` and denoise regresses by `~3.9 s`. `8192` captures the gain with the tightest run-to-run variance and headroom below that cliff.
- **Scheduler flags on `v6e-8`**: unlike `v7x-8`, Mosaic LLO scheduler overrides gave at most `0.16%` gain on `v6e-8` attention at `bkv=4096` (up to `-0.32%` at `bkv=2048`), while other tested presets were slower (e.g. `no_lp` on hybrid `+1.21%`, and up to `+28–29%` on other scheduler variants); keep `DT_SPLASH_SM_LLO=base`.
- **`torch_tpu` caveat**: the `78.2 -> 78.0 s` pair above ran with `DT_AOT_PERSIST=""` (`35/50` `static_m`); re-measured with `DT_AOT_PERSIST` enabled in §3.5 (`77.9 s`, and `76.8 s` with `DT_QKV_INT8_W3D=1`).
- **`DT_JAX_ULY_O_QUANT=1`**: now enabled by default for quantized (`--fp8` / W8A8 `--int8`) Q-slab runs (no effect on BF16 or whole-stream TP8; causes a one-time JAX compile-cache miss vs `0`).

```bash
# JAX H3-Video BF16 (84.7 s) / --int8 (77.9 s)
DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 DT_SPLASH_SM_BKV=8192 \
  bash scripts/run_h3_jax.sh t2va --runs 2
DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 DT_SPLASH_SM_BKV=8192 \
  bash scripts/run_h3_jax.sh t2va --runs 2 --int8

# torch_tpu H3-Video --int8 (78.0 s measured with DT_AOT_PERSIST=""; keep DT_AOT_PERSIST set for normal runs)
DT_SPLASH_SM_BKV=8192 bash scripts/run_h3_torchtpu.sh t2va --runs 2 --int8
```

### 3.5 3D-Weight QKV (`w3d`), `cond` & `DT_AOT_PERSIST` (2026-12-31) / 3D 权重 QKV、`cond` 与 AOT 复测

Measured on `v6e-8` (`768×1344`, 345 frames, 20 steps, `--runs 2`, `DT_SPLASH_SM_BKV=8192`, `jax 0.12.1`, `libtpu 0.0.55`, `torch-tpu 0.3.0` + `torch 2.15.0+cpu`, all `nan=0`). JAX rows use `flat` + `pb=0` (E2E is warm `run 1`, decode `1.8 s`, audio `-53 dBFS` BF16 / `-52 dBFS` INT8; scored vs same-session JAX BF16 `sm=8192`). All `torch_tpu` rows have `DT_AOT_PERSIST` enabled (`aot-group 5`, `35/50` `static_m` unless noted; E2E is warm `run 1`).

测于 `v6e-8`（`768×1344`、345 帧、20 步、`--runs 2`、`DT_SPLASH_SM_BKV=8192`、`jax 0.12.1`、`libtpu 0.0.55`、`torch-tpu 0.3.0` + `torch 2.15.0+cpu`，全部 `nan=0`）。JAX 行使用 `flat` + `pb=0`（E2E 为暖 `run 1`，解码 `1.8 s`，对照同场 JAX BF16 `sm=8192`）；所有 `torch_tpu` 行均开启 `DT_AOT_PERSIST`（`aot-group 5`，除注明外 `35/50` `static_m`，E2E 为暖 `run 1`）。

| Backend & Mode / 后端与模式 | Extra config (on `sm=8192`) | E2E | Denoise | PSNR | DINOv2 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| JAX BF16 | base (ref) | 84.6 s | 82.7 s | ref | ref | Runs `82.8 / 82.7 s` |
| JAX BF16 | `DT_QKV_BF16_W3D=1` | **83.2 s** | 81.2 s | 19.69 dB | 0.9723 | Recommended; runs `81.2 / 81.3 s` |
| JAX BF16 | `DT_SPLASH_FIXED_ONLY=cond` | 84.8 s | 82.8 s | 15.46 dB | 0.9462 | No gain; keep `0` |
| JAX `--int8` | base | 78.0 s | 75.9 s | 19.01 dB | 0.9748 | Runs `75.9 / 76.0 s`, `mean=161.75` |
| JAX `--int8` | `DT_SPLASH_FIXED_ONLY=cond` | 78.0 s | 76.0 s | 18.76 dB | 0.9652 | No gain; keep `0` |
| JAX `--int8` | `DT_QKV_INT8_W3D=1` | **76.8 s** | 74.7 s | 19.01 dB | 0.9748 | Recommended; runs `74.7 / 74.8 s`, `mean=161.75` |
| `torch_tpu` BF16 | base (ref) | 83.8 s | — | ref | ref | Prior `85.5 s` without `sm=8192` |
| `torch_tpu` BF16 | `DT_QKV_BF16_W3D=1` | **83.4 s** | — | 23.25 dB | 0.9926 | Recommended; vs `torch_tpu` BF16 base |
| `torch_tpu` `--int8` | base | 77.9 s | — | 13.69 dB | 0.9443 | Scored vs JAX BF16 base; closes AOT caveat |
| `torch_tpu` `--int8` | `perblk + cond + COND_KVLEN=1` | 78.0 s | — | 13.78 dB | 0.9468 | `40/50` `static_m`, vs JAX BF16; cold `run 0` `211.5 -> 316.5 s` |
| `torch_tpu` `--int8` | `DT_QKV_INT8_W3D=1` | **76.8 s** | — | 17.06 dB | 0.9696 | Recommended; vs `torch_tpu` BF16 base |

- **INT8 `w3d` exactness**: `fp8_qkv_proj_bhsd` accumulates `int8 × int8` in `int32` before converting to `float32`. Single-chip `v6e` parity against the 2D `torch_tpu` INT8 Q/K (no-scale) and V ops gave `max_abs=0.0` for both (`(1, 7, 2048, 128)`), and JAX `--int8` with `DT_QKV_INT8_W3D=1` matched the base run on `mean`, PSNR and DINOv2.
- **Keep `cond` off on `v6e-8`**: `DT_SPLASH_FIXED_ONLY=cond` showed no speedup in any of the three modes and added ~105 s of cold compile on `torch_tpu` (with `DT_TT_PER_BLOCK_STATIC_M=1`).

```bash
# JAX H3-Video BF16 (83.2 s) / --int8 (76.8 s)
DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 DT_SPLASH_SM_BKV=8192 DT_QKV_BF16_W3D=1 \
  bash scripts/run_h3_jax.sh t2va --runs 2
DT_JAX_QSLAB_SCHEDULE=flat DT_JAX_QSLAB_PIPE_BARRIER=0 DT_SPLASH_SM_BKV=8192 DT_QKV_INT8_W3D=1 \
  bash scripts/run_h3_jax.sh t2va --runs 2 --int8

# torch_tpu H3-Video BF16 (83.4 s) / --int8 (76.8 s), with DT_AOT_PERSIST enabled
DT_SPLASH_SM_BKV=8192 DT_QKV_BF16_W3D=1 bash scripts/run_h3_torchtpu.sh t2va --runs 2
DT_SPLASH_SM_BKV=8192 DT_QKV_INT8_W3D=1 bash scripts/run_h3_torchtpu.sh t2va --runs 2 --int8
```

## 4. MiniMax-H3-Image on `v6e-8` / `v6e-8` 上的 MiniMax-H3-Image

Warm requests, end to end (text encoding, six DiT steps, decode). Default TP8 launcher below; see [§4.1](#41-replicated-weight-ulysses-8--torch_tpu-4k-parity-2026-12-24--权重复制-ulysses-8-与-torch_tpu-4k-追平) for opt-in `--ulysses` (4K `1.215 s` JAX / `1.234 s` `torch_tpu`, 2K `0.294 s` / `0.307 s`) and tuned `torch_tpu` TP8 (`2.108 s` BF16 / `2.060 s` `--int8`), and [§4.2](#42-4k-splash-block_kv-tuning-2026-12-25--4k-splash-block_kv-调优) for 4K Splash `block_kv` tuning (`1.175 s` JAX / `1.206 s` `torch_tpu`). / 暖请求,端到端(文本编码、六步 DiT、解码)。下表为默认 TP8 启动脚本;可选 `--ulysses`(4K `1.215 s` JAX / `1.234 s` `torch_tpu`,2K `0.294 s` / `0.307 s`)与调优后的 `torch_tpu` TP8(`2.108 s` BF16 / `2.060 s` `--int8`)见 [§4.1](#41-replicated-weight-ulysses-8--torch_tpu-4k-parity-2026-12-24--权重复制-ulysses-8-与-torch_tpu-4k-追平),4K Splash `block_kv` 调优(`1.175 s` JAX / `1.206 s` `torch_tpu`)见 [§4.2](#42-4k-splash-block_kv-tuning-2026-12-25--4k-splash-block_kv-调优)。

| Size / 尺寸 | JAX | `torchax` | `torch_tpu` |
| :--- | :---: | :---: | :---: |
| 2048x2048 t2i | **0.615 s** *(was `0.63 s`; `0.638 s` `--int8`, `DINOv2 0.9961`)* | 0.64 s | **0.652 s** *(**0.647 s** `--int8`, `DINOv2 0.9922`; was `0.69 s`)* |
| 4736x3552 t2i | **2.118 s** *(**2.083 s** `--int8`, `DINOv2 0.9926`; was `2.77 s`)* | 2.80 s | **2.633 s** *(`2.677 s` `--int8`; was `2.95 s`)* |
| 2048x2048 edit, 1 reference / 编辑 | **1.15 s** | 1.18 s | 1.32 s |
| 4096x4096 edit, 1 reference / 编辑 | **2.935 s** *(same 768p ref, was `3.710 s`, `DINOv2 0.9992`; prior ref `3.38 s`)* | — | — |

An image is a 4k-16k-row sequence, so eight-way tensor parallelism is communication-bound. What made the JAX transformer 3.7x faster at 4736x3552 (denoise 7.42 -> 2.03 s BF16, 2.00 s `--int8`), in order:

图像是 4k-16k 行的短序列,8 路张量并行受通信限制。JAX transformer 在 4736x3552 上快 3.7 倍(去噪 7.42 -> 2.03 秒 BF16,2.00 秒 `--int8`)依次来自:

| Change / 改动 | Denoise / 去噪 |
| :--- | :---: |
| Partitioner's default (sequence-sharded stream) / 分区器默认(按序列切的残差流) | 7.42 s |
| `DT_STREAM_SHARD=whole` (residual stream replicated) / 残差流整份复制 | 4.24 s |
| `--full-lane-rope`, `--segments` | 4.01 s |
| Attention output left split by heads (`DT_ATTN_KEEP_HEADS`) / 注意力输出保持按头切 | 3.74 s |
| SwiGLU rows interleaved per chip (`DT_SWIGLU_INTERLEAVE`) / SwiGLU 行按 chip 交错 | 2.99 s |
| `libtpu 0.0.55` + `static_m` + folded Q scale (2026-12-23 baseline, e2e `2.764 s`) | 2.68 s |
| SparseCore offload + `DT_JAX_QSLAB=2` (`pb=0`, `--pad-sequence-to 256`, `bq=2048`; BF16 e2e `2.118 s`, `pad=512` `2.143 s`, `pad=1024` `2.192 s`) | **2.03 s** |
| + W8A8 `--int8` (local-scale `shard_map` `bf16` `psum`; e2e `2.083 s`, `den 1.995 s`, `DINOv2 0.9926`, `PSNR 20.65 dB`) | **2.00 s** |

At 4K (`4736×3552`), neither optimization helps alone: SC offload alone is `3.021 s` e2e (nothing to overlap), `Q-slab k=2` alone without SC is `2.951 s` (TC all-reduce blocks TC compute), `k=2` with `pb=1` is `3.017 s`, `k=3` is `2.747 s`, and `k=4` is `2.853 s` — only pairing SC offload with `Q-slab k=2` (`pb=0`) unlocks **`2.192 s`** (`pad=1024`) / **`2.143 s`** (`pad=512`) / **`2.118 s`** (`pad=256`, `1.31×`, `PSNR 24.46 dB`, `DINOv2 0.9960`). The sweet spot is `~8k` rows per slab: on `4096×4096` edit (`~24k` rows), `k=2` gives `3.474 s` while `k=3` drops `3.710 ->` **`2.935 s`** (`pad=256`, `den 2.567 s`, `PSNR 27.48 dB`, `DINOv2 0.9992`; `pad=512` `2.951 s`, `DINOv2 0.9989`). The same synergy holds on `torch_tpu` (`2.885 s` base, `2.921 s` `--post-attn-pipe` without SC, **`2.633 s`** with SC + `--post-attn-pipe`). At 2K (`4,149` rows), SC offload is slower (`0.681 s` vs `0.615 s`), so `run_h3_image_jax.sh` (`>= 16 MP`, `>= 8` chips; `k=2` t2i, `k=3` with `--reference`) and `run_h3_image_torchtpu.sh` (`>= 4096×4096`) enable the 4K path automatically on `v6e` while keeping 2K on default TC all-reduce.

在 4K（`4736×3552`）下两项必须同时开启：单开 SC 卸载为 `3.021 s`（无计算可重叠），单开 `Q-slab k=2` 不开 SC 为 `2.951 s`（TC all-reduce 阻塞计算），`k=2` + `pb=1` 为 `3.017 s`，`k=3` 为 `2.747 s`，`k=4` 为 `2.853 s`，唯有 SC 卸载 + `Q-slab k=2`（`pb=0`）叠加才降至 **`2.192 s`**（`pad=1024`）/ **`2.143 s`**（`pad=512`）/ **`2.118 s`**（`pad=256`，`1.31×`，`DINOv2 0.9960`）。甜点约为每 slab `8k` 行：`4096×4096` 编辑（约 `24k` 行）下 `k=2` 为 `3.474 s`，`k=3` 从 `3.710` 降至 **`2.935 s`**（`pad=256`，去噪 `2.567 s`，`DINOv2 0.9992`；`pad=512` 为 `2.951 s`）。`torch_tpu` 同理（基线 `2.885 s`，无 SC 单开 `--post-attn-pipe` `2.921 s`，叠加 SC **`2.633 s`**）。2K（`4,149` 行）下 SC 卸载更慢（`0.681 s` vs `0.615 s`），因此 `run_h3_image_jax.sh`（`>= 16 MP`、`>= 8` chip；文生图 `k=2`，带 `--reference` 时 `k=3`）与 `run_h3_image_torchtpu.sh`（`>= 4096×4096`）仅在 `v6e` 4K 时自动开启，2K 保持默认 TC all-reduce。

### 4.1 Replicated-Weight Ulysses 8 & `torch_tpu` 4K Parity (2026-12-24) / 权重复制 Ulysses 8 与 `torch_tpu` 4K 追平

Measured on `v6e-8`, 6 steps, best of steady-state `run 1/2` (edit rows use one `1344×768` reference image; PSNR and `dinov2-base` cosine are against each backend's same-size TP8 BF16 baseline). Versions: JAX `jax 0.12.1`, `libtpu 0.0.55`, `diffusers 0.43.0`; `torch_tpu` `torch 2.15.0+cpu`, `torch-tpu 0.3.0`, `jax 0.12.1`, `libtpu 0.0.55`, `diffusers 0.43.0` (`requirements/torchtpu.txt` remains pinned to `torch_tpu 0.2.0`). All new paths are opt-in; default launcher behavior is unchanged except fixing `apply_rope_full_lane` to keep `rotary = 96` when RoPE tables are padded to 128 lanes and dropping the unused `text_encoder.lm_head` in `torchtpu_h3_image.py`.

测于 `v6e-8`、6 步，取稳态 `run 1/2` 最优（编辑行使用同一张 `1344×768` 参考图；PSNR 与 `dinov2-base` 余弦相似度相对各自后端同尺寸 TP8 BF16 基线）。版本：JAX 为 `jax 0.12.1`、`libtpu 0.0.55`、`diffusers 0.43.0`；`torch_tpu` 为 `torch 2.15.0+cpu`、`torch-tpu 0.3.0`、`jax 0.12.1`、`libtpu 0.0.55`、`diffusers 0.43.0`（`requirements/torchtpu.txt` 仍锁定 `torch_tpu 0.2.0`）。所有新路径均为可选开启；默认路径仅修复了 `apply_rope_full_lane` 在 RoPE 表补齐到 128 通道时应保持 `rotary = 96` 的问题，并在 `torchtpu_h3_image.py` 中释放了未使用的 `text_encoder.lm_head`。

Because `v6e-8` has 32 GiB HBM per chip, replicating all 50 DiT blocks requires `--int8` (`17.94 GiB/chip`; `22.68 GiB` total with `--text-int8`, `27.03 GiB` with BF16 text encoder). In BF16, JAX supports partial replication via `DT_JAX_REPL_BLOCKS` (up to 20/50 pure BF16, or 28/50 with `--text-int8`; 30/50 OOMs). `v32` below means `--xla_tpu_scoped_vmem_limit_kib=32768` (`v6e` only; do not set on `v7x-8`).

由于 `v6e-8` 单卡为 32 GiB HBM，复制全部 50 层 DiT 需要 `--int8`（`17.94 GiB/chip`；配合 `--text-int8` 总占用 `22.68 GiB`，BF16 文本编码器为 `27.03 GiB`）。BF16 下 JAX 可通过 `DT_JAX_REPL_BLOCKS` 部分复制（纯 BF16 20/50 层，加 `--text-int8` 28/50 层，30/50 OOM）。下表 `v32` 指 `--xla_tpu_scoped_vmem_limit_kib=32768`（仅限 `v6e`，不要用于 `v7x-8`）。

**JAX (`v6e-8`)**

| Workload / 场景 | Mode / 模式 | Precision / 精度 | e2e (s) | Warm cond (s) | Denoise (s) | VAE (s) | PSNR (dB) | DINOv2 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4736x3552 t2i | TP8 baseline | BF16 | 2.118 | 2.106 | 2.030 | 0.064 | — | — |
| 4736x3552 t2i | TP8 + Q-tail + fast | BF16 | 2.057 | 2.045 | 1.969 | 0.064 | 27.52 | 0.9979 |
| 4736x3552 t2i | Uly8 (`rb=20/50`) | BF16 | 1.801 | 1.789 | 1.712 | 0.064 | 26.49 | 0.9973 |
| 4736x3552 t2i | Uly8 (`rb=28/50`) | BF16 + TE INT8 | 1.703 | 1.691 | 1.614 | 0.064 | 23.08 | 0.9955 |
| 4736x3552 t2i | Uly8 (`pad=256`, no pair) | INT8 + TE BF16 | 1.243 | 1.231 | 1.155 | 0.064 | 20.67 | 0.9917 |
| 4736x3552 t2i | Uly8 default (`pad=256`) | INT8 + TE INT8 | 1.234 | 1.223 | 1.147 | 0.064 | 24.74 | 0.9958 |
| 4736x3552 t2i | Uly8 (`pad=128`, `v32`) | INT8 + TE INT8 | **1.215** | **1.203** | **1.135** | 0.056 | 23.90 | 0.9965 |
| 4096x4096 t2i | Uly8 (`pad=256`) | INT8 + TE INT8 | 1.237 | 1.224 | 1.147 | 0.066 | — | — |
| 2048x2048 t2i | TP8 baseline | BF16 | 0.615 | 0.605 | 0.583 | 0.018 | — | — |
| 2048x2048 t2i | Uly8 (`k=1`, `pad=128`, no-SC) | INT8 + TE INT8 | **0.294** | **0.284** | **0.262** | 0.018 | 20.82 | 0.9934 |
| 4096x4096 edit | TP8 baseline (`k=3`) | BF16 | 2.936 | 2.724 | 2.568 | 0.066 | — | — |
| 4096x4096 edit | Uly8 (`k=2`, `pad=128`, `v32`) | INT8 + TE INT8 | **1.925** | **1.714** | **1.576** | 0.052 | 26.88 | 0.9970 |
| 2048x2048 edit | TP8 baseline | BF16 | 1.459 | 1.254 | 1.152 | 0.019 | — | — |
| 2048x2048 edit | Uly8 (`k=2`, `pad=256`, SC) | INT8 + TE INT8 | **0.768** | **0.555** | **0.456** | 0.018 | 19.73 | 0.9937 |

**`torch_tpu` (`v6e-8`)**

| Workload / 场景 | Mode / 模式 | Precision / 精度 | e2e (s) | Warm cond (s) | Denoise (s) | VAE (s) | PSNR (dB) | DINOv2 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4736x3552 t2i | TP8 baseline | BF16 | 2.634 | 2.615 | 2.529 | 0.075 | — | — |
| 4736x3552 t2i | TP8 (`q2`, `g25`, Q-tail) | BF16 | 2.139 | 2.121 | 2.035 | 0.075 | 26.50 | 0.9958 |
| 4736x3552 t2i | TP8 (`q2`, `g25`, Q-tail, shell) | BF16 | 2.108 | 2.087 | 1.997 | 0.078 | 23.52 | 0.9956 |
| 4736x3552 t2i | TP8 (`q2`, `g25`, Q-tail, shell) | INT8 | 2.060 | 2.042 | 1.957 | 0.074 | 22.24 | 0.9923 |
| 4736x3552 t2i | Uly8 (`k=2`, `g25`, `pad=256`, `FAST_MASK=0`) | INT8 + TE INT8 | 1.299 | 1.280 | 1.195 | 0.075 | 21.49 | 0.9967 |
| 4736x3552 t2i | Uly8 (`k=2`, `g25`, `pad=128`, `v32`, `FAST_MASK`) | INT8 + TE INT8 | 1.265 | 1.245 | 1.167 | 0.068 | 20.85 | 0.9940 |
| 4736x3552 t2i | + `Q1_BAR=1` | INT8 + TE INT8 | 1.238 | 1.219 | 1.139 | 0.068 | 20.85 | 0.9940 |
| 4736x3552 t2i | + `Q1_BAR=1`, `S0_BAR=1` | INT8 + TE INT8 | **1.234** | **1.214** | **1.136** | 0.068 | 20.85 | 0.9940 |
| 2048x2048 t2i | TP8 baseline | BF16 | 0.654 | 0.638 | 0.616 | 0.019 | — | — |
| 2048x2048 t2i | TP8 (AdaLN + Q-tail) | BF16 | 0.628 | 0.611 | 0.589 | 0.019 | 26.58 | 0.9975 |
| 2048x2048 t2i | TP8 (AdaLN + Q-tail) | INT8 | 0.589 | 0.573 | 0.552 | 0.019 | 20.78 | 0.9852 |
| 2048x2048 t2i | Uly8 (`k=1`, `g25`, `pad=128`, no-SC) | INT8 + TE INT8 | **0.307** | **0.288** | **0.264** | 0.021 | 19.45 | 0.9910 |
| 4096x4096 edit | TP8 baseline | BF16 | 3.626 | 3.392 | 3.193 | 0.076 | — | — |
| 4096x4096 edit | TP8 (`q3`, `g10`, Q-tail) | BF16 | 2.933 | 2.691 | 2.455 | 0.083 | 22.64 | 0.9865 |
| 4096x4096 edit | Uly8 (`k=2`, `g25`, `pad=128`, `v32`, `bkv=4096`, `Q1_BAR=1`) | INT8 + TE INT8 | **2.011** | **1.786** | **1.594** | 0.068 | 24.04 | 0.9965 |

What moved the needle (and what was dropped) / 主要收益与放弃项:

- **Ulysses 8 (JAX & `torch_tpu`)**: Replicating DiT blocks (keeping `token_refiner` TP) replaces two full-sequence all-reduces per block with four all-to-alls per slab (`Q/K/V/O`). At 4K, a post-RoPE BHSD barrier prevents duplicate RoPE all-to-alls (`6 -> 4`/slab), `DT_SPLASH_SPLIT_Q_TAIL=1` + `block_kv=4096` trims the short Q-tail, 3D `(H, S_loc, D)` `o_i` quantization avoids `T(1,128)` tiling, and deferring the last slab's `Q` overlaps `89.8%` of SparseCore all-to-all in JAX (`41.4 / 407.4 ms` exposed; Splash + 6 linears are `77.9%` of denoise). At 2K, `k=1` without SparseCore offload wins (TensorCore all-to-all stays in VMEM).
- **`torch_tpu` parity**: `--ulysses` auto-enables `DT_TT_QKV_SINGLE_QUANT=1`, `DT_TT_IMG_PAD=256`, `DT_TT_PER_BLOCK_STATIC_M=1`, `DT_TT_ULY_DEFER_Q=last` (use `none` to disable; `0` defers slab 0), `DT_TT_ULY_FAST_MASK=1` (drops redundant padding `where`s on `V`, `K`, and `static_m` `Q`, `-16 ms`), and `DT_SPLASH_SPLIT_Q_TAIL=1`, plus adds `--text-int8` (W8A16) and an optional `--text-offload` fallback (not yet benchmarked). `--aot-group 25` triggers XLA call deduplication (`257 -> 73 MB`/group) and compiles faster than `10`. Adding `DT_TT_ULY_Q1_BAR=1` stops XLA from fusing `Q0`/`Q1` `mk_ref` on centered blocks (which pulled `Q1` before `Splash0`), and `DT_TT_ULY_S0_BAR=1` orders `V` before `K` and waits slab-0 all-to-alls before launching slab-1 `V`, bringing 4K denoise to `1.136 s` (`+1 ms` vs JAX). On TP8, `DT_TT_IMG_COMPILE_SHELL=1` compiles the contiguous prologue/epilogue once (`-36 to -38 ms` denoise).
- **Direct FP8 `jax_op` (`DT_TT_FP8_JAX_OP=1`, default `1` since 2026-12-31; originally `0`)**: On `torch-tpu 0.3.0` + `libtpu 0.0.55`, `torch._scaled_mm` emits fp32 operand casts before `dot_general` in the compiled HLO, which can prevent native FP8 MXU lowering on newer `libtpu`. `DT_TT_FP8_JAX_OP=1` routes all 6 MiniMax-H3 `torch._scaled_mm` sites (`tt_common.py`, `text_bucket_tt.py`) through module-level `jax_op` `lax.dot_general(f8e4m3fn, f8e4m3fn, preferred_element_type=float32)` (registered eagerly for `DT_AOT_PERSIST`). Verified on `v6e-8`: 1-device smoke `max_abs_diff=0` across `dyn`/`preq`/`nt_preq`, 2K Ulysses FP8 `18.90 dB` / `DINOv2 0.9866` with zero `scaled_mm` and zero fp32 weight converts in the compiled HLO, and bit-identical `DT_AOT_PERSIST` reload (`99.99 dB`, `run 0` `205.4 -> 24.3 s`). `v6e` has no native FP8 MXU (`1.772 s` emulated); native `v7x-8` FP8 image and end-to-end video FSDP results are in [docs/tpu_v7x.md](tpu_v7x.md) (§3.3 and §5.3).
- **Tried and dropped**: 4K Ulysses `k=3` (`1.273–1.342 s` JAX, `1.320 s` `torch_tpu`; extra weight reads), 4K TP8 `k=3` (`2.683 s` `torch_tpu`), `pre_bshd` QK-norm (`+59.9 ms`), packed QKV all-to-all (`+139 ms`), `fori_loop` step fusion (`+30 ms`), `DT_JAX_PERM_ROPE=1`, `--block-kv-compute 512`, `torch_tpu` `PAIR_SPLASH` (`+13 ms` vs `FAST_MASK` alone, kept on JAX where it saves `~8–11 ms`), and extra SparseCore overlap-limit flags (`0–1 ms`; `v6e` SC all-to-all stays `max_inflight=1`).

- **中文摘要**：复制 DiT 权重（`token_refiner` 保持 TP）后，每层两次全序列 all-reduce 变为每 slab 四次 all-to-all。4K 下通过 RoPE 后 BHSD 屏障（`6 -> 4` 次/slab）、`DT_SPLASH_SPLIT_Q_TAIL=1` + `block_kv=4096`、3D `o_i` 量化与延迟最后一段 `Q`，JAX 的 SparseCore all-to-all 重叠率达 `89.8%`；2K 保持 `k=1` 不开 SC 卸载。`torch_tpu` 侧 `--ulysses` 默认开启 `FAST_MASK`（去冗余 padding `where`，`-16 ms`）、`DEFER_Q=last` 与 `SPLIT_Q_TAIL=1`，配合 `--aot-group 25`（触发 XLA 去重，`257 -> 73 MB`/组）、`DT_TT_ULY_Q1_BAR=1` 与 `DT_TT_ULY_S0_BAR=1` 将 4K 去噪压到 `1.136 s`（仅比 JAX 慢 `1 ms`）；TP8 下 `DT_TT_IMG_COMPILE_SHELL=1` 省去 `36–38 ms`。`DT_TT_FP8_JAX_OP=1`（2026-12-31 起默认 `1`，原默认 `0`，设 `0` 可回退）绕开 `torch-tpu 0.3.0` + `libtpu 0.0.55` 下 `torch._scaled_mm` 的 fp32 操作数升精度，已在 `v6e-8` 验证 HLO、精度与 `DT_AOT_PERSIST` 逐像素热加载（`v7x-8` 原生 FP8 图像与视频 FSDP 端到端实测见 [docs/tpu_v7x.md](tpu_v7x.md) §3.3 与 §5.3）。

Example commands on `v6e-8` / `v6e-8` 复现命令示例 (for `v32`, copy the 4K `LIBTPU_INIT_ARGS` from `scripts/run_h3_image_jax.sh` or `scripts/run_h3_image_torchtpu.sh` and change `scoped_vmem_limit_kib=65536` to `32768`):

```bash
# JAX 4K Ulysses 8 (default pad=256: 1.234 s; add DT_JAX_QSLAB_ALIGN=128 --pad-sequence-to 128 + v32 for 1.215 s)
bash scripts/run_h3_image_jax.sh --size 4736x3552 --block-kv 4096 --ulysses --int8 --text-int8

# JAX 4K Ulysses 8 BF16 partial replication (1.801 s pure BF16; 28 + --text-int8 for 1.703 s)
DT_JAX_REPL_BLOCKS=20 bash scripts/run_h3_image_jax.sh --size 4736x3552 --block-kv 4096 --ulysses

# JAX 2K Ulysses 8 (0.294 s, k=1 no-SC; measured with --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 appended to the 2K LIBTPU_INIT_ARGS)
bash scripts/run_h3_image_jax.sh --size 2048x2048 --pad-sequence-to 128 --ulysses --int8 --text-int8

# JAX 4K edit Ulysses 8 (add v32 for 1.925 s)
DT_JAX_QSLAB=2 DT_JAX_QSLAB_ALIGN=128 \
  bash scripts/run_h3_image_jax.sh --size 4096x4096 --reference ref.png \
  --pad-sequence-to 128 --block-kv 4096 --ulysses --int8 --text-int8

# torch_tpu 4K Ulysses 8 (add v32; DT_SEGMOD_QSLAB_SIZES=8320,8192 matches seq_pad=16512 for 1.234 s, omit for arbitrary prompts)
DT_SEGMOD_QSLAB=2 DT_SEGMOD_QSLAB_ALIGN=128 DT_TT_IMG_PAD=128 DT_SLAB_CARRY=1 \
  DT_TT_ULY_Q1_BAR=1 DT_TT_ULY_S0_BAR=1 \
  bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 --aot-group 25 --ulysses --int8 --text-int8

# torch_tpu 2K Ulysses 8 (0.307 s, k=1 no-SC; pass the 4K LIBTPU_INIT_ARGS without the sparse_core/scheduler flags)
DT_SEGMOD_QSLAB=0 DT_TT_IMG_PAD=128 DT_OURS_KV_BKV=2048 \
  bash scripts/run_h3_image_torchtpu.sh --size 2048x2048 --aot-group 25 --ulysses --int8 --text-int8

# torch_tpu 4K TP8 Q-slab + compiled shell (2.108 s BF16; add DT_TT_QKV_SINGLE_QUANT=1 and --int8 for 2.060 s)
DT_SEGMOD_QSLAB=2 DT_SEGMOD_QSLAB_ALIGN=256 DT_QSLAB_INTERLEAVE=1 DT_SLAB_CARRY=1 \
  DT_TT_IMG_PAD=256 DT_TT_IMG_ADALN_PRECOMPUTE=1 DT_TT_PER_BLOCK_STATIC_M=1 \
  DT_SPLASH_SPLIT_Q_TAIL=1 DT_TT_IMG_COMPILE_SHELL=1 \
  bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 --aot-group 25
```

### 4.2 4K Splash `block_kv` Tuning (2026-12-25) / 4K Splash `block_kv` 调优

Measured on `v6e-8` (`jax 0.12.1`, `libtpu 0.0.55`, `torch-tpu 0.3.0` + `torch 2.15.0+cpu`) with `--ulysses --int8 --text-int8`, `static_m=31/50`, `pad=128` and `v32` (`--xla_tpu_scoped_vmem_limit_kib=32768`) unless noted (`v64` is the default `65536`; each row reports the best single warm run). At `4736×3552` (`seq_pad=16512`), `block_kv=4096` leaves a tiny 128-row tail (`16512 = 4×4096 + 128`), whereas `5120` (`3×5120 + 1152`) and `6144` (`2×6144 + 4224`) eliminate the extra nearly empty KV tile. By contrast, `4096×4096` edit (`seq_pad=20096 = 4×4096 + 3712`) already has a well-filled tail, so keep `block_kv=4096` for edits.

在 `4736×3552`（`seq_pad=16512`）下，`block_kv=4096` 会留下仅 128 行的尾块（`4×4096 + 128`），改为 `5120`（`3×5120 + 1152`）或 `6144`（`2×6144 + 4224`）可省掉这个近空 KV 块；`4096×4096` 编辑（`seq_pad=20096`，尾块 `3712`）应保持 `block_kv=4096`。

| Backend & Workflow / 后端与模式 | Config / 配置 | E2E | Denoise | PSNR | DINOv2 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| JAX `4736×3552` t2i (`v32`) | `--block-kv 4096` | 1.218 s | 1.137 s | 23.90 dB | 0.9965 |
| JAX `4736×3552` t2i (`v32`) | `--block-kv 5120` | 1.182 s | 1.103 s | 23.30 dB | 0.9950 |
| JAX `4736×3552` t2i (`v32`) | `--block-kv 5120`, `DT_SPLASH_SM_BQ=4096` | 1.176 s | 1.096 s | 23.30 dB | 0.9950 |
| JAX `4736×3552` t2i (`v32`) | `DT_SPLASH_SM_BKV=6144` (`hyb=4096`) | 1.184 s | 1.104 s | 24.77 dB | 0.9969 |
| JAX `4736×3552` t2i (`v32`) | `DT_SPLASH_SM_BKV=6144`, `DT_SPLASH_HYB_BKV=5120` | **1.175 s** | **1.094 s** | 21.53 dB | 0.9936 |
| JAX `4736×3552` t2i (`v32`) | `DT_SPLASH_SM_BKV=9216` | 1.222 s | — | — | — |
| JAX `4736×3552` t2i (`v32`) | `DT_SPLASH_SM_BKV=12288` | 1.212 s | — | — | — |
| JAX `4736×3552` t2i (`pad=256, v64`) | `--block-kv 5120` | 1.204 s | 1.116 s | 21.08 dB | 0.9932 |
| `torch_tpu` `4736×3552` t2i (`v32`) | `bkv=4096` | 1.236 s | 1.137 s | 20.85 dB | 0.9940 |
| `torch_tpu` `4736×3552` t2i (`v32`) | `sm=5120`, `hyb=5120` | **1.206 s** | **1.108 s** | 19.86 dB | 0.9915 |
| `torch_tpu` `4736×3552` t2i (`v32`) | `sm=6144`, `hyb=5120` | 1.216 s | 1.114 s | 22.05 dB | 0.9959 |
| JAX `4096×4096` edit (`k=2, v32`) | `--block-kv 4096` | **1.925 s** | **1.578 s** | 26.88 dB | 0.9970 |
| JAX `4096×4096` edit (`k=2, v32`) | `--block-kv 5120` | 1.968 s | — | — | — |
| JAX `4096×4096` edit (`k=2, v32`) | `sm=6144`, `hyb=5120` | 1.965 s | — | — | — |

Keep `DT_AOT_PERSIST` set to a non-empty directory on `torch_tpu`: setting `DT_AOT_PERSIST=""` skips the `AOTCompiledFunction` fast path and adds `+63–74 ms` denoise (`58–79 ms` E2E) at 4K (`1.182 s` vs `1.108 s` denoise). For `v32` below, follow §4.1: copy the full 4K `LIBTPU_INIT_ARGS` from `scripts/run_h3_image_jax.sh` or `scripts/run_h3_image_torchtpu.sh` and change `scoped_vmem_limit_kib=65536` to `32768` (do not overwrite `LIBTPU_INIT_ARGS` with only the `v32` flag).

```bash
# JAX 4K Ulysses 8 (1.175 s with full §4.1 LIBTPU_INIT_ARGS set to v32; or simply --block-kv 5120 for 1.182 s)
DT_JAX_QSLAB_ALIGN=128 DT_SPLASH_SM_BKV=6144 DT_SPLASH_HYB_BKV=5120 \
  bash scripts/run_h3_image_jax.sh --size 4736x3552 --pad-sequence-to 128 --block-kv 4096 --ulysses --int8 --text-int8

# torch_tpu 4K Ulysses 8 (1.206 s with full §4.1 LIBTPU_INIT_ARGS set to v32 and DT_AOT_PERSIST set;
# or DT_OURS_KV_BKV=5120 DT_OURS_BKV=5120; omit DT_SEGMOD_QSLAB_SIZES=8320,8192 for arbitrary prompts)
DT_SEGMOD_QSLAB=2 DT_SEGMOD_QSLAB_ALIGN=128 DT_SEGMOD_QSLAB_SIZES=8320,8192 \
  DT_TT_IMG_PAD=128 DT_SLAB_CARRY=1 DT_TT_ULY_Q1_BAR=1 DT_TT_ULY_S0_BAR=1 \
  DT_SPLASH_SM_BKV=5120 DT_SPLASH_HYB_BKV=5120 DT_SPLASH_MAX_PAD=256 \
  bash scripts/run_h3_image_torchtpu.sh --size 4736x3552 --aot-group 25 --ulysses --int8 --text-int8
```

Each block then holds two plain all-reduces and nothing else crosses the mesh; on v6e those do not overlap compute (about 40% of a step). Tried and dropped: sequence-parallel stream with the same fixes (4.54 s), Pallas SwiGLU FFN (3.22 s), hand-written collective matmul and XLA flag variants (no change).

此后每个 block 只有两次普通 all-reduce,再无其他跨 chip 交换;v6e 上 all-reduce 不与计算重叠(约占一步的 40%)。试过但放弃:同样修正下的序列并行残差流(4.54 秒)、Pallas SwiGLU FFN(3.22 秒)、手写 collective matmul 与 XLA 标志组合(无变化)。

Later fixes (2026-11-12), each found in a profile / 之后的修正(2026-11-12),每项都由剖面定位:

| Fix / 修正 | Effect (v6e-8) / 效果 |
| :--- | :--- |
| The head runs of the segmented modulation (text; an edit's reference rows) selected with a mask instead of written back: a `dynamic-update-slice` or `index_copy` broke the gated residual and the norm into three full-sequence passes a block / 分段调制的头部段用掩码选择,不再写回:`dynamic-update-slice` / `index_copy` 把门控残差与 norm 拆成每个 block 三次整序列遍历 | JAX 4736 3.05 -> 2.77 s; torchax 3.12 -> 2.80 s; edit denoise 1.24 -> 0.94 s |
| The tiled reference encode compiled, and split over the chips by a sharding constraint (a `device_put` inside `jit` left every chip encoding all tiles) / 参考图分块编码编译成一个程序,并用 sharding constraint 按 chip 切分(`jit` 里的 `device_put` 让每个 chip 编全部 tile) | edit 1.96 -> 1.15 s |
| torch_tpu: masked modulation in float32 (torch's per-op bfloat16 rounding sat in the FF projection's prologue), 128-lane RoPE, libtpu 0.0.52 (same attention kernel 5% faster), decoder attention as two matmuls and FF kept 2-D (261-row tiles made every 3-D view a copy) / torch_tpu:掩码调制用 float32、128 通道 RoPE、libtpu 0.0.52、解码器注意力改两次矩阵乘且 FF 保持二维 | 4736 3.36 -> 2.95 s; decode 0.131 -> 0.076 s |

What is left: about 1.05 s of the 2.77 s at 4736x3552 is the two all-reduces a block, measured at the link's rate (16,481 rows: 1.78 ms each, 174 GB/s bus); a reduce-scatter + all-gather of the same bytes is 2.3x slower, so a sequence-parallel stream does not pay on v6e.

剩下的:4736x3552 的 2.77 秒里约 1.05 秒是每个 block 的两次 all-reduce,实测已跑在链路带宽上(16,481 行每次 1.78 ms,总线 174 GB/s);同字节的 reduce-scatter + all-gather 慢 2.3 倍,所以 v6e 上序列并行残差流不划算。

Fewer chips / 更少的 chip: 4 chips with `--text-int8` 0.88 s / 4.22 s (edit 1.52 s; measured on a v6e-4); one v5e chip with `--offload --int8-weights --free-text-after` 11.4 s / 43.7 s (2048x2048 / 4736x3552).

4 个 chip 加 `--text-int8`:0.88 / 4.22 秒(编辑 1.52 秒;在 v6e-4 上实测);单个 v5e chip 加 `--offload --int8-weights --free-text-after`:11.4 / 43.7 秒(2048x2048 / 4736x3552)。

## 5. `torch_tpu` Compile Cache on Disk / `torch_tpu` 编译缓存的磁盘占用

Pika-H3-Flex `t2va` 480x832, 121 frames, 2 steps, 8 chips, torch_tpu 0.2.0 + libtpu 0.0.52 (2026-11-17). One shape writes 1.99 GB to `TORCHINDUCTOR_CACHE_DIR` (`aotautograd/`, 30 files) plus 0.46 GB of tier-3 (`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`). The AOTAutograd directory holds each compiled graph eight times, once per rank: two copies of the same graph differ in 21 bytes (two 8-byte ids, one varint, `forward_time_taken_ns`), so each gets its own content-hash file name.

Pika-H3-Flex `t2va` 480x832、121 帧、2 步、8 chip,torch_tpu 0.2.0 + libtpu 0.0.52(2026-11-17)。一个形状在 `TORCHINDUCTOR_CACHE_DIR` 写 1.99 GB(`aotautograd/`,30 个文件),tier-3 另写 0.46 GB。AOTAutograd 目录里每个编译图存了 8 份,每个 rank 一份:同一个图的两份只差 21 字节(两个 8 字节 id、一个 varint、`forward_time_taken_ns`),内容哈希不同,所以各占一个文件名。

| Cache on disk / 磁盘缓存 | Size / 体积 | Warm run 0 / 暖启动 run 0 | run 1 / run 2 | Output / 输出 |
| :--- | :---: | :---: | :---: | :---: |
| None (cold) / 无(冷启动) | — | 62–64 s | 9.1 s | — |
| Tier-3 only / 只有 tier-3 | 0.46 GB | 50.0 s | 7.6 s | — |
| AOTAutograd (8 copies per graph) + tier-3 / 每图 8 份 | 2.45 GB | 19.4–20.5 s | 7.0 / 6.1 s | reference / 基准 |
| AOTAutograd, **one file per graph** + tier-3 / **每图只留 1 份** | **0.71 GB** | 18.6–19.0 s | 6.8 / 5.8 s | bit-identical / 逐位一致 |

Deleting all but one file in every `aotautograd/<key>/` directory keeps every rank's warm start hitting the cache (no files rewritten, same compile counts) at a third of the size. Tested on one shape and one host so far.

把每个 `aotautograd/<key>/` 目录删到只剩一个文件后,8 个 rank 暖启动照样命中(没有重新写文件,编译次数不变),体积降到三分之一。目前只在一个形状、一台主机上验证过。

`LIBTPU_INIT_ARGS` flags tried for cache size, each added alone to the defaults / 为缓存体积试过的 libtpu 参数(每个单独加在默认参数上):

| Flag / 参数 | AOTAutograd size / 体积 | Cold / Warm run 0 / 冷 / 暖 run 0 | Warm run 1 / 暖 run 1 | Output / 输出 |
| :--- | :---: | :---: | :---: | :---: |
| (defaults) / 默认 | 1.99 GB | 63.1 / 18.6 s | 6.6 s | — |
| `--xla_tpu_save_original_hlo_module=false` | 1.98 GB | 64.0 / 19.0 s | 7.3 s | bit-identical / 逐位一致 |
| `--xla_xprof_register_llo_debug_info=false` | 1.99 GB | 64.3 / 18.1 s | 6.9 s | bit-identical / 逐位一致 |
| `--xla_tpu_compiler_metadata_on_load=strip_and_compress` | 0.25 GB | 64.7 / 19.8 s | **15.2 s** | bit-identical / 逐位一致 |
| `--xla_tpu_keep_hlo_proto_literals_up_to=1` | already the default in libtpu 0.0.52 / 0.0.52 默认即为 1 | | | |

`strip_and_compress` shrinks the directory only because writes fail: an executable stripped at load can no longer be serialized (`Cannot serialize a TpuExecutable whose compiler metadata was stripped at load time`), so 26 of 32 AOTAutograd writes and 3,756 in-process cache writes are dropped, and each process recompiles 404–461 times instead of 45–94. Not usable on this path. The other two flags change neither size nor speed beyond run-to-run noise (±0.5–1 s).

`strip_and_compress` 让目录变小只是因为写入失败:加载时去掉元数据的可执行文件无法再序列化(`Cannot serialize a TpuExecutable whose compiler metadata was stripped at load time`),32 次 AOTAutograd 写入失败 26 次,进程内缓存写入失败 3756 次,每个进程编译次数从 45–94 涨到 404–461。这条路径不能用。另外两个参数对体积和速度都没有超出单次运行噪声(±0.5–1 秒)的影响。

Three shapes in one cache (480x832x121, 480x832x175, 544x960x121; 2026-11-18) / 三个形状共用一个缓存目录:

| Layout / 存法 | Size / 体积 | Notes / 说明 |
| :--- | :---: | :---: |
| As written (8 copies per graph) + tier-3 / 原样(每图 8 份) | 6.58 GB | — |
| One file per graph + tier-3 / 每图 1 份 | 1.75 GB (0.69 + 1.05) | warm run 0 18–23 s, bit-identical / 逐位一致 |
| One file per graph, no tier-3 / 每图 1 份、无 tier-3 | 0.69 GB | warm run 0 28.5–30.3 s (vs 20.7 s), rewrites 0.2 GB of tier-3 / 暖启动慢约 10 秒并回写 tier-3 |

A fresh process that only loads the cache from disk produces frames bit-identical to the process that compiled them (Pallas attention included).

只从磁盘加载缓存的新进程,输出与当场编译的进程逐位一致(含 Pallas 注意力)。

Filesystem dedup on the one-file-per-graph cache of the three shapes (ZFS kernel module 2.2.2 with 2.1.5 userland, on a loop device; all files read back with matching SHA-1) / 每图 1 份的三形状缓存上的文件系统去重:

| Filesystem / 文件系统 | Size / 体积 | Cold read / 冷读 |
| :--- | :---: | :---: |
| ext4 | 1.75 GB | 5.9 s |
| ZFS dedup, recordsize 4K / 16K / 128K | 1.68 / 1.65 / 1.76 GB | 12.8 / 7.0 / 6.5 s |
| ZFS zstd | 0.51 GB | 27.7 s |
| ZFS dedup 128K + zstd | 0.50 GB | 26.8 s |

Once the per-rank copies are gone, block dedup finds almost nothing across shapes (1.02–1.14x); zstd saves 3.4x but read back about 4.7x slower here. btrfs + duperemove 0.11.2 deduplicated nothing, not even two copies of a graph that differ in 21 bytes.

去掉每 rank 副本后,块去重在不同形状之间几乎找不到重复(1.02–1.14 倍);zstd 省 3.4 倍,但这里读回慢约 4.7 倍。btrfs + duperemove 0.11.2 没有去掉任何重复,连只差 21 字节的两份也没有。

ZFS dedup reaches the same size without deleting anything: the as-written cache (6.58 GB, 8 copies per graph) takes 1.68 GB with dedup at recordsize 16K (4.07x, 98.5k table entries, ~10–17 MB of RAM; cold read 18.1 s) and 0.51 GB with dedup 128K + zstd (cold read 35.5 s), so the copies need not be pruned by hand when the cache lives on ZFS. Pruning instead relies on any copy serving every rank, which held on the shapes tested but is not a documented torch_tpu guarantee.

ZFS 去重不删文件也能达到同样体积:原样写入的缓存(6.58 GB,每图 8 份)在记录大小 16K 去重下占 1.68 GB(4.07 倍,去重表 9.85 万条,约 10–17 MB 内存;冷读 18.1 秒),去重 128K + zstd 占 0.51 GB(冷读 35.5 秒)。缓存放在 ZFS 上就不必手动删副本。手动删除依赖"任意一份都能给所有 rank 用",在测过的形状上成立,但不是 torch_tpu 承诺的行为。

The two big programs are stored twice: tier-3's two >50 MB files are the same executables as the two big AOTAutograd entries (113.4 MB block-identical, shifted by 1,017 bytes, which is why block dedup misses them). Deleting those two tier-3 files keeps warm starts at 18.4–18.8 s with bit-identical output and they are not rewritten, so one shape needs 0.48 GB (0.25 AOTAutograd + 0.23 tier-3). No weights are baked in: in the dumped HLO of a 10-block program the 125 entry parameters include every weight shard (e.g. `bf16[896,5376]` x30) and all 282 constants are scalars; no 64-byte probe from the 1,262 checkpoint/adapter tensors occurs anywhere in the cache.

两个大程序存了两遍:tier-3 里两个 >50 MB 的文件与 AOTAutograd 的两个大条目是同一份可执行文件(113.4 MB 逐块相同,错开 1017 字节,所以块去重找不到)。删掉这两个 tier-3 文件后暖启动 18.4–18.8 秒、输出逐位一致、不会被写回,一个形状只需 0.48 GB(AOTAutograd 0.25 + tier-3 0.23)。权重没有被烧进程序:10-block 程序导出的 HLO 里 125 个入口参数包含全部权重分片(如 `bf16[896,5376]` 30 个),282 个常量全是标量;1262 个权重/adapter 张量取的 64 字节探针在缓存里一个都没出现。

## 6. VideoGym-LTX-2.3 on `v6e-8` (2026-12-31) / `v6e-8` 上的 VideoGym-LTX-2.3

Measured end-to-end with real weights on `v6e-8` (`768×512×129 @ 24 fps`, 30 steps, 4 rows, `cfg=2 × sp=4`, `resident=16`, `seed=10`, 48 kHz stereo audio, isolated compile cache, 4 runs = 1 cold + 3 warm, plus 1 warm run after clearing the Gemma-3 prompt cache). Stack: `jax 0.12.1`, `libtpu 0.0.55`, `torch 2.15.0+cpu`, `torchax 0.0.14`, `diffusers 0.43.0`, `transformers 5.24.1`.

在 `v6e-8` 上使用真权重端到端实测(`768×512×129 @ 24 fps`、30 步、4 行、`cfg=2 × sp=4`、`resident=16`、`seed=10`、48 kHz 双声道音频、隔离编译缓存,4 轮 = 1 冷 + 3 暖,另加 1 轮清空 Gemma-3 prompt 缓存的暖跑)。环境:`jax 0.12.1`、`libtpu 0.0.55`、`torch 2.15.0+cpu`、`torchax 0.0.14`、`diffusers 0.43.0`、`transformers 5.24.1`。

| Config | Warm E2E (median / range) | Encode (cached / uncached) | Denoise (30 steps) | Decode | Uncached E2E | Cold `run 0` | Peak HBM (of 31.24 GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`DT_LTX2_V6E_SC=0`) | 13.616 s (13.616–13.630) | 0.081 / 0.263 s | 13.007 s (433.6 ms/step) | 0.528 s | 13.796 s | 321.1 s | 26.83 GiB |
| **SC AG + AR + LHS (default)** | **12.372 s** (12.370–12.386, -9.1%) | 0.077 / 0.487 s | **11.764 s** (392.1 ms/step, -9.6%) | 0.532 s | **12.781 s** (-7.4%) | 344.9 s | 26.80 GiB |

- **Parity & determinism (vs baseline)**: both arms are run-to-run bit-identical (`run 1` vs `run 3`: `video max_u8=0`, `audio max_abs=0.0`). Video (`(129, 512, 768, 3)` uint8): `PSNR 49.46 dB`, `DINOv2 0.9997` (16 frames), `MAE 0.234`, `max_u8 115`, `mean 14.63 / std 49.39` (matching baseline `14.63 / 49.39`). Audio (`(2, 255840)` float32): `nan=0`, `inf=0`, `RMS -18.56 dBFS` (vs `-18.47 dBFS`), raw 48 kHz waveform `cos 0.8952`, `SNR 6.83 dB`, `MAE 0.0369` (BF16 `all_reduce` reduction-order rounding through 30 steps and the vocoder).
- **Trade-offs**: uncached Gemma-3 text encoding increases by `+0.224 s` (`0.263 -> 0.487 s`) from offloading small 1024-token `all_reduce`s to SparseCore, leaving a net `-1.015 s` (`-7.4%`) on uncached E2E; cold compile adds `+23.8 s`. `Peak HBM` is `jax.local_devices()[i].memory_stats()["peak_bytes_in_use"]` (`26.0 GiB` resident after `run 0`); in the synthetic 48-block DiT probe below, compiled `temp_size` rose from `0.85` to `1.79 GiB` (`+0.94 GiB`), still comfortably below `31.24 GiB`.
- **Launcher scope**: `scripts/run_ltx2.sh` enables the 9 extra flags (SparseCore `all_gather`, `2d_all_gather`, `all_reduce`, `fuse_all_reduce`, concurrent SC offloading, LHS queuing, real cost model, aggressive scheduling, memory pressure tracking; `all_to_all` stays on TensorCore) only on single-host `v6e-8` (8+ `0x006f` PCI devices, or `TPU_ACCELERATOR_TYPE=v6e-8` when `/sys/bus/pci/devices` is unreadable) for the default JAX `cfg=2` path. It leaves `v7x-8` (all 48 blocks resident), fewer than 8 visible chips (`TPU_VISIBLE_CHIPS`), `--cfg-parallel 1/4`, `--dit-backend torchax` (`scripts/run_ltx2_torchax.sh`), and `--encode-only` / `--decode-latents` on the baseline flags.

Synthetic 48-block DiT-only ablation (`768×512×129`, 4 rows, `ctx_len=1024`, `libtpu 0.0.55`) / 48 层 DiT 合成权重消融:

| Layout | Flags | Step (ms) | Range (ms) | DiT `tmp` / total (GiB) |
| :--- | :--- | :---: | :---: | :---: |
| `2×4, res=16` | Baseline (1,088 sync `all-gather`s) | 442.39 | 442.33–442.51 | 0.85 / 19.04 |
| `2×4, res=16` | **SC AG + AR + LHS (A2A on TC)** | **401.57** | 401.48–401.80 | 1.79 / 19.98 |
| `2×4, res=16` | + SC `dense_all_to_all` + `windowed_einsum=1000000` | 412.03 | 411.89–412.22 | 1.63 / 19.82 |
| `2×4, res=16` | SC AG + LHS (no SC AR/A2A) | 359.62 | 359.41–362.93 | 11.5 / 29.69 |
| `2×4, res=16` | SC AG only (no LHS flags) | 443.99 | 418.36–457.48 | 11.5 / 29.69 |
| `2×4, res=16` | SC AG + LHS + `optimization_barrier` (1 / 2 blocks) | 418.52 / 444.52 | 386.79–443.79 / 437.23–453.84 | 2.57 / 20.76, 3.31 / 21.50 |
| `1×8, res=20` | Baseline / SC full / SC AG + LHS | 474.42 / 453.99 / 482.78 | — / 393.81–482.53 / 395.67–494.94 | total 18.71 / 19.45 / 29.60 |

```bash
# Default on v6e-8 (SC AG + AR + LHS enabled automatically)
bash scripts/run_ltx2.sh --image canvas.png --prompt "Move the red dot along the white path to the green square."

# Opt out back to baseline LIBTPU_INIT_ARGS
DT_LTX2_V6E_SC=0 bash scripts/run_ltx2.sh --image canvas.png --prompt "..."
```

