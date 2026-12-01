# TPU v7x-16 (2×2×2 Multi-Host Ironwood) Sharding, Optimization & Benchmarks / TPU v7x-16 双机分片策略、GKE 最佳实践与实测台账

> For single-host **`v7x-8` (`2×2×1`, 4 chips / 8 TensorCores)** architecture and optimization details, see [**`docs/tpu_v7x.md`**](./tpu_v7x.md). / 单机 **`v7x-8`（4 Chip / 8 逻辑核）** 架构与优化台账请见 [**`docs/tpu_v7x.md`**](./tpu_v7x.md)。

---

## 1. Hardware Topology & 2-Host Mesh Alignment / 双机硬件拓扑与 1-Hop Z 轴 Mesh 对齐

A **TPU `v7x-16` (`2×2×2`)** slice spans **2 VM hosts × 4 physical chips × 2 TensorCores/chip = 16 logical TensorCore devices (ranks)** with **~1.51 TiB total usable HBM3e** (`94.74 GiB` per TensorCore, `192 GiB` per physical chip):

| Property / 指标 | TPU `v7x-16` (`2×2×2`) | Implementation in `diffusers-tpu` / 代码实现要点 |
| :--- | :--- | :--- |
| **Physical / Logical Topology** | `2` hosts × `4` chips × `2` TensorCores = **`16` logical devices (ranks)** | • **JAX / `torchax`**: `diffusers_tpu.distributed.init_jax_distributed()` + `make_2d_host_mesh(outer, (outer_axis, inner_axis))`<br>• **`torch_tpu`**: `TORCH_TPU_TOPOLOGY="2,2,2,2"` (`nnodes=2`, `nproc_per_node=8`), `tt_common.init_tpu_dist_2d(outer_size)` |
| **1-Hop Z-Axis Aligned `(2, 8)` Torus Mesh** | Host A owns `z=0` 2×2 Gray-code ring `(0,0,0)→(0,1,0)→(1,1,0)→(1,0,0)` (8 cores); Host B owns aligned `z=1` ring `(0,0,1)→(0,1,1)→(1,1,1)→(1,0,1)` (8 cores) | • **Inner axis (`sp`/`tp`/`ep`/`cp = 8`)**: **100% intra-host** (zero cross-host collective hops inside every Transformer block!)<br>• **Outer axis (`cfg`/`dp = 2`)**: **1-hop Z-axis ICI** between matched `(x, y, core)` pairs across the two hosts, invoked only once per denoising step (CFG combine) or zero times (`dp=2`) |
| **Physical `z=0` Process Placement** | On GKE `2×2×2` slices, `process_index=0` (and physical `z=0`) can land on either `host0` or `host1` | `scripts/run_v7x16_pod.sh` launches both pods concurrently and mirrors `host1` logs automatically; all ranks synchronize via `sync_global_devices()` and gate file writes on `is_main_process()` |
| **HBM & Host RAM Envelope** | **`1.51 TiB` HBM3e** (`94.74 GiB/core`), **`~1.4 TiB` Host RAM per VM** | Even `113.93B` MoE (`MAGI-2-preview`) uses only **`35.26 GiB` BF16 / `22.74 GiB` FP8** weights per core (`42.73 GiB` FP8 peak, `31.18 GiB` under `torchax`) |

---

## 2. GKE Multi-VM Best Practices & Large-Model Loading / GKE 多机部署与超大权重加载实践

### 2.1 Multi-Host GKE Orchestration & Runtime Hygiene

1. **Production Orchestration (`LeaderWorkerSet` / `JobSet`)**:
   - Use GKE **`LeaderWorkerSet (LWS)`** for online multi-host serving (or **`JobSet`** for batch benchmarking) with `cloud.google.com/gke-tpu-accelerator: tpu7x` and `cloud.google.com/gke-tpu-topology: 2x2x2`. GKE schedules and preempts/recreates both VMs as a single atomic slice and injects `TPU_WORKER_ID` / `TPU_WORKER_HOSTNAMES` automatically.
   - For Spot `v7x-16` capacity grabbing on GKE, configure the multi-host TPU node pool with Cluster Autoscaler **`minNodeCount: 2, maxNodeCount: 2`** (manual `setSize` returns `501 UNIMPLEMENTED` on multi-host TPU pools).
2. **Never Run Python Environments or Code Mirrors over Network FUSE (`sshfs`/NFS)**:
   - Under 8-rank `torchrun` (`WORLD_SIZE=16`), concurrent Python imports over `sshfs` trigger SFTP `PermissionError: [Errno 1] Operation not permitted`.
   - **Best Practice**: Bake Python venvs & code into the container image, or unpack venvs (~5.7 GB) and code (~12 MB) into **`/local_ram` (`emptyDir: medium: Memory`, 256–320 GiB tmpfs)** and `mount --bind` them over `/workspace/venvs/*` at pod startup. Also place `DT_AOT_PERSIST=/local_ram/...` in local tmpfs.
3. **Always Share `--compile-cache-dir` Across Hosts (or Keep Both Empty)**:
   - On multi-host JAX, if Host 0 hits a local `/root/.cache/...` compilation cache while Host 1 misses and compiles from scratch, compilation/launch timing can diverge across hosts. Always point `--compile-cache-dir` to a shared directory (e.g., PVC `/workspace/tmp/cc_*`) or clear local caches on both hosts identically.

### 2.2 Loading 60 GB – 300+ GB Checkpoints Across Multi-VM TPUs

On `v7x-16`, `cfg=2 × ep/sp=8` loads model weights on **both** VMs (`MAGI-2-preview` = `228 GB` across 56 shards). Cold-reading `228 GB` over single-stream `sshfs` takes **`274 s`** on Host 1 (dropping to **`28 s`** once warm in Linux page cache). For production multi-VM deployments:

| Approach / 方案 | Throughput & Mechanism | Best Fit / 适用场景 |
| :--- | :--- | :--- |
| **`runai-model-streamer` (GCS Direct Streaming)** | Multi-threaded Rust/C++ HTTP Range-GET directly from **GCS → bounded CPU ring buffer → tensor-by-tensor straight to TPU HBM** (zero local disk, bypasses FUSE/POSIX, saturates gVNIC `3–8 GB/s` per VM) | Stateless multi-host serving & frequent Spot rebuilds (`v7x-16` / `v7x-32+`); pairs directly with our streaming shard slicer + on-the-fly CPU FP8 quantization |
| **Hyperdisk ML (`ReadOnlyMany` / `ROX`)** | Shared read-only block storage attachable to hundreds of TPU VMs simultaneously (up to `1,200 GB/s` aggregate) with native Linux page cache and zero code changes | High-frequency restarts of pinned large checkpoints (e.g. `MAGI-2` 228 GB) in the same zone |
| **GCS FUSE CSI + `/local_ram` File Cache** | GKE GCS FUSE CSI with `file-cache` on tmpfs/Local SSD + `parallel-downloads` | Zero-code-change GCS mounting; slightly higher metadata overhead than `runai-model-streamer` |
| **Offline Pre-Sharded / Pre-Quantized (`EP=8` FP8)** | Save per-host/per-rank FP8 shards so each host downloads only its local slice | Sub-15s cold starts on very large MoE/DiT deployments |

### 2.3 Key Multi-Host Engineering Fixes Landed in `diffusers-tpu`

Live `v7x-16` bring-up surfaced and permanently resolved 5 subtle multi-host issues across JAX, `torchax`, and `torch_tpu`:

1. **Explicit `in_shardings` on multi-host resharding (`distributed._reshard_on_device`)**: `jax.jit(lambda x: x, out_shardings=out_sh)(arr)` without `in_shardings` fails with `NotImplementedError: Cannot reshard an input that is not fully addressable`. Fixed via cached `(in_sh, out_sh)` JIT + `to_host_numpy()` fast-pathing replicated arrays via `addressable_data(0)`.
2. **Host-1 `torchax` placement (`distributed.torch_to_local_cpu_xla`)**: Placing PyTorch weights via `env.to_xla(...)` targeted `jax.devices()[0]` (Host 0 only), crashing Host 1 with `FullyReplicatedShard: Array has no addressable shards`. Fixed by placing onto `jax.local_devices(backend="cpu")[0]` before global sharding.
3. **Deterministic CPU-side local FP8 MoE shard quantization (`magi2/jax_mh_moe.py`)**: Calling multi-host `jax.jit(_quantize_fp8_impl)` from `ThreadPoolExecutor` workers caused Host 0 & Host 1 threads to invoke different tensor shapes in different orders, hitting `SLICE_FAILURE_SW_INJECT_ERROR` (`different launch id` on enhanced global barrier). Quantizing each local shard via NumPy `_quantize_fp8_np()` before `jax.device_put(..., dev)` eliminates all cross-host JIT barriers during loading, halves H2D traffic, and cuts load HBM peak.
4. **Ambient-mesh-safe single-device VAE chunks (`magi2/jax_video_vae.py`)**: Calling `jnp.asarray(np_chunk)` inside an active 16-device mesh created a 16-device array before `jax.device_put(..., local_dev)`. Converting via `np.asarray(..., dtype=target_np_dtype)` prior to `jax.device_put` fixes 16-core `TurboVAED.decode_sharded()`.
5. **Clean 16-rank `torch_tpu` shutdown (`tt_common.finalize_tpu_dist()`)**: 2-node 16-rank `torchrun` processes hang indefinitely inside `libtpu` C++ atexit destructors after finishing. Flushing stdio, executing `dist.barrier()`, and exiting via `os._exit(0)` when `WORLD_SIZE > 8` yields clean `0.05 s` exits across all 8 `torchtpu_*.py` runners.

---

## 3. Master Sharding Strategy & `v7x-8` vs `v7x-16` Scaling Matrix / 全模型分片策略与实测对比总表

Models on `v7x-16` naturally partition into **three sharding regimes**:

1. **Compute-Bound CFG Models (`MAGI-2`, `MOVA-720p`, `OmniVAE`, `LTX-2.3`, `MOSS-SoundEffect-v2`)**: Map CFG branches across the 1-hop Z-axis (`cfg=2 × intra-host=8`, or **`cfg=4 × sp=4`** for 4-branch `LTX-2.3`) to achieve **`1.67×–2.00×` single-request latency reduction** with zero cross-host attention/MoE communication inside every layer.
2. **Small-Width CFG Models (`MOSS-Image 5B`, `hidden=2560`)**: Splitting `hidden=2560` across `TP=8` (`320` dim = `1.25` 256-wide MXU tiles) doubles intra-host All-Reduce ring diameter vs `TP=4` (`640` dim, 1-hop pair). While `cfg=2 × tp=8` works cleanly across all 3 backends (`1.68 s` 1K / `7.37 s` 2K), the throughput-optimal `v7x-16` serving topology for 5B models is **`DP=2 × (cfg=2 × tp=4)` (`0.64 s/img` 1K effective, `2.0×` throughput)**.
3. **CFG-Free Guidance-Distilled Models (`Qwen-Image-2.1`, `MiniMax-H3`, `MiniMax-H3-Image`)**: Map **`dp=2 × intra-host=8`** (each host serves an independent request at full `v7x-8` latency with **zero cross-host traffic**, delivering exact **`2.00×` throughput** while keeping Qwen3-VL `8` KV heads and Agnes `8` MoE experts 100% intra-host).

| Model / 模型 | Optimal `v7x-16` Sharding | Workload / 测试配置 | `v7x-8` Best (s) | **`v7x-16` Measured (s)** | Scaling vs `v7x-8` | Parity / Visual QA | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **1. `MOSS-Image` (`5B`)** | `cfg=2×tp=8` (latency) / `DP=2×(2×4)` (throughput) | `1024×1024` 50 steps (`guidance=3.0`, skip 22)<br>`2048×2048` 50 steps | `1.28 s` (1K)<br>`6.32 s` (2K) | **`1.68 s`** JAX / **`1.69 s`** `torch_tpu` (1K)<br>**`7.37 s`** `torch_tpu` / **`7.51 s`** JAX (2K)<br>*(`0.64 s/img` eff. w/ `DP=2`)* | `0.76×` / `0.86×` (`TP=8` width limit)<br>**`2.00×`** throughput (`DP=2`) | `torchax` **`42.31 dB`**, `torch_tpu` **`22.6–23.8 dB`**; crisp fox QA passed | ✅ Verified |
| **2. `MAGI-2-preview` (`113.93B` S1 + `6.72B` S2 `1080p`)** | S1: **`cfg=2 × cp/ep=8`** (lossless dynamic-KV)<br>S2: **`cfg=2 × cp=8`**<br>S3: **16-core `TurboVAED`** | `1080p` (`512×896 → 1088×1920`, 249f + 44.1kHz stereo)<br>S1 BF16 / FP8 / `torchax` / `torch_tpu` dense & sparse-6<br>S2 BF16 `r=2,2,2` & FP8 `r=1,2,2` | S1 FP8: `3.089 s/step` (JAX)<br>S1 FP8: `2.659 s/step` (tt)<br>S2 BF16 `r=222`: `10.56 s/step`<br>S2 FP8 `r=122`: `8.51 s/step` | **S1**: **`1.669 s/step`** (JAX FP8), **`1.674`** (BF16), **`1.679`** (`torchax`), **`1.907`** (tt dense), **`1.803`** (tt sp-6)<br>**S2**: **`5.38 s/step`** (BF16 `r=222`), **`4.25 s/step`** (JAX FP8 `r=122`), **`4.32`** (`torchax`), **`4.94`** (tt) | **S1: `1.85×–2.03×`** (JAX), **`1.39×`** (tt)<br>**S2: `1.96×–2.002×`** (**100.1% linear!**) | S1 `cos(JAX BF16, tt FP8)` = **`0.9928`** (vid) / **`0.9961`** (aud); S2 `cos=0.9847`; 16-core 1080p strip QA passed | ✅ Verified |
| **3. `OmniVAE T2AV` (`2.6B`)** | **`cfg=2 × sp=8`** (`4×4` for dual 3-slot) | `256×256×121f` @ 24fps + 48kHz audio, 50 steps, `dual` CFG `4.0` | `1.52 s` (BF16)<br>`~1.40 s` (FP8) | **`0.83 s`** (JAX BF16 / `torchax`), **`0.77 s`** (JAX FP8), **`0.815 s` / `0.791 s`** (`torch_tpu` BF16 / FP8 denoise), **`1.38 s`** (`4×4` 3-slot) | **`1.83×–1.97×`** vs `v7x-8`<br>**`4.84×`** vs `v6e-8` | **`PSNR(JAX BF16, tt BF16) = 46.51 dB`**, FP8 `28.10 dB`; audio RMS `0.1112 / 0.1099`; pixel-matched strips | ✅ Verified |
| **4. `MOVA-720p` (`31B` dual-expert)** | **`cfg=2 × sp=8`** | `1280×720×193f` @ 24fps + 48kHz audio, 50 steps (`S_v=176,400`) | `584.7 s` (JAX BF16)<br>`204.8 s` (JAX T3)<br>`242.8 s` (tt T3) | **`350.10 s`** (`7.00 s/step`, 16-rank `torch_tpu` BF16 dense; load `11.47 s`)<br>*Tier 3 `--fp8 --lossy` & JAX/torchax pending next Spot slice* | **`1.67×`** vs `v7x-8` JAX BF16<br>**`2.24×`** vs `v6e-8` | BF16 latents `lat_v std=0.8566, lat_a std=0.9669` saved; Tier 3 + MP4 QA pending | ⏳ In Progress |
| **5. `Qwen-Image-2.1` (`7.1B`)** | **`dp=2 × tensor=8`** (CFG-free) | `1024×1024`, 20 steps (JAX / `torchax` / 16-rank `torch_tpu`) | `~1.0 s/img` | *Pending next Spot slice* | Target: **`2.00×` throughput** | Pending | ⏳ Queued |
| **6. `VideoGym-LTX-2.3` (`22B`)** | **`cfg=4 × sp=4`** (all 4 CFG/STG branches parallel!) | `512×768×129f` + audio, 30 steps (JAX / `torchax` / 16-rank `torch_tpu`) | `cfg=4×sp=2` | *Pending next Spot slice* | Target: **`~1.8×` latency** | Pending | ⏳ Queued |
| **7. `MiniMax-H3` (`35B`, 56 heads)** | **`dp=2 × tp=8`** (CFG-free) | `768×1344×345f` T2VA, 20 steps | `24.6 s` (JAX) | *Pending next Spot slice* | Target: **`2.00×` throughput** | Pending | ⏳ Queued |
| **8. `MiniMax-H3-Image` (`2K`)** | **`dp=2 × tp=8`** (CFG-free) | `2048×2048`, 6 steps (JAX / 16-rank `torch_tpu`) | `~4.4 s` | *Pending next Spot slice* | Target: **`2.00×` throughput** | Pending | ⏳ Queued |
| **9. `MOSS-SoundEffect-v2` (`1.3B`)** | **`cfg=2 × sp=8`** (`1500→1504` pad) | `10.0 s` 48kHz audio, 100 steps (`seq` vs `heads`) | `cfg=2×sp=4` | *Pending next Spot slice* | Target: **`~1.6–1.8×`** | Pending | ⏳ Queued |

---

## 4. Model 1 — `MOSS-Image` (`5B`, 1K & 2K) on `v7x-16`

Prompt: `"a red fox in the snow"`, `seed=42`, `50` steps, `guidance=3.0`, `uncond_skip_layers=22`, mesh **`cfg=2 × tp=8`** (Qwen3.5-9B text encoder intra-host `tensor=8`, Flux2 VAE 16-core decode).

| Resolution | Backend & Precision | Warm E2E (s) | Denoise (s) | Decode (s) | Per-Step (ms) | Quality / Parity (`vs JAX BF16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`1024×1024` (1K)** | **Native JAX BF16** (+ 8-flag `LIBTPU_INIT_ARGS`) | **`1.68 s`** | **`1.68 s`** | `0.007 s` | `33.6 ms` | Reference (`std=68.2`; `1.75 s` without `LIBTPU_INIT_ARGS`) |
| `1024×1024` (1K) | Native JAX FP8 + `qk-fp8` | `2.03 s` | `2.02 s` | `0.007 s` | `40.4 ms` | `PSNR=19.68 dB`, `std=60.9` |
| `1024×1024` (1K) | **`torchax` DiT BF16** | **`1.77 s`** | **`1.77 s`** | `0.007 s` | `35.4 ms` | **`PSNR=42.31 dB`**, `std=68.4` |
| `1024×1024` (1K) | **16-rank `torch_tpu` (`2,2,2,2`) BF16** | — | **`1.688 s`** | `0.007 s` | **`33.76 ms`** | **`PSNR=22.57 dB`**, `std=67.0`; visually pixel-matched |
| `1024×1024` (1K) | **16-rank `torch_tpu` (`2,2,2,2`) FP8+`qk-fp8`+`fixed-m`** | — | **`1.771 s`** | `0.007 s` | `35.42 ms` | **`14.6%` faster than JAX FP8** (`2.03 s`) |
| **`2048×2048` (2K)** | **Native JAX BF16** (+ 8-flag `LIBTPU_INIT_ARGS`) | **`7.51 s`** | `7.49 s` | `0.021 s` | `149.8 ms` | Reference (`std=51.0`; `8.00 s` without `LIBTPU_INIT_ARGS`) |
| `2048×2048` (2K) | Native JAX FP8 + `qk-fp8` | `10.54 s` | `10.52 s` | `0.021 s` | `210.4 ms` | `PSNR=18.72 dB` |
| `2048×2048` (2K) | **16-rank `torch_tpu` (`2,2,2,2`) BF16** | — | **`7.366 s`** | `0.021 s` | **`147.32 ms`** | **Beats Native JAX (`7.49 s`)**; **`PSNR=23.78 dB`**, `std=49.9` |
| `2048×2048` (2K) | **16-rank `torch_tpu` (`2,2,2,2`) FP8+`qk-fp8`+`fixed-m`** | — | **`7.870 s`** | `0.021 s` | `157.40 ms` | **`25.2%` faster than JAX FP8 (`10.54 s`)** |

**Sharding Analysis**: At `hidden=2560` (`5B`), `TP=8` shrinks per-device linear width to `320` (`1.25` MXU tiles) and doubles the intra-host All-Reduce ring diameter vs `v7x-8`'s `TP=4` (`640` dim, 1-hop pair: `1.28 s` 1K / `6.32 s` 2K). Thus for `5B` models on `v7x-16`, **`DP=2 × (cfg=2 × tp=4)`** is strictly superior for production serving (`0.64 s/img` 1K / `3.16 s/img` 2K effective throughput).

---

## 5. Model 2 — `MAGI-2-preview` (`113.93B` S1 + `6.72B` S2 `1080p` + 16-Core S3) on `v7x-16`

Workload: Official `1080p` (`512×896 → 1088×1920`, `249` frames @ `25 fps` + `44.1 kHz` stereo audio, `seed=42`, `--torch-noise`), Stage 0b `Qwen3.5-27B` cached on PVC (`6.05 GiB` HBM, `cond=(1,23,5120)`, `uncond=(1,429,5120)`).

### 5.1 Lossless CFG-Parallel Architecture (`S_cond != S_uncond`)

MAGI-2 Stage 1 has asymmetric prompt lengths (`S_cond = 57,617` vs `S_uncond = 58,023`). All three backends execute **100% lossless CFG-parallel (`cfg=2 × cp/ep=8`)**:
- **JAX & `torchax`**: Pad both branches to `S_branch = 58,032` (`S_local = 7,254/core`) and pass per-branch `dynamic_kv = (57617, 58023)` into `splash` / `sparse_splash` (`emit_residuals=True`), masking the `415` / `9` padding tokens identically to sequential CFG.
- **`16-rank torch_tpu`**: Host 0 (`ranks 0..7`) executes `cond` on intra-host `inner_pg` while Host 1 (`ranks 8..15`) executes `uncond` on its intra-host `inner_pg`, exchanging velocities via a single 1-hop `outer_pg` collective per step.

### 5.2 Measured 3-Backend `v7x-16` Results vs `v7x-8`

| Backend & Precision | Stage 1 (`113.93B` MoE, `cfg=2×cp/ep=8`) | Stage 2 (`6.72B` 1080p Refiner, `cfg=2×cp=8`) | Stage 3 (16-Core VAE) | Peak HBM / Core | Cross-Backend Parity (`vs JAX BF16`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v7x-8` Reference** | JAX FP8: `3.089 s/step`<br>`torch_tpu` FP8 dense: `2.659 s/step`<br>`torch_tpu` sparse-6: `2.431 s/step` | BF16 `r=2,2,2`: `10.56 s/step`<br>FP8 `r=1,2,2`: `8.51 s/step` | 8-core `TurboVAED` | `~68 / 43 GiB` | Reference |
| **Native JAX BF16** (`r=2,2,2`) | **`1.674 s/step`** (**`~2.03×`** vs `v7x-8` BF16) | **`5.38 s/step`** (**`1.96×`** vs `10.56 s`) | Saved latents | `67.75 / 94.74 GiB` (`35.26 GiB` weights) | Reference |
| **Native JAX FP8** (`--fp8 --refiner-qk-fp8 --refiner-radius 1,2,2`) | **`1.669 s/step`** (**`1.85×`** vs `v7x-8` FP8) | **`4.25 s/step`** (**`2.002×`** — **100.1% linear!**) | **`249f 1088×1920` 16-core `TurboVAED`** + Oobleck stereo MP4 PASSED | **`42.73 / 94.74 GiB`** (`22.74 GiB` weights) | S1 `cos=0.9921` (vid) / `0.9940` (aud)<br>S2 `cos=0.9831`; visual 5-frame fox strip QA passed |
| **`torchax` FP8** (`--preview-backend torchax --refiner-backend torchax`) | **`1.679 s/step`** (`1.694` 3-step avg) | **`4.32 s/step`** (**`1.97×`** vs `8.51 s`) | — | **`31.18 / 94.74 GiB`** (lowest HBM!) | Zero-overhead parity with Native JAX |
| **16-rank `torch_tpu` FP8 Dense** (`2,2,2,2`) | **`1.907 s/step`** (**`1.39×`** vs `2.659 s`) | **`4.94 s/step`** (`r=1,2,2`, `4.85–5.01 s`) | — | — | **S1 `cos=0.9928` (vid) / `0.9961` (aud)**<br>**S2 `cos=0.9847`** (`video std=1.4333`, `audio std=0.7596`) |
| **16-rank `torch_tpu` FP8 Sparse-6** (`--sparse-window 6`) | **`1.803 s/step`** (`~1.77 s/step` steady sparse) | — | — | — | `video std=1.4440`, `audio std=0.6311` |

---

## 6. Model 3 — `OmniVAE T2AV` (`2.6B`) on `v7x-16`

Workload: `256×256×121` frames @ `24 fps` (`5.04 s` video) + `48 kHz` audio (`242,000` samples), `50` steps, `dual` CFG `guidance=4.0`, `seed=42`, prompt `"A close-up of ocean waves crashing onto a rocky shore under golden sunset light, with seagulls calling in the distance."`.

| Backend & Sharding | Warm E2E (s) | Denoise (s) | Per-Step (ms) | Decode (s) | Speedup vs `v7x-8` (`1.52 s`) / `v6e-8` (`3.73 s`) | Video PSNR (`vs JAX BF16`) | Audio RMS / Peak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native JAX BF16 (`cfg=2 × sp=8`)** | **`0.83 s`** | **`0.79 s`** | `15.8 ms` | **`0.04 s`** | **`1.83×`** / **`4.49×`** | Reference (`std=39.36`) | `0.1112` / `0.8021` |
| **Native JAX FP8 + `qk-fp8` + `fixed-m` (`cfg=2 × sp=8`)** | **`0.77 s`** | **`0.73 s`** | **`14.6 ms`** | **`0.04 s`** | **`1.97×`** / **`4.84×`** | **`28.10 dB`** | `0.1014` / `0.8081` |
| **Native JAX `4×4` Dual 3-Slot (`modality_guidance=6.0`)** | **`1.38 s`** | `1.34 s` | `26.8 ms` | `0.04 s` | True parallel 3-slot CFG | Verified | Verified |
| **`torchax` BF16 (`cfg=2 × sp=8`)** | **`0.83 s`** | **`0.79 s`** | `15.8 ms` | **`0.04 s`** | **`1.83×`** (`0.0%` overhead vs JAX!) | Verified | Verified |
| **16-rank `torch_tpu` BF16 (`2,2,2,2`, `cfg=2 × sp=8`, `aot-group=6`)** | — | **`0.815 s`** | `16.31 ms` | `0.04 s` (JAX S3) | **`1.74×` denoise** | **`46.51 dB`** (pixel-identical strips!) | `0.1099` / `0.7972` |
| **16-rank `torch_tpu` FP8 + `qk-fp8` + `fixed-m` (`2,2,2,2`)** | — | **`0.791 s`** | **`15.81 ms`** | — | **`1.80×` denoise** | Verified | Verified |

---

## 7. Model 4 — `MOVA-720p` (`31B` Dual-Expert I2AV) on `v7x-16` *(In Progress)*

Workload: `1280×720×193` frames @ `24 fps` (`8.04 s` video + `48 kHz` audio), `50` steps, `CFG=5.0`, `S_v = 176,400` video tokens, mesh **`cfg=2 × sp=8`** (`s_loc = 22,050`, `h_loc = 5`).

- **16-rank `torch_tpu` BF16 Dense (`cfg=2 × sp=8`, `aot-group=5`)**:
  - Weight load: **`11.47 s`** (all 4 DiT modules across 16 ranks)
  - Warm 50-step denoise: **`350.10 s`** (**`7.00 s/step`**, **`1.67×`** vs `v7x-8` Native JAX BF16 `584.7 s`, **`2.24×`** vs `v6e-8` `785 s`; cold `run 0 = 387.82 s`)
  - Output latents: `lat_v std=0.8566`, `lat_a std=0.9669` (saved to PVC for Stage 3 decode)
- *Tier 3 (`--fp8 --lossy`) across `torch_tpu` / Native JAX / `torchax`, Stage 3 MP4 visual QA, and Models 5–9 (`Qwen-Image-2.1`, `LTX-2.3`, `MiniMax-H3`, `MiniMax-H3-Image`, `MOSS-SoundEffect-v2`) will be appended upon completion of the next `v7x-16` Spot slice.*

---

## 8. Reproducible `v7x-16` Launch Commands / 可复现启动命令

All `v7x-16` runs use [`scripts/run_v7x16_pod.sh`](../scripts/run_v7x16_pod.sh), which dispatches synchronized execution across both GKE `v7x-16` hosts:

```bash
# MAGI-2-preview (114B S1 + 6.72B S2 1080p + 16-core S3, Native JAX FP8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.magi2.jax_pipeline \
  --model-dir /workspace/shun/magi2_preview_weights --resolution 1080p \
  --steps 100 --refiner-steps 5 --fp8 --refiner-qk-fp8 --refiner-radius 1,2,2

# MAGI-2-preview (16-rank torch_tpu FP8 dense, cfg=2 x cp/ep=8):
bash scripts/run_v7x16_pod.sh --mode torch_tpu --repo-dir /local_ram/route_c_repo \
  --env "DT_AOT_PERSIST=/local_ram/aot_magi2_v7x16" -- \
  -m diffusers_tpu.backends.torchtpu_magi2 --mode denoise --resolution 1080p \
  --steps 100 --refiner-steps 5 --fp8 --refiner-qk-fp8 --refiner-radius 1,2,2

# OmniVAE T2AV (0.77s Native JAX FP8 / 0.79s 16-rank torch_tpu FP8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.omnivae.pipeline \
  --dit-backend jax --runs 2 --seed 42 --fp8 --qk-fp8 --fixed-m

# MOVA-720p (16-rank torch_tpu cfg=2 x sp=8):
bash scripts/run_v7x16_pod.sh --mode torch_tpu --repo-dir /local_ram/route_c_repo \
  --env "DT_AOT_PERSIST=/local_ram/aot_mova_v7x16" -- \
  -m diffusers_tpu.backends.torchtpu_mova --repo /workspace/shun/mova_720p_weights \
  --stage0-npz s0_720p.npz --latents-out tt_720p_lat.npz --cfg-parallel 2 --fp8 --lossy --runs 2
```
