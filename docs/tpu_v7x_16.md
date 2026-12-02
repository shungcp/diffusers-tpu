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
| **3. `OmniVAE T2AV` (`2.6B`)** | **`cfg=2 × sp=8`** (`4×4` for dual 3-slot) | `256×256×121f` @ 24fps + 48kHz audio, 50 steps, `dual` CFG `4.0` | `1.52 s` (BF16)<br>`1.21 s` (`--lossy`) | **`0.83 s`** (JAX BF16 / `torchax`), **`0.77 s`** (JAX FP8), **`0.56 s`** (JAX `--lossy`, **216 FPS!**), **`0.815 s` / `0.791 s`** (`torch_tpu` BF16 / FP8 denoise), **`1.38 s`** (`4×4` 3-slot), `1.42 s` (`1×16`) | **`1.83×–2.16×`** vs `v7x-8`<br>**`6.66×`** vs `v6e-8` (`--lossy`) | **`PSNR(JAX BF16, tt BF16) = 46.51 dB`**, FP8 `28.10 dB`; all strips incl. `0.56 s` lossy passed | ✅ Verified |
| **4. `MOVA-720p` (`31B` dual-expert)** | **`cfg=2 × sp=8`** | `1280×720×193f` @ 24fps (8.04s) + 48kHz audio, 50 steps (`S_v=176,400`) | `588.1 s` (JAX BF16)<br>`204.8 s` (JAX/`torchax` T3)<br>`242.8 s` (tt T3 denoise) | **`104.1 s`** (JAX T3 `--fp8 --lossy`)<br>**`104.1 s`** (`torchax` T3, **`0.0%` overhead**)<br>**`119.92 s`** (`torch_tpu` T3 denoise, +`6.04 s` S3)<br>**`350.10 s`** (`torch_tpu` BF16 dense) | **`1.97×`** (JAX / `torchax` T3)<br>**`2.025×`** (`torch_tpu` T3 — **101.2% linear!**)<br>**`7.57×`** vs `v6e-8` (`788 s`) | All 4 720p MP4s (`8.06 s` + audio) visually verified; `torchax` pixel-identical to JAX; `tt` lossy matches dense BF16 | ✅ Verified |
| **5. `Qwen-Image-2.1` (`7.1B`)** | **`dp=2 × tensor=8`** (CFG-free `DP=2`) | `1024×1024`, 20 steps (JAX BF16/FP8, `torchax`, 16-rank `torch_tpu` BF16/FP8) | `0.59 s` (JAX BF16)<br>`0.48 s` (JAX FP8)<br>`0.91 / 0.89 s` (tt) | **`0.59 s`** (JAX BF16), **`0.46 s`** (JAX FP8+`qk-fp8`+`fixed-m`), **`1.12 s`** (`torchax`), **`0.95 s`** (tt BF16), **`0.67 s`** (tt FP8 w/ fastpath)<br>*(`0.23 s/img` eff. JAX FP8 w/ `DP=2`)* | **`2.00×–2.66×` throughput** (`DP=2`, zero cross-host traffic) | `jax_bf16 vs jax_fp8 = 24.23 dB`, `vs torchax = 24.61 dB`, `tt_bf16 vs tt_fp8 = 29.76 dB`; all 5 PNGs passed | ✅ Verified |
| **6. `VideoGym-LTX-2.3` (`22B`)** | **`cfg=4 × sp=4`** (all 4 CFG/STG branches parallel, intra-host `sp=4`!) | `512×768×129f` @ 24fps (5.33s) + audio, 30 steps (JAX, `torchax`, 16-rank `torch_tpu`) | `6.60 s` (JAX BF16)<br>`5.82 s` (JAX FP8)<br>`7.04 s` (`torchax`)<br>`8.58 / 7.67 s` (tt) | **`3.97 s`** (JAX BF16), **`3.70 s`** (JAX FP8 `4×4` vs `4.18 s` `2×8` vs `4.36 s` `1×16`), **`4.27 s`** (`torchax` BF16), **`5.12 s`** (tt BF16), **`4.54 s`** (tt FP8) | **`1.57×–1.69×`** vs `v7x-8`<br>**`4.06×`** vs `v6e-8` (`15.03 s`)<br>**`1.44×` real-time!** | All 5 MP4 strips (`5.38 s` + audio) visually verified; `tt_bf16` & `tt_fp8` pixel-identical | ✅ Verified |
| **7. `MiniMax-H3` (`35B`, 56 heads) + `Pika-H3-Flex`** | **`dp=2 × tp=8`** (CFG-free `DP=2`, 100% resident) | `768×1344×345f` (15s) T2VA (`20` steps & Pika `6` steps) + `141f` `ref2va` | Pika 6-step: `24.6 s` FP8 | **20-step T2VA**: **`78.9 s`** (JAX BF16), **`69.4 s`** (JAX FP8), **`5.5 s/step`** (`torchax`), **`119.7 s`** denoise / **`161.8–168.3 s`** E2E (`torch_tpu`)<br>**Pika 6-step**: **`24.4 s`** FP8 (`12.2 s/vid` eff.)<br>**`ref2va` (`141f`)**: **`32.9 s`** (`33.8 s` incl. warm encodes) | **`2.00×–2.02×` throughput** (`DP=2`); 16-core tile-sharded 345f VAE decode **`2.5–2.6 s`**! | All T2VA, `Pika-H3-Flex`, and `ref2va` strips visually verified (zero tile seams) | ✅ Verified |
| **8. `Agnes-Video-H3-MoE`** | **`dp=2 × tp=8`** (`DP=8` 0-ICI `gmm=1` MoE blocks 15–34) | `768×1344×345f` (15s) T2VA, 20 steps (`shared 3072 + 8×6144` top-1) | Single-host `v7x-8` | **`78.8 s`** (JAX BF16: `75.4 + 2.6 s`)<br>**`70.3 s`** (JAX FP8: `66.7 + 2.5 s`)<br>*(`35.2 s/video` eff. FP8 w/ `DP=2`)* | **`2.00×` throughput** (`DP=2`); BF16 denoise **`75.4 s`** beats dense H3 (`75.8 s`)! | Both BF16 & FP8 345f 768p strips visually verified (zero MoE/tile artifacts) | ✅ Verified |
| **9. `MOSS-SoundEffect-v2.0` (`1.3B`)** | **`cfg=2 × seq=8`** (`1500→1504` padded SP; `12` heads indivisible by `8`) | `10.0 s` 48kHz audio, 100 steps (`seq` `2×8` vs `1×16` vs `heads`) | `cfg=2 × sp=4` | **`0.48 s` E2E** (`2×8` `denoise 0.47 s, decode 0.01 s`) vs **`0.80 s`** (`1×16`) | **`1.67×`** vs `1×16`; **`20.8×` faster than real-time!** (`4.7 ms/step`) | `sr=48000, dur=10.00 s, peak=0.2464, rms=0.0051` verified | ✅ Verified |
| **10. `MiniMax-H3-Image` (`35B`, 56 heads)** | **`dp=2 × tp=8`** (CFG-free `DP=2`, `DT_STREAM_SHARD=whole`) | `2048×2048` (2K) & `4736×3552` (4K, 16.8MP), 6 steps (JAX, `torchax`, 16-rank `torch_tpu`) | `0.610 s` (2K)<br>`2.344 s` (4K) | **2K**: **`0.530 s`** (JAX BF16), **`0.531 s`** (`torchax` BF16+`qk-fp8`), **`0.559 s`** (`torch_tpu` BF16), **`0.537 s`** (`torch_tpu` FP8+`qk-fp8`), `0.790 s` (JAX FP8)<br>**4K**: **`2.218 s`** (JAX BF16), `3.182 s` (JAX FP8)<br>*(`0.265 s/img` 2K / `1.109 s/img` 4K eff. w/ `DP=2`)* | **`2.30×` 2K** & **`2.11×` 4K** throughput vs `v7x-8` (`DP=2`); `torchax` `0.2%` overhead; `tt` FP8 `-32%` vs JAX FP8! | All 7 2K & 4K frosted-fox PNGs visually passed (zero VAE tile seams) | ✅ Verified |

### 3.1 Head-to-Head 16-Core Sharding Strategy A/B Comparison (`v7x-16`) / 多策略实测对比

Direct live A/B measurements on `v7x-16` (`2×2×2`) prove why **topology-aware 2D meshes (`cfg/dp` on the 1-hop Z-axis, `sp/tp/ep` strictly intra-host)** beat flat `1×16` cross-host sharding on every single model class:

| Model / 模型 | Head Count (`% 16`) | `1×16` (Flat Cross-Host SP/CP) | `2×8` (1-Hop Z-Axis CFG/DP × Intra-Host 8) | `4×4` (4-Branch CFG × Intra-Host 4) | Architectural Takeaway / 结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`OmniVAE T2AV` (`2.6B`, BF16)** | `24` (`% 8 == 0`, seq-SP) | `1.42 s` (`denoise 1.38 s`) | **`0.83 s`** (`denoise 0.79 s`, **`1.71×` faster!**)<br>*(`--lossy`: **`0.56 s`**, 216 FPS)* | `1.38 s` *(3-slot dual CFG)* | Avoiding cross-host all-gather per layer + splitting `B=2` CFG across Z cuts latency **`-41.5%`** |
| **`MOSS-SoundEffect-v2.0` (`1.3B`)** | `12` (`% 8 != 0`, seq-SP) | `0.80 s` (`denoise 0.79 s`) | **`0.48 s`** (`denoise 0.47 s`, **`1.67×` faster!**) | *(heads `2×8` invalid: `12 % 8 != 0`)* | Exact same **`1.67×`** gain from keeping `seq=8` intra-host + CFG on Z-axis |
| **`VideoGym-LTX-2.3` (`22B`, FP8)** | `32` (`% 16 == 0`) | `4.36 s` (`denoise 4.00 s`, `25.5 GiB`) | `4.18 s` (`denoise 3.83 s`, `26.7 GiB`) | **`3.70 s`** (`denoise 3.35 s`, `29.2 GiB`, **`+19.4%` vs `1×16` / `+14.3%` vs `2×8`!**) | Parallelizing all 4 CFG/STG branches eliminates `4×` redundant audio/text compute while keeping `sp=4` intra-host |
| **`MAGI-2-preview` S1 (`114B`)** | `24` (`% 16 != 0`) | ❌ Blocked (`num_heads_q=24 % 16 != 0`) | **`1.669 s/step`** (S1) / **`4.25 s/step`** (S2, **`2.002×`**) | — | **`2×8`** is the unique zero-padding 16-core topology (`100.1%` linear scaling on S2!) |
| **`MOVA-720p` (`31B`)** | `40` (`% 16 != 0`) | ❌ Blocked (`num_heads=40 % 16 != 0`) | **`104.1 s`** JAX/`torchax`, **`119.92 s`** `torch_tpu` (**`2.025×`**) | — | **`2×8`** is the unique zero-padding 16-core topology (`101.2%` linear scaling on `torch_tpu`!) |
| **`MOSS-Image` (`5B`, `H=2560`)** | `20` (`% 8 != 0` w/ TP) | — | `1.68 s` (1K) / `7.37 s` (2K) (`TP=8` width `320` hurts vs `v7x-8` `1.28 s`) | **`DP=2 × (2×4)`**: `0.64 s/img` 1K eff. | Small-width 5B models should stay `TP=4` intra-host and replicate `DP=2` across hosts |
| **`Qwen-2.1` / `MiniMax-H3` / `Agnes-MoE` / `Pika` / `H3-Image`** | `40` / `56` (`% 16 != 0`) | ❌ Blocked (`40/56 % 16 != 0`) | **`dp=2 × tp/sp=8`**: **`2.00×–2.30×` throughput** (zero cross-host DiT ICI!) | — | CFG-free models with `40/56` heads map cleanly to zero-cross-host `DP=2 × 8` |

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
| **Native JAX BF16 (`cfg=1 × sp=16`, `--no-cfg-parallel`)** | `1.42 s` | `1.38 s` | `27.6 ms` | `0.04 s` | `1.07×` (`1.71×` slower than `2×8`!) | Verified | Verified |
| **Native JAX FP8 + `qk-fp8` + `fixed-m` (`cfg=2 × sp=8`)** | **`0.77 s`** | **`0.73 s`** | **`14.6 ms`** | **`0.04 s`** | **`1.97×`** / **`4.84×`** | **`28.10 dB`** | `0.1014` / `0.8081` |
| **Native JAX `--lossy` (`cfg=2 × sp=8`, TeaCache + `1×16` tail)** | **`0.56 s`** | **`0.51 s`** | **`10.2 ms` eff.** (`15` cached) | **`0.04 s`** | **`2.16×`** vs `v7x-8` `--lossy` / **`6.66×`** vs `v6e-8` (**216 FPS!**) | Crisp sunset ocean waves strip passed | Verified |
| **Native JAX `4×4` Dual 3-Slot (`modality_guidance=6.0`)** | **`1.38 s`** | `1.34 s` | `26.8 ms` | `0.04 s` | True parallel 3-slot CFG | Verified | Verified |
| **`torchax` BF16 (`cfg=2 × sp=8`)** | **`0.83 s`** | **`0.79 s`** | `15.8 ms` | **`0.04 s`** | **`1.83×`** (`0.0%` overhead vs JAX!) | Verified | Verified |
| **16-rank `torch_tpu` BF16 (`2,2,2,2`, `cfg=2 × sp=8`, `aot-group=6`)** | — | **`0.815 s`** | `16.31 ms` | `0.04 s` (JAX S3) | **`1.74×` denoise** | **`46.51 dB`** (pixel-identical strips!) | `0.1099` / `0.7972` |
| **16-rank `torch_tpu` FP8 + `qk-fp8` + `fixed-m` (`2,2,2,2`)** | — | **`0.791 s`** | **`15.81 ms`** | — | **`1.80×` denoise** | Verified | Verified |

---

## 7. Model 4 — `MOVA-720p` (`31B` Dual-Expert I2AV) on `v7x-16`

Workload: `1280×720×193` frames @ `24 fps` (`8.04 s` video + `48 kHz` audio), `50` steps, `CFG=5.0`, `S_v = 176,400` video tokens, mesh **`cfg=2 × sp=8`** (`s_loc = 22,050`, `h_loc = 5`), shared PVC compile cache (`/workspace/tmp/cc_mova_v7x16`).

| Backend & Tier (`cfg=2 × sp=8`) | Warm E2E (s) | Encode (s) | Denoise (s) | Decode (`193f 720p + 8s 48kHz`) | Peak HBM | Scaling vs `v7x-8` / `v6e-8` | Visual QA & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v7x-8` Reference** (JAX BF16 / JAX T3 / `torch_tpu` T3) | `588.1 s` / `204.8 s` / `242.8 s*` | `0.7 s` | `584.7` / `201.4` / `242.8 s` | `2.6 s` | `68.4` / `38.7 GiB` | `1.00×` / `3.85×` (`v6e-8`: `788 s`) | Reference (`docs/tpu_v7x.md` §10) |
| **Native JAX Tier 3 (`--fp8 --lossy`)** | **`104.1 s`** | **`0.8 s`** | **`102.3 s`** (`eval=26, cached=24`) | **`1.0 s`** | **`37.3–38.3 GiB`** | **`1.97×`** vs `v7x-8` / **`7.57×`** vs `v6e-8` | Crisp 8.06s 720p fox trotting across snow log + audio; `sparse_w=12 [47.7%]` |
| **`torchax` Tier 3 (`--dit-backend torchax --fp8 --lossy`)** | **`104.1 s`** | **`0.8 s`** | **`102.3 s`** (`eval=26, cached=24`) | **`1.0 s`** | **`37.3–38.3 GiB`** | **`1.97×`** (**`0.0%` overhead vs JAX!**) | Pixel-identical 5-frame strip vs Native JAX; warm `run 0 = 134.2 s` |
| **16-rank `torch_tpu` BF16 Dense (`aot-group=5`)** | — | Stage 0 cached | **`350.10 s`** (`7.00 s/step`) | `6.04 s` (warm S3) | — | **`1.67×`** vs `v7x-8` JAX BF16 (`2.24×` vs `v6e-8`) | Load `11.47 s`; `lat_v std=0.8566, lat_a std=0.9669`; crisp 720p MP4 passed |
| **16-rank `torch_tpu` Tier 3 (`--fp8 --lossy`, `aot-group=5`)** | — | Stage 0 cached | **`119.92 s`** (`eval=26, cached=24`) | **`6.04 s`** (warm S3) | — | **`2.025×`** vs `v7x-8` `torch_tpu` (**101.2% linear!**) | **`2.92×`** faster than `v7x-16` BF16 dense; `lat_v std=0.8492, lat_a std=0.9074`; matches BF16 visual strip |

---

## 8. Model 5 — `Qwen-Image-2.1` (`7.1B` Single-Stream DiT) on `v7x-16`

Workload: `1024×1024`, `20` steps, `seed=42`, prompt `"A cozy Japanese ramen shop at night in the rain, warm glowing lanterns, cinematic 35mm film photography"`, CFG-free **`dp=2 × tensor=8`** (each host processes an independent request with zero cross-host traffic for **`2.0×` serving throughput**).

| Backend & Precision (`dp=2 × tensor=8`) | Cold `run 0` (s) | Warm `run 1` E2E (s) | Denoise 20 Steps (s) | Text / VAE (s) | Effective Throughput (`DP=2`) | Parity & Visual QA |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native JAX BF16** | `29.75 s` | **`0.59 s`** | **`0.53 s`** (`26.5 ms/step`) | `0.03 / 0.03 s` | **`0.295 s/img`** (**`2.00×`** vs `v7x-8`) | Reference; crisp nocturnal ramen shop PNG |
| **Native JAX FP8 (`--fp8 --qk-fp8 --fixed-m`)** | `36.01 s` | **`0.46 s`** | **`0.42 s`** (**`21.0 ms/step`**) | `0.00 / 0.03 s` | **`0.230 s/img`** (**`2.09×`** vs `v7x-8` `0.48 s`) | **`PSNR = 24.23 dB`** vs JAX BF16; razor-sharp lanterns & rain |
| **`torchax` BF16** | `44.05 s` | **`1.12 s`** | — | — | **`0.560 s/img`** | **`PSNR = 24.61 dB`** vs JAX BF16; crisp PNG passed |
| **16-rank `torch_tpu` BF16** | `64.11 s` | **`0.95 s`** | **`0.68 s`** (`34.0 ms/step`) | `0.14 / 0.13 s` | **`0.475 s/img`** (**`1.92×`** vs `v7x-8`) | Crisp ramen shop PNG passed |
| **16-rank `torch_tpu` FP8** | `41.30 s` *(`21.93 s` w/ `DupUp3D`)* | **`0.67 s`** *(was `0.90 s` pre-`qwen21_cached_fastpath`)* | `0.65 s` *(pre-fastpath; async overlap `0.54 s` denoise+VAE)* | `0.13 s` text | **`0.335 s/img`** (**`2.66×`** vs `v7x-8` baseline) | **`PSNR = 29.76 dB`** vs `tt` BF16 (visually identical!) |

---

## 9. Model 6 — `VideoGym-LTX-2.3` (`22B` Audio-Video DiT) on `v7x-16`

Workload: `512×768×129` frames @ `24 fps` (`5.33 s` video + synchronized audio), `30` Euler steps, 4 CFG/STG/Modality branches (`guidance=3.0, stg=1.0, rescale=0.7`), optimal mesh **`cfg=4 × sp=4`** — **all 4 CFG/STG branches run in parallel across 16 cores while every `sp=4` sequence-parallel group stays 100% intra-host** (all 48 DiT blocks fully resident on HBM).

| Backend, Precision & Sharding | Warm E2E (s) | Encode (s) | Denoise 30 Steps (s) | Decode (s) | Peak HBM | Scaling vs `v7x-8` (`cfg=4×sp=2`) / `v6e-8` | Visual QA & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v7x-8` Reference** (JAX BF16 / FP8 / `torchax` / tt BF16 / FP8) | `6.60` / `5.82` / `7.04` / `8.58*` / `7.67* s` | `0.04 s` | `6.06` / `5.29` / `6.51` / `8.58` / `7.67 s` | `0.49 s` | `44.2` / `27.0 GiB` | `1.00×` (`v6e-8`: `15.03 s`) | Reference (`docs/tpu_v7x.md` §9) |
| **Native JAX BF16 (`cfg=4 × sp=4`)** | **`3.97 s`** | `0.04 s` | **`3.62 s`** (`120.7 ms/step`) | **`0.31 s`** | `46.4 GiB` | **`1.66×`** vs `v7x-8` / **`3.79×`** vs `v6e-8` | **1.34× faster than real-time!** Smooth 5.38s fox + audio strip passed |
| **Native JAX FP8 (`cfg=4 × sp=4`, `--fp8 --qk-fp8`)** | **`3.70 s`** | `0.04 s` | **`3.35 s`** (**`111.7 ms/step`**) | **`0.31 s`** | **`29.2 GiB`** | **`1.57×`** vs `v7x-8` / **`4.06×`** vs `v6e-8` | **1.44× faster than real-time!** Beats `2×8` by `+14.3%` & `1×16` by `+19.4%` denoise |
| Native JAX FP8 (`cfg=2 × sp=8` ablation) | `4.18 s` | `0.04 s` | `3.83 s` (`127.7 ms/step`) | `0.31 s` | `26.7 GiB` | `1.39×` vs `v7x-8` | 2× redundant audio/text compute vs `4×4` |
| Native JAX FP8 (`cfg=1 × sp=16` ablation) | `4.36 s` | `0.04 s` | `4.00 s` (`133.3 ms/step`) | `0.31 s` | `25.5 GiB` | `1.33×` vs `v7x-8` | Cross-host 16-way SP + 4× redundant audio/text compute |
| **`torchax` BF16 (`cfg=4 × sp=4`)** | **`4.27 s`** | `0.04 s` | **`3.92 s`** (`130.7 ms/step`) | **`0.31 s`** | `46.4 GiB` | **`1.65×`** vs `v7x-8` | Smooth 5.38s fox + audio strip matched JAX |
| **16-rank `torch_tpu` BF16 (`cfg=4 × sp=4`, `aot-group=8`)** | — | Stage 0 cached | **`5.12 s`** (`170.1 ms/step`) | JAX S3 MP4 | — | **`1.68×`** vs `v7x-8` `8.58 s` | DiT load `12.05 s`; `x std=0.8187, a std=2.4841`; crisp 5-frame strip passed |
| **16-rank `torch_tpu` FP8 (`cfg=4 × sp=4`, `aot-group=8`)** | — | Stage 0 cached | **`4.54 s`** (**`150.7 ms/step`**) | JAX S3 MP4 | — | **`1.69×`** vs `v7x-8` `7.67 s` | DiT load `10.98 s`; `x std=0.8153, a std=2.4835`; pixel-identical to `tt` BF16! |

---

## 10. Model 7 — `MiniMax-H3` (`35B`, T2VA `768×1344×345f`, `Pika-H3-Flex` 6-Step & `ref2va` `141f`) on `v7x-16`

Workload: `768×1344×345` frames (`15 s` 768p video + stereo audio, `S = 103,973` packed tokens), mesh **`dp=2 × tp=8`** (CFG-free `DP=2` with zero offload and zero cross-host DiT traffic), covering full 20-step T2VA, 6-step distilled `Pika-H3-Flex`, and `ref2va` (`768×1344×141f`, `3648×2048` reference -> `7,296` Qwen3-VL vision tokens + `7,296` 3D-VAE reference rows).

| Workflow & Backend (`dp=2 × tp=8`) | Warm Generate (s) | Denoise (s) | Per-Step (s) | 16-Core VAE Decode (s) | Effective Throughput (`DP=2`) | Visual QA & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **T2VA `345f` (20 steps) — Native JAX BF16** | **`78.9 s`** | **`75.8 s`** (19 calls) | `3.99 s` | **`2.6 s`** (345f tile-sharded!) | **`39.45 s/video`** | Audio `-53 dBFS`; photorealistic fox trotting in snow, zero tile seams |
| **T2VA `345f` (20 steps) — Native JAX FP8 (`--fp8 --qk-fp8`)** | **`69.4 s`** | **`66.0 s`** (19 calls) | **`3.47 s`** | **`2.5 s`** | **`34.70 s/video`** | 300 E4M3 layers across 50 blocks; crisp fox strip passed |
| **T2VA `345f` (20 steps) — `torchax` BF16 (`--jax-vae --sequence-parallel --full-lane-rope --pad-sequence-to 128`)** | *(`104.5 s` warm denoise)* | `19 × 5.5 s` steady | **`5.5 s`** | JAX decoder + BigVGAN | **`peak 17.47 / 94.74 GiB`** | `load 2 s`, `text_encoder 1.3 s`; crisp 14.38s MP4 + audio passed |
| **T2VA `345f` (20 steps) — 16-rank `torch_tpu` BF16 (`--compile-dit --ours-attn`)** | **`161.8–168.3 s`** | **`119.7 s`** (19 calls) | **`6.30 s`** | Included | **`~82.5 s/video`** | All 16 ranks completed cleanly; crisp 345f fox strip passed |
| **`Pika-H3-Flex` `345f` (6 steps) — Native JAX FP8 (`--fp8 --qk-fp8`)** | **`24.4 s`** | **`20.8 s`** (6 calls) | **`3.47 s`** | **`2.5 s`** | **`12.20 s/video`** (**`2.02×`** vs `v7x-8` `24.6 s`!) | 312 LoRA modules merged; crisp snowy birch forest fox strip passed |
| **`ref2va` `141f` (20 steps) — Native JAX BF16** | **`32.9 s`** (**`33.8 s`** incl. warm encodes) | **`31.1 s`** (19 calls) | **`1.64 s`** | **`1.0 s`** | **`16.9 s/video`** | Warm `host prep 0.13 s + vision/text 0.37 s + ref VAE 0.39 s`; faithfully animates ref fox portrait |

*Multi-host fix verified live on `v7x-16`*: added missing `import numpy as np` in [`diffusers_tpu/models/minimax_h3/jax_vae.py`](../diffusers_tpu/models/minimax_h3/jax_vae.py) required by `load_decoder` on multi-host meshes.

---

## 11. Model 8 — `Agnes-Video-H3-MoE` (`768×1344×345f` 15s MoE A/V) on `v7x-16`

Workload: `Agnes-AI/Agnes-Video-H3-MoE` (`768×1344×345f`, 20 steps, `S = 103,973`), replacing DiT blocks `15–34` FFNs with `shared 3072 + 8 × 6144` top-1 MoE (`DP=8` 0-ICI replicated experts with `gmm=1, tile=256×2048×1024`, LoRA merged in `15.5–17.0 s`) on **`dp=2 × tp=8`**.

| Precision (`dp=2 × tp=8`) | Warm Generate (s) | Denoise (19 calls) | Per-Step (s) | 16-Core VAE Decode (s) | Effective Throughput (`DP=2`) | Visual QA & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native JAX BF16** | **`78.8 s`** | **`75.4 s`** | `3.97 s` | **`2.6 s`** | **`39.40 s/video`** | **Faster than dense H3 BF16 (`75.8 s`)!** Zero MoE/tile artifacts across 345f |
| **Native JAX FP8 (`--fp8 --qk-fp8`)** | **`70.3 s`** | **`66.7 s`** | **`3.51 s`** | **`2.5 s`** | **`35.15 s/video`** | 300 quantized linears + 0-ICI MoE; crisp 345f snowy fox strip passed |

---

## 12. Model 9 — `MOSS-SoundEffect-v2.0` (`1.3B` 48 kHz Audio) on `v7x-16`

Workload: `OpenMOSS-Team/MOSS-SoundEffect-v2.0`, `10.0 s` 48 kHz mono audio (denoises fixed 30 s latent `1500` frames at 50 Hz -> crops to `10.0 s`), `100` steps, `CFG=4.0`, `seed=42`, prompt `"The crisp, rhythmic click-clack of fast typing on a mechanical keyboard."`.

- **16-Core Sharding A/B**:
  - Because the 1.3B audio DiT has **`12` attention heads** (`12 % 8 != 0`), `split=heads` is invalid on `cfg=2 × heads=8`.
  - **`cfg=1 × seq=16`** (`1500 → 1504` cross-host SP): **`0.80 s` E2E** (`denoise 0.79 s`, `decode 0.01 s`, cold `run 0 = 47.18 s`).
  - **`cfg=2 × seq=8` (optimal single-request)** (`1500 → 1504`, 1-hop Z-axis CFG + intra-host `seq=8`): **`0.48 s` E2E** (**`text 0.00 s, denoise 0.47 s [4.7 ms/step!], decode 0.01 s`** — **`1.67×` faster than `1×16`** and **`20.8×` faster than real-time!**; load `10.1 s`, cold `39.44 s`; WAV QA `sr=48000, ch=1, dur=10.00 s, rms=0.0051, peak=0.2464`).
- *Multi-host fix verified live on `v7x-16`*: replaced `jax.devices("cpu")[0]` (Host 0's CPU, non-addressable on Host 1) with `jax.local_devices(backend="cpu")[0]` in [`diffusers_tpu/models/moss_soundeffect/jax_dit.py`](../diffusers_tpu/models/moss_soundeffect/jax_dit.py).

---

## 13. Model 10 — `MiniMax-H3-Image` (`35B`, 6-Step 2K & 4K) on `v7x-16`

Workload: `MiniMaxAI/MiniMax-H3-Image` (reusing shared `MiniMaxAI/MiniMax-H3` `Qwen3-VL` `text_encoder`), `6` steps, `seed=42`, prompt `"A cinematic close-up portrait of a red fox in a snowy pine forest at dawn, crisp frost on whiskers, golden rim light, ultra-detailed 4K."`, mesh **`dp=2 × tp=8`** (56 heads -> `7` heads/core intra-host, `DT_STREAM_SHARD=whole` + `scoped_vmem=65536 KiB`, zero cross-host traffic for `2×` serving throughput).

| Resolution & Backend (`dp=2 × tp=8`) | Warm `run 1` E2E (s) | Text / Prep (s) | Denoise 6 Steps (s) | 2D ViT VAE Decode (s) | Effective Throughput (`DP=2`) | Parity & Visual QA |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`2048×2048` (2K) — Native JAX BF16** | **`0.530 s`** | `0.012 / 0.004 s` | **`0.490 s`** | **`0.024 s`** | **`0.265 s/img`** (**`2.30×`** vs `v7x-8` `0.610 s`) | Reference; studio-sharp frosted fox portrait, zero VAE seams |
| **`2048×2048` (2K) — `torchax` BF16+`qk-fp8`** | **`0.531 s`** | `0.012 s` | **`0.492 s`** | **`0.024 s`** | **`0.266 s/img`** (**`0.2%` overhead vs JAX!**) | `PSNR = 17.78 dB` (`qk-fp8`); visually identical fox portrait |
| **`2048×2048` (2K) — 16-rank `torch_tpu` BF16** | **`0.559 s`** | `0.018 / 0.003 s` | **`0.516 s`** | **`0.022 s`** | **`0.280 s/img`** (**`2.18×`** vs `v7x-8`) | `PSNR = 18.15 dB` vs JAX BF16; visually identical fox portrait |
| **`2048×2048` (2K) — 16-rank `torch_tpu` FP8+`qk-fp8`** | **`0.537 s`** | `0.019 / 0.004 s` | **`0.491 s`** | **`0.023 s`** | **`0.269 s/img`** (**`-32%`** faster than JAX FP8!) | Cold `33.09 s`; razor-sharp frosted fox portrait (slight pose shift under E4M3) |
| `2048×2048` (2K) — Native JAX FP8+`qk-fp8` | `0.790 s` | `0.012 / 0.004 s` | `0.750 s` | `0.024 s` | `0.395 s/img` | `PSNR = 18.11 dB`; on short 2K (`4,096` tok), JAX BF16 beats JAX FP8 by `+49%` |
| **`4736×3552` (4K, 16.8MP) — Native JAX BF16** | **`2.218 s`** | `0.015 / 0.011 s` | **`2.126 s`** | **`0.066 s`** | **`1.109 s/img`** (**`2.11×`** vs `v7x-8` `2.344 s`) | `16,428` tokens; breathtaking 16.8MP snowy pine forest fox, `66 ms` VAE decode! |
| `4736×3552` (4K, 16.8MP) — Native JAX FP8+`qk-fp8` | `3.182 s` | `0.012 / 0.010 s` | `3.092 s` | `0.067 s` | `1.591 s/img` | BF16 (`2.218 s`) beats JAX FP8 (`3.182 s`) by `+43%` even at 4K |

---

## 14. Reproducible `v7x-16` Launch Commands / 可复现启动命令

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

# OmniVAE T2AV (0.56s --lossy / 0.77s FP8 / 0.83s BF16):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.omnivae.pipeline \
  --dit-backend jax --runs 2 --seed 42 --lossy

# MOVA-720p (104.1s JAX/torchax Tier 3 or 119.9s 16-rank torch_tpu Tier 3):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.mova.pipeline \
  --repo /workspace/shun/mova_720p_weights --height 720 --width 1280 --frames 193 \
  --steps 50 --runs 2 --dit-backend jax --fp8 --lossy --compile-cache-dir /workspace/tmp/cc_mova_v7x16

# Qwen-Image-2.1 (0.46s Native JAX FP8 / 0.67s 16-rank torch_tpu FP8, dp=2 x tensor=8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.qwen_image_21.jax_pipeline \
  --height 1024 --width 1024 --steps 20 --runs 2 --fp8 --qk-fp8 --fixed-m

# VideoGym-LTX-2.3 (3.70s Native JAX FP8 / 4.54s 16-rank torch_tpu FP8, cfg=4 x sp=4):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.ltx2.pipeline \
  --repo /workspace/shun/ltx23_weights --height 512 --width 768 --frames 129 \
  --steps 30 --cfg-parallel 4 --fp8 --qk-fp8 --runs 2 --compile-cache-dir /workspace/tmp/cc_ltx2_v7x16

# MiniMax-H3 T2VA 15s 768p (69.4s FP8), Pika-H3-Flex 6-step (24.4s FP8) & Agnes-Video-H3-MoE (70.3s FP8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.minimax_h3.jax_pipeline \
  --height 768 --width 1344 --num-frames 345 --steps 20 --chips 16 --fp8 --qk-fp8 \
  --warmup --torch-noise --vae-tile-overlap-px 32 --compile-cache /workspace/tmp/cc_h3_v7x16_fp8

# MiniMax-H3-Image (0.530s 2K BF16 / 2.218s 4K BF16 JAX, 0.531s torchax, 0.537s 16-rank torch_tpu FP8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo \
  --env "DT_STREAM_SHARD=whole" --env "LIBTPU_INIT_ARGS=--xla_tpu_scoped_vmem_limit_kib=65536" -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.minimax_h3.jax_image_pipeline \
  --chips 16 --width 2048 --height 2048 --steps 6 --runs 2 --warmup --adaln-host --full-lane-rope --segments

# MOSS-SoundEffect-v2.0 (0.48s E2E for 10s 48kHz audio, cfg=2 x seq=8):
bash scripts/run_v7x16_pod.sh --mode jax --repo-dir /local_ram/route_c_repo -- \
  /workspace/venvs/venv_052/bin/python -u -m diffusers_tpu.models.moss_soundeffect.pipeline \
  --seconds 10.0 --steps 100 --cfg 2 --split seq --runs 2 --compile-cache-dir /workspace/tmp/cc_sfx_v7x16
```
