# Known small wins and open items / 已知小收益与待办项

Measured items judged not worth the complexity at the time, plus open checks and optimizations left for follow-up. Numbers are from a TPU v6e-8 unless noted. Reviewed 2026-12-31 against `libtpu 0.0.55`.

测过、当时判断不值得为之增加复杂度的优化,以及后续待核实与待做的项。除注明外数字均为 TPU v6e-8。2026-12-31 对照 `libtpu 0.0.55` 复核。

## Open on `libtpu 0.0.55` / `libtpu 0.0.55` 待核实与待做

- **Default and extend direct FP8 `jax_op` for `torch_tpu` (v7x-8).** On `libtpu 0.0.55`, `torch._scaled_mm` emits fp32 operand casts before `dot_general` and slows down W8A8 FP8 on v7x-8. `DT_TT_FP8_JAX_OP` still defaults to `0` in `tt_common.py` and `text_bucket_tt.py` (and is not set in `scripts/`), affecting H3, H3-Image, and `torchtpu_qwen21.py`; `moss_image/torch_dit.py` and `omnivae/torch_dit.py` still call `torch._scaled_mm` directly (LTX-2.3 and MOVA already use `jax_op`). Also re-check `torch_tpu` H3-Video on `torch-tpu 0.3.0` (the current v7x-8 table in `docs/tpu_v7x.md` used `0.2.0`).

  **默认开启并补齐 `torch_tpu` 的直连 FP8 `jax_op`(v7x-8)。** 在 `libtpu 0.0.55` 上,`torch._scaled_mm` 会在 `dot_general` 前插入 fp32 类型转换,拖慢 v7x-8 的 W8A8 FP8。`tt_common.py` 和 `text_bucket_tt.py` 里的 `DT_TT_FP8_JAX_OP` 仍默认 `0`(各 `scripts/` 也未默认开启),涉及 H3、H3-Image 与 `torchtpu_qwen21.py`;`moss_image/torch_dit.py` 和 `omnivae/torch_dit.py` 仍在直接调用 `torch._scaled_mm`(LTX-2.3 和 MOVA 已走 `jax_op`)。另外 `docs/tpu_v7x.md` 当前的 H3-Video `torch_tpu` 表用的是 `0.2.0`,待在 `0.3.0` 上复核。

- **MiniMax-H3-Image 4K `no_lp` end-to-end check (v7x-8).** Re-run `4736x3552` BF16 and `--fp8` (BF16-QK) with `DT_SPLASH_SM_LLO=no_lp` (kernel microbenchmark: 0.769 -> 0.696 ms) and fill in `README.md` / `docs/tpu_v7x.md`.

  **MiniMax-H3-Image 4K `no_lp` 端到端复测(v7x-8)。** 用 `DT_SPLASH_SM_LLO=no_lp` 复测 `4736x3552` BF16 与 `--fp8`(BF16-QK)(单 kernel 微基准 0.769 → 0.696 ms),补回 `README.md` 与 `docs/tpu_v7x.md`。

- **MiniMax-H3-Video remaining wins (v7x-8).** On v7x-8, JAX FP8 non-core overhead is down to 2.67 s over 19 steps: (1) drop the 20,480-token slab SparseCore copy stall via `k=7` (`10240,12288,14336,14336,16384,18432,18432`) or `--xla_tpu_enable_offloading_copy_to_sparsecore=false` (est. 0.21–0.25 s); (2) single-pass Pallas `SwiGLU + FP8 quant` in JAX (est. 0.29–0.35 s); (3) port `DT_TO_OUT_FP8_PALLAS` and asymmetric Q-slabs to `torch_tpu` (est. 0.40–0.50 s); (4) re-check Agnes-MoE (69.3 s), Pika, and `ref2va` with the `f628098` Splash tiles.

  **MiniMax-H3-Video 剩余小收益(v7x-8)。** v7x-8 上 JAX FP8 非核心开销已只剩 2.67 秒 / 19 步:(1) 用 `k=7`(`10240,12288,14336,14336,16384,18432,18432`)或 `--xla_tpu_enable_offloading_copy_to_sparsecore=false` 去掉 20,480 token 分片的 SparseCore 拷贝停顿(预计 0.21–0.25 秒);(2) JAX 单遍 Pallas `SwiGLU + FP8 quant`(预计 0.29–0.35 秒);(3) 把 `DT_TO_OUT_FP8_PALLAS` 和非对称 Q-slab 移植到 `torch_tpu`(预计 0.40–0.50 秒);(4) 用 `f628098` 的新 Splash 分块复核 Agnes-MoE(69.3 秒)、Pika 与 `ref2va`。

- **`gs://` checkpoint streaming coverage.** Verify `fb1bff7` on v7x-8 (especially host RAM for `torch_tpu` H3-Image `--ulysses`), `jax_server`, Pika-H3-Flex, and Agnes-Video-H3-MoE. Non-H3 models (`qwen_image_21`, `magi2`, `ltx2`, `mova`, `moss_*`) still require local weights.

  **`gs://` 权重流式加载覆盖。** 待在 v7x-8(尤其 `torch_tpu` H3-Image `--ulysses` 的宿主机内存)、`jax_server`、Pika-H3-Flex 和 Agnes-Video-H3-MoE 上真机验证 `fb1bff7`。非 H3 模型(`qwen_image_21`、`magi2`、`ltx2`、`mova`、`moss_*`)目前仍需本地权重。

## torch_tpu, MiniMax-H3 / Pika-H3-Flex

- **Cache the reference image preprocessing for a repeated reference (~0.3 s a request; `torch_tpu` only).** Already done in the JAX server (`89c1d16`, 15.0 -> 14.4 s) and `jax_image_pipeline.py`; still open in `torchtpu_h3.py`. At the start of a reference-to-video request the chip waits while the host resizes the reference with PIL (129 ms, diffusers `before_encoder`), runs the Qwen2-VL image processor (82 ms), hashes the pixel values for the text-conditioning cache key (93 ms; SHA-1 is already the fastest of hashlib here) and copies the pixels over (56 ms). Keyed by the original image bytes, the processed inputs could be reused when the same reference comes again (measured 2026-11-24: Pika ref2va 480x832x121 8.0 s -> ~7.7 s, 768p lossy ~0.6%). Needs patching two upstream diffusers steps; a new reference gets nothing.

  **重复参考图时缓存其预处理(每请求约 0.3 秒;仅剩 `torch_tpu`)。** JAX 服务端(`89c1d16`,15.0 → 14.4 秒)和 `jax_image_pipeline.py` 已做;`torchtpu_h3.py` 仍未做。参考图生视频请求开头 chip 空等主机:PIL 缩放参考图 129 ms(diffusers `before_encoder`)、Qwen2-VL 图像处理器 82 ms、为文本条件缓存的键对像素做哈希 93 ms(SHA-1 已是本机 hashlib 里最快的)、像素拷上 chip 56 ms。以原图字节为键缓存处理结果,同一参考图再来时可复用(2026-11-24 测:Pika ref2va 480x832x121 8.0 → 约 7.7 秒,768p 有损约 0.6%)。需要给上游 diffusers 两个步骤打补丁;新参考图没有收益。

- **Skip the reference-cache key's device-to-host copy (~21 ms a reference-to-video request).** The encoded-reference cache in `torchtpu_h3.py` hashes the reference pixels, which are already on the chip by then, so every request copies a 2048x2048 frame back. Hashing on the host would need the pixels before upstream moves them to the chip.

  **省掉参考图缓存键的拷回(每个参考图生视频请求约 21 ms)。** `torchtpu_h3.py` 的参考编码缓存对参考像素做哈希,而此时像素已在 chip 上,每个请求都把 2048x2048 的一帧拷回主机。要在主机上算,得在上游把像素搬上 chip 之前拿到它们。

- **The last small compiles for a new reference-to-video prompt (15 tiny eager programs; `torch_tpu` only).** The JAX server already keeps bucketed text length and pads on the host (`603fbda`); `torch_tpu` is unchanged. A new prompt length still compiles 15 one-op programs (`arange`, `index_put_`, `zeros`, ...), probably in the Qwen3-VL text path with an image (not traced; text-to-video: 1). The request time already equals the steady state within noise.

  **新提示词参考图生视频剩下的小编译(15 个单算子程序;仅剩 `torch_tpu`)。** JAX 服务端已改为保持文本桶长并在主机补齐(`603fbda`);`torch_tpu` 未改。新长度提示词仍会编译 15 个单算子小程序(`arange`、`index_put_`、`zeros` 等),推测在带图的 Qwen3-VL 文本路径里(未追踪;文生视频只剩 1 个)。请求时间已与稳态相差在噪声以内。

- **Ulysses sequence parallel for H3-Video (low priority).** Done for H3-Image as opt-in `--ulysses` in both JAX and `torch_tpu` (`07f3044`, including INT8 and partial replication `DT_JAX_REPL_BLOCKS` on v6e-8). H3-Video has not wired `--ulysses` because `DT_TT_FSDP=1` (TP-QKV + block FSDP) already removes the per-block all-reduces (v7x-8: 65.5 s BF16 / 59.4 s FP8) and fits v6e-8 too.

  **H3-Video 的 Ulysses 序列并行(低优先级)。** H3-Image 已在 JAX 和 `torch_tpu` 中支持可选 `--ulysses`(`07f3044`,v6e-8 上也支持 INT8 与部分复制 `DT_JAX_REPL_BLOCKS`)。H3-Video 未接 `--ulysses`,因为 `DT_TT_FSDP=1`(TP-QKV + block FSDP)已去掉每块 all-reduce(v7x-8:BF16 65.5 秒 / FP8 59.4 秒),且同时兼容 v6e-8。

## JAX, Agnes-Video-H3-MoE

- **Hide the MoE input all-gather on v6e-8 (768p: ~121 ms a step).** Tensor parallel over the experts' width needs every token on every chip, and unlike the dense FFN (XLA collective matmul) the all-gather in front of the MoE layer is exposed. Rotating the input blocks around the same ring as the reduce-scatter was slower (two permutes in one direction did not overlap). On v7x-8 DP-8 (`DT_MOE_DP=auto`) avoids it.

  **在 v6e-8 上藏住 MoE 前面的 all-gather(768p 每步约 121 ms)。** 按专家宽度做张量并行要求每个 chip 看到所有 token;稠密 FFN 由 XLA collective matmul 藏住通信,MoE 层前面的 all-gather 是暴露的。把输入块放进同一个环里轮转反而更慢(两路同方向 permute 没有重叠)。v7x-8 上 DP-8(`DT_MOE_DP=auto`)不需要它。

- **Expert parallel for a model with balanced routing.** `DT_MOE_EP=1` (ragged all-to-all, one expert a device) was 1.4–2x faster than tensor parallel per layer with even routing, but Agnes's routing (mean max/avg 4.2x) makes it slower end to end.

  **路由均衡的模型可用专家并行。** `DT_MOE_EP=1`(ragged all-to-all,每 device 一个专家)在路由均匀时单层比张量并行快 1.4–2 倍,但 Agnes 的路由(最忙专家平均是均值的 4.2 倍)让它端到端更慢。

- **Row gather as per-row DMA (vllm-torchtpu's fused EP MoE v3 idea).** Correct but 6x slower than XLA's gather at 15k rows on v6e (issue-bound at ~0.28 µs a row); suits decode-size batches only.

  **按行 DMA 做行 gather(vllm-torchtpu fused EP MoE v3 的思路)。** 结果正确,但 v6e 上 1.5 万行时比 XLA gather 慢 6 倍(每行发起约 0.28 µs);只适合解码那样的小批量。

- **Read the expert-sorted rows inside the grouped matmul (no separate gather).** The two row gathers around the experts cost ~1.0 ms a MoE layer at 15k rows on a v6e chip (floor ~0.4 ms). tokamax's `gmm_fuser` cannot fuse a gather (jax 0.12 fuser rules; contiguous LHS slices), so this needs our own kernel; tokamax's SparseCore `ragged_gather` is the other option, untested on v6e. At most ~0.4% of a 768p step.

  **在分组矩阵乘内部按索引读按专家排好的行(去掉单独的 gather)。** 专家前后两次行 gather 在 v6e 单 chip 1.5 万行时每层约 1.0 ms(下限约 0.4 ms)。tokamax 的 `gmm_fuser` 融不了 gather(jax 0.12 fuser 规则;LHS 是连续切片),得自己写 kernel;另一条路是 tokamax 的 SparseCore `ragged_gather`,v6e 上没测。最多占 768p 一步的约 0.4%。

- **gmm_v2 tile_m 512.** As tokamax's gmm_v2 does: 0.81 -> 0.73 ms per expert pair at 13,008 rows, bit-identical, but end to end at 768p within noise (denoise 104.7 vs 104.9 s), so not adopted. (`DT_MOE_DP_TILE_M` and `DT_MOE_EP_TILE_M` remain 256; v7x-8 is 69.3 s on `libtpu 0.0.55`.)

  **gmm_v2 tile_m 改 512。** 照 tokamax 的 gmm_v2:13,008 行时每对专家矩阵乘 0.81 → 0.73 ms,输出逐位相同;但 768p 端到端在噪声内(去噪 104.7 对 104.9 秒),未采用。(`DT_MOE_DP_TILE_M` 与 `DT_MOE_EP_TILE_M` 仍默认 256;v7x-8 在 `libtpu 0.0.55` 上为 69.3 秒。)

## JAX, VideoGym-LTX-2.3

- **Overlap the per-block weight all-gathers with compute (v6e-8: -9.2% to -18.7% in synthetic 48-block probe; real-weight E2E pending).** On `libtpu 0.0.55` (`cfg=2 x sp=4`, 16 resident blocks, 512x768x129, 4 rows, synthetic weights, 2026-12-31), default `scripts/run_ltx2.sh` flags still leave all 1,088 `all-gather`s synchronous at 442.4 ms/step (13.27 s for 30 steps, 19.04 GiB DiT HBM, `tmp` 0.85 GiB). Adding SparseCore `all_gather` + `2d_all_gather` + `all_reduce` (+ `fuse_all_reduce`, concurrent SC, LHS queuing, real cost model, aggressive scheduling, memory pressure tracking) while keeping `all_to_all` on TensorCore drops it steadily to **401.6 ms** (401.5–401.8 ms, 12.05 s for 30 steps, -9.2%) at 19.98 GiB (`tmp` 1.79 GiB, +0.94 GiB); also offloading `dense_all_to_all` gives 412.0 ms (19.82 GiB). Offloading only `all_gather` + LHS (no SC `all_reduce`/`all_to_all`) hits **359.6 ms** (10.79 s for 30 steps, -18.7%) but inflates `tmp` to 11.5 GiB (29.69 GiB total, too tight alongside Gemma-3 and VAE); manual `optimization_barrier` prefetch of 1 / 2 non-resident blocks capped `tmp` to 2.57 / 3.31 GiB but ran 418.5 ms (386.8–443.8 ms) / 444.5 ms. `scripts/run_ltx2.sh` is left unchanged pending a real-weight E2E HBM and quality check (and `v7x-8` regression check; on v7x-8 all 48 blocks are auto-resident with `cfg=4 x sp=2`, `b911e3d`).

  **把每块的权重 all-gather 与计算重叠(v6e-8:48 层合成权重实测快 9.2%–18.7%,待真权重 E2E 复核)。** 在 `libtpu 0.0.55` 下(`cfg=2 x sp=4`、常驻 16 块、512x768x129、4 行、合成权重,2026-12-31),`scripts/run_ltx2.sh` 默认 flag 仍让全部 1,088 个 `all-gather` 同步执行:442.4 ms/步(30 步 13.27 秒,DiT 总 HBM 19.04 GiB,`tmp` 0.85 GiB)。开启 SparseCore `all_gather` + `2d_all_gather` + `all_reduce`(+ `fuse_all_reduce`、并发 SC、LHS 排队、real cost model、aggressive scheduling、memory pressure tracking)并把 `all_to_all` 留在 TensorCore,可稳定降到 **401.6 ms**(401.5–401.8 ms,30 步 12.05 秒,-9.2%),总 HBM 19.98 GiB(`tmp` 1.79 GiB,仅 +0.94 GiB);连 `dense_all_to_all` 一起卸载为 412.0 ms(19.82 GiB)。只卸载 `all_gather` + LHS(不卸载 AR/A2A)可达 **359.6 ms**(30 步 10.79 秒,-18.7%),但 `tmp` 涨到 11.5 GiB(总 29.69 GiB,与 Gemma-3/VAE 同驻过紧);手动用 `optimization_barrier` 限预取 1 / 2 个非常驻块虽把 `tmp` 压到 2.57 / 3.31 GiB,但耗时 418.5 ms(386.8–443.8 ms)/ 444.5 ms。`scripts/run_ltx2.sh` 暂未改默认值,待真权重 E2E 显存与画质复核(v7x-8 已自动常驻 48 块并走 `cfg=4 x sp=2`,`b911e3d`)。

- **Weight gathers as collective-permute rings instead (tried, slower).** The permutes do run async (244 ms of overlap in two forwards), but a ring of them moves the weights at half the all-gather's speed: 613 ms (one way, 7 hops) / 580 ms (both ways, 4 hops, chunks written in place) against 481 ms.

  **改用 collective-permute 环做权重 gather(试过,更慢)。** permute 确实异步(两次前向重叠 244 ms),但环形搬权重只有 all-gather 一半的速度:613 ms(单向 7 跳)/ 580 ms(双向 4 跳、直接写入目标位置),对 481 ms。

- **More resident blocks (older `cfg=1` baseline: 24 gave 15.39 -> 15.15 s at 29.4 GiB peak; 28 gave 481 -> 449 ms forward).** Measured before `74d836a` switched v6e-8 to `cfg=2 x sp=4` with 16 resident blocks (13.9 s, each chip holding 1/4 instead of 1/8 of the gathered blocks). At `cfg=1`, the DiT alone peaked at 23.1 GiB a chip with 28 resident blocks, leaving no room on a 32 GB v6e chip for Gemma-3 and the 129-frame VAE decode (27.6 GiB peak with 20).

  **更多常驻块(旧 `cfg=1` 基线:24 块 15.39 → 15.15 秒、峰值 29.4 GiB;28 块前向 481 → 449 ms)。** 测于 `74d836a` 把 v6e-8 默认改为 `cfg=2 x sp=4`、常驻 16 块(13.9 秒,每 chip 存非常驻块的 1/4 而非 1/8)之前。`cfg=1` 下常驻 28 块时仅 DiT 每 chip 峰值 23.1 GiB,32 GB 的 v6e chip 上放不下 Gemma-3 和 129 帧 VAE 解码(常驻 20 块时峰值 27.6 GiB)。

## Done or superseded / 已完成或被替代

- **Sequence parallel within tensor parallel (H3 `torch_tpu`).** Superseded by `DT_TT_FSDP=1` (TP-QKV + block FSDP, zero all-reduce, `611d834`), on by default in `scripts/run_h3_torchtpu.sh`. / 已被默认开启的 `DT_TT_FSDP=1`(TP-QKV + block FSDP,零 all-reduce,`611d834`)替代。
- **SparseCore all-reduce offload (H3).** Enabled by default on `libtpu 0.0.55` alongside Q-slab and LHS in the H3 launchers (all-reduce, all-gather, 2D all-gather, dense all-to-all; alone without overlap it is still slower, see `docs/tpu_v6e.md`). / 已在 `libtpu 0.0.55` 下配合 Q-slab 与 LHS 于 H3 启动脚本默认开启(无计算可重叠时单开仍偏慢,见 `docs/tpu_v6e.md`)。
- **Two-slab post-attention pipeline on v6e (H3 `torch_tpu`).** Superseded by the 6-slab interleaved Q-slab pipeline (`DT_POST_ATTN_PIPE=1`, `DT_POST_ATTN_SLABS=6`, `DT_QSLAB_ATTN=1`, `tail8k`), on by default in `scripts/run_h3_torchtpu.sh` (and `--post-attn-pipe` on 4K `scripts/run_h3_image_torchtpu.sh`). / 已升级为 `scripts/run_h3_torchtpu.sh` 默认开启的 6 段交错 Q-slab 流水(4K `scripts/run_h3_image_torchtpu.sh` 也已开启 `--post-attn-pipe`)。
- **v6e-8 H3-Video `w3d` / `cond` check.** `DT_QKV_BF16_W3D=1` and new `DT_QKV_INT8_W3D=1` bring v6e-8 `t2va` (with `DT_SPLASH_SM_BKV=8192`) to 83.2 / 83.4 s BF16 and 76.8 / 76.8 s `--int8` (JAX / `torch_tpu`, `DT_AOT_PERSIST` on); `DT_SPLASH_FIXED_ONLY=cond` gave no gain and stays off (see `docs/tpu_v6e.md` §3.5). / `DT_QKV_BF16_W3D=1` 与新增 `DT_QKV_INT8_W3D=1` 将 v6e-8 `t2va` 降至 BF16 83.2 / 83.4 秒、`--int8` 76.8 / 76.8 秒(JAX / `torch_tpu`,开启 `DT_AOT_PERSIST`);`DT_SPLASH_FIXED_ONLY=cond` 无收益、保持关闭(见 `docs/tpu_v6e.md` §3.5)。

## How these were found / 怎么找到的

Host stalls show up as chip idle time between XLA ops in an xprof trace (`--profile`); `--profile-host` adds the CPU activity to the torch_tpu profiler, which records the host's Python stacks in the same trace, which names the work the chip is waiting for. Removing two per-step host syncs this way gave Pika ref2va 480p 9.2 -> 8.0 s (2026-11-24).

主机造成的停顿在 xprof 剖面(`--profile`)里表现为 XLA 算子之间的 chip 空闲;加 `--profile-host` 给 torch_tpu 剖面器加上 CPU activity,同一份剖面里会记下主机的 Python 调用栈,能看出 chip 在等什么。用这个办法去掉两处每步主机同步后,Pika ref2va 480p 9.2 -> 8.0 秒(2026-11-24)。
