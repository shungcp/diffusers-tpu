# torch_tpu MiniMax-H3: environment variables / 环境变量

`scripts/run_h3_torchtpu.sh` needs none of these; defaults are the tested
configuration. Prefer the command-line flags where one exists.

`scripts/run_h3_torchtpu.sh` 不需要设置下列任何变量,默认值就是测过的配置;有命令行参数的优先用参数。

## Tuning / 调参

| Variable | Default | Flag | Meaning |
|---|---|---|---|
| `DT_TEXT_CACHE` | 8 | `--text-cache` | Text conditionings kept for repeated prompts (0 = off) |
| `DT_REF_CACHE` | 8 | `--ref-cache` | Encoded reference latents kept for repeated references (0 = off) |
| `DT_POST_ATTN_PIPE` | on for v7x-8, else off | `--[no-]post-attn-pipe` | Two-slab all-reduce/compute overlap; helps on v7x-8, not on v6e-8 |
| `DT_VAE_ENC_NO_TILE` | 0 | `--no-vae-enc-tile` | Encode the reference frame whole instead of in tiles: faster on v7x-8 but not the released behaviour (latents differ 20-24%) |
| `DT_OURS_KV_BKV` | 4096 on v7x-8, by length elsewhere | `--kv-block` | Kv block of the runtime-length attention kernel; supports non-4096 values (e.g. `5120`) registered at `install()` |
| `DT_OURS_BQ` / `DT_OURS_BKV` | 2048 / 4096 | | Attention q / kv blocks |
| `DT_OURS_QK_FP8` | off | | Q and K in float8 inside the attention kernel (lossy) |
| `DT_SPLASH_SM_BKV` / `DT_SPLASH_SM_BKVC` / `DT_SPLASH_SM_BQ` | 0 | | Opt-in `block_kv`, `block_kv_compute`, and `block_q` overrides for the fixed-only (`head_dim=128`) Splash branch (`0` = off; `block_kv` must be divisible by `block_kv_compute`) |
| `DT_SPLASH_HYB_BKV` | 0 | | Opt-in `block_kv` override for the hybrid (`head_dim=128`) Splash branch (`0` = off); leaves `--kv-block` and sparse attention unchanged |
| `DT_SPLASH_MAX_PAD` | 2048 | | Minimum trailing KV tile size required to keep `kv_mask_last_only` when a per-branch `block_kv` override changes `block_kv` under runtime `kv_len` (e.g. `256` on 256-padded H3-Video/4K) |
| `DT_SPLASH_SM_LLO` | `base` | | Scheduler preset for the fixed-only (`head_dim=128`) Splash branch: `base` (default LP) or `no_lp` (omits `XLA_TPU_FORCE_LP_LLO_SCHEDULER`); hybrid and VAE always keep default LP |
| `DT_SPLASH_STATIC_M_FIXED_ONLY` | auto | | Use the fixed-only Splash kernel for `static_m` blocks (`auto` is on for v6e, and also for `qk_fp8` and `head_dim <= 64` including on v7x-8; set `1` on v7x-8 BF16 / BF16-QK `head_dim=128` when pairing with `DT_SPLASH_SM_LLO=no_lp`) |
| `DT_SPLASH_FIXED_ONLY` | 0 | | Set to `cond` to dispatch eligible `head_dim=128` (non-`pv_fp8`) hybrid attention to the fixed-only branch when the per-slab bound holds (VAE ops stay `False`) |
| `DT_SPLASH_COND_KVLEN` | 0 | | Set to 1 to allow `DT_SPLASH_FIXED_ONLY=cond` on runtime-`kv_len` attention calls (used by `torch_tpu` H3-Video and H3-Image) |
| `DT_SPLASH_COND_DENSE_ONLY` | 0 | | Set to 1 to keep sparse attention on the hybrid kernel (`fixed_m_only=0`) when `DT_SPLASH_FIXED_ONLY=cond` is enabled for dense steps (does not override `force`) |
| `DT_TT_FP8_JAX_OP` | 1 | | Route FP8 W8A8 linear layers on TPU through the direct `jax_op` path (H3, H3-Image, Qwen-Image-2.1, MOSS-Image, OmniVAE); set to 0 to force `torch._scaled_mm` |
| `DT_TT_PER_BLOCK_STATIC_M` | 0 | | Set to 1 to select `static_m` per block instead of per AOT group (auto-set to `1` under H3-Image `--ulysses`; raises `static_m` coverage, e.g. `20/50 -> 38/50` FP8 and `30/50 -> 40/50` BF16 on v7x-8 H3-Video) |
| `DT_QKV_FP8_LAYOUT` | 0 | | Set to `w3d` for 3D-weight FP8 QKV projection (`(1, H, S, 128)`, avoids QKV transpose copies on v7x-8; requires `DT_TT_FP8_JAX_OP=1`, the default) |
| `DT_QKV_BF16_W3D` | 0 | | Set to 1 for 3D-weight BF16 QKV projection (`(1, H, S, 128)`; requires `--pretranspose` / `weight_t`, `bfloat16`, `batch=1`, no bias) |
| `DT_QKV_INT8_W3D` | 0 | | Set to 1 for 3D-weight W8A8 INT8 QKV projection (`(1, H, S, 128)`, `int32` accumulation, Q/K skip `x_scale` before RMSNorm; requires `--int8`, `weight_q_t`, `bfloat16` output, `batch=1`, no Q/K/V or Q/K-norm bias) |
| `DT_DIT_PRECOMPILE` / `DT_DIT_PRECOMPILE_START` | 1 / prefetch | | Compile a new text bucket's DiT program in the background (0 = off) |
| `DT_AOT_PERSIST` | `~/.cache/diffusers_tpu/aot_programs` | | Where compiled DiT programs are saved and reloaded (empty = off; also skips the `AOTCompiledFunction` fast path, adding ~63–74 ms denoise / 58–79 ms E2E on v6e-8 4K H3-Image) |
| `DT_SPMD_SAFE` | 1 | | Compile each block's all-reduces into the block's program |
| `DT_GCS_META_CACHE` | `<tmpdir>/diffusers_tpu_gcs` | | Local directory for staged `gs://` configs, tokenizers, index files, and `audio_vae` (keep off shared NFS) |
| `DT_GCS_META_REFRESH` | 0 | | Set to 1 to re-pull cached `gs://` metadata and staged subdirs once per local launch |
| `DT_GCS_STAGE_DIR` | `/dev/shm` (else `<tmpdir>`) | | Ephemeral directory (not a persistent cache, even on disk) for the shared `mmap` `gs://` relay slot; unlinked right after all local ranks map it (falls back to `<tmpdir>` if `/dev/shm` lacks slot + 256 MiB free) |
| `DT_GCS_STAGE_SLOT_MIB` | 2048 | | Shared `mmap` `gs://` relay slot size in MiB (one slot, ~2 GiB peak by default; grows automatically if a single tensor exceeds it) |
| `DT_GCS_STAGE_TIMEOUT` | 600 | | Timeout in seconds for the per-host `gloo` subgroup coordinating `gs://` shared streaming (all `DT_GCS_*` vars are excluded from `DT_AOT_PERSIST` keys) |
| `RUNAI_STREAMER_MEMORY_LIMIT` | 17179869184 (16 GiB) | | `runai-model-streamer` host ring-buffer cap in bytes on local rank 0 during multi-rank `gs://` streaming (overrides upstream's 40 GB default when unset and auto-floors at the largest tensor; explicit positive values must be at least the largest tensor, `0` = largest tensor, `-1` = unlimited) |

## Diagnostics / 诊断

| Variable | Meaning |
|---|---|
| `DT_STEP_CLOCK=1` | Per-step wall clock (syncs every step) |
| `DT_PHASE_STAMP=1` | Epoch timestamps at text encoder / step boundaries / decode |
| `DT_RANK_STAMPS=1` | Per-rank host timestamps around decode |
| `DT_DECODE_TIMING=1`, `DT_OFFLOAD_TIMING=1`, `DT_VAE_MOVE_TIMING=1`, `DT_PREFETCH_PROBE=1` | Timing of decode, layer offload, VAE moves, prefetch |
| `DT_EMB_NOISE=<eps>` (`DT_EMB_NOISE_SEED`) | Multiply the text conditioning by (1 + eps·N(0,1)) to measure the run-to-run noise floor |
| `DT_MATMUL_PRECISION` | Override matmul precision to study numerical drift |
| `DT_OURS_TRIPWIRE=1` | Raise if the main sequence reaches the attention dispatcher unexpectedly |
| `DT_FIXED_TSLOTS=pad`, `DT_VL_HOST_META=<list>`, `DT_BHSD_ROPE=<mode>`, `DT_SEGMOD_PART=msa\|mlp` | Alternative modes kept for comparisons |

## H3-Image (`scripts/run_h3_image_torchtpu.sh`)

| Variable | Meaning |
|---|---|
| `DT_SEGMOD_WHERE` / `DT_SEGMOD_F32` | Masked segment-wise modulation in float32; set to 1 by the entry point |
| `DT_TEXT_CHECK=1`, `DT_ENC_CHECK=1` | Compare the compiled text tower / reference encoder against eager |
| `DT_TEXT_TIMING=1`, `DT_RANK_TIMES=1` | Per-stage text-encoding times (syncs), per-rank request times |
| `DT_PROFILE_ALL_RANKS=1` | With `--profile`, trace every rank instead of rank 0 |
