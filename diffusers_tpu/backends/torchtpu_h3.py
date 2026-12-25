"""MiniMax-H3 on TPU via torch_tpu, with the blocks streamed from the host.

The ~62 GiB of weights do not fit one 31 GiB chip, so each block is kept in
pinned host memory already in the device's tiled layout (see
`layerwise_offload`), making every upload a raw DMA (~26 GB/s vs ~7 GB/s for
`.to()`). Fifty 1.2 GiB blocks per step is ~2.3 s of transfer, small against
a single-chip denoise step; `prefetch_size` overlaps the next block's upload.

By default the stock diffusers model runs eagerly, so every operator is its
own program; see `--aot-dit` for block-level AOT compilation.

    TORCH_TPU_TOPOLOGY=1,1,1 \\
    python -m diffusers_tpu.backends.torchtpu_h3 --workflow t2va \\
        --num-frames 362 --height 480 --width 832 --steps 8
"""

import argparse
import os
import socket
import time

# Defaults that used to come only from `scripts/run_h3_torchtpu.sh` (as in
# `torchtpu_h3_image`): compile each block's all-reduces into the block's
# program, and the 2048/4096 attention blocks. Set before `ours_splash_tt`
# is imported, which reads the block sizes at import.
os.environ.setdefault("DT_SPMD_SAFE", "1")
os.environ.setdefault("DT_OURS_BQ", "2048")
os.environ.setdefault("DT_OURS_BKV", "4096")


def _auto_env():
  """Fills in what torch_tpu's PjRt client insists on, for one or more chips."""
  # Auto-detect topology for v7x-8 ("2,2,1,2" across 4 dual-core chips),
  # v6e-8 ("2,4,1" across 8 single-core chips), or 1-chip ("1,1,1,1" / "1,1,1").
  _world = int(os.environ.get("WORLD_SIZE", 1))
  if _world <= 1:
    # GKE TPU webhook injects 4-chip host bounds into the pod environment;
    # clear them and restrict to chip 0 for single-rank execution.
    os.environ.pop("TPU_CHIPS_PER_HOST_BOUNDS", None)
    os.environ.pop("TPU_HOST_BOUNDS", None)
    os.environ.setdefault("TPU_VISIBLE_DEVICES", "0")
  _topo = os.environ.get("TORCH_TPU_TOPOLOGY")
  try:
    from torch_tpu._internal.utils.hardware import get_tpu_topology
    _hw_topo = get_tpu_topology(_world)
  except Exception:
    import glob as _glob
    _vfio = _glob.glob("/dev/vfio/[0-9]*")
    if _world == 16 and len(_vfio) == 4:
      _hw_topo = "2,2,2,2"
    elif _world == 8 and len(_vfio) == 4:
      _hw_topo = "2,2,1,2"
    elif _world == 8:
      _hw_topo = "2,4,1"
    else:
      _hw_topo = "1,1,1"
  if not _topo or (_topo == "2,4,1" and len(_hw_topo.split(",")) == 4):
    _topo = _hw_topo
  os.environ["TORCH_TPU_TOPOLOGY"] = _topo
  if "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ:
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = f"localhost:{port}"
  os.environ.setdefault("TORCH_TPU_XPROF_SESSION_ID", str(time.time_ns()))
  # Premapped host buffer. The default (0) halves host-to-device bandwidth,
  # and offload streams all weights every step, so anything outside the
  # premapped region falls off the fast path. At 480p/121 on one chip:
  #
  #    16 GiB   DiT 5.43 GB/s  text 7.58   wall 182s
  #    64 GiB   DiT 26.11      text 6.15   wall 146s
  #   160 GiB   DiT 26.06      text 26.07  wall 109s
  #
  # Output is bitwise identical. Budget is half of host RAM split across
  # local ranks (the setting is per process), capped at 192 GiB where a
  # rank stops gaining.
  _ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
  _local = max(1, int(os.environ.get("LOCAL_WORLD_SIZE",
                                     os.environ.get("WORLD_SIZE", 1))))
  # Clamp to [1, 192] GiB with no larger floor (a floor could overcommit a
  # small host), and round to a whole GiB: the runtime requires page alignment.
  _premap = min(192, max(1, (_ram // 2 // _local) >> 30)) << 30
  os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(_premap))
  # Disable PyTorch's AOTAutograd disk cache: grouped-block graphs are large
  # and `AotBlocks` already caches by shape within a process. torch_tpu keeps
  # its own entries under `aotautograd/torchtpu_*`, which still hit across
  # processes (c634 trace: 4 of 4); re-enabling this changes nothing (c672).
  os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
  os.environ.setdefault(
      "LIBTPU_INIT_ARGS",
      "--xla_tpu_dvfs_p_state=7 "
      "--slicebuilder_use_insecure_grpc=true "
      "--xla_tpu_enable_latency_hiding_scheduler=true "
      "--xla_tpu_spmd_rng_bit_generator_unsafe=true "
      "--xla_tpu_enable_dot_strength_reduction=true",
  )


def parse_args():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3",
                 help="Cached Hugging Face repo ID, local snapshot dir, or gs:// URI")
  p.add_argument("--workflow", choices=("t2va", "ref2va"), default="t2va")
  p.add_argument("--reference", default=None, help="ref2va's condition image")
  p.add_argument("--prompt", default="a red fox trotting through snow")
  p.add_argument("--warmup", type=int, default=0,
                 help="Run this many untimed requests before the timed ones "
                      "(--warmup-prompt, else --prompt), so the first timed "
                      "request pays no one-time costs: loading saved programs, "
                      "the first park of the text encoder, the first VAE "
                      "upload. A resident server would do this at start.")
  p.add_argument("--warmup-prompt", default="",
                 help="Prompt for --warmup (a different one keeps the request "
                      "caches from serving the timed runs).")
  p.add_argument("--prompts", default="",
                 help="'||'-separated prompts, one per run (cycled); "
                      "overrides --prompt. Serves several prompts in one "
                      "process, e.g. to measure a new prompt length warm.")
  p.add_argument("--num-frames", type=int, default=362)
  p.add_argument("--max-duration", type=int, default=16)
  p.add_argument("--height", type=int, default=480)
  p.add_argument("--width", type=int, default=832)
  p.add_argument("--steps", type=int, default=8)
  p.add_argument("--pika-adapter", default=None,
                 help="Pika-H3-Flex adapter dir (fl2va/ or ref2va/): merge the "
                      "LoRA and sample its six-step re-noising ladder")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--out", default="out")
  p.add_argument("--tag", default="tt_h3")
  p.add_argument("--prefetch", type=int, default=1,
                 help="Blocks kept in flight ahead of the one running.")
  p.add_argument("--no-offload", action="store_true",
                 help="Keep every block resident (no host streaming). Needs "
                      "enough HBM for all blocks.")
  p.add_argument("--vae-clip", type=int, default=0,
                 help="Decode this many latent frames at a time, each "
                      "handed to the host; one chip cannot hold a whole "
                      "clip's decode. 0 is off.")
  p.add_argument("--vae-clip-overlap", type=int, default=0,
                 help="Latent frames of temporal lead-in decoded before "
                      "each chunk and then discarded. Measured not to "
                      "help (see _chunked_decode). Default 0.")
  p.add_argument("--host-decode", action="store_true",
                 help="Keep the VAE's per-chunk decode results on the "
                      "host instead of the chip. Same arithmetic as "
                      "_decode, bounded peak.")
  p.add_argument("--decode-to-host", action="store_true",
                 help="Move the VAE's output to the host as it leaves the "
                      "decoder; the frame buffer downstream of it does not "
                      "fit one chip.")
  p.add_argument("--vae-tiling", action="store_true",
                 help="Tile the VAE decode; one chip cannot hold "
                      "a 362-frame float32 frame buffer.")
  p.add_argument("--compile-dit", action="store_true",
                 help="Run the DiT through torch.compile rather "
                      "than eager.")
  p.add_argument("--aot-release-between-runs", action="store_true",
                 help="Drop the compiled artifact between requests, to "
                      "avoid RuntimeProgramAllocationFailure on later "
                      "requests at 768p/345. Recompiling a block costs ~7 s.")
  p.add_argument("--ours-attn", action="store_true",
                 help="Route attention at this repo's own Pallas kernel "
                      "(kernels/splash.py) through torch_tpu's "
                      "`torch.tpu.pallas.jax_op`. Unlike torch_tpu's "
                      "own splash it does not require the block to "
                      "divide the sequence, which H3's 14,856 and "
                      "103,976 do not. Generic SDPA attention is ~47%% of "
                      "the denoise at 768p.")
  p.add_argument("--rank0-text", action="store_true",
                 help="Run Qwen3-VL on rank 0 only and broadcast the "
                      "embedding, instead of every rank streaming 58.1 GiB "
                      "of conditioner weights to compute the same result.")
  p.add_argument("--free-text-after", action="store_true",
                 help="Move Qwen3-VL back to the host as soon as the "
                      "prompt is encoded. Otherwise its non-layer modules "
                      "(vision tower) stay on the chip for the whole "
                      "request, which can make ref2va OOM when loading "
                      "the decode program.")
  p.add_argument("--dump-latents", default=None,
                 help="Save the latents handed to the VAE decode "
                      "to this path (rank 0 only), then decode as "
                      "usual. Lets decode experiments skip the "
                      "weight load and the denoise steps.")
  p.add_argument("--sparse-window", type=int, default=0,
                 help="Lossy. After --sparse-dense-steps DiT calls, each "
                      "video row attends only to video rows within this many "
                      "latent frames (text/audio rows stay dense). Ported "
                      "from torchax (sparse_attn_tt.py). 0 = dense.")
  p.add_argument("--sparse-topk", type=float, default=0.0,
                 help="Lossy. After --sparse-dense-steps DiT calls, dynamically "
                      "select this fraction of KV blocks per Q-block via online "
                      "block-mean Q/K scoring (model-agnostic, e.g. 0.35; 0 = off).")
  p.add_argument("--sparse-dense-steps", type=int, default=6)
  p.add_argument("--cache-threshold", type=float, default=0.0,
                 help="Lossy. Skip a denoise step and reuse the previous "
                      "DiT output when the timestep embedding has drifted "
                      "less than this (accumulated) since the last computed "
                      "step. Ported from torchax's --cache-threshold "
                      "(torchax_pipeline.py); there 0.10 skips 12 of 19 "
                      "calls at 768p/345. 0 disables.")
  p.add_argument("--dit-park-for-decode", action="store_true",
                 help="With --no-offload: move the DiT blocks to the host "
                      "for the VAE decode and back afterwards. A resident "
                      "DiT speeds up the t2va denoise (169 -> 34 s) but "
                      "leaves too little HBM for the decode program.")
  p.add_argument("--vae-on-demand", action="store_true",
                 help="Keep the VAE on the host and move it to the "
                      "chip only for the decode. Otherwise it holds "
                      "9.70 GiB of HBM idle through the denoise, which "
                      "can make later ref2va requests OOM loading the "
                      "decode program.")
  p.add_argument("--vae-tile-overlap-px", type=int, default=0,
                 help="Override VAE decoder spatial tile overlap in pixels "
                      "(0 = diffusers default 64; 32 matches jax_pipeline).")
  p.add_argument("--hbm-trace", action="store_true",
                 help="Print what each module holds on the chip at "
                      "every stage boundary, plus the compilation "
                      "cache's own HBM.")
  p.add_argument("--aot-group", type=int, default=1,
                 help="Compile N consecutive blocks into one graph. "
                      "With one block per program, ~16%% of the denoise "
                      "is launch overhead (~25 ms per launch, 50 blocks "
                      "x steps) and each block's all-reduce is exposed.")
  p.add_argument("--text-cache", type=int, default=None,
                 help="Keep the text conditioning of the last N prompts "
                      "(default 8, 0 = off; same as DT_TEXT_CACHE).")
  p.add_argument("--ref-cache", type=int, default=None,
                 help="Keep the encoded latents of the last N reference "
                      "images (default 8, 0 = off; same as DT_REF_CACHE).")
  p.add_argument("--post-attn-pipe", action=argparse.BooleanOptionalAction,
                 default=None,
                 help="Split to_out -> all_reduce -> norm2 -> FFN -> "
                      "all_reduce into two slabs whose all-reduces overlap "
                      "the other slab's compute. Default: on for v7x-8 "
                      "(768p t2va 92.7 -> 85.6 s), off elsewhere (no gain "
                      "on v6e-8).")
  p.add_argument("--vae-enc-tile", action=argparse.BooleanOptionalAction,
                 default=True,
                 help="Encode the reference in overlapping tiles (default). "
                      "MiniMax-H3 was released with tiled encoding; "
                      "--no-vae-enc-tile encodes the frame whole, which is "
                      "faster on v7x-8 (ref2va 480p, new reference, 9.7 -> "
                      "6.6 s) but changes the latents (relative L2 20-24%%, GroupNorm statistics over a tile vs the whole frame) "
                      "and runs out of HBM on v6e.")
  p.add_argument("--kv-block", type=int, default=None,
                 help="Force the kv block of the runtime-length attention "
                      "kernel (default: 4096 when seq %% 4096 is 1..2560, "
                      "else 2048; same as DT_OURS_KV_BKV).")
  p.add_argument("--text-bucket", type=int, default=256,
                 help="Pad the text rows (DiT and text tower) to a multiple "
                      "of N so prompts of similar length share compiled "
                      "programs; the true length is masked at run time. "
                      "README config, new prompt: t2va lossy 89.4 -> 42.4 s, "
                      "lossless 152.6 -> 128.3 s. Not bit-identical to 0 "
                      "(off). Overrides --seg-mod.")
  p.add_argument("--seg-mod", action="store_true",
                 help="Modulate by run instead of per row. The "
                      "stock block does six "
                      "index_select(0, adaln_indices) a layer, each "
                      "materialising a full-sequence copy; the "
                      "the last run (video rows, ~98%% of the sequence) "
                      "broadcasts its row and only the short head is "
                      "rewritten. Bit-exact on CPU "
                      "(scripts/probes_aot/segmod_equiv.py).")
  p.add_argument("--shard-text", action="store_true",
                 help="Tensor-parallel Qwen3-VL's decoder layers. "
                      "Each rank otherwise streams 58.1 GiB of "
                      "conditioner weights at ~2 GB/s; sharded, it is "
                      "7.3 GiB a rank at 8 ranks.")
  p.add_argument("--aot-vae", action="store_true",
                 help="AOT-compile one decoder transformer layer and "
                      "reuse it for all 36, the way --aot-dit does "
                      "for the DiT. Compiling the whole stack is too "
                      "slow; one layer takes 4.5 s. "
                      "Decode 18.5 -> 14.4 s sharded, but max diff "
                      "7.60e-02 -- compilation reorders reductions, "
                      "so this is NOT bit-identical. Off by default.")
  p.add_argument("--shard-decode", action="store_true",
                 help="Decode the clip's chunks across the ranks "
                      "instead of all of them on one. The chunks are "
                      "independent (each carries its own overlap; the "
                      "blend happens on the host), so no tensor "
                      "sharding or device collective is needed. "
                      "Measured 90.8 -> 23.0 s, bit-identical. "
                      "Replaces --host-decode.")
  p.add_argument("--clear-before-decode", action="store_true",
                 help="Drop TpuBackend's cached executables before "
                      "the VAE decode, freeing HBM for loading the "
                      "decode program. Costs one block recompile, ~7 s.")
  p.add_argument("--phases", action="store_true",
                 help="Wall-clock the conditioner, the VAE decode "
                      "and the DiT forward, and print what is left "
                      "over (host-side time the device profile cannot see).")
  p.add_argument("--text-layers", type=int, default=0,
                 help="Run only the first N of Qwen3-VL's 64 decoder "
                      "layers. MiniMax-H3 reads hidden_states[50] and "
                      "never looks further, so later layers are wasted "
                      "work. 0 keeps all 64. Use 51, not 50: with "
                      "exactly 50, hidden_states[50] is the tuple's last "
                      "entry, which transformers returns post-norm "
                      "(DINO 0.9853 -> 0.9456).")
  p.add_argument("--cpu-text", action="store_true",
                 help="Run Qwen3-VL on the host and move only the "
                      "embedding to the chip. Streaming its 58.1 GiB "
                      "at ~2 GB/s costs ~40 s with the chip idle, while "
                      "the host handles the few prompt tokens in "
                      "seconds. Implies --rank0-text.")
  p.add_argument("--ours-no-fixed-m", action="store_true",
                 help="Turn OFF the hybrid fixed-m softmax and the "
                      "k-centering that goes with it. On by default, "
                      "matching torchax; turning it off makes the "
                      "kernel substantially slower.")
  p.add_argument("--splash-attn", action="store_true",
                 help="Route attention at torch_tpu's `splash_sdpa` "
                      "instead of the generic SDPA lowering (~47%% of "
                      "the denoise at 768p).")
  p.add_argument("--profile", default="",
                 help="Take an xprof trace of the last run into this "
                      "directory.")
  p.add_argument("--profile-host", action="store_true",
                 help="With --profile, also record the host (Python stacks, "
                      "torch ops) to see what the chip waits for.")
  p.add_argument("--resident-blocks", type=int, default=0,
                 help="Keep this many of the fifty blocks on the chip "
                      "for the whole request instead of streaming "
                      "them. Full residency (`--no-offload`) fits at "
                      "480p/121 and does not at 768p/345, where it is "
                      "about 0.8 GiB short -- this dials the trade.")
  p.add_argument("--shard-adaln", action="store_true",
                 help="Also tensor-parallel `adaln_proj.linear`. It is "
                      "260 M parameters a block, 13.0 B over fifty; "
                      "without it eight-way TP leaves 16.3 B a rank "
                      "rather than 4.1 B. The output is gathered back, "
                      "so the arithmetic is unchanged.")
  p.add_argument("--aot-dit", action="store_true",
                 help="AOT-compile one transformer block and run all "
                      "fifty through that artifact, instead of "
                      "operator by operator. Works with the layer-wise "
                      "host streaming: the block is an argument, so "
                      "its weights are graph inputs.")
  p.add_argument("--aot-dynamic", action="store_true",
                 help="AOT-compile with dynamic shapes. Off by default: "
                      "the request's shapes are fixed.")
  p.add_argument("--frame-bucket", type=int, default=0,
                 help="Round every request up to a multiple of "
                      "this many frames. Bounds the number of "
                      "compiled programs without asking the "
                      "caller to change anything.")
  p.add_argument("--frame-sweep", default="",
                 help="Comma-separated frame counts to run in "
                      "one process, reporting host RSS and the "
                      "compile-cache counters around each.")
  p.add_argument("--evict-between", action="store_true",
                 help="Call torch.tpu._clear_cache() (which binds to "
                      "CompilationCache::EvictAll) plus gc and "
                      "malloc_trim after every shape, to measure how "
                      "much host memory eviction actually returns.")
  p.add_argument("--no-auto-env", action="store_true")
  p.add_argument("--fp8", action="store_true",
                 help="Quantize the 6 big DiT block linears to W8A8 float8_e4m3fn "
                      "(matches JAX --fp8; native fp8 MXU on v7x; leaves adaln_proj in bf16)")
  p.add_argument("--int8", action="store_true",
                 help="Quantize the 6 big DiT block linears to W8A8 int8 "
                      "(matches JAX --int8; native int8 MXU on v6e/v5e; leaves adaln_proj in bf16)")
  p.add_argument("--fp8-mode", default="w8a8", choices=("w8a8", "w8a16"),
                 help="FP8 linear mode when --fp8 is set (default: w8a8)")
  p.add_argument("--pretranspose", action=argparse.BooleanOptionalAction,
                 default=None,
                 help="Store BF16 DiT block weights pre-transposed (in, out) for zero-transpose "
                      "TPU matmul (DT_H3_PRETRANSPOSE; default: on for v7x)")
  p.add_argument("--qk-fp8", action="store_true",
                 help="Cast Q and K to float8_e4m3fn inside Pallas splash attention (DT_OURS_QK_FP8=1)")
  p.add_argument("--pv-fp8", action="store_true",
                 help="Use E5M2 P x E4M3 V FP8 PV matmul inside Pallas splash attention (DT_OURS_PV_FP8=1)")
  p.add_argument("--runs", type=int, default=1)
  return p.parse_args()


# Text-tower bucket size, set from `--text-bucket` in main().
_TEXT_BUCKET = {"n": 0}


def main():
  args = parse_args()
  _TEXT_BUCKET["n"] = args.text_bucket
  # Command-line forms of the remaining tuning knobs; the environment
  # variables they set are what the modules read.
  for flag, env in ((args.text_cache, "DT_TEXT_CACHE"), (args.ref_cache, "DT_REF_CACHE"),
                    (args.kv_block, "DT_OURS_KV_BKV")):
    if flag is not None:
      os.environ[env] = str(flag)
  if args.qk_fp8:
    os.environ["DT_OURS_QK_FP8"] = "1"
  if args.pv_fp8:
    os.environ["DT_OURS_PV_FP8"] = "1"
  if not args.no_auto_env:
    _auto_env()
  # Defaults that depend on the chip; set after `_auto_env` names the topology.
  v7x = len(os.environ.get("TORCH_TPU_TOPOLOGY", "").split(",")) == 4
  if args.post_attn_pipe is None:
    env = os.environ.get("DT_POST_ATTN_PIPE")
    args.post_attn_pipe = v7x if env is None else env == "1"
  if args.pretranspose is None:
    env = os.environ.get("DT_H3_PRETRANSPOSE")
    args.pretranspose = v7x if env is None else env == "1"
  # The flags win over anything inherited from the environment (also hashed by DT_AOT_PERSIST).
  os.environ["DT_POST_ATTN_PIPE"] = "1" if args.post_attn_pipe else "0"
  os.environ["DT_H3_PRETRANSPOSE"] = "1" if args.pretranspose else "0"
  if args.fp8 and args.int8:
    raise ValueError("--fp8 and --int8 are mutually exclusive")
  os.environ["DT_H3_FP8"] = "1" if args.fp8 else "0"
  os.environ["DT_H3_INT8"] = "1" if args.int8 else "0"
  os.environ["DT_H3_FP8_MODE"] = args.fp8_mode
  os.environ["DT_VAE_ENC_NO_TILE"] = "0" if args.vae_enc_tile else "1"
  print(args, flush=True)
  # `kill -USR1 <pid>` dumps every thread's Python stack for this rank, for
  # diagnosing stalls (py-spy cannot attach to Python 3.14 processes).
  import faulthandler
  import signal
  # One file per rank; ranks writing to a shared stderr interleave unreadably.
  _stk_dir = os.path.join(args.out, "stacks")
  os.makedirs(_stk_dir, exist_ok=True)
  _stk = open(os.path.join(
      _stk_dir, f"{args.tag}_rank{os.environ.get('RANK', 0)}.txt"), "a")
  faulthandler.register(signal.SIGUSR1, file=_stk, all_threads=True)

  from diffusers_tpu.hub import is_gcs, require_runai_gcs
  if is_gcs(args.model_id) or is_gcs(args.pika_adapter):
    # Fail fast on missing [gcs] deps and resolve GOOGLE_CLOUD_PROJECT before
    # torch_tpu / libtpu initializes.
    require_runai_gcs()

  import torch
  import torch_tpu  # noqa: F401  registers the 'tpu' device

  # torch_tpu defaults to `float32_matmul_precision = 'medium'`.
  # `DT_MATMUL_PRECISION` overrides it, to study per-step numerical drift
  # against torchax. Unchanged by default.
  _prec = os.environ.get("DT_MATMUL_PRECISION")
  if _prec:
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(_prec)
    print(f"  [precision] float32_matmul_precision {before} -> "
          f"{torch.get_float32_matmul_precision()}", flush=True)

  from diffusers_tpu.backends.layerwise_offload import LayerwiseOffloadManager
  from diffusers_tpu.backends.tp_h3 import init_parallel_2d, shard_transformer

  dev = torch.device("tpu")
  # gs:// shared streaming coordinates local ranks over a gloo subgroup, so
  # initialize dist before _load_pipeline (local path keeps its original order).
  p2d = init_parallel_2d() if is_gcs(args.model_id) else None
  begin = time.perf_counter()
  pipe = _load_pipeline(args)
  print(f"host load {time.perf_counter() - begin:.1f}s", flush=True)
  if os.environ.get("DT_FIXED_TSLOTS", "1") in ("1", "pad"):
    from diffusers_tpu.backends import fixed_tslots
    fixed_tslots.install()
  from diffusers_tpu.backends import vl_host_meta
  if vl_host_meta.install():
    print("  [vl-host-meta] Qwen3-VL index metadata computed on host", flush=True)

  if p2d is None:
    p2d = init_parallel_2d()
  rank = p2d["rank"]
  world = p2d["world"]
  tp_rank = p2d["tp_rank"]
  tp_size = p2d["tp_size"]
  dp_rank = p2d["dp_rank"]
  dp_size = p2d["dp_size"]
  all_reduce = p2d["tp_all_reduce"]
  all_gather = p2d["tp_all_gather"]
  transformer = getattr(pipe, pipe._dit_name)
  if args.pika_adapter:
    # Merged before any slicing: the adapter's matrices are full-width.
    # For gs:// checkpoints, _load_pipeline merges each tensor in-stream
    # right before TP slicing so only 1/tp_size stays in host RAM.
    from diffusers_tpu.models.minimax_h3.pika import merge_pika_lora, pika_scheduler
    pika = getattr(pipe, "_pika_manifest", None)
    if pika is None:
      pika = merge_pika_lora(transformer, args.pika_adapter, shared=True)
    pipe.update_components(
        scheduler=pika_scheduler(pipe.scheduler, pika, "video_shift", args.seed),
        audio_scheduler=pika_scheduler(pipe.audio_scheduler, pika, "audio_shift",
                                       args.seed))
  if world > 1:
    # `--shard-adaln`: also shard the AdaLN projection (~43% of a block).
    # The gather restores the tensor exactly. Off by default.
    sliced = shard_transformer(
        transformer, tp_rank, tp_size, all_reduce,
        all_gather=all_gather if args.shard_adaln else None)
    mesh_desc = f"dp={dp_rank}/{dp_size}, tp={tp_rank}/{tp_size}" if dp_size > 1 else f"rank {rank} of {world}"
    print(f"tensor parallel: {mesh_desc} (global {rank}/{world}), {sliced} blocks sliced",
          flush=True)
    # Each torchrun process owns one chip, its device 0. torch_tpu 0.2.0
    # accepted `tpu:<rank>` and tagged it as device 0 anyway; 0.3.0 rejects an
    # index past the process's addressable devices.
    dev = torch.device("tpu", 0)
  blocks = transformer.transformer_blocks
  total = sum(p.numel() for p in transformer.parameters())
  resident = sum(
      p.numel() for b in blocks for p in b.parameters()
  )
  print(f"transformer {total / 1e9:.1f}B, of which the fifty blocks are "
        f"{resident / 1e9:.1f}B ({resident * 2 / 2**30:.0f} GiB bf16)",
        flush=True)

  if args.seg_mod and args.text_bucket > 0:
    # The text bucket's block forward broadcasts the video run itself (what
    # segmod is for) without baking text-dependent row runs into the program.
    print("segmod: skipped, --text-bucket does the same per-run modulation", flush=True)
  elif args.seg_mod:
    # Must run before AOT: it replaces the block class's forward, which
    # `aot_dit._flat_forward` calls via `type(module).forward`.
    from diffusers_tpu.backends import segmented_mod_tt

    segmented_mod_tt.install(transformer)

  _aot = None
  if args.ours_attn:
    from diffusers_tpu.backends import ours_splash_tt

    ours_splash_tt.install(fixed_m=not args.ours_no_fixed_m)
    ours_splash_tt.prepare_dit_blocks(
        transformer,
        aot_group=args.aot_group if args.aot_dit else 1,
        fixed_m=not args.ours_no_fixed_m,
    )

  if args.splash_attn:
    from diffusers_tpu.backends import splash_attn_tt

    splash_attn_tt.install()

  if args.aot_dit:
    if args.compile_dit:
      raise SystemExit("--aot-dit and --compile-dit are mutually exclusive")
    # Works with offload: the block is an argument of the compiled
    # artifact, so its weights are graph inputs and can be streamed from
    # pinned host memory (bit-exact).
    from diffusers_tpu.backends.aot_dit import AotBlocks

    _aot = AotBlocks(blocks, dynamic=args.aot_dynamic,
                     group=args.aot_group).install()
    print(f"DiT: {len(blocks)} blocks via aot_compile, "
          f"compiled once and reused (dynamic={args.aot_dynamic})", flush=True)
    from diffusers_tpu.backends import text_bucket_tt
    text_bucket_tt.install(transformer, args.text_bucket, aot_group=args.aot_group)
    _enc = getattr(getattr(pipe, "text_encoder", None), "model", None)
    if _enc is not None:
      from diffusers_tpu.backends import dit_precompile
      dit_precompile.install(_aot, _enc, transformer)

  if args.compile_dit:
    # Note: torch_tpu's `mark_embedded_constants` pass turns a compiled
    # graph's `get_attr` weights into MLIR constants (a weight copy per
    # graph), unlike eager mode where weights stay device buffers.
    # `backend="tpu"` is required: the default (inductor) builds an
    # executable that fails at run time, and under multi-rank TP that
    # looks like a collective deadlock.
    transformer.forward = torch.compile(transformer.forward,
                                        backend="tpu", dynamic=False)
    print("DiT via torch.compile(backend='tpu', dynamic=False)", flush=True)

  from diffusers_tpu.backends.tp_h3 import convert_transformer_linears
  _ar_for_lin = all_reduce if tp_size > 1 else None
  _ag_for_lin = all_gather if (tp_size > 1 and args.shard_adaln) else None
  _sync_ag_for_lin = all_gather if tp_size > 1 else None

  manager = None
  if not args.no_offload:
    if args.fp8 or args.int8 or args.pretranspose:
      convert_transformer_linears(
          transformer,
          fp8=args.fp8,
          int8=args.int8,
          pretranspose=args.pretranspose,
          all_reduce=_ar_for_lin,
          all_gather=_ag_for_lin,
          sync_all_gather=_sync_ag_for_lin,
          device=None,
          fp8_mode=args.fp8_mode,
      )
    # Only the blocks are host-resident; the rest of the transformer
    # (projections, time embedder, refiner, `norm_out`) is small and stays
    # on the chip.
    manager = LayerwiseOffloadManager(
        transformer,
        layers_attr_str="transformer_blocks",
        num_layers=len(blocks),
        enabled=True,
        prefetch_size=args.prefetch,
    )
    manager.pinned = max(0, min(args.resident_blocks, len(blocks)))
    manager.offload_all_layers(stage_from_host=True)
    if args.aot_group > 1 and _aot is not None:
      # Non-leading blocks in a group never run `_call_impl`, so hooks do
      # not fire; AotBlocks stages weights at group boundaries instead.
      _aot.set_manager(manager)
      print(f"  [aot] {args.aot_group} blocks per graph, weights staged per group by AOT",
            flush=True)
    else:
      manager.register_forward_hooks()
    print(f"streaming {len(blocks) - manager.pinned} blocks from pinned "
          f"host memory, {manager.pinned} resident, "
          f"prefetch {args.prefetch}", flush=True)
  else:
    # `_move_non_block_modules` moves everything except the blocks, so
    # the blocks must be moved explicitly here. Moving + converting per block
    # avoids holding both BF16 and FP8 copies of all 50 blocks in HBM at once.
    convert_transformer_linears(
        transformer,
        fp8=args.fp8,
        int8=args.int8,
        pretranspose=args.pretranspose,
        all_reduce=_ar_for_lin,
        all_gather=_ag_for_lin,
        sync_all_gather=_sync_ag_for_lin,
        device=dev,
        fp8_mode=args.fp8_mode,
    )
    print(f"{len(blocks)} blocks resident on chip (no offload)",
          flush=True)

  # Everything outside the streamed blocks lives on the chip.
  _move_non_block_modules(transformer, dev)

  # Report tensors left on the host by name, rather than failing later
  # with "Expected all tensors to be on the same device".
  _strays = [n for n, t in list(transformer.named_parameters())
             + list(transformer.named_buffers()) if t.device.type != "tpu"]
  if _strays:
    print(f"  [device] {len(_strays)} tensors still on the host, first few: "
          f"{_strays[:6]}", flush=True)
  else:
    print("  [device] transformer fully on chip", flush=True)
  _inputs_to_device(transformer, dev)
  # The VAEs go to the chip. The large decoded frame buffer
  # (`float32[frames, 3, h, w]`, 1.7 GB at 480p/362, 4.3 GB at 768p/345)
  # is handled by the decode options below.
  for name in ("vae", "audio_vae"):
    part = getattr(pipe, name, None)
    if part is not None:
      setattr(pipe, name, part.to(dev))
  if args.vae_clip:
    # The decode materialises the whole clip, so moving only its output
    # to the host is too late; decode in chunks and convert at the boundary.
    _chunked_decode(pipe, args.vae_clip, args.vae_clip_overlap)
    print(f"VAE decode in chunks of {args.vae_clip} latent frames, "
          f"{args.vae_clip_overlap} frames of lead-in", flush=True)
  if args.vae_tile_overlap_px > 0 and getattr(pipe, "vae", None) is not None:
    pipe.vae.tile_sample_min_overlap_height = args.vae_tile_overlap_px
    pipe.vae.tile_sample_min_overlap_width = args.vae_tile_overlap_px
    print(f"  [vae] tile overlap override -> {args.vae_tile_overlap_px} px", flush=True)
  _vae_blocks_check = list(getattr(getattr(pipe.vae, "decoder", None),
                                   "transformer_blocks", None) or ())
  _vae_enc_blocks = list(getattr(getattr(pipe.vae, "encoder", None),
                                 "transformer_blocks", None) or ())
  if _vae_blocks_check and args.ours_attn:
    from diffusers_tpu.backends import ours_splash_tt as _ot_vae
    _all_vae_blks = _vae_blocks_check + _vae_enc_blocks
    if all(
        getattr(getattr(getattr(vb, "attn", None), "norm_q", None), "weight", None) is None
        and getattr(getattr(getattr(vb, "attn", None), "norm_k", None), "weight", None) is None
        for vb in _all_vae_blks
    ):
      _ot_vae.VAE_SAFE_STATIC_M = 12.0
      print(f"  [ours-vae] {len(_all_vae_blks)} affine=False blocks -> Pallas 1024x1024 static_m=12.0",
            flush=True)
  if args.aot_vae:
    # Compile one decoder layer and reuse it for all 36, as for the DiT
    # (compiling the whole stack is too slow; one layer takes 4.5 s).
    # 18.5 -> 14.4 s on 8 ranks, but not bit-identical (max diff 7.6e-2,
    # reordered reductions), so off by default.
    from diffusers_tpu.backends.aot_dit import AotBlocks

    _vae_blocks = getattr(getattr(pipe.vae, "decoder", None),
                          "transformer_blocks", None)
    if _vae_blocks:
      _vae_g = max(1, int(os.environ.get("DT_VAE_AOT_GROUP", "6")))
      if len(_vae_blocks) % _vae_g != 0:
        _vae_g = 1
      AotBlocks(list(_vae_blocks), group=_vae_g).install()
      print(f"  [aot-vae] {len(_vae_blocks)} decoder layers via AotBlocks (group={_vae_g})",
            flush=True)
  if args.shard_decode:
    # Replaces --host-decode: same loop, chunks split across ranks and
    # gathered on the host. 90.8 s on one chip -> 23.0 s on 8 ranks,
    # bit-identical (`scripts/bench_decode.py`).
    _shard_decode(pipe.vae)
  elif args.host_decode:
    _host_decode(pipe.vae)
    print("VAE decode keeps chunks on the host", flush=True)
  if os.environ.get("DT_VAE_PARALLEL_ENCODE") == "1" and world > 1:
    _shard_encode(pipe.vae)
  if args.decode_to_host:
    # Only `decode`'s output is a problem: the processor widens it to
    # `float32[frames, 3, h, w]`. Moving it straight to the host keeps the
    # decode on the chip and the big buffer off it.
    _decode_to_host(pipe.vae)
    print("VAE decode returns to the host", flush=True)
  # 362 frames decode as `float32[362, 3, 480, 832]` (1.7 GB a tensor,
  # several live at once), too much for one chip; tiling bounds it.
  if args.vae_tiling:
    for name in ("vae", "audio_vae"):
      part = getattr(pipe, name, None)
      if part is not None and hasattr(part, "enable_tiling"):
        part.enable_tiling()
    print("VAE tiling on", flush=True)
  # Qwen3-VL (17.5 GB) does not fit beside the DiT's staging buffers, so
  # by default its layer stack streams by the same mechanism as the DiT.
  if (args.rank0_text and world > 1) or args.cpu_text:
    _rank0_text_encode(rank, all_reduce, on_cpu=args.cpu_text,
                       keep=args.text_layers, world=world)
  if args.cpu_text:
    # `_execution_device` is inferred from component parameters; with the
    # text encoder on the host it would resolve to cpu and latents would be
    # created there. Pin it to the chip.
    type(pipe)._execution_device = property(lambda _self, _d=dev: _d)
    print(f"  [cpu-text] execution device pinned to {dev}", flush=True)
  _res_text = (args.no_offload and getattr(args, "shard_text", False)
               and len(os.environ.get("TORCH_TPU_TOPOLOGY", "").split(",")) == 4)
  if args.free_text_after and not _res_text:
    _free_text_after_encode(pipe)
  elif _res_text:
    _free_text_after_encode(pipe, park=False)
  if args.dump_latents and int(os.environ.get('RANK', 0)) == 0:
    _dump_latents(pipe, args.dump_latents)
  if args.vae_on_demand:
    _vae_on_demand(pipe)
  if args.dit_park_for_decode:
    _dit_park_for_decode(pipe)
  _step_cache_reset = (_install_step_cache(pipe, args.cache_threshold)
                       if args.cache_threshold > 0 else None)
  _sparse_reset = None
  if args.sparse_window > 0 or args.sparse_topk > 0:
    from diffusers_tpu.backends import ours_splash_tt as _ot
    from diffusers_tpu.backends import sparse_attn_tt
    # Install after the step cache so skipped calls are counted too.
    _sparse_reset = sparse_attn_tt.install(
        pipe, args.sparse_window, args.sparse_dense_steps,
        _ot.BQ, _ot.BKV, fixed_m=not args.ours_no_fixed_m,
        topk=args.sparse_topk)
  if args.hbm_trace:
    _vae = getattr(pipe, 'vae', None)
    if _vae is not None:
      _inner_dec = _vae.decode
      def _traced_decode(*a, _f=_inner_dec, _p=pipe, **k):
        _hbm_snapshot('before decode', _p)
        try:
          return _f(*a, **k)
        finally:
          _hbm_snapshot('after decode', _p)
      _vae.decode = _traced_decode
  if args.clear_before_decode:
    _clear_before_decode(pipe)
  if args.phases:
    _install_phase_clocks(pipe)
  text_manager = _stream_text_encoder(pipe, args)
  if args.hbm_trace:
    _hbm_snapshot('loaded', pipe)
  # The schedulers hold `sigmas` and `timesteps` as CPU tensors built at
  # `set_timesteps`; move them to the chip to meet the latents.
  for name in ("scheduler", "audio_scheduler"):
    _tensor_attrs_to_device(getattr(pipe, name, None), dev)

  reference = None
  if args.workflow == "ref2va":
    _fix_reference_encode()
    if not args.reference:
      raise SystemExit("ref2va needs --reference")
    from PIL import Image

    reference = Image.open(args.reference).convert("RGB")

  os.makedirs(args.out, exist_ok=True)

  def host_gb():
    for line in open("/proc/self/status"):
      if line.startswith("VmRSS"):
        return int(line.split()[1]) / 1048576
    return -1.0

  # RSS alone does not say who holds memory. TPU VM images preload
  # gperftools tcmalloc (`LD_PRELOAD` in /etc/environment), so glibc's
  # `malloc_trim` and `mallinfo2` are no-ops here; use tcmalloc's counters:
  #
  #   live    current_allocated_bytes   still referenced; only an
  #                                     eviction API helps
  #   free    pageheap_free_bytes       freed, held by tcmalloc, not
  #                                     returned to the kernel yet --
  #                                     ReleaseFreeMemory() gets it
  #   heap    generic.heap_size         live + free + fragmentation
  #   other   RSS - heap                outside the allocator (mmap by
  #                                     MLIR/LLVM, the loaded .so's,
  #                                     the pinned host weights)
  import ctypes

  _tc = None
  try:
    _maps = open("/proc/self/maps").read()
  except OSError:
    _maps = ""
  if "/libtcmalloc.so.4" in _maps:
    for cand in ("libtcmalloc.so.4", "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4"):
      try:
        probe = ctypes.CDLL(cand)
        probe.MallocExtension_GetNumericProperty
        _tc = probe
        break
      except (OSError, AttributeError):
        continue

  def tc(prop):
    if _tc is None:
      return 0.0
    out = ctypes.c_size_t(0)
    ok = _tc.MallocExtension_GetNumericProperty(
        prop.encode(), ctypes.byref(out))
    return out.value / 2**30 if ok else 0.0

  def report(tag):
    try:
      miss = torch.tpu._get_cache_misses()
      reqs = torch.tpu._get_cache_requests()
    except Exception:
      miss = reqs = -1
    rss = host_gb()
    heap = tc("generic.heap_size")
    live = tc("generic.current_allocated_bytes")
    free = tc("tcmalloc.pageheap_free_bytes")
    print(f"  [host] {tag:18s} RSS {rss:7.2f}  heap {heap:7.2f}  "
          f"live {live:7.2f}  free {free:7.2f}  other {rss - heap:7.2f} GB  "
          f"reqs {reqs} miss {miss}", flush=True)

  def evict():
    """Each release path separately, so the credit is attributable."""
    import gc
    steps = [
        ("_clear_cache", lambda: torch.tpu._clear_cache()),
        ("gc.collect", gc.collect),
        ("tcmalloc.Release",
         (lambda: _tc.MallocExtension_ReleaseFreeMemory())
         if _tc is not None else (lambda: None)),
    ]
    for name, fn in steps:
      before = host_gb()
      try:
        fn()
      except Exception as exc:
        print(f"  [evict] {name} failed: {exc}", flush=True)
        continue
      print(f"  [evict] {name:18s} returned {before - host_gb():6.2f} GB "
            f"(live {tc('generic.current_allocated_bytes'):.2f} "
            f"free {tc('tcmalloc.pageheap_free_bytes'):.2f})", flush=True)

  # `--frame-sweep` runs several frame counts in one process and prints
  # host RSS and compile-cache counters around each, to measure the host
  # memory cost of each new-shape compile.
  if args.frame_sweep:
    report("start")
    for frames in [int(x) for x in args.frame_sweep.split(",")]:
      # Round frame counts up to a bucket so different requests share a
      # compiled program; the tail can be cut off the result.
      if args.frame_bucket:
        bucketed = -(-frames // args.frame_bucket) * args.frame_bucket
        print(f"  [bucket] requested {frames} frames -> generating {bucketed}",
              flush=True)
        frames = bucketed
      args.num_frames = frames
      args.max_duration = max(5.0, frames / 24.0 + 0.5)
      began = time.perf_counter()
      try:
        # Default device must be tpu so the scheduler builds tensors on chip.
        with torch.device("tpu"):
          _generate(pipe, args, reference)
        note = f"{time.perf_counter() - began:.0f}s"
      except Exception as exc:
        note = f"FAILED {type(exc).__name__}"
      report(f"{frames}f {note}")
      if args.evict_between:
        evict()
        report(f"{frames}f evicted")
    return

  prof_ctx = None
  # Every rank writing one hostname-named file into the same directory left
  # a corrupt trace; rank 0 only.
  if args.profile and int(os.environ.get("RANK", 0)) == 0:
    from torch_tpu._internal import profiler as tt_prof

    prof_ctx = tt_prof.profile(
        activities=[tt_prof.ProfilerActivity.TPU]
        + ([tt_prof.ProfilerActivity.CPU] if args.profile_host else []),
        on_trace_ready=tt_prof.xprof_trace_handler(dir_name=args.profile),
    )

  _prompts = [x.strip() for x in args.prompts.split("||") if x.strip()]
  if args.warmup:
    _real = args.prompt
    args.prompt = args.warmup_prompt or args.prompt
    for _w in range(args.warmup):
      _t0 = time.perf_counter()
      with torch.device("tpu"):
        _generate(pipe, args, reference)
      print(f"  [warmup] request {_w}: {time.perf_counter() - _t0:.1f}s", flush=True)
    args.prompt = _real
    _STAGE.clear()
    _report_steps()
  for run in range(args.runs):
    if _prompts:
      args.prompt = _prompts[run % len(_prompts)]
    if manager is not None:
      manager.prepare_for_next_req()
    if run and args.aot_release_between_runs and _aot is not None:
      print(f"  [aot] released previous run's artifacts: {_aot.release()}", flush=True)
    if prof_ctx is not None and run == args.runs - 1:
      prof_ctx.__enter__()
    if args.hbm_trace:
      _hbm_snapshot(f'run {run} start', pipe)
    begin = time.perf_counter()
    # Tensors the pipeline builds here (timesteps, noise, index vectors)
    # land on the chip rather than the host.
    with torch.device("tpu"):
      if _step_cache_reset is not None:
        _step_cache_reset()
      if _sparse_reset is not None:
        _sparse_reset()
      result = _generate(pipe, args, reference)
    took = time.perf_counter() - begin
    if args.hbm_trace:
      _hbm_snapshot(f'run {run} end', pipe)
    print(f"run {run}: {took:.1f}s", flush=True)
    # Per-rank start/end times, to identify straggler ranks.
    print(f"  [run-rank] run {run} rank {os.environ.get('RANK', 0)} "
          f"start {begin % 10000:.1f} end {(begin + took) % 10000:.1f} "
          f"took {took:.1f}s", flush=True)
    if _STAGE:
      named = sum(_STAGE.values())
      bits = "  ".join(f"{k} {v:.1f}s" for k, v in _STAGE.items())
      # Remainder = request time minus the timed phases (mostly denoise).
      print(f"  [phases] {bits}  denoise/other {took - named:.1f}s", flush=True)
      _STAGE.clear()
      steps = _report_steps()
      if steps:
        print(f"  [steps] {steps}", flush=True)
    if prof_ctx is not None and run == args.runs - 1:
      prof_ctx.__exit__(None, None, None)
      print(f"  [profile] written to {args.profile}", flush=True)
  _write(result, args)


def _load_pipeline(args):
  """Loads H3 on the host. Nothing reaches the chip here.

  H3 is a modular pipeline, not a monolithic one, and the components
  have to be named: a bare `load_components()` leaves the processor
  unset and the text encoder step needs it. `ref2va` denoises against
  `transformer_ref`, a different partition, and naming the right one
  is also what stops `from_pretrained` pulling both.
  """
  import torch
  from diffusers import ModularPipeline
  from ..hub import (is_gcs, join_path, resolve_snapshot, stage_metadata,
                     stage_subdir)

  # Local cache / dir / gs:// only: eight ranks asking the hub get rate limited.
  model_path = resolve_snapshot(args.model_id)
  meta_dir = stage_metadata(model_path)
  _local = True
  pipe = ModularPipeline.from_pretrained(meta_dir,
                                         workflow=args.workflow,
                                         local_files_only=_local)
  if args.max_duration:
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        MiniMaxH3ModularPipeline,
    )

    cap = args.max_duration
    MiniMaxH3ModularPipeline.max_duration = property(lambda self: cap)
    type(pipe).max_duration = property(lambda self: cap)
  which = "transformer_ref" if args.workflow == "ref2va" else "transformer"
  if os.path.isdir(meta_dir):
    for _v in vars(pipe).values():
      _items = _v.values() if isinstance(_v, dict) else (_v if isinstance(_v, (list, tuple)) else ())
      for _spec in _items:
        if hasattr(_spec, "pretrained_model_name_or_path"):
          _spec.pretrained_model_name_or_path = meta_dir
  if is_gcs(model_path):
    from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio,
                           MiniMaxH3Transformer3DModel)
    from transformers import Qwen3VLForConditionalGeneration
    from . import tp_h3
    from ..safetensors_io import load_torch_model_from_gcs

    pipe.load_components(
        names=["tokenizer", "processor", "scheduler", "audio_scheduler"],
        torch_dtype=torch.bfloat16,
        local_files_only=_local,
    )
    tp_rank, tp_size = tp_h3.peek_tp_rank_size()
    _quiet = lambda *a, **k: None
    keep_text = getattr(args, "text_layers", 0) or 0

    def _prep_text(m):
      layers = tp_h3.find_text_layers(m)
      if keep_text and layers is not None and len(layers) > keep_text:
        n0 = len(layers)
        del layers[keep_text:]
        if os.environ.get("RANK", "0") == "0":
          print(f"  [text-layers] text encoder truncated {n0} -> {len(layers)} layers",
                flush=True)
      if tp_size > 1 and not getattr(args, "cpu_text", False):
        if getattr(args, "shard_text", False):
          tp_h3.shard_text_encoder(m, tp_rank, tp_size, None, verbose=_quiet)
        elif not getattr(args, "rank0_text", False):
          tp_h3.prepare_text_gather(m, tp_rank, tp_size)

    text_encoder = load_torch_model_from_gcs(
        Qwen3VLForConditionalGeneration,
        join_path(model_path, "text_encoder"),
        dtype=torch.bfloat16,
        prepare_fn=_prep_text,
        transform_fn=tp_h3.slice_tp_tensor if tp_size > 1 else None,
        shared=True,
    )

    lora, pika_manifest, n_lora = None, None, 0
    if args.pika_adapter:
      from ..models.minimax_h3.pika import load_pika_lora
      lora, pika_manifest = load_pika_lora(args.pika_adapter, shared=True)
      n_lora = len(lora)

    def _prep_dit(m):
      if tp_size > 1:
        tp_h3.shard_transformer(
            m, tp_rank, tp_size, None, shard_adaln=args.shard_adaln)

    def _xfm_dit(m, name, tensor):
      if lora is not None:
        item = lora.pop(name, None)
        if item is not None:
          a, b, scale = item
          with torch.no_grad():
            tensor = (tensor.float() + scale * (b.float() @ a.float())).to(tensor.dtype)
      return tp_h3.slice_tp_tensor(m, name, tensor) if tp_size > 1 else tensor

    dit = load_torch_model_from_gcs(
        MiniMaxH3Transformer3DModel,
        join_path(model_path, which),
        dtype=torch.bfloat16,
        prepare_fn=_prep_dit,
        transform_fn=_xfm_dit if (tp_size > 1 or lora is not None) else None,
        shared=True,
    )
    if lora is not None:
      if lora:
        raise ValueError(f"unmerged Pika LoRA keys: {sorted(lora)[:5]}")
      print(f"  [pika] merged {n_lora} LoRA modules", flush=True)
      pipe._pika_manifest = pika_manifest

    vae = load_torch_model_from_gcs(
        AutoencoderKLMiniMaxH3,
        join_path(model_path, "vae"),
        dtype=torch.bfloat16,
        shared=True,
    )
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        stage_subdir(model_path, "audio_vae"),
        torch_dtype=torch.bfloat16,
        local_files_only=_local,
    )
    pipe.update_components(
        text_encoder=text_encoder, vae=vae, audio_vae=audio_vae, **{which: dit})
  else:
    pipe.load_components(
        names=["text_encoder", "tokenizer", "processor", which, "vae",
               "audio_vae", "scheduler", "audio_scheduler"],
        torch_dtype=torch.bfloat16,
        local_files_only=_local,
    )
  pipe._dit_name = which
  return pipe


def _move_non_block_modules(transformer, dev, blocks_attr="transformer_blocks"):
  """Moves the transformer to the chip except the streamed blocks.

  `transformer.to(dev)` would move the blocks too. Filtering by qualified
  name (rather than tensor identity) also catches non-persistent buffers
  such as `rope.inv_freq`.
  """
  moved = held = 0
  for name, module in transformer.named_modules():
    if name == blocks_attr or name.startswith(blocks_attr + "."):
      held += sum(1 for _ in module.named_parameters(recurse=False))
      held += sum(1 for _ in module.named_buffers(recurse=False))
      continue
    for attr, param in list(module.named_parameters(recurse=False)):
      module._parameters[attr] = param.to(dev)
      moved += 1
    for attr, buf in list(module.named_buffers(recurse=False)):
      if buf is not None:
        module._buffers[attr] = buf.to(dev)
        moved += 1
  print(f"resident on chip: {moved} tensors; streamed: {held}", flush=True)


def _inputs_to_device(transformer, dev):
  """Moves the transformer's own arguments to the chip.

  The modular pipeline builds layout tensors (`position_ids`, index
  vectors, tags) on the host; move them to the chip on each call.
  """
  import functools

  import torch

  inner = transformer.forward

  # `functools.wraps` is required: the denoise step filters its arguments
  # by `inspect.signature(transformer.forward).parameters`, which follows
  # `__wrapped__`; a bare `*a, **kw` wrapper would receive none of them.
  @functools.wraps(inner)
  def forward(*a, **kw):
    move = lambda t: (t.to(dev) if torch.is_tensor(t)
                      and t.device.type != "tpu" else t)
    return inner(*[move(x) for x in a], **{k: move(v) for k, v in kw.items()})

  transformer.forward = forward


def _truncate_layers(encoder, keep: int):
  """Keep only the first `keep` decoder layers; returns a restore closure.

  H3 reads `outputs.hidden_states[50]`, so later layers are wasted compute
  and weight transfer. The config's layer count is left unchanged. Keep at
  least 51: with exactly 50, `hidden_states[50]` is the last entry, which
  transformers returns after the final norm.
  """
  import torch

  for attr in ("model.language_model.layers", "language_model.layers",
               "model.layers", "layers"):
    node = encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
    except AttributeError:
      continue
    if len(node) <= keep:
      return None
    parent, last = encoder, attr.split(".")
    for part in last[:-1]:
      parent = getattr(parent, part)
    full = node
    setattr(parent, last[-1], torch.nn.ModuleList(list(node)[:keep]))
    return lambda: setattr(parent, last[-1], full)
  return None


_STAGE: dict[str, float] = {}


def _clock(label, owner, attr):
  """Wrap a method with a wall-clock timer accumulated into `_STAGE[label]`.

  Wall clock rather than a device profile: the chip is idle before the
  denoise, so xprof cannot show where that host-side time goes.
  """
  inner = getattr(owner, attr)

  stamp = (os.environ.get("DT_PHASE_STAMP") == "1"
           and os.environ.get("RANK", "0") == "0")

  def timed(*a, **k):
    begin = time.perf_counter()
    if stamp:
      print(f"  [stamp] {label} start {time.time():.2f}", flush=True)
    try:
      return inner(*a, **k)
    finally:
      _STAGE[label] = _STAGE.get(label, 0.0) + time.perf_counter() - begin
      if stamp:
        print(f"  [stamp] {label} end {time.time():.2f}", flush=True)

  setattr(owner, attr, timed)


def _install_phase_clocks(pipe, verbose=print):
  """Wall-clock the text encoder and VAE decode; the rest counts as denoise."""
  enc = getattr(pipe, "text_encoder", None)
  if enc is not None:
    # Wrap `enc.model.forward`, not `enc.forward`:
    # `get_qwen3vl_prompt_embeds` calls `text_encoder.model(...)`.
    inner_model = getattr(enc, "model", None)
    _clock("text_encoder", inner_model if inner_model is not None else enc,
           "forward")
  vae = getattr(pipe, "vae", None)
  if vae is not None:
    _clock("vae_decode", vae, "decode")
    if hasattr(vae, "encode"):
      _clock("vae_encode", vae, "encode")
  if os.environ.get("DT_STEP_CLOCK") == "1":
    _install_step_clock(pipe)
  # The DiT forward is not wrapped: some callers invoke it as an unbound
  # function, bypassing instance attributes. Denoise time is the remainder.
  verbose("  [phases] wall clocks installed: text_encoder / vae_decode (rest counted as denoise)",
          flush=True)



_STEPS: list = []


def _install_step_clock(pipe, verbose=print):
  """`DT_STEP_CLOCK=1` (with --phases): time each denoising step.

  Synchronizes the chip at every scheduler step, so step k is the time from
  the previous scheduler step (or, for step 0, from the end of the last
  timed phase before the loop) to this one: the DiT call(s) of that step.
  Adds a sync per step; diagnosis only.
  """
  import torch

  sch = getattr(pipe, "scheduler", None)
  if sch is None:
    return
  inner = sch.step

  def step(*a, **k):
    torch.accelerator.synchronize()
    _STEPS.append(time.perf_counter())
    if os.environ.get("DT_PHASE_STAMP") == "1" and os.environ.get("RANK", "0") == "0":
      print(f"  [stamp] step boundary {time.time():.2f}", flush=True)
    return inner(*a, **k)

  sch.step = step
  # Mark where the loop starts: the last call into the text encoder / VAE
  # encode before step 0 ends there.
  enc = getattr(pipe, "text_encoder", None)
  for label, owner, attr in (("text", getattr(enc, "model", enc), "forward"),
                             ("enc", getattr(pipe, "vae", None), "encode")):
    if owner is None or not hasattr(owner, attr):
      continue
    f = getattr(owner, attr)

    def wrapped(*a, _f=f, **k):
      out = _f(*a, **k)
      torch.accelerator.synchronize()
      _STEPS.append(("mark", time.perf_counter()))
      return out

    setattr(owner, attr, wrapped)
  verbose("  [steps] per-step clock installed (syncs every scheduler step)", flush=True)


def _report_steps():
  if not _STEPS:
    return ""
  marks = [t for t in _STEPS if isinstance(t, tuple)]
  steps = [t for t in _STEPS if not isinstance(t, tuple)]
  out = []
  if steps:
    start = max((m[1] for m in marks if m[1] < steps[0]), default=None)
    prev = start
    for i, t in enumerate(steps):
      if prev is not None:
        out.append(f"step{i} {t - prev:.2f}s")
      prev = t
  _STEPS.clear()
  return " ".join(out)


def _free_text_after_encode(pipe, verbose=print, park=True):
  """Move the text encoder back to the host right after encoding.

  `park=False` (text encoder resident, e.g. v7x `--no-offload --shard-text`):
  only the conditioning cache and the `--text-bucket` padding below apply;
  before 11-23 the resident path got neither and recompiled the text tower
  for every prompt length (found on the v7x-8).

  Its non-layer modules (including the vision tower) otherwise stay on the
  chip for the whole request although ref2va only uses them once, which can
  leave too little HBM to load the decode program. Tensors are moved back
  before the next encode.
  """
  import torch

  enc = getattr(pipe, "text_encoder", None)
  if enc is None:
    return
  from diffusers.modular_pipelines.minimax_h3 import encoders

  inner = encoders.get_qwen3vl_prompt_embeds
  # Slots moved to the host, so they can be restored before the next encode.
  parked: list[tuple] = []
  #: Deduplicate by storage: a weight shared by two modules is reported
  #: once per holder and must be moved once, keeping the sharing intact.
  #: `tied` counts shared, restored-shared and skipped empty tensors.
  tied = {"park": 0, "restore": 0, "empty": 0}
  #: Host copies indexed by `gid`; each `parked` entry records its slot's gid.
  parked_obj: list = []
  keep_host = True
  host_copy: dict = {}

  def _key(t):
    s = t.untyped_storage()
    return (t.device.type, t.device.index, s.data_ptr(), s.nbytes())

  def _restore(dev):
    #: Sharing is determined when parking and replayed here; re-deriving it
    #: from host tensors is unreliable (e.g. data_ptr() collisions).
    by_gid: dict = {}
    for mod, attr, is_param, gid in parked:
      if gid in by_gid:
        tied["restore"] += 1
        setattr(mod, attr, by_gid[gid])   # reuse the same object, no second copy
        continue
      t = getattr(mod, attr)
      moved = (torch.nn.Parameter(t.to(dev), requires_grad=False)
               if is_param else t.to(dev))
      by_gid[gid] = moved
      setattr(mod, attr, moved)
    n = len(parked)
    parked.clear()
    parked_obj.clear()
    return n

  # Keep the conditioning of the last `DT_TEXT_CACHE` (default 8, 0 = off)
  # presentations, keyed by token ids, vision inputs, layer and dtype. A
  # repeat (same prompt and reference, e.g. a new seed) skips the text
  # encoder; the embedding is the same tensor, so the output is identical.
  import collections
  import hashlib
  tcache_n = int(os.environ.get("DT_TEXT_CACHE", "8") or 0)
  tcache: "collections.OrderedDict" = collections.OrderedDict()

  def _tkey(a, k):
    ids = k.get("token_ids", a[2] if len(a) > 2 else None)
    vis = k.get("vision_inputs", a[3] if len(a) > 3 else None)
    h = hashlib.sha1(repr((list(ids) if ids is not None else None,
                           k.get("text_encoder_layer", a[4] if len(a) > 4 else None),
                           str(k.get("dtype", a[6] if len(a) > 6 else None)))).encode())
    for name, v in sorted((vis or {}).items()):
      h.update(name.encode())
      if isinstance(v, torch.Tensor):
        h.update(repr((tuple(v.shape), str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
      else:
        h.update(repr(v).encode())
    return h.hexdigest()

  def encode(*a, **k):
    key = _tkey(a, k) if tcache_n > 0 else None
    if key is not None and key in tcache:
      tcache.move_to_end(key)
      return tcache[key].to(torch.device("tpu", 0))
    out = _encode_uncached(*a, **k)
    if key is not None:
      tcache[key] = out.detach().to("cpu")
      while len(tcache) > tcache_n:
        tcache.popitem(last=False)
    return out

  def _encode_uncached(*a, **k):
    dev = torch.device("tpu", 0)
    if parked:
      verbose(f"  [free-text] restored {_restore(dev)} tensors before encode "
              f"({tied['restore']} shared reuses)", flush=True)
    # `--text-bucket`: pad the token ids at the tail to a multiple of n and
    # slice the output back. The text tower is causal, so the padding cannot
    # reach real tokens; prompts in a bucket then share the tower's programs
    # instead of compiling them per length (text stage 12.0 -> 4.9 s, c801).
    tb = _TEXT_BUCKET["n"]
    n_real = None
    if tb > 0:
      a = list(a)
      ids = k["token_ids"] if "token_ids" in k else a[2]
      n_real = len(ids)
      extra = -(-n_real // tb) * tb - n_real
      if extra:
        proc = k.get("processor", a[1] if len(a) > 1 else None)
        tok = getattr(proc, "tokenizer", None)
        pad = getattr(tok, "pad_token_id", None)
        if pad is None:
          pad = getattr(tok, "eos_token_id", 0) or 0
        ids = list(ids) + [pad] * extra
        if "token_ids" in k:
          k["token_ids"] = ids
        else:
          a[2] = ids
    out = inner(*a, **k)
    if n_real is not None:
      out = out[:, :n_real]
    if os.environ.get("DT_EMB_NOISE"):
      # Diagnosis: multiply the conditioning by (1 + eps * N(0,1)), a
      # semantics-free perturbation, to measure the run-to-run noise floor.
      eps = float(os.environ["DT_EMB_NOISE"])
      g = torch.Generator().manual_seed(int(os.environ.get("DT_EMB_NOISE_SEED", "0")))
      nz = torch.randn(tuple(out.shape), generator=g, device="cpu")
      out = (out.float() * (1 + eps * nz.to(out.device))).to(out.dtype)
    if park:
      n = 0
      # Move each storage once and record sharing as `gid` for `_restore`.
      seen: dict = {}
      for mod in enc.modules():
        for attr, t, is_param in (
            [(a, x, True) for a, x in mod.named_parameters(recurse=False)]
            + [(a, x, False) for a, x in mod.named_buffers(recurse=False)]):
          if t is None or t.device.type == "cpu":
            continue
          # Skip empty tensors: they are placeholders of offload-managed
          # layers (real data on the host) and parking them would pin the
          # empty shell in place.
          if t.numel() == 0:
            tied["empty"] += 1
            continue
          k = _key(t)
          if k in seen:
            tied["park"] += 1
            gid = seen[k]
            setattr(mod, attr, parked_obj[gid])
          else:
            # The weights never change, so reuse the host copy made at the
            # first park instead of copying device->host after every encode
            # (park 1.0-1.4 -> 0.01 s, ref2va 23.5 -> 21.5 s, bit-identical,
            # c753).
            hk = (id(mod), attr)
            moved = host_copy.get(hk) if keep_host else None
            if moved is None:
              moved = t.detach().to("cpu")
              if is_param:
                moved = torch.nn.Parameter(moved, requires_grad=False)
              if keep_host:
                host_copy[hk] = moved
            gid = len(parked_obj)
            seen[k] = gid
            parked_obj.append(moved)
            setattr(mod, attr, moved)
            n += 1
          parked.append((mod, attr, is_param, gid))
      # Two more things, or the C++ layer aborts with a cpu-vs-tpu device
      # check: remove offload hooks on the parked modules, and pin
      # `_execution_device` (otherwise inferred as cpu from the encoder).
      hooks = 0
      # Only clear hooks on modules we actually parked; other layers still
      # rely on their hooks to stage weights.
      touched = {id(m) for m, _, _, _ in parked}
      for mod in enc.modules():
        if id(mod) not in touched:
          continue
        for d in (getattr(mod, "_forward_pre_hooks", None),
                  getattr(mod, "_forward_hooks", None)):
          if d:
            hooks += len(d)
            d.clear()
      type(pipe)._execution_device = property(
          lambda _self, _d=torch.device("tpu", 0): _d)
      try:
        from torch_tpu._internal import compile as tt_compile
        tt_compile.clear_cache()
      except Exception:  # noqa: BLE001
        pass
      verbose(f"  [free-text] encode done, {n} storages moved to host "
              f"({tied['park']} shared, {tied['empty']} empty "
              f"skipped), {hooks} hooks removed, execution device pinned",
              flush=True)
    return out

  encoders.get_qwen3vl_prompt_embeds = encode



def _dump_latents(pipe, path, verbose=print):
  """Save the latents passed to the VAE decoder, then decode as usual.

  The decode only needs latents, so a dump lets decode experiments skip the
  weight load and the denoise.
  """
  import numpy as np
  import torch

  vae = getattr(pipe, "vae", None)
  if vae is None:
    return
  inner = vae.decode
  done = []

  def decode(z, *a, **k):
    if not done:
      done.append(True)
      arr = z.detach().to(torch.float32).to("cpu").numpy()
      np.save(path, arr)
      verbose(f"  [latents] {tuple(z.shape)} {z.dtype} -> {path}",
              flush=True)
    return inner(z, *a, **k)

  vae.decode = decode



def _clear_before_decode(pipe, verbose=print):
  """Clear cached compiled executables before the VAE decode.

  Loading the decode program can fail for lack of HBM ("Attempting to
  reserve 3.12G at the bottom of memory"), while the DiT's executables are
  no longer needed. `clear_cache()` drops `TpuBackend._compiled_executables`;
  the next request recompiles a block (~7 s).
  """
  vae = getattr(pipe, "vae", None)
  if vae is None:
    return
  inner = vae.decode
  state = {"n": 0}

  def decode(*a, **k):
    if not state["n"]:
      state["n"] = 1
      try:
        from torch_tpu._internal import compile as tt_compile

        tt_compile.clear_cache()
        verbose("  [decode] cleared TpuBackend executables before decode", flush=True)
      except Exception as exc:  # noqa: BLE001
        verbose(f"  [decode] clear_cache unavailable: {type(exc).__name__}",
                flush=True)
    return inner(*a, **k)

  vae.decode = decode



def _rank0_text_encode(rank, all_reduce, on_cpu=False, keep=0, verbose=print,
                       world=1):
  """Run the text encoder on rank 0 only and broadcast the embedding.

  Otherwise every rank streams the full 58.1 GiB of (unsharded) Qwen3-VL
  weights to compute the same result for a few prompt tokens.

  The broadcast goes over a host (gloo) group, not the chip interconnect:
  device collectives require all ranks to issue the same op sequence, which
  no longer holds after rank 0 alone ran the encoder, so they hang. The
  embedding is only a few KB.
  """
  import torch
  import torch.distributed as dist

  from diffusers.modular_pipelines.minimax_h3 import encoders

  del all_reduce        # kept for the signature; device collectives are not used
  original = encoders.get_qwen3vl_prompt_embeds
  # Separate host group; the default group uses the tpu backend.
  host_group = dist.new_group(backend="gloo") if world > 1 else None

  def _to_cpu(obj):
    if torch.is_tensor(obj):
      return obj.to("cpu")
    if isinstance(obj, dict):
      return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
      return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
      return tuple(_to_cpu(v) for v in obj)
    if hasattr(obj, "to"):
      try:
        return obj.to("cpu")
      except Exception:
        return obj
    return obj

  def encode(text_encoder, processor, token_ids, vision_inputs=None,
             **kwargs):
    # Ignore `kwargs["device"]`: `_execution_device` is inferred from
    # parameter placement and resolves to cpu if the encoder is on the host.
    device = torch.device("tpu", 0)
    verbose(f"  [rank0-text] rank {rank} in encode, "
            f"{'computing' if rank == 0 else 'waiting for broadcast'}", flush=True)
    if rank == 0:
      if on_cpu:
        # Run the whole encoder on the host: a few tokens through the model
        # is ~0.4 TFLOP and reading 58 GiB at host memory bandwidth takes
        # seconds, versus ~40 s to stream it to the chip at ~2 GB/s.
        kwargs = dict(kwargs, device=torch.device("cpu"))
        token_ids = _to_cpu(token_ids)
        vision_inputs = _to_cpu(vision_inputs)
      # Time the encode itself.
      _t0 = time.perf_counter()
      _restore = _truncate_layers(text_encoder, keep) if keep else None
      try:
        if on_cpu:
          with torch.device("cpu"):
            emb = original(text_encoder, processor, token_ids, vision_inputs,
                           **kwargs)
        else:
          emb = original(text_encoder, processor, token_ids, vision_inputs,
                         **kwargs)
      finally:
        if _restore is not None:
          _restore()
      verbose(f"  [rank0-text] encode took "
              f"{time.perf_counter() - _t0:.1f}s"
              f" ({'host' if on_cpu else 'chip'})", flush=True)
      payload = [emb.to("cpu")]
    else:
      payload = [None]
    # Shape and dtype travel with the pickled object; no handshake needed.
    if host_group is not None:
      dist.broadcast_object_list(payload, src=0, group=host_group)
    out = payload[0].to(device)
    verbose(f"  [rank0-text] rank {rank} received embedding "
            f"{tuple(out.shape)} {out.dtype}", flush=True)
    return out

  encoders.get_qwen3vl_prompt_embeds = encode
  return encode


def _stream_text_encoder(pipe, args):
  """Streams Qwen3-VL's decoder layers, the same way the DiT's stream."""
  import torch

  from diffusers_tpu.backends.layerwise_offload import LayerwiseOffloadManager

  # With rank0-text, non-zero ranks never run the encoder, so its layers
  # need not be streamed. Non-layer modules still go to the chip so that
  # `_execution_device` (inferred from parameters) does not resolve to cpu.
  skip_layers = ((getattr(args, "rank0_text", False)
                  or getattr(args, "cpu_text", False))
                 and int(os.environ.get("RANK", 0)) != 0)
  # `--cpu-text`: the encoder runs entirely on the host, on every rank.
  if getattr(args, "cpu_text", False):
    print("text encoder: runs entirely on the host (cpu-text)", flush=True)
    return None

  encoder = getattr(pipe, "text_encoder", None)
  # The text encoder streams even with `--no-offload` (which only applies
  # to the DiT); leaving it on the host would yield CPU embeddings.
  if encoder is None:
    return None
  for attr in ("model.language_model.layers", "language_model.layers",
               "model.layers", "layers"):
    node = encoder
    try:
      for part in attr.split("."):
        node = getattr(node, part)
    except AttributeError:
      continue
    # Honor `--text-layers` here too (it was only applied on the rank0/cpu
    # text paths): MiniMax-H3 reads `hidden_states[50]`, so layers past 51 of
    # 64 were streamed and run for nothing. Found by the v7x weekend run.
    keep = getattr(args, "text_layers", 0) or 0
    if keep and len(node) > keep:
      n0 = len(node)
      del node[keep:]
      if os.environ.get("RANK", "0") == "0":
        print(f"  [text-layers] text encoder truncated {n0} -> {len(node)} layers",
              flush=True)
    # Shard before offloading: `offload_all_layers` copies each layer's
    # weights to a host-resident copy, which should already be the shard.
    if getattr(args, "shard_text", False):
      from diffusers_tpu.backends.tp_h3 import init_parallel
      from diffusers_tpu.backends.tp_h3 import shard_text_encoder

      _r, _w, _ar = init_parallel()
      shard_text_encoder(encoder, _r, _w, _ar)

    _res_text = (getattr(args, "no_offload", False)
                 and getattr(args, "shard_text", False)
                 and len(os.environ.get("TORCH_TPU_TOPOLOGY", "").split(",")) == 4)
    if _res_text:
      encoder.to(torch.device("tpu"))
      print(f"text encoder: {len(node)} sharded layers resident on chip (v7x)",
            flush=True)
      return None

    manager = None
    if not skip_layers:
      manager = LayerwiseOffloadManager(
          encoder, layers_attr_str=attr, num_layers=len(node),
          enabled=True, prefetch_size=args.prefetch,
      )
      # c780: text stage 6.0 -> 4.7 s, ref2va 16.7 -> 15.1 s a request,
      # bit-identical; each rank also keeps 1/world of the layers on the host.
      if (int(os.environ.get("WORLD_SIZE", "1")) > 1
          and not getattr(args, "shard_text", False)):
        # Every rank streams the same layers: pull 1/world of each from the
        # host and all-gather the rest over ICI.
        from diffusers_tpu.backends.tp_h3 import init_parallel
        _r, _w, _ = init_parallel()
        manager.gather = (_r, _w, init_parallel.device_group)
        print(f"  [text-gather] streaming 1/{_w} of each text layer per rank, "
              f"all-gathered over ICI", flush=True)
      manager.offload_all_layers(stage_from_host=True)
      manager.register_forward_hooks()
    _move_non_block_modules(encoder, torch.device("tpu"), blocks_attr=attr)
    print(f"text encoder: {'non-layer modules on chip, layers not streamed (rank0-text)' if skip_layers else f'streaming {len(node)} layers at {attr}'}",
          flush=True)
    return manager
  print("text encoder: no layer stack found; left on the host", flush=True)
  return None


def _chunked_decode(pipe, clip, overlap=0):
  """Decodes the clip in temporal chunks, each handed to the host.

  Each chunk's intermediates are a fraction of the clip's, and each result
  moves to the host as soon as it exists, so the chip holds at most one
  chunk. Latents are `(b, c, frames, h, w)`; H3's video VAE compresses
  time by four.
  """
  import functools

  import torch

  vae = pipe.vae
  inner = vae.decode

  seen = []

  @functools.wraps(inner)
  def decode(latents, *a, **kw):
    if not seen:
      seen.append(True)
      print(f"  [decode] latents {tuple(latents.shape)}", flush=True)
    # Fall back to an unchunked decode for unexpected shapes.
    if clip <= 0 or latents.ndim != 5:
      return inner(latents, *a, **kw)
    frames = latents.shape[2]
    if frames <= clip or frames <= 0:
      return inner(latents, *a, **kw)
    # Chunking is lossy and `overlap` does not fix it: at 480p/121, clip 8,
    # outputs differ from the unchunked decode already inside the first
    # chunk (mean |d| ~13.5 for overlap 0, 1 and 2). Lead-in only costs
    # frames; it is kept behind a flag (default 0).
    pieces, tupled = [], False
    for begin in range(0, frames, clip):
      lead = min(overlap, begin)
      part = inner(latents[:, :, begin - lead:begin + clip], *a, **kw)
      tupled = isinstance(part, tuple)
      got = part[0] if tupled else getattr(part, "sample", part)
      if lead:
        # Trim at the marginal rate of four pixel frames per latent frame;
        # absolute chunk lengths are not clean multiples of four.
        if got.shape[2] > 4 * lead:
          got = got[:, :, 4 * lead:]
        else:
          print(f"  [decode] chunk at {begin}: {got.shape[2]} frames is "
                f"not more than the {4 * lead}-frame lead-in; keeping all",
                flush=True)
      pieces.append(got.to("cpu"))
      del part, got
    # Back to the chip for the step's own arithmetic. The peak is now this
    # one buffer rather than the decode's much larger intermediates.
    if not pieces:
      return inner(latents, *a, **kw)
    whole = torch.cat(pieces, dim=2).to(latents.device)
    return (whole,) if tupled else whole

  vae.decode = decode


def _fix_reference_encode():
  """Pins the reference encoder's two constants to the CPU.

  `encode_vae_condition` builds `latents_mean` and `latents_std` with
  a bare `torch.tensor(...)`, then moves the sampled latents to the
  host with an explicit `.cpu()` and subtracts. Under this backend's
  `with torch.device("tpu")` the two constants land on the chip while
  the latents are on the host, and the subtraction raises

      Expected all tensors to be on the same device, but found at
      least two devices, tpu:0 and cpu!

  This is the upstream body with only the two constructions pinned.
  """
  import torch
  from diffusers.modular_pipelines.minimax_h3 import encoders as enc

  original = enc.encode_vae_condition

  # Keep the encoded latents of the last `DT_REF_CACHE` (default 8, 0 = off)
  # reference images, keyed by their pixels, normalisation and seed. A
  # repeated reference skips the VAE encode and both VAE moves; the latents
  # are the same tensor, so the output is bit-identical (c767: ref2va with a
  # repeated reference 22.2 -> 16.4 s a request).
  import collections
  import hashlib
  cache_n = int(os.environ.get("DT_REF_CACHE", "8") or 0)
  cache: "collections.OrderedDict" = collections.OrderedDict()

  def encode_vae_condition(vae, pixels, pixel_mean, pixel_std,
                           encode_seed=42):
    key = None
    if cache_n > 0:
      h = hashlib.sha1(pixels.detach().cpu().contiguous().numpy().tobytes())
      h.update(repr((tuple(pixels.shape), str(pixels.dtype), repr(pixel_mean),
                     repr(pixel_std), encode_seed)).encode())
      key = h.hexdigest()
      if key in cache:
        cache.move_to_end(key)
        return cache[key].clone()
    out = _encode(vae, pixels, pixel_mean, pixel_std, encode_seed)
    if key is not None:
      cache[key] = out.clone()
      while len(cache) > cache_n:
        cache.popitem(last=False)
    return out

  def _encode(vae, pixels, pixel_mean, pixel_std, encode_seed):
    cpu = torch.device("cpu")
    latents_mean = torch.tensor(
        vae.config.latents_mean, device=cpu).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std, device=cpu).view(1, -1, 1, 1, 1)
    p_mean = torch.tensor(
        pixel_mean, device=pixels.device).view(1, -1, 1, 1, 1)
    p_std = torch.tensor(
        pixel_std, device=pixels.device).view(1, -1, 1, 1, 1)

    scaled = (pixels.to(torch.float32).div(255.0) - p_mean) / p_std
    # `--no-vae-enc-tile`: encode the reference frame in one pass instead of
    # overlapping tiles. Not the released behaviour (see the flag's help).
    no_tile = os.environ.get("DT_VAE_ENC_NO_TILE") == "1"
    was = getattr(vae, "use_tiling", False)
    if no_tile:
      vae.use_tiling = False
    try:
      posterior = vae.encode(scaled, return_dict=False)[0]
    finally:
      if no_tile:
        vae.use_tiling = was
    latents = posterior.sample(
        generator=torch.Generator().manual_seed(encode_seed))
    latents = latents.to(torch.float16).float().cpu()
    return (latents - latents_mean) / latents_std

  enc.encode_vae_condition = encode_vae_condition
  del original


_HBM_ROWS: list = []


def _vae_on_demand(pipe, verbose=print):
  """Keep the VAE on the host; move it to the chip only for encode/decode.

  The VAE holds 9.70 GiB of HBM (ref2va, 31.25 GiB chip) and is idle
  during the whole denoise, which can leave too little memory to load the
  decode program.
  """
  import torch

  vae = getattr(pipe, "vae", None)
  if vae is None:
    return

  def move(mod, dev):
    n = 0
    for sub in mod.modules():
      for attr, t in list(sub.named_parameters(recurse=False)):
        if t.device != dev:
          sub._parameters[attr] = torch.nn.Parameter(
              t.detach().to(dev), requires_grad=False)
          n += 1
      for attr, t in list(sub.named_buffers(recurse=False)):
        if t is not None and t.device != dev:
          sub._buffers[attr] = t.detach().to(dev)
          n += 1
    return n

  host = torch.device("cpu")
  move(vae, host)          # start on the host
  # The weights never change, so keep the host copy: going down just puts
  # the host tensors back instead of copying 9.7 GiB device->host (~2 s per
  # encode/decode, c747). Going up is unchanged. Bit-identical (c749).
  # Pinning that copy and uploading via `_stage_h2d` made each upload 2-3x
  # faster but the request ~14 s slower elsewhere (c747/c749): not done.
  keep = {}
  for sub in vae.modules():
    for attr, t in list(sub.named_parameters(recurse=False)):
      keep[(id(sub), attr, True)] = t.detach()
    for attr, t in list(sub.named_buffers(recurse=False)):
      if t is not None:
        keep[(id(sub), attr, False)] = t.detach()

  def move(mod, dev):  # noqa: F811
    n = 0
    for sub in mod.modules():
      for attr, t in list(sub.named_parameters(recurse=False)):
        if t.device != dev:
          src = keep[(id(sub), attr, True)]
          sub._parameters[attr] = torch.nn.Parameter(
              src if dev.type == "cpu" else src.to(dev), requires_grad=False)
          n += 1
      for attr, t in list(sub.named_buffers(recurse=False)):
        if t is not None and t.device != dev:
          src = keep[(id(sub), attr, False)]
          sub._buffers[attr] = src if dev.type == "cpu" else src.to(dev)
          n += 1
    return n
  verbose("  [vae-on-demand] VAE parked on the host (9.70GiB)", flush=True)

  # Wrap both entry points: ref2va also calls `vae.encode` for the
  # reference image before the denoise.
  said = {"up": 0}

  def wrap(name):
    inner = getattr(vae, name)

    def staged(z, *a, **k):
      dev = getattr(z, "device", None) or torch.device("tpu")
      if dev.type == "cpu":
        dev = torch.device("tpu", 0)
      t0 = time.perf_counter()
      up = move(vae, dev)
      if os.environ.get("DT_VAE_MOVE_TIMING") == "1":
        torch.accelerator.synchronize()
      t_up = time.perf_counter() - t0
      if up and said["up"] < 2:
        said["up"] += 1
        verbose(f"  [vae-on-demand] before {name}: moved {up} tensors to chip"
                f" in {t_up:.2f}s", flush=True)
      try:
        return inner(z, *a, **k)
      finally:
        t0 = time.perf_counter()
        down = move(vae, host)
        if down and (said["up"] <= 2 or os.environ.get("DT_VAE_MOVE_TIMING") == "1"):
          verbose(f"  [vae-on-demand] after {name}: moved {down} back to host"
                  f" in {time.perf_counter() - t0:.2f}s", flush=True)

    setattr(vae, name, staged)

  for name in ("encode", "decode"):
    if hasattr(vae, name):
      wrap(name)



def _dit_of(pipe):
  """The DiT: `transformer` for t2va, `transformer_ref` for ref2va."""
  for name in ("transformer", "transformer_ref"):
    try:
      return getattr(pipe, name)
    except AttributeError:
      pass
  raise AttributeError("pipeline has neither transformer nor transformer_ref")


def _install_step_cache(pipe, threshold, verbose=print):
  """Lossy step skipping, ported from torchax's `--cache-threshold`.

  Before each DiT call, compute the cheap timestep embedding and accumulate
  its relative change since the last computed step; below the threshold,
  return the previous output. All block modulations are affine in the
  timestep embedding, so this is a cheap proxy for how much a step changes.

  As in torchax, the embedding is averaged over its first dim (ref2va
  alternates 2 and 3 rows), and state must be reset per request.
  Returns that reset function.
  """
  import torch

  tr = _dit_of(pipe)
  # Wrap the existing instance `forward` (from `_inputs_to_device`), not the
  # class method: the instance attribute takes precedence.
  inner = tr.forward
  st = {"last_mod": None, "last_out": None, "drift": 0.0,
        "skipped": 0, "calls": 0}

  import functools

  # Keep the original signature: the denoise loop filters arguments by
  # `inspect.signature(transformer.forward)`, which follows `__wrapped__`.
  @functools.wraps(inner)
  def forward(*a, **k):
    if not st.get("announced"):
      st["announced"] = True
      verbose("  [step-cache] wrapper reached for the first time", flush=True)
    timestep = k.get("timestep")
    if timestep is None and len(a) > 3:
      timestep = a[3]
    if timestep is not None and timestep.device.type != "tpu":
      timestep = timestep.to(next(tr.time_embedder.parameters()).device)
    st["calls"] += 1
    with torch.no_grad():
      proj = tr.time_proj(timestep)
      cur = tr.time_embedder(
          proj.to(next(tr.time_embedder.parameters()).dtype)).mean(0)
    if st["last_mod"] is not None and st["last_out"] is not None:
      moved = ((cur - st["last_mod"]).abs().mean()
               / (st["last_mod"].abs().mean() + 1e-9)).item()
      st["drift"] += moved
      if st["drift"] < threshold:
        st["skipped"] += 1
        return st["last_out"]
      st["drift"] = 0.0
    st["last_mod"] = cur
    out = inner(*a, **k)
    st["last_out"] = out
    return out

  tr.forward = forward

  def reset():
    if st["calls"]:
      verbose(f"  [step-cache] previous request: {st['calls']} calls, "
              f"{st['skipped']} skipped", flush=True)
    st.update(last_mod=None, last_out=None, drift=0.0, skipped=0, calls=0)

  verbose(f"  [step-cache] installed, threshold {threshold}", flush=True)
  return reset


def _dit_park_for_decode(pipe, verbose=print):
  """Move resident DiT blocks to the host during the VAE decode, then back.

  Mirror of `_vae_on_demand`; only meaningful with `--no-offload`. A
  resident DiT speeds up the t2va denoise (169 -> 34 s, byte-identical
  latents) but its 9.12 GiB leaves too little HBM for the decode program.
  Each move takes ~4 s at `.to()` bandwidth.
  """
  import torch

  blocks = list(getattr(_dit_of(pipe), "transformer_blocks", []))
  vae = getattr(pipe, "vae", None)
  if not blocks or vae is None:
    verbose("  [dit-park] transformer_blocks or vae not found; not installed", flush=True)
    return

  def move(dev):
    n = 0
    for blk in blocks:
      for sub in blk.modules():
        for attr, t in list(sub.named_parameters(recurse=False)):
          if t.device != dev:
            sub._parameters[attr] = torch.nn.Parameter(
                t.detach().to(dev), requires_grad=False)
            n += 1
        for attr, t in list(sub.named_buffers(recurse=False)):
          if t is not None and t.device != dev:
            sub._buffers[attr] = t.detach().to(dev)
            n += 1
    return n

  host = torch.device("cpu")
  chip = torch.device("tpu", 0)
  inner = vae.decode
  said = {"n": 0}

  def decode(*a, **k):
    t0 = time.perf_counter()
    down = move(host)
    t1 = time.perf_counter()
    try:
      return inner(*a, **k)
    finally:
      t2 = time.perf_counter()
      up = move(chip)
      t3 = time.perf_counter()
      if said["n"] < 2:
        said["n"] += 1
        verbose(f"  [dit-park] moved {down} off before decode ({t1 - t0:.1f}s), "
                f"{up} back after ({t3 - t2:.1f}s)", flush=True)

  vae.decode = decode
  verbose(f"  [dit-park] installed: {len(blocks)} blocks on the host during decode",
          flush=True)


def _hbm_snapshot(stage, pipe=None, verbose=print):
  """Log per-module HBM usage and the compilation cache's HBM at a stage.

  `_hbm_usage_summary()` only reports the compilation cache, so module
  weights are counted from parameter bytes.
  """
  import torch
  from torch_tpu._internal.device._device_module import TpuDeviceModule

  def on_chip(mod):
    if mod is None:
      return 0
    n = 0
    for t in list(mod.parameters()) + list(mod.buffers()):
      if t is not None and t.device.type != "cpu":
        n += t.numel() * t.element_size()
    return n

  parts = {}
  if pipe is not None:
    try:
      dit = _dit_of(pipe)
    except AttributeError:
      dit = getattr(pipe, getattr(pipe, "_dit_name", "transformer"), None)
    parts["DiT"] = on_chip(dit)
    parts["text_encoder"] = on_chip(getattr(pipe, "text_encoder", None))
    parts["VAE"] = on_chip(getattr(pipe, "vae", None))
  try:
    cache = str(TpuDeviceModule._hbm_usage_summary())
  except Exception as exc:  # noqa: BLE001
    cache = f"{type(exc).__name__}"
  row = (stage, {k: v / 2**30 for k, v in parts.items()}, cache)
  _HBM_ROWS.append(row)
  bits = "  ".join(f"{k} {v:.2f}GiB" for k, v in row[1].items())
  verbose(f"  [hbm] {stage:<14} {bits}  | {cache}", flush=True)



def _decode_tile_rows(vae, zc, ys, yl, xs, xl, r0, r1, tile_batch=1):
  """Decodes spatial tile rows `[r0, r1)`, optionally batching `tile_batch` tiles."""
  import torch
  ratio = vae.spatial_compression_ratio
  tb = max(1, int(tile_batch))
  num_rows = r1 - r0
  num_cols = len(xs)
  total = num_rows * num_cols
  eff_tb = tb if total >= tb else total
  can_batch = (
      tb > 1
      and total > 0
      and eff_tb > 1
      and (total % eff_tb == 0)
      and len(set(yl)) == 1
      and len(set(xl)) == 1
  )
  if not can_batch:
    return [
        [vae.decoder(vae.post_quant_conv(
            zc[..., ys[r] // ratio:(ys[r] + yl[r]) // ratio,
                    xs[c] // ratio:(xs[c] + xl[c]) // ratio]))
         for c in range(num_cols)]
        for r in range(r0, r1)
    ]
  flat_in = [
      zc[..., ys[r] // ratio:(ys[r] + yl[r]) // ratio,
              xs[c] // ratio:(xs[c] + xl[c]) // ratio]
      for r in range(r0, r1)
      for c in range(num_cols)
  ]
  flat_out = []
  for start in range(0, total, eff_tb):
    batch_in = torch.cat(flat_in[start:start + eff_tb], dim=0)
    batch_out = vae.decoder(vae.post_quant_conv(batch_in))
    flat_out.extend(batch_out.split(1, dim=0))
  return [flat_out[i * num_cols:(i + 1) * num_cols] for i in range(num_rows)]


def _shard_encode(vae, verbose=print):
  """Bit-exact tile-parallel VAE encode over TPU ICI `all_gather`."""
  import torch
  import torch.distributed as dist
  from diffusers_tpu.backends.tp_h3 import init_parallel

  rank = int(os.environ.get("RANK", 0))
  world = int(os.environ.get("WORLD_SIZE", 1))
  dev_group = getattr(init_parallel, "device_group", None)
  if world <= 1 or dev_group is None:
    return
  orig_encode_clip = vae._encode_clip

  def _encode_clip(x):
    if not vae.use_tiling or not dist.is_initialized():
      return orig_encode_clip(x)
    height, width = x.shape[-2], x.shape[-1]
    ys, yl, yo = vae._split_tiles(
        height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xs, xl, xo = vae._split_tiles(
        width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    num_y, num_x = len(ys), len(xs)
    total_tiles = num_y * num_x
    if len(set(yl)) != 1 or len(set(xl)) != 1 or total_tiles < world:
      return orig_encode_clip(x)
    slots_per_rank = (total_tiles + world - 1) // world
    local_tiles = []
    for slot_k in range(slots_per_rank):
      flat_idx = rank + slot_k * world
      if flat_idx < total_tiles:
        i_idx, j_idx = divmod(flat_idx, num_x)
        tile = x[..., ys[i_idx]:ys[i_idx] + yl[i_idx],
                 xs[j_idx]:xs[j_idx] + xl[j_idx]]
        local_tiles.append(vae.quant_conv(vae.encoder(tile)))
      else:
        local_tiles.append(torch.zeros_like(local_tiles[0]))
    local_buf = torch.stack(local_tiles, dim=0).contiguous()
    gathered = torch.empty(
        (world * slots_per_rank, *local_buf.shape[1:]),
        device=local_buf.device, dtype=local_buf.dtype)
    dist.all_gather_into_tensor(gathered, local_buf, group=dev_group)
    rows = []
    for i_idx in range(num_y):
      row = []
      for j_idx in range(num_x):
        flat_idx = i_idx * num_x + j_idx
        owner = flat_idx % world
        slot_k = flat_idx // world
        row.append(gathered[owner * slots_per_rank + slot_k])
      rows.append(row)
    ratio = vae.spatial_compression_ratio
    return vae._stitch_tiles(
        rows, [ov // ratio for ov in yo], [ov // ratio for ov in xo])

  vae._encode_clip = _encode_clip
  verbose(f"  [shard-encode] rank {rank}/{world}, tiled VAE encode over ICI", flush=True)


def _shard_decode(vae, verbose=print):
  """Split the VAE decode's chunks across ranks and reassemble on the host.

  Same loop as `_host_decode`, except each rank decodes chunks with
  `i % world == rank` and receives the rest; the blend/trim arithmetic is
  unchanged, so output is bit-identical. Each `_decode_clip` slice carries
  its own `token_overlap` and blending happens afterwards on the host, so
  no tensor sharding or device collective is needed (results go over a
  host gloo group, ~80 MB per chunk).
  """
  import os

  import torch
  import torch.distributed as dist

  from diffusers_tpu.backends.tp_h3 import init_parallel_2d

  p2d = init_parallel_2d()
  global_rank = p2d["rank"]
  global_world = p2d["world"]
  rank = p2d["tp_rank"]
  world = p2d["tp_size"]
  if world == 1:
    verbose("  [shard-decode] single rank; not splitting", flush=True)
    return
  # Results are gathered on the host via per-host /dev/shm; on multi-host
  # (dp=2 x tp=8), each host splits all chunks across its 8 local TP ranks so
  # host-0's /dev/shm holds every chunk for global rank 0 to assemble, while
  # the global gloo barrier keeps all ranks synchronized across hosts.
  group = dist.new_group(backend="gloo")
  original = vae._decode

  def _decode(z):
    # `DT_RANK_STAMPS=1`: log host timestamps at a few points per rank,
    # without synchronizing, to locate straggler ranks.
    _st = os.environ.get("DT_RANK_STAMPS") == "1"
    _t_in = time.perf_counter()
    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    temporal_ratio = vae.temporal_compression_ratio
    chunk_num_frames = tokens_chunk_size * temporal_ratio

    num_tokens = z.shape[2] + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = ((num_tokens + pad_tokens) // tokens_chunk_size
                  - int(token_drop > 0))
    if pad_tokens > 0:
      z = torch.cat(
          [z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    # Step 1: decode this rank's chunks into a list of (chunk, j, tensor).
    mine: list = []
    import numpy as np
    _tm = os.environ.get("DT_DECODE_TIMING") == "1"
    _opt1 = True
    _tail_split = (
        _opt1
        and vae.use_tiling
        and (num_chunks % world) != 0
        and (world % (num_chunks % world)) == 0
    )
    got = {}
    _u8_params = getattr(vae, "_dt_uint8_out", None)
    if _u8_params is not None and os.environ.get("DT_VAE_COMPILE_UINT8", "1") == "1":
      _u8_fn = getattr(vae, "_dt_compiled_u8", None)
      if _u8_fn is None:
        try:
          def _u8_raw(x, p_mean, p_std):
            return (
                (x.float() * p_std + p_mean)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 4, 1)
                .contiguous()
            )
          _u8_fn = torch.compile(_u8_raw, backend="tpu", dynamic=False)
          vae._dt_compiled_u8 = _u8_fn
        except Exception:  # noqa: BLE001
          _u8_fn = False
          vae._dt_compiled_u8 = False
    else:
      _u8_fn = False

    if _opt1:
      run_id = getattr(_decode, "_calls", 0)
      _decode._calls = run_id + 1
      base = f"/dev/shm/h3_decode/r{run_id}"
      os.makedirs(base, exist_ok=True)

    def _emit_clip(i, clip):
      nonlocal _u8_fn
      for j in range(int(token_drop > 0) + 1):
        frame_start = j * chunk_num_frames
        chunk = clip[:, :, frame_start:frame_start + chunk_num_frames]
        c = chunk[:, :, vae.frame_pre_padding:]
        if _u8_params is not None:
          p_mean, p_std = _u8_params
          if callable(_u8_fn):
            try:
              c = _u8_fn(c, p_mean, p_std)
            except Exception:  # noqa: BLE001
              _u8_fn = False
              vae._dt_compiled_u8 = False
              c = (
                  (c.float() * p_std + p_mean)
                  .clamp(0.0, 1.0)
                  .mul(255.0)
                  .round()
                  .to(torch.uint8)
                  .permute(0, 2, 3, 4, 1)
                  .contiguous()
              )
          else:
            c = (
                (c.float() * p_std + p_mean)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 4, 1)
                .contiguous()
            )
        t = c.to("cpu")
        if _opt1 and rank0_only and global_rank == 0:
          got[(i, j)] = t
        elif _opt1:
          mine.append((i, j, None))
          a = t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
          tmp = f"{base}/{i}_{j}.{t.dtype}.tmp.npy"
          np.save(tmp, a)
          os.replace(tmp, f"{base}/{i}_{j}.{t.dtype}.npy")
        else:
          mine.append((i, j, t))

    rem = (num_chunks % world) if _tail_split else 0
    full_chunks = num_chunks - rem
    todo = [i for i in range(full_chunks) if i % world == rank]
    eff_tb = max(1, int(os.environ.get("DT_VAE_TILE_BATCH", "7")))
    clips = []
    for i in todo:
      _t0 = time.perf_counter()
      zc_full = z[:, :, i * tokens_chunk_size:
                  i * tokens_chunk_size + tokens_chunk_size + vae.token_overlap]
      if eff_tb > 1 and vae.use_tiling:
        ratio = vae.spatial_compression_ratio
        height, width = zc_full.shape[-2] * ratio, zc_full.shape[-1] * ratio
        ys, yl, yo = vae._split_tiles(height, vae.tile_sample_min_height,
                                      vae.tile_sample_min_overlap_height)
        xs, xl, xo = vae._split_tiles(width, vae.tile_sample_min_width,
                                      vae.tile_sample_min_overlap_width)
        rows = _decode_tile_rows(vae, zc_full, ys, yl, xs, xl, 0, len(ys),
                                 tile_batch=eff_tb)
        clip = vae._stitch_tiles(rows, yo, xo)
        del rows
      else:
        clip = vae._decode_clip(zc_full)
      if _tm:
        _t1 = time.perf_counter()
        torch.accelerator.synchronize()
        verbose(f"  [dec-time] rank {global_rank} chunk {i}: dispatch {_t1 - _t0:.1f}s, "
                f"done {time.perf_counter() - _t0:.1f}s", flush=True)
      if _opt1:
        _emit_clip(i, clip)
        del clip
      else:
        clips.append(clip)

    if _tail_split:
      ways = world // rem
      i_tail = full_chunks + (rank % rem)
      part_idx = rank // rem
      _t0 = time.perf_counter()
      zc = z[:, :, i_tail * tokens_chunk_size:
             i_tail * tokens_chunk_size + tokens_chunk_size + vae.token_overlap]
      ratio = vae.spatial_compression_ratio
      height, width = zc.shape[-2] * ratio, zc.shape[-1] * ratio
      ys, yl, yo = vae._split_tiles(height, vae.tile_sample_min_height,
                                    vae.tile_sample_min_overlap_height)
      xs, xl, xo = vae._split_tiles(width, vae.tile_sample_min_width,
                                    vae.tile_sample_min_overlap_width)
      nrows = len(ys)
      # More parts than tile rows would hand part 0 nothing; ranks past
      # the last part sit this chunk out.
      ways = min(ways, nrows)
      r0 = (part_idx * nrows) // ways if part_idx < ways else 0
      r1 = ((part_idx + 1) * nrows) // ways if part_idx < ways else 0
      sub_rows = _decode_tile_rows(
          vae, zc, ys, yl, xs, xl, r0, r1, tile_batch=eff_tb)
      from diffusers_tpu.backends.tp_h3 import init_parallel as _ip_tail
      _dev_group = getattr(_ip_tail, "device_group", None)
      can_ici_tail = (
          os.environ.get("DT_VAE_ICI_TAIL_SPLIT", "1") == "1"
          and _dev_group is not None
          and global_world == world
          and dist.is_initialized()
          and (nrows % ways) == 0
          and (world == rem * ways)
          and len(set(yl)) == 1
          and len(set(xl)) == 1
          and bool(sub_rows)
          and bool(sub_rows[0])
      )
      if can_ici_tail:
        rows_per_part = nrows // ways
        num_cols = len(xs)
        tiles_per_rank = rows_per_part * num_cols
        local_buf = torch.stack(
            [t for row in sub_rows for t in row], dim=0).contiguous()
        gathered = torch.empty(
            (world * tiles_per_rank, *local_buf.shape[1:]),
            device=local_buf.device, dtype=local_buf.dtype)
        dist.all_gather_into_tensor(gathered, local_buf, group=_dev_group)
        if part_idx == 0:
          all_rows = list(sub_rows)
          for p in range(1, ways):
            peer_rank = p * rem + (rank % rem)
            peer_base = peer_rank * tiles_per_rank
            for r_off in range(rows_per_part):
              all_rows.append([
                  gathered[peer_base + r_off * num_cols + c_idx]
                  for c_idx in range(num_cols)
              ])
          clip = vae._stitch_tiles(all_rows, yo, xo)
          if _tm:
            torch.accelerator.synchronize()
            verbose(f"  [dec-time] rank {global_rank} tail-chunk {i_tail} ICI-stitched "
                    f"(1/{ways} tiles): done {time.perf_counter() - _t0:.1f}s", flush=True)
          _emit_clip(i_tail, clip)
          del clip, all_rows
        del gathered, local_buf, sub_rows
      elif part_idx > 0:
        for r_off, row in enumerate(sub_rows):
          r_idx = r0 + r_off
          for c_idx, t_gpu in enumerate(row):
            t_cpu = t_gpu.to("cpu")
            dt_str = str(t_cpu.dtype)
            arr = t_cpu.view(torch.int16).numpy() if t_cpu.dtype == torch.bfloat16 else t_cpu.numpy()
            t_tmp = f"{base}/tail_{i_tail}_{r_idx}_{c_idx}.{dt_str}.tmp.npy"
            t_fin = f"{base}/tail_{i_tail}_{r_idx}_{c_idx}.{dt_str}.npy"
            np.save(t_tmp, arr)
            os.replace(t_tmp, t_fin)
        del sub_rows
        if _tm:
          verbose(f"  [dec-time] rank {global_rank} tail-chunk {i_tail} part {part_idx}/{ways}: "
                  f"done {time.perf_counter() - _t0:.1f}s", flush=True)
      else:
        all_rows = list(sub_rows)
        dt_str = str(sub_rows[0][0].dtype)
        for p in range(1, ways):
          p_r0 = (p * nrows) // ways
          p_r1 = ((p + 1) * nrows) // ways
          for r_idx in range(p_r0, p_r1):
            row_list = []
            for c_idx in range(len(xs)):
              t_fin = f"{base}/tail_{i_tail}_{r_idx}_{c_idx}.{dt_str}.npy"
              waited = time.perf_counter()
              while not os.path.exists(t_fin):
                # A rank that died would otherwise leave rank 0 waiting
                # here forever, with nothing in the log.
                if time.perf_counter() - waited > 600:
                  raise RuntimeError(f"tail tile {t_fin} never arrived")
                time.sleep(0.001)
              loaded = torch.from_numpy(np.load(t_fin))
              if dt_str == "torch.bfloat16":
                loaded = loaded.view(torch.bfloat16)
              row_list.append(loaded.to(z.device))
              try:
                os.remove(t_fin)
              except FileNotFoundError:
                pass
            all_rows.append(row_list)
        clip = vae._stitch_tiles(all_rows, yo, xo)
        if _tm:
          torch.accelerator.synchronize()
          verbose(f"  [dec-time] rank {global_rank} tail-chunk {i_tail} stitched (1/{ways} tiles): "
                  f"done {time.perf_counter() - _t0:.1f}s", flush=True)
        _emit_clip(i_tail, clip)
        del clip, all_rows, sub_rows

    _on_tpu_done = getattr(vae, "_dt_on_tpu_done", None)
    if _on_tpu_done is not None:
      _on_tpu_done()

    _t2 = time.perf_counter()
    if os.environ.get("DT_DECODE_TIMING") == "1":
      verbose(f"  [dec-time] rank {global_rank} to host {time.perf_counter() - _t2:.1f}s",
              flush=True)
    _t_cpu = time.perf_counter()

    # Step 2: every rank receives all chunks and assembles the clip itself.
    # Gathering only to rank 0 is faster but makes the ranks' workloads
    # diverge, and the next request then hangs; identical work on every
    # rank rules that out. Assembly is host CPU work.
    _t3 = time.perf_counter()
    # Exchange via /dev/shm instead of gloo's all_gather_object, which
    # pickles ~1 GB per rank over TCP loopback (7.5-14 s per rank, slower
    # than the decode itself). Every rank still reads everything.
    import numpy as np
    dist.barrier(group=group)
    if assemble:
      from concurrent.futures import ThreadPoolExecutor
      names = [n for n in os.listdir(base)
               if n.endswith(".npy") and ".tmp." not in n and not n.startswith("tail_")]
      def _load_one(name):
        ij, dt = name[:-4].split(".", 1)
        i, j = (int(x) for x in ij.split("_"))
        t = torch.from_numpy(np.load(f"{base}/{name}"))
        if dt == "torch.bfloat16":
          t = t.view(torch.bfloat16)
        return (i, j), t
      with ThreadPoolExecutor(max_workers=8) as ex:
        for k_ij, t_val in ex.map(_load_one, names):
          got[k_ij] = t_val
    dist.barrier(group=group)          # delete only after everyone has read
    # Each rank deletes its own files, so no single rank lags into the
    # next request. The directory itself is kept for reuse.
    for i, j, _ in mine:
      for dt_cand in ("torch.bfloat16", "torch.float32", "torch.float16", "torch.uint8"):
        try:
          os.remove(f"{base}/{i}_{j}.{dt_cand}.npy")
        except FileNotFoundError:
          pass
    if os.environ.get("DT_DECODE_TIMING") == "1":
      verbose(f"  [dec-time] rank {global_rank} gather {time.perf_counter() - _t3:.1f}s",
              flush=True)
    if _st:
      _t_out = time.perf_counter()
      verbose(f"  [stamp] rank {global_rank} decode start {_t_in % 10000:.1f} "
              f"decoded+to host {_t_cpu % 10000:.1f} gathered {_t_out % 10000:.1f}",
              flush=True)

    _t_blend = time.perf_counter()
    if not assemble:
      # Rank 0 alone assembles the clip; the others hand back zero frames
      # and wait for it at the end of the decode step (`decode_done`).
      if _u8_params is not None:
        return torch.zeros(1, 0, z.shape[-2] * vae.spatial_compression_ratio,
                           z.shape[-1] * vae.spatial_compression_ratio, 3,
                           dtype=torch.uint8, device="cpu")
      return torch.zeros(1, 3, 0, z.shape[-2] * vae.spatial_compression_ratio,
                         z.shape[-1] * vae.spatial_compression_ratio, device="cpu")
    threads = torch.get_num_threads()
    if rank0_only:
      # torchrun pins every rank to one thread; with the other ranks idle,
      # rank 0 can use the host.
      torch.set_num_threads(32)

    def _blend_uint8(a, b, blend_extent):
      be = min(a.shape[1], b.shape[1], blend_extent)
      pos = torch.arange(be, dtype=torch.float32, device="cpu").view(1, be, 1, 1, 1)
      wb = pos / be
      wa = 1.0 - wb
      blended = (
          a[:, -be:].float() * wa + b[:, :be].float() * wb
      ).round().clamp(0.0, 255.0).to(torch.uint8)
      if be == b.shape[1]:
        return blended
      return torch.cat([blended, b[:, be:]], dim=1)

    # Step 3: blend and trim exactly as `_host_decode` does, in order.
    decoded_chunks = []
    overlap = None
    for i in range(num_chunks):
      for j in range(int(token_drop > 0) + 1):
        chunk = got[(i, j)]
        if j == 0:
          if overlap is not None:
            chunk = (
                _blend_uint8(overlap, chunk, vae.frame_overlap)
                if _u8_params is not None
                else vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
            )
          decoded_chunks.append(chunk)
        else:
          overlap = chunk
    if overlap is not None:
      decoded_chunks.append(overlap)

    dec = torch.cat(decoded_chunks, dim=1 if _u8_params is not None else 2)
    if pad_tokens > 0:
      intra_tail = vae.config.clip_length % temporal_ratio
      before = z.shape[2] - pad_tokens
      pad_frames = sum(
          intra_tail if intra_tail and (before + k) % tokens_chunk_size == 0
          else temporal_ratio
          for k in range(pad_tokens))
      dec = dec[:, :-pad_frames] if _u8_params is not None else dec[:, :, :-pad_frames]
    if os.environ.get("DT_DECODE_TIMING") == "1":
      verbose(f"  [dec-time] rank {global_rank} blend {time.perf_counter() - _t_blend:.1f}s", flush=True)
    torch.set_num_threads(threads)
    if host_post:
      return dec
    return dec.to(z.device)

  # The clip is assembled on the host; sending it back to the chip for the
  # postprocessing and then out again cost 3-6 s at 768p/345 on v7x-8.
  host_post = True
  # Only rank 0, the rank that writes the clip, reads the chunks and
  # assembles it, with more host threads; the others wait at a barrier at
  # the end of the decode step, which keeps the ranks in step for the next
  # request (nothing after the decode touches the chip). 768p/345 decode
  # 9.0 -> 6.0 s on v7x-8.
  rank0_only = host_post
  assemble = not rank0_only or global_rank == 0
  if host_post:
    def decode_done():
      if rank0_only:
        torch.set_num_threads(1)
        dist.barrier(group=group)
    _postprocess_where_decoded(decode_done)
  vae._decode = _decode
  verbose(f"  [shard-decode] rank {global_rank}/{global_world} (tp {rank}/{world}), chunks split across local ranks", flush=True)


_OVERLAPPED_AUDIO: dict = {}


def _postprocess_where_decoded(done=lambda: None):
  """Run the video decode step's postprocessing on the decoder output's device.

  Same arithmetic as `MiniMaxH3VideoDecodeStep.__call__`; only the pixel
  mean/std are placed next to the decoded video instead of on the
  execution device, so a decode that returns a host tensor stays there.
  When `DT_OVERLAP_AUDIO_DECODE=1`, dispatches Stage 3 `audio_vae.decode`
  asynchronously on TPU right after video TPU decode finishes (bit-exact).
  """
  import torch
  from diffusers.modular_pipelines.minimax_h3.decoders import (
      MiniMaxH3AudioDecodeStep,
      MiniMaxH3VideoDecodeStep,
  )

  @torch.no_grad()
  def __call__(self, components, state):
    block_state = self.get_block_state(state)
    device = components._execution_device
    if block_state.output_type not in ("pil", "np", "pt"):
      raise ValueError(f"`output_type` must be one of 'pil', 'np' or 'pt', got {block_state.output_type!r}")
    _vae_dtype = next(components.vae.parameters()).dtype
    latents_mean = torch.tensor(components.vae.config.latents_mean, device=device, dtype=_vae_dtype).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(components.vae.config.latents_std, device=device, dtype=_vae_dtype).view(1, -1, 1, 1, 1)
    latents = (block_state.latents.to(_vae_dtype) * latents_std + latents_mean)
    _OVERLAPPED_AUDIO.clear()
    _audio_latents = (
        state.get("audio_latents")
        if os.environ.get("DT_OVERLAP_AUDIO_DECODE", "1") == "1"
        and getattr(components, "audio_vae", None) is not None
        and getattr(next(components.audio_vae.parameters(), None), "device", None) is not None
        and next(components.audio_vae.parameters()).device.type == "tpu"
        else None
    )
    if _audio_latents is not None:
      def _launch_audio(_comp=components, _alat=_audio_latents, _dev=device):
        a_mean = torch.tensor(
            _comp.audio_vae.config.latents_mean, device=_dev).view(1, -1, 1)
        a_std = torch.tensor(
            _comp.audio_vae.config.latents_std, device=_dev).view(1, -1, 1)
        a_in = _alat * a_std + a_mean
        _dec_fn = getattr(_comp.audio_vae, "_dt_compiled_decode", None)
        if _dec_fn is None and os.environ.get("DT_COMPILE_AUDIO_VAE", "1") == "1":
          try:
            _comp.audio_vae.requires_grad_(False)
            _dec_fn = torch.compile(
                lambda x: _comp.audio_vae.decode(x, return_dict=False)[0],
                backend="tpu", dynamic=False,
            )
            _comp.audio_vae._dt_compiled_decode = _dec_fn
          except Exception:  # noqa: BLE001
            _dec_fn = False
            _comp.audio_vae._dt_compiled_decode = _dec_fn
        if callable(_dec_fn):
          try:
            a_out = _dec_fn(a_in)
          except Exception:  # noqa: BLE001
            _comp.audio_vae._dt_compiled_decode = False
            a_out = _comp.audio_vae.decode(a_in, return_dict=False)[0]
        else:
          a_out = _comp.audio_vae.decode(a_in, return_dict=False)[0]
        _OVERLAPPED_AUDIO["val"] = a_out.float().permute(1, 0, 2)
      components.vae._dt_on_tpu_done = _launch_audio
    _u8_on = (
        os.environ.get("DT_VAE_TPU_UINT8", "1") == "1"
        and block_state.output_type == "np"
        and not getattr(getattr(components.video_processor, "config", None), "do_normalize", False)
    )
    if _u8_on:
      components.vae._dt_uint8_out = (
          torch.tensor(components.pixel_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1),
          torch.tensor(components.pixel_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1),
      )
    try:
      video = components.vae.decode(latents, return_dict=False)[0]
    finally:
      components.vae._dt_on_tpu_done = None
      components.vae._dt_uint8_out = None
    t0 = time.perf_counter()
    if (block_state.output_type == "np"
        and video.device.type == "cpu"
        and video.dtype == torch.uint8):
      t1 = time.perf_counter()
      block_state.videos = video.numpy()
    elif (block_state.output_type == "np"
        and video.device.type == "cpu"
        and not getattr(getattr(components.video_processor, "config", None), "do_normalize", False)):
      if video.numel() == 0:
        import numpy as np
        t1 = time.perf_counter()
        block_state.videos = np.zeros(
            (video.shape[0], 0, video.shape[3], video.shape[4], video.shape[1]),
            dtype=np.float32)
      else:
        video = video.permute(0, 2, 3, 4, 1).contiguous().float()
        pixel_mean = torch.tensor(
            components.pixel_mean, device=video.device, dtype=torch.float32
        ).view(1, 1, 1, 1, -1)
        pixel_std = torch.tensor(
            components.pixel_std, device=video.device, dtype=torch.float32
        ).view(1, 1, 1, 1, -1)
        video.mul_(pixel_std).add_(pixel_mean).clamp_(0, 1)
        t1 = time.perf_counter()
        block_state.videos = video.numpy()
    else:
      pixel_mean = torch.tensor(components.pixel_mean, device=video.device).view(1, -1, 1, 1, 1)
      pixel_std = torch.tensor(components.pixel_std, device=video.device).view(1, -1, 1, 1, 1)
      video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
      t1 = time.perf_counter()
      block_state.videos = components.video_processor.postprocess_video(video, output_type=block_state.output_type)
    if os.environ.get("DT_DECODE_TIMING") == "1":
      print(f"  [dec-time] rank {os.environ.get('RANK', 0)} postprocess {t1 - t0:.1f}s"
            f" to {block_state.output_type} {time.perf_counter() - t1:.1f}s"
            f" ({video.device}, {torch.get_num_threads()} threads)", flush=True)
    done()
    self.set_block_state(state, block_state)
    return components, state

  MiniMaxH3VideoDecodeStep.__call__ = __call__

  _orig_audio_call = getattr(MiniMaxH3AudioDecodeStep, "_dt_orig_call", None)
  if _orig_audio_call is None:
    _orig_audio_call = MiniMaxH3AudioDecodeStep.__call__
    MiniMaxH3AudioDecodeStep._dt_orig_call = _orig_audio_call

    @torch.no_grad()
    def _audio_call(self, components, state):
      prefetched = _OVERLAPPED_AUDIO.pop("val", None)
      if prefetched is not None:
        block_state = self.get_block_state(state)
        block_state.audio = prefetched
        block_state.sampling_rate = components.audio_sampling_rate
        self.set_block_state(state, block_state)
        return components, state
      return _orig_audio_call(self, components, state)

    MiniMaxH3AudioDecodeStep.__call__ = _audio_call


def _host_decode(vae):
  """Keeps `_decode`'s per-chunk results on the host instead of the chip.

  `AutoencoderKLMiniMaxH3._decode` accumulates every decoded chunk in
  `decoded_chunks` and `torch.cat`s at the end, so the whole clip is
  resident before anything leaves -- 1.7 GB at 480p/362, several of
  them live at once, and one chip runs out.

  Slicing the latents from outside (`--vae-clip`) is lossy because it
  duplicates this method's own chunking (overlapping, cross-faded chunks
  with leading pads). Instead this is `_decode`'s own loop with one
  change: each chunk moves to the host as it is produced and the concat
  happens there. The arithmetic is untouched.
  """
  import torch

  original = vae._decode

  def _decode(z):
    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    temporal_ratio = vae.temporal_compression_ratio
    chunk_num_frames = tokens_chunk_size * temporal_ratio

    num_tokens = z.shape[2] + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = ((num_tokens + pad_tokens) // tokens_chunk_size
                  - int(token_drop > 0))
    if pad_tokens > 0:
      z = torch.cat(
          [z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    decoded_chunks = []
    overlap = None
    for i in range(num_chunks):
      start = i * tokens_chunk_size
      clip = vae._decode_clip(
          z[:, :, start:start + tokens_chunk_size + vae.token_overlap])
      for j in range(int(token_drop > 0) + 1):
        frame_start = j * chunk_num_frames
        chunk = clip[:, :, frame_start:frame_start + chunk_num_frames]
        chunk = chunk[:, :, vae.frame_pre_padding:].to("cpu")
        if j == 0:
          if overlap is not None:
            chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
          decoded_chunks.append(chunk)
        else:
          overlap = chunk
      del clip
    if overlap is not None:
      decoded_chunks.append(overlap)

    dec = torch.cat(decoded_chunks, dim=2)
    if pad_tokens > 0:
      intra_tail = vae.config.clip_length % temporal_ratio
      before = z.shape[2] - pad_tokens
      pad_frames = sum(
          intra_tail if intra_tail and (before + k) % tokens_chunk_size == 0
          else temporal_ratio
          for k in range(pad_tokens))
      dec = dec[:, :, :-pad_frames]
    return dec.to(z.device)

  vae._decode = _decode
  del original


def _decode_to_host(vae):
  """Hands the decoder's output to the host as it comes out."""
  import functools

  import torch

  inner = vae.decode

  @functools.wraps(inner)
  def decode(*a, **kw):
    out = inner(*a, **kw)
    sample = getattr(out, "sample", None)
    if torch.is_tensor(sample):
      out.sample = sample.to("cpu")
      return out
    return out.to("cpu") if torch.is_tensor(out) else out

  vae.decode = decode


def _tensor_attrs_to_device(obj, dev):
  """Moves an object's tensor attributes to the chip, in place.

  Schedulers are not modules, so `.to()` does not exist and the tensors
  are ordinary attributes. They are also rebuilt by `set_timesteps`, so
  this is wrapped around that call rather than done once.
  """
  import torch

  if obj is None:
    return
  for attr, value in list(vars(obj).items()):
    if torch.is_tensor(value) and value.device.type != "tpu":
      setattr(obj, attr, value.to(dev))
  inner = getattr(obj, "set_timesteps", None)
  if inner is not None and not getattr(obj, "_tpu_wrapped", False):
    import functools

    @functools.wraps(inner)
    def set_timesteps(*a, **kw):
      out = inner(*a, **kw)
      for attr, value in list(vars(obj).items()):
        if torch.is_tensor(value) and value.device.type != "tpu":
          setattr(obj, attr, value.to(dev))
      return out

    obj.set_timesteps = set_timesteps
    obj._tpu_wrapped = True


def _generate(pipe, args, reference):
  import torch

  kwargs = dict(
      prompt=args.prompt,
      height=args.height,
      width=args.width,
      num_frames=args.num_frames,
      num_inference_steps=args.steps,
      generator=torch.Generator(device="cpu").manual_seed(args.seed),
      output=["videos", "audio", "sampling_rate"],
  )
  # Request numpy output rather than PIL: converting hundreds of large
  # frames to PIL on every rank contends for host memory bandwidth and
  # slows ranks down. `_write` converts to uint8 with the same formula as
  # `numpy_to_pil`, so written frames are byte-identical.
  kwargs["output_type"] = "np"
  if reference is not None:
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

    # The pipeline input is `references` (plural, a list).
    kwargs["references"] = [MiniMaxH3ImageReference.from_file(args.reference)]
  return pipe(**kwargs)


def _write(result, args):
  import numpy as np

  frames = result.get("videos") if hasattr(result, "get") else None
  if frames is None:
    print("no frames on the result; nothing written", flush=True)
    return
  if os.environ.get("RANK", "0") != "0":
    return    # every rank holds the frames; eight writers would race on one file
  path = os.path.join(args.out, f"h3_{args.tag}_frames.npy")
  arr = np.asarray(frames[0])
  if arr.dtype != np.uint8:
    # output_type="np" yields floats in [0, 1]; same formula as `numpy_to_pil`.
    arr = (arr * 255).round().astype("uint8")
  tmp = path[:-len(".npy")] + ".tmp.npy"
  np.save(tmp, arr)
  os.replace(tmp, path)
  print(f"wrote {path}", flush=True)
  # The soundtrack too (`(1, 2, samples)` float, at `result["sampling_rate"]`):
  # until 11-22 only the frames were written, so every review mp4 was silent.
  audio = result.get("audio") if hasattr(result, "get") else None
  if audio is not None:
    a = audio[0] if getattr(audio, "ndim", 0) == 3 else audio
    a = np.asarray(a.float().cpu() if hasattr(a, "float") else a, dtype=np.float32)
    apath = os.path.join(args.out, f"h3_{args.tag}_audio.npy")
    np.save(apath[:-len(".npy")] + ".tmp.npy", a)
    os.replace(apath[:-len(".npy")] + ".tmp.npy", apath)
    print(f"wrote {apath} {a.shape} @ {result.get('sampling_rate')} Hz", flush=True)


if __name__ == "__main__":
  main()
  if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    from diffusers_tpu.backends import tt_common
    tt_common.finalize_tpu_dist()
