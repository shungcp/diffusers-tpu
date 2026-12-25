"""MiniMax-H3's audio VAE decoder on the chips, for the JAX backend.

The JAX pipeline denoises the audio rows with the video but had no audio
decoder, so its clips were silent. On the chips this runs the plain-JAX
BigVGAN in `audio_decode_jax` (bit-close to diffusers' float32 decode,
105 dB SNR): 0.24 s for 15 s of stereo on one v6e chip, where the same
decode through torchax took 0.53 s and the host CPU 4.9 s.
"""


class AudioDecoder:
  """Rows `(2 * T, 32)` (channel-major, as packed) -> waveform `(2, samples)`."""

  def __init__(self, snapshot, precision="highest", on_cpu=False, devices=None):
    """`on_cpu`: decode with PyTorch on the host, in a background thread.
    For one 16 GB chip, which cannot hold the video decoder and this
    program's 1.8 GB of scratch at once; the host's ~2 s for a 6 s clip
    hides behind the chip's video decode."""
    import functools

    import jax
    import numpy as np
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Audio

    from ...hub import stage_subdir
    from . import audio_decode_jax

    vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        stage_subdir(snapshot, "audio_vae"), torch_dtype=torch.float32,
        local_files_only=True).eval()
    self.sampling_rate = int(vae.config.sampling_rate)
    self.mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1)
    self.std = torch.tensor(vae.config.latents_std).view(1, -1, 1)
    self.channels = int(vae.config.latent_channels)

    class _Decode(torch.nn.Module):
      def __init__(self, v):
        super().__init__()
        self.v = v

      def forward(self, z):
        return self.v.decode(z, return_dict=False)[0]

    module = _Decode(vae)
    self._cpu = None
    if on_cpu:
      import concurrent.futures
      self._cpu = (module, concurrent.futures.ThreadPoolExecutor(1))
      return
    # The two stereo channels are independent batch items: one per local chip
    # when there are two. Always use local addressable devices so multi-host
    # processes never place AudioDecoder on remote devices.
    local_devs = list(jax.local_devices())
    if devices is not None:
      local_set = set(local_devs)
      devs = [d for d in devices if d in local_set][:2] or local_devs[:2]
    else:
      devs = local_devs[:2]
    self._mesh = mesh = jax.sharding.Mesh(np.array(devs), ("b",))
    self._z_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(
        "b" if len(devs) == 2 else None))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    arrays, spec = audio_decode_jax.load_params(vae)
    self._params = jax.device_put(arrays, rep)
    self._run = jax.jit(functools.partial(audio_decode_jax.decode, spec=spec,
                                          precision=precision))

  def start(self, rows):
    """Dispatch the decode of `rows` (numpy `(2 * T, channels)`) without
    waiting, so it can queue behind or beside other device work."""
    import jax
    import numpy as np
    import torch

    t = rows.shape[0] // 2
    z = torch.from_numpy(np.array(rows, np.float32).reshape(2, t, self.channels))
    z = z.permute(0, 2, 1) * self.std + self.mean
    if self._cpu is not None:
      module, pool = self._cpu

      def run_cpu():
        with torch.no_grad():
          return module(z).numpy()
      return pool.submit(run_cpu)
    # Its own mesh: the pipeline's context mesh spans every chip.
    with jax.set_mesh(self._mesh):
      zz = jax.device_put(z.numpy(), self._z_sharding)
      compiled = getattr(self, "_compiled", {}).get(tuple(zz.shape))
      if compiled is not None:
        try:
          return compiled(self._params, z=zz)
        except (TypeError, ValueError):
          pass
      return self._run(self._params, z=zz)

  def precompile(self, t):
    """Compile (only) the decode for `t` latent frames; `start` then calls
    the compiled program. Nothing runs on the chips, so it can overlap a
    request without taking device time."""
    import jax
    import numpy as np
    if self._cpu is not None:
      return
    shape = (2, self.channels, t)
    aval = jax.ShapeDtypeStruct(shape, np.float32, sharding=self._z_sharding)
    with jax.set_mesh(self._mesh):
      compiled = self._run.lower(self._params, z=aval).compile()
    self.__dict__.setdefault("_compiled", {})[shape] = compiled

  def finish(self, out):
    """Float32 numpy `(2, samples)` from what `start` returned."""
    import jax
    import numpy as np
    if self._cpu is not None:
      out = out.result()
    return np.asarray(jax.device_get(out), np.float32)[:, 0]

  def decode(self, rows):
    """`rows`: numpy `(2 * T, channels)`; returns float32 numpy `(2, samples)`."""
    return self.finish(self.start(rows))
