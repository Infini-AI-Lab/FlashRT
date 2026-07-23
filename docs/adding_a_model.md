# Adding a new model

Models live in the shared runtime so any application pipeline can use
them. Adding one touches up to four places, depending on how much of the
existing machinery it can reuse.

## 1. Model implementation — `flashrt/models/`

Add the module under the matching component directory:

- `flashrt/models/dit/<model>.py` — diffusion transformers
- `flashrt/models/vae/<model>.py` — VAEs
- `flashrt/models/encoders/<model>.py` — text/audio encoders

Follow any sibling file in the same directory as a full example: an
`nn.Module` whose forward exposes what the runner needs
(KV-cache windows, rope offsets, conditioning inputs), built on the
shared layers under `flashrt/layers/` (attention backends, rope,
normalization, quantization) and the kernels in `flashrt_kernels`.

The registry (`flashrt/models/registry.py`, adapted from vLLM's)
auto-discovers model classes by walking `flashrt/models/`, keyed by the
class name that appears in the checkpoint's `config.json`. Name your
class exactly as the checkpoint names its architecture and discovery is
automatic; the explicit tables at the top of `registry.py` exist for
models whose checkpoint naming needs remapping.

## 2. Architecture config — `flashrt/configs/models/`

Add a config preset under `flashrt/configs/models/{dits,vaes,encoders}/`
subclassing the base `ArchConfig`/`ModelConfig` split
(`flashrt/configs/models/base.py`): `ArchConfig` carries the fields fixed
by the checkpoint's `config.json` (including the
`stacked_params_mapping` from checkpoint weight names to fused module
names), while the `ModelConfig` wrapper carries FlashRT-specific knobs.

## 3. Loading

`flashrt/models/loader/component_loader.py` loads components from
diffusers/transformers-style checkpoint directories (safetensors plus
`config.json`) through the registry, applying the param-name mapping
from the arch config. Models that follow that layout need no loader
changes; anything unusual (sharded custom formats, fused weights) gets a
targeted hook here.

## 4. Runner wiring — `flashrt/runner/`

Runners wrap a model class for pipeline use: construction from an
`RTConfig`, attention-backend selection, KV-cache allocation
(`flashrt/memory/`), and optional CUDA-graph capture. If the new model
matches an existing runner's shape (DiT-like, VAE-like, encoder-like),
point the runner at it via config; otherwise add a runner following
`flashrt/runner/dit_runner.py`.

## Using it from an application

An application selects models by name and path in its `config.yaml`
(`model_name`, `transformer_path`, `vae_name`, `vae_path`, ...), which
load into `flashrt.rt_config.RTConfig`. If the new model needs a
config field that does not exist yet, add it to `RTConfig` with a
sensible default so existing applications are unaffected.

Engine-served models (LLMs behind vLLM, omni models behind vLLM-Omni)
skip all of the above: the pipeline embeds the engine directly and
treats it as a black box; see the reference pipelines that already do
this for the pattern.
