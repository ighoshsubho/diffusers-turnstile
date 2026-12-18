# Turnstile Guidance

Training-free Bayesian arrow-of-time contrastive guidance for video flow-matching models in Diffusers.

<table>
  <tr>
    <th align="center">Explicit reverse prompt (Wan 2.2 pours forward anyway)</th>
    <th align="center">Turnstile Guidance (<code>s = -1.5</code>, normal forward prompt)</th>
  </tr>
  <tr>
    <td><video src="assets/reverse_coffee_base.mp4" controls autoplay loop muted playsinline width="100%"></video></td>
    <td><video src="assets/coffee_s_neg1p5.mp4" controls autoplay loop muted playsinline width="100%"></video></td>
  </tr>
</table>

Asking a video model to reverse gravity in the prompt rarely works because forward physics lives in the velocity field, not the text encoder. Turnstile Guidance contrasts the model's normal forward velocity against its own time-reversed velocity `v_inv = R(v_theta(R(z_t), c, t))` using a normal forward prompt, updating each denoising step with `v_guided = v_fwd + s * (v_fwd - v_inv)`. Positive `s` cancels static shortcuts and sharpens forward physics, `s = -0.5` steers onto time-symmetric loops, `s <= -1.0` inverts time, and turning `s` into a spatial field `S(y, x)` via Wan 2.2's own `attn2` cross-attention lets two objects move in opposite directions of time inside the same shot.

## Setup

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install diffusers transformers accelerate peft ftfy imageio imageio-ffmpeg sentencepiece protobuf safetensors huggingface_hub hf_xet
```

Weights are downloaded automatically from Hugging Face (`Wan-AI/Wan2.2-T2V-A14B-Diffusers` and `lightx2v/Wan2.2-Distill-Loras`).

## Implementation

- `run_turnstile_t2v.py` runs latent-space Turnstile Guidance (`4nfe` CFG on base Wan 2.2 and 2-pass on LightX2V 4-step LoRA) with optional `--pad-causal-slot` to avoid slot-0 causal VAE washout and per-step `||v_fwd - v_inv|| / ||v_fwd||` logging.
- `run_turnstile_hybrid.py` runs pixel-exact `R_pixel` reversal (`VAE.decode -> flip -> VAE.encode`) with symmetric VAE residual cancellation to remove the 4-frame causal-VAE sawtooth stutter and generate smooth `s = -0.5` loops.
- `run_turnstile_spatial.py` hooks Wan 2.2's `attn2` blocks (`15-29`) via `RecordingWanAttnProcessor` to build an automatic spatial mask `S(y, x)` and run forward and inverted objects together in one pass.

## Quick start

```bash
# Single-object sweep on base Wan 2.2
python run_turnstile_t2v.py --mode base --preset coffee --cfg-mode 4nfe --flip-mode all --pad-causal-slot --scales -1.5 -1.0 0.0 0.5 1.0

# Smooth R_pixel reversal and proving-window loops on 4-step LightX2V LoRA
python run_turnstile_hybrid.py --mode lora --preset domino --scales -1.0 -0.5 0.0 0.5

# Spatial Tenet (two objects in opposite directions of time via attn2 cross-attention)
python run_turnstile_spatial.py --preset two_inks --mask-mode cross_attn --s-bg 0.0 --s-obj -1.0
```
