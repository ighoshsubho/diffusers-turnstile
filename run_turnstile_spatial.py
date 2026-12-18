import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline
from diffusers.models.transformers.transformer_wan import WanAttnProcessor, _get_qkv_projections
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from diffusers.utils import export_to_video


BASE_MODEL_ID = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
LORA_REPO_ID = "lightx2v/Wan2.2-Distill-Loras"
HIGH_NOISE_LORA = "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"
LOW_NOISE_LORA = "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"

SPATIAL_PRESETS = {
    "two_inks": {
        "prompt": (
            "Locked tripod camera shot of two clear glass water tanks sitting side by side on a wooden "
            "table under bright studio lighting: on the left side, a drop of cobalt blue ink falls into "
            "the left tank and blooms outward into swirling blue clouds; on the right side, a drop of "
            "crimson red ink falls into the right tank and blooms outward into swirling red clouds."
        ),
        "invert_phrase": "red",
        "forward_phrase": "blue",
    },
    "two_pours": {
        "prompt": (
            "Locked tripod camera shot of two clear glass mugs sitting side by side on a wooden table "
            "under warm window light: on the left side, a black kettle pours dark coffee into the left "
            "mug filling it up; on the right side, a glass pitcher pours bright orange juice into the "
            "right mug filling it up."
        ),
        "invert_phrase": "orange juice",
        "forward_phrase": "coffee",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Spatial Tenet Turnstile Guidance via cross-attention and R_pixel.")
    parser.add_argument("--preset", choices=sorted(SPATIAL_PRESETS.keys()), default="two_inks")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--invert-phrase", type=str, default=None)
    parser.add_argument("--forward-phrase", type=str, default=None)
    parser.add_argument("--mask-mode", choices=["cross_attn", "split_x"], default="cross_attn")
    parser.add_argument("--s-bg", type=float, default=0.0)
    parser.add_argument("--s-obj", type=float, default=-1.0)
    parser.add_argument("--mask-thresh", type=float, default=0.35)
    parser.add_argument("--mask-sharpness", type=float, default=10.0)
    parser.add_argument("--attn-layers", type=int, nargs=2, default=[15, 30])
    parser.add_argument("--sigma-pixel-low", type=float, default=0.05)
    parser.add_argument("--save-baseline", action="store_true", default=True)
    parser.add_argument("--no-baseline", action="store_false", dest="save_baseline")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="outputs/turnstile_spatial")
    parser.add_argument("--prefix", type=str, default=None)
    return parser.parse_args()


def flip_time(x: torch.Tensor) -> torch.Tensor:
    return x.flip(dims=[2])


class WanVAERoundTrip:
    def __init__(self, vae: AutoencoderKLWan):
        self.vae = vae
        self.mean = (
            torch.tensor(vae.config.latents_mean)
            .view(1, vae.config.z_dim, 1, 1, 1)
            .to(device=vae.device, dtype=vae.dtype)
        )
        self.inv_std = (
            1.0
            / torch.tensor(vae.config.latents_std)
            .view(1, vae.config.z_dim, 1, 1, 1)
            .to(device=vae.device, dtype=vae.dtype)
        )

    def decode(self, z_norm: torch.Tensor) -> torch.Tensor:
        z_raw = z_norm.to(device=self.vae.device, dtype=self.vae.dtype) / self.inv_std + self.mean
        return self.vae.decode(z_raw, return_dict=False)[0]

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        z_raw = self.vae.encode(pixels.to(device=self.vae.device, dtype=self.vae.dtype)).latent_dist.mode()
        return (z_raw - self.mean) * self.inv_std


def find_phrase_token_indices(tokenizer, prompt: str, phrase: str, max_seq_len: int = 512) -> tuple[list[int], int]:
    cleaned = prompt_clean(prompt)
    cleaned_phrase = prompt_clean(phrase)
    enc = tokenizer(
        cleaned,
        padding="max_length",
        max_length=max_seq_len,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    seq_len = int(sum(enc["attention_mask"]))
    ids = enc["input_ids"][:seq_len]
    offsets = enc.get("offset_mapping", None)

    matched = []
    if offsets is not None:
        lp, lph = cleaned.lower(), cleaned_phrase.lower()
        spans, pos = [], 0
        while True:
            idx = lp.find(lph, pos)
            if idx == -1:
                break
            spans.append((idx, idx + len(lph)))
            pos = idx + len(lph)
        for tok_i, (s, e) in enumerate(offsets[:seq_len]):
            if e > s and any(not (e <= sp_s or s >= sp_e) for sp_s, sp_e in spans):
                matched.append(tok_i)

    if not matched:
        phrase_set = set(tokenizer(cleaned_phrase, add_special_tokens=False)["input_ids"])
        matched = [i for i, tid in enumerate(ids) if tid in phrase_set]

    if not matched:
        raise ValueError(f"Could not locate phrase {phrase!r} in prompt {cleaned!r}")
    return matched, seq_len


class CrossAttnRecorder:
    def __init__(self, inv_ids: list[int], fwd_ids: list[int] | None, seq_len: int):
        self.inv_ids = inv_ids
        self.fwd_ids = fwd_ids or []
        self.seq_len = seq_len
        self.enabled = False
        self.inv_maps: list[torch.Tensor] = []
        self.fwd_maps: list[torch.Tensor] = []

    def reset(self):
        self.inv_maps.clear()
        self.fwd_maps.clear()


class RecordingWanAttnProcessor(WanAttnProcessor):
    def __init__(self, recorder: CrossAttnRecorder):
        super().__init__()
        self.recorder = recorder

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if self.recorder.enabled and encoder_hidden_states is not None:
            with torch.no_grad():
                enc = encoder_hidden_states
                if attn.add_k_proj is not None:
                    enc = encoder_hidden_states[:, encoder_hidden_states.shape[1] - 512 :]
                q, k, _ = _get_qkv_projections(attn, hidden_states, enc)
                q = attn.norm_q(q).unflatten(2, (attn.heads, -1))
                k = attn.norm_k(k).unflatten(2, (attn.heads, -1))
                k_real = k[:, : self.recorder.seq_len]
                logits = torch.einsum("bnhd,blhd->bnhl", q.float(), k_real.float()) * (q.shape[-1] ** -0.5)
                probs = logits.softmax(dim=-1)
                self.recorder.inv_maps.append(probs[..., self.recorder.inv_ids].sum(dim=-1).mean(dim=2))
                if self.recorder.fwd_ids:
                    self.recorder.fwd_maps.append(probs[..., self.recorder.fwd_ids].sum(dim=-1).mean(dim=2))
        return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)


def attach_cross_attn_hooks(pipe: WanPipeline, recorder: CrossAttnRecorder, layer_start: int, layer_end: int):
    for model in (pipe.transformer, pipe.transformer_2):
        if model is None:
            continue
        for idx in range(max(0, layer_start), min(len(model.blocks), layer_end)):
            model.blocks[idx].attn2.set_processor(RecordingWanAttnProcessor(recorder))


def build_spatial_mask_from_recorder(
    recorder: CrossAttnRecorder,
    latent_shape: tuple[int, int, int, int, int],
    patch_size: tuple[int, int, int],
    thresh: float,
    sharpness: float,
) -> torch.Tensor:
    _, _, T, h, w = latent_shape
    p_t, p_h, p_w = patch_size
    gt, gh, gw = T // p_t, h // p_h, w // p_w

    inv_avg = torch.stack(recorder.inv_maps, dim=0).mean(dim=0).view(1, 1, gt, gh, gw)
    if recorder.fwd_maps:
        fwd_avg = torch.stack(recorder.fwd_maps, dim=0).mean(dim=0).view(1, 1, gt, gh, gw)
        inv_n = (inv_avg - inv_avg.amin(dim=(2, 3, 4), keepdim=True)) / (
            inv_avg.amax(dim=(2, 3, 4), keepdim=True) - inv_avg.amin(dim=(2, 3, 4), keepdim=True) + 1e-8
        )
        fwd_n = (fwd_avg - fwd_avg.amin(dim=(2, 3, 4), keepdim=True)) / (
            fwd_avg.amax(dim=(2, 3, 4), keepdim=True) - fwd_avg.amin(dim=(2, 3, 4), keepdim=True) + 1e-8
        )
        # positive contrast zeroes out shared background and the forward object
        raw = (inv_n - fwd_n).clamp(min=0.0)
    else:
        raw = inv_avg

    # average over time into a 2d spatial tube so v_fwd and v_inv share the same region
    raw = raw.mean(dim=2, keepdim=True).expand(1, 1, gt, gh, gw)
    m = raw.squeeze(0).permute(1, 0, 2, 3)
    m = F.avg_pool2d(F.avg_pool2d(m, 3, 1, 1), 3, 1, 1)
    m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    m = m.permute(1, 0, 2, 3).unsqueeze(0)
    if gt != T:
        m = F.interpolate(m, size=(T, h, w), mode="trilinear", align_corners=False)

    hi = torch.quantile(m.flatten(), 0.99)
    m_norm = (m / (hi + 1e-8)).clamp(0.0, 1.0)
    m_soft = torch.sigmoid((m_norm - thresh) * sharpness)
    return ((m_soft - m_soft.amin()) / (m_soft.amax() - m_soft.amin() + 1e-8)).clamp(0.0, 1.0)


def build_split_x_mask(latent_shape: tuple[int, int, int, int, int], device: str) -> torch.Tensor:
    _, _, T, h, w = latent_shape
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    alpha = torch.sigmoid(xs * 8.0)
    return alpha.view(1, 1, 1, 1, w).expand(1, 1, T, h, w)


def save_mask_overlay_grid(frames_np: np.ndarray, masks_by_step: list[tuple[int, np.ndarray]], out_path: str):
    f = (frames_np * 255.0 if frames_np.max() <= 1.0 else frames_np).clip(0, 255).astype(np.uint8)
    fidxs = [0, len(f) // 2, len(f) - 1]
    tw, th = 320, 185
    header_h, label_w = 28, 100
    canvas = Image.new("RGB", (label_w + len(fidxs) * tw, header_h + (1 + len(masks_by_step)) * th), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for ci, fi in enumerate(fidxs):
        draw.text((label_w + ci * tw + 10, 6), f"frame {fi}", fill=(230, 230, 230))
    draw.text((8, header_h + th // 2 - 8), "video", fill=(255, 220, 120))
    for ci, fi in enumerate(fidxs):
        canvas.paste(Image.fromarray(f[fi]).resize((tw, th), Image.BILINEAR), (label_w + ci * tw, header_h))

    for ri, (step_idx, mask_thw) in enumerate(masks_by_step, start=1):
        draw.text((8, header_h + ri * th + th // 2 - 8), f"mask\nstep {step_idx}", fill=(120, 220, 255))
        T_m = mask_thw.shape[0]
        for ci, fi in enumerate(fidxs):
            ti = min(int(round(fi / max(len(f) - 1, 1) * (T_m - 1))), T_m - 1)
            base_im = np.array(Image.fromarray(f[fi]).resize((tw, th), Image.BILINEAR), dtype=np.float32)
            m_im = (
                np.array(
                    Image.fromarray((mask_thw[ti] * 255.0).clip(0, 255).astype(np.uint8)).resize(
                        (tw, th), Image.BILINEAR
                    ),
                    dtype=np.float32,
                )
                / 255.0
            )
            overlay = base_im.copy()
            overlay[..., 0] = base_im[..., 0] * (1.0 - 0.55 * m_im) + 255.0 * (0.55 * m_im)
            overlay[..., 1] = base_im[..., 1] * (1.0 - 0.45 * m_im)
            overlay[..., 2] = base_im[..., 2] * (1.0 - 0.45 * m_im)
            canvas.paste(Image.fromarray(overlay.clip(0, 255).astype(np.uint8)), (label_w + ci * tw, header_h + ri * th))
    canvas.save(out_path)


def compute_boundary_ratio(frames_np: np.ndarray) -> float:
    f = (frames_np * 255.0 if frames_np.max() <= 1.0 else frames_np).astype(np.float32)
    diffs = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3))
    by_mod = [diffs[m::4].mean() for m in range(4)]
    return float(by_mod[0] / (np.mean(by_mod[1:]) + 1e-8))


def load_lora_pipeline(device: str) -> WanPipeline:
    vae = AutoencoderKLWan.from_pretrained(BASE_MODEL_ID, subfolder="vae", dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(BASE_MODEL_ID, vae=vae, dtype=torch.bfloat16)
    pipe.to(device)
    pipe.load_lora_weights(LORA_REPO_ID, weight_name=HIGH_NOISE_LORA, adapter_name="lightx2v_high")
    pipe.load_lora_weights(
        LORA_REPO_ID, weight_name=LOW_NOISE_LORA, adapter_name="lightx2v_low", load_into_transformer_2=True
    )
    pipe.fuse_lora(components=["transformer"], lora_scale=1.0, adapter_names=["lightx2v_high"])
    pipe.fuse_lora(components=["transformer_2"], lora_scale=1.0, adapter_names=["lightx2v_low"])
    pipe.unload_lora_weights()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    return pipe


@torch.inference_mode()
def generate_spatial_tenet(
    pipe: WanPipeline,
    vae_rt: WanVAERoundTrip,
    recorder: CrossAttnRecorder | None,
    prompt_embeds: torch.Tensor,
    args,
    is_baseline: bool = False,
):
    transformer_dtype = pipe.transformer.dtype
    pipe.scheduler.set_timesteps(4, device=args.device)
    pipe.scheduler.set_begin_index(0)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=pipe.transformer.config.in_channels,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        dtype=torch.float32,
        device=args.device,
        generator=generator,
    )
    boundary_t = pipe.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps
    masks_by_step = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i, t in enumerate(tqdm(timesteps, desc="baseline" if is_baseline else f"spatial({args.mask_mode})")):
        current_model = pipe.transformer if t >= boundary_t else pipe.transformer_2
        sigma = float(sigmas[i])
        latent_in = latents.to(transformer_dtype)
        timestep = t.expand(latents.shape[0])

        active = (not is_baseline) and (sigma >= args.sigma_pixel_low)
        want_attn = active and (args.mask_mode == "cross_attn") and (recorder is not None)
        if want_attn:
            recorder.reset()
            recorder.enabled = True
        v_fwd = current_model(
            hidden_states=latent_in, timestep=timestep, encoder_hidden_states=prompt_embeds, return_dict=False
        )[0]
        if want_attn:
            recorder.enabled = False

        if active:
            if args.mask_mode == "cross_attn":
                m = build_spatial_mask_from_recorder(
                    recorder, tuple(latents.shape), tuple(current_model.config.patch_size), args.mask_thresh, args.mask_sharpness
                )
            else:
                m = build_split_x_mask(tuple(latents.shape), args.device)
            masks_by_step.append((i, m[0, 0].float().cpu().numpy()))

            S = ((1.0 - m) * args.s_bg + m * args.s_obj).to(transformer_dtype)

            z0_fwd = latents - sigma * v_fwd.float()
            eps_hat = latents + (1.0 - sigma) * v_fwd.float()
            x0_fwd = vae_rt.decode(z0_fwd)
            z0_fwd_ref = vae_rt.encode(x0_fwd)
            if sigma < 0.9999:
                z0_rev = vae_rt.encode(x0_fwd.flip(dims=[2]))
                z_t_rev = (1.0 - sigma) * z0_rev.float() + sigma * flip_time(eps_hat)
            else:
                z_t_rev = flip_time(eps_hat)

            v_inv_raw = current_model(
                hidden_states=z_t_rev.to(transformer_dtype),
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                return_dict=False,
            )[0]
            z0_inv_raw = z_t_rev - sigma * v_inv_raw.float()
            z0_inv = vae_rt.encode(vae_rt.decode(z0_inv_raw).flip(dims=[2]))
            diff = ((z0_inv.float() - z0_fwd_ref.float()) / max(sigma, 1e-4)).to(transformer_dtype)
            noise_pred = v_fwd + S * diff
        else:
            noise_pred = v_fwd

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    frames = pipe.video_processor.postprocess_video(vae_rt.decode(latents), output_type="np")[0]
    torch.cuda.synchronize()
    return frames, masks_by_step, time.perf_counter() - t0


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    preset_cfg = SPATIAL_PRESETS[args.preset]
    prompt = args.prompt if args.prompt is not None else preset_cfg["prompt"]
    invert_phrase = args.invert_phrase if args.invert_phrase is not None else preset_cfg["invert_phrase"]
    forward_phrase = (
        args.forward_phrase
        if args.forward_phrase is not None
        else (preset_cfg["forward_phrase"] if args.prompt is None else None)
    )
    prefix = args.prefix or args.preset

    pipe = load_lora_pipeline(args.device)
    vae_rt = WanVAERoundTrip(pipe.vae)

    recorder = None
    if args.mask_mode == "cross_attn":
        inv_ids, seq_len = find_phrase_token_indices(pipe.tokenizer, prompt, invert_phrase, max_seq_len=512)
        fwd_ids = find_phrase_token_indices(pipe.tokenizer, prompt, forward_phrase, max_seq_len=512)[0] if forward_phrase else []
        recorder = CrossAttnRecorder(inv_ids=inv_ids, fwd_ids=fwd_ids, seq_len=seq_len)
        attach_cross_attn_hooks(pipe, recorder, args.attn_layers[0], args.attn_layers[1])

    with torch.inference_mode():
        prompt_embeds, _ = pipe.encode_prompt(
            prompt=prompt, do_classifier_free_guidance=False, max_sequence_length=512, device=args.device
        )
        prompt_embeds = prompt_embeds.to(pipe.transformer.dtype)

    if args.save_baseline:
        base_frames, _, base_t = generate_spatial_tenet(pipe, vae_rt, recorder, prompt_embeds, args, is_baseline=True)
        base_path = os.path.join(args.output_dir, f"{prefix}_baseline.mp4")
        export_to_video(base_frames, base_path, fps=args.fps)
        print(f"[baseline] {base_t:.1f}s | br={compute_boundary_ratio(base_frames):.2f}x -> {base_path}")

    tenet_frames, masks_by_step, tenet_t = generate_spatial_tenet(
        pipe, vae_rt, recorder, prompt_embeds, args, is_baseline=False
    )
    tenet_path = os.path.join(args.output_dir, f"{prefix}_spatial_{args.mask_mode}.mp4")
    export_to_video(tenet_frames, tenet_path, fps=args.fps)
    overlay_path = os.path.join(args.output_dir, f"{prefix}_mask_overlay.png")
    if masks_by_step:
        save_mask_overlay_grid(tenet_frames, masks_by_step, overlay_path)
    print(f"[spatial {args.mask_mode}] {tenet_t:.1f}s | br={compute_boundary_ratio(tenet_frames):.2f}x -> {tenet_path}")


if __name__ == "__main__":
    main()
