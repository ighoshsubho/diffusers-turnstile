import argparse
import json
import os
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline
from diffusers.utils import export_to_video


BASE_MODEL_ID = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
LORA_REPO_ID = "lightx2v/Wan2.2-Distill-Loras"
HIGH_NOISE_LORA = "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"
LOW_NOISE_LORA = "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"

PRESET_PROMPTS = {
    "coffee": (
        "Locked tripod camera shot of dark coffee pouring steadily from a glass carafe into a clear "
        "empty ceramic mug on a wooden table, liquid rising and splashing inside the mug, warm "
        "natural window light, crisp realistic physics."
    ),
    "domino": (
        "Locked tripod camera shot of a long curved row of white dominoes standing upright on a "
        "smooth oak table; the first domino tips over and triggers a rapid cascading chain collapse "
        "all the way down the line, sharp focus, realistic lighting."
    ),
    "ink": (
        "Locked tripod camera close-up of a clear glass tank filled with still water; a single "
        "drop of deep cobalt blue ink falls from above into the water and blooms outward into "
        "swirling diffusing clouds, studio lighting."
    ),
    "waves": (
        "Locked tripod camera view of gentle turquoise ocean waves rolling smoothly up onto a wet "
        "sandy beach and receding back into the sea, soft golden hour light, sharp water details."
    ),
    "campfire": (
        "Locked tripod camera close-up of a warm glowing campfire burning steadily on dark stones "
        "at night, orange flames dancing and swaying softly upward with floating embers, realistic lighting."
    ),
    "pendulum": (
        "Locked tripod camera front view of a brass pendulum hanging from a fixed wooden stand "
        "swinging smoothly back and forth in a steady symmetric arc against a plain wall, "
        "consistent studio lighting."
    ),
}

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pixel-exact R_pixel Turnstile Guidance with VAE residual cancellation.")
    parser.add_argument("--mode", choices=["lora", "base", "both"], default="lora")
    parser.add_argument("--preset", choices=sorted(PRESET_PROMPTS.keys()), default="domino")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--scales", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5])
    parser.add_argument("--flip-mode", choices=["all", "tail"], default="all")
    parser.add_argument("--cfg-mode", choices=["4nfe", "3nfe"], default="4nfe")
    parser.add_argument("--sigma-pixel-high", type=float, default=1.01)
    parser.add_argument("--sigma-pixel-low", type=float, default=0.05)
    parser.add_argument("--pixel-stride", type=int, default=1)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps-base", type=int, default=40)
    parser.add_argument("--steps-lora", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--guidance-scale-2", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="outputs/turnstile_rpixel")
    parser.add_argument("--prefix", type=str, default=None)
    return parser.parse_args()


def flip_time(x: torch.Tensor, mode: str = "all") -> torch.Tensor:
    if mode == "all":
        return x.flip(dims=[2])
    return torch.cat([x[:, :, :1], x[:, :, 1:].flip(dims=[2])], dim=2)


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


def compute_boundary_ratio(frames_np: np.ndarray) -> float:
    f = (frames_np * 255.0 if frames_np.max() <= 1.0 else frames_np).astype(np.float32)
    diffs = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3))
    by_mod = [diffs[m::4].mean() for m in range(4)]
    return float(by_mod[0] / (np.mean(by_mod[1:]) + 1e-8))


def load_pipeline(device: str) -> WanPipeline:
    vae = AutoencoderKLWan.from_pretrained(BASE_MODEL_ID, subfolder="vae", dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(BASE_MODEL_ID, vae=vae, dtype=torch.bfloat16)
    pipe.to(device)
    return pipe


def attach_lightx2v_lora(pipe: WanPipeline) -> None:
    pipe.load_lora_weights(LORA_REPO_ID, weight_name=HIGH_NOISE_LORA, adapter_name="lightx2v_high")
    pipe.load_lora_weights(
        LORA_REPO_ID,
        weight_name=LOW_NOISE_LORA,
        adapter_name="lightx2v_low",
        load_into_transformer_2=True,
    )
    pipe.fuse_lora(components=["transformer"], lora_scale=1.0, adapter_names=["lightx2v_high"])
    pipe.fuse_lora(components=["transformer_2"], lora_scale=1.0, adapter_names=["lightx2v_low"])
    pipe.unload_lora_weights()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)


def run_model_cfg(model, latent_in, timestep, prompt_embeds, neg_embeds, gs, do_cfg):
    v_cond = model(
        hidden_states=latent_in,
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        return_dict=False,
    )[0]
    if not do_cfg:
        return v_cond, v_cond
    v_uncond = model(
        hidden_states=latent_in,
        timestep=timestep,
        encoder_hidden_states=neg_embeds,
        return_dict=False,
    )[0]
    return v_uncond + gs * (v_cond - v_uncond), v_cond


@torch.inference_mode()
def generate_rpixel_turnstile(
    pipe: WanPipeline,
    vae_rt: WanVAERoundTrip,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor | None,
    height: int,
    width: int,
    num_frames: int,
    num_inference_steps: int,
    guidance_scale: float,
    guidance_scale_2: float,
    turnstile_scale: float,
    flip_mode: str,
    cfg_mode: str,
    sigma_pixel_high: float,
    sigma_pixel_low: float,
    pixel_stride: int,
    seed: int,
    device: str,
):
    transformer_dtype = pipe.transformer.dtype
    do_cfg = guidance_scale > 1.0

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    pipe.scheduler.set_begin_index(0)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    generator = torch.Generator(device=device).manual_seed(seed)
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=pipe.transformer.config.in_channels,
        height=height,
        width=width,
        num_frames=num_frames,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )

    boundary_t = (
        pipe.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps
        if pipe.config.boundary_ratio is not None
        else None
    )

    cached_pixel_diff = None
    pixel_zone_idx = 0
    step_logs = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i, t in enumerate(tqdm(timesteps, desc=f"rpixel s={turnstile_scale:+.2f}")):
        is_high = boundary_t is None or t >= boundary_t
        current_model = pipe.transformer if is_high else pipe.transformer_2
        current_gs = guidance_scale if is_high else guidance_scale_2
        sigma = float(sigmas[i])

        latent_in = latents.to(transformer_dtype)
        timestep = t.expand(latents.shape[0])

        v_base, v_fwd = run_model_cfg(
            current_model, latent_in, timestep, prompt_embeds, negative_prompt_embeds, current_gs, do_cfg
        )

        diff = None
        if turnstile_scale != 0.0:
            if sigma > sigma_pixel_high:
                latent_rev = flip_time(latent_in, flip_mode)
                if do_cfg and cfg_mode == "4nfe":
                    v_inv_raw, _ = run_model_cfg(
                        current_model, latent_rev, timestep, prompt_embeds, negative_prompt_embeds, current_gs, True
                    )
                    diff = v_base - flip_time(v_inv_raw, flip_mode)
                else:
                    v_inv_cond = current_model(
                        hidden_states=latent_rev,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]
                    diff = v_fwd - flip_time(v_inv_cond, flip_mode)
            elif sigma >= sigma_pixel_low:
                if (pixel_zone_idx % pixel_stride == 0) or cached_pixel_diff is None:
                    use_4nfe = do_cfg and cfg_mode == "4nfe"
                    v_ref = v_base if use_4nfe else v_fwd

                    # 1-step clean estimate and noise under z_t = (1 - sigma) * z0 + sigma * eps
                    z0_fwd = latents - sigma * v_ref.float()
                    eps_hat = latents + (1.0 - sigma) * v_ref.float()

                    x0_fwd = vae_rt.decode(z0_fwd)
                    # encode unflipped x0_fwd too so lossy vae reconstruction error cancels in diff
                    z0_fwd_ref = vae_rt.encode(x0_fwd)
                    if sigma < 0.9999:
                        z0_rev = vae_rt.encode(x0_fwd.flip(dims=[2]))
                        z_t_rev = (1.0 - sigma) * z0_rev.float() + sigma * flip_time(eps_hat, flip_mode)
                    else:
                        z_t_rev = flip_time(eps_hat, flip_mode)

                    if use_4nfe:
                        v_inv_raw, _ = run_model_cfg(
                            current_model,
                            z_t_rev.to(transformer_dtype),
                            timestep,
                            prompt_embeds,
                            negative_prompt_embeds,
                            current_gs,
                            True,
                        )
                    else:
                        v_inv_raw = current_model(
                            hidden_states=z_t_rev.to(transformer_dtype),
                            timestep=timestep,
                            encoder_hidden_states=prompt_embeds,
                            return_dict=False,
                        )[0]

                    # re-encode pixel-flipped clean prediction in forward causal vae order
                    z0_inv_raw = z_t_rev - sigma * v_inv_raw.float()
                    z0_inv = vae_rt.encode(vae_rt.decode(z0_inv_raw).flip(dims=[2]))
                    cached_pixel_diff = ((z0_inv.float() - z0_fwd_ref.float()) / max(sigma, 1e-4)).to(
                        transformer_dtype
                    )
                diff = cached_pixel_diff
                pixel_zone_idx += 1

        noise_pred = v_base + turnstile_scale * diff if diff is not None else v_base
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        step_logs.append({"step": i, "t": round(float(t), 2), "sigma": round(sigma, 4)})

    video = vae_rt.decode(latents)
    frames = pipe.video_processor.postprocess_video(video, output_type="np")[0]
    torch.cuda.synchronize()
    return frames, step_logs, time.perf_counter() - t0


def run_sweep(pipe, vae_rt, args, backend_label, num_steps, gs, gs2, prompt):
    do_cfg = gs > 1.0
    with torch.inference_mode():
        prompt_embeds, neg_embeds = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=args.negative_prompt if do_cfg else None,
            do_classifier_free_guidance=do_cfg,
            device=args.device,
        )
        prompt_embeds = prompt_embeds.to(pipe.transformer.dtype)
        if neg_embeds is not None:
            neg_embeds = neg_embeds.to(pipe.transformer.dtype)

    prefix = args.prefix or args.preset
    results = []
    for s in args.scales:
        s_tag = f"{s:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
        out_path = os.path.join(args.output_dir, f"{prefix}_{backend_label}_s_{s_tag}.mp4")
        frames, step_logs, elapsed = generate_rpixel_turnstile(
            pipe=pipe,
            vae_rt=vae_rt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=num_steps,
            guidance_scale=gs,
            guidance_scale_2=gs2,
            turnstile_scale=s,
            flip_mode=args.flip_mode,
            cfg_mode=args.cfg_mode,
            sigma_pixel_high=args.sigma_pixel_high,
            sigma_pixel_low=args.sigma_pixel_low,
            pixel_stride=args.pixel_stride,
            seed=args.seed,
            device=args.device,
        )
        export_to_video(frames, out_path, fps=args.fps)
        br = compute_boundary_ratio(frames)
        f = (frames * 255.0 if frames.max() <= 1.0 else frames).astype(np.float32)
        seam = float(np.abs(f[0] - f[-1]).mean())
        print(f"[{backend_label} | s={s:+.2f}] {elapsed:.1f}s | br={br:.2f}x | seam_L1={seam:.2f} -> {out_path}")
        results.append(
            {
                "backend": backend_label,
                "scale": s,
                "elapsed_s": round(elapsed, 2),
                "boundary_ratio": round(br, 4),
                "seam_l1": round(seam, 2),
                "output_path": out_path,
                "steps": step_logs,
            }
        )
    return results


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    prompt = args.prompt if args.prompt is not None else PRESET_PROMPTS[args.preset]
    prefix = args.prefix or args.preset

    pipe = load_pipeline(args.device)
    vae_rt = WanVAERoundTrip(pipe.vae)
    all_results = {"config": vars(args), "runs": []}

    if args.mode in ("both", "base"):
        all_results["runs"].extend(
            run_sweep(pipe, vae_rt, args, "base", args.steps_base, args.guidance_scale, args.guidance_scale_2, prompt)
        )

    if args.mode in ("both", "lora"):
        attach_lightx2v_lora(pipe)
        all_results["runs"].extend(run_sweep(pipe, vae_rt, args, "lora", args.steps_lora, 1.0, 1.0, prompt))

    diag_path = os.path.join(args.output_dir, f"{prefix}_{args.mode}_rpixel_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved diagnostics -> {diag_path}")


if __name__ == "__main__":
    main()
