import argparse
import json
import os
import time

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
    "static": (
        "Locked tripod camera shot of a completely still minimalist wooden desk with a closed "
        "notebook, a ceramic mug, and a matte black lamp under soft steady overcast window light, "
        "no movement."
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
    parser = argparse.ArgumentParser(description="Turnstile Guidance for Wan2.2-T2V-A14B.")
    parser.add_argument("--mode", choices=["both", "base", "lora"], default="both")
    parser.add_argument("--preset", choices=sorted(PRESET_PROMPTS.keys()), default="coffee")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--scales", type=float, nargs="+", default=[-1.5, -1.0, 0.0, 0.5, 1.0])
    parser.add_argument("--flip-mode", choices=["all", "tail"], default="all")
    parser.add_argument("--cfg-mode", choices=["4nfe", "3nfe"], default="4nfe")
    parser.add_argument("--t-range", type=float, nargs=2, default=[0.0, 1.0], metavar=("START", "END"))
    parser.add_argument("--pad-causal-slot", action="store_true")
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
    parser.add_argument("--output-dir", type=str, default="outputs/turnstile")
    parser.add_argument("--prefix", type=str, default=None)
    return parser.parse_args()


def flip_time(x: torch.Tensor, mode: str = "all") -> torch.Tensor:
    if mode == "all":
        return x.flip(dims=[2])
    # keep 1-frame causal anchor slot 0 fixed and reverse slots 1..T-1
    return torch.cat([x[:, :, :1], x[:, :, 1:].flip(dims=[2])], dim=2)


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


@torch.inference_mode()
def generate_turnstile(
    pipe: WanPipeline,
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
    t_range: tuple[float, float],
    seed: int,
    device: str,
    log_diagnostics: bool = True,
):
    transformer_dtype = pipe.transformer.dtype
    do_cfg = guidance_scale > 1.0

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    pipe.scheduler.set_begin_index(0)
    timesteps = pipe.scheduler.timesteps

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
    t_start, t_end = t_range
    step_logs = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i, t in enumerate(tqdm(timesteps, desc=f"s={turnstile_scale:+.2f}")):
        is_high = boundary_t is None or t >= boundary_t
        current_model = pipe.transformer if is_high else pipe.transformer_2
        current_gs = guidance_scale if is_high else guidance_scale_2

        latent_in = latents.to(transformer_dtype)
        timestep = t.expand(latents.shape[0])

        v_fwd = current_model(
            hidden_states=latent_in,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
        )[0]

        if do_cfg:
            v_uncond = current_model(
                hidden_states=latent_in,
                timestep=timestep,
                encoder_hidden_states=negative_prompt_embeds,
                return_dict=False,
            )[0]
            v_base = v_uncond + current_gs * (v_fwd - v_uncond)
        else:
            v_base = v_fwd

        frac = i / max(len(timesteps) - 1, 1)
        active = t_start <= frac <= t_end
        if active or log_diagnostics:
            latent_rev = flip_time(latent_in, flip_mode)
            v_inv_cond = current_model(
                hidden_states=latent_rev,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                return_dict=False,
            )[0]

            # 4nfe applies cfg to both forward and reversed passes so s=-1.0 is always exact inversion
            if do_cfg and cfg_mode == "4nfe":
                v_inv_uncond = current_model(
                    hidden_states=latent_rev,
                    timestep=timestep,
                    encoder_hidden_states=negative_prompt_embeds,
                    return_dict=False,
                )[0]
                v_inv = flip_time(v_inv_uncond + current_gs * (v_inv_cond - v_inv_uncond), flip_mode)
                diff = v_base - v_inv
                ref = v_base
            else:
                v_inv = flip_time(v_inv_cond, flip_mode)
                diff = v_fwd - v_inv
                ref = v_fwd

            d_slice = diff[:, :, 1:] if flip_mode == "tail" else diff
            r_slice = ref[:, :, 1:] if flip_mode == "tail" else ref
            rel_asym = (d_slice.float().norm() / (r_slice.float().norm() + 1e-8)).item()
            step_logs.append(
                {
                    "step": i,
                    "t": round(float(t), 2),
                    "expert": "high" if is_high else "low",
                    "active": active,
                    "rel_asym": round(rel_asym, 6),
                }
            )
        else:
            diff = None

        noise_pred = v_base + turnstile_scale * diff if (active and turnstile_scale != 0.0) else v_base
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = latents.to(pipe.vae.device, dtype=pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents_std = (
        1.0
        / torch.tensor(pipe.vae.config.latents_std)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    video = pipe.vae.decode(latents / latents_std + latents_mean, return_dict=False)[0]
    frames = pipe.video_processor.postprocess_video(video, output_type="np")[0]

    torch.cuda.synchronize()
    return frames, step_logs, time.perf_counter() - t0


def run_sweep(pipe: WanPipeline, args, backend_label: str, num_steps: int, gs: float, gs2: float, prompt: str):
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

        # add one disposable 4-frame slot so 1-frame slot 0 swaps only with the trimmed tail
        gen_frames = args.num_frames + (pipe.vae_scale_factor_temporal if args.pad_causal_slot else 0)
        frames, step_logs, elapsed = generate_turnstile(
            pipe=pipe,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            height=args.height,
            width=args.width,
            num_frames=gen_frames,
            num_inference_steps=num_steps,
            guidance_scale=gs,
            guidance_scale_2=gs2,
            turnstile_scale=s,
            flip_mode=args.flip_mode,
            cfg_mode=args.cfg_mode,
            t_range=(args.t_range[0], args.t_range[1]),
            seed=args.seed,
            device=args.device,
            log_diagnostics=True,
        )
        if args.pad_causal_slot:
            frames = frames[: args.num_frames]
        export_to_video(frames, out_path, fps=args.fps)

        high_vals = [r["rel_asym"] for r in step_logs if r["expert"] == "high"]
        low_vals = [r["rel_asym"] for r in step_logs if r["expert"] == "low"]
        mean_all = sum(r["rel_asym"] for r in step_logs) / max(len(step_logs), 1)
        mean_high = sum(high_vals) / max(len(high_vals), 1) if high_vals else 0.0
        mean_low = sum(low_vals) / max(len(low_vals), 1) if low_vals else 0.0

        print(
            f"[{backend_label} | s={s:+.2f}] {elapsed:.2f}s | "
            f"mean rel_asym all={mean_all:.4f} (high={mean_high:.4f}, low={mean_low:.4f}) -> {out_path}"
        )
        results.append(
            {
                "backend": backend_label,
                "scale": s,
                "elapsed_s": round(elapsed, 3),
                "output_path": out_path,
                "mean_rel_asym_all": round(mean_all, 6),
                "mean_rel_asym_high": round(mean_high, 6),
                "mean_rel_asym_low": round(mean_low, 6),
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
    all_results = {"config": vars(args), "runs": []}

    if args.mode in ("both", "base"):
        all_results["runs"].extend(
            run_sweep(pipe, args, "base", args.steps_base, args.guidance_scale, args.guidance_scale_2, prompt)
        )

    if args.mode in ("both", "lora"):
        attach_lightx2v_lora(pipe)
        all_results["runs"].extend(run_sweep(pipe, args, "lora", args.steps_lora, 1.0, 1.0, prompt))

    diag_path = os.path.join(args.output_dir, f"{prefix}_{args.mode}_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved diagnostics -> {diag_path}")


if __name__ == "__main__":
    main()
