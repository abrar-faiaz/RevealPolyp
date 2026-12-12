from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .io import prepare_condition


BACKBONE = "Saint-lsy/Polyp-Gen-sd2-inpainting"
REVISION = "085d6a3f458b19b56d33688ca04ba002c3bfde51"
POSITIVE = "Outpaint the missing colonoscopy field of view and complete the same visible polyp faithfully"
NEGATIVE = "synthetic artifact, duplicated lesion, ring artifact, blurry texture, green tissue, blue tissue"
RANK = 32
MODEL_FILES = (
    "model_index.json", "feature_extractor/*", "scheduler/*", "tokenizer/*",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
)


class NativeLoRA(nn.Module):
    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.lora_down = nn.Linear(base.in_features, RANK, bias=False, dtype=torch.float32)
        self.lora_up = nn.Linear(RANK, base.out_features, bias=False, dtype=torch.float32)

    def forward(self, x):
        y = self.base(x)
        precision = torch.autocast("cuda", enabled=False) if x.is_cuda else nullcontext()
        with precision:
            delta = self.lora_up(self.lora_down(x.float()))
        return y + (delta * self.scale).to(y.dtype)


def apply_adapter(unet, checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if int(payload["lora_rank"]) != RANK:
        raise ValueError("Expected the rank 32 appearance checkpoint.")
    scale = float(payload.get("lora_alpha", RANK)) / RANK
    targets = [
        (n, m) for n, m in unet.named_modules()
        if isinstance(m, nn.Linear) and (n.rsplit(".", 1)[-1] in {"to_q", "to_k", "to_v"} or n.endswith("to_out.0"))
    ]
    for name, module in targets:
        parent, leaf = name.rsplit(".", 1)
        setattr(unet.get_submodule(parent), leaf, NativeLoRA(module, scale))
    state = payload["trainable_state"]
    target = unet.state_dict()
    expected = {k for k in target if k.startswith("conv_in.") or ".lora_down." in k or ".lora_up." in k}
    if set(state) != expected:
        raise ValueError("The checkpoint does not match the Polyp-Gen attention layout.")
    for k, tensor in state.items():
        if tensor.shape != target[k].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid adapter tensor {k}.")
    unet.load_state_dict(state, strict=False)


def load_generator(checkpoint, backbone, device, *, frozen=False, encoder_device=None):
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
    from diffusers.models.attention_processor import AttnProcessor2_0
    from huggingface_hub import snapshot_download

    if checkpoint is None and not frozen:
        raise ValueError("Supply the refined appearance checkpoint.")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    if encoder_device is None:
        encoder_device = torch.device("cpu") if device.type == "mps" else device
    source = Path(backbone) if backbone else snapshot_download(
        BACKBONE, revision=REVISION, allow_patterns=MODEL_FILES,
    )
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(source), torch_dtype=dtype, use_safetensors=True, safety_checker=None,
        requires_safety_checker=False, local_files_only=True, low_cpu_mem_usage=True,
    )
    unet, vae, text = pipe.unet, pipe.vae, pipe.text_encoder
    if int(unet.config.in_channels) != 9:
        raise ValueError("Expected the nine channel Polyp-Gen inpainting model.")
    if not frozen:
        apply_adapter(unet, checkpoint)
        if device.type == "cuda":
            unet.conv_in.float()
    unet.requires_grad_(False).eval().to(device)
    if device.type in {"cuda", "mps"}:
        unet.set_attn_processor(AttnProcessor2_0())
    vae.requires_grad_(False).eval().to(encoder_device, dtype=torch.float32)
    if device.type == "mps":
        vae.enable_slicing()
        vae.enable_tiling()
    text_device = device if device.type == "mps" else encoder_device
    text.requires_grad_(False).eval().to(text_device, dtype=dtype)
    config = dict(pipe.scheduler.config)
    scale = float(vae.config.scaling_factor)

    @torch.inference_mode()
    def text_embedding(prompt):
        tokens = pipe.tokenizer(
            prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        return text(tokens.input_ids.to(text_device))[0].to(device)

    pos, neg = text_embedding(POSITIVE), text_embedding(NEGATIVE)

    @torch.inference_mode()
    def generate(condition, missing, seed, steps=20, guidance=3.5):
        condition, missing = prepare_condition(condition, missing)
        rgb = torch.from_numpy(np.ascontiguousarray(condition.transpose(2, 0, 1)))[None]
        x = (rgb.to(encoder_device, dtype=torch.float32) / 255) * 2 - 1
        region = torch.from_numpy(missing.astype(np.float32))[None, None]
        if frozen:
            x *= 1 - region.to(encoder_device)
        encoded = (vae.encode(x).latent_dist.mode() * scale).to(device, dtype=dtype)
        region = F.interpolate(region, size=encoded.shape[-2:], mode="nearest").to(device, dtype=dtype)
        scheduler = DDIMScheduler.from_config(config)
        noise_device = torch.device("cpu") if device.type == "mps" else device
        scheduler.set_timesteps(steps, device=noise_device)
        rng = torch.Generator(device=noise_device).manual_seed(seed)
        z = torch.randn(encoded.shape, generator=rng, device=noise_device, dtype=dtype).to(device)
        z *= scheduler.init_noise_sigma
        for step in scheduler.timesteps:
            inp = torch.cat((scheduler.scale_model_input(z, step), region, encoded), dim=1)
            precision = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
            with precision:
                uncond = unet(inp, step.expand(1).to(device), encoder_hidden_states=neg, return_dict=False)[0]
                cond = unet(inp, step.expand(1).to(device), encoder_hidden_states=pos, return_dict=False)[0]
            z = scheduler.step(uncond + guidance * (cond - uncond), step, z, return_dict=False)[0]
        decoded = vae.decode((z / scale).to(encoder_device, dtype=torch.float32), return_dict=False)[0]
        pred = (decoded / 2 + .5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("The generator produced nonfinite RGB values.")
        output = np.rint(pred * 255).astype(np.uint8)
        output[~missing] = condition[~missing]
        return output

    return generate
