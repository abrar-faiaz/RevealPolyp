import importlib
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GeoBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = max(1, min(8, out_channels // 8))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.net(x) + self.skip(x)


class GeoUNet(nn.Module):
    def __init__(self, channels, base=32):
        super().__init__()
        self.e1 = GeoBlock(channels, base)
        self.e2 = GeoBlock(base, base * 2)
        self.e3 = GeoBlock(base * 2, base * 4)
        self.e4 = GeoBlock(base * 4, base * 8)
        self.mid = GeoBlock(base * 8, base * 8)
        self.u3 = GeoBlock(base * 12, base * 4)
        self.u2 = GeoBlock(base * 6, base * 2)
        self.u1 = GeoBlock(base * 3, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        x = self.mid(e4)
        for block, skip in ((self.u3, e3), (self.u2, e2), (self.u1, e1)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.out(x)


def signed_fov_distance(missing):
    observed = (~missing).astype(np.uint8)
    inside = cv2.distanceTransform(observed, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - observed, cv2.DIST_L2, 5)
    return np.clip(inside - outside, -64, 64).astype(np.float32) / 64


def load_amodal(checkpoint, device, *, predecessor=False):
    model = GeoUNet(5 if predecessor else 6)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def load_visible(checkpoint, emcad_dir, device):
    emcad_dir = Path(emcad_dir).resolve()
    networks = emcad_dir / "lib" / "networks.py"
    if not networks.is_file():
        raise FileNotFoundError(f"Expected {networks}. Pass the upstream EMCAD checkout.")
    sys.path.insert(0, str(emcad_dir))
    try:
        upstream = importlib.import_module("lib.networks")
    finally:
        sys.path.remove(str(emcad_dir))
    if Path(upstream.__file__).resolve() != networks:
        raise ImportError("A different lib.networks module is already loaded.")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = upstream.EMCADNet(
        num_classes=1, kernel_sizes=[1, 3, 5], expansion_factor=2, dw_parallel=True,
        add=True, lgag_ks=3, activation="relu6", encoder=payload["encoder"],
        pretrain=False, pretrained_dir=str(emcad_dir),
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), payload


@torch.inference_mode()
def predict_visible(model, metadata, condition, missing):
    device = next(model.parameters()).device
    size = int(metadata["img_size"])
    rgb = cv2.resize(condition.astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_LINEAR)
    mean = np.asarray(metadata["imagenet_mean"], dtype=np.float32)
    std = np.asarray(metadata["imagenet_std"], dtype=np.float32)
    x = torch.from_numpy(np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)))
    output = model(x[None].to(device))
    logits = output[-1] if isinstance(output, (list, tuple)) else output
    p = F.interpolate(logits.float().sigmoid(), size=missing.shape, mode="bilinear", align_corners=False)
    return (p[0, 0].cpu().numpy() >= float(metadata["threshold"])) & ~missing


@torch.inference_mode()
def predict_amodal(model, condition, visible, missing, *, predecessor=False):
    device = next(model.parameters()).device
    grid = (256, 256) if predecessor else (320, 320)
    c = torch.from_numpy(np.ascontiguousarray(condition.transpose(2, 0, 1)))[None].float() / 255
    v = torch.from_numpy(visible.astype(np.float32))[None, None]
    m = torch.from_numpy(missing.astype(np.float32))[None, None]
    m_small = F.interpolate(m, size=grid, mode="nearest")
    channels = [
        F.interpolate(c, size=grid, mode="bilinear", align_corners=False),
        F.interpolate(v, size=grid, mode="nearest"),
        m_small,
    ]
    if not predecessor:
        distance = signed_fov_distance(m_small[0, 0].numpy() > .5)
        channels.append(torch.from_numpy(distance)[None, None])
    p = model(torch.cat(channels, dim=1).to(device)).sigmoid()
    p = F.interpolate(p, size=missing.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return (p > .5) | visible
