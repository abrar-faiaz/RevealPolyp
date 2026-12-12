from pathlib import Path

import numpy as np
from PIL import Image
import torch


SIZE = 512


def choose_device(value):
    if value == "auto":
        if torch.cuda.is_available():
            value = "cuda"
        elif torch.backends.mps.is_available():
            value = "mps"
        else:
            value = "cpu"
    return torch.device(value)


def prepare_condition(rgb, missing):
    rgb, missing = np.asarray(rgb), np.asarray(missing)
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB must be a 512 × 512 uint8 image.")
    if missing.shape != rgb.shape[:2] or not np.isin(missing, (0, 1, 255)).all():
        raise ValueError("Use an aligned binary mask with white pixels in the missing region.")
    mask = missing.astype(bool)
    if not mask.any() or mask.all():
        raise ValueError("The mask must leave both observed and missing pixels.")
    condition = rgb.copy()
    condition[mask] = 0
    return condition, mask


def read_condition(image, mask):
    with Image.open(image) as frame, Image.open(mask) as missing:
        return prepare_condition(np.asarray(frame.convert("RGB")), np.asarray(missing.convert("L")))


def write_png(path, data):
    data = np.asarray(data)
    if data.dtype == np.bool_:
        data = data.astype(np.uint8) * 255
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path)
