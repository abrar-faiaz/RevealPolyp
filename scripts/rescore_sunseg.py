import argparse
import ast
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch

from revealpolyp.geometry import load_amodal, predict_amodal
from revealpolyp.io import choose_device
from revealpolyp.metrics import cut_geometry, geometry_metrics, mirror_mask_baseline


VISIBLE = "T32 (FOV-aware EMCAD)"
METHODS = {
    "Visible only": (VISIBLE, "Visible only"),
    "Ellipse fit": (VISIBLE, "Ellipse fit"),
    "Refined (with D)": (VISIBLE, "T27-B"),
    "Earlier EMCAD + refined": ("Legacy EMCAD", "T27-B"),
    "Proxy visible + refined": ("Oracle visible (proxy)", "T27-B"),
}
METRICS = (
    "hidden_dice", "full_dice", "hidden_recall", "hd95_px", "abs_area_rel_error",
    "abs_diameter_rel_error", "size_error_over_20pct", "visible_dice",
)


def read_npz(archive, name):
    return np.load(BytesIO(archive.read(name)), allow_pickle=False)


def unpack(packed, sid, source, method):
    value = packed[f"T33|{sid}|{source}|{method}"]
    if value.dtype != np.uint8 or value.size != 512 * 512 // 8:
        raise ValueError(f"Invalid packed mask at {sid}")
    return np.unpackbits(value).reshape(512, 512).astype(bool)


def official_masks(annotations, frames, crops):
    index = defaultdict(list)
    for name in annotations.namelist():
        path = Path(name)
        if path.suffix.lower() == ".png" and "GT" in path.parts and "__MACOSX" not in path.parts:
            index[path.stem].append(name)
    result = {}
    for f in frames.itertuples(index=False):
        candidates = index[f.stem]
        if len(candidates) != 1:
            raise ValueError(f"Expected one official annotation for case {f.case_id}: {candidates}")
        raw = np.frombuffer(annotations.read(candidates[0]), dtype=np.uint8)
        mask = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if mask is not None and mask.ndim == 3:
            if not (np.array_equal(mask[:, :, 0], mask[:, :, 1]) and np.array_equal(mask[:, :, 0], mask[:, :, 2])):
                raise ValueError(f"Nonbinary color mask for case {f.case_id}")
            mask = mask[:, :, 0]
        if mask is None or mask.shape != (f.native_h, f.native_w):
            raise ValueError(f"Wrong native mask dimensions for case {f.case_id}")
        if set(np.unique(mask)) not in ({0, 1}, {0, 255}, {0, 65535}):
            raise ValueError(f"Nonbinary or empty official mask for case {f.case_id}")
        x, y, size = f.crop_x0, f.crop_y0, f.crop_side
        crop_row = crops.loc[f.case_id]
        if not crop_row.matched or crop_row.stem != f.stem or ast.literal_eval(crop_row.crop) != (x, y, size):
            raise ValueError(f"T43 crop mismatch for case {f.case_id}")
        if not (0 <= x < x + size <= f.native_w and 0 <= y < y + size <= f.native_h):
            raise ValueError(f"Crop outside source frame for case {f.case_id}")
        tile = mask[y:y + size, x:x + size] > 0
        if not tile.any():
            raise ValueError(f"No expert lesion in crop for case {f.case_id}")
        result[f.case_id] = cv2.resize(tile.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
    return result


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(mean=np.nan, ci_low=np.nan, ci_high=np.nan, cases=0)
    bootstrap = np.random.default_rng(20261212).choice(values, (10000, len(values))).mean(axis=1)
    lo, hi = np.percentile(bootstrap, (2.5, 97.5))
    return dict(mean=values.mean(), ci_low=lo, ci_high=hi, cases=len(values))


def rescore(inputs, benchmark, annotations, output, device, predecessor=False):
    with ZipFile(inputs) as source, ZipFile(benchmark) as t43, ZipFile(annotations) as gt:
        frames = pd.read_csv(source.open("manifests/frame_report.csv"))
        scenes = pd.read_csv(source.open("manifests/scene_manifest.csv"))
        crops = pd.read_csv(t43.open("tables/T33_cohort_reconstruction.csv")).set_index("case_id")
        archive = pd.read_csv(source.open("manifests/archived_t33_geometry.csv"))
        reference = archive[(archive.mask_source == "t32_emcad") & (archive.geometry_model == "t27b")]
        reference = reference.set_index("scenario_id")
        if len(frames) != 13 or len(scenes) != 156 or not scenes.scenario_id.is_unique or set(reference.index) != set(scenes.scenario_id):
            raise ValueError("Expected the original 156 conditions across 13 source frames.")
        expert = official_masks(gt, frames, crops)
        model = None
        if predecessor:
            checkpoint = BytesIO(source.read("checkpoints/t26b_best.pt"))
            model = load_amodal(checkpoint, device, predecessor=True)
        records = []
        with read_npz(t43, "predictions/geometry_masks_packed.npz") as packed:
            for row in scenes.itertuples(index=False):
                sid = row.scenario_id
                with read_npz(source, row.model_inputs_path) as condition, read_npz(source, row.evaluation_only_path) as saved:
                    missing = condition["missing"]
                    proxy = saved["proxy_lesion"]
                    original = unpack(packed, sid, "reference", "lesion")
                    if not np.array_equal(proxy, original) or cut_geometry(missing, row.direction) != row.cut_at_512:
                        raise ValueError(f"Proxy or cut mismatch for {sid}")
                    masks = {label: unpack(packed, sid, *key) for label, key in METHODS.items()}
                    v = masks["Visible only"]
                    masks["Mirror reflection"] = mirror_mask_baseline(v, missing, row.direction)
                    historical = geometry_metrics(masks["Refined (with D)"], proxy, missing, proxy & ~missing)
                    if abs(historical["hidden_dice"] - reference.loc[sid, "hidden_dice"]) > 1e-12:
                        raise ValueError(f"Archived score mismatch for {sid}")
                    if model is not None:
                        masks["Predecessor (no D)"] = predict_amodal(model, condition["condition"], v, missing, predecessor=True)
                truth = expert[row.case_id]
                for label, mask in masks.items():
                    value = geometry_metrics(mask, truth, missing, truth & ~missing)
                    if value["hidden_true_area"] == 0:
                        value.update(hidden_dice=np.nan, hidden_iou=np.nan, hidden_recall=np.nan)
                    records.append(dict(case_id=row.case_id, scenario_id=sid, direction=row.direction,
                                        severity=row.severity, method=label, **value))
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(records)
    scores.to_csv(output / "per_condition.csv", index=False)
    macro = scores.groupby(["method", "case_id"])[list(METRICS)].mean()
    summary = [
        dict(method=method, metric=metric, **summarize(rows[metric]))
        for method, rows in macro.groupby(level="method") for metric in METRICS
    ]
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    wide = macro.unstack("method")
    paired = [
        dict(baseline=method, metric=metric, **summarize(wide[metric]["Refined (with D)"] - wide[metric][method]))
        for method in scores.method.unique() if method != "Refined (with D)" for metric in METRICS
    ]
    pd.DataFrame(paired).to_csv(output / "paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__ or "Rescore the archived SUN-SEG geometry cohort.")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--predecessor", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rescore(args.inputs, args.benchmark, args.annotations, args.output, choose_device(args.device), args.predecessor)


if __name__ == "__main__":
    main()
