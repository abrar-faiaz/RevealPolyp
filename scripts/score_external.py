"""Score fixed external appearance predictions and generate paper results."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import lpips
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F


from revealpolyp.harmonization import harmonize_natural, harmonize_u8
from revealpolyp.metrics import nearest_fill, seam_pairs


OURS = "RevealPolyp"
RAW = "RevealPolyp before harmonization"
FROZEN = "Frozen Polyp-Gen"
FROZEN_HARM = "Frozen Polyp-Gen with harmonization"
NAVIER = "Navier–Stokes"
NEAREST = "Nearest extension"
SYN_METRICS = ("hidden_lpips", "missing_lpips", "hidden_mae", "missing_mae", "seam_gradient_mae",
               "hidden_psnr", "missing_psnr", "hidden_ssim", "missing_ssim")
NATIVE_METRICS = ("seam_jump", "seam_jump_p95", "step_1_8", "step_9_24")
LOWER_BETTER = {"hidden_lpips", "missing_lpips", "hidden_mae", "missing_mae", "seam_gradient_mae",
                *NATIVE_METRICS}
DISPLAY_NAMES = {
    "hidden_lpips": "Hidden LPIPS", "missing_lpips": "Missing LPIPS", "hidden_mae": "Hidden MAE",
    "missing_mae": "Missing MAE", "seam_gradient_mae": "Seam gradient error",
    "hidden_psnr": "Hidden PSNR", "missing_psnr": "Missing PSNR",
    "hidden_ssim": "Hidden SSIM", "missing_ssim": "Missing SSIM", "seam_jump": "Seam RGB jump",
    "seam_jump_p95": "95th percentile seam RGB jump", "step_1_8": "RGB step at 1 to 8 px",
    "step_9_24": "RGB step at 9 to 24 px",
}
def read_manifest(z, mode):
    with z.open(f"{mode}_manifest.csv") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))


def arrays(z, path):
    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def png(z, path):
    with Image.open(io.BytesIO(z.read(path))) as image:
        return np.asarray(image.convert("RGB"))


def prediction(row, method):
    folder = WORK / "predictions" / row["dataset"] / row["mode"] / method
    path = folder / (row["scene_id"] + ".png")
    log = path.with_suffix(".json")
    if not path.is_file() or not log.is_file():
        return None, None
    raw = path.read_bytes()
    meta = json.loads(log.read_text())
    if (meta["input_key"] != row["inference_key"] or meta["method"] != method
            or hashlib.sha256(raw).hexdigest() != meta["output_sha256"]):
        raise ValueError(f"Prediction integrity failed for {path}")
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image.convert("RGB")), meta["seconds"]


def synthetic_predictions(row, scene, *, allow_partial=False, primary=True):
    cond, mask = scene["condition"], scene["missing"]
    frozen, frozen_seconds = prediction(row, "frozen")
    harm = harmonize_u8
    result = {}
    if primary:
        output, seconds = prediction(row, "revealpolyp")
        if output is None:
            if allow_partial:
                return {}
            raise FileNotFoundError(f"Missing RevealPolyp prediction for {row['scene_id']}")
        result = {
            NAVIER: (cv2.inpaint(cond, mask.astype(np.uint8), 5, cv2.INPAINT_NS), None),
            NEAREST: (nearest_fill(cond, mask), None),
            RAW: (output, seconds),
            OURS: (harm(output, mask, cond), seconds),
        }
    if frozen is not None:
        result[FROZEN] = frozen, frozen_seconds
        result[FROZEN_HARM] = harm(frozen, mask, cond), frozen_seconds
    elif not allow_partial:
        raise FileNotFoundError(f"Missing frozen baseline for {row['scene_id']}")
    return result


def tensor256(images):
    x = torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float() / 127.5 - 1
    return F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)


@torch.inference_mode()
def spatial_lpips(model, preds, ref, masks):
    tensor = tensor256(np.stack(list(preds)))
    target = tensor256(ref[None]).expand(tensor.shape[0], -1, -1, -1)
    dist = model(tensor, target)[:, 0].cpu().numpy()
    return [[float((d * w).sum() / w.sum())
             for mask in masks
             for w in [cv2.resize(mask.astype(np.float32), d.shape[::-1], interpolation=cv2.INTER_AREA)]]
            for d in dist]


def synthetic_metrics(pred, ref, masks, lpi):
    p, r = pred.astype(np.float32) / 255., ref.astype(np.float32) / 255.
    if not np.array_equal(pred[~masks[0]], ref[~masks[0]]):
        raise AssertionError("Synthetic prediction overwrote observed pixels")
    diff = p - r
    _, ssim = structural_similarity(r, p, channel_axis=2, data_range=1.,
                                     win_size=7, full=True)
    ss = ssim.mean(axis=2)
    out = {}
    for name, mask, value in zip(("missing", "hidden"), masks, lpi):
        delta = diff[mask]
        support = ndi.binary_erosion(mask, structure=np.ones((7, 7), bool))
        out[name + "_mae"] = float(np.abs(delta).mean())
        out[name + "_psnr"] = float(-10 * np.log10(max(1e-12, (delta ** 2).mean())))
        out[name + "_ssim"] = float(ss[support].mean()) if support.any() else None
        out[name + "_lpips"] = value
    out["seam_gradient_mae"], out["seam_raw_jump"] = seam_pairs(p, r, masks[0])
    return out


def native_rgb(row, scene):
    output, seconds = prediction(row, "revealpolyp")
    if output is None:
        return None
    condition, mask = scene["native_condition"], scene["native_missing"]
    side = condition.shape[0]
    scaled = np.asarray(Image.fromarray(output).resize((side, side), Image.Resampling.BICUBIC))
    raw = condition.copy()
    raw[mask] = scaled[mask]
    # Keep the frozen archive geometry. Use trusted bright recorded tissue to
    # estimate the seam correction, so black aperture rims do not anchor it.
    observed = scene["native_protected"] & (condition.max(axis=2) > 24)
    after = harmonize_natural(raw, mask, observed)
    if not np.array_equal(raw[~mask], condition[~mask]) or not np.array_equal(after[~mask], condition[~mask]):
        raise AssertionError(f"Native synthesis would overwrite observed or protected pixels: {row['scene_id']}")
    return raw, after, observed, seconds


def native_measure(pred, condition, missing, observed):
    """Measure raw normalized RGB steps using the same pairs for both methods."""
    h, w = missing.shape
    ys, xs = np.where(missing)
    all_seam, inner, deep = [], [], []
    p = pred.astype(np.int16)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ny, nx = ys - dy, xs - dx
        ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        y, x, ny, nx = (q[ok] for q in (ys, xs, ny, nx))
        ok = observed[ny, nx]
        y, x, ny, nx = (q[ok] for q in (y, x, ny, nx))
        all_seam.append(np.abs(p[y, x] - p[ny, nx]).mean(axis=1))
        for step in range(1, 25):
            ny, nx = y + step * dy, x + step * dx
            ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            y, x, ny, nx = (q[ok] for q in (y, x, ny, nx))
            ok = missing[ny, nx]
            y, x, ny, nx = (q[ok] for q in (y, x, ny, nx))
            differences = np.abs(p[ny, nx] - p[ny - dy, nx - dx]).mean(axis=1)
            (inner if step <= 8 else deep).append(differences)
    seam = np.concatenate(all_seam) / 255.
    if not len(seam):
        raise ValueError("No bright recorded boundary pairs")
    scores = [float(np.concatenate(values).mean() / 255.) if any(len(v) for v in values) else None
              for values in (inner, deep)]
    return dict(seam_jump=float(seam.mean()), seam_jump_p95=float(np.quantile(seam, .95)),
                step_1_8=scores[0], step_9_24=scores[1], seam_pairs=len(seam),
                observed_pixels=int((~missing).sum()),
                outside_target_error_u8=int(np.abs(p[~missing] - condition[~missing]).max()))


def select_cols(row, mode):
    shared = ("dataset", "scene_id", "source_uid", "centre", "original_filename", "inference_seed")
    specific = (("direction", "severity", "actual_hidden_fraction") if mode == "synthetic"
                else ("boundary_family", "target_fraction", "target_in_frame_dark_pixels"))
    result = {k: row[k] for k in shared + specific}
    for key in set(specific) & {"severity", "actual_hidden_fraction", "target_fraction", "target_in_frame_dark_pixels"}:
        result[key] = float(result[key])
    return result


def measure_natural(z, rows, accepted, *, partial=False):
    records = []
    for row in rows:
        if row["scene_id"] not in accepted:
            continue
        scene = arrays(z, row["model_input_npz"])
        arrays_out = native_rgb(row, scene)
        if arrays_out is None and partial:
            continue
        if arrays_out is None:
            raise FileNotFoundError(f"Missing natural scene {row['scene_id']}")
        raw, after, observed, seconds = arrays_out
        for method, pred in ((RAW, raw), (OURS, after)):
            scores = native_measure(pred, scene["native_condition"], scene["native_missing"], observed)
            records.append(dict(select_cols(row, "natural"), method=method, seconds=seconds, **scores))
    frame = pd.DataFrame(records)
    if not partial:
        assert frame.scene_id.nunique() == len(accepted)
        assert frame.outside_target_error_u8.max() == 0
    return frame


def reusable_primary_scores(file, dataset, rows):
    if not file.is_file():
        return []
    data = pd.read_csv(file)
    data = data[data.method.isin({RAW, OURS, NAVIER, NEAREST})]
    ids = {r["scene_id"]: int(r["inference_seed"]) for r in rows}
    if (len(data) != len(rows) * 4 or data.duplicated(["scene_id", "method"]).any()
            or set(data.scene_id) != ids.keys() or set(data.dataset) != {dataset}
            or any(ids[sid] != seed for sid, seed in zip(data.scene_id, data.inference_seed))):
        return []
    evaluated = file.stat().st_mtime
    folder = WORK / "predictions" / dataset / "synthetic/revealpolyp"
    for sid in ids:
        for suffix in (".png", ".json"):
            input_file = folder / (sid + suffix)
            if not input_file.is_file() or input_file.stat().st_mtime > evaluated:
                return []
    if INPUT.stat().st_mtime > evaluated:
        return []
    return data.to_dict("records")


def analyze(dataset, *, partial=False):
    analysis = WORK / "analysis" / dataset
    analysis.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    lp = lpips.LPIPS(net="alex", version="0.1", spatial=True, verbose=False).eval()
    with ZipFile(INPUT) as z:
        synthetic = [r for r in read_manifest(z, "synthetic") if r["dataset"] == dataset]
        natural = [r for r in read_manifest(z, "natural") if r["dataset"] == dataset]
        decisions = pd.read_csv(REVIEW, keep_default_na=False)
        accepted = set(decisions.loc[decisions.decision == "include", "scene_id"])
        synth_count = 0
        synth_records = [] if partial else reusable_primary_scores(
            analysis / "synthetic_per_scene_pilot.csv", dataset, synthetic)
        primary = not synth_records
        if not primary:
            print(f"{dataset}: reusing {len(synth_records)} verified primary and classical score rows", flush=True)
        for row in synthetic:
            scene = arrays(z, row["model_input_npz"])
            preds = synthetic_predictions(row, scene, allow_partial=partial, primary=primary)
            if not preds:
                continue
            ref = arrays(z, row["evaluation_only_npz"])
            masks = scene["missing"], ref["hidden"]
            lpis = spatial_lpips(lp, [v[0] for v in preds.values()], ref["reference"], masks)
            for (method, (out, seconds)), distances in zip(preds.items(), lpis):
                scores = synthetic_metrics(out, ref["reference"], masks, distances)
                synth_records.append(dict(select_cols(row, "synthetic"), method=method, seconds=seconds, **scores))
            synth_count += 1
            if not partial and synth_count % 48 == 0:
                print(f"{dataset}: scored {synth_count}/{len(synthetic)} synthetic scenes", flush=True)
        native_data = measure_natural(z, natural, accepted, partial=partial)
    synth_data = pd.DataFrame(synth_records)
    native_count = native_data.scene_id.nunique() if len(native_data) else 0
    if not partial:
        assert synth_count == len(synthetic) and native_count == len(accepted)
        assert synth_data.groupby("method").size().nunique() == 1
        assert native_data.outside_target_error_u8.max() == 0
    tag = "_pilot" if partial else ""
    synth_data.to_csv(analysis / f"synthetic_per_scene{tag}.csv", index=False)
    native_data.to_csv(analysis / f"natural_per_image{tag}.csv", index=False)
    print(f"{dataset}: {synth_count} synthetic and {native_count} natural scored", flush=True)


def image_average(data, metric):
    return data.groupby(["centre", "source_uid"])[metric].mean().dropna()


def paired_effect(data, comparator, metric, *, n_boot=10000):
    left = image_average(data[data.method == comparator], metric)
    right = image_average(data[data.method == OURS], metric)
    pair = pd.concat([left.rename("comparator"), right.rename("ours")], axis=1).dropna()
    if not len(pair):
        return None
    d = pair.comparator - pair.ours
    if metric not in LOWER_BETTER:
        d = -d
    by_centre = [g.to_numpy() for _, g in d.groupby(level=0)]
    rng = np.random.default_rng(23)
    boot = sum(rng.choice(cl, size=(n_boot, len(cl)), replace=True).sum(axis=1) for cl in by_centre) / len(d)
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(metric=DISPLAY_NAMES[metric], comparator=comparator, images=len(d),
                comparator_mean=float(pair.comparator.mean()), revealpolyp_mean=float(pair.ours.mean()),
                paired_improvement=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                images_improved=int((d > 0).sum()))


def natural_effects(native):
    groups = [("All", native), *list(native.groupby("boundary_family"))]
    return [dict(group=name, **outcome) for name, data in groups for mt in NATIVE_METRICS
            if (outcome := paired_effect(data, RAW, mt))]


def summarize(dataset):
    analysis = WORK / "analysis" / dataset
    synth = pd.read_csv(analysis / "synthetic_per_scene.csv", keep_default_na=False, na_values=[""])
    native = pd.read_csv(analysis / "natural_per_image.csv", keep_default_na=False, na_values=[""])
    synth["centre"] = synth.centre.fillna("")
    native["centre"] = native.centre.fillna("")
    out = ART / dataset
    out.mkdir(parents=True, exist_ok=True)
    means, effects = [], []
    synthetic_groups = [("All", synth)]
    synthetic_groups += [(f"Hidden {int(frac * 100)}%", d) for frac, d in synth.groupby("severity")]
    synthetic_groups += [(centre, d) for centre, d in synth.groupby("centre") if centre]
    for split, data in synthetic_groups:
        for method, g in data.groupby("method", sort=False):
            mean = {DISPLAY_NAMES[name]: image_average(g, name).mean() for name in SYN_METRICS}
            means.append(dict(group=split, method=method, images=g.source_uid.nunique(), scenes=len(g), **mean))
        for comparator in (FROZEN, FROZEN_HARM, NAVIER, NEAREST, RAW):
            for mt in ("hidden_lpips", "hidden_mae", "missing_lpips", "seam_gradient_mae"):
                effects.append(dict(group=split, **paired_effect(data, comparator, mt)))
    native_comparisons = natural_effects(native)
    pd.DataFrame(means).to_csv(out / "synthetic_results.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "synthetic_paired_intervals.csv", index=False)
    pd.DataFrame(native_comparisons).to_csv(out / "natural_results.csv", index=False)
    synth.to_csv(out / "synthetic_per_scene.csv", index=False)
    native.to_csv(out / "natural_per_image.csv", index=False)
    review = pd.read_csv(REVIEW, keep_default_na=False)
    review.to_csv(out / "natural_review.csv", index=False)
    summary = dict(dataset=dataset, synthetic_images=int(synth.source_uid.nunique()),
                   synthetic_scenes=int(synth.scene_id.nunique()), natural_screened=len(review),
                   natural_accepted=int(native.source_uid.nunique()),
                   natural_family_counts=dict(Counter(native[native.method == OURS].boundary_family)),
                   synthetic_means=[r for r in means if r["group"] == "All"],
                   synthetic_effects=[r for r in effects if r["group"] == "All"],
                   all_natural=native_comparisons, max_observed_error=int(native.outside_target_error_u8.max()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (list, dict))}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("PolypGen", "Kvasir-SEG"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    INPUT, WORK, REVIEW = args.inputs, args.output, args.review
    ART = WORK / 'tables'
    analyze(args.dataset, partial=args.partial)
    if not args.partial:
        summarize(args.dataset)
