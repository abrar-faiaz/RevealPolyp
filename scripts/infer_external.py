import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from revealpolyp.appearance import load_generator
from revealpolyp.io import choose_device, write_png


def rows(archive, mode):
    with archive.open(f"{mode}_manifest.csv") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))


def load_review(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {r["scene_id"] for r in csv.DictReader(f) if r["decision"] == "include"}


def valid_output(path, metadata):
    log = path.with_suffix(".json")
    if not path.is_file() or not log.is_file():
        return False
    try:
        record = json.loads(log.read_text())
        return (
            all(record.get(key) == value for key, value in metadata.items())
            and hashlib.sha256(path.read_bytes()).hexdigest() == record.get("output_sha256")
        )
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description="Replay appearance on exported external conditions.")
    parser.add_argument("dataset", choices=("PolypGen", "Kvasir-SEG"))
    parser.add_argument("mode", choices=("synthetic", "natural"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.frozen and not args.weights:
        parser.error("Pass --weights for RevealPolyp or use --frozen for the control.")
    if args.mode == "natural" and not args.review:
        parser.error("The natural cohort requires an input screening CSV via --review.")
    method = "frozen" if args.frozen else "revealpolyp"
    model_key = hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights and not args.frozen else "frozen"
    model_key += ":" + str(args.backbone.resolve() if args.backbone else "pinned")
    device = choose_device(args.device)
    folder = args.output / "predictions" / args.dataset / args.mode / method
    with ZipFile(args.inputs) as archive:
        samples = [r for r in rows(archive, args.mode) if r["dataset"] == args.dataset]
        if args.review:
            approved = load_review(args.review)
            if not approved <= {r["scene_id"] for r in samples}:
                raise ValueError("The review CSV contains IDs absent from this export.")
            samples = [r for r in samples if r["scene_id"] in approved]
        samples = samples[:args.limit]
        if not samples:
            raise ValueError("No matching conditions.")
        generate = None
        for index, row in enumerate(samples, 1):
            sid = row["scene_id"]
            if Path(sid).name != sid or sid in {".", ".."}:
                raise ValueError(f"Invalid scene ID {sid!r}")
            path = folder / f"{sid}.png"
            metadata = dict(seed=int(row["inference_seed"]), steps=20, guidance=3.5,
                            method=method, input_key=row["inference_key"], model_key=model_key)
            if valid_output(path, metadata):
                continue
            if generate is None:
                generate = load_generator(args.weights, args.backbone, device, frozen=args.frozen)
            with np.load(io.BytesIO(archive.read(row["model_input_npz"])), allow_pickle=False) as data:
                start = time.monotonic()
                rgb = generate(data["condition"], data["missing"], metadata["seed"])
                metadata["seconds"] = time.monotonic() - start
            temporary = path.with_name(path.stem + ".tmp.png")
            write_png(temporary, rgb)
            metadata["output_sha256"] = hashlib.sha256(temporary.read_bytes()).hexdigest()
            temporary.replace(path)
            log = path.with_suffix(".json")
            pending = log.with_suffix(".json.part")
            pending.write_text(json.dumps(metadata) + "\n")
            pending.replace(log)
            print(f"{index}/{len(samples)} {sid}", flush=True)


if __name__ == "__main__":
    main()
