"""Evaluate one or both CLIP-Count variants with the same counting protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from count import load_counter, predict_density
from util.constant import SCALE_FACTOR


def fsc_dataset(root, split, **kwargs):
    from util.FSC147 import FSC147

    return FSC147(
        split, data_dir=root, additional_prompt=False, shuffle=False,
        precomputed_density=False, **kwargs,
    )


def shanghaitech_dataset(root):
    from util.ShanghaiTech import ShanghaiTech

    return ShanghaiTech(root, split="test", part="B")


def evaluate(model, loader, dataset, device, window_batch, label):
    rows = []
    for index, sample in enumerate(tqdm(loader, desc=label, leave=False)):
        if dataset == "fsc":
            image, target, _, _, prompt = sample
            gt_count = round(target.sum().item() / SCALE_FACTOR)
            image_id = loader.dataset.idx_running_set[index]
        else:
            image, gt_count = sample
            prompt = "people"
            image_id = loader.dataset.img_names[index]
        grid = predict_density(model, image, prompt, device, window_batch)
        rows.append({
            "image_id": image_id, "prompt": prompt,
            "target": gt_count, "count": grid.sum().item(),
        })
    errors = np.array([row["count"] - row["target"] for row in rows])
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError(f"{label}: empty dataset or non-finite predictions")
    return {
        "n": len(rows),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
    }, rows


def fsc_small_dense_metrics(rows, annotations):
    """Measure relative count error on small-object FSC validation scenes."""
    errors = []
    relative_errors = []
    for row in rows:
        target = row["target"]
        if target < 80:
            continue
        boxes = annotations[row["image_id"]]["box_examples_coordinates"]
        sizes = [
            np.sqrt(abs((box[2][0] - box[0][0]) * (box[2][1] - box[0][1])))
            for box in boxes
        ]
        if sizes and np.median(sizes) <= 32:
            error = row["count"] - target
            errors.append(error)
            relative_errors.append(abs(error) / target)
    if not errors:
        return {}
    return {
        "small_dense_n": len(errors),
        "small_dense_relative_mae": float(np.mean(relative_errors)),
        "small_dense_mae": float(np.mean(np.abs(errors))),
        "small_dense_bias": float(np.mean(errors)),
    }


def paired_deltas(scores):
    clip_rows = scores["clip"]["predictions"]
    siglip_rows = scores["siglip2"]["predictions"]
    clip_keys = [(row["image_id"], row["target"]) for row in clip_rows]
    siglip_keys = [(row["image_id"], row["target"]) for row in siglip_rows]
    if clip_keys != siglip_keys:
        raise ValueError("Models must be evaluated on the same ordered samples")

    def errors(rows):
        return np.array([row["count"] - row["target"] for row in rows])

    def metrics(values):
        return np.stack([
            np.abs(values).mean(axis=-1),
            np.sqrt(np.square(values).mean(axis=-1)),
        ], axis=-1)

    clip_error, siglip_error = errors(clip_rows), errors(siglip_rows)
    point = metrics(siglip_error) - metrics(clip_error)
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(40):
        pairs = rng.integers(len(clip_rows), size=(250, len(clip_rows)))
        draws.append(metrics(siglip_error[pairs]) - metrics(clip_error[pairs]))
    lower, upper = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    return {
        name: {"delta": float(delta), "ci95": [float(low), float(high)]}
        for name, delta, low, high in zip(("mae", "rmse"), point, lower, upper)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsc-root", type=Path)
    parser.add_argument("--shanghaitech-root", type=Path)
    parser.add_argument("--fsc-splits", nargs="+", default=("val", "test"), choices=("val", "test"))
    parser.add_argument("--clip-checkpoint", type=Path)
    parser.add_argument("--siglip2-checkpoint", type=Path)
    parser.add_argument("--clip-cache")
    parser.add_argument("--siglip2-cache")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--window-batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.fsc_root or args.shanghaitech_root):
        parser.error("Specify at least one dataset root")
    if not (args.clip_checkpoint or args.siglip2_checkpoint):
        parser.error("Specify at least one checkpoint")
    device = torch.device(args.device)

    datasets = {}
    if args.fsc_root:
        for split in args.fsc_splits:
            datasets[f"fsc_{split}"] = fsc_dataset(args.fsc_root, split, resize_val=False)
    if args.shanghaitech_root:
        datasets["shanghaitech_b_test"] = shanghaitech_dataset(args.shanghaitech_root)
    loaders = {
        name: DataLoader(dataset, batch_size=None, num_workers=args.workers)
        for name, dataset in datasets.items()
    }
    report = {
        "protocol": "clip-count-sliding-window-384-stride-128",
        "device": str(device),
        "window_batch": args.window_batch,
        "variants": {},
    }
    for variant, ckpt, cache_dir in (
        ("clip", args.clip_checkpoint, args.clip_cache),
        ("siglip2", args.siglip2_checkpoint, args.siglip2_cache),
    ):
        if ckpt is None:
            continue
        with ckpt.open("rb") as file:
            sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        model = load_counter(ckpt, variant, device, cache_dir)
        scores = {}
        for name, loader in loaders.items():
            stats, rows = evaluate(
                model, loader, "fsc" if name.startswith("fsc") else "shanghaitech",
                device, args.window_batch, f"{variant} {name}",
            )
            scores[name] = {**stats, "predictions": rows}
            print(json.dumps({"variant": variant, "split": name, **stats}), flush=True)
        report["variants"][variant] = {
            "checkpoint": ckpt.name, "checkpoint_sha256": sha256, "scores": scores,
        }
        del model
    if len(report["variants"]) == 2:
        report["paired_siglip2_minus_clip"] = {
            name: paired_deltas({
                variant: result["scores"][name] for variant, result in report["variants"].items()
            })
            for name in datasets
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".part")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
