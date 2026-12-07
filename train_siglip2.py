"""Train the CLIP-Count projections, interaction blocks and density decoder."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import imgaug
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from count import counter_state, load_counter, siglip2_model
from evaluate import evaluate, fsc_dataset, fsc_small_dense_metrics
from models.contrastive_loss import ContrastiveLoss
from models.siglip2 import SIGLIP2_CHECKPOINTS
from util.constant import SCALE_FACTOR
from util.crowd_band import CrowdBandAugmentation
from util.paired_count import PairedCountAugmentation


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
    imgaug.seed(seed)
    cv2.setNumThreads(0)



class CounterEMA:
    """Average the trainable counting weights without duplicating the backbone."""

    def __init__(self, parameters, decay):
        self.parameters = parameters
        self.averages = {name: value.detach().clone() for name, value in parameters.items()}
        self.decay = decay

    @torch.no_grad()
    def update(self):
        for name, value in self.parameters.items():
            self.averages[name].lerp_(value.detach(), 1.0 - self.decay)

    @contextmanager
    def applied(self):
        with torch.no_grad():
            originals = {name: value.detach().clone() for name, value in self.parameters.items()}
            for name, value in self.parameters.items():
                value.copy_(self.averages[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, value in self.parameters.items():
                    value.copy_(originals[name])



def dense_image_indices(dataset, min_objects=200, manifest=None):
    """Choose replay images from a training manifest or a dense 384-pixel span."""
    if manifest is not None:
        names = manifest.read_text().split()
        positions = {name: index for index, name in enumerate(dataset.idx_running_set)}
        if dataset.split != "train" or not names or len(names) != len(set(names)) or set(names) - positions.keys():
            raise ValueError("A replay manifest must list unique FSC training images.")
        return [positions[name] for name in names]
    result = []
    for index, image in enumerate(dataset.idx_running_set):
        xs = sorted(x for x, _ in dataset.annotations[image]["points"])
        if any(right - left < 384 for left, right in zip(xs, xs[min_objects - 1:])):
            result.append(index)
    return result


def train(args):
    start = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    imgaug.seed(args.seed)
    cv2.setNumThreads(0)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    training = fsc_dataset(
        args.fsc_root, "train", density_sigma=args.density_sigma,
        mosaic_probability=args.mosaic_probability, mosaic_photometric=args.mosaic_photometric,
        mosaic_min_crop=args.mosaic_min_crop,
    )
    crowd_band = None
    if args.crowd_band != "off":
        source_ids = None
        if args.crowd_source_manifest is not None:
            source_ids = args.crowd_source_manifest.read_text().split()
        category_groups = (json.loads(args.crowd_category_manifest.read_text())["groups"]
                           if args.crowd_category_manifest is not None else None)
        count_matching = (json.loads(args.crowd_match_manifest.read_text())
                          if args.crowd_match_manifest is not None else None)
        crowd_band = CrowdBandAugmentation(
            training, args.crowd_band, args.crowd_fraction, args.density_sigma, args.seed,
            scales=args.crowd_scales, placement=args.crowd_placement, source_ids=source_ids,
            layout=args.crowd_layout, photometric=args.crowd_photometric,
            category_groups=category_groups, category_fraction=args.crowd_category_fraction,
            count_matching=count_matching,
        )
    paired = None
    if args.paired_mode != "off":
        paired = PairedCountAugmentation(
            training, args.paired_manifest, args.paired_mode, args.paired_fraction,
            args.density_sigma, args.seed, real_fraction=args.paired_real_fraction,
            repeat_prompt=args.paired_repeat_prompt, people_fraction=args.paired_people_fraction,
            synthetic_layout=args.paired_layout, negative_fraction=args.paired_negative_fraction,
            negative_policy=args.paired_negative_policy, local_fraction=args.paired_local_fraction,
            equal_local_counts=args.paired_equal_local_counts,
        )
    train_images = len(training)
    dense_images = 0
    if args.dense_repeat:
        indices = dense_image_indices(training, manifest=args.dense_replay_manifest)
        dense_images = len(indices)
        training = ConcatDataset((training, Subset(training, indices * args.dense_repeat)))
    validation = fsc_dataset(args.fsc_root, "val", resize_val=False)
    training_loader = DataLoader(
        training, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(args.seed),
        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation, batch_size=None, num_workers=args.workers,
        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda",
    )

    if args.init_checkpoint:
        model = load_counter(args.init_checkpoint, "siglip2", device, args.cache_dir)
        architecture = {
            "siglip2_size": model.siglip2.size,
            "vision_feature_layer": model.siglip2.vision_feature_layer,
            "fim_heads": model.fim_num_heads,
            "fim_depths": model.fim_depths,
        }
        for name, value in architecture.items():
            requested = getattr(args, name)
            if name == "fim_depths" and requested is not None:
                requested = tuple(requested)
            if requested is not None and requested != value:
                raise ValueError(f"{name} does not match the initialization checkpoint")
            setattr(args, name, value)
        prompts_enabled = model.siglip2.visual_prompt is not None
        if prompts_enabled != args.prompt_tuning:
            raise ValueError("The initialization checkpoint and --prompt-tuning must agree")
        if prompts_enabled:
            visual = model.siglip2.visual_prompt.shape
            context = model.siglip2.learnable_context.shape
            for name, value in (("vpt_depth", visual[0]), ("vpt_width", visual[1]), ("coop_width", context[0])):
                requested = getattr(args, name)
                if requested is not None and requested != value:
                    raise ValueError(f"{name} does not match the initialization checkpoint")
                setattr(args, name, value)
    else:
        args.vpt_width = 20 if args.vpt_width is None else args.vpt_width
        args.vpt_depth = 10 if args.vpt_depth is None else args.vpt_depth
        args.coop_width = 2 if args.coop_width is None else args.coop_width
        model = siglip2_model(
            args.cache_dir, prompt_tuning=args.prompt_tuning, vpt_width=args.vpt_width,
            vpt_depth=args.vpt_depth, coop_width=args.coop_width,
            vision_feature_layer=args.vision_feature_layer,
            fim_heads=args.fim_heads or 4, fim_depths=args.fim_depths or (1, 1),
            size=args.siglip2_size or "base-224",
        ).to(device)
        args.siglip2_size = model.siglip2.size
        args.vision_feature_layer = model.siglip2.vision_feature_layer
        args.fim_heads = model.fim_num_heads
        args.fim_depths = model.fim_depths
        if not args.upstream_recipe:
            # The earlier lightweight recipe uses a sparse density prior.
            torch.nn.init.constant_(model.density_decoder.final_conv[0].bias, -4.6)
    if args.density_head is not None and args.density_head != model.density_decoder.variant:
        if args.resume_optimizer:
            raise ValueError("Use a fresh optimizer to change the density head architecture")
        model.density_decoder.configure_variant(args.density_head)
    args.density_head = model.density_decoder.variant
    if args.initial_density_bias is not None:
        torch.nn.init.constant_(model.density_decoder.final_conv[0].bias, args.initial_density_bias)
    if args.decoder_only:
        model.requires_grad_(False)
        model.density_decoder.requires_grad_(True)
    if args.text_only:
        model.requires_grad_(False)
        model.text_feat_proj.requires_grad_(True)
        model.siglip2.learnable_context.requires_grad_(True)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    allowed = (
        "text_feat_proj.", "patch_feat_proj.", "patch_feat_proj_contrast.",
        "decoder_ln_pre.", "fim_blocks.", "decoder_norm.", "density_decoder.",
        "siglip2.visual_prompt", "siglip2.vpt_proj.", "siglip2.vpt_norm.", "siglip2.learnable_context",
    )
    if not trainable or any(not name.startswith(allowed) for name in trainable):
        raise RuntimeError("Unexpected trainable parameters")
    parameter_count = sum(p.numel() for p in trainable.values())
    print(json.dumps({
        "train_images": train_images, "train_samples_per_epoch": len(training),
        "dense_images": dense_images, "val_images": len(validation),
        "trainable_parameters": parameter_count, "torch": torch.__version__,
        "args": vars(args),
    }, default=str), flush=True)

    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    if args.upstream_recipe:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.33)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.1,
        )
    contrastive = ContrastiveLoss()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    recipe = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {"fsc_root", "cache_dir", "output_dir", "init_checkpoint"}
    }
    if args.init_checkpoint:
        with args.init_checkpoint.open("rb") as source:
            recipe["initial_checkpoint_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if paired is not None:
        with args.paired_manifest.open("rb") as source:
            recipe["paired_manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if args.crowd_source_manifest is not None:
        with args.crowd_source_manifest.open("rb") as source:
            recipe["crowd_source_manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if args.crowd_match_manifest is not None:
        with args.crowd_match_manifest.open("rb") as source:
            recipe["crowd_match_manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if args.crowd_category_manifest is not None:
        with args.crowd_category_manifest.open("rb") as source:
            recipe["crowd_category_manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if args.dense_replay_manifest is not None:
        with args.dense_replay_manifest.open("rb") as source:
            recipe["dense_replay_manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    recipe_json = json.dumps(recipe, sort_keys=True)
    ema = CounterEMA(trainable, args.ema_decay) if args.ema_decay else None
    if args.resume_optimizer:
        state = torch.load(
            args.init_checkpoint.with_suffix(".optimizer.pt"), map_location="cpu", weights_only=True,
        )
        if state["checkpoint_sha256"] != recipe["initial_checkpoint_sha256"]:
            raise ValueError("Optimizer state does not match the initialization checkpoint")
        if "raw_parameters" in state:
            with torch.no_grad():
                for name, value in trainable.items():
                    value.copy_(state["raw_parameters"][name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
            group["initial_lr"] = args.lr
        scheduler.base_lrs = [args.lr] * len(optimizer.param_groups)
    validation_mae = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "clipcount-siglip2-b16-224.safetensors"
    if checkpoint.exists():
        raise FileExistsError(f"Choose a new output directory. {checkpoint} already exists.")

    for epoch in range(1, args.epochs + 1):
        model.train(not (args.decoder_only or args.text_only))
        if args.decoder_only:
            model.density_decoder.train()
        contrast_only = epoch <= args.contrast_pre_epochs
        active_pairs = None if args.paired_contrast_only and not contrast_only else paired
        running_loss = torch.zeros((), device=device)
        steps = tqdm(training_loader, desc=f"epoch {epoch}/{args.epochs}", mininterval=10)
        for batch_index, (images, targets, _, _, prompts) in enumerate(steps):
            occupied, count_only = None, {}
            if args.crowd_first and active_pairs is not None:
                prompts, occupied = crowd_band.apply(images, targets, prompts, return_mask=True)
                prompts, _, count_only = active_pairs.apply(images, targets, prompts, excluded=occupied)
            else:
                if active_pairs is not None:
                    prompts, occupied, count_only = active_pairs.apply(images, targets, prompts)
                if crowd_band is not None:
                    prompts = crowd_band.apply(images, targets, prompts, occupied)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if count_only:
                count_indices = torch.tensor(list(count_only), device=device)
                count_values = torch.tensor(list(count_only.values()), device=device, dtype=torch.float32)
                has_density = torch.ones(len(images), device=device, dtype=torch.bool)
                has_density[count_indices] = False
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if contrast_only:
                    patches, text = model(images, prompts, contrast_only=True)
                else:
                    density, info = model(images, prompts, return_extra=True)
                    if count_only:
                        regression = F.mse_loss(density.float()[has_density], targets[has_density])
                    else:
                        regression = F.mse_loss(density.float(), targets)
                    patches, text = info["patch_embedding_contrast"], info["text_embedding"]
            if contrast_only or not args.upstream_recipe:
                alignment = contrastive(patches.float(), None, text.float(), None, targets.clone())

            if contrast_only:
                loss = args.contrast_weight * alignment
            elif args.upstream_recipe:
                # The upstream mask scales the already reduced MSE.
                loss = regression * np.random.binomial(1, 0.8, size=(384, 384)).mean()
            else:
                loss = regression + args.contrast_weight * alignment
            if not contrast_only and args.count_weight:
                predicted = density.float().sum(dim=(-2, -1)) / SCALE_FACTOR
                actual = targets.sum(dim=(-2, -1)) / SCALE_FACTOR
                if count_only:
                    actual[count_indices] = count_values
                if args.count_normalization in {"absolute", "absolute-spatial"}:
                    count_error = (predicted - actual) / 50.0
                    beta = 0.25
                else:
                    count_error = (predicted - actual) / (actual + 10).sqrt()
                    beta = 1.0
                mass_loss = F.smooth_l1_loss(count_error, torch.zeros_like(count_error), beta=beta)
                if args.count_normalization == "absolute-spatial":
                    # Smooth L1 on four local counts complements the crop total.
                    cell_area = (density.shape[-2] // 2) * (density.shape[-1] // 2)
                    local_residual = F.avg_pool2d(
                        (density.float() - targets).unsqueeze(1),
                        kernel_size=(density.shape[-2] // 2, density.shape[-1] // 2),
                    ) * (cell_area / (SCALE_FACTOR * 25.0))
                    local_loss = F.smooth_l1_loss(
                        local_residual, torch.zeros_like(local_residual), beta=0.25,
                    )
                    mass_loss = 0.6 * mass_loss + 0.4 * local_loss
                loss = loss + args.count_weight * mass_loss
            loss.backward()
            if args.prompt_tuning and not args.decoder_only and epoch == 1 and batch_index == 0:
                for prompt in (model.siglip2.visual_prompt, model.siglip2.learnable_context):
                    if not prompt.requires_grad:
                        continue
                    grad = prompt.grad
                    if grad is None or not grad.isfinite().all() or not grad.count_nonzero():
                        raise RuntimeError("Prompt tuning produced no finite, nonzero gradient")
            optimizer.step()
            if ema is not None:
                ema.update()
            running_loss += loss.detach()
        scheduler.step()
        mean_loss = (running_loss / len(training_loader)).item()
        if not np.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        stats = {"epoch": epoch, "loss": mean_loss, "seconds": round(time.monotonic() - start)}
        if crowd_band is not None:
            stats["crowd_views_total"] = crowd_band.num_views
            stats["crowd_points_total"] = crowd_band.num_points
            if args.crowd_match_manifest is not None:
                stats["crowd_replaced_views_total"] = crowd_band.num_replaced_views
            if crowd_band.category_views:
                stats["crowd_category_views"] = dict(crowd_band.category_views)
            if args.crowd_photometric:
                stats["crowd_photometric_views_total"] = crowd_band.num_photometric_views
        if paired is not None:
            stats["paired_examples"] = dict(paired.stats)
        val = None
        save_checkpoint = contrast_only and epoch == args.epochs
        if not contrast_only and (epoch % args.val_every == 0 or epoch == args.epochs):
            with ema.applied() if ema is not None else nullcontext():
                val, rows = evaluate(
                    model.eval(), validation_loader, "fsc", device, args.window_batch, "FSC-147 val",
                )
            errors = np.array([row["count"] - row["target"] for row in rows])
            dense = np.array([row["target"] >= 300 for row in rows])
            val["bias"] = float(errors.mean())
            val.update(fsc_small_dense_metrics(rows, validation.annotations))
            if dense.any():
                val["dense_mae"] = float(np.abs(errors[dense]).mean())
            stats["validation"] = val
            if val["mae"] < validation_mae:
                validation_mae = val["mae"]
                save_checkpoint = True
        snapshot = None
        if args.keep_validation_checkpoints and val is not None:
            snapshot = args.output_dir / "validation" / f"epoch-{epoch:04d}" / checkpoint.name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
        if save_checkpoint or snapshot is not None:
            destination = checkpoint if save_checkpoint else snapshot
            tmp = destination.with_suffix(".part")
            weights = counter_state(model)
            if ema is not None:
                weights.update({name: value.cpu().contiguous() for name, value in ema.averages.items()})
            save_file(weights, tmp, metadata={
                "format": "clipcount-siglip2-v1", "backbone": model.siglip2.model_id,
                "revision": model.siglip2.revision, "epoch": str(epoch),
                "prompt_tuning": str(args.prompt_tuning).lower(),
                "density_head": args.density_head,
                "vpt_width": str(args.vpt_width or 20), "vpt_depth": str(args.vpt_depth or 10),
                "coop_width": str(args.coop_width or 2),
                "vision_feature_layer": str(args.vision_feature_layer),
                "fim_heads": str(args.fim_heads),
                "fim_depths": json.dumps(args.fim_depths),
                "trainable_parameters": str(parameter_count),
                "training": recipe_json,
                "validation": json.dumps(val, sort_keys=True),
            })
            if args.save_optimizer:
                with tmp.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                opt_file = destination.with_suffix(".optimizer.pt")
                opt_tmp = opt_file.with_suffix(".part")
                optimizer_state = {
                    "checkpoint_sha256": digest,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                }
                if ema is not None:
                    optimizer_state["raw_parameters"] = {
                        name: value.detach().cpu() for name, value in trainable.items()
                    }
                torch.save(optimizer_state, opt_tmp)
                opt_tmp.replace(opt_file)
            tmp.replace(destination)
            if save_checkpoint:
                stats["checkpoint" if val is None else "best_checkpoint"] = str(checkpoint)
            if snapshot is not None:
                if destination != snapshot:
                    snapshot.hardlink_to(destination)
                    if args.save_optimizer:
                        snapshot.with_suffix(".optimizer.pt").hardlink_to(opt_file)
                stats["validation_checkpoint"] = str(snapshot)
        print(json.dumps(stats), flush=True)
        with (args.output_dir / "train_metrics.jsonl").open("a") as output:
            output.write(json.dumps(stats) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsc-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--val-every", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--window-batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--contrast-weight", type=float)
    parser.add_argument("--contrast-pre-epochs", type=int, default=0)
    parser.add_argument("--prompt-tuning", action="store_true", help="Enable the official VPT and CoOp sizes.")
    parser.add_argument("--vpt-width", type=int)
    parser.add_argument("--vpt-depth", type=int)
    parser.add_argument("--coop-width", type=int)
    parser.add_argument("--siglip2-size", choices=tuple(SIGLIP2_CHECKPOINTS),
                        help="Pinned SigLIP 2 encoder variant. Defaults to base-224 for fresh training.")
    parser.add_argument("--vision-feature-layer", type=int,
                        help="One-based SigLIP 2 vision block for dense features.")
    parser.add_argument("--fim-heads", type=int, choices=(2, 4, 8))
    parser.add_argument("--fim-depths", nargs=2, type=int, metavar=("COARSE", "FINE"))
    parser.add_argument("--density-head", choices=("original", "spatial", "gain", "mass"))
    parser.add_argument("--decoder-only", action="store_true", help="Freeze all stages before the density decoder.")
    parser.add_argument("--text-only", action="store_true",
                        help="Train CoOp and the counting text projection from a prompt-tuned checkpoint.")
    parser.add_argument("--initial-density-bias", type=float, help="Optional sigmoid logit bias for a fresh density phase.")
    parser.add_argument("--density-sigma", type=float, default=1.0, help="Gaussian sigma for training point maps.")
    parser.add_argument("--count-weight", type=float, default=0.0, help="Normalized crop-count loss weight.")
    parser.add_argument(
        "--count-normalization", choices=("sqrt", "absolute", "absolute-spatial"), default="sqrt",
    )
    parser.add_argument("--dense-repeat", type=int, default=0,
                        help="Extra copies of training images with 200 objects in a 384px span.")
    parser.add_argument("--mosaic-min-crop", type=int, default=150,
                        help="Minimum side of an FSC source crop before resizing to a mosaic tile.")
    parser.add_argument("--dense-replay-manifest", type=Path,
                        help="Optional unique FSC training image IDs to replay with --dense-repeat.")
    parser.add_argument("--mosaic-probability", type=float, default=0.3, help="FSC training self-mosaic probability.")
    parser.add_argument("--mosaic-photometric", action="store_true",
                        help="Use the existing appearance transforms on FSC self-mosaic tiles.")
    parser.add_argument("--crowd-band", choices=("off", "native", "dense"), default="off",
                        help="Replace a fraction of crops with FSC people views. Dense mode shrinks the top-row donors 3x.")
    parser.add_argument("--crowd-scales", type=float, nargs=2, default=(3.0, 3.0),
                        metavar=("MIN", "MAX"), help="Dense donor shrink factor range.")
    parser.add_argument("--crowd-placement", choices=("top", "perspective", "random"), default="top",
                        help="Place the crowd strip at the top, upper half, or any valid row.")
    parser.add_argument("--crowd-layout", choices=("tiles", "strips", "interleaved"), default="tiles",
                        help="Use square donors, two contiguous strips, or interleaved donor halves.")
    parser.add_argument("--crowd-photometric", action="store_true",
                        help="Jitter brightness, contrast and saturation on synthetic crowd views.")
    parser.add_argument("--crowd-first", action="store_true",
                        help="Reserve crowd views before sampling pairs to match a crowd-only control.")
    parser.add_argument("--crowd-source-manifest", type=Path,
                        help="Optional list of unique FSC training image names from the people class.")
    parser.add_argument("--crowd-match-manifest", type=Path,
                        help="Replay people-only views at recorded crowd augmentation slots.")
    parser.add_argument("--crowd-category-manifest", type=Path,
                        help="JSON with FSC training donor groups keyed by their category.")
    parser.add_argument("--crowd-category-fraction", type=float, default=0.0,
                        help="Fraction of selected crowd views drawn from the labelled donor groups.")
    parser.add_argument("--crowd-fraction", type=float, default=0.0625,
                        help="Fraction of training crops replaced when crowd bands are enabled.")
    parser.add_argument("--paired-mode", choices=("off", "synthetic", "real-points", "real-count", "mixed", "mixed-count"),
                        default="off", help="Train on two labeled queries for a shared FSC crop.")
    parser.add_argument("--paired-manifest", type=Path)
    parser.add_argument("--paired-fraction", type=float, default=0.125)
    parser.add_argument("--paired-real-fraction", type=float, default=0.35)
    parser.add_argument("--paired-negative-fraction", type=float, default=0.0,
                        help="Fraction of real pairs with a verified zero-count category.")
    parser.add_argument("--paired-negative-policy", choices=("primary", "symmetric-local"), default="primary",
                        help="Isolate the primary category or sample both roles in local crops.")
    parser.add_argument("--paired-local-fraction", type=float, default=0.0,
                        help="Fraction of positive real pairs cropped around both annotated categories.")
    parser.add_argument("--paired-equal-local-counts", action="store_true",
                        help="Use local paired crops with equal positive counts for both categories.")
    parser.add_argument("--paired-people-fraction", type=float, default=0.25)
    parser.add_argument("--paired-repeat-prompt", action="store_true",
                        help="Control that uses the same sampled prompt twice on a paired view.")
    parser.add_argument("--paired-contrast-only", action="store_true",
                        help="Use paired crops during the original patch–text contrast stage only.")
    parser.add_argument("--paired-layout", choices=("mixed", "split", "inset", "equal-count-composites"),
                        default="mixed")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Trainable-weight EMA for validation/export.")
    parser.add_argument("--upstream-recipe", action="store_true", help="Use upstream density loss and StepLR.")
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize the head and prompts from this checkpoint.")
    parser.add_argument("--keep-validation-checkpoints", action="store_true")
    parser.add_argument("--save-optimizer", action="store_true")
    parser.add_argument("--resume-optimizer", action="store_true", help="Restore AdamW and StepLR state.")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.crowd_scales[0] <= args.crowd_scales[1] <= 3:
        parser.error("--crowd-scales must be ordered in [1, 3].")
    if args.crowd_band != "dense" and args.crowd_layout != "tiles":
        parser.error("--crowd-layout strips or interleaved requires --crowd-band dense.")
    if args.crowd_band == "off" and args.crowd_photometric:
        parser.error("--crowd-photometric requires --crowd-band.")
    if args.crowd_first and (args.crowd_band == "off" or args.paired_mode == "off"):
        parser.error("--crowd-first requires both crowd and paired data.")
    if args.crowd_match_manifest and (args.crowd_band != "dense" or args.crowd_category_manifest):
        parser.error("Count-matched views require dense crowd bands without category substitutions.")
    if not 0 <= args.crowd_category_fraction <= 1:
        parser.error("--crowd-category-fraction must be between zero and one.")
    if bool(args.crowd_category_manifest) != bool(args.crowd_category_fraction):
        parser.error("Crowd category substitutions require a manifest and a positive fraction.")
    if args.crowd_category_manifest and args.crowd_band != "dense":
        parser.error("Crowd category substitutions require --crowd-band dense.")
    if not 0 <= args.crowd_fraction <= 1:
        parser.error("--crowd-fraction must be between zero and one.")
    if not 0 <= args.paired_negative_fraction <= 1:
        parser.error("--paired-negative-fraction must be in [0, 1].")
    if args.paired_negative_fraction and args.paired_mode in {"off", "synthetic"}:
        parser.error("Negative crops require a paired mode with real two-category supervision.")
    if args.paired_negative_policy != "primary" and not args.paired_negative_fraction:
        parser.error("--paired-negative-policy requires a positive --paired-negative-fraction.")
    if not 0 <= args.paired_local_fraction <= 1:
        parser.error("--paired-local-fraction must be in [0, 1].")
    if args.paired_layout == "equal-count-composites" and args.paired_mode != "synthetic":
        parser.error("Equal-count composites require synthetic paired mode.")
    if args.paired_equal_local_counts and not args.paired_local_fraction:
        parser.error("--paired-equal-local-counts requires a positive --paired-local-fraction.")
    if args.paired_local_fraction and args.paired_mode not in {"real-points", "mixed"}:
        parser.error("Local positive crops require real spatial labels.")
    if args.paired_contrast_only and (
        not args.contrast_pre_epochs or args.paired_mode not in {"synthetic", "real-points", "mixed"}
        or args.paired_negative_fraction
    ):
        parser.error("--paired-contrast-only requires contrast pretraining and positive spatial pair labels.")
    if args.paired_mode != "off":
        if args.paired_manifest is None or not args.upstream_recipe:
            parser.error("Paired modes require --paired-manifest and --upstream-recipe.")
        if args.contrast_pre_epochs and not args.paired_contrast_only:
            parser.error("With contrast pretraining, set --paired-contrast-only to use paired crops in that stage.")
        if args.paired_mode in {"real-count", "mixed-count"} and (
            args.count_weight <= 0 or args.count_normalization == "absolute-spatial"
        ):
            parser.error("Count-only labels require positive, nonspatial count supervision.")
        probabilities = (args.paired_fraction, args.paired_real_fraction, args.paired_people_fraction)
        if not all(0 <= probability <= 1 for probability in probabilities):
            parser.error("Pair sampling probabilities must be in [0, 1].")
    if min(args.batch_size, args.epochs, args.val_every, args.window_batch) <= 0:
        parser.error("Batch sizes, epoch count and validation interval must be positive.")
    if not 0 <= args.contrast_pre_epochs <= args.epochs:
        parser.error("--contrast-pre-epochs must be between zero and the total epoch count.")
    if args.fim_depths is not None and min(args.fim_depths) < 1:
        parser.error("Each FIM stage needs at least one block.")
    prompt_sizes = (args.vpt_width, args.vpt_depth, args.coop_width)
    if any(size is not None and size <= 0 for size in prompt_sizes):
        parser.error("Prompt widths and depth must be positive.")
    if not np.isfinite(args.density_sigma) or args.density_sigma <= 0:
        parser.error("--density-sigma must be finite and positive.")
    if not np.isfinite(args.count_weight) or args.count_weight < 0:
        parser.error("--count-weight must be finite and nonnegative.")
    if args.initial_density_bias is not None and not np.isfinite(args.initial_density_bias):
        parser.error("--initial-density-bias must be finite.")
    if args.dense_repeat < 0:
        parser.error("--dense-repeat must be nonnegative.")
    if args.dense_replay_manifest is not None and not args.dense_repeat:
        parser.error("--dense-replay-manifest requires a positive --dense-repeat.")
    if not 150 <= args.mosaic_min_crop <= 384:
        parser.error("--mosaic-min-crop must be in [150, 384].")
    if not 0 <= args.mosaic_probability <= 0.8:
        parser.error("--mosaic-probability must be in [0, 0.8].")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1).")
    if args.decoder_only and args.contrast_pre_epochs:
        parser.error("--decoder-only requires density training without --contrast-pre-epochs.")
    if args.text_only and (
        args.decoder_only or args.contrast_pre_epochs or not args.prompt_tuning or args.init_checkpoint is None
    ):
        parser.error("--text-only requires a prompt-tuned initialization and ordinary density training.")
    if args.resume_optimizer and (args.init_checkpoint is None or not args.upstream_recipe):
        parser.error("--resume-optimizer requires --init-checkpoint and --upstream-recipe.")
    if args.contrast_weight is None:
        args.contrast_weight = 1.0 if args.upstream_recipe else 0.02
    if args.contrast_pre_epochs and args.contrast_weight <= 0:
        parser.error("Contrastive pretraining requires positive --contrast-weight.")
    train(args)


if __name__ == "__main__":
    main()
