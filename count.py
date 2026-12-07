"""Text-guided counting for one image, with no dataset dependencies."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torchvision.transforms import functional as TF

from models.clip_count import CLIPCount
from models.siglip2 import SIGLIP2_CHECKPOINTS
from util.constant import SCALE_FACTOR
from util.misc import sliding_window, window_composite


def siglip2_model(
    cache_dir=None, prompt_tuning=False, vpt_width=20, vpt_depth=10, coop_width=2,
    density_head="original", vision_feature_layer=None, fim_heads=4, fim_depths=(1, 1), size="base-224",
):
    return CLIPCount(
        backbone="siglip2", fim_num_heads=fim_heads, use_vpt=prompt_tuning, use_coop=prompt_tuning,
        vpt_width=vpt_width, vpt_depth=vpt_depth, coop_width=coop_width,
        use_fim=False, use_mixed_fim=True,
        cache_dir=cache_dir, density_head=density_head,
        vision_feature_layer=vision_feature_layer, fim_depths=fim_depths, siglip2_size=size,
    )


def counter_state(model):
    return {
        key: val.detach().cpu().contiguous()
        for key, val in model.state_dict().items()
        if not key.startswith("siglip2.encoder.")
    }


def load_counter(checkpoint, variant, device, cache_dir=None):
    if variant == "siglip2":
        with safe_open(checkpoint, framework="pt") as ckpt:
            metadata = ckpt.metadata() or {}
        pinned = {(name, revision): size for size, (name, revision) in SIGLIP2_CHECKPOINTS.items()}
        size = pinned.get((metadata.get("backbone"), metadata.get("revision")))
        if metadata.get("format") != "clipcount-siglip2-v1" or size is None:
            raise ValueError("Unexpected SigLIP 2 checkpoint format or encoder revision")
        model = siglip2_model(
            cache_dir, prompt_tuning=metadata.get("prompt_tuning") == "true",
            vpt_width=int(metadata.get("vpt_width", 20)),
            vpt_depth=int(metadata.get("vpt_depth", 10)),
            coop_width=int(metadata.get("coop_width", 2)),
            density_head=metadata.get("density_head", "original"),
            vision_feature_layer=int(metadata["vision_feature_layer"]) if "vision_feature_layer" in metadata else None,
            fim_heads=int(metadata.get("fim_heads", 4)),
            fim_depths=tuple(json.loads(metadata.get("fim_depths", "[1, 1]"))),
            size=size,
        )
        state = load_file(checkpoint)
        frozen_prefixes = ("siglip2.encoder.",)
    else:
        # The original published Lightning checkpoint contains an argparse Namespace.
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        hparams = ckpt["hyper_parameters"]
        args = hparams.get("args", hparams)
        if isinstance(args, argparse.Namespace):
            args = vars(args)
        model = CLIPCount(
            backbone=args["backbone"],
            fim_depth=args["decoder_depth"], fim_num_heads=args["decoder_head"],
            use_coop=args["use_coop"], coop_width=args["coop_width"],
            use_vpt=args["use_vpt"], vpt_width=args["vpt_width"], vpt_depth=args["vpt_depth"],
            use_fim=args["use_fim"], use_mixed_fim=args["use_mixed_fim"],
            unfreeze_vit=args["unfreeze_vit"], cache_dir=cache_dir,
        )
        # The official evaluator ignores these six tensors, which have no
        # matching layers in the public architecture.
        obsolete = {
            "img_encoder.context_proj_pre.weight", "img_encoder.context_proj_pre.bias",
            "img_encoder.context_proj_post.0.weight", "img_encoder.context_proj_post.0.bias",
            "img_encoder.context_proj_post.2.weight", "img_encoder.context_proj_post.2.bias",
        }
        state = {
            key: value for name, value in ckpt["state_dict"].items()
            if (key := name.removeprefix("model.")) not in obsolete
        }
        frozen_prefixes = ("clip.", "img_encoder.vit.", "text_encoder.clip_model.")

    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.startswith(frozen_prefixes)]
    if missing or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model = model.to(device).eval()
    return model.float() if device.type == "cpu" else model


def image_for_counting(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    width = max(1, round(width * 384 / height))
    return TF.to_tensor(TF.resize(image, (384, width)))


@torch.inference_mode()
def predict_density(model, image, prompt, device, window_batch=8):
    """Return a count-density tensor on the 384-pixel-high image grid."""
    if window_batch < 1:
        raise ValueError("window_batch must be positive")
    windows, _ = sliding_window(image, stride=128)
    predictions = []
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(windows), window_batch):
            batch = torch.from_numpy(windows[start:start + window_batch]).to(device)
            prediction = model(batch, [prompt] * len(batch))
            predictions.append(prediction.unsqueeze(1))
    grid = window_composite(torch.cat(predictions), stride=128)
    return grid[0, :, :image.shape[-1]].float().cpu() / SCALE_FACTOR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True, help="Class name or description")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--backbone", "--variant", choices=("siglip2", "clip"), default="siglip2",
        help="Encoder family. The checkpoint supplies the exact model settings.",
    )
    parser.add_argument("--output", type=Path, default=Path("density.npy"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir")
    parser.add_argument("--window-batch", type=int, default=8)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt must contain a class name or description")
    if args.output.suffix != ".npy":
        parser.error("--output must end in .npy")
    device = torch.device(args.device)
    with Image.open(args.image) as source:
        image = image_for_counting(source)
    model = load_counter(args.checkpoint, args.backbone, device, args.cache_dir)
    density = predict_density(model, image, args.prompt.strip(), device, args.window_batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, density.numpy(), allow_pickle=False)
    print(json.dumps({
        "count": density.sum().item(),
        "density_path": str(args.output),
        "density_shape": list(density.shape),
    }))


if __name__ == "__main__":
    main()
