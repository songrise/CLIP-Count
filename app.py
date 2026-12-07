"""Run the CLIP-Count Gradio demo with local counting checkpoints."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from count import image_for_counting, load_counter, predict_density

BACKBONES = {"clip": "CLIP ViT-B/16", "siglip2": "SigLIP 2 B/16-224"}
CLIP_CHECKPOINT = Path("ckpt/clipcount_pretrained.ckpt")
SIGLIP2_CHECKPOINT = Path("ckpt/clipcount-siglip2-b16-224.safetensors")


def build_demo(clip_checkpoint, siglip2_checkpoint, device, cache_dir=None):
    checkpoints = {"clip": clip_checkpoint, "siglip2": siglip2_checkpoint}

    @lru_cache(maxsize=1)
    def model_for(backbone):
        return load_counter(checkpoints[backbone], backbone, device, cache_dir)

    def infer(image, prompt, backbone):
        if image is None:
            raise gr.Error("Upload an image to count.")
        prompt = (prompt or "").strip()
        if not prompt:
            raise gr.Error("Enter the category you want to count.")
        checkpoint = checkpoints[backbone]
        if not checkpoint.is_file():
            raise gr.Error(f"{BACKBONES[backbone]} weights are missing. Expected {checkpoint}.")
        model = model_for(backbone)
        pixels = image_for_counting(image)
        density = predict_density(model, pixels, prompt, device).numpy()
        rgb = np.rint(pixels.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        peak = density.max()
        if peak > 0:
            scaled = np.rint(np.clip(density / peak, 0, 1) * 255).astype(np.uint8)
            heatmap = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            rgb = cv2.addWeighted(rgb, 0.4, heatmap, 0.6, 0)
        return rgb, float(density.sum())

    default = "siglip2" if siglip2_checkpoint.is_file() else "clip"
    return gr.Interface(
        fn=infer,
        inputs=[
            gr.Image(type="pil", label="Image"),
            gr.Textbox(label="Category", placeholder="people"),
            gr.Radio([(label, key) for key, label in BACKBONES.items()], value=default, label="Backbone"),
        ],
        outputs=[gr.Image(label="Density overlay"), gr.Number(label="Estimated count", precision=2)],
        title="CLIP-Count",
        submit_btn="Count",
        api_name="count",
        flagging_mode="never",
        concurrency_limit=1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-checkpoint", type=Path, default=CLIP_CHECKPOINT)
    parser.add_argument("--siglip2-checkpoint", type=Path, default=SIGLIP2_CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir", help="Optional directory for the pretrained encoders.")
    args = parser.parse_args()
    demo = build_demo(
        args.clip_checkpoint, args.siglip2_checkpoint, torch.device(args.device), args.cache_dir,
    )
    demo.launch(share=False)


if __name__ == "__main__":
    main()
