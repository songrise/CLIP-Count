---
base_model: google/siglip2-base-patch16-224
library_name: pytorch
tags:
  - object-counting
  - zero-shot
  - density-estimation
datasets:
  - isentropic/FSC147
license: mit
---

# CLIP-Count with SigLIP 2 B/16-224

This is a backbone variant of CLIP-Count (Jiang, Liu and Chen, ACM Multimedia 2023). It maps an RGB image and a category phrase to a count-density map. Summing the map gives the predicted count. The code is based on upstream commit `ba57fd0c9cf45e414734b22f7b141da3f0142f19`. The model reuses CLIP-Count's hierarchical patch–text interaction, convolutional density decoder and sliding-window inference. [Original paper](https://doi.org/10.1145/3581783.3611789) · [Official code](https://github.com/songrise/CLIP-Count)

## Checkpoint

The SafeTensors file contains the counting head. Both SigLIP 2 towers come from Google’s public checkpoint at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` and stay frozen. The model uses the 14 × 14 image patch grid and projects image and text features into the original head's 512-dimensional space. [Encoder model card](https://huggingface.co/google/siglip2-base-patch16-224)

## Selected checkpoint

The selected SigLIP 2 B/16-224 checkpoint uses vision layer 12, VPT with 12 tokens across 10 layers, CoOp with two tokens, two four-head interaction blocks, and the `mass` density head. Its SafeTensors SHA-256 is `f8d1e94cc20dbce93d037cc1f250ff6f0465fdfb9e8018383d313a523219a1cf`.

The last training run used seed 4 and batch size 64, with dense synthetic crowd crops and paired FSC categories. The final step refit two density-gain parameters on FSC training views. Selection used FSC-147 validation and ShanghaiTech B development images.

| Split | Public CLIP-Count MAE / RMSE | Selected SigLIP 2 MAE / RMSE |
| --- | ---: | ---: |
| FSC-147 validation | 18.94 / 66.10 | 18.75 / 58.24 |
| FSC-147 test | 17.45 / 104.88 | 15.76 / 90.43 |
| ShanghaiTech Part B test | 47.92 / 80.48 | 39.11 / 58.27 |

Category grounding remains weak on images with multiple categories. On 51 two-category FSC test images, the secondary-category MAE was 39.44.

## Initial training and evaluation

Training uses FSC-147 train only, with the upstream crop, affine and mosaic augmentations. The loader reconstructs density targets from annotated points during augmentation. The recipe uses AdamW, cosine decay, density MSE and a patch–text contrastive term. The run selects a checkpoint using full-image FSC-147 validation MAE. ShanghaiTech Part B test measures transfer from the FSC-147-trained checkpoint using the prompt `people`. Both models use the same image preprocessing at the dataset boundary, 384-pixel windows with stride 128, and overlap blending. The backbone applies its own input normalization.

## Initial results

The run used seed 1 and a batch size of 24 for 24 epochs on an RTX 4090 D. The lowest FSC-147 validation MAE was reached at epoch 21. The head has 16,010,945 trainable parameters. The exported checkpoint is 64.5 MB. The weight SHA-256 is `52cab851ab279e268f6253ff35cace5f5fa5490006260594ef1dd692ce438e0a`.

FSC-147 images came from the Hugging Face mirror with the official split and annotation files. The run used Python 3.12, PyTorch 2.12.0.dev20260321+cu130, torchvision 0.26.0.dev20260321+cu130 and Transformers 4.52.4.

| Split | Images | CLIP MAE | CLIP RMSE | SigLIP 2 MAE | SigLIP 2 RMSE | Δ MAE [95% CI] | Δ RMSE [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FSC-147 val | 1286 | 18.94 | 66.10 | 26.13 | 89.21 | +7.19 [+4.84, +9.68] | +23.11 [+12.97, +31.92] |
| FSC-147 test | 1190 | 17.45 | 104.88 | 21.91 | 119.78 | +4.46 [+1.05, +8.83] | +14.91 [-25.03, +66.50] |
| ShanghaiTech Part B test | 316 | 47.92 | 80.48 | 82.10 | 113.68 | +34.18 [+31.07, +37.37] | +33.20 [+29.82, +36.82] |

Each interval uses 10,000 paired bootstrap draws over images from a single run. Differences are SigLIP 2 minus CLIP. The comparison measures two complete recipes that also differ in prompt tuning and training schedule.

See the repository README for setup, training and evaluation.

### Local decoder calibration

The decoder follow-up starts from the VPT and CoOp checkpoint with 20 visual prompt tokens in each of 10 layers and two learned text contexts. It adds two parameters that scale each window's density map using the predicted window count. All earlier weights are identical to the initialization.

The calibration fit uses natural FSC-147 training images and 4 × 4 tiled versions of the same images. Checkpoint selection minimizes FSC-147 validation RMSE among entries within 5% of the lowest validation MAE.

| Split | Original CLIP MAE / RMSE | Prior SigLIP 2 MAE / RMSE | Calibrated SigLIP 2 MAE / RMSE |
| --- | ---: | ---: | ---: |
| FSC-147 val | 18.94 / 66.10 | 18.75 / 57.18 | 17.28 / 48.21 |
| FSC-147 test | 17.45 / 104.88 | 15.39 / 96.36 | 16.58 / 92.42 |
| ShanghaiTech Part B test | 47.92 / 80.48 | 76.49 / 115.59 | 74.82 / 113.85 |

The local calibrated checkpoint SHA-256 is `b16eddae515bfde029fcf4446f42d176394fac76f1ae61065dc43761ffc2500c`.
The local study report contains the exact evaluation command and paired image-level results.
The calibrated checkpoint also runs through the same dataset-free CPU inference entry point.

### Five-hour SigLIP 2 parameter search

The FSC-147 validation-selected checkpoint uses the final vision block, VPT width 12 and depth 10, two CoOp tokens, and the original two FIM stages with four heads. It uses the same density gain fitted with 3 × 3 tiled FSC training images.

| Split | Prior calibrated SigLIP 2 MAE / RMSE | Search SigLIP 2 MAE / RMSE |
| --- | ---: | ---: |
| FSC-147 val | 17.28 / 48.21 | 17.12 / 51.17 |
| FSC-147 test | 16.58 / 92.42 | 16.25 / 93.39 |
| ShanghaiTech Part B test | 74.82 / 113.85 | 83.29 / 121.47 |

The locally evaluated checkpoint SHA-256 is `095a3c6c143dd3a6f67d721587d6bbc1fe2738f37c21b261a8534e98736aad31`.
The search checkpoint's FSC-147 test MAE is lower. Both ShanghaiTech errors increased.

## Use and limitations

Pass the category or a short description as the prompt. The output is a fractional estimate, and the density map is defined on the resized image grid with height 384. Density peaks indicate areas that contribute to the count. Accuracy can vary with the prompt, object scale, crowd density and image domain. The benchmark covers FSC-147 and one crowd dataset.

## Citation

```bibtex
@inproceedings{jiang2023clipcount,
  title = {CLIP-Count: Towards Text-Guided Zero-Shot Object Counting},
  author = {Jiang, Ruixiang and Liu, Lingbo and Chen, Changwen},
  booktitle = {Proceedings of the 31st ACM International Conference on Multimedia},
  year = {2023},
  doi = {10.1145/3581783.3611789}
}
```

SigLIP 2 is described by Tschannen et al. in [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786).
