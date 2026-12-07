# CLIP-Count: Towards Text-Guided Zero-Shot Object Counting
## [Paper (ArXiv)](https://arxiv.org/abs/2305.07304) | [Video](https://youtu.be/GzFc5j2Uufw)


![teaser](asset/teaser_CLIP_Count.png)

Official Implementation for ACM Multimedia 2023 paper CLIP-Count: Towards Text-Guided Zero-Shot Object Counting. 


**TL;DR: We count anything with text descriptions.**

**Update**


🔥🔥🔥 [Jul 26] Our paper is accepted by ACM Multimedia 2023.  

🔥🔥🔥 [Aug 12] The code and pretrained model is released.
## Preparation

**Environment:** Create a virtural environment use Anaconda, and install all dependencies.
```
conda create -n clipcount python=3.8 -y;
conda activate clipcount;
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=10.2 -c pytorch
# For GPU with CUDA version 11.x, please use:
# conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install -r requirements.txt
pip install ftfy regex tqdm
pip install git+https://github.com/openai/CLIP.git
```
**Data:** We conduct experiments over three datasets, you can download and use whichever you would like to test.
The three dataset could be downloaded at: [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything) | [CARPK](https://lafi.github.io/LPN/) | [ShanghaiTech](https://www.kaggle.com/datasets/tthien/shanghaitech).
Notice that you have to download the annoations of FSC-147 separately from [their repo](https://github.com/cvlab-stonybrook/LearningToCountEverything/tree/master/data).

Extract and put the downloaded data in the `data/` dir. The complete file structure should look like this. You don't have to download all the dataset for evaluation, but you must have FSC-147 if you want to train the model.
```
data
├─CARPK/
│  ├─Annotations/
│  ├─Images/
│  ├─ImageSets/
│
├─FSC/    
│  ├─gt_density_map_adaptive_384_VarV2/
│  ├─images_384_VarV2/
│  ├─FSC_147/
│  │  ├─ImageClasses_FSC147.txt
│  │  ├─Train_Test_Val_FSC_147.json
│  │  ├─ annotation_FSC147_384.json
│  
├─ShanghaiTech/
│  ├─part_A/
│  ├─part_B/
```

## Run the Code
📘 **Train**. you can train the model using the following command. For first time you run the code, the forzen CLIP weight would be downloaded. 
```
CUDA_VISIBLE_DEVICES=0 python run.py --mode train --exp_name exp --batch_size 32
```
Notice that the MAE logged during training is lower than the testing time, this is because training image is cropped from the whole image, while testing time sliding windows algorithm is applied.

---
🧰 **Evaluation**. Test the performance of trained ckpt with following command. You can change the `--dataset_type` parameter to test on different datasets.
```
CUDA_VISIBLE_DEVICES=0 python run.py --mode test --exp_name exp --batch_size 32 --dataset_type FSC --ckpt path/to/model.ckpt
```

We provide a [pre-trained ckpt](https://drive.google.com/file/d/17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR/view?usp=drive_link) of our full model, which has similar quantitative result as presented in the paper. 
| FSC val MAE | FSC val RMSE | FSC test MAE |  FSC test RMSE | CARPK MAE | CARPK RMSE |
|-------------|--------------|--------------|----------------|-----------|------------|
| 18.93       | 66.10        | 17.45        | 104.88         | 11.70     | 13.94      |

| Part-A MAE | Part-A RMSE | Part-B MAE | Part-B RMSE |
|------------|-------------|------------|-------------|
| 197.47     | 319.75      | 47.92      | 80.48       |

---

## Interactive web app

The Gradio app runs in the Python 3.12 environment described under [SigLIP 2 setup](#siglip-2-b16-224-variant). Install `requirements-siglip2.txt` and a matching PyTorch and torchvision pair, then place the checkpoints at these paths.

| Backbone | Default checkpoint path | Weights |
| --- | --- | --- |
| CLIP ViT-B/16 | `ckpt/clipcount_pretrained.ckpt` | [Original CLIP-Count checkpoint](https://drive.google.com/file/d/17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR/view) |
| SigLIP 2 B/16-224 | `ckpt/clipcount-siglip2-b16-224.safetensors` | [Selected checkpoint and SHA-256](MODEL_CARD.md#selected-checkpoint) |

Both checkpoints are available to authorized users in the [CLIP-Count download Space](https://huggingface.co/spaces/Ruixiang/CLIP-Count).

```bash
python app.py
```

Open the local URL printed in the terminal. Upload an image, enter a category, and choose a backbone to get an estimated count and a density overlay. Each option works independently once its checkpoint is present. The first run for each backbone may download its encoder. Use `--device cpu` to force CPU inference, or `--clip-checkpoint` and `--siglip2-checkpoint` to use other checkpoint paths.

## Gallery
![more](asset/qual.png)
## Citation
Consider cite us if you find our paper is useful in your research :).
```
@article{jiang2023clip,
  title={CLIP-Count: Towards Text-Guided Zero-Shot Object Counting},
  author={Jiang, Ruixiang and Liu, Lingbo and Chen, Changwen},
  journal={arXiv preprint arXiv:2305.07304},
  year={2023}
}

```

## Acknowledgement

This project is based on implementation from [CounTR](https://github.com/Verg-Avesta/CounTR).

## SigLIP 2 B/16-224 variant

This variant freezes Google's SigLIP 2 image and text encoders and trains CLIP-Count's feature projections, hierarchical patch–text interaction and density decoder. See the [model card](MODEL_CARD.md) for the checkpoint, evaluation protocol and citation.

Use Python 3.12 and a [matching PyTorch and torchvision installation](https://pytorch.org/get-started/locally/) (PyTorch 2.6 or later).

```bash
pip install -r requirements-siglip2.txt
```

### Count from an image and a category

Place the separately supplied SafeTensors checkpoint at the path below. The [model card](MODEL_CARD.md#selected-checkpoint) records the selected checkpoint’s SHA-256 and benchmark results.

```bash
python count.py --backbone siglip2 --checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --image image.jpg --prompt "apples" --output out/apple_density.npy
```

`--backbone` selects the encoder family. The checkpoint supplies the exact model and prompt settings. `--variant` remains an alias. The command prints a JSON record with the count and saves a float32 density map. Its sum equals the predicted count. The first invocation fetches the pinned SigLIP 2 encoder and tokenizer. It works without dataset files and supports `--device cpu`.

### Train on FSC-147

Fetch the images and annotations from [Learning to Count Everything](https://github.com/cvlab-stonybrook/LearningToCountEverything). Put the images in `data/FSC/images_384_VarV2/` and the three annotation files in `data/FSC/FSC_147/`. The loader reconstructs density targets from points.

```bash
python train_siglip2.py --fsc-root data/FSC --output-dir out/siglip2 \
  --epochs 24 --batch-size 24 --val-every 3 --workers 8 --seed 1
```

### Compare SigLIP 2 with the upstream checkpoint

| Split | Images | Original CLIP MAE / RMSE | Selected SigLIP 2 MAE / RMSE |
| --- | ---: | ---: | ---: |
| FSC-147 validation | 1,286 | 18.94 / 66.10 | 18.75 / 58.24 |
| FSC-147 test | 1,190 | 17.45 / 104.88 | 15.76 / 90.43 |
| ShanghaiTech Part B test | 316 | 47.92 / 80.48 | 39.11 / 58.27 |

Both checkpoints use the same sliding-window evaluation. The selected SigLIP 2 checkpoint used FSC-147 validation and ShanghaiTech Part B development data for selection. [Model card](MODEL_CARD.md#selected-checkpoint)

Download [the official CLIP-Count checkpoint](https://drive.google.com/file/d/17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR/view) and [ShanghaiTech](https://www.kaggle.com/datasets/tthien/shanghaitech). The ShanghaiTech root should contain `part_B/test_data/{images,ground-truth}`.

```bash
python evaluate.py --fsc-root data/FSC --shanghaitech-root data/ShanghaiTech \
  --clip-checkpoint ckpt/clipcount_pretrained.ckpt \
  --siglip2-checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --output out/clipcount-comparison.json
```

The report includes validation and test MAE/RMSE on FSC-147, test MAE/RMSE on ShanghaiTech Part B, image-level counts, checkpoint hashes and paired bootstrap intervals for the metric differences (SigLIP 2 minus CLIP). A negative difference favors SigLIP 2. Evaluation uses the official FSC-147 split and the upstream density-integral target calculation.

### Train with VPT and CoOp

`--prompt-tuning` enables the official checkpoint's VPT setup (20 tokens across 10 visual blocks) and two CoOp context tokens on the SigLIP 2 backbone. Both encoders stay frozen. `--upstream-recipe` uses the upstream AdamW, StepLR and density MSE settings. The 21 contrast-only epochs match the phase boundary in `run.py`.

```bash
python train_siglip2.py --fsc-root data/FSC --output-dir out/siglip2-prompts \
  --prompt-tuning --upstream-recipe --contrast-pre-epochs 21 \
  --epochs 39 --batch-size 32 --val-every 3 --seed 1
```

For a learning-rate search, run the contrast phase once with `--epochs 21 --save-optimizer`. Start each candidate from that checkpoint with `--init-checkpoint` and `--resume-optimizer`, set `--contrast-pre-epochs 0`, and choose the learning rate using FSC-147 validation MAE. The inference and evaluation commands read the prompt configuration from each SafeTensors checkpoint.

For a fresh run, use `--vpt-width`, `--vpt-depth` and `--coop-width` to change the prompt configuration. A resumed checkpoint supplies its own prompt sizes.

During density training, `--initial-density-bias` sets the initial sigmoid logit, and `--density-sigma` controls the Gaussian spread of the training targets. `--count-weight` adds a crop-count loss to the pixel MSE. `--count-normalization` controls whether the loss scales count errors by the square root of the target count plus 10 (`sqrt`) or by a fixed 50 objects (`absolute`). Both losses use Smooth L1. Select these settings using the FSC-147 validation split.

Use `--dense-repeat` to add training draws for images with at least 200 annotations in a 384-pixel horizontal span. `--ema-decay` exports an exponential moving average of the trainable weights. With `--save-optimizer`, the optimizer sidecar retains the raw parameters for further training.

The FSC training flag `--mosaic-probability` defaults to the upstream probability of 0.3. The affine augmentation probability stays at 0.2. Set `--mosaic-min-crop` to 300 to use larger source crops that shrink into the existing FSC mosaic tiles. Its default is 150.

The `absolute-spatial` setting combines the absolute crop-count loss with Smooth L1 on four quadrant counts.

### Decoder-only adaptation

Use `--decoder-only` with a SigLIP 2 counting checkpoint to freeze all layers before the density decoder. Set `--density-head` to `original` for the control, `spatial` for a zero-initialized spatial logit residual, `gain` for a bounded gain from pooled features, or `mass` for a bounded gain from the predicted window count. A checkpoint records its decoder variant for inference with `count.py` or evaluation with `evaluate.py`.

### SigLIP 2 feature layer and FIM depth

Use `--vision-feature-layer` to select the one-based vision block that supplies patch features. The default uses the final block. Set `--fim-depths COARSE FINE` to choose the number of interaction blocks at each resolution, and `--fim-heads` to choose their attention head count. The defaults are one block per stage and four heads. VPT and CoOp sizes remain configurable through the same training flags.

For an FSC-only crowd augmentation, pass `--crowd-band dense --crowd-fraction 0.0625`. This samples four different training images labeled `people`, keeps the lower two-thirds of one crop, and shrinks three donor regions into its top row. Point coordinates follow the same crops and resizes. Use `--crowd-band native` for the matched control with original-scale donor regions. The default is `off`.

Set `--crowd-scales MIN MAX` to vary the donor shrink factor and `--crowd-placement` to `perspective` or `random` to vary the row height. The default matches the original dense crowd pilot. Use `--crowd-source-manifest` to supply a whitespace-separated list of FSC training image filenames labeled `people` for augmentation.

Fresh training accepts `--siglip2-size base-224`, `base-256`, or `large-256`. The 256px variants use their native 16 × 16 patches and the same 384px density output. Inference and evaluation read the encoder and its pinned revision from the checkpoint. Both SigLIP 2 encoders stay frozen.

For two-prompt training, use `--paired-mode` with `--paired-manifest PATH`. Synthetic mode composes two different FSC training classes. Real modes read JSONL records containing `image`, `primary`, `secondary`, `secondary_count`, and `secondary_points` in source image coordinates. Use null for secondary points when only a whole-image count is available. The trainer checks that both labels belong to the FSC training vocabulary and that the image belongs to the training split. The count-only modes require a positive count-loss weight. The `--paired-repeat-prompt` control uses the same sampled query twice on each shared crop. Add `--text-only` for a controlled continuation that trains only the CoOp tokens and the counting text projection. Use `--paired-layout inset` for a sparse second category inserted into a crop of the first. Use `--paired-negative-fraction` in a real or mixed mode to reserve a fraction of real pairs for crops with zero annotated secondary instances. Use `--paired-local-fraction` in `real-points` or `mixed` mode to draw local crops with both categories visible and at most a four-to-one count ratio.

Use `--paired-contrast-only` with a positive `--contrast-pre-epochs` to use positive spatial pairs during the original patch–text contrast stage. Later epochs use the usual density training batches. This option accepts `synthetic`, `real-points` and `mixed` pair modes.

The checkpoint stores the configuration for inference. Training with an initialization checkpoint uses its stored layer and prompt sizes.
