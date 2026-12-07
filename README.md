# CLIP-Count: Towards Text-Guided Zero-Shot Object Counting
## [Paper (ArXiv)](https://arxiv.org/abs/2305.07304) | [Video](https://youtu.be/GzFc5j2Uufw)


[![Model weights on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Ruixiang/CLIP-Count)

![teaser](asset/teaser_CLIP_Count.png)

Official Implementation for ACM Multimedia 2023 paper CLIP-Count: Towards Text-Guided Zero-Shot Object Counting. 


**TL;DR: We count anything with text descriptions.**

## SigLIP 2 B/16-224 variant

CLIP-Count with SigLIP 2 B/16-224 takes an image and a category name and returns a count and a density map. It uses frozen SigLIP 2 image and text encoders with CLIP-Count’s counting head.

### Quick start

Set up the [current environment](#current-environment), then save the [SigLIP 2 checkpoint](https://huggingface.co/spaces/Ruixiang/CLIP-Count/resolve/main/ckpt/clipcount-siglip2-b16-224.safetensors?download=true) in `ckpt/`. The download requires access to the Hugging Face Space.

```bash
python count.py --backbone siglip2 --checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --image image.jpg --prompt "apples" --output density.npy
```

The command prints the count and saves the density map. The first run downloads the encoder and tokenizer. No dataset is needed. For the browser demo, run `python app.py` and select **SigLIP 2 B/16-224**.

### Checkpoint comparison

| Split | Original CLIP MAE / RMSE | SigLIP 2 MAE / RMSE |
| --- | ---: | ---: |
| FSC-147 validation | 18.94 / 66.10 | 18.75 / 58.24 |
| FSC-147 test | 17.45 / 104.88 | 15.76 / 90.43 |
| ShanghaiTech B test | 47.92 / 80.48 | 39.11 / 58.27 |

With FSC-147, ShanghaiTech Part B, and both checkpoints in place, run the same evaluation for both backbones.

```bash
python evaluate.py --fsc-root data/FSC --shanghaitech-root data/ShanghaiTech \
  --clip-checkpoint ckpt/clipcount_pretrained.ckpt \
  --siglip2-checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --output out/clipcount-comparison.json
```

Use `python train_siglip2.py --help` for training options. See the checkpoint details, benchmark protocol, and limitations in the [model card](MODEL_CARD.md).

## Updates

- **Dec 7, 2026** Added SigLIP 2 B/16-224, a Gradio backbone picker, and checkpoint downloads for both backbones. [Hugging Face weights](https://huggingface.co/spaces/Ruixiang/CLIP-Count)
- **Aug 12, 2023** Released the original CLIP-Count code and pretrained checkpoint.
- **Jul 26, 2023** CLIP-Count was accepted at ACM Multimedia 2023.

## Preparation

### Current environment

Use this setup for the Gradio app, command-line inference, checkpoint comparison, and SigLIP 2 training.

```bash
conda create -n clipcount-siglip2 python=3.12 -y
conda activate clipcount-siglip2
```

Install a matching PyTorch and torchvision pair for your device using PyTorch 2.6 or later. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements-siglip2.txt
```

### Original CLIP environment

Use the original environment for upstream training and evaluation with `run.py`.

```bash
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

Set up the [current environment](#current-environment), then place the checkpoints at these paths.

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
