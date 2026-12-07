# CLIP-Count: Towards Text-Guided Zero-Shot Object Counting

[![ACM Multimedia paper](https://img.shields.io/badge/Paper-ACM%20MM%202023-005A9C)](https://doi.org/10.1145/3581783.3611789)
[![arXiv preprint](https://img.shields.io/badge/arXiv-2305.07304-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2305.07304)
[![Video on YouTube](https://img.shields.io/badge/Video-YouTube-FF0000?logo=youtube&logoColor=white)](https://youtu.be/GzFc5j2Uufw)
[![Model weights on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Ruixiang/CLIP-Count)

![teaser](asset/teaser_CLIP_Count.png)

Official Implementation for ACM Multimedia 2023 paper CLIP-Count: Towards Text-Guided Zero-Shot Object Counting. 


**TL;DR: We count anything with text descriptions.**

## Updates

- **Dec 7, 2026** Added SigLIP 2 B/16-224, a Gradio backbone picker, and checkpoint downloads for both backbones. [Hugging Face weights](https://huggingface.co/spaces/Ruixiang/CLIP-Count)
- **Aug 12, 2023** Released the CLIP-Count code and the CLIP ViT-B/16 checkpoint.
- **Jul 26, 2023** CLIP-Count was accepted at ACM Multimedia 2023.

## Preparation

### Environment for both backbones

Use this setup for the Gradio app, inference, and evaluation with either backbone. It also supports SigLIP 2 training.

```bash
conda create -n clipcount-siglip2 python=3.12 -y
conda activate clipcount-siglip2
```

Install a matching PyTorch and torchvision pair for your device using PyTorch 2.6 or later. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements-siglip2.txt
```

### Environment for CLIP training with `run.py`

Use this setup for CLIP training and evaluation with `run.py`.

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

CLIP-Count supports **CLIP ViT-B/16** and **SigLIP 2 B/16-224**. Both take an image and a category name and return a count and a density map.

### Checkpoints

Set up the [environment for both backbones](#environment-for-both-backbones) and save the checkpoint you want to use under `ckpt/`.

| Backbone | Default checkpoint path | Weights |
| --- | --- | --- |
| CLIP ViT-B/16 | `ckpt/clipcount_pretrained.ckpt` | [CLIP checkpoint](https://huggingface.co/spaces/Ruixiang/CLIP-Count/resolve/main/ckpt/clipcount_pretrained.ckpt?download=true) |
| SigLIP 2 B/16-224 | `ckpt/clipcount-siglip2-b16-224.safetensors` | [SigLIP 2 checkpoint](https://huggingface.co/spaces/Ruixiang/CLIP-Count/resolve/main/ckpt/clipcount-siglip2-b16-224.safetensors?download=true) |

The Hugging Face downloads require access to the Space. The CLIP checkpoint is also available on [Google Drive](https://drive.google.com/file/d/17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR/view).

### Interactive web app

💻 **Interactive Web App**. Start the app, open the local URL, upload an image, and enter what you want to count. Select either backbone to see the count and density overlay.

```bash
python app.py
```

Use `--device cpu` for CPU inference. Use `--clip-checkpoint` and `--siglip2-checkpoint` to point the app to other checkpoint paths.

### Command-line inference

Use the same command for either backbone by changing the checkpoint and `--backbone`.

```bash
python count.py --backbone clip --checkpoint ckpt/clipcount_pretrained.ckpt \
  --image image.jpg --prompt "apples" --output density-clip.npy

python count.py --backbone siglip2 --checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --image image.jpg --prompt "apples" --output density-siglip2.npy
```

The first run may download the backbone weights. Inference only needs your image, prompt, and checkpoint.

### Training

📘 **CLIP ViT-B/16**. Train with `run.py` in the [CLIP training environment](#environment-for-clip-training-with-runpy).

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --mode train --exp_name exp --batch_size 32
```

📘 **SigLIP 2 B/16-224**. Train with `train_siglip2.py` in the [environment for both backbones](#environment-for-both-backbones). Run `python train_siglip2.py --help` for the training options.

```bash
python train_siglip2.py --fsc-root data/FSC --output-dir out/siglip2
```

### Evaluation

🧰 **Evaluation**. Use the same script to compare both checkpoints on FSC-147 and ShanghaiTech Part B.

```bash
python evaluate.py --fsc-root data/FSC --shanghaitech-root data/ShanghaiTech \
  --clip-checkpoint ckpt/clipcount_pretrained.ckpt \
  --siglip2-checkpoint ckpt/clipcount-siglip2-b16-224.safetensors \
  --output out/clipcount-comparison.json
```

| Split | CLIP ViT-B/16 MAE / RMSE | SigLIP 2 B/16-224 MAE / RMSE |
| --- | ---: | ---: |
| FSC-147 validation | 18.94 / 66.10 | 18.75 / 58.24 |
| FSC-147 test | 17.45 / 104.88 | 15.76 / 90.43 |
| ShanghaiTech B test | 47.92 / 80.48 | 39.11 / 58.27 |
| CARPK | 11.70 / 13.94 | -- |
| ShanghaiTech A | 197.47 / 319.75 | -- |

SigLIP 2 improves dense-crowd counting on ShanghaiTech B, bringing test MAE from 47.92 to 39.11.

See the SigLIP 2 configuration, checkpoint checksum, and benchmark details in the [model card](MODEL_CARD.md).

For CLIP evaluation with `run.py`, change `--dataset_type` to select a dataset.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --mode test --exp_name exp --batch_size 32 --dataset_type FSC --ckpt ckpt/clipcount_pretrained.ckpt
```

## Gallery
![more](asset/qual.png)
## Citation

Please cite our ACM Multimedia paper if you find this project useful.

```bibtex
@inproceedings{jiang2023clip,
  title = {{CLIP-Count}: Towards Text-Guided Zero-Shot Object Counting},
  author = {Jiang, Ruixiang and Liu, Lingbo and Chen, Changwen},
  booktitle = {Proceedings of the 31st ACM International Conference on Multimedia},
  year = {2023},
  pages = {4535--4545},
  publisher = {Association for Computing Machinery},
  doi = {10.1145/3581783.3611789}
}
```

## Acknowledgement

This project is based on implementation from [CounTR](https://github.com/Verg-Avesta/CounTR).
