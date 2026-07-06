# ManiPT

Official code release for **Prompt Tuning for CLIP on the Pretrained Manifold**.

ManiPT adapts CLIP with deep visual-language prompt tuning while constraining prompted representations with semantic references on the pretrained manifold. The implementation is built on the Dassl/CLIP prompt-learning codebase used by CoOp, CoCoOp, MaPLe, and PromptSRC. The semantic description bank under `gpt_file/` follows the CoPrompt class-description format.

## Repository Structure

```text
ManiPT/
  clip/                         CLIP model code with ManiPT prompt injection
  configs/                      Dataset and trainer configs
  configs/trainers/ManiPT/      ManiPT experiment configs
  datasets/                     Dataset definitions from the prompt-learning framework
  gpt_file/                     Class description JSON files used as semantic references
  scripts/                      Baseline scripts inherited from the prompt-learning framework
  trainers/manipt.py            ManiPT trainer
  train.py                      Training and evaluation entry point
```

Datasets, CLIP checkpoints, training outputs, and generated caches are not committed.

## Installation

Create a Python environment:

```bash
conda create -y -n manipt python=3.8
conda activate manipt
```

Install PyTorch and torchvision for your CUDA version. For example:

```bash
pip install torch torchvision torchaudio
```

Install Dassl:

```bash
git clone https://github.com/KaiyangZhou/Dassl.pytorch.git
cd Dassl.pytorch
pip install -r requirements.txt
python setup.py develop
cd ..
```

Install this repository's extra dependencies:

```bash
cd ManiPT
pip install -r requirements.txt
```

## Data Preparation

Prepare datasets following the CoOp/PromptSRC dataset layout. The default `train.py` expects `--root` to point to the dataset root directory containing the supported datasets.

Supported dataset configs are in `configs/datasets/`, including ImageNet, Caltech101, OxfordPets, OxfordFlowers, Food101, FGVCAircraft, StanfordCars, SUN397, DTD, EuroSAT, UCF101, ImageNetV2, ImageNetSketch, ImageNet-A, and ImageNet-R.

## Training

Run commands from the repository root.

Example: train ManiPT on ImageNet base classes:

```bash
python train.py \
  --root /path/to/datasets \
  --trainer ManiPT \
  --dataset-config-file configs/datasets/imagenet.yaml \
  --config-file configs/trainers/ManiPT/vit_b16_c2_ep40_batch128_16ctx.yaml \
  --output-dir output/imagenet/manipt \
  DATASET.SUBSAMPLE_CLASSES base \
  SEED 1
```

Example: evaluate a trained model on novel classes:

```bash
python train.py \
  --root /path/to/datasets \
  --trainer ManiPT \
  --dataset-config-file configs/datasets/imagenet.yaml \
  --config-file configs/trainers/ManiPT/vit_b16_c2_ep40_batch128_16ctx.yaml \
  --output-dir output/imagenet/manipt_eval \
  --model-dir output/imagenet/manipt \
  --load-epoch 40 \
  --eval-only \
  DATASET.SUBSAMPLE_CLASSES new \
  SEED 1
```

The semantic reference features are built from the JSON files in `gpt_file/` and cached under `cache/`.

Template shell scripts are provided in `scripts/manipt/`; update the `DATA` variable before running them.

## Citation

If this code is useful for your research, please cite:

```bibtex
@inproceedings{manipt2026,
  title     = {Prompt Tuning for CLIP on the Pretrained Manifold},
  author    = {ManiPT Authors},
  booktitle = {International Conference on Machine Learning},
  year      = {2026}
}
```

Please update the citation with the final author list, venue status, and publication metadata when available.

## Acknowledgements

This repository builds on the prompt-learning ecosystem around CLIP, including PromptSRC, MaPLe, CoOp, CoCoOp, CoPrompt, OpenAI CLIP, and Dassl.pytorch. See [NOTICE.md](NOTICE.md) for license and provenance details.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).
