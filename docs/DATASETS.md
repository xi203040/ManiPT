# Dataset Layout

ManiPT uses the same dataset definitions and directory conventions as the CoOp/PromptSRC prompt-learning codebase.

Pass the dataset root with `--root /path/to/datasets`. The root should contain subdirectories for the datasets referenced by the config files under `configs/datasets/`.

Commonly used datasets include:

- `imagenet`
- `caltech-101`
- `oxford_pets`
- `oxford_flowers`
- `food-101`
- `fgvc_aircraft`
- `stanford_cars`
- `sun397`
- `dtd`
- `eurosat`
- `ucf101`
- `imagenetv2`
- `imagenet-sketch`
- `imagenet-adversarial`
- `imagenet-rendition`

This repository does not include datasets or generated few-shot split files. Prepare them following the upstream prompt-learning dataset instructions, then run ManiPT with the matching dataset config in `configs/datasets/`.
