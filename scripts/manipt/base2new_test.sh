#!/bin/bash

DATA="/path/to/datasets"
DATASET=$1
SEED=$2
CFG=${3:-vit_b16_c2_ep40_batch128_16ctx}
EPOCH=${4:-40}

python train.py \
  --root "${DATA}" \
  --seed "${SEED}" \
  --trainer ManiPT \
  --dataset-config-file "configs/datasets/${DATASET}.yaml" \
  --config-file "configs/trainers/ManiPT/${CFG}.yaml" \
  --output-dir "output/base2new/test_new/${DATASET}/ManiPT/${CFG}/seed${SEED}" \
  --model-dir "output/base2new/train_base/${DATASET}/ManiPT/${CFG}/seed${SEED}" \
  --load-epoch "${EPOCH}" \
  --eval-only \
  DATASET.SUBSAMPLE_CLASSES new
