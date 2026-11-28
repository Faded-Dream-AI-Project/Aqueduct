#!/bin/bash
# Fine-tune with LoRA adapters (rank 8) on a prompt<TAB>answer file.
set -e
printf 'the aqueduct\tbrings water\nlayers of stone\thold the channel\n' > /tmp/aqdemo/sft.tsv
./aqueduct finetune --model /tmp/aqdemo/model.aqt --data /tmp/aqdemo/sft.tsv \
  --lora-rank 8 --steps 30 --lr 1e-3 --out /tmp/aqdemo/model-sft.aqt
