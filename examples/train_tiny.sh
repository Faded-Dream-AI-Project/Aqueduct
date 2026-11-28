#!/bin/bash
# Train a tiny model end-to-end (CPU, no Vulkan needed).
set -e
mkdir -p /tmp/aqdemo
for i in $(seq 1 200); do
  echo "the aqueduct carries water to the city"
  echo "layers of stone hold the channel together"
done > /tmp/aqdemo/corpus.txt
./aqueduct train --corpus /tmp/aqdemo/corpus.txt --out /tmp/aqdemo/model.aqt \
  --vocab 300 --layers 2 --dim 64 --heads 2 --seq 32 --batch 2 --steps 100
./aqueduct generate --model /tmp/aqdemo/model.aqt --prompt "the aqueduct" --tokens 16
./aqueduct inspect --model /tmp/aqdemo/model.aqt | head
