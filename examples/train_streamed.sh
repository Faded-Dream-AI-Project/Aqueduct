#!/bin/bash
# Same training but with a 3 MB memory budget: forces layer-by-layer
# streaming (deload/load per layer, spill files under /tmp/aqueduct-spill).
set -e
./aqueduct train --corpus /tmp/aqdemo/corpus.txt --out /tmp/aqdemo/model-streamed.aqt \
  --vocab 300 --layers 4 --dim 128 --heads 4 --seq 32 --batch 2 --steps 100 \
  --budget 3M
