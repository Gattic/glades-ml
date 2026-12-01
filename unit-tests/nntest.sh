#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash ./test.sh nn
bash ./test.sh nn-recurrent
bash ./test.sh nn-transformer
bash ./test.sh nn-bench --dataset datasets/rnn.csv --epochs 200 --hidden 8 --repeats 3 --lr 0.05 --lr-schedule step --step-size 50 --gamma 0.5 --clip-norm 5
bash ./test.sh cv
bash ./test.sh save-load
