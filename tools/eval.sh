#!/bin/bash
# Evaluate one checkpoint with several samplers (5000 samples each, FID and IS).
# Usage: tools/eval.sh <ckpt> <setting> [<setting> ...]
# Settings: ddpm1000, ddpm100, ddim100, ddim50, ddim20, ddim10, ddim100eta1, ...
# Results go to <experiment>/eval/<ckpt>_<setting>/metrics.json, logs to logs/.
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled
mkdir -p logs
CKPT=$1; shift
EXP=$(dirname $(dirname $CKPT))
TAG=$(basename $CKPT .pth)
for s in "$@"; do
  steps=$(echo $s | grep -o "[0-9]\+" | head -1)
  eta=0; [[ $s == *eta1 ]] && eta=1
  ddim=false; [[ $s == ddim* ]] && ddim=true
  LOG=logs/eval_$(basename $EXP)_${TAG}_$s.log
  python inference.py --config $EXP/config.yaml --ckpt $CKPT --use_ddim $ddim --num_inference_steps $steps \
     --ddim_eta $eta --batch_size 500 --eval_out $EXP/eval/${TAG}_$s > $LOG 2>&1
  grep RESULT $LOG || echo "evaluation failed: $s (see $LOG)"
done
