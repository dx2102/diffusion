#!/bin/bash
# FID and IS of a latent CFG checkpoint for several guidance scales (DDIM, 5000 samples each).
# Usage: tools/eval_cfg.sh <ckpt> [scale ...]   (scale 1 = plain conditional, 0 = unconditional)
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled
mkdir -p logs
CKPT=$1; shift
EXP=$(dirname $(dirname $CKPT))
for w in ${@:-0 1 1.5 2 3 4}; do
  OUT=$EXP/eval/w$w
  python inference.py --config $EXP/config.yaml --ckpt $CKPT --use_ddim true --num_inference_steps 50 \
     --cfg_guidance_scale $w --eval_out $OUT > logs/eval_w$w.log 2>&1
  echo "w=$w $(grep -o 'RESULT.*' logs/eval_w$w.log | cut -c1-300 || echo failed)"
done
