#!/bin/bash
# Short CIFAR-10 runs with and without torch.compile, to compare training speed (it/s in the logs).
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled
mkdir -p logs
python train.py --config configs/cifar10_ddpm.yaml --output_dir experiments_test --run_name nocompile \
  --max_hours 0.018 --eval_every 1 --num_inference_steps 100 > logs/speed_nocompile.log 2>&1
python train.py --config configs/cifar10_ddpm.yaml --output_dir experiments_test --run_name compile --compile true \
  --max_hours 0.035 --eval_every 1 --num_inference_steps 100 > logs/speed_compile.log 2>&1
