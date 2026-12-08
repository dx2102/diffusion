# Diffusion models

DDPM and DDIM on CIFAR-10, and latent diffusion with classifier-free guidance on ImageNet-100 (128x128).

## What is implemented

- `schedulers/scheduling_ddpm.py`: linear and cosine beta schedules, `add_noise`, the DDPM reverse step with
  fixed_small / fixed_large variance, trailing timestep spacing for fewer inference steps.
- `schedulers/scheduling_ddim.py`: the DDIM step with eta.
- `pipelines/ddpm.py`: sampling loop, CFG, VAE decoding, bf16 autocast for the UNet.
- `train.py`: CIFAR-10 and ImageNet-100 data, AdamW with linear warmup, EMA with warmup, bf16,
  `torch.compile`, a wall clock limit (`--max_hours`), previews and checkpoints every N epochs,
  training on cached latents, Min-SNR loss weighting.
- `inference.py`: generates 5000 images and computes FID and IS with torchmetrics.
- `models/vae.py`, `models/class_embedder.py`: VAE encode/decode and the class embedder for CFG.
- `models/unet_modules.py`: attention uses `F.scaled_dot_product_attention` (same math, faster).

`tools/check_vs_diffusers.py` compares every scheduler step against Hugging Face diffusers on the same inputs;
all differences are 0.

## Running

CIFAR-10:

```bash
pip install -r requirements.txt
# CIFAR-10 python batches in ./data/cifar-10-batches-py
python train.py --config configs/cifar10_ddpm.yaml
tools/eval.sh experiments/exp-0-cifar10_ddpm/checkpoints/checkpoint_epoch_249.pth ddim10 ddim100 ddpm1000
python tools/compare_steps.py experiments/exp-0-cifar10_ddpm/checkpoints/checkpoint_epoch_249.pth compare.png
```

FID uses the 50k CIFAR-10 training images as the reference set, as in the DDPM paper.

ImageNet-100 latent diffusion:

```bash
# images in ./data/imagenet100_128x128, VAE weights in ./pretrained/model.ckpt
python tools/cache_latents.py data/imagenet100_128x128/train data/latents.pt
python train.py --config configs/latent_cfg.yaml
# FID and IS for several guidance scales
tools/eval_cfg.sh experiments/exp-0-latent_cfg/checkpoints/checkpoint_epoch_242.pth
```

`configs/latent_cfg_minsnr.yaml` is the same model with Min-SNR loss weighting.
`configs/ddpm.yaml` is the pixel space ImageNet-100 config.
