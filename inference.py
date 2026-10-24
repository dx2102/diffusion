import os
import sys
import json
import time
import argparse
import numpy as np
import ruamel.yaml as yaml
import torch
import wandb
import logging
from logging import getLogger as get_logger
from tqdm import tqdm
from PIL import Image
import torch.nn.functional as F

from torchvision import datasets, transforms
from torchvision.utils  import make_grid, save_image

from models import UNet, VAE, ClassEmbedder
from schedulers import DDPMScheduler, DDIMScheduler
from pipelines import DDPMPipeline
from utils import seed_everything, load_checkpoint

from train import parse_args, build_scheduler, amp_dtype_of

logger = get_logger(__name__)


def reference_loader(args):
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.PILToTensor(),  # uint8, what torchmetrics expects
    ])
    if args.dataset == 'cifar10':
        # DDPM paper convention: FID against the 50k training images
        ref = datasets.CIFAR10(args.val_dir, train=True, transform=transform, download=False)
    else:
        ref = datasets.ImageFolder(args.val_dir, transform=transform)
    return torch.utils.data.DataLoader(ref, batch_size=500, shuffle=False, num_workers=args.num_workers)


def main():
    # parse arguments
    args = parse_args()

    # seed everything
    seed_everything(args.seed)
    device = torch.device(args.device)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    if args.ckpt is None:
        raise ValueError("Provide a trained checkpoint with --ckpt /path/to/checkpoint.")
    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    scheduler_class = DDIMScheduler if args.use_ddim else DDPMScheduler
    scheduler = build_scheduler(args, scheduler_class)
    if scheduler is None:
        raise NotImplementedError("Complete the scheduler setup TODO in inference.py before sampling.")
    scheduler = scheduler.to(device)

    # setup model
    logger.info("Creating model")
    # unet
    unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch, ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks, dropout=args.unet_dropout, conditional=args.use_cfg, c_dim=args.unet_ch)
    # preint number of parameters
    num_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    logger.info(f"Number of parameters: {num_params / 10 ** 6:.2f}M")

    # vae
    vae = None
    if args.latent_ddpm:
        vae = VAE()
        vae.init_from_ckpt('pretrained/model.ckpt')
        vae.eval()
    # cfg
    class_embedder = None
    if args.use_cfg:
        class_embedder = ClassEmbedder(args.unet_ch, n_classes=args.num_classes)

    # send to device
    unet = unet.to(device)
    if vae:
        vae = vae.to(device)
    if class_embedder:
        class_embedder = class_embedder.to(device)

    # load checkpoint
    load_checkpoint(unet, scheduler, vae=vae, class_embedder=class_embedder, checkpoint_path=args.ckpt, use_ema=args.use_ema)
    unet.eval()
    if class_embedder is not None:
        class_embedder.eval()
    if args.compile:
        unet = torch.compile(unet)

    pipeline = DDPMPipeline(unet, scheduler, vae=vae, class_embedder=class_embedder, amp_dtype=amp_dtype_of(args))
    pipeline._progress_bar_config = {'disable': True}
    sampler_name = (f"ddim{args.num_inference_steps}_eta{args.ddim_eta:g}" if args.use_ddim
                    else f"ddpm{args.num_inference_steps}")
    if args.use_ddim and args.ddim_eta > 0:
        # pass eta through to DDIMScheduler.step
        step = scheduler.step
        scheduler.step = lambda *a, **k: step(*a, eta=args.ddim_eta, **k)
    out_dir = args.eval_out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt))), 'eval', sampler_name)
    os.makedirs(out_dir, exist_ok=True)


    logger.info("***** Running Infrence *****")
    t0 = time.time()

    all_images = []
    batch_size = args.batch_size
    if args.use_cfg:
        # generate num_gen / num_classes images per class (50 for 5000 and 100 classes)
        per_class = args.num_gen // args.num_classes
        for i in tqdm(range(args.num_classes)):
            logger.info(f"Generating {per_class} images for class {i}")
            batch_size = per_class
            classes = torch.full((batch_size,), i, dtype=torch.long, device=device)
            gen_images = pipeline(batch_size=batch_size, num_inference_steps=args.num_inference_steps, classes=classes,
                                  guidance_scale=args.cfg_guidance_scale, generator=generator, device=device,
                                  output_type="tensor")
            all_images.append(gen_images.cpu())
    else:
        for start in tqdm(range(0, args.num_gen, args.batch_size), mininterval=30):
            batch_size = min(args.batch_size, args.num_gen - start)
            gen_images = pipeline(batch_size=batch_size, num_inference_steps=args.num_inference_steps,
                                  generator=generator, device=device, output_type="tensor")
            all_images.append(gen_images.cpu())
    all_images = torch.cat(all_images)
    gen_seconds = time.time() - t0
    logger.info(f"Generated {len(all_images)} images in {gen_seconds:.1f} s")
    np.savez_compressed(os.path.join(out_dir, 'samples.npz'), images=all_images.numpy())
    save_image(all_images[:64].float() / 255, os.path.join(out_dir, 'grid.png'), nrow=8)

    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    fid = FrechetInceptionDistance(feature=2048).to(device)
    inception = InceptionScore().to(device)
    # reference images
    n_ref = 0
    for real, _ in tqdm(reference_loader(args), mininterval=30):
        fid.update(real.to(device), real=True)
        n_ref += len(real)
    for i in range(0, len(all_images), 500):
        fake = all_images[i:i + 500].to(device)
        fid.update(fake, real=False)
        inception.update(fake)
    fid_score = fid.compute().item()
    is_mean, is_std = [x.item() for x in inception.compute()]

    result = {
        'ckpt': os.path.abspath(args.ckpt), 'sampler': sampler_name, 'use_ema': args.use_ema,
        'num_gen': len(all_images), 'num_ref': n_ref, 'fid': fid_score, 'is_mean': is_mean, 'is_std': is_std,
        'gen_seconds': gen_seconds,
    }
    logger.info(f"RESULT {json.dumps(result)}")
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)



if __name__ == '__main__':
    main()
