import os
import sys
import copy
import time
import argparse
import sqlite3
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
from torchvision.utils  import make_grid

from models import UNet, VAE, ClassEmbedder
from schedulers import DDPMScheduler, DDIMScheduler
from pipelines import DDPMPipeline
from utils import seed_everything, init_distributed_device, is_primary, AverageMeter, str2bool, save_checkpoint


logger = get_logger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a model.")

    # config file
    parser.add_argument("--config", type=str, default='configs/ddpm.yaml', help="config file used to specify parameters")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="training/inference device, e.g. cpu or cuda:0")

    # data
    parser.add_argument("--dataset", type=str, default='imagenet', choices=['imagenet', 'cifar10'], help="imagenet: ImageFolder at data_dir; cifar10: torchvision CIFAR10 at data_dir")
    parser.add_argument("--data_dir", type=str, default='./data/imagenet100_128x128/train', help="data folder")
    parser.add_argument("--val_dir", type=str, default='./data/imagenet100_128x128/validation', help="reference images for FID (imagenet: ImageFolder; cifar10: CIFAR10 root)")
    parser.add_argument("--image_size", type=int, default=128, help="image size")
    parser.add_argument("--batch_size", type=int, default=4, help="per gpu batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="batch size")
    parser.add_argument("--num_classes", type=int, default=100, help="number of classes in dataset")

    # training
    parser.add_argument("--run_name", type=str, default=None, help="run_name")
    parser.add_argument("--output_dir", type=str, default="experiments", help="output folder")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="gradient clip")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--mixed_precision", type=str, default='none', choices=['fp16', 'bf16', 'fp32', 'none'], help='mixed precision')
    parser.add_argument("--warmup_steps", type=int, default=0, help="linear learning-rate warmup steps")
    parser.add_argument("--ema_decay", type=float, default=0.0, help="EMA decay of unet weights, 0 disables EMA")
    parser.add_argument("--eval_every", type=int, default=1, help="generate preview images every N epochs")
    parser.add_argument("--save_every", type=int, default=1, help="save a checkpoint every N epochs")
    parser.add_argument("--max_hours", type=float, default=0.0, help="stop (and save) after this many hours, 0 = no limit")
    parser.add_argument("--resume", type=str, default=None, help="continue training from a checkpoint saved by this script")
    parser.add_argument("--max_steps", type=int, default=0, help="stop (and save) after this many steps, 0 = no limit")
    parser.add_argument("--min_snr_gamma", type=float, default=0.0, help="Min-SNR loss weighting (Hang et al. 2023), 0 disables")
    parser.add_argument("--compile", type=str2bool, default=False, help="torch.compile the training unet")

    # ddpm
    parser.add_argument("--num_train_timesteps", type=int, default=1000, help="ddpm training timesteps")
    parser.add_argument("--num_inference_steps", type=int, default=200, help="ddpm inference timesteps")
    parser.add_argument("--beta_start", type=float, default=0.0002, help="ddpm beta start")
    parser.add_argument("--beta_end", type=float, default=0.02, help="ddpm beta end")
    parser.add_argument("--beta_schedule", type=str, default='linear', help="ddpm beta schedule")
    parser.add_argument("--variance_type", type=str, default='fixed_small', help="ddpm variance type")
    parser.add_argument("--prediction_type", type=str, default='epsilon', help="ddpm epsilon type")
    parser.add_argument("--clip_sample", type=str2bool, default=True, help="whether to clip sample at each step of reverse process")
    parser.add_argument("--clip_sample_range", type=float, default=1.0, help="clip sample range")

    # unet
    parser.add_argument("--unet_in_size", type=int, default=128, help="unet input image size")
    parser.add_argument("--unet_in_ch", type=int, default=3, help="unet input channel size")
    parser.add_argument("--unet_ch", type=int, default=128, help="unet channel size")
    parser.add_argument("--unet_ch_mult", type=int, default=[1, 2, 2, 2], nargs='+', help="unet channel multiplier")
    parser.add_argument("--unet_attn", type=int, default=[1, 2, 3], nargs='+', help="unet attantion stage index")
    parser.add_argument("--unet_num_res_blocks", type=int, default=2, help="unet number of res blocks")
    parser.add_argument("--unet_dropout", type=float, default=0.0, help="unet dropout")

    # vae
    parser.add_argument("--latent_ddpm", type=str2bool, default=False, help="use vqvae for latent ddpm")
    parser.add_argument("--latent_cache", type=str, default=None, help="latents from tools/cache_latents.py")

    # cfg
    parser.add_argument("--use_cfg", type=str2bool, default=False, help="use cfg for conditional (latent) ddpm")
    parser.add_argument("--cfg_guidance_scale", type=float, default=2.0, help="cfg for inference")

    # ddim sampler for inference
    parser.add_argument("--use_ddim", type=str2bool, default=False, help="use ddim sampler for inference")
    parser.add_argument("--ddim_eta", type=float, default=0.0, help="DDIM eta, 0 = deterministic")

    # checkpoint path for inference
    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint path for inference")
    parser.add_argument("--use_ema", type=str2bool, default=True, help="inference: load EMA weights if the checkpoint has them")
    parser.add_argument("--num_gen", type=int, default=5000, help="inference: number of images to generate")
    parser.add_argument("--eval_out", type=str, default=None, help="inference: folder for samples and metrics (default next to ckpt)")

    # first parse of command-line args to check for config file
    args = parser.parse_args(argv)

    # If a config file is specified, load it and set defaults
    if args.config is not None:
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config_args = yaml.YAML(typ='safe').load(f)
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"Cannot read config {args.config}: {exc}")
        if not isinstance(config_args, dict):
            parser.error("The config must be a YAML mapping of argument names to values.")
        known_args = {action.dest for action in parser._actions}
        # Training snapshots also contain runtime metadata. Recompute it for the
        # current process instead of treating it as user configuration.
        runtime_metadata = {'distributed', 'world_size', 'rank', 'local_rank',
                            'total_batch_size', 'max_train_steps', 'epoch'}
        unknown_args = set(config_args) - known_args - runtime_metadata
        if unknown_args:
            parser.error(f"Unknown config keys: {', '.join(sorted(map(str, unknown_args)))}")
        parser.set_defaults(**{key: value for key, value in config_args.items()
                               if key not in runtime_metadata})

    # re-parse command-line args to overwrite with any command-line inputs
    args = parser.parse_args(argv)
    required = ('batch_size', 'num_workers', 'num_classes', 'num_epochs',
                'learning_rate', 'weight_decay', 'num_train_timesteps',
                'num_inference_steps', 'beta_start', 'beta_end', 'beta_schedule')
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error("Complete the config TODOs (or override them on the command line): "
                     + ', '.join(missing))
    for name in ('batch_size', 'num_classes', 'num_epochs', 'num_train_timesteps',
                 'num_inference_steps', 'image_size', 'unet_in_size', 'unet_in_ch', 'unet_ch'):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            parser.error(f"{name} must be a positive integer.")
    if isinstance(args.num_workers, bool) or not isinstance(args.num_workers, int) or args.num_workers < 0:
        parser.error("num_workers must be a nonnegative integer.")
    if args.num_inference_steps > args.num_train_timesteps:
        parser.error("num_inference_steps cannot exceed num_train_timesteps.")
    if not 0 < args.beta_start <= args.beta_end < 1:
        parser.error("Require 0 < beta_start <= beta_end < 1.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning_rate must be positive and weight_decay nonnegative.")
    return args


class LatentLoader:
    """Batches of cached VAE latents, kept on the GPU."""
    sampler = None

    def __init__(self, path, batch_size, device):
        data = torch.load(path, weights_only=True)
        self.mean, self.std, self.labels = [data[k].to(device) for k in ('mean', 'std', 'labels')]
        self.batch_size = batch_size

    def __len__(self):
        return len(self.labels) // self.batch_size

    def __iter__(self):
        perm = torch.randperm(len(self.labels), device=self.labels.device)
        for i in range(len(self)):
            idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
            flip = torch.randint(0, 2, idx.shape, device=idx.device)
            mean, std = self.mean[flip, idx].float(), self.std[flip, idx].float()
            yield (mean + std * torch.randn_like(mean)) * 0.1845, self.labels[idx]


def build_scheduler(args, scheduler_class=DDPMScheduler):
    return scheduler_class(
        num_train_timesteps=args.num_train_timesteps,
        num_inference_steps=args.num_inference_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        beta_schedule=args.beta_schedule,
        variance_type=args.variance_type,
        prediction_type=args.prediction_type,
        clip_sample=args.clip_sample,
        clip_sample_range=args.clip_sample_range,
    )


def amp_dtype_of(args):
    return {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(args.mixed_precision)


def main():

    # parse arguments
    args = parse_args()

    # seed everything
    seed_everything(args.seed)

    # setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    # setup distributed initialize and device
    device = init_distributed_device(args)
    if args.distributed:
        logger.info(
            'Training in distributed mode with multiple processes, 1 device per process.'
            f'Process {args.rank}, total {args.world_size}, device {args.device}.')
    else:
        logger.info(f'Training with a single process on 1 device ({args.device}).')
    assert args.rank >= 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


    # setup dataset
    logger.info("Creating dataset")
    # normalize images to [-1, 1], with random horizontal flip
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    if args.latent_cache:
        train_dataset = None
    elif args.dataset == 'cifar10':
        train_dataset = datasets.CIFAR10(args.data_dir, train=True, transform=transform, download=False)
    else:
        train_dataset = datasets.ImageFolder(args.data_dir, transform=transform)

    sampler = None
    if args.latent_cache:
        train_loader = LatentLoader(args.latent_cache, args.batch_size, device)
        train_dataset = train_loader.labels
    else:
        if args.distributed:
            sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
        shuffle = False if sampler else True
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
            persistent_workers=args.num_workers > 0)
    if train_dataset is None or train_loader is None:
        raise NotImplementedError("Complete the dataset and dataloader TODOs in train.py before training.")

    # calculate total batch_size
    total_batch_size = args.batch_size * args.world_size
    args.total_batch_size = total_batch_size

    # setup experiment folder
    os.makedirs(args.output_dir, exist_ok=True)
    if args.run_name is None:
        args.run_name = f'exp-{len(os.listdir(args.output_dir))}'
    else:
        args.run_name = f'exp-{len(os.listdir(args.output_dir))}-{args.run_name}'
    output_dir = os.path.join(args.output_dir, args.run_name)
    save_dir = os.path.join(output_dir, 'checkpoints')
    if is_primary(args):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'samples'), exist_ok=True)
        db = sqlite3.connect(os.path.join(output_dir, 'log.db'))
        db.execute('create table if not exists log (time real, step int, loss real, lr real, it_per_s real)')

    # setup model
    logger.info("Creating model")
    # unet
    unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch, ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks, dropout=args.unet_dropout, conditional=args.use_cfg, c_dim=args.unet_ch)
    # preint number of parameters
    num_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    logger.info(f"Number of parameters: {num_params / 10 ** 6:.2f}M")

    # ddpm scheduler
    scheduler = build_scheduler(args, DDPMScheduler)

    # NOTE: this is for latent DDPM
    vae = None
    if args.latent_ddpm:
        vae = VAE()
        # NOTE: do not change this
        vae.init_from_ckpt('pretrained/model.ckpt')
        vae.eval()

    # Note: this is for cfg
    class_embedder = None
    if args.use_cfg:
        class_embedder = ClassEmbedder(args.unet_ch, n_classes=args.num_classes)

    # send to device
    unet = unet.to(device)
    scheduler = scheduler.to(device)
    if vae:
        vae = vae.to(device)
    if class_embedder:
        class_embedder = class_embedder.to(device)

    # optimizer
    params = list(unet.parameters()) + (list(class_embedder.parameters()) if class_embedder else [])
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    resume_ckpt, start_epoch, resume_step = None, 0, 0
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        start_epoch, resume_step = resume_ckpt['epoch'] + 1, resume_ckpt['global_step']
    # linear warmup, then constant learning rate (as in DDPM)
    lr_scheduler = None
    if args.warmup_steps > 0:
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + 1 + resume_step) / args.warmup_steps))

    # max train steps
    num_update_steps_per_epoch = len(train_loader)
    args.max_train_steps = args.num_epochs * num_update_steps_per_epoch

    #  setup distributed training
    class_embedder_wo_ddp = class_embedder
    if args.distributed:
        unet = torch.nn.parallel.DistributedDataParallel(
            unet, device_ids=[args.device], output_device=args.device, find_unused_parameters=False)
        unet_wo_ddp = unet.module
        if class_embedder:
            class_embedder = torch.nn.parallel.DistributedDataParallel(
                class_embedder, device_ids=[args.device], output_device=args.device, find_unused_parameters=False)
            class_embedder_wo_ddp = class_embedder.module
    else:
        unet_wo_ddp = unet
        class_embedder_wo_ddp = class_embedder
    vae_wo_ddp = vae

    # EMA copy of the unet, used for sampling and saved in checkpoints
    ema_unet = None
    if args.ema_decay > 0:
        ema_unet = copy.deepcopy(unet_wo_ddp).eval().requires_grad_(False)
        ema_params = list(ema_unet.parameters())
        model_params = list(unet_wo_ddp.parameters())

    if resume_ckpt is not None:
        unet_wo_ddp.load_state_dict(resume_ckpt['unet_state_dict'])
        if ema_unet is not None:
            ema_unet.load_state_dict(resume_ckpt['ema_state_dict'])
        if class_embedder_wo_ddp is not None:
            class_embedder_wo_ddp.load_state_dict(resume_ckpt['class_embedder_state_dict'])
        optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
        logger.info(f"Resumed from {args.resume}: epoch {start_epoch}, step {resume_step}")
        del resume_ckpt

    unet_train = torch.compile(unet) if args.compile else unet

    # ddim for previews if requested
    if args.use_ddim:
        scheduler_wo_ddp = build_scheduler(args, DDIMScheduler).to(device)
    else:
        scheduler_wo_ddp = scheduler

    # NOTE: this pipeline is not differentiable and only for evaluatin
    amp_dtype = amp_dtype_of(args)
    pipeline = DDPMPipeline(ema_unet if ema_unet is not None else unet_wo_ddp, scheduler_wo_ddp,
                            vae=vae_wo_ddp, class_embedder=class_embedder_wo_ddp, amp_dtype=amp_dtype)
    pipeline._progress_bar_config = {'disable': True}


    # dump config file
    if is_primary(args):
        experiment_config = vars(args)
        with open(os.path.join(output_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
            # Use the round_trip_dump method to preserve the order and style
            file_yaml = yaml.YAML()
            file_yaml.dump(experiment_config, f)

    # start tracker
    if is_primary(args):
        wandb_logger = wandb.init(
            project='ddpm',
            name=args.run_name,
            config=vars(args))

    # Start training
    if is_primary(args):
        logger.info("***** Training arguments *****")
        logger.info(args)
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {args.num_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Total optimization steps per epoch {num_update_steps_per_epoch}")
        logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=True)

    t_start = time.time()
    global_step = resume_step
    out_of_time = False
    # training
    for epoch in range(start_epoch, args.num_epochs):

        # set epoch for distributed sampler, this is for distribution training
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        args.epoch = epoch
        if is_primary(args):
            logger.info(f"Epoch {epoch+1}/{args.num_epochs}")


        loss_m = AverageMeter()

        unet.train()
        scheduler.train()
        if class_embedder is not None:
            class_embedder.train()


        t_log = time.time()
        for step, (images, labels) in enumerate(train_loader):

            batch_size = images.size(0)

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)


            # NOTE: this is for latent DDPM
            if vae is not None and not args.latent_cache:
                # use vae to encode images as latents
                images = vae.encode(images)
                # NOTE: do not change  this line, this is to ensure the latent has unit std
                images = images * 0.1845

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                # NOTE: this is for CFG
                if class_embedder is not None:
                    class_emb = class_embedder(labels)
                else:
                    # NOTE: if not cfg, set class_emb to None
                    class_emb = None

                noise = torch.randn_like(images)

                timesteps = torch.randint(0, args.num_train_timesteps, (batch_size,), device=device, dtype=torch.long)

                noisy_images = scheduler.add_noise(images, noise, timesteps)

                model_pred = unet_train(noisy_images, timesteps, class_emb)

                if args.prediction_type == 'epsilon':
                    target = noise

                if args.min_snr_gamma > 0:
                    # Min-SNR-gamma: weight each sample by min(SNR, gamma) / SNR (epsilon prediction)
                    alpha_prod = scheduler.alphas_cumprod[timesteps].float()
                    snr = alpha_prod / (1 - alpha_prod)
                    weight = snr.clamp(max=args.min_snr_gamma) / snr
                    per_sample = F.mse_loss(model_pred.float(), target.float(), reduction='none').mean(dim=(1, 2, 3))
                    loss = (weight * per_sample).mean()
                else:
                    loss = F.mse_loss(model_pred.float(), target.float())

            # backward and step
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            if ema_unet is not None:
                # EMA warmup: small decay early on, so the EMA is not dominated by the random init
                decay = min(args.ema_decay, (1 + global_step) / (10 + global_step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, model_params, 1 - decay)
            global_step += 1

            progress_bar.update(1)

            # logger
            if step % 100 == 0 and is_primary(args):
                # record loss (only here, .item() syncs the GPU)
                loss_m.update(loss.item())
                rate = (100 if step else 1) / (time.time() - t_log)
                t_log = time.time()
                logger.info(f"Epoch {epoch+1}/{args.num_epochs}, Step {step}/{num_update_steps_per_epoch}, "
                            f"global {global_step}, Loss {loss.item():.4f} ({loss_m.avg:.4f}), "
                            f"lr {optimizer.param_groups[0]['lr']:.2e}, {rate:.2f} it/s, "
                            f"elapsed {(time.time() - t_start) / 3600:.2f} h")
                wandb_logger.log({'loss': loss_m.avg})
                db.execute('insert into log values (?, ?, ?, ?, ?)',
                           (time.time(), global_step, loss.item(), optimizer.param_groups[0]['lr'], rate))
                db.commit()

            if args.max_hours and time.time() - t_start > args.max_hours * 3600:
                out_of_time = True
                break
            if args.max_steps and global_step >= args.max_steps:
                out_of_time = True
                break

        last_epoch = out_of_time or epoch == args.num_epochs - 1

        # validation
        if (epoch + 1) % args.eval_every == 0 or last_epoch:
            # send unet to evaluation mode
            unet.eval()
            if class_embedder is not None:
                class_embedder.eval()
            generator = torch.Generator(device=device)
            generator.manual_seed(epoch + args.seed)

            # NOTE: this is for CFG
            if args.use_cfg:
                # random sample 4 classes
                classes = torch.randint(0, args.num_classes, (4,), device=device)
                gen_images = pipeline(batch_size=4, num_inference_steps=args.num_inference_steps, classes=classes,
                                      guidance_scale=args.cfg_guidance_scale, generator=generator, device=device)
            else:
                gen_images = pipeline(batch_size=4, num_inference_steps=args.num_inference_steps,
                                      generator=generator, device=device)

            # create a blank canvas for the grid
            grid_image = Image.new('RGB', (4 * args.image_size, 1 * args.image_size))
            # paste images into the grid
            for i, image in enumerate(gen_images):
                x = (i % 4) * args.image_size
                y = 0
                grid_image.paste(image, (x, y))

            # Send to wandb
            if is_primary(args):
                grid_image.save(os.path.join(output_dir, 'samples', f'epoch_{epoch:04d}.png'))
                wandb_logger.log({'gen_images': wandb.Image(grid_image)})

        # save checkpoint
        if is_primary(args) and ((epoch + 1) % args.save_every == 0 or last_epoch):
            save_checkpoint(unet_wo_ddp, scheduler_wo_ddp, vae_wo_ddp, class_embedder_wo_ddp, optimizer, epoch,
                            save_dir=save_dir, ema=ema_unet, global_step=global_step)

        if out_of_time:
            logger.info(f"Reached the time or step limit, stopping after {global_step} steps.")
            break


if __name__ == '__main__':
    main()
