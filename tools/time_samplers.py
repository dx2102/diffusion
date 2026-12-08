# Time DDIM and DDPM sampling of 5000 CIFAR-10 images on an idle GPU (no metrics).
# Usage: python tools/time_samplers.py <config> <ckpt>
import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import UNet
from schedulers import DDPMScheduler, DDIMScheduler
from pipelines import DDPMPipeline
from train import parse_args, build_scheduler, amp_dtype_of
from utils import load_checkpoint

config, ckpt = sys.argv[1:3]
args = parse_args(['--config', config])
device = torch.device('cuda')
unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch,
            ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks,
            dropout=args.unet_dropout, conditional=False, c_dim=args.unet_ch).to(device).eval()
load_checkpoint(unet, build_scheduler(args), checkpoint_path=ckpt, use_ema=True)
unet = torch.compile(unet)
batch = 500
for name, cls, steps in [('DDIM', DDIMScheduler, 100), ('DDPM', DDPMScheduler, 1000), ('DDIM', DDIMScheduler, 10)]:
    args.num_inference_steps = steps
    pipe = DDPMPipeline(unet, build_scheduler(args, cls).to(device), amp_dtype=amp_dtype_of(args))
    pipe._progress_bar_config = {'disable': True}
    pipe(batch_size=batch, num_inference_steps=2, device=device, output_type='tensor')  # compile and warm up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(5000 // batch):
        pipe(batch_size=batch, num_inference_steps=steps, device=device, output_type='tensor')
    torch.cuda.synchronize()
    print(f'{name} {steps} steps: {time.time() - t:.1f} s for 5000 images', flush=True)
