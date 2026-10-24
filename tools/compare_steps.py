# Generate 8 images from the same initial noise with DDIM 1/2/5/10/20/50/100 steps and DDPM 1000 steps,
# one row per setting, and save them as one grid.
# Usage: python tools/compare_steps.py <ckpt> <out.png>
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchvision.utils import save_image
from models import UNet
from schedulers import DDPMScheduler, DDIMScheduler
from pipelines import DDPMPipeline
from utils import load_checkpoint
from train import parse_args, build_scheduler
ckpt, out = sys.argv[1], sys.argv[2]
cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ckpt))), "config.yaml")
args = parse_args(["--config", cfg])
dev = torch.device("cuda")
unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch, ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks, dropout=args.unet_dropout).to(dev)
sched = build_scheduler(args).to(dev)
load_checkpoint(unet, sched, checkpoint_path=ckpt, use_ema=True); unet.eval()
rows = []
for kind, steps in [("ddim", 1), ("ddim", 2), ("ddim", 5), ("ddim", 10), ("ddim", 20), ("ddim", 50), ("ddim", 100), ("ddpm", 1000)]:
    args.num_inference_steps = steps
    s = build_scheduler(args, DDIMScheduler if kind == "ddim" else DDPMScheduler).to(dev)
    pipe = DDPMPipeline(unet, s, amp_dtype=torch.bfloat16); pipe._progress_bar_config = {"disable": True}
    g = torch.Generator(device=dev).manual_seed(1234)  # same initial noise for every row
    rows.append(pipe(batch_size=8, num_inference_steps=steps, generator=g, device=dev, output_type="tensor").cpu())
    print(kind, steps, "done", flush=True)
save_image(torch.cat(rows).float() / 255, out, nrow=8, padding=2, pad_value=1.0)
print("saved", out)
