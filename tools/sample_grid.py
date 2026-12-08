# Samples for a few classes (columns) at several guidance scales (rows), same noise in every row.
# Usage: python tools/sample_grid.py <config> <ckpt> <out.png> [steps]
import os
import sys
import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import UNet, VAE, ClassEmbedder
from schedulers import DDIMScheduler
from pipelines import DDPMPipeline
from train import parse_args, build_scheduler, amp_dtype_of
from utils import load_checkpoint

config, ckpt, out = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 50
args = parse_args(['--config', config, '--num_inference_steps', str(steps)])
device = torch.device('cuda')
# goldfish, bald eagle, peacock, flamingo, jellyfish, pelican, cockatoo, alligator
classes = [1, 16, 58, 88, 72, 97, 60, 32]
scales = [1.0, 2.0, 4.0]

unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch,
            ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks,
            dropout=args.unet_dropout, conditional=True, c_dim=args.unet_ch).to(device)
vae = VAE().to(device).eval()
vae.init_from_ckpt('pretrained/model.ckpt')
embedder = ClassEmbedder(args.unet_ch, n_classes=args.num_classes).to(device)
scheduler = build_scheduler(args, DDIMScheduler).to(device)
load_checkpoint(unet, scheduler, vae=vae, class_embedder=embedder, checkpoint_path=ckpt, use_ema=True)
unet.eval()
embedder.eval()
pipeline = DDPMPipeline(unet, scheduler, vae=vae, class_embedder=embedder, amp_dtype=amp_dtype_of(args))
pipeline._progress_bar_config = {'disable': True}
rows = []
for w in scales:
    generator = torch.Generator(device=device).manual_seed(0)
    rows.append(pipeline(batch_size=len(classes), num_inference_steps=steps, classes=classes, guidance_scale=w,
                         generator=generator, device=device, output_type='tensor').cpu())
save_image(torch.cat(rows).float() / 255, out, nrow=len(classes), padding=4, pad_value=1)
print('saved', out)
