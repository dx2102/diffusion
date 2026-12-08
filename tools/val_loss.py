# Denoising error of trained latent models on held-out (validation) and training images, per timestep.
# Also samples a few images of one class with each model, for the failure case figure.
# Usage: python tools/val_loss.py <config> <out_dir> <train_root> <val_root> name=ckpt [name=ckpt ...]
# Run from a folder that has pretrained/model.ckpt (the VAE).
import json
import os
import sys
import time
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import UNet, VAE, ClassEmbedder
from schedulers import DDIMScheduler
from pipelines import DDPMPipeline
from train import parse_args, build_scheduler

config, out_dir, train_root, val_root = sys.argv[1:5]
models = dict(a.split('=', 1) for a in sys.argv[5:])
args = parse_args(['--config', config, '--num_inference_steps', '50'])
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
os.makedirs(out_dir, exist_ok=True)
t0 = time.time()

vae = VAE()
vae.init_from_ckpt('pretrained/model.ckpt')
vae.eval().to(device)
transform = transforms.Compose([transforms.Resize(128), transforms.CenterCrop(128), transforms.ToTensor(),
                                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])


def encode(root):
    data = datasets.ImageFolder(root, transform=transform)
    loader = torch.utils.data.DataLoader(data, batch_size=100, num_workers=0)
    zs, ys = [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for x, y in loader:
            zs.append(vae.encode(x.to(device)) * 0.1845)
            ys.append(y.to(device))
    return torch.cat(zs), torch.cat(ys)


splits = {'train': encode(train_root), 'validation': encode(val_root)}
print(f'encoded {[len(v[1]) for v in splits.values()]} images, {time.time() - t0:.0f} s', flush=True)

scheduler = build_scheduler(args).to(device)
alpha_prod = scheduler.alphas_cumprod.to(device)
t_grid = [0, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999]
results = {'t_grid': t_grid}
for name, ckpt in models.items():
    unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch,
                ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks,
                dropout=args.unet_dropout, conditional=True, c_dim=args.unet_ch)
    embedder = ClassEmbedder(args.unet_ch, n_classes=args.num_classes)
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    unet.load_state_dict(state['ema_state_dict'])
    embedder.load_state_dict(state['class_embedder_state_dict'])
    unet.to(device).eval()
    embedder.to(device).eval()
    results[name] = {}
    with torch.no_grad():
        for split, (z, y) in splits.items():
            c = embedder(y)
            per_t = []
            for t in t_grid:
                g = torch.Generator().manual_seed(t)
                noise = torch.randn(z.shape, generator=g).to(device)
                ts = torch.full((len(z),), t, device=device, dtype=torch.long)
                xt = scheduler.add_noise(z, noise, ts)
                err = sum(F.mse_loss(unet(xt[i:i + 250], ts[i:i + 250], c[i:i + 250]), noise[i:i + 250], reduction='sum').item()
                          for i in range(0, len(z), 250)) / noise.numel()
                per_t.append(err)
            results[name][split] = per_t
            print(name, split, [round(e, 4) for e in per_t], f'{time.time() - t0:.0f} s', flush=True)
    # failure case: alligator (class 32), 8 samples at w = 4, same noise for every model
    pipe = DDPMPipeline(unet, build_scheduler(args, DDIMScheduler).to(device), vae=vae, class_embedder=embedder)
    pipe._progress_bar_config = {'disable': True}
    torch.manual_seed(1)
    imgs = pipe(batch_size=8, num_inference_steps=50, classes=[32] * 8, guidance_scale=4.0, device=device,
                output_type='tensor')
    save_image(imgs.float().cpu() / 255, os.path.join(out_dir, f'alligator_{name}.png'), nrow=8, padding=2, pad_value=1)
json.dump(results, open(os.path.join(out_dir, 'val_loss.json'), 'w'), indent=1)
print(f'done, {time.time() - t0:.0f} s')
