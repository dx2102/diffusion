# Encode the training images with the VAE once, so training does not run the encoder at every step.
# Usage: python tools/cache_latents.py <image folder> <output file>
import os
import sys
import torch
from torchvision import datasets, transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import VAE


def main():
    src, out = sys.argv[1:3]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vae = VAE()
    vae.init_from_ckpt('pretrained/model.ckpt')
    vae.eval().to(device)

    transform = transforms.Compose([
        transforms.Resize(128), transforms.CenterCrop(128), transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.ImageFolder(src, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, num_workers=8)

    means, stds, labels = [], [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device)
            # original and horizontally flipped
            h = vae.quant_conv(vae.encoder(torch.cat([x, x.flip(3)])))
            mean, logvar = h.chunk(2, dim=1)
            std = torch.exp(0.5 * logvar.clamp(-30, 20))
            means.append(mean.half().cpu().unflatten(0, (2, -1)))
            stds.append(std.half().cpu().unflatten(0, (2, -1)))
            labels.append(y.clone())  # a copy, so the worker can release its shared memory
            if i % 100 == 0:
                print(f'{i}/{len(loader)}', flush=True)
    means, stds, labels = torch.cat(means, 1), torch.cat(stds, 1), torch.cat(labels)
    torch.save({'mean': means, 'std': stds, 'labels': labels}, out)
    print('saved', tuple(means.shape), 'scaled std', (means.float() * 0.1845).std().item())


if __name__ == '__main__':
    main()
