# Compare our DDPM / DDIM schedulers against Hugging Face diffusers on identical inputs
# and random seeds. Every printed max abs error should be 0.
# Usage: python tools/check_vs_diffusers.py   (needs `pip install diffusers`)
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schedulers import DDPMScheduler, DDIMScheduler
import diffusers
torch.manual_seed(0)
x0 = torch.randn(4, 3, 8, 8); eps = torch.randn_like(x0); t = torch.tensor([0, 10, 500, 999])
ours = DDPMScheduler(1000, beta_start=1e-4, beta_end=0.02, clip_sample=True)
ref = diffusers.DDPMScheduler(1000, beta_start=1e-4, beta_end=0.02, clip_sample=True, variance_type="fixed_small", timestep_spacing="trailing")
print("add_noise", (ours.add_noise(x0, eps, t) - ref.add_noise(x0, eps, t)).abs().max().item())
for n in (1000, 100):
    ours.set_timesteps(n); ref.set_timesteps(n)
    assert torch.equal(ours.timesteps.cpu(), ref.timesteps.cpu()), (ours.timesteps[:5], ref.timesteps[:5])
    err = 0
    for tt in ours.timesteps[[0, 1, n // 2, -2, -1]]:
        x = torch.randn(4, 3, 8, 8); out = torch.randn_like(x)
        a = ours.step(out, tt, x, generator=torch.Generator().manual_seed(1))
        b = ref.step(out, tt, x, generator=torch.Generator().manual_seed(1)).prev_sample
        err = max(err, (a - b).abs().max().item())
    print(f"DDPM step n={n}", err)
for n, eta in ((50, 0.0), (50, 1.0), (10, 0.0)):
    ours = DDIMScheduler(1000, num_inference_steps=n, beta_start=1e-4, beta_end=0.02, clip_sample=True)
    ref = diffusers.DDIMScheduler(1000, beta_start=1e-4, beta_end=0.02, clip_sample=True, timestep_spacing="trailing", set_alpha_to_one=True)
    ref.set_timesteps(n)
    assert torch.equal(ours.timesteps.cpu(), ref.timesteps.cpu())
    err = 0
    for tt in ours.timesteps[[0, 1, n // 2, -1]]:
        x = torch.randn(4, 3, 8, 8); out = torch.randn_like(x)
        a = ours.step(out, tt, x, generator=torch.Generator().manual_seed(1), eta=eta)
        b = ref.step(out, tt, x, eta=eta, generator=torch.Generator().manual_seed(1)).prev_sample
        err = max(err, (a - b).abs().max().item())
    print(f"DDIM step n={n} eta={eta}", err)
