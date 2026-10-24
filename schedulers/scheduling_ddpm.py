from typing import List, Optional, Tuple, Union
from numbers import Integral
import math

import torch
import torch.nn as nn
import numpy as np

from utils import randn_tensor


def cosine_betas(num_train_timesteps, s=0.008, max_beta=0.999):
    # Improved DDPM (Nichol & Dhariwal 2021), eq. 17
    f = lambda t: math.cos((t / num_train_timesteps + s) / (1 + s) * math.pi / 2) ** 2
    betas = [min(1 - f(i + 1) / f(i), max_beta) for i in range(num_train_timesteps)]
    return torch.tensor(betas, dtype=torch.float32)


class DDPMScheduler(nn.Module):

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        num_inference_steps: Optional[int] = None,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = 'linear',
        variance_type: str = "fixed_small",
        prediction_type: str = 'epsilon',
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
    ):
        """
        Args:
            num_train_timesteps (`int`): number of diffusion steps T used in training.
            num_inference_steps (`int`): number of sampling steps (can be smaller than T).
            beta_start, beta_end, beta_schedule: the variance schedule beta_1..beta_T.
            variance_type: 'fixed_small' (posterior variance) or 'fixed_large' (beta_t).
            prediction_type: only 'epsilon' is supported.
            clip_sample, clip_sample_range: clamp the predicted x_0 at each step.
        """
        super(DDPMScheduler, self).__init__()

        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        self.variance_type = variance_type
        self.prediction_type = prediction_type
        self.beta = beta_start
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range


        if self.beta_schedule == 'linear':
            # This is the DDPM implementation
            betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
        elif self.beta_schedule == 'cosine':
            betas = cosine_betas(num_train_timesteps)
        else:
            raise NotImplementedError(f"Beta schedule {self.beta_schedule} not implemented.")
        self.register_buffer("betas", betas)

        alphas = 1.0 - betas
        self.register_buffer("alphas", alphas)
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

        # full chain T-1, ..., 0 by default
        timesteps = torch.arange(num_train_timesteps - 1, -1, -1, dtype=torch.long)
        # Inference step selection is rebuilt for each run, not restored from training.
        self.register_buffer("timesteps", timesteps, persistent=False)


    def set_timesteps(
        self,
        num_inference_steps: int = 250,
        device: Union[str, torch.device] = None,
    ):
        """
        Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps (`int`):
                The number of diffusion steps used when generating samples with a pre-trained model. If used,
                `timesteps` must be `None`.
            device (`str` or `torch.device`, *optional*):
                The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        """
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, Integral) or num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be a positive integer.")
        if num_inference_steps > self.num_train_timesteps:
            raise ValueError(
                f"`num_inference_steps`: {num_inference_steps} cannot be larger than `self.config.train_timesteps`:"
                f" {self.num_train_timesteps} as the unet model trained with this scheduler can only handle"
                f" maximal {self.num_train_timesteps} timesteps."
            )

        self.num_inference_steps = int(num_inference_steps)
        # "trailing" spacing (Lin et al. 2024): always start from t = T-1, e.g. 999, 979, ..., 19 for 50 steps.
        # With 1000 steps this is exactly 999, ..., 0.
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        timesteps = self.num_train_timesteps - 1 - np.arange(self.num_inference_steps) * step_ratio
        timesteps = timesteps.astype(np.int64)
        self.timesteps = torch.from_numpy(timesteps).to(device)


    def __len__(self):
        return self.num_train_timesteps


    def previous_timestep(self, timestep):
        """
        Get the previous timestep for a given timestep.

        Args:
            timestep (`int`): The current timestep.

        Return:
            prev_t (`int`): The previous timestep.
        """
        num_inference_steps = (
            self.num_inference_steps if self.num_inference_steps else self.num_train_timesteps
        )
        prev_t = timestep - self.num_train_timesteps // num_inference_steps
        return prev_t

    def _alpha_prod(self, t):
        # \bar{alpha}_t, with \bar{alpha}_{-1} = 1 (x_0 has no noise)
        if t >= 0:
            return self.alphas_cumprod[t]
        return torch.ones((), device=self.alphas_cumprod.device, dtype=self.alphas_cumprod.dtype)

    def _get_variance(self, t):
        """
        This is one of the most important functions in the DDPM. It calculates the variance $sigma_t$ for a given timestep.

        Args:
            t (`int`): The current timestep.

        Return:
            variance (`torch.Tensor`): The variance $sigma_t$ for the given timestep.
        """

        prev_t = self.previous_timestep(t)
        alpha_prod_t = self._alpha_prod(t)
        alpha_prod_t_prev = self._alpha_prod(prev_t)
        # beta of the (possibly strided) step prev_t -> t
        current_beta_t = 1 - alpha_prod_t / alpha_prod_t_prev

        # posterior variance \tilde{beta}_t, eq. (7) of https://arxiv.org/pdf/2006.11239.pdf
        variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * current_beta_t

        # we always take the log of variance, so clamp it to ensure it's not 0
        variance = torch.clamp(variance, min=1e-20)

        # two types of variance as mentioned in Section 3.2 of https://arxiv.org/pdf/2006.11239.pdf
        # 1. fixed_small: sigma_t^2 = \tilde{beta}_t, optimal for x_0 being deterministic
        # 2. fixed_large: sigma_t^2 = beta_t, optimal for x_0 ~ N(0, 1)
        if self.variance_type == "fixed_small":
            pass
        elif self.variance_type == "fixed_large":
            variance = current_beta_t
        else:
            raise NotImplementedError(f"Variance type {self.variance_type} not implemented.")

        return variance


    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """
        Add noise to the original samples. This function is used to add noise to the original samples at the beginning of each training iteration.


        Args:
            original_samples (`torch.Tensor`):
                The original samples.
            noise (`torch.Tensor`):
                The noise tensor.
            timesteps (`torch.IntTensor`):
                The timesteps.

        Return:
            noisy_samples (`torch.Tensor`):
                The noisy samples.
        """

        # make sure alphas the on the same device as samples
        alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)
        timesteps = timesteps.to(original_samples.device)

        sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        # x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps, eq. (4) of https://arxiv.org/pdf/2006.11239.pdf
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples


    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
    ) -> torch.Tensor:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.

        Returns:
            pred_prev_sample (`torch.Tensor`):
                The predicted previous sample.
        """


        t = timestep
        prev_t = self.previous_timestep(t)

        # 1. compute alphas, betas
        alpha_prod_t = self._alpha_prod(t)
        alpha_prod_t_prev = self._alpha_prod(prev_t)
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # 2. compute predicted original sample from predicted noise also called
        # "predicted x_0" of formula (15) from https://arxiv.org/pdf/2006.11239.pdf
        if self.prediction_type == 'epsilon':
            pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        else:
            raise NotImplementedError(f"Prediction type {self.prediction_type} not implemented.")

        # 3. Clip or threshold "predicted x_0" (for better sampling quality)
        if self.clip_sample:
            pred_original_sample = pred_original_sample.clamp(
                -self.clip_sample_range, self.clip_sample_range
            )

        # 4. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_original_sample_coeff = (alpha_prod_t_prev ** 0.5 * current_beta_t) / beta_prod_t
        current_sample_coeff = current_alpha_t ** 0.5 * beta_prod_t_prev / beta_prod_t

        # 5. Compute predicted previous sample µ_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample


        # 6. Add noise
        variance = 0
        if t > 0:
            device = model_output.device
            variance_noise = randn_tensor(
                model_output.shape, generator=generator, device=device, dtype=model_output.dtype
            )
            variance = (self._get_variance(t) ** 0.5) * variance_noise

        pred_prev_sample = pred_prev_sample + variance

        return pred_prev_sample
