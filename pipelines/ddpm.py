
from typing import List, Optional, Tuple, Union
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from utils import randn_tensor



class DDPMPipeline:
    def __init__(self, unet, scheduler, vae=None, class_embedder=None, amp_dtype=None):
        self.unet = unet
        self.scheduler = scheduler
        # autocast dtype for the unet forward (e.g. torch.bfloat16); scheduler math stays fp32
        self.amp_dtype = amp_dtype

        # NOTE: this is for latent DDPM
        self.vae = None
        if vae is not None:
            self.vae = vae

        # NOTE: this is for CFG
        if class_embedder is not None:
            self.class_embedder = class_embedder

    def numpy_to_pil(self, images):
        """
        Convert a numpy image or a batch of images to a PIL image.
        """
        if images.ndim == 3:
            images = images[None, ...]
        images = (images * 255).round().astype("uint8")
        if images.shape[-1] == 1:
            # special case for grayscale (single channel) images
            pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
        else:
            pil_images = [Image.fromarray(image) for image in images]

        return pil_images

    def progress_bar(self, iterable=None, total=None):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        elif not isinstance(self._progress_bar_config, dict):
            raise ValueError(
                f"`self._progress_bar_config` should be of type `dict`, but is {type(self._progress_bar_config)}."
            )

        if iterable is not None:
            return tqdm(iterable, **self._progress_bar_config)
        elif total is not None:
            return tqdm(total=total, **self._progress_bar_config)
        else:
            raise ValueError("Either `total` or `iterable` has to be defined.")

    def _prepare_conditioning_inputs(self, batch_size, classes, guidance_scale, device):
        """Validate class inputs and decide whether guidance is used."""
        if classes is None:
            if guidance_scale is not None:
                raise ValueError("Provide classes when specifying guidance_scale.")
            return None, False
        if not hasattr(self, "class_embedder"):
            raise ValueError("class_embedder is required when classes are provided.")
        if isinstance(classes, int):
            classes = [classes] * batch_size
        classes = torch.as_tensor(classes, dtype=torch.long, device=device)
        if classes.shape != (batch_size,):
            raise ValueError("Provide one class per image in batch_size.")
        use_guidance = guidance_scale is not None and guidance_scale != 1.0
        return classes, use_guidance

    def _unet(self, x, t, c):
        if self.amp_dtype is None:
            return self.unet(x, t, c)
        with torch.autocast(device_type=x.device.type, dtype=self.amp_dtype):
            return self.unet(x, t, c).float()

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int = 1,
        num_inference_steps: int = 1000,
        classes: Optional[Union[int, List[int]]] = None,
        guidance_scale : Optional[float] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        device = None,
        output_type: str = "pil",
    ):
        image_shape = (batch_size, self.unet.input_ch, self.unet.input_size, self.unet.input_size)
        if device is None:
            device = next(self.unet.parameters()).device
        device = torch.device(device)

        # NOTE: this is for CFG
        classes, use_guidance = self._prepare_conditioning_inputs(
            batch_size, classes, guidance_scale, device
        )

        if classes is not None:
            # the extra index num_classes is the "null" class
            uncond_classes = torch.full_like(classes, self.class_embedder.num_classes)
            class_embeds = self.class_embedder(classes)
            uncond_embeds = self.class_embedder(uncond_classes)

        # starts with random noise
        image = randn_tensor(image_shape, generator=generator, device=device)

        # set step values using set_timesteps of scheduler
        self.scheduler.set_timesteps(num_inference_steps, device=device)

        # inverse diffusion process with for loop
        for t in self.progress_bar(self.scheduler.timesteps):

            # NOTE: this is for CFG
            if use_guidance:
                model_input = torch.cat([image, image], dim=0)
                c = torch.cat([uncond_embeds, class_embeds], dim=0)
            else:
                model_input = image
                # A scale of 1 uses the conditional prediction without CFG mixing.
                c = class_embeds if classes is not None else None

            # 1. predict noise model_output
            model_output = self._unet(model_input, t, c)

            if use_guidance:
                uncond_model_output, cond_model_output = model_output.chunk(2)
                model_output = uncond_model_output + guidance_scale * (cond_model_output - uncond_model_output)

            # 2. compute previous image: x_t -> x_t-1 using scheduler
            image = self.scheduler.step(model_output, t, image, generator=generator)


        # NOTE: this is for latent DDPM
        if self.vae is not None:
            # NOTE: remember to rescale your images
            image = self.vae.decode(image / 0.1845)
            image = image.clamp(-1, 1)

        # re-scale [-1, 1] to [0, 1]
        image = (image / 2 + 0.5).clamp(0, 1)

        if output_type == "tensor":
            # uint8 (N, 3, H, W), what torchmetrics FID / IS expect
            return (image * 255).round().to(torch.uint8)

        # convert to PIL images
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        image = self.numpy_to_pil(image)

        return image


