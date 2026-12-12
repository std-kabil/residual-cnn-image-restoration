from __future__ import annotations

import torch
import torch.nn.functional as F


class SyntheticDegradation:
    """Create same-size low-detail inputs from clean images.

    Images are blurred, downsampled, then bicubic-upsampled. The returned
    residual is ``clean - degraded`` so callers can verify the reconstruction
    target or use it for diagnostics.
    """

    def __init__(
        self,
        scale_factor: int = 2,
        blur_kernel_size: int = 7,
        blur_sigma: float = 1.6,
        add_noise: bool = False,
        noise_sigma: float = 0.0,
    ) -> None:
        if scale_factor < 1:
            raise ValueError("scale_factor must be at least 1")
        if blur_kernel_size < 1 or blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be a positive odd number")
        if blur_sigma < 0 or noise_sigma < 0:
            raise ValueError("blur_sigma and noise_sigma cannot be negative")
        self.scale_factor = scale_factor
        self.blur_kernel_size = blur_kernel_size
        self.blur_sigma = blur_sigma
        self.add_noise = add_noise
        self.noise_sigma = noise_sigma

    def _blur(self, image: torch.Tensor) -> torch.Tensor:
        if self.blur_sigma == 0 or self.blur_kernel_size == 1:
            return image
        radius = self.blur_kernel_size // 2
        coordinates = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel_1d = torch.exp(-(coordinates**2) / (2 * self.blur_sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        channels = image.shape[1]
        kernel = kernel_2d.expand(channels, 1, -1, -1).contiguous()
        padding_mode = "reflect" if min(image.shape[-2:]) > radius else "replicate"
        padded = F.pad(image, (radius, radius, radius, radius), mode=padding_mode)
        return F.conv2d(padded, kernel, groups=channels)

    def __call__(self, clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squeezed = clean.ndim == 3
        if squeezed:
            clean = clean.unsqueeze(0)
        if clean.ndim != 4:
            raise ValueError("Expected an image shaped [C,H,W] or a batch [B,C,H,W]")

        height, width = clean.shape[-2:]
        degraded = self._blur(clean)
        if self.scale_factor > 1:
            low_height = max(1, height // self.scale_factor)
            low_width = max(1, width // self.scale_factor)
            degraded = F.interpolate(
                degraded,
                size=(low_height, low_width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            degraded = F.interpolate(
                degraded,
                size=(height, width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        if self.add_noise and self.noise_sigma > 0:
            degraded = degraded + torch.randn_like(degraded) * self.noise_sigma
        degraded = degraded.clamp(0, 1)
        residual = clean - degraded
        if squeezed:
            return degraded.squeeze(0), residual.squeeze(0)
        return degraded, residual
