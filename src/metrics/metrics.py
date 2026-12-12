import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """
    Calculate PSNR between two images.
    
    Args:
        img1, img2: Images in range [0, 1], shape [B, C, H, W] or [C, H, W]
    
    Returns:
        PSNR value in dB
    """
    if img1.dim() == 4:
        img1 = img1[0]
        img2 = img2[0]
    
    img1_np = img1.cpu().numpy().transpose(1, 2, 0)
    img2_np = img2.cpu().numpy().transpose(1, 2, 0)
    
    psnr = peak_signal_noise_ratio(img1_np, img2_np, data_range=1.0)
    return float(psnr)

def calculate_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """
    Calculate SSIM between two images.
    
    Args:
        img1, img2: Images in range [0, 1], shape [B, C, H, W] or [C, H, W]
    
    Returns:
        SSIM value
    """
    if img1.dim() == 4:
        img1 = img1[0]
        img2 = img2[0]
    
    img1_np = img1.cpu().numpy().transpose(1, 2, 0)
    img2_np = img2.cpu().numpy().transpose(1, 2, 0)
    
    ssim = structural_similarity(
        img1_np,
        img2_np,
        data_range=1.0,
        channel_axis=2
    )
    return float(ssim)

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
