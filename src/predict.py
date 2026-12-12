import torch
import torch.nn as nn
from pathlib import Path
import argparse
from PIL import Image
import numpy as np
import yaml

from models.residual_cnn import create_model

def load_image(image_path: str) -> torch.Tensor:
    """Load image and convert to tensor."""
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return img_tensor

def save_image(tensor: torch.Tensor, output_path: str):
    """Save tensor as image."""
    img_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_np)
    img.save(output_path)
    print(f"Saved to: {output_path}")

@torch.no_grad()
def predict(
    model: nn.Module,
    input_path: str,
    output_path: str,
    device: torch.device
):
    """Run inference on a single image."""
    model.eval()
    
    input_img = load_image(input_path).to(device)
    
    C, H, W = input_img.shape[1:]
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    
    if pad_h > 0 or pad_w > 0:
        input_img = torch.nn.functional.pad(input_img, (0, pad_w, 0, pad_h), mode='reflect')
    
    pred_residual = model(input_img)
    
    pred_img = torch.clamp(input_img + pred_residual, 0, 1)
    
    if pad_h > 0 or pad_w > 0:
        pred_img = pred_img[:, :, :H, :W]
    
    save_image(pred_img, output_path)

def main():
    parser = argparse.ArgumentParser(description='Image clearing inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, required=True, help='Output image path')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    
    model = create_model(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Best PSNR: {checkpoint['best_psnr']:.2f} dB")
    
    predict(model, args.input, args.output, device)

if __name__ == '__main__':
    main()
