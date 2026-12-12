import torch
import torch.nn as nn
from pathlib import Path
import argparse
from tqdm import tqdm
import yaml

from data.dataset import create_dataloaders
from models.residual_cnn import create_model
from metrics.metrics import calculate_psnr, calculate_ssim, AverageMeter

@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader,
    device: torch.device
):
    """Evaluate model on validation set."""
    model.eval()
    
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    
    for input_img, target_img, _ in tqdm(val_loader, desc="Evaluating"):
        input_img = input_img.to(device)
        target_img = target_img.to(device)
        
        pred_residual = model(input_img)
        pred_img = torch.clamp(input_img + pred_residual, 0, 1)
        
        psnr = calculate_psnr(pred_img, target_img)
        ssim = calculate_ssim(pred_img, target_img)
        
        psnr_meter.update(psnr)
        ssim_meter.update(ssim)
    
    print(f"\nEvaluation Results:")
    print(f"  PSNR: {psnr_meter.avg:.2f} dB")
    print(f"  SSIM: {ssim_meter.avg:.4f}")
    
    return psnr_meter.avg, ssim_meter.avg

def main():
    parser = argparse.ArgumentParser(description='Evaluate image clearing model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    config['data']['dataset_path'] = args.dataset_path
    
    model = create_model(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Training best PSNR: {checkpoint['best_psnr']:.2f} dB\n")
    
    _, val_loader = create_dataloaders(config)
    
    evaluate(model, val_loader, device)

if __name__ == '__main__':
    main()
