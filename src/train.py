import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import yaml
import argparse
from tqdm import tqdm
import random
import numpy as np

from data.dataset import create_dataloaders
from models.residual_cnn import create_model
from losses.losses import create_loss
from metrics.metrics import calculate_psnr, calculate_ssim, AverageMeter

def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def create_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Create optimizer from config."""
    optimizer_type = config['training']['optimizer']
    lr = config['training']['lr']
    weight_decay = config['training']['weight_decay']
    
    if optimizer_type == 'Adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'AdamW':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

def create_scheduler(optimizer: optim.Optimizer, config: dict, steps_per_epoch: int):
    """Create learning rate scheduler."""
    scheduler_type = config['training']['lr_scheduler']
    total_epochs = config['training']['epochs']
    warmup_epochs = config['training']['warmup_epochs']
    
    if scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=1e-7
        )
    elif scheduler_type == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=total_epochs // 3,
            gamma=0.5
        )
    else:
        return None

def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    config: dict,
    writer: SummaryWriter,
    global_step: int
) -> int:
    """Train for one epoch."""
    model.train()
    loss_meter = AverageMeter()
    use_amp = config['training'].get('use_amp', False)
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (input_img, target_img, target_residual) in enumerate(pbar):
        input_img = input_img.to(device, non_blocking=True)
        target_img = target_img.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        with autocast(enabled=use_amp):
            pred_residual = model(input_img)
            pred_img = torch.clamp(input_img + pred_residual, 0, 1)
            loss = criterion(pred_img, target_img)
        
        if use_amp:
            scaler.scale(loss).backward()
            if config['training']['grad_clip'] is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config['training']['grad_clip']
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config['training']['grad_clip'] is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config['training']['grad_clip']
                )
            optimizer.step()
        
        loss_meter.update(loss.item(), input_img.size(0))
        
        pbar.set_postfix({'loss': f"{loss_meter.avg:.4f}"})
        
        if global_step % config['logging']['log_freq'] == 0:
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
        
        global_step += 1
    
    return global_step

@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    global_step: int,
    config: dict
):
    """Validate the model."""
    model.eval()
    
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    
    num_vis = min(config['logging']['num_val_images'], len(val_loader))
    
    for idx, (input_img, target_img, target_residual) in enumerate(tqdm(val_loader, desc="Validation")):
        input_img = input_img.to(device)
        target_img = target_img.to(device)
        
        pred_residual = model(input_img)
        pred_img = torch.clamp(input_img + pred_residual, 0, 1)
        
        loss = criterion(pred_img, target_img)
        loss_meter.update(loss.item())
        
        psnr = calculate_psnr(pred_img, target_img)
        ssim = calculate_ssim(pred_img, target_img)
        
        psnr_meter.update(psnr)
        ssim_meter.update(ssim)
        
        if idx < num_vis:
            writer.add_images(f'val/input_{idx}', input_img, global_step)
            writer.add_images(f'val/pred_{idx}', pred_img, global_step)
            writer.add_images(f'val/target_{idx}', target_img, global_step)
            
            residual_vis = (pred_residual + 0.5).clamp(0, 1)
            writer.add_images(f'val/residual_{idx}', residual_vis, global_step)
    
    writer.add_scalar('val/loss', loss_meter.avg, global_step)
    writer.add_scalar('val/psnr', psnr_meter.avg, global_step)
    writer.add_scalar('val/ssim', ssim_meter.avg, global_step)
    
    print(f"\nValidation - Loss: {loss_meter.avg:.4f}, PSNR: {psnr_meter.avg:.2f} dB, SSIM: {ssim_meter.avg:.4f}\n")
    
    return psnr_meter.avg

def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_psnr: float,
    config: dict,
    is_best: bool = False
):
    """Save model checkpoint."""
    save_dir = Path(config['checkpointing']['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_psnr': best_psnr,
        'config': config
    }
    
    torch.save(checkpoint, save_dir / 'last.pth')
    
    if is_best:
        torch.save(checkpoint, save_dir / 'best.pth')
        print(f"Saved best model with PSNR: {best_psnr:.2f} dB")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train.yaml')
    parser.add_argument('--dataset_path', type=str, default='data/raw/div2k')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    config['data']['dataset_path'] = args.dataset_path

    set_seed(config['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    train_loader, val_loader = create_dataloaders(config)
    
    model = create_model(config).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    criterion = create_loss(config)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    scaler = GradScaler(enabled=config['training'].get('use_amp', False))
    
    start_epoch = 0
    best_psnr = 0.0
    global_step = 0
    
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint['best_psnr']
        print(f"Resumed from epoch {start_epoch}, best PSNR: {best_psnr:.2f} dB")
    
    log_dir = Path(config['logging']['log_dir'])
    writer = SummaryWriter(log_dir)
    
    for epoch in range(start_epoch, config['training']['epochs']):
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")
        
        global_step = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, epoch, config, writer, global_step
        )
        
        if (epoch + 1) % (config['logging']['val_freq'] // len(train_loader)) == 0:
            val_psnr = validate(
                model, val_loader, criterion, device,
                epoch, writer, global_step, config
            )
            
            is_best = val_psnr > best_psnr
            if is_best:
                best_psnr = val_psnr
            
            if (epoch + 1) % config['checkpointing']['save_freq'] == 0 or is_best:
                save_checkpoint(model, optimizer, epoch, best_psnr, config, is_best)
        
        if scheduler is not None and epoch >= config['training']['warmup_epochs']:
            scheduler.step()
    
    writer.close()
    print(f"\nTraining completed! Best PSNR: {best_psnr:.2f} dB")

if __name__ == '__main__':
    main()
