import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.residual_cnn import create_model


def _iter_images(root: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
    paths = []
    for ext in exts:
        paths.extend(root.rglob(ext))
    return sorted(paths)


def _load_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    img_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_np).save(path)


@torch.no_grad()
def _predict_one(model: torch.nn.Module, img: torch.Tensor) -> torch.Tensor:
    # img: [1, 3, H, W] in [0,1]
    _, _, h, w = img.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8

    if pad_h > 0 or pad_w > 0:
        img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), mode='reflect')

    pred_residual = model(img)
    pred = torch.clamp(img + pred_residual, 0, 1)

    if pad_h > 0 or pad_w > 0:
        pred = pred[:, :, :h, :w]

    return pred


def main() -> int:
    parser = argparse.ArgumentParser(description='Batch inference on a folder of images')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--max_images', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt['config']

    model = create_model(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    paths = _iter_images(input_dir)
    if args.max_images and args.max_images > 0:
        paths = paths[:args.max_images]

    if not paths:
        raise ValueError(f'No images found under: {input_dir}')

    for p in paths:
        rel = p.relative_to(input_dir)
        x = _load_image(p).to(device)
        y = _predict_one(model, x)
        _save_image(y, output_dir / rel)

    print(f'Processed images: {len(paths)}')
    print(f'Outputs saved to: {output_dir.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
