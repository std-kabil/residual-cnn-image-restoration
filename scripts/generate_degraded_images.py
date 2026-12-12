import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data.degradation import SyntheticDegradation


def _load_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).permute(2, 0, 1)


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    img_np = tensor.permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_np).save(path)


def _iter_images(root: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
    paths = []
    for ext in exts:
        paths.extend(root.rglob(ext))
    return sorted(paths)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train.yaml')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--save_hr', action='store_true')
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))

    degradation = SyntheticDegradation(
        scale_factor=int(config['data']['scale_factor']),
        blur_kernel_size=int(config['degradation']['blur_kernel_size']),
        blur_sigma=float(config['degradation']['blur_sigma']),
        add_noise=bool(config['degradation']['add_noise']),
        noise_sigma=float(config['degradation']['noise_sigma']),
    )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    hr_dir = output_dir / 'hr' if args.save_hr else None
    lr_dir = output_dir / 'degraded'

    images = _iter_images(input_dir)
    if args.max_images and args.max_images > 0:
        images = images[:args.max_images]

    if not images:
        raise ValueError(f'No images found under: {input_dir}')

    for p in images:
        rel = p.relative_to(input_dir)
        hr = _load_image(p)
        degraded, _ = degradation(hr)

        _save_image(degraded, lr_dir / rel)
        if hr_dir is not None:
            _save_image(hr, hr_dir / rel)

    print(f'Input images: {len(images)}')
    print(f'Degraded output: {lr_dir.resolve()}')
    if hr_dir is not None:
        print(f'HR copies: {hr_dir.resolve()}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
