# Residual CNN for Image Detail Restoration

This PyTorch project trains a residual CNN to restore details in synthetically degraded images. It expects clean RGB images and creates low-resolution, blurred inputs during training; no image samples or trained checkpoint are included.

The residual-learning formulation follows the VDSR/EDSR super-resolution family. The training entry point uses the original residual CNN and a dataset loader and degradation module reconstructed for this release.

```mermaid
flowchart LR
    Y[Clean image y] --> D[Synthetic degradation]
    D --> X[Degraded input x]
    X --> F[Residual CNN fθ]
    F --> R[Predicted residual r̂]
    X --> A[Add and clamp]
    R --> A
    A --> O[Restored image ŷ]
```

## Setup

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Provide a folder of clean images from a source whose terms permit your use. The loader scans image files recursively and makes a reproducible image-level train/validation split, so patches from the same source image do not cross the split. Data is not bundled.

## Train and evaluate

```bash
python scripts/sanity_check.py
python src/train.py --dataset_path /path/to/clean-images
python src/eval.py --checkpoint checkpoints/best.pth --dataset_path /path/to/clean-images
```

Training settings are in `configs/train.yaml`: 32 residual blocks, 64 feature channels, 128-pixel patches, 2× synthetic downsampling, and Charbonnier reconstruction loss. Checkpoints and TensorBoard logs are written to the configured `checkpoints/` and `runs/` folders; these are ignored by Git.

To prepare and inspect degraded pairs for your own data:

```bash
python scripts/generate_degraded_images.py \
  --input_dir /path/to/clean-images \
  --output_dir /path/to/degraded-pairs \
  --save_hr
```

## Inference

```bash
python src/predict.py \
  --checkpoint checkpoints/best.pth \
  --input /path/to/input.png \
  --output /path/to/restored.png
```

`app.py` provides an optional Gradio upload interface for a trained checkpoint. Run it with `python app.py --checkpoint checkpoints/best.pth`.

## Results and limitations

No benchmark values are reported in this release. An old training log and bundled sample images were excluded because the run and sample provenance could not be verified from the included files. Evaluate a checkpoint on a held-out image-level split and compare against bicubic interpolation before making quality claims. Synthetic degradation may also differ from real camera, compression, or blur artifacts.

## Code map

- `src/data/`: clean-image dataset, image-level split, and synthetic degradation
- `src/models/residual_cnn.py`: residual CNN
- `src/losses/` and `src/metrics/`: training loss and image-quality metrics
- `src/train.py`, `src/eval.py`, and `src/predict.py`: training, evaluation, and single-image inference
- `scripts/`: sanity checks, pair generation, and batch inference
