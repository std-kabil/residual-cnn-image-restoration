# Image Clearing Web App Guide

A simple web interface to upload and enhance images using your trained model.

## Quick Start

### 1. Install Gradio (if not already installed)
```bash
pip install gradio>=4.0.0
```

### 2. Launch the app

**Option A: Using the launch script (Windows)**
```bash
scripts\launch_app.bat
```

**Option B: Using the launch script (Linux/Mac)**
```bash
bash scripts/launch_app.sh
```

**Option C: Direct command**
```bash
python app.py --checkpoint checkpoints/best.pth
```

### 3. Open in browser
The app will automatically open at: `http://localhost:7860`

## Usage

1. **Upload an image**: Click or drag-and-drop a blurry/low-detail image
2. **Wait for processing**: The model will enhance the image (usually takes 1-5 seconds)
3. **Download result**: Right-click the output image to save

## Advanced Options

### Use a different checkpoint
```bash
python app.py --checkpoint checkpoints/epoch_100.pth
```

### Change port
```bash
python app.py --port 8080
```

### Create public shareable link (accessible from internet)
```bash
python app.py --share
```
This creates a temporary public URL (valid for 72 hours) that you can share with others.

### Run on CPU (if no GPU available)
```bash
python app.py --device cpu
```

### All options together
```bash
python app.py --checkpoint checkpoints/best.pth --port 7860 --share --device cuda
```

## How It Works

The web app:
1. Loads your trained residual CNN model
2. Preprocesses uploaded images (converts to tensor, pads to multiple of 8)
3. Runs inference: predicts residual and adds to input
4. Post-processes output (converts back to image, removes padding)
5. Returns the enhanced image

## Supported Image Formats
- PNG
- JPEG/JPG
- WebP
- BMP
- Any format supported by PIL/Pillow

## Notes

- **First load is slow**: Model loading takes a few seconds
- **GPU recommended**: Much faster inference (1-2s vs 5-10s on CPU)
- **Any resolution works**: Images are automatically padded internally
- **Best results**: Works best on images similar to training data (upscaled-but-blurry images)

## Troubleshooting

### "Checkpoint not found"
Make sure you've trained a model first:
```bash
python src/train.py --dataset_path <YOUR_DATASET_PATH>
```

### "CUDA out of memory"
Try running on CPU:
```bash
python app.py --device cpu
```

### Port already in use
Change the port:
```bash
python app.py --port 8080
```

## Customization

Edit `app.py` to:
- Change the UI theme
- Add example images
- Modify preprocessing/postprocessing
- Add side-by-side comparison view
- Add batch processing

## Deployment

To deploy publicly:

**Option 1: Gradio Share (easiest)**
```bash
python app.py --share
```

**Option 2: Hugging Face Spaces**
- Create a Space on huggingface.co
- Upload `app.py`, `src/`, `checkpoints/best.pth`, `requirements.txt`
- Set to run `app.py`

**Option 3: Docker + Cloud (AWS/GCP/Azure)**
- Create a Dockerfile
- Deploy to cloud service
- Expose port 7860

## Example API Usage (programmatic)

If you want to use the model programmatically instead of the web UI:

```python
from app import ImageClearingApp
from PIL import Image

app = ImageClearingApp('checkpoints/best.pth')

input_img = Image.open('blurry.png')
output_img = app.clear_image(input_img)
output_img.save('enhanced.png')
```
