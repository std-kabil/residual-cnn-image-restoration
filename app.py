import gradio as gr
import torch
import numpy as np
from PIL import Image
import base64
import io
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from models.residual_cnn import create_model

class ImageClearingApp:
    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Loading model on {self.device}...")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint['config']
        
        self.model = create_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded successfully!")
        print(f"Best training PSNR: {checkpoint['best_psnr']:.2f} dB")
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Convert PIL image to tensor."""
        img_np = np.array(image).astype(np.float32) / 255.0
        
        if len(img_np.shape) == 2:
            img_np = np.stack([img_np] * 3, axis=-1)
        
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        return img_tensor.to(self.device)
    
    def postprocess(self, tensor: torch.Tensor) -> Image.Image:
        """Convert tensor back to PIL image."""
        img_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)

    def postprocess_residual(self, residual: torch.Tensor) -> Image.Image:
        residual_vis = torch.clamp(residual + 0.5, 0, 1)
        return self.postprocess(residual_vis)
    
    @torch.no_grad()
    def clear_image(self, input_image: Image.Image) -> Image.Image:
        """Apply image clearing/detail restoration."""
        if input_image is None:
            return None
        
        input_image = input_image.convert('RGB')
        
        original_size = input_image.size
        
        input_tensor = self.preprocess(input_image)
        
        _, _, H, W = input_tensor.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        
        if pad_h > 0 or pad_w > 0:
            input_tensor = torch.nn.functional.pad(
                input_tensor, (0, pad_w, 0, pad_h), mode='reflect'
            )
        
        pred_residual = self.model(input_tensor)
        
        output_tensor = torch.clamp(input_tensor + pred_residual, 0, 1)
        
        if pad_h > 0 or pad_w > 0:
            output_tensor = output_tensor[:, :, :H, :W]
        
        output_image = self.postprocess(output_tensor)
        
        return output_image

    @torch.no_grad()
    def clear_image_with_residual(self, input_image: Image.Image):
        if input_image is None:
            return None, None

        input_image = input_image.convert('RGB')
        input_tensor = self.preprocess(input_image)

        _, _, H, W = input_tensor.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8

        if pad_h > 0 or pad_w > 0:
            input_tensor = torch.nn.functional.pad(
                input_tensor, (0, pad_w, 0, pad_h), mode='reflect'
            )

        pred_residual = self.model(input_tensor)
        output_tensor = torch.clamp(input_tensor + pred_residual, 0, 1)

        if pad_h > 0 or pad_w > 0:
            output_tensor = output_tensor[:, :, :H, :W]
            pred_residual = pred_residual[:, :, :H, :W]

        output_image = self.postprocess(output_tensor)
        residual_image = self.postprocess_residual(pred_residual)
        return output_image, residual_image

def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/png;base64,{b64}"

def _before_after_html(before_img: Image.Image, after_img: Image.Image) -> str:
    before_url = _pil_to_data_url(before_img)
    after_url = _pil_to_data_url(after_img)
    uid = uuid.uuid4().hex

    return f"""
<div style="max-width: 720px; width: 100%;">
  <div id="wrap-{uid}" style="position: relative; width: 100%; overflow: hidden; border-radius: 12px;">
    <img src="{after_url}" style="width: 100%; display: block;"/>
    <div id="before-{uid}" style="position: absolute; left: 0; top: 0; height: 100%; width: 50%; overflow: hidden;">
      <img src="{before_url}" style="width: 100%; display: block;"/>
    </div>
    <div id="bar-{uid}" style="position: absolute; top: 0; left: calc(50% - 1px); width: 2px; height: 100%; background: rgba(255,255,255,0.9);"></div>
  </div>
  <input id="range-{uid}" type="range" min="0" max="100" value="50" style="width: 100%; margin-top: 10px;" />
</div>

<script>
  (function() {{
    const range = document.getElementById('range-{uid}');
    const before = document.getElementById('before-{uid}');
    const bar = document.getElementById('bar-{uid}');
    const update = () => {{
      const v = range.value;
      before.style.width = v + '%';
      bar.style.left = 'calc(' + v + '% - 1px)';
    }};
    range.addEventListener('input', update);
    update();
  }})();
</script>
"""

def create_interface(checkpoint_path: str, device: str = 'cuda'):
    app = ImageClearingApp(checkpoint_path, device=device)

    use_image_slider = hasattr(gr, 'ImageSlider')

    if use_image_slider:
        def infer(input_image: Image.Image):
            if input_image is None:
                return None, None
            before = input_image.convert('RGB')
            after, residual = app.clear_image_with_residual(before)
            return (before, after), residual

        before_after = gr.ImageSlider(type='pil', label='Before / After (drag)')
    else:
        def infer(input_image: Image.Image):
            if input_image is None:
                return None, None
            before = input_image.convert('RGB')
            after, residual = app.clear_image_with_residual(before)
            return _before_after_html(before, after), residual

        before_after = gr.HTML(label='Before / After (drag)')

    residual_out = gr.Image(type='pil', label='Predicted Residual (visualization)')
    with gr.Blocks(theme=gr.themes.Soft(), title='Image Detail Restoration') as demo:
        gr.Markdown('# Image Detail Restoration')
        gr.Markdown(
            'Upload a blurry or low-detail image to restore missing details (edges, textures).\n\n'
            '**Outputs:**\n\n'
            '- Before/after slider (input vs restored)\n'
            '- Predicted residual visualization'
        )

        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type='pil', label='Upload Blurry/Low-Detail Image')
                btn = gr.Button('Restore', variant='primary')

            with gr.Column(scale=1):
                before_after.render()
                residual_out.render()

        btn.click(fn=infer, inputs=inp, outputs=[before_after, residual_out])

    return demo

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Image Clearing Web App')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='checkpoints/best.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port to run the web server on'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create a public shareable link'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run inference on'
    )
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train a model first or specify correct checkpoint path with --checkpoint")
        return
    
    demo = create_interface(str(checkpoint_path), device=args.device)
    
    print("\n" + "="*60)
    print("Starting Image Clearing Web App...")
    print("="*60)
    
    demo.launch(
        server_port=args.port,
        share=args.share,
        server_name="0.0.0.0" if args.share else "127.0.0.1",
    )

if __name__ == '__main__':
    main()
