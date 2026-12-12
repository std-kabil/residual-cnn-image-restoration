import torch
import sys

print("="*50)
print("CUDA Diagnostics")
print("="*50)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    print(f"\nCurrent device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name()}")
    
    print("\n✓ CUDA is properly configured!")
else:
    print("\n✗ CUDA is NOT available")
    print("\nPossible reasons:")
    print("1. PyTorch CPU-only version installed")
    print("   Fix: Install CUDA-enabled PyTorch from https://pytorch.org")
    print("2. CUDA drivers not installed")
    print("3. GPU not detected")
    
    print("\nTo install CUDA-enabled PyTorch, run:")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    print("  (or cu121 for CUDA 12.1)")

print("\n" + "="*50)
