import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.degradation import SyntheticDegradation
from models.residual_cnn import ResidualCNN


def main() -> None:
    image = torch.rand(3, 64, 64)
    degraded, residual = SyntheticDegradation(scale_factor=2)(image)
    assert degraded.shape == image.shape
    assert residual.shape == image.shape
    assert torch.allclose(degraded + residual, image, atol=1e-6)

    model = ResidualCNN(num_blocks=2, num_channels=8)
    with torch.no_grad():
        prediction = model(degraded.unsqueeze(0))
    assert prediction.shape == degraded.unsqueeze(0).shape
    print("Smoke check passed: degradation and residual CNN forward pass.")


if __name__ == "__main__":
    main()
