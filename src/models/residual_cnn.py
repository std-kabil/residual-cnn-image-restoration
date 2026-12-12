import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, num_channels: int, res_scale: float = 0.1):
        super().__init__()
        self.res_scale = res_scale
        
        self.conv1 = nn.Conv2d(num_channels, num_channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(num_channels, num_channels, 3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = out * self.res_scale
        out = out + residual
        return out

class ResidualCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_channels: int = 64,
        num_blocks: int = 16,
        res_scale: float = 0.1
    ):
        super().__init__()
        
        self.head = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        
        self.body = nn.Sequential(
            *[ResidualBlock(num_channels, res_scale) for _ in range(num_blocks)]
        )
        
        self.body_tail = nn.Conv2d(num_channels, num_channels, 3, padding=1)
        
        self.tail = nn.Conv2d(num_channels, out_channels, 3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input degraded image [B, C, H, W]
        
        Returns:
            residual: Predicted residual [B, C, H, W]
        """
        head_out = self.head(x)
        
        body_out = self.body(head_out)
        body_out = self.body_tail(body_out)
        
        body_out = body_out + head_out
        
        residual = self.tail(body_out)
        
        return residual

def create_model(config: dict) -> nn.Module:
    """Create model from config."""
    model = ResidualCNN(
        in_channels=3,
        out_channels=3,
        num_channels=config['model']['num_channels'],
        num_blocks=config['model']['num_blocks'],
        res_scale=config['model']['res_scale']
    )
    return model
