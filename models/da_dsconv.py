"""
Direction-Aware Dynamic Snake Convolution (DA-DSConv)
This module implements a novel direction-aware mechanism for Dynamic Snake Convolution
to better capture thin and elongated objects like cracks and vessels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DirectionPredictor(nn.Module):
    """
    Predicts the dominant direction of thin objects in the feature map.
    Output: angle in radians [-pi/2, pi/2]
    """
    def __init__(self, in_channels, reduction=4):
        super(DirectionPredictor, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, 2),  # cos(theta), sin(theta)
            nn.Tanh()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        direction = self.fc(y)  # [B, 2] -> [cos(theta), sin(theta)]
        # Normalize to unit vector
        direction = F.normalize(direction, p=2, dim=1)
        return direction


class DynamicSnakeConv(nn.Module):
    """
    Dynamic Snake Convolution with direction awareness.
    Based on: "Dynamic Snake Convolution based on Topological Geometric Constraints 
    for Tubular Structure Segmentation" (ICCV 2023)
    """
    def __init__(self, in_channels, out_channels, kernel_size=9, extend_scope=1.0):
        super(DynamicSnakeConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.extend_scope = extend_scope
        
        # Standard convolution for feature transformation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Offset prediction for snake deformation
        self.offset_conv = nn.Conv2d(
            in_channels, 
            2 * kernel_size,  # x and y offsets for each sampling point
            kernel_size=3, 
            padding=1
        )
        
        # Initialize offset to zero
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)
        
    def forward(self, x, direction=None):
        """
        Args:
            x: input feature [B, C, H, W]
            direction: predicted direction [B, 2] (cos, sin)
        """
        B, C, H, W = x.shape
        
        # Predict offsets
        offset = self.offset_conv(x)  # [B, 2*K, H, W]
        offset = torch.tanh(offset) * self.extend_scope
        
        # If direction is provided, modulate offsets
        if direction is not None:
            # Reshape direction for broadcasting
            cos_theta = direction[:, 0].view(B, 1, 1, 1)
            sin_theta = direction[:, 1].view(B, 1, 1, 1)
            
            # Split offsets into x and y
            offset_x = offset[:, :self.kernel_size, :, :]
            offset_y = offset[:, self.kernel_size:, :, :]
            
            # Rotate offsets according to predicted direction
            offset_x_rot = offset_x * cos_theta - offset_y * sin_theta
            offset_y_rot = offset_x * sin_theta + offset_y * cos_theta
            
            offset = torch.cat([offset_x_rot, offset_y_rot], dim=1)
        
        # Apply deformable sampling
        output = self._deform_sampling(x, offset)
        
        # Apply convolution
        output = self.conv(output)
        
        return output
    
    def _deform_sampling(self, x, offset):
        """
        Perform deformable sampling along the snake path.
        """
        B, C, H, W = x.shape
        K = self.kernel_size
        
        # Generate base sampling grid
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=x.device, dtype=x.dtype),
            torch.arange(W, device=x.device, dtype=x.dtype),
            indexing='ij'
        )
        
        # Initialize output
        output = x.clone()
        
        # Apply snake sampling (simplified version)
        # In practice, this would use grid_sample for differentiable sampling
        offset_x = offset[:, :K, :, :]
        offset_y = offset[:, K:, :, :]
        
        # Average along the snake path
        sampled_features = []
        for k in range(K):
            # Compute sampling locations
            sample_x = x_grid.unsqueeze(0).unsqueeze(0) + offset_x[:, k:k+1, :, :]
            sample_y = y_grid.unsqueeze(0).unsqueeze(0) + offset_y[:, k:k+1, :, :]
            
            # Normalize to [-1, 1] for grid_sample
            sample_x = 2.0 * sample_x / (W - 1) - 1.0
            sample_y = 2.0 * sample_y / (H - 1) - 1.0
            
            # Stack to grid [B, H, W, 2]
            grid = torch.stack([sample_x, sample_y], dim=-1).squeeze(1)
            
            # Sample features
            sampled = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=True)
            sampled_features.append(sampled)
        
        # Aggregate sampled features
        output = torch.stack(sampled_features, dim=0).mean(dim=0)
        
        return output


class DirectionAwareDSConv(nn.Module):
    """
    Complete Direction-Aware Dynamic Snake Convolution module.
    Combines direction prediction with dynamic snake convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size=9):
        super(DirectionAwareDSConv, self).__init__()
        
        self.direction_predictor = DirectionPredictor(in_channels)
        self.dsconv = DynamicSnakeConv(in_channels, out_channels, kernel_size)
        
    def forward(self, x):
        # Predict direction
        direction = self.direction_predictor(x)
        
        # Apply direction-aware snake convolution
        output = self.dsconv(x, direction)
        
        return output, direction


class C2f_DADC(nn.Module):
    """
    C2f module with Direction-Aware Dynamic Snake Convolution.
    Replaces standard convolutions in YOLOv11's C2f module.
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1)
        
        # Replace standard conv with DA-DSConv
        self.m = nn.ModuleList(
            DirectionAwareDSConv(self.c, self.c) for _ in range(n)
        )
        
        # Add 'f' attribute for compatibility with ultralytics
        self.f = -1  # from which layer
        
        self.directions = []  # Store predicted directions for loss computation
        
    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        self.directions = []
        
        for m in self.m:
            output, direction = m(y[-1])
            y.append(output)
            self.directions.append(direction)
        
        return self.cv2(torch.cat(y, 1))


def direction_consistency_loss(predicted_directions, target_directions, weight=0.1):
    """
    Compute direction consistency loss.
    Ensures predicted directions align with ground truth object orientations.
    
    Args:
        predicted_directions: List of predicted direction vectors [B, 2]
        target_directions: Ground truth direction vectors [B, 2]
        weight: Loss weight
    """
    if len(predicted_directions) == 0:
        return torch.tensor(0.0, device=predicted_directions[0].device if predicted_directions else 'cpu')
    
    loss = 0.0
    for pred_dir in predicted_directions:
        # Cosine similarity loss (maximize alignment)
        cos_sim = F.cosine_similarity(pred_dir, target_directions, dim=1)
        loss += (1 - cos_sim).mean()
    
    return weight * loss / len(predicted_directions)


class C2f_DSConv(nn.Module):
    """
    C2f module with plain Dynamic Snake Convolution (no Direction Predictor).
    Used as ablation variant: DSConv only, direction=None always.
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1)

        # DSConv without direction predictor
        self.m = nn.ModuleList(
            DynamicSnakeConv(self.c, self.c) for _ in range(n)
        )

        self.f = -1

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        for m in self.m:
            y.append(m(y[-1], direction=None))
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
    # Test the module
    print("Testing Direction-Aware Dynamic Snake Convolution...")
    
    # Create dummy input
    x = torch.randn(2, 64, 32, 32)
    
    # Test DA-DSConv
    model = DirectionAwareDSConv(64, 64)
    output, direction = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Direction shape: {direction.shape}")
    print(f"Direction values: {direction}")
    
    # Test C2f_DADC
    c2f = C2f_DADC(64, 128, n=2)
    output = c2f(x)
    print(f"C2f_DADC output shape: {output.shape}")
    print(f"Number of predicted directions: {len(c2f.directions)}")
    
    print("\nAll tests passed!")
