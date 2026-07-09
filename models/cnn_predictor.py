import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNPredictor(nn.Module):
    """
    The Core Differential Kinematics Oracle.
    A Depthwise-Separable 3D Convolutional Network that acts as a local numerical
    differentiator on the V-JEPA latent manifold.
    """
    def __init__(self, causal: bool = True):
        super().__init__()
        
        # Asymmetric Padding for time (Past-biased causal or Future-biased anti-causal)
        # padding format: (left, right, top, bottom, front, back)
        # spatial is unpadded here, temporal is padded by 2 on one side
        if causal:
            self.temporal_pad = nn.ConstantPad3d((0, 0, 0, 0, 2, 0), 0.0)
        else:
            self.temporal_pad = nn.ConstantPad3d((0, 0, 0, 0, 0, 2), 0.0)

        # Depthwise Conv3D (Spatial-Temporal Physics)
        # extracts raw motion dynamics without mixing channels
        self.depthwise = nn.Conv3d(
            in_channels=768,
            out_channels=768,
            kernel_size=(3, 5, 5),
            stride=1,
            padding=(0, 2, 2), # No temporal padding here (handled by temporal_pad)
            groups=768,
            bias=True
        )
        self.activation = nn.SiLU()

        # Feed-Forward Network (Non-Linear Semantic Mixing)
        # Expands capacity to ~4.7M parameters with an inverted bottleneck
        self.pointwise = nn.Sequential(
            nn.Conv3d(in_channels=768, out_channels=3072, kernel_size=(1, 1, 1), bias=True),
            nn.SiLU(),
            nn.Conv3d(in_channels=3072, out_channels=768, kernel_size=(1, 1, 1), bias=True)
        )

        # The Retraction Map (Semantic Volumetric Gate)
        # Gate sees [Z_in, Delta_Z_raw] (1536 channels) and outputs 768 channels
        self.contract = nn.Conv3d(1536, 128, kernel_size=(1, 1, 1))
        self.act = nn.SiLU()
        self.expand = nn.Conv3d(128, 768, kernel_size=(1, 1, 1))
        self.sigmoid = nn.Sigmoid()
        
        # Deterministic Identity-Biased Initialization
        # Forces sigmoid to ~0.047 (routing 95.3% Z_in and 4.7% Delta_Z_mixed initially)
        nn.init.constant_(self.expand.weight, 0.0)
        nn.init.constant_(self.expand.bias, -3.0)

    def forward(self, z_in: torch.Tensor) -> torch.Tensor:
        """
        z_in shape: [B, 768, T, 24, 24]
        Returns: [B, 768, T, 24, 24]
        """
        # 1. Asymmetric Temporal Padding
        x_padded = self.temporal_pad(z_in)
        
        # 2. Depthwise (Raw Physics)
        delta_z_raw = self.depthwise(x_padded)
        delta_z_raw = self.activation(delta_z_raw)
        
        # 3. Pointwise (Semantic Rotation)
        delta_z_mixed = self.pointwise(delta_z_raw)
        
        # 4. Retraction Gate
        # Concatenate Z_in and Delta_Z_raw along the channel dimension
        gate_input = torch.cat([z_in, delta_z_raw], dim=1) # [B, 1536, T, 24, 24]
        u = self.contract(gate_input)
        u = self.act(u)
        u = self.expand(u)
        u = self.sigmoid(u)                                # [B, 768, T, 24, 24]
        
        # 5. Blend
        z_target = (1 - u) * z_in + u * delta_z_mixed
        
        return z_target


def create_p_theta() -> CNNPredictor:
    """Creates the Forward/Causal Predictor."""
    return CNNPredictor(causal=True)


def create_q_theta() -> CNNPredictor:
    """Creates the Backward/Anti-Causal Predictor."""
    return CNNPredictor(causal=False)
