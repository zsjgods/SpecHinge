import math

import torch
from torch import nn
from torch.nn import functional as F


class DecoupledSpectralEncoder(nn.Module):
    def __init__(self, channels, beta=0.7, order=4, quadrature_points=128, adaptive_gate=True):
        super().__init__()
        if not 0 <= order < quadrature_points or beta <= 0:
            raise ValueError('Expected beta > 0 and 0 <= order < quadrature_points')
        self.order = order
        self.adaptive_gate = adaptive_gate
        angles = math.pi * (torch.arange(quadrature_points, dtype=torch.float64) + 0.5) / quadrature_points
        response = (-beta * (angles.cos() + 1)).exp()
        basis = (torch.arange(order + 1)[:, None] * angles).cos()
        coefficients = 2 * (basis * response).mean(-1)
        coefficients[0] *= 0.5
        self.register_buffer('coefficients', coefficients.float())
        if adaptive_gate:
            # Split the concatenated projection into two convolutions to avoid a large temporary.
            hidden = max(channels // 4, 1)
            self.encode_low = nn.Conv2d(channels, hidden, 1, bias=False)
            self.encode_high = nn.Conv2d(channels, hidden, 1)
            self.gate_out = nn.Conv2d(hidden, 1, 1)

    def split(self, features, laplacian):
        actors, channels, frames, joints = features.shape
        with torch.autocast(features.device.type, enabled=False):
            identity = torch.eye(joints, device=features.device, dtype=laplacian.dtype)
            operator = laplacian - identity
            initial = features.float().permute(0, 3, 1, 2).reshape(actors, joints, channels * frames)
            low = self.coefficients[0] * initial
            previous, current = initial, operator @ initial
            if self.order:
                low = low + self.coefficients[1] * current
            for degree in range(2, self.order + 1):
                previous, current = current, 2 * (operator @ current) - previous
                low = low + self.coefficients[degree] * current
            low = low.reshape(actors, joints, channels, frames).permute(0, 2, 3, 1).to(features.dtype)
        return low, features - low

    def fuse(self, low, high):
        if self.adaptive_gate:
            gate = self.gate_out(F.relu(self.encode_low(low) + self.encode_high(high))).sigmoid()
        else:
            gate = torch.full_like(low[:, :1], 0.5)
        return torch.lerp(low, high, gate.to(low.dtype)), gate

    def forward(self, features, laplacian):
        low, high = self.split(features, laplacian)
        fused, gate = self.fuse(low, high)
        return low, high, fused, gate
