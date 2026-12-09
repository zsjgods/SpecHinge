import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralTopologyAdapter(nn.Module):
    def __init__(self, edge_weights='softplus', eps=1e-6):
        super().__init__()
        if edge_weights not in {'softplus', 'unit'}:
            raise ValueError(f'Unknown spectral edge weights: {edge_weights}')
        self.edge_weights = edge_weights
        self.eps = eps

    def forward(self, incidence, signed_weight, real_joints):
        # The last rows and columns correspond to virtual joints and edge centers.
        with torch.autocast(incidence.device.type, enabled=False):
            incidence = incidence[..., :real_joints, :real_joints].float().mean(1)
            incidence = incidence / incidence.sum(-1, keepdim=True).clamp_min(self.eps)
            weights = signed_weight[..., :real_joints].float()
            weights = (F.softplus(weights).mean(1) + self.eps if self.edge_weights == 'softplus'
                       else torch.ones_like(weights[:, 0]))
            edge_degree = incidence.sum(-2).clamp_min(self.eps)
            node_degree = (incidence * weights[:, None]).sum(-1).clamp_min(self.eps)
            normalized = incidence * node_degree.rsqrt().unsqueeze(-1)
            normalized = normalized * (weights / edge_degree).sqrt().unsqueeze(-2)
            similarity = normalized @ normalized.transpose(-1, -2)
            identity = torch.eye(real_joints, device=incidence.device, dtype=similarity.dtype)
            return identity - (similarity + similarity.transpose(-1, -2)) * 0.5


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
