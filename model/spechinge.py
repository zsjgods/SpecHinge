import torch
from torch import nn
from torch.nn import functional as F

from .ctrgcn import Model as CTRGCN
from .spechinge_bone_edge import BoneEdgeResidual
from .spechinge_spectral import DecoupledSpectralEncoder


def clip_mean(features, valid_actors):
    weights = valid_actors.float().unsqueeze(-1)
    pooled = features.float().mean(dim=(-2, -1))
    return (pooled * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def label_aware_infonce(first, second, labels, temperature, mask_same_class=True):
    with torch.autocast(first.device.type, enabled=False):
        scores = first.float() @ second.float().T / temperature
        positive = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        negatives = ~positive
        if mask_same_class:
            negatives = negatives & (labels[:, None] != labels[None, :])
        scores = scores.masked_fill(~(negatives | positive), -torch.inf)
        diagonal = scores.diag()
        losses = (scores.logsumexp(dim=1) + scores.logsumexp(dim=0)) * 0.5 - diagonal
        active = negatives.any(dim=1)
        return (losses * active).sum() / active.sum().clamp_min(1)


class HighFrequencyHead(nn.Module):
    def __init__(self, channels, dimension):
        super().__init__()
        self.attention = nn.Sequential(nn.Conv2d(channels, channels // 4, 1), nn.Tanh(), nn.Conv2d(channels // 4, 1, 1))
        self.project = nn.Sequential(nn.Linear(channels * 2, channels), nn.ReLU(), nn.Linear(channels, dimension))

    def forward(self, features, valid_actors):
        batch, actors, channels, frames, joints = features.shape
        score = self.attention(features.flatten(0, 1)).float().reshape(batch, actors, frames, joints)
        valid = valid_actors[:, :, None, None].expand_as(score)
        score = score.masked_fill(~valid, torch.finfo(score.dtype).min)
        weights = score.flatten(1).softmax(dim=1).reshape_as(score) * valid
        pooled = (features.float() * weights.unsqueeze(2)).sum(dim=(1, 3, 4))
        energy = clip_mean(features.float().square(), valid_actors).clamp_min(1e-8).sqrt()
        return F.normalize(self.project(torch.cat((pooled, energy), dim=-1)).float(), dim=-1)


def normalized_laplacian(affinity):
    with torch.autocast(affinity.device.type, enabled=False):
        symmetric = (affinity + affinity.transpose(-1, -2)) * 0.5
        scale = symmetric.sum(dim=-1).clamp_min(1e-6).rsqrt()
        normalized = scale.unsqueeze(-1) * symmetric * scale.unsqueeze(-2)
        identity = torch.eye(affinity.size(-1), device=affinity.device, dtype=affinity.dtype)
        return identity - normalized


class SpecHinge(CTRGCN):
    """Add spectral filtering, hinge messages, and an optional contrastive loss."""

    def __init__(self, *, stream='joint', in_channels=3, embedding_channels=64, beta=0.7, order=4,
                 bone_hidden=32, local_dimension=128, temperature=0.1, joint_mask=0.05, noise=0.01, **kwargs):
        if stream not in ('joint', 'bone', 'joint_motion', 'bone_motion'):
            raise ValueError(f'Unknown NTU stream: {stream}')
        if kwargs.get('num_point', 25) != 25 or in_channels != 3:
            raise ValueError('SpecHinge expects an NTU skeleton with 25 three-dimensional joints')
        kwargs.setdefault('graph', 'graph.ntu_rgb_d.Graph')
        kwargs.setdefault('graph_args', {'labeling_mode': 'spatial'})
        super().__init__(in_channels=embedding_channels, **kwargs)

        # Per-joint linear input projection and learned positional embeddings follow InfoGCN's design.
        self.joint_projection = nn.Linear(in_channels, embedding_channels)
        self.joint_position = nn.Embedding(self.num_point, embedding_channels)
        channels = self.l6.gcn1.out_c
        self.encoder = DecoupledSpectralEncoder(channels, beta=beta, order=order)
        self.feedback_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.feedback_scale = nn.Parameter(torch.zeros(()))
        self.bone_edge = BoneEdgeResidual(channels, hidden=bone_hidden, bone=stream in ('bone', 'bone_motion'))
        self.local_head = HighFrequencyHead(channels, local_dimension)
        self.temperature = temperature
        self.joint_mask = joint_mask
        self.noise = noise

    def encode_l6(self, x):
        batch, _, frames, joints, actors = x.shape
        projected = self.joint_projection(x.permute(0, 4, 2, 3, 1))
        features = (projected + self.joint_position.weight).tanh().permute(0, 1, 3, 4, 2)
        features = self.data_bn(features.reshape(batch, -1, frames))
        features = features.reshape(batch * actors, joints, -1, frames).permute(0, 2, 3, 1).contiguous()
        for block in (self.l1, self.l2, self.l3, self.l4, self.l5):
            features = block(features)
        return self.l6(features, return_affinity=True)

    def _local_embeddings(self, features, laplacian, valid):
        identity = torch.eye(self.num_point, device=features.device)
        basis = identity[None, :, None, :].expand(features.size(0), -1, -1, -1)
        basis_low, _ = self.encoder.split(basis, laplacian)
        low_filter = basis_low.squeeze(2).transpose(-1, -2)
        noise_scale = features.detach().float().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8).sqrt()
        embeddings = []
        for _ in range(2):
            keep = torch.rand_like(features[:, :1, :1]) >= self.joint_mask
            view = (features + self.noise * noise_scale.to(features.dtype) * torch.randn_like(features)) * keep
            with torch.autocast(features.device.type, enabled=False):
                flat_view = view.float().flatten(1, 2).transpose(-1, -2)
                low = (low_filter @ flat_view).transpose(-1, -2).reshape_as(view)
            embeddings.append(self.local_head((view - low.to(view.dtype)).unflatten(0, valid.shape), valid))
        return embeddings

    def forward(self, x, *, labels=None):
        features, affinity = self.encode_l6(x)
        laplacian = normalized_laplacian(affinity)
        _, _, fused, _ = self.encoder(features, laplacian)
        updated = features + self.feedback_scale * self.feedback_projection(fused) + self.bone_edge(features, x)
        for block in (self.l7, self.l8, self.l9, self.l10):
            updated = block(updated)
        pooled = updated.unflatten(0, (x.size(0), x.size(-1))).mean(dim=(-1, -2)).mean(dim=1)
        pooled = self.drop_out(pooled)
        if self.return_features:
            return pooled
        logits = self.fc(pooled)
        if labels is None:
            return logits
        valid = x.ne(0).any(dim=(1, 2, 3))
        first, second = self._local_embeddings(features, laplacian, valid)
        return logits, label_aware_infonce(first, second, labels, self.temperature)
