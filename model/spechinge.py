import torch
from torch import nn
from torch.nn import functional as F

from .h2_bone_edge import BoneEdgeResidual
from .h2_spectral import DecoupledSpectralEncoder, SpectralTopologyAdapter
from .spechinge_backbone import Model as Backbone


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


class SpecHinge(Backbone):
    def __init__(self, h2, **backbone):
        super().__init__(hyper_joints=0, graph_args={'labeling_mode': 'virtual_ensemble'}, **backbone)
        if self.num_point != 25:
            raise ValueError('SpecHinge uses the 25 physical joints of the NTU skeleton')
        channels = self.fc.in_features
        spectral = dict(h2['spectral'])
        self.topology = SpectralTopologyAdapter(spectral.pop('edge_weights'))
        self.encoder = DecoupledSpectralEncoder(channels, **spectral)
        self.feedback_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.feedback_scale = nn.Parameter(torch.zeros(()))
        local = h2['local']
        self.local_head = HighFrequencyHead(channels, local['dimension'])
        self.local_temperature = local['temperature']
        self.mask_same_class = local['mask_same_class']
        self.noise = local['noise']
        self.joint_mask = local['joint_mask']
        self.bone_edge = BoneEdgeResidual(channels, **h2['bone_edge'])

    def _feature_view(self, features, noise_scale, low_filter):
        keep = torch.rand_like(features[:, :1, :1]) >= self.joint_mask
        view = (features + self.noise * noise_scale * torch.randn_like(features)) * keep
        if low_filter is None:
            return view
        with torch.autocast(features.device.type, enabled=False):
            flattened = view.float().flatten(1, 2).transpose(-1, -2)
            low = (low_filter @ flattened).transpose(-1, -2).reshape_as(view)
        return view - low.to(view.dtype)

    def _local_embeddings(self, features, laplacian, valid):
        # The shared Chebyshev operator acts linearly along the joint axis.
        identity = torch.eye(self.num_point, device=features.device)
        basis = identity[None, :, None, :].expand(features.size(0), -1, -1, -1)
        basis_low, _ = self.encoder.split(basis, laplacian)
        low_filter = basis_low.squeeze(2).transpose(-1, -2)
        noise_scale = features.detach().float().square().mean(dim=(-2, -1), keepdim=True).sqrt().to(features.dtype)
        first = self._feature_view(features, noise_scale, low_filter)
        second = self._feature_view(features, noise_scale, low_filter)
        return (self.local_head(first.unflatten(0, valid.shape), valid),
                self.local_head(second.unflatten(0, valid.shape), valid))

    def forward(self, x, *, labels=None, use_local=False):
        features, joints, topology = self.encode_l6(x, return_topology=True)
        laplacian = self.topology(*topology, self.num_point)
        low, high = self.encoder.split(features, laplacian)
        fused, gate = self.encoder.fuse(low, high)
        updated = features + self.feedback_scale * self.feedback_projection(fused)
        updated = updated + self.bone_edge(features, x)
        logits, tail = self.classify_l6(updated, x.size(0), x.size(-1))
        if labels is None and not use_local:
            return logits, joints + tail

        aux = {'gate_mean': gate.detach().float().mean()}
        if use_local:
            valid = x.ne(0).any(dim=(1, 2, 3))
            embeddings = self._local_embeddings(features, laplacian, valid)
            loss = label_aware_infonce(*embeddings, labels, self.local_temperature, self.mask_same_class)
            aux.update(l_local=loss, z_loc=embeddings)
        return logits, joints + tail, aux
