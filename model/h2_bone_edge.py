from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from feeders.bone_pairs import ntu_pairs


_JOINTS = 25
_ROOT = 20  # Zero-based NTU J21.


def _ntu_edges():
    bones = [(parent - 1, child - 1) for child, parent in ntu_pairs if child != parent]
    neighbors = [[] for _ in range(_JOINTS)]
    for parent, child in bones:
        neighbors[parent].append(child)
        neighbors[child].append(parent)
    paths = [(left, center, right) for center, adjacent in enumerate(neighbors)
             for left, right in combinations(sorted(adjacent), 2)]
    if len(bones) != 24 or len(paths) != 29 or ntu_pairs.count((_ROOT + 1, _ROOT + 1)) != 1:
        raise ValueError('Expected 24 NTU bones, 29 hinge paths and the J21 root')
    directed_bones = bones + [(child, parent) for parent, child in bones]
    directed_paths = paths + [(right, center, left) for left, center, right in paths]
    directed_edges = directed_bones + [(start, end) for start, _, end in directed_paths]
    edge_ids = {pair: i for i, pair in enumerate(directed_bones)}
    chord_bones = [(edge_ids[start, center], edge_ids[end, center]) for start, center, end in directed_paths]
    return bones, directed_edges, chord_bones


def _endpoint_mean(endpoints):
    incidence = F.one_hot(endpoints, num_classes=_JOINTS).T.float()
    return incidence / incidence.sum(dim=-1, keepdim=True).clamp_min(1)


class BoneEdgeResidual(nn.Module):
    """Lift NTU joints to directed bones and hinge chords, then return messages to the joints."""

    def __init__(self, channels: int, hidden: int = 32, bone: bool = False, motion: bool = False):
        super().__init__()
        bones, directed_edges, chord_bones = _ntu_edges()
        parents, children = torch.tensor(bones, dtype=torch.long).T
        sources, targets = torch.tensor(directed_edges, dtype=torch.long).T
        chord_left, chord_right = torch.tensor(chord_bones, dtype=torch.long).T
        self.bone = bone
        self.motion = motion
        self.bone_states = 2 * len(bones)
        self.register_buffer('bone_parents', parents, persistent=False)
        self.register_buffer('bone_children', children, persistent=False)
        self.register_buffer('edge_sources', sources, persistent=False)
        self.register_buffer('edge_targets', targets, persistent=False)
        self.register_buffer('chord_left', chord_left, persistent=False)
        self.register_buffer('chord_right', chord_right, persistent=False)
        self.register_buffer('source_mean', _endpoint_mean(sources), persistent=False)
        self.register_buffer('target_mean', _endpoint_mean(targets), persistent=False)
        self.register_buffer('root_slot', torch.arange(_JOINTS).eq(_ROOT).view(1, 1, _JOINTS, 1), persistent=False)

        self.reduce = nn.Linear(channels, hidden)
        self.source_lift = nn.Linear(hidden, hidden, bias=False)
        self.target_lift = nn.Linear(hidden, hidden, bias=False)
        self.geometry_lift = nn.Linear(3, hidden, bias=False)
        self.edge_norm = nn.LayerNorm(hidden)
        self.source_message = nn.Linear(hidden, hidden, bias=False)
        self.target_message = nn.Linear(hidden, hidden, bias=False)
        self.chord_message = nn.Linear(2 * hidden, hidden, bias=False)
        self.update_norm = nn.LayerNorm(hidden)
        self.project = nn.Linear(hidden, channels, bias=False)
        nn.init.zeros_(self.project.weight)

    def _edge_geometry(self, x, frames):
        batch, channels, _, joints, actors = x.shape
        coords = x.permute(0, 4, 1, 2, 3).reshape(batch * actors, channels, x.size(2), joints)
        coords = F.adaptive_avg_pool2d(coords, (frames, joints)).permute(0, 2, 3, 1)
        if self.bone:
            # The feeder stores each child-minus-parent vector at that child's slot.
            forward_bones = coords.index_select(2, self.bone_children)
        else:
            # Joint positions are root-relative except at J21. Joint velocities use a common reference.
            if not self.motion:
                coords = coords.masked_fill(self.root_slot, 0)
            forward_bones = coords.index_select(2, self.bone_children) - coords.index_select(2, self.bone_parents)
        directed_bones = torch.cat((forward_bones, -forward_bones), dim=2)
        # Subtract vectors arriving at the same hinge to get the oriented chord vector.
        chords = directed_bones.index_select(2, self.chord_left) - directed_bones.index_select(2, self.chord_right)
        return torch.cat((directed_bones, chords), dim=2)

    def forward(self, features, x):
        if x.ndim != 5 or x.size(1) != 3 or x.size(3) != _JOINTS:
            raise ValueError('Expected NTU input shaped [batch, 3, time, 25, actors]')
        if features.ndim != 4 or features.size(-1) != _JOINTS or features.size(0) != x.size(0) * x.size(-1):
            raise ValueError('Expected features shaped [batch * actors, channels, time, 25]')

        joints = self.reduce(features.permute(0, 2, 3, 1))
        geometry = self._edge_geometry(x, features.size(2))
        edges = self.source_lift(joints).index_select(2, self.edge_sources)
        edges = edges + self.target_lift(joints).index_select(2, self.edge_targets) + self.geometry_lift(geometry)
        edges = self.edge_norm(F.gelu(edges))

        context = self.source_mean.to(edges.dtype) @ edges
        updates = self.source_message(context).index_select(2, self.edge_sources)
        updates = updates + self.target_message(context).index_select(2, self.edge_targets)
        hinge_pairs = torch.cat((edges.index_select(2, self.chord_left), edges.index_select(2, self.chord_right)), dim=-1)
        chord_updates = updates[:, :, self.bone_states:] + self.chord_message(hinge_pairs)
        updates = torch.cat((updates[:, :, :self.bone_states], chord_updates), dim=2)
        edges = self.update_norm(edges + F.gelu(updates))
        incident = self.target_mean.to(edges.dtype) @ edges

        valid = x.ne(0).any(dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
        return self.project(incident).masked_fill(~valid, 0).permute(0, 3, 1, 2)
