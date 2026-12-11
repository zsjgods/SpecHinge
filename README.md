# SpecHinge model definition

This archive contains the model definition for NTU RGB+D. It requires PyTorch and NumPy. Start Python from the extracted directory.

```python
import torch

from model.spechinge import SpecHinge

model = SpecHinge(num_class=120, stream="joint").eval()
clips = torch.randn(2, 3, 64, 25, 2)
with torch.inference_mode():
    logits = model(clips)
assert logits.shape == (2, 120)
```

Use `num_class=60` for NTU RGB+D 60. Match `stream` to the input representation (`joint`, `bone`, `joint_motion` or `bone_motion`). Joint coordinates use a common origin, and bone vectors are child minus parent. Passing `labels` returns the logits and the unweighted contrastive loss. The caller combines that loss with the classification loss.

The two residual branches are attached after CTR-GCN block 6. The spectral branch builds a symmetric nonnegative adjacency from the mean magnitude of the channel-wise relations and uses the corresponding normalized graph Laplacian. The edge branch follows the CTR-GCN input convention and constructs 27 hinge chords from its 24 physical bones. This implementation requires its own training and evaluation. The archive provides a model definition only. It contains no training pipeline, datasets, or checkpoints.

## Attribution

`model/ctrgcn.py` is adapted from Chen et al., *Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition*, ICCV 2021. The local modification exposes the affinity from a spatial block while preserving its default forward operation. The NTU adjacency utilities and bone pairs come from the same project. These files retain the [CTR-GCN CC BY-NC 4.0 license](https://github.com/Uason-Chen/CTR-GCN/blob/main/LICENSE), included in this archive.

The per-joint input projection and positional embedding follow the design of Chi et al., *InfoGCN: Representation Learning for Human Skeleton-based Action Recognition*, CVPR 2022. The model initializes these layers using standard PyTorch modules. [InfoGCN paper](https://openaccess.thecvf.com/content/CVPR2022/html/Chi_InfoGCN_Representation_Learning_for_Human_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html)
