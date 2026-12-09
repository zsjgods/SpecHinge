from pathlib import Path


STREAMS = {
    'C-Joint': ('joint', False, False),
    'C-Bone': ('bone', True, False),
    'C-Joint-Motion': ('joint_motion', False, True),
    'C-Bone-Motion': ('bone_motion', True, True),
}

# Base-model ensemble coefficients from the upstream ensemble.py.
PROTOCOLS = {
    'ntu60-xsub': ('nturgbd-cross-subject', 'data/ntu/NTU60_CS.npz', 60, (1.0, 1.4, 1.1, 0.3)),
    'ntu60-xview': ('nturgbd-cross-view', 'data/ntu/NTU60_CV.npz', 60, (1.0, 1.4, 1.1, 0.6)),
    'ntu120-xsub': ('nturgbd120-cross-subject', 'data/ntu120/NTU120_CSub.npz', 120, (1.0, 1.5, 0.7, 0.3)),
    'ntu120-xset': ('nturgbd120-cross-set', 'data/ntu120/NTU120_CSet.npz', 120, (1.0, 1.5, 0.7, 0.3)),
}


def config_path(protocol, name):
    return Path('config/h2/protocols') / protocol / f'{name}.yaml'
