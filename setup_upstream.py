"""Prepare the SpecHinge NTU dependencies from the pinned upstream checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


UPSTREAM_FILES = (
    'feeders/bone_pairs.py',
    'feeders/feeder_ntu.py',
    'feeders/tools.py',
    'graph/ntu_rgb_d.py',
    'graph/tools.py',
)
UPSTREAM_BACKBONE = 'model/hypergcn_base.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path, help='Path to the pinned upstream checkout')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    upstream = args.upstream.resolve()
    missing = [name for name in (*UPSTREAM_FILES, UPSTREAM_BACKBONE) if not (upstream / name).is_file()]
    if missing:
        parser.error(f'Missing upstream files: {", ".join(missing)}')

    with TemporaryDirectory() as temporary:
        backbone = Path(temporary) / 'spechinge_backbone.py'
        shutil.copyfile(upstream / UPSTREAM_BACKBONE, backbone)
        subprocess.run([sys.executable, str(root / 'patch_h2_backbone.py'), str(backbone)], check=True)
        for name in UPSTREAM_FILES:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(upstream / name, destination)
        shutil.copyfile(backbone, root / 'model' / backbone.name)

    # The backbone resolves graph.ntu_rgb_d.Graph through the graph package.
    (root / 'graph/__init__.py').write_text('from . import ntu_rgb_d\n', encoding='utf-8')


if __name__ == '__main__':
    main()
