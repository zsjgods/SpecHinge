"""Evaluate the released SpecHinge NTU checkpoints on the official test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from model.hypergcn_spectral_fusion import Model
from ntu_protocols import PROTOCOLS, STREAMS, config_path
from train_h2 import NtuFeeder, init_seed


def summarize(logits, labels):
    ranking = logits.argsort(axis=1)
    return {
        'samples': len(labels),
        'top1': float(np.mean(ranking[:, -1] == labels)),
        'top5': float(np.mean((ranking[:, -5:] == labels[:, None]).any(axis=1))),
    }


@torch.inference_mode()
def run_stream(args, name):
    init_seed(1)
    config = yaml.safe_load(config_path(args.protocol, name).read_text(encoding='utf-8'))
    base = yaml.safe_load(Path(config['base_configs'][args.protocol]).read_text(encoding='utf-8'))
    feeder_args = base['test_feeder_args']
    if args.data_root:
        feeder_args['data_path'] = args.data_root / Path(feeder_args['data_path']).relative_to('data')
    dataset = NtuFeeder(**feeder_args)
    if args.limit:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)

    checkpoint = args.weights / args.protocol / name / 'best.pt'
    model = Model(h2=config['h2'], **base['model_args']).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    logits, labels, indices = [], [], []
    for data, label, index in loader:
        logits.append(model(data.to(device=args.device, dtype=torch.float32))[0].cpu().numpy())
        labels.append(label.numpy())
        indices.append(index.numpy())
    scores, targets, ids = map(np.concatenate, (logits, labels, indices))
    if scores.shape != (len(dataset), PROTOCOLS[args.protocol][2]) or not np.isfinite(scores).all():
        raise RuntimeError(f'Invalid logits from {checkpoint}')
    np.testing.assert_array_equal(ids, np.arange(len(dataset)))
    return scores, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=PROTOCOLS, required=True)
    parser.add_argument('--weights', type=Path, default=Path('weights'))
    parser.add_argument('--data-root', type=Path, help='Alternate directory containing ntu/ and ntu120/')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stream', choices=STREAMS, help='Evaluate a single stream')
    parser.add_argument('--limit', type=int, help='Evaluate a prefix for a smoke test')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    weights = dict(zip(STREAMS, PROTOCOLS[args.protocol][3]))
    report = {'protocol': args.protocol, 'streams': {}}
    fused, reference = None, None
    for name in ([args.stream] if args.stream else STREAMS):
        scores, targets = run_stream(args, name)
        report['streams'][name] = summarize(scores, targets)
        if fused is None:
            fused, reference = np.zeros_like(scores), targets
        np.testing.assert_array_equal(targets, reference)
        fused += scores * weights[name]
    if not args.stream:
        report['fusion_weights'] = weights
        report['ensemble'] = summarize(fused, reference)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
