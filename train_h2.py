import argparse
import json
import math
from pathlib import Path
import random
import struct
import time
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

from feeders.feeder_ntu import Feeder
from main import DivergenceLoss, init_seed
from model.hypergcn_h2 import Model, label_aware_infonce


FUSION_VARIANTS = {
    'spectral-fixed': ('physical', False, False),
    'spectral-dynamic': ('dynamic', False, False),
    'spectral-prototype': ('dynamic', True, False),
    'spectral-local': ('dynamic', False, True),
    'spectral-combined': ('dynamic', True, True),
}


class NtuFeeder(Feeder):
    def load_data(self):
        name = f'x_{self.split}.npy'
        with ZipFile(self.data_path) as archive:
            entry = archive.getinfo(name)
        if entry.compress_type != ZIP_STORED:
            super().load_data()
            return
        # The generated NTU banks are uncompressed. Map the array directly from the ZIP.
        with open(self.data_path, 'rb') as source:
            source.seek(entry.header_offset)
            header = struct.unpack('<4s5H3I2H', source.read(30))
            if header[0] != b'PK\x03\x04':
                raise ValueError(f'Invalid local ZIP header for {name}')
            source.seek(header[-2] + header[-1], 1)
            version = np.lib.format.read_magic(source)
            read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = read_header(source)
            data = np.memmap(self.data_path, dtype=dtype, shape=shape, offset=source.tell(),
                             mode='r', order='F' if fortran else 'C')
        with np.load(self.data_path) as archive:
            self.label = np.where(archive[f'y_{self.split}'] > 0)[1]
        self.sample_name = [f'{self.split}_{index}' for index in range(len(data))]
        self.data = data.reshape((len(data), data.shape[1], 2, 25, 3)).transpose(0, 4, 1, 3, 2)


class SharedFeeder(Feeder):
    """Run the evaluation transforms on the original training array without copying it."""

    def __init__(self, training, **arguments):
        self.training = training
        super().__init__(**arguments)
        del self.training

    def load_data(self):
        self.data, self.label, self.sample_name = self.training.data, self.training.label, self.training.sample_name


def make_loader(dataset, arguments, training=False):
    return DataLoader(dataset, batch_size=arguments.batch_size if training else arguments.test_batch_size,
                      num_workers=arguments.workers, shuffle=training, drop_last=training)


def partition(config, settings, arguments, directory):
    training = NtuFeeder(**config['train_feeder_args'])
    if arguments.selection != 'validation':
        if arguments.smoke:
            training = Subset(training, range(min(len(training), 2 * arguments.batch_size)))
        return make_loader(training, arguments, training=True), None
    validation = SharedFeeder(training, **config['test_feeder_args'])
    training_ids, validation_ids = train_test_split(
        np.arange(len(training)), test_size=settings['validation_fraction'],
        random_state=settings['split_seed'], stratify=training.label,
    )
    if arguments.smoke:
        training_ids, validation_ids = training_ids[:2 * arguments.batch_size], validation_ids[:4]
    split_file = directory / 'splits.npz'
    if split_file.exists():
        with np.load(split_file) as saved:
            np.testing.assert_array_equal(saved['train'], training_ids)
            np.testing.assert_array_equal(saved['validation'], validation_ids)
    else:
        np.savez(split_file, train=training_ids, validation=validation_ids)
    return (make_loader(Subset(training, training_ids), arguments, training=True),
            make_loader(Subset(validation, validation_ids), arguments))


def ramp(epoch, start, duration):
    return min(1.0, max(0, epoch - start) / duration)


def cosine_update_rate(base_lr, min_lr, epochs, warmup_epochs, updates_per_epoch):
    if not math.isfinite(base_lr) or not 0 <= min_lr <= base_lr:
        raise ValueError('Cosine scheduling requires 0 <= min_lr <= base_lr')
    if updates_per_epoch < 1 or not 0 <= warmup_epochs < epochs:
        raise ValueError('Cosine scheduling requires a nonempty loader and 0 <= warm_up_epoch < num_epoch')

    warmup_updates = warmup_epochs * updates_per_epoch
    decay_updates = (epochs - warmup_epochs) * updates_per_epoch

    def rate_at(completed_updates):
        if completed_updates < warmup_updates:
            return base_lr * (completed_updates // updates_per_epoch + 1) / warmup_epochs
        progress = min(1.0, (completed_updates - warmup_updates) / decay_updates)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    return rate_at


@torch.no_grad()
def initialize_path_tree(model, training_dataset, test_transforms, arguments, settings, optimizer, device):
    if isinstance(training_dataset, Subset):
        source, available = training_dataset.dataset, np.asarray(training_dataset.indices)
    else:
        source, available = training_dataset, np.arange(len(training_dataset))
    sample_count = min(len(available), settings['prototype_init_samples'])
    indices = np.sort(np.random.default_rng(arguments.seed).choice(available, sample_count, replace=False))
    data = SharedFeeder(source, **test_transforms)
    loader = DataLoader(Subset(data, indices), batch_size=arguments.micro_batch_size,
                        num_workers=min(arguments.workers, 2), shuffle=False)
    model.eval()
    with torch.random.fork_rng(devices=[device]):
        embeddings = [model.semantic_embeddings(batch.to(device, dtype=torch.float32)) for batch, _, _ in loader]
    return model.prototypes.initialize_from_features(torch.cat(embeddings), optimizer)


def cache_local_gradients(model, batches, labels, forward, device, amp):
    # Recompute one microbatch at a time, but form InfoNCE over the entire batch.
    running = [(buffer, buffer.clone()) for name, buffer in model.named_buffers()
               if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
    views = []
    try:
        with torch.random.fork_rng(devices=[device]), torch.no_grad():
            for data, target in batches:
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    views.append(model(data, labels=target, **forward)[2]['z_loc'])
    finally:
        for buffer, saved in running:
            buffer.copy_(saved)
    first, second = (torch.cat(embeddings).requires_grad_() for embeddings in zip(*views))
    loss = label_aware_infonce(first, second, labels, model.local_temperature, model.mask_same_class)
    first_grad, second_grad = torch.autograd.grad(loss, (first, second))
    sizes = [len(target) for _, target in batches]
    return loss.detach(), tuple(zip(first_grad.split(sizes), second_grad.split(sizes)))


def train_epoch(model, loader, optimizer, criterion, hyper_loss, settings, epoch, device, amp, micro_batch_size=None,
                rate_at_update=None):
    model.train()
    prototype_weight = settings['gamma_proto'] * ramp(epoch, settings['proto_start'], settings['proto_ramp'])
    local_weight = settings['mu_local'] * ramp(epoch, settings['local_start'], settings['local_ramp'])
    use_prototypes = model.prototypes is not None and prototype_weight > 0
    use_local = model.local_head is not None and local_weight > 0
    use_path_statistics = use_prototypes and hasattr(model.prototypes, 'initialize_from_features')
    use_soft_statistics = use_path_statistics and hasattr(model.prototypes, 'epoch_statistics')
    if use_soft_statistics:
        model.prototypes.reset_epoch_statistics()
    forward = dict(use_prototypes=use_prototypes, use_local=use_local)
    totals = torch.zeros(8, device=device, dtype=torch.float64)
    samples, updates = 0, 0
    first_update = (epoch - 1) * len(loader) if rate_at_update is not None else 0
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for batch, labels, _ in tqdm(loader, desc=f'Epoch {epoch}', leave=False):
        batch, labels = batch.to(device, dtype=torch.float32, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        micro = micro_batch_size or len(labels)
        batches = tuple(zip(batch.split(micro), labels.split(micro)))
        cached_local, view_gradients = (cache_local_gradients(model, batches, labels, forward, device, amp)
                                        if use_local and len(batches) > 1 else (None, None))
        semantics, prototype_losses, paths, memberships = [], [], [], []
        for index, (data, target) in enumerate(batches):
            share = len(target) / len(labels)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                output = model(data, labels=target, **forward)
                scores, joints = output[:2]
                aux = output[2] if len(output) == 3 else {}
                ce = criterion(scores, target)
                divergence = hyper_loss(joints) if joints[0].size(0) > 1 else ce.new_zeros(())
                proto = aux['l_proto'].mean() if use_prototypes else ce.new_zeros(())
                local = aux['l_local'] if use_local else ce.new_zeros(())
                objective = (ce + divergence + prototype_weight * proto) * share
            if view_gradients is None:
                objective = objective + local_weight * local * share
            else:
                replay = sum((embedding.float() * grad).sum()
                             for embedding, grad in zip(aux['z_loc'], view_gradients[index]))
                objective = objective + local_weight * replay
                local = cached_local
            objective.backward()
            if use_prototypes:
                semantics.append(aux['z_sem'].detach())
                prototype_losses.append(aux['l_proto'].detach())
                if use_path_statistics:
                    paths.append(aux['pos_paths'].detach())
                if use_soft_statistics:
                    memberships.append(tuple(level.detach() for level in aux['prototype_memberships']))
            loss = ce + divergence + prototype_weight * proto + local_weight * local
            values = [loss, ce, divergence, proto, local, (scores.argmax(1) == target).float().mean(),
                      aux.get('gate_mean', ce.new_zeros(()))]
            totals[:5] += torch.stack([value.detach().double() for value in values[:5]]) * len(target)
            totals[6:] += torch.stack([value.detach().double() for value in values[5:]]) * len(target)
            del output, aux, objective
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        gradient = nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
        if settings.get('grad_clip') is not None:
            nn.utils.clip_grads_with_norm_(model.parameters(), settings['grad_clip'], gradient)
        if rate_at_update is not None:
            rate = rate_at_update(first_update + updates)
            for group in optimizer.param_groups:
                group['lr'] = rate
        optimizer.step()
        if use_prototypes:
            path_arguments = (torch.cat(paths),) if use_path_statistics else ()
            if use_soft_statistics:
                path_arguments += (tuple(torch.cat(levels) for levels in zip(*memberships)),)
            model.prototypes.observe(torch.cat(semantics), torch.cat(prototype_losses), *path_arguments)
        totals[5] += gradient.detach().double() * len(labels)
        samples += len(labels)
        updates += 1
    if not samples:
        raise ValueError('Training partition is smaller than one batch')
    summary = dict(zip(('loss', 'ce', 'hyper_joint_loss', 'proto_loss', 'local_loss', 'gradient_norm',
                        'train_top1', 'gate_mean'), (totals / samples).tolist()))
    summary.update(seconds=time.perf_counter() - start, samples=samples, optimizer_updates=updates,
                   peak_memory_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                   proto_weight=prototype_weight if use_prototypes else 0, local_weight=local_weight if use_local else 0)
    if rate_at_update is not None:
        summary['learning_rate_last'] = rate_at_update(first_update + updates - 1)
        summary['learning_rate_end'] = rate_at_update(first_update + updates)
    if hasattr(model, 'spectral_topology') and model.feedback:
        summary['feedback_scale'] = model.feedback_scale.detach().item()
    if use_soft_statistics:
        summary['prototype_routing'] = model.prototypes.epoch_statistics()
    if use_prototypes and settings['rect_interval'] and epoch % settings['rect_interval'] == 0:
        summary['rectification'] = model.prototypes.rectify(optimizer)
    return summary


@torch.inference_mode()
def evaluate(model, loader, device, report_focus=False):
    model.eval()
    predictions, targets, losses = [], [], []
    for batch, labels, _ in tqdm(loader, desc='Test', leave=False):
        batch, labels = batch.to(device, dtype=torch.float32, non_blocking=True), labels.to(device, non_blocking=True)
        scores = model(batch)[0]
        predictions.append(scores.cpu().numpy())
        targets.append(labels.cpu().numpy())
        losses.append(nn.functional.cross_entropy(scores, labels, label_smoothing=0.1).item())
    labels = np.concatenate(targets)
    ranking = np.concatenate(predictions).argsort(axis=1)
    top1 = (ranking[:, -1] == labels).mean().item()
    top5 = (ranking[:, -5:] == labels[:, None]).any(axis=1).mean().item()
    result = dict(samples=len(labels), batches=len(loader), mean_test_loss=float(np.mean(losses)), top1=top1, top5=top5)
    if report_focus:
        actions = {10: 'reading', 11: 'writing', 28: 'phone_tablet', 29: 'typing'}
        focus = list(actions)
        predicted = ranking[:, -1]
        result['focus_actions'] = {
            f'A{label + 1:03d}': {'name': name, 'samples': int((labels == label).sum()),
                                  'correct': int(((labels == label) & (predicted == label)).sum()),
                                  'predicted_as': {f'A{other + 1:03d}': int(((labels == label) & (predicted == other)).sum())
                                                   for other in focus if other != label}}
            for label, name in actions.items()
        }
        result['focus_cross_errors'] = int((np.isin(labels, focus) & np.isin(predicted, focus) & (labels != predicted)).sum())
    return result


def print_evaluation(result):
    print(f"Mean test loss of {result['batches']} batches: {result['mean_test_loss']:.7f}.", flush=True)
    print(f"Top1: {100 * result['top1']:.2f}%", flush=True)
    print(f"Top5: {100 * result['top5']:.2f}%", flush=True)


def save_atomic(payload, path):
    partial = path.with_suffix('.tmp')
    torch.save(payload, partial)
    partial.replace(path)


def write_metrics(directory, record):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (directory / 'metrics.jsonl').open('a') as stream:
        stream.write(line + '\n')


def set_variant(h2, variant):
    spectral, proto, local = (h2[section] for section in ('spectral', 'prototypes', 'local'))
    if variant in FUSION_VARIANTS:
        topology, use_prototypes, use_local = FUSION_VARIANTS[variant]
        spectral.update(enabled=True, topology=topology, feedback=True)
        proto['enabled'] = use_prototypes
        local['enabled'] = use_local
        return
    if variant in {'baseline', 'proto-only', 'no-spectrum'}:
        spectral.update(enabled=False, feedback=False)
    if variant in {'baseline', 'spectral-only'}:
        proto['enabled'] = False
    if variant in {'baseline', 'spectral-only', 'proto-only', 'no-local', 'low-only', 'high-only', 'flat-tree'}:
        local['enabled'] = False
    if variant == 'aux-only':
        spectral['feedback'] = False
    if variant in {'feedback', 'spectral-only', 'fixed-gate'}:
        spectral['feedback'] = True
    if variant == 'paper-negatives':
        proto['negative_mode'] = 'paper'
    if variant == 'fixed-gate':
        spectral['adaptive_gate'] = False
    if variant in {'low-only', 'high-only'}:
        spectral['band'] = variant.split('-')[0]
    if variant == 'flat-tree':
        proto['sizes'] = proto['sizes'][-1:]
    if variant == 'plain-infonce':
        local['mask_same_class'] = False


def main():
    parser = argparse.ArgumentParser(description='Train Hyper-GCN with HyperDepth auxiliary objectives')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--protocol', choices=('ntu60-xsub', 'ntu60-xview', 'ntu120-xsub', 'ntu120-xset'),
                        default='ntu60-xsub')
    parser.add_argument('--selection', choices=('original', 'final', 'validation'), default='original',
                        help='Select on the official test set each epoch, use the final epoch, or select on an internal validation split')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--batch-size', type=int, help='Effective training batch size per SGD update')
    parser.add_argument('--micro-batch-size', type=int, help='Maximum number of clips per forward/backward')
    parser.add_argument('--test-batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true', help='Use CUDA bfloat16 autocast')
    parser.add_argument('--smoke', action='store_true', help='Verify both losses and correction on a few real clips')
    parser.add_argument('--variant', choices=('full', 'feedback', 'baseline', 'proto-only', 'spectral-only',
                        'no-spectrum', 'no-local', 'aux-only', 'no-rectification', 'unit-weights', 'paper-negatives',
                        'fixed-gate', 'low-only', 'high-only', 'flat-tree', 'plain-infonce', *FUSION_VARIANTS))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    args.variant = args.variant or settings.get('default_variant', 'full')
    architecture = settings.get('architecture', 'h2')
    if architecture == 'spectral_fusion':
        from model.hypergcn_spectral_fusion import Model as ModelClass

        if args.variant not in FUSION_VARIANTS and args.variant != 'baseline':
            parser.error('The spectral fusion configuration supports baseline and the spectral-* ablations')
    elif architecture == 'h2':
        ModelClass = Model
        if args.variant in FUSION_VARIANTS:
            parser.error('The spectral-* ablations require the spectral fusion configuration')
    else:
        parser.error(f'Unknown architecture: {architecture}')
    h2 = settings['h2']
    training = settings['training']
    lr_schedule = training.get('lr_schedule', 'step')
    if lr_schedule not in ('step', 'cosine'):
        parser.error('Expected training.lr_schedule to be step or cosine')
    set_variant(h2, args.variant)
    if args.smoke:
        smoke_batch_size = 2
        if architecture == 'spectral_fusion' and h2['prototypes']['enabled']:
            smoke_batch_size = max(smoke_batch_size, h2['prototypes']['sizes'][-1] // 2 + 2)
        args.batch_size = args.batch_size or smoke_batch_size
        args.test_batch_size, args.workers = args.test_batch_size or 2, 0
        args.epochs = args.epochs or 1
        training.update(proto_start=0, local_start=0, proto_ramp=1, local_ramp=1)
        if training['rect_interval']:
            training['rect_interval'] = 1
    config = yaml.safe_load(Path(settings['base_configs'][args.protocol]).read_text())
    if args.batch_size is None:
        args.batch_size = config['batch_size']
    if args.micro_batch_size is None:
        args.micro_batch_size = min(args.batch_size, 32)
    if not 1 <= args.micro_batch_size <= args.batch_size:
        parser.error('Expected 1 <= --micro-batch-size <= --batch-size')
    if args.test_batch_size is None:
        args.test_batch_size = config['test_batch_size']
    if args.workers is None:
        args.workers = config.get('num_worker', 4)
    if args.variant == 'no-rectification':
        training['rect_interval'] = 0
    if args.variant == 'unit-weights':
        h2['spectral']['edge_weights'] = 'unit'
    directory = args.work_dir
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / 'latest.pt'
    resume = args.resume
    if latest.exists() != resume:
        parser.error('Choose a fresh work directory or use --resume with an existing latest.pt')
    if any(directory.iterdir()) and not resume:
        parser.error('Training requires an empty work directory')
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    init_seed(args.seed)
    model = ModelClass(h2=h2, **config['model_args']).to(device)
    if architecture == 'spectral_fusion':
        # Auxiliary parameter initialization must not change the loader RNG across ablations.
        init_seed(args.seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['base_lr'], momentum=0.9,
                                nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1).to(device)
    hyper_loss = DivergenceLoss().to(device)
    train, validation = partition(config, training, args, directory)
    test = None
    if args.selection == 'original':
        testing = NtuFeeder(**config['test_feeder_args'])
        if args.smoke:
            testing = Subset(testing, range(min(len(testing), 4)))
        test = make_loader(testing, args)
    epochs = args.epochs if args.epochs is not None else config['num_epoch']
    if epochs < 1:
        parser.error('At least one training epoch is required')
    start_epoch, best_score, best_epoch = 1, -math.inf, 0
    identity = dict(settings=settings, protocol=args.protocol, seed=args.seed, variant=args.variant, workers=args.workers,
                    batch_size=args.batch_size, micro_batch_size=args.micro_batch_size, test_batch_size=args.test_batch_size,
                    amp=args.amp, smoke=args.smoke,
                    selection=args.selection, base=config)
    rate_at_update = None
    if lr_schedule == 'cosine':
        try:
            rate_at_update = cosine_update_rate(config['base_lr'], training.get('min_lr', 0.0), config['num_epoch'],
                                              config['warm_up_epoch'], len(train))
        except ValueError as error:
            parser.error(str(error))
        identity['cosine_updates_per_epoch'] = len(train)
    if resume:
        # Local checkpoints contain Python/NumPy RNG states in addition to tensors.
        state = torch.load(latest, map_location='cpu', weights_only=False)
        checkpoint_config = state['configuration']
        checkpoint_config.setdefault('micro_batch_size', checkpoint_config['batch_size'])
        if checkpoint_config != identity:
            raise ValueError('Resume must use the same split, seed and training configuration')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start_epoch, best_score, best_epoch = state['epoch'] + 1, state['best_score'], state['best_epoch']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'], device)
    else:
        (directory / 'config.yaml').write_text(yaml.safe_dump(identity, sort_keys=False))
        write_metrics(directory, dict(event='config', variant=args.variant,
                                      parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                      train_samples=len(train.dataset),
                                      batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
                                      selection=args.selection,
                                      bone_edge=getattr(model, 'bone_edge', None) is not None,
                                      prototypes=model.prototypes is not None,
                                      local_contrast=model.local_head is not None,
                                      validation_samples=len(validation.dataset) if validation is not None else 0))

    for epoch in range(start_epoch, epochs + 1):
        if rate_at_update is None:
            warmup = config['warm_up_epoch']
            rate = (config['base_lr'] * epoch / warmup if epoch <= warmup else
                    config['base_lr'] * config['lr_decay_rate'] ** sum(epoch - 1 >= step for step in config['step']))
        else:
            rate = rate_at_update((epoch - 1) * len(train))
        for group in optimizer.param_groups:
            group['lr'] = rate
        tree = model.prototypes
        if (hasattr(tree, 'initialize_from_features') and epoch > training['proto_start']
                and training['gamma_proto'] > 0 and not tree.initialized.item()):
            report = initialize_path_tree(model, train.dataset, config['test_feeder_args'], args, training, optimizer, device)
            write_metrics(directory, dict(event='prototype_init', epoch=epoch, levels=report))
        print(f'Training epoch: {epoch}', flush=True)
        summary = train_epoch(model, train, optimizer, criterion, hyper_loss, training, epoch, device, args.amp,
                              args.micro_batch_size, rate_at_update)
        print(f"Mean training loss: {summary['loss']:.4f}. Mean training acc: {100 * summary['train_top1']:.2f}%.",
              flush=True)
        selection_loader = test if args.selection == 'original' else validation
        if selection_loader is not None:
            print(f'Eval epoch: {epoch}', flush=True)
            evaluation = evaluate(model, selection_loader, device)
            print_evaluation(evaluation)
            summary['test' if args.selection == 'original' else 'validation'] = evaluation
            if evaluation['top1'] > best_score:
                best_score, best_epoch = evaluation['top1'], epoch
                save_atomic(model.state_dict(), directory / f'best-epoch-{epoch}.pt')
        else:
            best_epoch = epoch
        save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, best_score=best_score,
                         best_epoch=best_epoch, configuration=identity, learning_rate=rate,
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device)), latest)
        write_metrics(directory, dict(event='epoch', epoch=epoch, learning_rate=rate, **summary))
    if args.smoke:
        return
    del train, validation
    selected = 'final.pt'
    if args.selection in {'original', 'validation'}:
        state = torch.load(directory / f'best-epoch-{best_epoch}.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        selected = 'best.pt'
    save_atomic(model.state_dict(), directory / selected)
    if test is None:
        test = make_loader(NtuFeeder(**config['test_feeder_args']), args)
    print(f'Eval best checkpoint: epoch {best_epoch}', flush=True)
    final_result = evaluate(model, test, device, report_focus=True)
    print_evaluation(final_result)
    write_metrics(directory, dict(event='official_test', selected_epoch=best_epoch, selection=args.selection, test=final_result))


if __name__ == '__main__':
    main()
