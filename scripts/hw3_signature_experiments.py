"""Independent signature main experiments; load definitions with runpy in Colab.

Does not modify the notebook, existing runs, or mlsd_training source files.
Only train/validation pairs are read. Each launch runs one experiment.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


EXPERIMENTS = {
    'control': {},
    'freeze_bn': {'freeze_bn_stats': True},
    'low_lr': {'learning_rate': 1e-5, 'backbone_lr': 1e-6},
    'weight_decay': {'weight_decay': 1e-3},
    'head256_reset': {'reset_head': True},
    'head128_reset': {'reset_head': True, 'embedding_dim': 128},
    'augmentation': {'augment': True},
    'resnet50_imagenet': {'initialization': 'imagenet'},
    'resnet18_imagenet': {'initialization': 'imagenet', 'backbone': 'resnet18'},
    'combined': {
        'freeze_bn_stats': True, 'learning_rate': 1e-5,
        'backbone_lr': 1e-6, 'weight_decay': 1e-3, 'augment': True,
    },
    'combined_head128': {
        'freeze_bn_stats': True, 'learning_rate': 1e-5,
        'backbone_lr': 1e-6, 'weight_decay': 1e-3, 'augment': True,
        'reset_head': True, 'embedding_dim': 128,
    },
    'resnet18_combined': {
        'initialization': 'imagenet', 'backbone': 'resnet18', 'embedding_dim': 128,
        'freeze_bn_stats': True, 'learning_rate': 1e-5,
        'backbone_lr': 1e-6, 'weight_decay': 1e-3, 'augment': True,
    },
}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def loss_stats(scores, margin):
    import math
    groups = {1: [], -1: []}
    for row in scores:
        label, cosine = row['label'], float(row['cosine'])
        if label not in groups or not math.isfinite(cosine):
            raise ValueError('Invalid pair score')
        groups[label].append(1 - cosine if label == 1 else max(0, cosine - margin))
    count = sum(map(len, groups.values()))
    if not count:
        raise ValueError('Empty scores')
    return {
        'loss': sum(math.fsum(values) for values in groups.values()) / count,
        'positive_loss': math.fsum(groups[1]) / len(groups[1]) if groups[1] else None,
        'negative_loss': math.fsum(groups[-1]) / len(groups[-1]) if groups[-1] else None,
        'positive_pairs': len(groups[1]), 'negative_pairs': len(groups[-1]),
    }


def prepare_suite(code, data, source_checkpoint, output):
    """Prepare immutable configs. No torch import and no training here."""
    code, data = Path(code).resolve(), Path(data).resolve()
    source_checkpoint, output = Path(source_checkpoint).resolve(), Path(output).resolve()
    if output == source_checkpoint.parent.parent:
        raise ValueError('Choose a new results directory')
    base = _read(code / 'configs/training/signature_main.json')
    if base['task'] != 'signature' or base['backbone'] != 'resnet50' or base['mode'] != 'last_block':
        raise ValueError('Expected the original ResNet50 signature main config')
    provenance = _read(code / 'pairs/signature/provenance.json')
    if _sha(data / 'crop_manifest.jsonl') != provenance['crop_manifest_sha256']:
        raise ValueError('Dataset does not match pairs')
    marker = _read(source_checkpoint.parent / 'training_complete.json')
    if marker['best_checkpoint_sha256'] != _sha(source_checkpoint):
        raise ValueError('Source best checkpoint hash mismatch')
    if (marker['config']['task'] != 'signature'
            or marker['config']['backbone'] != 'resnet50'
            or marker['config']['mode'] != 'head'
            or marker['fingerprint']['pair_provenance'] != _sha(code / 'pairs/signature/provenance.json')):
        raise ValueError('Expected completed signature baseline on these pairs')
    binding = {
        'code': str(code), 'data': str(data), 'output': str(output),
        'source_checkpoint': str(source_checkpoint), 'source_sha256': _sha(source_checkpoint),
        'script_sha256': _sha(__file__),
        'module_sha256': {name: _sha(code / 'mlsd_training' / name) for name in
                          ('train.py', 'comparison.py', 'metrics.py', 'common.py')},
        'pair_provenance_sha256': _sha(code / 'pairs/signature/provenance.json'),
        'configs': {},
    }
    for name, changes in EXPERIMENTS.items():
        config = dict(base, freeze_bn_stats=False, reset_head=False,
                      augment=False, initialization='checkpoint')
        config.update(changes)
        binding['configs'][name] = config
    manifest = output / 'suite.json'
    if manifest.exists():
        if _read(manifest) != binding:
            raise ValueError('Existing suite differs. Restore the same inputs or choose a new output folder.')
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError('Refusing to mix experiments with an existing folder')
        output.mkdir(parents=True, exist_ok=True)
        for name, config in binding['configs'].items():
            _save(output / 'configs' / f'{name}.json', config)
        _save(manifest, binding)
    print('Results:', output)
    print('Experiments:', ', '.join(EXPERIMENTS))
    return SignatureSuite(manifest)


class SignatureSuite:
    def __init__(self, manifest):
        self.manifest = Path(manifest)

    def run(self, name):
        binding = _read(self.manifest)
        if name not in binding['configs']:
            raise ValueError(f'Unknown experiment: {name}')
        root = Path(binding['output'])
        logdir = root / 'logs'
        logdir.mkdir(exist_ok=True)
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:6]
        logpath = logdir / f'{name}_{tag}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()),
                   '--worker', str(self.manifest), '--name', name]
        print('Experiment:', name, '\nFull log:', logpath, flush=True)
        with logpath.open('w', encoding='utf-8') as log:
            log.write(json.dumps(command) + '\n')
            log.flush()
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', bufsize=1)
            tail = []
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    tail = (tail + [line.rstrip()])[-16:]
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'epoch' in row and 'train_loss' in row:
                        print(f"Epoch {row['epoch'] + 1}: train={row['train_loss']:.5f}; "
                              f"train_eval={row['train_eval_loss']:.5f}; val={row['val_loss']:.5f}; "
                              f"TAR={row['validation']['TAR']:.2%}", flush=True)
                    elif row.get('status'):
                        print(row, flush=True)
                returncode = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        if returncode:
            print('\n'.join(tail))
            raise subprocess.CalledProcessError(returncode, command)

    def summarize(self):
        """Best by existing TAR/risk rule; separate loss-minimum diagnostic."""
        binding = _read(self.manifest)
        root = Path(binding['output'])
        rows = []
        for name in binding['configs']:
            folder = root / name
            complete = folder / 'training_complete.json'
            history = folder / 'history.json'
            if not complete.exists() or not history.exists():
                rows.append({'experiment': name, 'status': 'incomplete'})
                continue
            done = _read(complete)
            if done['best_checkpoint_sha256'] != _sha(folder / 'best.pt'):
                raise ValueError(f'Best checkpoint changed: {name}')
            h = _read(history)
            # The last improved entry corresponds to saved best.pt.
            best = [row for row in h if row.get('improved')][-1]
            lossbest = min(h, key=lambda row: row['val_loss'])
            rows.append({
                'experiment': name, 'status': 'complete', 'best_epoch': best['epoch'] + 1,
                'TAR': best['validation']['TAR'], 'FAR': best['validation']['FAR'],
                'false_accept_fraction': best['validation']['false_accept_fraction'],
                'val_loss_at_best': best['val_loss'], 'train_eval_at_best': best['train_eval_loss'],
                'minimum_val_loss': lossbest['val_loss'], 'loss_min_epoch': lossbest['epoch'] + 1,
            })
        _save(root / 'validation_summary.json', rows)
        import pandas as pd
        from IPython.display import display
        table = pd.DataFrame(rows).set_index('experiment')
        display(table)
        return table

    def plot(self, name):
        binding = _read(self.manifest)
        folder = Path(binding['output']) / name
        history = _read(folder / 'history.json')
        import matplotlib.pyplot as plt
        from IPython.display import Image, display
        fig, ax = plt.subplots(figsize=(8, 4))
        epochs = [h['epoch'] + 1 for h in history]
        for field, label in [('train_loss', 'Train (optimization)'),
                             ('train_eval_loss', 'Train (eval)'), ('val_loss', 'Validation')]:
            ax.plot(epochs, [h[field] for h in history], marker='.', label=label)
        ax.set(title=name, xlabel='Epoch', ylabel='CosineEmbeddingLoss')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        image = folder / 'loss.png'
        fig.savefig(image, dpi=160)
        plt.close(fig)
        display(Image(filename=str(image)))


def _worker(manifest, name, device='cuda', smoke=False):
    binding = _read(manifest)
    if _sha(__file__) != binding['script_sha256']:
        raise ValueError('Experiment script changed')
    code = Path(binding['code'])
    for filename, digest in binding['module_sha256'].items():
        if _sha(code / 'mlsd_training' / filename) != digest:
            raise ValueError(f'Code changed since preparation: {filename}. Run preparation after all code patches.')
    source = Path(binding['source_checkpoint'])
    if _sha(source) != binding['source_sha256']:
        raise ValueError('Initialization checkpoint changed')
    sys.path.insert(0, str(code))
    import torch
    from torch import nn
    from torchvision import models
    from torchvision.transforms import functional as TF
    from torchvision.transforms import InterpolationMode
    from mlsd_training import train as trainer
    from mlsd_training import comparison
    from mlsd_training.common import read_jsonl, sha, save_json, write_jsonl

    config = binding['configs'][name]
    root = Path(binding['output'])
    configpath = root / 'configs' / f'{name}.json'
    if _read(configpath) != config:
        raise ValueError('Experiment config changed')
    output = root / name
    if (output / 'training_complete.json').exists():
        done = _read(output / 'training_complete.json')
        if done['config'] != config or done['best_checkpoint_sha256'] != sha(output / 'best.pt'):
            raise ValueError('Completed experiment changed')
        print(json.dumps({'status': 'already complete', 'experiment': name}), flush=True)
        return
    resume = output / 'last.pt' if (output / 'last.pt').exists() else None
    if output.exists() and resume is None:
        raise FileExistsError(f'Partial directory without last.pt; inspect: {output}')

    class ExperimentModel(comparison.ComparisonModel):
        def __init__(self, settings, pretrained=True, encoder_config=None):
            # Shared base methods implement encode/project/last_block and BN policy.
            nn.Module.__init__(self)
            self.config, self.mode = settings, settings['mode']
            self.backbone_name = 'resnet50'  # Both ResNets share the same encode/layer4 API.
            if settings['backbone'] == 'resnet50':
                weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
                self.encoder = models.resnet50(weights=weights)
            elif settings['backbone'] == 'resnet18':
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                self.encoder = models.resnet18(weights=weights)
            else:
                raise ValueError('Only ResNet50/18 signature experiments are supported')
            dimension = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
            self.head = nn.Linear(dimension, settings['embedding_dim'])
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            for parameter in self.encoder.layer4.parameters():
                parameter.requires_grad_(True)

        def train(self, mode=True):
            super().train(mode)
            if mode and self.config['freeze_bn_stats']:
                for module in self.encoder.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
            return self

        def load_state_dict(self, state_dict, strict=True):
            if config['reset_head'] and resume is None:
                # Same baseline encoder, explicitly new head. Resume loads full state.
                state_dict = dict(state_dict)
                state_dict['head.weight'] = self.head.weight.detach().clone()
                state_dict['head.bias'] = self.head.bias.detach().clone()
            return super().load_state_dict(state_dict, strict=strict)

    class TrainPairs(comparison.PairDataset):
        def __getitem__(self, index):
            left, right, label = super().__getitem__(index)
            if config['augment']:
                def augment(image):
                    # Small geometry changes, no flips/cropping or erased strokes.
                    height, width = image.shape[-2:]
                    angle = float(torch.empty(()).uniform_(-2, 2))
                    dx = int(torch.randint(-max(1, width // 50), max(1, width // 50) + 1, ()).item())
                    dy = int(torch.randint(-max(1, height // 50), max(1, height // 50) + 1, ()).item())
                    white = [(1 - m) / s for m, s in zip(
                        (.485, .456, .406), (.229, .224, .225))]
                    # Pad for the transform, then restore dimensions: edges are retained.
                    pad_y = max(2, height // 16)
                    pad_x = max(2, round(pad_y * width / height))
                    padded = image.new_tensor(white)[:, None, None].expand(
                        3, height + 2 * pad_y, width + 2 * pad_x).clone()
                    padded[:, pad_y:pad_y + height, pad_x:pad_x + width] = image
                    shifted = TF.affine(padded, angle=angle, translate=[dx, dy],
                                        scale=1.0, shear=[0.0, 0.0],
                                        interpolation=InterpolationMode.BILINEAR, fill=white)
                    # Fit entire transformed canvas back: includes a small scale reduction.
                    return TF.resize(shifted, [height, width], antialias=True)
                left, right = augment(left), augment(right)
            return left, right, label

    trainer.ComparisonModel = ExperimentModel
    trainer.PairDataset = TrainPairs
    train_rows = read_jsonl(code / 'pairs/signature/train.jsonl')
    latest = {}
    epoch_number = 0
    if resume:
        epoch_number = torch.load(resume, map_location='cpu', weights_only=False)['epoch'] + 1
    raw_score_pairs = comparison.score_pairs

    def evaluate(model, rows, store, device, batch_size, features=None):
        nonlocal epoch_number
        val_scores = raw_score_pairs(model, rows, store, device, batch_size, features)
        train_scores = raw_score_pairs(model, train_rows, store, device, batch_size, features)
        latest['val'] = loss_stats(val_scores, config['margin'])
        latest['train'] = loss_stats(train_scores, config['margin'])
        latest['lr'] = [config['learning_rate'], config['backbone_lr']]
        folder = output / 'epoch_scores'
        folder.mkdir(parents=True, exist_ok=True)
        write_jsonl(folder / f'val_{epoch_number + 1:03d}.jsonl', val_scores)
        epoch_number += 1
        return val_scores

    raw_checkpoint = trainer.atomic_checkpoint

    def checkpoint(path, state):
        entry = state['history'][-1]
        entry.update(val_loss=latest['val']['loss'], train_eval_loss=latest['train']['loss'],
                     val_evaluation=latest['val'], train_evaluation=latest['train'],
                     learning_rates=latest['lr'])
        # best_key is set before this callback; stale==0 means this epoch improved.
        entry['improved'] = state['stale'] == 0
        raw_checkpoint(path, state)

    trainer.score_pairs = evaluate
    trainer.atomic_checkpoint = checkpoint
    arguments = ['train', '--data', binding['data'], '--pairs', str(code / 'pairs/signature'),
                 '--config', str(configpath), '--output', str(output), '--device', device]
    if smoke:
        arguments += ['--random-weights-smoke']
    if resume:
        arguments += ['--resume', str(resume)]
    elif config['initialization'] == 'checkpoint':
        arguments += ['--initialize-from', str(source)]
    sys.argv = arguments
    print(json.dumps({'status': 'resuming' if resume else 'starting', 'experiment': name}), flush=True)
    trainer.main()
    save_json(output / 'experiment_binding.json', {
        'suite': str(Path(manifest).resolve()), 'script_sha256': binding['script_sha256'],
        'source_sha256': binding['source_sha256'] if config['initialization'] == 'checkpoint' else None,
        'initialization': config['initialization'], 'reset_head': config['reset_head'],
        'test_used': False,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--name', choices=EXPERIMENTS, required=True)
    args = parser.parse_args()
    _worker(args.worker, args.name)
