"""Validated epoch-boundary GAT state restoration, not a weight-only warm start."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

import torch


def restore_postprocessor_training(model, optimizer, checkpoint_path: Path, best_path: Path, *,
                                   expected: dict, device: torch.device, score_fn: Callable,
                                   pos_weight: torch.Tensor) -> dict:
    last = torch.load(io.BytesIO(Path(checkpoint_path).read_bytes()), map_location='cpu')
    best = torch.load(io.BytesIO(Path(best_path).read_bytes()), map_location='cpu')
    required = {'model','optimizer','torch_rng_state','cuda_rng_state_all','history','epoch'}
    if not required.issubset(last):
        raise ValueError('Resume checkpoint lacks optimizer, RNG or full epoch history')
    for key, value in expected.items():
        if key in ('lr','weight_decay','early_stop_patience'):
            if key in last and last[key] != value:
                raise ValueError(f'Resume configuration differs: {key}')
        elif last.get(key) != value or best.get(key) != value:
            raise ValueError(f'Resume model/loss/threshold configuration differs: {key}')
    for payload in (last, best):
        if not all(torch.isfinite(t).all() for t in payload['model'].values()):
            raise ValueError('Nonfinite model tensor in resume checkpoint')
    for state in last['optimizer']['state'].values():
        if any(not torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)):
            raise ValueError('Nonfinite optimizer tensor in resume checkpoint')
    for group in last['optimizer']['param_groups']:
        if group['lr'] != expected['lr'] or group['weight_decay'] != expected['weight_decay']:
            raise ValueError('Resume optimizer learning rate or weight decay differs')
    if 'train_pos_weight' in last and not torch.equal(last['train_pos_weight'].cpu(), pos_weight.detach().cpu()):
        raise ValueError('Training class weight differs from the interrupted run')
    history = last['history']
    epoch = int(last['epoch'])
    if not isinstance(history, list) or epoch < 1 or [int(r['epoch']) for r in history] != list(range(1,epoch+1)):
        raise ValueError('Resume epoch history is incomplete or not contiguous')
    best_row = max(history, key=lambda r: score_fn(r['val_metrics']))
    if int(best['epoch']) != int(best_row['epoch']) or best.get('threshold_metrics') != best_row['val_metrics']:
        raise ValueError('Best checkpoint differs from the historical model-selection result')
    bad_epochs = epoch - int(best_row['epoch'])
    if 'bad_epochs' in last and last['bad_epochs'] != bad_epochs:
        raise ValueError('Stored early-stop state differs from epoch history')
    cpu_rng = last['torch_rng_state']
    if not torch.is_tensor(cpu_rng) or cpu_rng.dtype != torch.uint8 or cpu_rng.ndim != 1:
        raise ValueError('Invalid CPU RNG state')
    if device.type == 'cuda' and len(last['cuda_rng_state_all']) != torch.cuda.device_count():
        raise ValueError('CUDA RNG/device count differs; refusing inexact CUDA continuation')
    model.load_state_dict(last['model'], strict=True)
    optimizer.load_state_dict(last['optimizer'])
    # Torch 1.13 Adam without capture keeps scalar step counters on the CPU.
    for group in optimizer.param_groups:
        if not group.get('capturable',False) and not group.get('fused',False):
            for parameter in group['params']:
                step = optimizer.state[parameter].get('step')
                if torch.is_tensor(step): optimizer.state[parameter]['step'] = step.cpu()
    torch.set_rng_state(cpu_rng.cpu())
    if device.type == 'cuda': torch.cuda.set_rng_state_all(last['cuda_rng_state_all'])
    return {'start_epoch':epoch+1,'checkpoint_epoch':epoch,'history':history,
            'best_score':score_fn(best_row['val_metrics']),'best_f1':float(best_row['val_metrics']['F1']),
            'best_threshold':float(best['threshold']),'best_metrics':dict(best_row['val_metrics']),
            'bad_epochs':bad_epochs,'best_epoch':int(best_row['epoch'])}
