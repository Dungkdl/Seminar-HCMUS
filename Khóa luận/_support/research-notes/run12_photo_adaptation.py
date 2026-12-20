"""Matched train-only photo encoder adaptation followed by paired Student fitting."""
from collections import Counter
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import FrozenImageDataset
from clindistill.research.training import predict, probabilities
from run5_xray import matched_store
from run6_xray_fusion import TwoBranchMean, branch_store, fit_branches, prepare_paired_inputs
from run10_extra_photo_data import photo_subsets
import run10_extra_photo_data


PRETRAIN_EPOCHS = 2
TRAINABLE_BLOCKS = 2
VISIT_BATCH = 4
ENCODER_LR = 1e-5
ARMS = ('frozen_photo', 'adapted_photo')


def verified_photo_sources(photos, prepared, roots):
    """Resolve only train/validation photos selected in the original cache."""
    index = read_json(Path(prepared) / 'image_index.json')
    if index['release_id'] != photos.metadata['request']['release_id']:
        raise ValueError('Photo index release mismatch.')
    roots = [Path(p).resolve() for p in roots]
    sources = {}
    for split, data in photos.data.items():
        names = sorted(set(data['image_paths'].tolist()))
        hashes = {name: index['images'][name] for name in names}
        if object_hash(hashes) != photos.metadata['image_identities'][split]:
            raise ValueError('Selected photo hashes differ from the original feature cache.')
        for name, expected in hashes.items():
            if name in sources:
                continue
            if PurePosixPath(name).parts[:2] != ('Images', 'Photographs') or len(PurePosixPath(name).parts) != 3:
                raise ValueError('Unexpected photo path in cache.')
            basename = PurePosixPath(name).name
            packaged = hashlib.sha1(name.encode('utf-8')).hexdigest()[:10] + '_' + basename
            candidates = (root / relative for root in roots
                          for relative in (name, 'images/' + packaged, packaged, 'images/' + basename, basename))
            for candidate in candidates:
                if candidate.is_file() and file_hash(candidate) == expected:
                    sources[name] = str(candidate)
                    break
            else:
                raise ValueError('A required photo is missing or has different bytes. Check photo input versions.')
        print(f'Photo source verified: {split}, {len(names)} unique cached photos', flush=True)
    return sources


class RawPhotoVisits(Dataset):
    def __init__(self, data, sources, processor, size):
        self.data = data
        self.images = FrozenImageDataset(data['image_paths'], sources, size,
                                         processor['image_mean'], processor['image_std'])

    def __len__(self):
        return len(self.data['ids'])

    def __getitem__(self, i):
        start, end = self.data['offsets'][i:i+2]
        indices = self.data['image_indices'][start:end]
        return torch.stack([self.images[int(j)] for j in indices]), int(self.data['labels'][i])


def collate_photo_visits(items):
    images, labels = zip(*items)
    return torch.cat(images), [len(bag) for bag in images], torch.tensor(labels, dtype=torch.long)


def photo_descriptors(encoder, images):
    hidden = encoder(pixel_values=images).last_hidden_state.float()
    return F.normalize(torch.cat((hidden[:, 0], hidden[:, 1+encoder.config.num_register_tokens:].mean(1)), -1), dim=-1)


def configure_encoder(encoder, adapted):
    encoder.eval().requires_grad_(False)
    if adapted:
        encoder.layer[-TRAINABLE_BLOCKS:].requires_grad_(True)
        encoder.norm.requires_grad_(True)
    return [p for p in encoder.parameters() if p.requires_grad]


def photo_pretrain(encoder, photos, dataset, directory, config, seed, adapted, device, precision, identity):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, report = directory / 'photo.pt', directory / 'completed.json'
    seed_everything(seed)
    trainable = configure_encoder(encoder, adapted)
    head = TwoBranchMean(photos.metadata['dimensions']['student'], config['feature_dim'], config['dropout'],
                         len(photos.metadata['class_names']), use_xray=False).to(device)
    if report.is_file():
        info = read_json(report)
        if info['identity'] != identity or info['checkpoint_sha256'] != file_hash(checkpoint):
            raise ValueError('Adaptation checkpoint fingerprint mismatch.')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder.load_state_dict(state['encoder'], strict=False)
        return state['photo'], file_hash(checkpoint)
    groups = [{'params': [*head.photo.parameters(), *head.head.parameters()], 'lr': config['learning_rate']}]
    if trainable:
        groups.append({'params': trainable, 'lr': ENCODER_LR})
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    batches = DataLoader(dataset, batch_size=VISIT_BATCH, shuffle=True, num_workers=2 if device.type == 'cuda' else 0,
                         pin_memory=device.type == 'cuda', collate_fn=collate_photo_visits,
                         generator=torch.Generator().manual_seed(seed))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PRETRAIN_EPOCHS * len(batches))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and precision == torch.float16)
    counts, updates = Counter(), 0
    for epoch in range(PRETRAIN_EPOCHS):
        head.train()
        for step, (pixels, lengths, labels) in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=precision, enabled=device.type == 'cuda'):
                features = photo_descriptors(encoder, pixels.to(device, non_blocking=True))
                bags = pad_sequence(features.split(lengths), batch_first=True)
                mask = torch.arange(bags.shape[1], device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
                logits = head(F.pad(bags, (0, 1)), mask)['logits']
                loss = F.cross_entropy(logits, labels.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([*head.parameters(), *trainable], 5., error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                updates += 1
            counts.update(labels.tolist())
            if step % 100 == 0 or step == len(batches):
                print(f'{directory.parent.name} seed={seed} pretrain epoch={epoch+1}/{PRETRAIN_EPOCHS} batch={step}/{len(batches)}', flush=True)
    if not updates:
        raise ValueError('No successful photo pretraining optimizer updates.')
    state = {'encoder': {name: param.detach().cpu() for name, param in encoder.named_parameters() if param.requires_grad},
             'photo': {name: value.detach().cpu() for name, value in head.photo.state_dict().items()}}
    save_checkpoint(checkpoint, state)
    sha = file_hash(checkpoint)
    write_json(report, {'identity': identity, 'checkpoint_sha256': sha, 'epochs': PRETRAIN_EPOCHS,
        'trainable_encoder_parameters': sum(p.numel() for p in trainable), 'visits_seen': sum(counts.values()),
        'optimizer_updates': updates, 'attempted_updates': PRETRAIN_EPOCHS * len(batches),
        'class_visits_seen': dict(zip(photos.metadata['class_names'], [counts[i] for i in range(len(photos.metadata['class_names']))]))})
    return state['photo'], sha


def paired_photo_features(encoder, photos, records, sources, processor, size, device, precision, image_batch):
    encoder.eval().requires_grad_(False)
    data = {}
    for split, rows in records.items():
        original = photos.data[split]
        positions = {case: i for i, case in enumerate(original['ids'])}
        selected = [positions[row['case_id']] for row in rows]
        indices = sorted({int(j) for i in selected for j in original['image_indices'][original['offsets'][i]:original['offsets'][i+1]]})
        dataset = FrozenImageDataset(original['image_paths'][indices], sources, size,
                                     processor['image_mean'], processor['image_std'])
        values = []
        batches = DataLoader(dataset, batch_size=image_batch, num_workers=2 if device.type == 'cuda' else 0,
                             pin_memory=device.type == 'cuda')
        with torch.inference_mode():
            for pixels in batches:
                with torch.autocast(device.type, dtype=precision, enabled=device.type == 'cuda'):
                    values.append(photo_descriptors(encoder, pixels.to(device)).cpu().numpy().astype(np.float16))
        vectors = original['student'].copy()
        vectors[indices] = np.concatenate(values)
        data[split] = {**original, 'student': vectors}
        print(f'Paired photo descriptors: {split}, {len(indices)} images', flush=True)
    return SimpleNamespace(data=data, metadata=photos.metadata)


def run_adaptation(run7, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    from transformers import AutoModel

    run7, output = Path(run7), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    if original['test_opened'] or original['config']['run_name'] != 'code_run7_xray_kd_v1':
        raise ValueError('Attach the original validation-only Run 7 output.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(prepared, features, images, encoder_root,
        output / '_inputs', original['config'], image_batch=image_batch, run_name='code_run12_photo_adaptation_v1',
        protocol_extra={'arms': list(ARMS), 'pretrain_epochs': PRETRAIN_EPOCHS, 'visit_batch': VISIT_BATCH,
            'trainable_blocks': TRAINABLE_BLOCKS, 'encoder_lr': ENCODER_LR,
            'run7_protocol_sha256': file_hash(run7 / 'run7_protocol.json'), 'run12_sha256': file_hash(__file__),
            'photo_subsets_sha256': file_hash(run10_extra_photo_data.__file__)})
    del early
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != original[key]:
            raise ValueError(f'Run 12 input differs from Run 7: {key}.')
    if read_json(output / '_inputs' / 'paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Run 12 paired cohort differs from Run 7.')
    photo_subsets(photos, records, prepared, protocol['max_photos'])  # Validate the full training cache.
    sources = verified_photo_sources(photos, prepared, photo_roots)
    processor = read_json(Path(encoder_root) / 'preprocessor_config.json')
    size, config = photos.metadata['request']['image_size'], protocol['config']
    dataset = RawPhotoVisits(photos.data['train'], sources, processor, size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    precision = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    classes, seeds = photos.metadata['class_names'], config['seeds']
    rows, frames, details = [], {}, {}
    frozen_features = None
    for arm in ARMS:
        for seed in seeds:
            directory = output / arm / f'seed_{seed}'
            encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(device)
            if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != photos.metadata['dimensions']['student']:
                raise ValueError('Wrong photo encoder architecture.')
            adapted = arm == 'adapted_photo'
            state, sha = photo_pretrain(encoder, photos, dataset, directory / 'photo_pretrain', config,
                seed, adapted, device, precision, object_hash([protocol, arm, seed]))
            if adapted or frozen_features is None:
                photo_features = paired_photo_features(encoder, photos, records, sources, processor,
                                                       size, device, precision, image_batch)
                if not adapted:
                    frozen_features = photo_features
            else:
                photo_features = frozen_features
            del encoder
            torch.cuda.empty_cache()
            early = matched_store(photo_features, records, xrays, protocol, 'photo_xray_mean')
            store = branch_store(early, records, xrays, protocol, arm)
            store.identity = object_hash([store.identity, sha])

            def factory(dimension, cfg, n_classes):
                model = TwoBranchMean(dimension, cfg['feature_dim'], cfg['dropout'], n_classes, use_xray=True)
                model.photo.load_state_dict(state)
                return model

            model, ds, epoch = fit_branches(store, directory, config, seed, True, device, teacher_factory=factory)
            val = store.data['validation']
            logits, ids = predict(model, ds, config, device)
            if ids != val['ids'].tolist():
                raise ValueError('Prediction order differs from paired validation cohort.')
            prob = probabilities(logits)
            metrics = classification_metrics(val['labels'], prob, classes)
            metrics['per_class_average_precision'] = {name: float(average_precision_score(val['labels'] == i, prob[:, i]))
                if np.any(val['labels'] == i) else None for i, name in enumerate(classes)}
            details[f'{arm}/{seed}'] = metrics
            rows.append({'method': arm, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
                         'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy']})
            frames[arm, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'],
                'split_group': val['groups'], 'label': val['labels'], 'prediction': prob.argmax(1)})
    a, b = [[frames[arm, seed] for seed in seeds] for arm in ARMS]
    contrast = paired_bootstrap(a, b, len(classes), config['bootstrap_repetitions'], seeds[0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', {'adapted_photo_minus_frozen_photo': contrast})
    write_json(output / 'completed.json', {'fits': len(table), 'photo_pretrain_fits': len(table),
        'release': protocol['release'], 'test_opened': False, 'runtime': protocol['runtime']})
    return summary, contrast
