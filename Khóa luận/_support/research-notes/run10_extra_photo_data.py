"""Measure the effect of extra photo-only cases on a paired Student."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import deterministic_paths, load_records
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import collate_visits
from clindistill.research.training import dataset_for, predict, probabilities

from run6_xray_fusion import TwoBranchMean, branch_store, fit_branches, prepare_paired_inputs


ARMS = ('scratch', 'paired_photo_init', 'all_photo_init')
PRETRAIN_PAIRED_EPOCHS = 10


def photo_subsets(photos, records, prepared, max_photos):
    train = photos.data['train']
    rows = {row['case_id']: row for row in load_records(prepared, 'train', 'photo_attention')}
    if set(train['ids']) != rows.keys():
        raise ValueError('Photo cache does not cover exactly the release train cohort.')
    if set(train['groups']) & set(photos.data['validation']['groups']):
        raise ValueError('Photo train and validation share split groups.')
    for i, case in enumerate(train['ids']):
        row = rows[case]
        start, end = train['offsets'][i:i+2]
        paths = train['image_paths'][train['image_indices'][start:end]].tolist()
        if (train['groups'][i] != row['split_group'] or train['patients'][i] != row['patient_id']
                or train['labels'][i] != row['single_label_index']
                or paths != deterministic_paths(row['photo_paths'], max_photos)):
            raise ValueError('Cached photo train records differ from the prepared release.')
    paired_ids = {row['case_id'] for row in records['train']}
    return {'paired_photo_init': np.flatnonzero(np.isin(train['ids'], list(paired_ids))),
            'all_photo_init': np.arange(len(train['ids']))}


def photo_initialization(photos, indices, directory, config, seed, device, batch_size, steps, protocol):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, report = directory / 'photo.pt', directory / 'completed.json'
    identity = object_hash([protocol, indices.tolist(), seed, batch_size, steps])
    if report.is_file():
        metadata = read_json(report)
        if metadata['identity'] != identity or metadata['checkpoint_sha256'] != file_hash(checkpoint):
            raise ValueError('Photo initialization checkpoint fingerprint mismatch.')
        return checkpoint

    seed_everything(seed)
    dimension = photos.metadata['dimensions']['student']
    model = TwoBranchMean(dimension, config['feature_dim'], config['dropout'],
                          len(photos.metadata['class_names']), use_xray=False).to(device)
    dataset = dataset_for(photos, 'train', 'student', 'student', 'student_mean', seed, indices)
    batches = DataLoader(dataset, batch_size=batch_size, drop_last=True, shuffle=True,
                         generator=torch.Generator().manual_seed(seed), collate_fn=collate_visits)
    optimizer = torch.optim.AdamW([*model.photo.parameters(), *model.head.parameters()],
                                  lr=config['learning_rate'], weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    batches_iter = iter(batches)
    seen = Counter()
    for _ in range(steps):
        batch = next(batches_iter, None)
        if batch is None:
            batches_iter = iter(batches)
            batch = next(batches_iter)
        visual = batch['visual'].to(device)
        visual = F.pad(visual, (0, 1))  # All instances are photos.
        optimizer.zero_grad(set_to_none=True)
        logits = model(visual, batch['mask'].to(device))['logits']
        F.cross_entropy(logits, batch['labels'].to(device)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        seen.update(batch['labels'].tolist())
    save_checkpoint(checkpoint, model.photo.state_dict())
    write_json(report, {'identity': identity, 'checkpoint_sha256': file_hash(checkpoint),
                        'steps': steps, 'examples_seen_by_class': {
                            name: seen[i] for i, name in enumerate(photos.metadata['class_names'])}})
    return checkpoint


def run_extra_photos(run7, prepared, features, images, encoder, output, *, image_batch=8):
    run7, output = Path(run7), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    config = original['config']
    if original['test_opened'] or config['run_name'] != 'code_run7_xray_kd_v1':
        raise ValueError('Attach the original validation-only Run 7 output.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(
        prepared, features, images, encoder, output / '_inputs', config, image_batch=image_batch,
        run_name='code_run10_extra_photo_data_v1', protocol_extra={
            'arms': list(ARMS), 'pretrain_paired_epochs': PRETRAIN_PAIRED_EPOCHS,
            'run7_protocol_sha256': file_hash(run7 / 'run7_protocol.json'), 'run10_sha256': file_hash(__file__)})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != original[key]:
            raise ValueError(f'Run 10 input differs from Run 7: {key}.')
    if read_json(output / '_inputs' / 'paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Run 10 paired cohort differs from Run 7.')
    config = protocol['config']
    classes, seeds = photos.metadata['class_names'], config['seeds']
    subsets = photo_subsets(photos, records, prepared, protocol['max_photos'])
    paired_count = len(subsets['paired_photo_init'])
    if paired_count == len(subsets['all_photo_init']):
        raise ValueError('No additional photo-only cases are available.')
    batch_size = min(config['batch_size'], paired_count)
    steps = PRETRAIN_PAIRED_EPOCHS * (paired_count // batch_size)
    write_json(output / 'photo_pretrain_cohorts.json', {'steps_per_fit': steps, 'batch_size': batch_size,
        'cohorts': {arm: {'cases': len(ix), 'per_class': dict(zip(classes,
            np.bincount(photos.data['train']['labels'][ix], minlength=len(classes)).tolist()))}
                    for arm, ix in subsets.items()}})
    store = branch_store(early, records, xrays, protocol, 'paired')
    del early, xrays
    base_identity = store.identity
    val = store.data['validation']
    labels = val['labels']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows, frames, details = [], {}, {}
    for arm in ARMS:
        for seed in seeds:
            directory = output / arm / f'seed_{seed}'
            factory, init_sha = None, None
            if arm in subsets:
                checkpoint = photo_initialization(photos, subsets[arm], directory / 'photo_initialization',
                                                 config, seed, device, batch_size, steps, protocol)
                init_sha = file_hash(checkpoint)

                def factory(dimension, cfg, n_classes):
                    model = TwoBranchMean(dimension, cfg['feature_dim'], cfg['dropout'], n_classes, use_xray=True)
                    model.photo.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
                    return model

            store.identity = object_hash([base_identity, arm, init_sha])
            model, ds, epoch = fit_branches(store, directory, config, seed, True, device, teacher_factory=factory)
            logits, ids = predict(model, ds, config, device)
            if ids != val['ids'].tolist():
                raise ValueError('Prediction order differs from paired validation cohort.')
            prob = probabilities(logits)
            metrics = classification_metrics(labels, prob, classes)
            metrics['per_class_average_precision'] = {
                name: float(average_precision_score(labels == i, prob[:, i])) if np.any(labels == i) else None
                for i, name in enumerate(classes)}
            details[f'{arm}/{seed}'] = metrics
            rows.append({'method': arm, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
                         'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy']})
            frames[arm, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'],
                'split_group': val['groups'], 'label': labels, 'prediction': prob.argmax(1)})
    comparisons = {}
    for reference, candidate in (('scratch', 'paired_photo_init'), ('scratch', 'all_photo_init'),
                                 ('paired_photo_init', 'all_photo_init')):
        a, b = [[frames[arm, seed] for seed in seeds] for arm in (reference, candidate)]
        comparisons[f'{candidate}_minus_{reference}'] = paired_bootstrap(
            a, b, len(classes), config['bootstrap_repetitions'], seeds[0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', comparisons)
    write_json(output / 'completed.json', {'student_fits': len(table), 'photo_fits': len(subsets) * len(seeds),
        'pretrain_steps_per_fit': steps, 'release': protocol['release'], 'test_opened': False})
    return summary, comparisons
