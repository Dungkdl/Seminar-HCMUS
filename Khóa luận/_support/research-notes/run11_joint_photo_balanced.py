"""Factorial comparison of auxiliary photo supervision and Balanced Softmax."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import collate_visits
from clindistill.research.training import dataset_for, loader, predict, probabilities
from run6_xray_fusion import TwoBranchMean, branch_store, prepare_paired_inputs
from run10_extra_photo_data import photo_subsets
import run10_extra_photo_data


ARMS = ('paired_ce', 'paired_balanced', 'aux_paired_ce', 'aux_paired_balanced',
        'aux_all_ce', 'aux_all_balanced')
AUX_WEIGHT = 0.5


def class_offset(labels, classes, balanced, device):
    if not balanced:
        return torch.zeros(classes, device=device)
    counts = np.bincount(labels, minlength=classes)
    if min(counts) == 0:
        raise ValueError('Balanced Softmax requires every class in the training cohort.')
    return torch.as_tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)


def fit_joint(store, photos, indices, directory, config, seed, balanced, device):
    directory.mkdir(parents=True, exist_ok=True)
    classes = store.metadata['class_names']
    seed_everything(seed)
    model = TwoBranchMean(store.data['train']['student'].shape[-1] - 1, config['feature_dim'],
                          config['dropout'], len(classes), use_xray=True).to(device)
    train = dataset_for(store, 'train', 'student', model.role, 'student_mean', seed)
    val = dataset_for(store, 'validation', 'student', model.role, 'student_mean', seed)
    identity = object_hash([store.identity, seed, balanced, None if indices is None else indices.tolist()])
    best_path, result_path = directory / 'best.pt', directory / 'result.json'
    if result_path.is_file():
        result = read_json(result_path)
        if result['identity'] != identity or result['checkpoint_sha256'] != file_hash(best_path):
            raise ValueError('Run 11 checkpoint fingerprint mismatch.')
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return model, val, result['best_epoch']

    offset = class_offset(store.data['train']['labels'], len(classes), balanced, device)
    parameters = list(model.parameters())
    auxiliary = None
    if indices is not None:
        # Separate auxiliary classifier so missing X-rays cannot be a shortcut for the paired head.
        with torch.random.fork_rng(devices=[]):
            auxiliary = nn.Linear(config['feature_dim'], len(classes)).to(device)
        parameters.extend(auxiliary.parameters())
        aux_offset = class_offset(photos.data['train']['labels'][indices], len(classes), balanced, device)
        aux_dataset = dataset_for(photos, 'train', 'student', 'student', 'student_mean', seed, indices)
        aux_batches = DataLoader(aux_dataset, batch_size=min(config['batch_size'], len(indices)),
                                 drop_last=True, shuffle=True, collate_fn=collate_visits,
                                 generator=torch.Generator().manual_seed(seed))
        aux_iter = iter(aux_batches)

    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    best, best_epoch, bad, history = -1., 0, 0, []
    for epoch in range(config['epochs']):
        model.train()
        for batch in loader(train, config, shuffle=True, epoch=epoch, seed=seed, device=device):
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch['visual'].to(device), batch['mask'].to(device))['logits']
            loss = F.cross_entropy(logits + offset, batch['labels'].to(device))
            if auxiliary is not None:
                extra = next(aux_iter, None)
                if extra is None:
                    aux_iter = iter(aux_batches)
                    extra = next(aux_iter)
                pooled = model.project_mean(extra['visual'].to(device), extra['mask'].to(device), model.photo)
                aux_logits = auxiliary(pooled)
                loss = loss + AUX_WEIGHT * F.cross_entropy(aux_logits + aux_offset, extra['labels'].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        logits, ids = predict(model, val, config, device)
        if ids != store.data['validation']['ids'].tolist():
            raise ValueError('Validation visit order differs from cohort.')
        score = classification_metrics(store.data['validation']['labels'], probabilities(logits), classes)['macro_f1']
        history.append({'epoch': epoch + 1, 'validation_macro_f1': score})
        print(f'{directory.parent.name} seed={seed} epoch={epoch+1}/{config["epochs"]} val_macro_f1={score:.4f}', flush=True)
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            save_checkpoint(best_path, model.state_dict())
        else:
            bad += 1
            if bad >= config['patience']:
                break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
    write_json(result_path, {'identity': identity, 'best_epoch': best_epoch, 'checkpoint_sha256': file_hash(best_path)})
    return model, val, best_epoch


def run_joint(run7, prepared, features, images, encoder, output, *, image_batch=8):
    run7, output = Path(run7), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    if original['test_opened'] or original['config']['run_name'] != 'code_run7_xray_kd_v1':
        raise ValueError('Attach the original validation-only Run 7 output.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(
        prepared, features, images, encoder, output / '_inputs', original['config'], image_batch=image_batch,
        run_name='code_run11_joint_photo_balanced_v1', protocol_extra={
            'arms': list(ARMS), 'aux_weight': AUX_WEIGHT, 'run7_protocol_sha256': file_hash(run7 / 'run7_protocol.json'),
            'run11_sha256': file_hash(__file__), 'photo_subsets_sha256': file_hash(run10_extra_photo_data.__file__)})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != original[key]:
            raise ValueError(f'Run 11 input differs from Run 7: {key}.')
    if read_json(output / '_inputs' / 'paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Run 11 paired cohort differs from Run 7.')
    config = protocol['config']
    subsets = photo_subsets(photos, records, prepared, protocol['max_photos'])
    classes, seeds = photos.metadata['class_names'], config['seeds']
    store = branch_store(early, records, xrays, protocol, 'paired')
    del early, xrays
    base_identity = store.identity
    val, device = store.data['validation'], torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    labels = val['labels']
    rows, frames, details = [], {}, {}
    for arm in ARMS:
        indices = subsets['all_photo_init'] if arm.startswith('aux_all') else (
            subsets['paired_photo_init'] if arm.startswith('aux_paired') else None)
        store.identity = object_hash([base_identity, arm])
        for seed in seeds:
            model, ds, epoch = fit_joint(store, photos, indices, output / arm / f'seed_{seed}', config,
                                         seed, arm.endswith('balanced'), device)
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
    pairs = [('paired_ce', arm) for arm in ARMS[1:]] + [
        ('aux_paired_ce', 'aux_all_ce'), ('aux_paired_balanced', 'aux_all_balanced'),
        ('aux_paired_ce', 'aux_paired_balanced'), ('aux_all_ce', 'aux_all_balanced')]
    for reference, candidate in pairs:
        a, b = [[frames[arm, seed] for seed in seeds] for arm in (reference, candidate)]
        comparisons[f'{candidate}_minus_{reference}'] = paired_bootstrap(
            a, b, len(classes), config['bootstrap_repetitions'], seeds[0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', comparisons)
    write_json(output / 'completed.json', {'fits': len(table), 'release': protocol['release'], 'test_opened': False})
    return summary, comparisons
