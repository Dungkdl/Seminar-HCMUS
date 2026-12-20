"""Compare published balanced KD and ClinDistill reliability on the adapted photo Student."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.losses import per_case_kl, reliability_weights, weighted_kd
from clindistill.research.training import dataset_for, forward_batch, grouped_folds, loader, predict, probabilities
from run5_xray import matched_store
from run6_xray_fusion import TwoBranchMean, branch_store, fit_branches, prepare_paired_inputs
from run7_xray_kd import MultimodalTeacher, add_clinical_context, teacher_targets
from run10_extra_photo_data import photo_subsets
from run12_photo_adaptation import paired_photo_features, verified_photo_sources
import run7_xray_kd
import run12_photo_adaptation


TEMPERATURE = 2.0  # Zhang et al., BKD, section 5.2.
BETA = 0.9999
KD_WEIGHT = 1.0
ARMS = ('ce', 'visual_kd', 'multimodal_kd', 'reliability_kd', 'balanced_kd',
        'reliability_balanced_kd', 'balanced_teacher_kd')


def balanced_teacher_logits(logits, labels, temperature=TEMPERATURE, beta=BETA):
    """Zhang et al. Eq. 2 and normalized Eq. 8: q' ∝ q*(1-beta)/(1-beta**n)."""
    counts = np.bincount(labels, minlength=logits.shape[1])
    if min(counts) <= 0:
        raise ValueError('Every class must be represented in train for effective-number weights.')
    weights = (1 - beta) / (1 - beta ** counts)
    return (logits + temperature * np.log(weights)).astype(np.float32), weights


def load_original_oof(run7, seed, train, plan):
    directory = Path(run7) / '_oof' / f'seed_{seed}'
    info = read_json(directory / 'targets.json')
    path = directory / 'targets.npz'
    if file_hash(path) != info['sha256']:
        raise ValueError('Original multimodal OOF target checksum mismatch.')
    expected = np.empty(len(train['ids']), dtype=np.int64)
    for fold, (_, heldout) in enumerate(plan):
        expected[heldout] = fold
    with np.load(path, allow_pickle=False) as data:
        logits = data['logits'].copy()
        if (data['ids'].tolist() != train['ids'].tolist() or not np.array_equal(data['fold'], expected)
                or logits.shape != (len(expected), len(np.unique(train['labels']))) or not np.isfinite(logits).all()):
            raise ValueError('Original multimodal OOF alignment mismatch.')
        if not np.array_equal(data['correct'], logits.argmax(1) == train['labels']):
            raise ValueError('Original Teacher correctness differs from OOF labels.')
    return logits, info['sha256']


def fit_head(store, directory, config, seed, device, factory, *, balanced=False, indices=None,
             fixed_epochs=None, target=None, weight=None):
    """Use the Run 12 optimizer/schedule and early stopping for custom objectives."""
    directory.mkdir(parents=True, exist_ok=True)
    classes = store.metadata['class_names']
    seed_everything(seed)
    model = factory(store.data['train']['student'].shape[-1] - 1, config, len(classes)).to(device)
    train = dataset_for(store, 'train', 'student', model.role, 'student_mean', seed, indices)
    val = dataset_for(store, 'validation', 'student', model.role, 'student_mean', seed) if fixed_epochs is None else None
    identity = object_hash([store.identity, seed, balanced, None if indices is None else indices.tolist(), fixed_epochs,
        None if target is None else hashlib_array(target), None if weight is None else hashlib_array(weight)])
    best_path, result_path = directory / 'best.pt', directory / 'result.json'
    if result_path.is_file():
        result = read_json(result_path)
        if result['identity'] != identity or result['checkpoint_sha256'] != file_hash(best_path):
            raise ValueError('Run 13 checkpoint fingerprint mismatch.')
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return model, val, result['best_epoch']
    offset = torch.zeros(len(classes), device=device)
    if balanced:
        labels = store.data['train']['labels'] if indices is None else store.data['train']['labels'][indices]
        counts = np.bincount(labels, minlength=len(classes))
        if min(counts) == 0:
            raise ValueError('Balanced Teacher fold lacks a class.')
        offset = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    best, best_epoch, bad, history = -1., 0, 0, []
    epochs = config['epochs'] if fixed_epochs is None else fixed_epochs
    for epoch in range(epochs):
        model.train()
        for batch in loader(train, config, shuffle=True, epoch=epoch, seed=seed, device=device):
            optimizer.zero_grad(set_to_none=True)
            logits = forward_batch(model, batch, device)['logits']
            loss = F.cross_entropy(logits + offset, batch['labels'].to(device))
            if target is not None:
                ix = batch['indices'].numpy()
                teacher = torch.from_numpy(target[ix]).to(device)
                kd = (per_case_kl(logits, teacher, TEMPERATURE).mean() if weight is None else
                      weighted_kd(logits, teacher, torch.from_numpy(weight[ix]).to(device), float(weight.mean()), TEMPERATURE))
                loss = loss + KD_WEIGHT * kd
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        score = float(epoch + 1)
        if val is not None:
            logits, ids = predict(model, val, config, device)
            if ids != store.data['validation']['ids'].tolist():
                raise ValueError('Validation order mismatch.')
            score = classification_metrics(store.data['validation']['labels'], probabilities(logits), classes)['macro_f1']
        history.append({'epoch': epoch+1, 'validation_macro_f1': score if val is not None else None})
        print(f'{directory.parent.name}/{directory.name} seed={seed} epoch={epoch+1}/{epochs} '
              f'{"val_macro_f1=" + format(score, ".4f") if val is not None else "OOF fixed epochs"}', flush=True)
        if score > best:
            best, best_epoch, bad = score, epoch+1, 0
            save_checkpoint(best_path, model.state_dict())
        else:
            bad += 1
            if bad >= config['patience']:
                break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
    write_json(result_path, {'identity': identity, 'best_epoch': best_epoch, 'checkpoint_sha256': file_hash(best_path)})
    return model, val, best_epoch


def hashlib_array(values):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def balanced_oof(store, directory, config, seed, device, factory, plan, best_epoch):
    train = store.data['train']
    logits = np.empty((len(train['ids']), len(store.metadata['class_names'])), dtype=np.float32)
    assigned = np.zeros(len(train['ids']), dtype=bool)
    for fold, (training, heldout) in enumerate(plan):
        model, _, _ = fit_head(store, directory / f'fold_{fold}', config, seed + 1000 + fold, device, factory,
                               balanced=True, indices=training, fixed_epochs=best_epoch)
        ds = dataset_for(store, 'train', 'student', model.role, 'student_mean', seed, heldout)
        pred, ids = predict(model, ds, config, device)
        if ids != train['ids'][heldout].tolist() or assigned[heldout].any():
            raise ValueError('Balanced Teacher OOF alignment mismatch.')
        logits[heldout], assigned[heldout] = pred, True
    if not assigned.all() or not np.isfinite(logits).all():
        raise ValueError('Incomplete balanced Teacher OOF predictions.')
    return logits


def paired_sources(photos, records, prepared, roots):
    """Verify original image index identity, then read only the paired photo bytes needed for inference."""
    index = read_json(Path(prepared) / 'image_index.json')['images']
    data, identities = {}, {}
    for split, rows in records.items():
        shard = photos.data[split]
        all_names = shard['image_paths'].tolist()
        if object_hash({name: index[name] for name in all_names}) != photos.metadata['image_identities'][split]:
            raise ValueError('Photo index differs from the original feature cache.')
        positions = {case: i for i, case in enumerate(shard['ids'])}
        names = set()
        for row in rows:
            i = positions[row['case_id']]
            start, end = shard['offsets'][i:i+2]
            names.update(shard['image_paths'][shard['image_indices'][start:end]].tolist())
        data[split] = {'image_paths': np.asarray(sorted(names))}
        identities[split] = object_hash({name: index[name] for name in names})
    selected = SimpleNamespace(data=data, metadata={**photos.metadata, 'image_identities': identities})
    return verified_photo_sources(selected, prepared, roots)


def run_clinical_kd(run7, run12, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    from transformers import AutoModel

    run7, run12, output = Path(run7), Path(run12), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    previous = read_json(run12 / '_inputs' / 'run7_protocol.json')
    completed = read_json(run12 / 'completed.json')
    if (original['test_opened'] or completed['test_opened'] or previous['config']['run_name'] != 'code_run12_photo_adaptation_v1'
            or completed['fits'] != 2 * len(original['config']['seeds'])
            or previous['run7_protocol_sha256'] != file_hash(run7 / 'run7_protocol.json')
            or previous['run12_sha256'] != file_hash(run12_photo_adaptation.__file__)):
        raise ValueError('Attach the completed Run 12 matching the original Run 7.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(prepared, features, images, encoder_root,
        output / '_inputs', original['config'], image_batch=image_batch, run_name='code_run13_balanced_clinical_kd_v1',
        protocol_extra={'arms': list(ARMS), 'temperature': TEMPERATURE, 'beta': BETA, 'kd_weight': KD_WEIGHT,
            'run7_protocol_sha256': file_hash(run7 / 'run7_protocol.json'), 'run12_protocol_sha256': file_hash(run12 / '_inputs' / 'run7_protocol.json'),
            'run13_sha256': file_hash(__file__), 'run7_sha256': file_hash(run7_xray_kd.__file__)})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != original[key] or protocol[key] != previous[key]:
            raise ValueError(f'Run 13 input differs from the completed runs: {key}.')
    if read_json(output / '_inputs' / 'paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Run 13 paired cohort differs from Run 7.')
    photo_subsets(photos, records, prepared, protocol['max_photos'])
    source = paired_sources(photos, records, prepared, photo_roots)
    classes, config = photos.metadata['class_names'], protocol['config']
    seeds = config['seeds']
    teacher_store = branch_store(early, records, xrays, protocol, 'frozen_teachers')
    del early
    add_clinical_context(teacher_store, photos)
    train, val = teacher_store.data['train'], teacher_store.data['validation']
    labels = train['labels']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    precision = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    processor = read_json(Path(encoder_root) / 'preprocessor_config.json')
    size = photos.metadata['request']['image_size']
    teacher_reference = read_json(run7 / 'metrics.json')
    student_reference = read_json(run12 / 'metrics.json')
    rows, frames, details, oof_stats, reproduction = [], {}, {}, [], []

    def mm_factory(d, cfg, n):
        return MultimodalTeacher(d, cfg['feature_dim'], cfg['dropout'], n, train['clinical'].shape[-1])

    for seed in seeds:
        plan = grouped_folds(labels, train['groups'], config['folds'], seed)
        old_mm, _ = load_original_oof(run7, seed, train, plan)
        details[f'teacher_multimodal_run7/{seed}'] = teacher_reference[f'teacher_multimodal/{seed}']
        directory = output / 'teacher_visual' / f'seed_{seed}'
        visual, ds, epoch = fit_branches(teacher_store, directory, config, seed, True, device)
        logits, ids = predict(visual, ds, config, device)
        if ids != val['ids'].tolist():
            raise ValueError('Visual Teacher validation alignment mismatch.')
        details[f'teacher_visual/{seed}'] = classification_metrics(val['labels'], probabilities(logits), classes)
        visual_targets, _ = teacher_targets(teacher_store, output / '_oof_visual' / f'seed_{seed}', config,
                                            seed, device, None, plan, epoch)
        visual_logits = visual_targets['logits']
        multimodal, ds, epoch = fit_branches(teacher_store, output / 'teacher_multimodal' / f'seed_{seed}', config,
                                             seed, True, device, teacher_factory=mm_factory)
        logits, ids = predict(multimodal, ds, config, device)
        if ids != val['ids'].tolist():
            raise ValueError('Multimodal Teacher validation alignment mismatch.')
        details[f'teacher_multimodal/{seed}'] = classification_metrics(val['labels'], probabilities(logits), classes)
        mm_targets, _ = teacher_targets(teacher_store, output / '_oof_multimodal' / f'seed_{seed}', config,
                                        seed, device, mm_factory, plan, epoch)
        mm = mm_targets['logits']
        balanced, ds, epoch = fit_head(teacher_store, output / 'teacher_balanced' / f'seed_{seed}', config,
                                       seed, device, mm_factory, balanced=True)
        logits, ids = predict(balanced, ds, config, device)
        if ids != val['ids'].tolist():
            raise ValueError('Balanced Teacher validation alignment mismatch.')
        details[f'teacher_balanced/{seed}'] = classification_metrics(val['labels'], probabilities(logits), classes)
        balanced_logits = balanced_oof(teacher_store, output / '_oof_balanced' / f'seed_{seed}', config, seed,
                                       device, mm_factory, plan, epoch)
        reliability = reliability_weights(torch.from_numpy(visual_logits), torch.from_numpy(mm),
            torch.from_numpy(labels), epsilon=config['visual_support_epsilon'], gate_temperature=config['gate_temperature'])['reliability'].numpy()
        if reliability.mean() <= 1e-12:
            raise ValueError('Reliability weights collapsed.')
        bkd, class_weights = balanced_teacher_logits(mm, labels)
        for i, name in enumerate(classes):
            selected = labels == i
            oof_stats.append({'seed': seed, 'class': name, 'cases': int(selected.sum()),
                'visual_correct': int((visual_logits[selected].argmax(1) == i).sum()),
                'run7_multimodal_correct': int((old_mm[selected].argmax(1) == i).sum()),
                'multimodal_correct': int((mm[selected].argmax(1) == i).sum()),
                'balanced_correct': int((balanced_logits[selected].argmax(1) == i).sum()),
                'reliability_nonzero': int((reliability[selected] > 0).sum()),
                'normalized_reliability_mass': float(reliability[selected].sum()/reliability.sum()),
                'bkd_class_weight': float(class_weights[i])})

        checkpoint = run12 / 'adapted_photo' / f'seed_{seed}' / 'photo_pretrain' / 'photo.pt'
        info = read_json(checkpoint.parent / 'completed.json')
        sha = file_hash(checkpoint)
        if (sha != info['checkpoint_sha256'] or info['identity'] != object_hash([previous, 'adapted_photo', seed])
                or info['trainable_encoder_parameters'] <= 0):
            raise ValueError('Run 12 adapted photo checkpoint provenance mismatch.')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(device)
        if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected photo encoder architecture.')
        encoder.load_state_dict(state['encoder'], strict=False)
        adapted_photos = paired_photo_features(encoder, photos, records, source, processor, size, device, precision, image_batch)
        del encoder
        torch.cuda.empty_cache()
        early = matched_store(adapted_photos, records, xrays, protocol, 'photo_xray_mean')
        student = branch_store(early, records, xrays, protocol, 'adapted_photo')
        del early, adapted_photos
        if any(student.data[s]['ids'].tolist() != teacher_store.data[s]['ids'].tolist() for s in ('train', 'validation')):
            raise ValueError('Student and OOF Teacher visit order differs.')
        base_identity = object_hash([student.identity, sha])

        def student_factory(d, cfg, n):
            model = TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True)
            model.photo.load_state_dict(state['photo'])
            return model

        targets = {'ce': (None, None), 'visual_kd': (visual_logits, None), 'multimodal_kd': (mm, None),
            'reliability_kd': (mm, reliability), 'balanced_kd': (bkd, None),
            'reliability_balanced_kd': (bkd, reliability), 'balanced_teacher_kd': (balanced_logits, None)}
        for arm in ARMS:
            student.identity = object_hash([base_identity, arm])
            target, weight = targets[arm]
            model, ds, epoch = fit_head(student, output / arm / f'seed_{seed}', config, seed, device,
                                        student_factory, target=target, weight=weight)
            logits, ids = predict(model, ds, config, device)
            if ids != val['ids'].tolist():
                raise ValueError('Student validation alignment mismatch.')
            prob = probabilities(logits)
            metrics = classification_metrics(val['labels'], prob, classes)
            metrics['per_class_average_precision'] = {name: float(average_precision_score(val['labels'] == i, prob[:, i]))
                if np.any(val['labels'] == i) else None for i, name in enumerate(classes)}
            details[f'{arm}/{seed}'] = metrics
            if arm == 'ce':
                ref = student_reference[f'adapted_photo/{seed}']
                reproduction.append({'seed': seed, 'run12_f1': ref['macro_f1'], 'run13_f1': metrics['macro_f1'],
                    'same_confusion_matrix': metrics['confusion_matrix'] == ref['confusion_matrix']})
            rows.append({'method': arm, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
                         'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy']})
            frames[arm, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'],
                'split_group': val['groups'], 'label': val['labels'], 'prediction': prob.argmax(1)})
    comparisons = {}
    pairs = [('ce', arm) for arm in ARMS[1:]] + [('visual_kd', 'multimodal_kd'), ('multimodal_kd', 'reliability_kd'),
        ('multimodal_kd', 'balanced_kd'), ('reliability_kd', 'reliability_balanced_kd'),
        ('balanced_kd', 'reliability_balanced_kd'), ('multimodal_kd', 'balanced_teacher_kd')]
    for reference, candidate in pairs:
        a, b = [[frames[arm, seed] for seed in seeds] for arm in (reference, candidate)]
        comparisons[f'{candidate}_minus_{reference}'] = paired_bootstrap(
            a, b, len(classes), config['bootstrap_repetitions'], seeds[0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    pd.DataFrame(oof_stats).to_csv(output / 'teacher_oof_by_class.csv', index=False)
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', comparisons)
    write_json(output / 'ce_reproduction.json', reproduction)
    write_json(output / 'completed.json', {'student_fits': len(table), 'new_teacher_fits': len(seeds)*3*(1+config['folds']),
        'release': protocol['release'], 'test_opened': False, 'runtime': protocol['runtime']})
    return summary, comparisons
