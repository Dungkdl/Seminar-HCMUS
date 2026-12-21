"""Run 14: class-aware reliability and decoupled long-tailed KD."""
from pathlib import Path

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
from clindistill.research.losses import reliability_weights
from clindistill.research.training import dataset_for, forward_batch, grouped_folds, loader, predict, probabilities
from run5_xray import matched_store
from run6_xray_fusion import TwoBranchMean, branch_store, prepare_paired_inputs
from run10_extra_photo_data import photo_subsets
from run12_photo_adaptation import paired_photo_features
from run13_balanced_clinical_kd import balanced_teacher_logits, fit_head, paired_sources, hashlib_array, TEMPERATURE
import run12_photo_adaptation
import run13_balanced_clinical_kd

ARMS = ('ce', 'balanced_kd', 'reliability_balanced_kd', 'class_normalized_bkd',
        'class_uniform_bkd', 'dkd', 'group_balanced_kd', 'class_normalized_group_kd')
ADJUSTMENTS = (0.25, 0.5, 1.0)


def class_reliability(raw, labels, classes, *, uniform=False):
    """Preserve within-class relative reliability. Make class mass explicit."""
    counts = np.bincount(labels, minlength=classes)
    mass = np.bincount(labels, weights=raw, minlength=classes)
    if np.any(counts == 0) or np.any(mass <= 0) or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError('Every class needs positive, finite OOF reliability; inspect teacher quality.')
    desired = np.full(classes, len(labels) / classes) if uniform else counts
    return (raw * (desired / mass)[labels]).astype(np.float32)


def checked_oof(root, kind, seed, train, plan, classes):
    directory = Path(root) / f'_oof_{kind}' / f'seed_{seed}'
    path = directory / 'targets.npz'
    info = read_json(directory / 'targets.json')
    if file_hash(path) != info['sha256']:
        raise ValueError('Run 13 OOF target checksum differs.')
    folds = np.full(len(train['ids']), -1, dtype=np.int64)
    for fold, (_, heldout) in enumerate(plan):
        folds[heldout] = fold
    with np.load(path, allow_pickle=False) as data:
        logits = data['logits'].copy()
        if (data['ids'].tolist() != train['ids'].tolist() or not np.array_equal(data['fold'], folds)
                or logits.shape != (len(folds), classes) or not np.isfinite(logits).all()
                or not np.array_equal(data['correct'], logits.argmax(1) == train['labels'])):
            raise ValueError('Run 13 OOF targets do not match grouped training cohort.')
    return logits, info['sha256']


def dkd_terms(student, teacher, labels, temperature=TEMPERATURE):
    """Target versus rest and conditional non-target KL, Zhao et al. Eq. 3/4/7."""
    s, t = student.float() / temperature, teacher.detach().float() / temperature
    mask = F.one_hot(labels, s.shape[-1]).bool()
    s_rest, t_rest = s[~mask].reshape(len(s), -1), t[~mask].reshape(len(t), -1)
    s_binary = torch.stack((s[mask], s_rest.logsumexp(-1)), -1)
    t_binary = torch.stack((t[mask], t_rest.logsumexp(-1)), -1)
    target = F.kl_div(s_binary.log_softmax(-1), t_binary.softmax(-1), reduction='none').sum(-1)
    other = F.kl_div(s_rest.log_softmax(-1), t_rest.softmax(-1), reduction='none').sum(-1)
    return target * temperature ** 2, other * temperature ** 2


def frequency_groups(labels, classes):
    counts = np.bincount(labels, minlength=classes)
    if classes < 3 or np.any(counts == 0):
        raise ValueError('Group KD requires at least three represented classes.')
    order = np.argsort(-counts, kind='stable')
    return [group.tolist() for group in np.array_split(order, 3)]


def group_kd(student, teacher, groups, temperature=TEMPERATURE):
    """Kim (CVPR 2026), Eq. 9-14, class frequency rank groups and batch rebalance."""
    s, t = student.float() / temperature, teacher.detach().float() / temperature
    sg = torch.stack([s[:, group].logsumexp(-1) for group in groups], -1)
    tg = torch.stack([t[:, group].logsumexp(-1) for group in groups], -1)
    # Scale each teacher group inversely to its total probability within this batch.
    tp = tg.softmax(-1)
    rebalanced = (tg - tp.sum(0).clamp_min(1e-12).log()).softmax(-1)
    cross = F.kl_div(sg.log_softmax(-1), rebalanced, reduction='none').sum(-1)
    within = sum(F.kl_div(s[:, group].log_softmax(-1), t[:, group].softmax(-1),
                         reduction='none').sum(-1) for group in groups)
    # Common T and overall KD weight with Run 13; equal cross/within coefficients.
    return (cross + within) * temperature ** 2


def fit_decoupled(store, directory, config, seed, device, factory, target, groups, mode, weight=None):
    """Run 13 head optimization with a decoupled per-visit objective."""
    directory.mkdir(parents=True, exist_ok=True)
    classes = store.metadata['class_names']
    seed_everything(seed)
    model = factory(store.data['train']['student'].shape[-1] - 1, config, len(classes)).to(device)
    train = dataset_for(store, 'train', 'student', model.role, 'student_mean', seed)
    val = dataset_for(store, 'validation', 'student', model.role, 'student_mean', seed)
    identity = object_hash([store.identity, seed, mode, groups, hashlib_array(target),
                            None if weight is None else hashlib_array(weight)])
    best_path, result_path = directory / 'best.pt', directory / 'result.json'
    if result_path.exists():
        result = read_json(result_path)
        if result['identity'] != identity or result['checkpoint_sha256'] != file_hash(best_path):
            raise ValueError('Run 14 decoupled checkpoint identity mismatch.')
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return model, val, result['best_epoch']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    best, best_epoch, bad, history = -1., 0, 0, []
    for epoch in range(config['epochs']):
        model.train()
        for batch in loader(train, config, shuffle=True, epoch=epoch, seed=seed, device=device):
            optimizer.zero_grad(set_to_none=True)
            logits = forward_batch(model, batch, device)['logits']
            y = batch['labels'].to(device)
            ix = batch['indices'].numpy()
            teacher = torch.from_numpy(target[ix]).to(device)
            if mode == 'dkd':
                target_kl, other_kl = dkd_terms(logits, teacher, y)
                kd = target_kl + other_kl
            else:
                kd = group_kd(logits, teacher, groups)
            if weight is not None:
                kd = kd * torch.from_numpy(weight[ix]).to(device) / float(weight.mean())
            loss = F.cross_entropy(logits, y) + kd.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        logits, ids = predict(model, val, config, device)
        if ids != store.data['validation']['ids'].tolist():
            raise ValueError('Validation alignment mismatch.')
        score = classification_metrics(store.data['validation']['labels'], probabilities(logits), classes)['macro_f1']
        history.append({'epoch': epoch+1, 'validation_macro_f1': score})
        print(f'{directory.parent.name}/{directory.name} epoch={epoch+1} F1={score:.4f}', flush=True)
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


def run_class_aware(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    from transformers import AutoModel

    run7, run12, run13, output = map(Path, (run7, run12, run13, output))
    original = read_json(run7 / 'run7_protocol.json')
    previous = read_json(run12 / '_inputs/run7_protocol.json')
    prior = read_json(run13 / '_inputs/run7_protocol.json')
    done = read_json(run13 / 'completed.json')
    if (original['test_opened'] or previous['test_opened'] or done['test_opened']
            or prior['config']['run_name'] != 'code_run13_balanced_clinical_kd_v1'
            or done['student_fits'] != 7 * len(prior['config']['seeds'])
            or prior['run13_sha256'] != file_hash(run13_balanced_clinical_kd.__file__)
            or previous['run12_sha256'] != file_hash(run12_photo_adaptation.__file__)
            or prior['run12_protocol_sha256'] != file_hash(run12 / '_inputs/run7_protocol.json')
            or prior['run7_protocol_sha256'] != file_hash(run7 / 'run7_protocol.json')):
        raise ValueError('Run 14 requires matching completed Run 13 and Run 12.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(prepared, features, images, encoder_root,
        output / '_inputs', prior['config'], image_batch=image_batch, run_name='code_run14_class_aware_kd_v1',
        protocol_extra={'arms': list(ARMS), 'temperature': TEMPERATURE, 'posthoc_tau': list(ADJUSTMENTS),
            'run13_protocol_sha256': file_hash(run13 / '_inputs/run7_protocol.json'), 'run14_sha256': file_hash(__file__)})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != prior[key] or protocol[key] != previous[key] or protocol[key] != original[key]:
            raise ValueError(f'Input identity differs: {key}')
    if read_json(output / '_inputs/paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Paired cohort changed.')
    photo_subsets(photos, records, prepared, protocol['max_photos'])
    source = paired_sources(photos, records, prepared, photo_roots)
    base = branch_store(early, records, xrays, protocol, 'frozen')
    del early
    train, val = base.data['train'], base.data['validation']
    labels, classes, config = train['labels'], photos.metadata['class_names'], protocol['config']
    groups = frequency_groups(labels, len(classes))
    log_prior = np.log(np.bincount(labels, minlength=len(classes)) / len(labels))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    precision = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    processor = read_json(Path(encoder_root) / 'preprocessor_config.json')
    size = photos.metadata['request']['image_size']
    reference = read_json(run13 / 'metrics.json')
    rows, frames, details, mass_rows, replicas, proofs = [], {}, {}, [], [], {}
    for seed in config['seeds']:
        plan = grouped_folds(labels, train['groups'], config['folds'], seed)
        visual, visual_sha = checked_oof(run13, 'visual', seed, train, plan, len(classes))
        mm, mm_sha = checked_oof(run13, 'multimodal', seed, train, plan, len(classes))
        raw = reliability_weights(torch.from_numpy(visual), torch.from_numpy(mm), torch.from_numpy(labels),
            epsilon=config['visual_support_epsilon'], gate_temperature=config['gate_temperature'])['reliability'].numpy()
        normalized = class_reliability(raw, labels, len(classes))
        uniform = class_reliability(raw, labels, len(classes), uniform=True)
        bkd, _ = balanced_teacher_logits(mm, labels)
        for i, name in enumerate(classes):
            for method, w in [('original', raw), ('class_normalized', normalized), ('class_uniform', uniform)]:
                mass_rows.append({'seed': seed, 'class': name, 'method': method, 'cases': int((labels == i).sum()),
                    'nonzero': int((w[labels == i] > 0).sum()), 'mass_fraction': float(w[labels == i].sum()/w.sum()),
                    'max_normalized_weight': float(w[labels == i].max()/w.mean())})
        checkpoint = run12 / 'adapted_photo' / f'seed_{seed}' / 'photo_pretrain/photo.pt'
        info = read_json(checkpoint.parent / 'completed.json')
        sha = file_hash(checkpoint)
        if (sha != info['checkpoint_sha256'] or info['identity'] != object_hash([previous, 'adapted_photo', seed])
                or info['trainable_encoder_parameters'] <= 0):
            raise ValueError('Run 12 adapted checkpoint differs.')
        proofs[str(seed)] = {'visual_oof_sha256': visual_sha, 'multimodal_oof_sha256': mm_sha, 'photo_sha256': sha}
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(device)
        if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected encoder architecture.')
        encoder.load_state_dict(state['encoder'], strict=False)
        adapted = paired_photo_features(encoder, photos, records, source, processor, size, device, precision, image_batch)
        del encoder
        torch.cuda.empty_cache()
        early = matched_store(adapted, records, xrays, protocol, 'photo_xray_mean')
        student = branch_store(early, records, xrays, protocol, 'adapted')
        del early, adapted
        if any(student.data[s]['ids'].tolist() != base.data[s]['ids'].tolist() for s in ('train', 'validation')):
            raise ValueError('Student and Teacher cohort mismatch.')
        base_identity = object_hash([student.identity, sha])

        def factory(d, cfg, n):
            model = TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True)
            model.photo.load_state_dict(state['photo'])
            return model

        targets = {'ce': (None, None), 'balanced_kd': (bkd, None), 'reliability_balanced_kd': (bkd, raw),
            'class_normalized_bkd': (bkd, normalized), 'class_uniform_bkd': (bkd, uniform)}
        for arm in ARMS:
            student.identity = object_hash([base_identity, arm])
            directory = output / arm / f'seed_{seed}'
            if arm in targets:
                target, weight = targets[arm]
                model, ds, epoch = fit_head(student, directory, config, seed, device, factory, target=target, weight=weight)
            else:
                model, ds, epoch = fit_decoupled(student, directory, config, seed, device, factory, mm, groups,
                    'dkd' if arm == 'dkd' else 'group', normalized if arm == 'class_normalized_group_kd' else None)
            logits, ids = predict(model, ds, config, device)
            if ids != val['ids'].tolist():
                raise ValueError('Validation order mismatch.')
            variants = [(arm, logits)]
            if arm in ('ce', 'balanced_kd'):
                variants += [(f'{arm}_logit_tau{tau:g}', logits - tau * log_prior) for tau in ADJUSTMENTS]
            for method, scores in variants:
                prob = probabilities(scores)
                metrics = classification_metrics(val['labels'], prob, classes)
                metrics['per_class_average_precision'] = {name: float(average_precision_score(val['labels'] == i, prob[:, i]))
                    if np.any(val['labels'] == i) else None for i, name in enumerate(classes)}
                details[f'{method}/{seed}'] = metrics
                if method in ('ce', 'balanced_kd', 'reliability_balanced_kd'):
                    ref = reference[f'{method}/{seed}']
                    replicas.append({'seed': seed, 'method': method, 'run13_f1': ref['macro_f1'],
                        'run14_f1': metrics['macro_f1'], 'same_confusion_matrix': metrics['confusion_matrix'] == ref['confusion_matrix']})
                rows.append({'method': method, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
                    'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy']})
                frames[method, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'], 'split_group': val['groups'],
                    'label': val['labels'], 'prediction': prob.argmax(1)})
    methods = list(dict.fromkeys(row['method'] for row in rows))
    comparisons = {}
    pairs = [('balanced_kd', a) for a in methods if a != 'balanced_kd'] + [
        ('ce', a) for a in ARMS[2:]] + [('reliability_balanced_kd', a) for a in ('class_normalized_bkd', 'class_uniform_bkd')] + [
        ('group_balanced_kd', 'class_normalized_group_kd')]
    for ref, candidate in pairs:
        a, b = [[frames[arm, seed] for seed in config['seeds']] for arm in (ref, candidate)]
        comparisons[f'{candidate}_minus_{ref}'] = paired_bootstrap(a, b, len(classes), config['bootstrap_repetitions'], config['seeds'][0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    pd.DataFrame(mass_rows).to_csv(output / 'reliability_mass.csv', index=False)
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', comparisons)
    write_json(output / 'run13_reproduction.json', replicas)
    write_json(output / 'input_proof.json', {'targets': proofs, 'groups': [[classes[i] for i in g] for g in groups]})
    write_json(output / 'completed.json', {'student_fits': len(ARMS)*len(config['seeds']), 'evaluated_methods': len(methods),
        'test_opened': False, 'runtime': protocol['runtime'], 'release': protocol['release']})
    return summary, comparisons
