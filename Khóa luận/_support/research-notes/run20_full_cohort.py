"""Run 20: full photo-available cohort, optional radiographs and duplicate-bag weighting."""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import deterministic_paths, load_records
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import collate_visits
from clindistill.research.losses import per_case_kl
from clindistill.research.training import dataset_for, grouped_folds, predict, probabilities
from run5_xray import selected_xrays
from run12_photo_adaptation import paired_photo_features, verified_photo_sources
from run13_balanced_clinical_kd import balanced_teacher_logits, fit_head, TEMPERATURE
from run14_class_aware_kd import checked_oof
from run15_mil_pooling import TwoBranchMIL, prepare_visual_study, visual_store

MODES = ('paired', 'full', 'full_bag', 'full_dropout', 'full_bag_dropout')
OBJECTIVES = ('ce', 'bkd')
ARMS = tuple(f'{mode}_{loss}' for mode in MODES for loss in OBJECTIVES)
XRAY_DROPOUT = 0.25


def full_visual_store(study, adapted, records, identity):
    """Store all photo visits, with genuine X-ray descriptors only when available."""
    data = {}
    for split, rows in records.items():
        original = adapted.data[split]
        by_id = {case: i for i, case in enumerate(original['ids'])}
        positions, bags, lengths = [], [], []
        for row in rows:
            i = by_id[row['case_id']]
            start, end = original['offsets'][i:i+2]
            ix = original['image_indices'][start:end]
            expected = deterministic_paths(row['photo_paths'], study.protocol['max_photos'])
            if (original['image_paths'][ix].tolist() != expected
                    or original['labels'][i] != row['single_label_index']
                    or original['groups'][i] != row['split_group']
                    or original['patients'][i] != row['patient_id']):
                raise ValueError('Full photo cohort and cache metadata disagree.')
            photo = original['student'][ix]
            if row['radiograph_paths']:
                xray = np.stack([study.xrays[p] for p in selected_xrays(row)])
                vectors = np.concatenate((photo, xray), axis=0)
                tags = np.r_[np.zeros(len(photo)), np.ones(len(xray))]
            else:
                vectors, tags = photo, np.zeros(len(photo))
            bag = np.concatenate((vectors, tags[:, None].astype(vectors.dtype)), axis=1)
            bags.append(bag)
            lengths.append(len(bag))
            positions.append(i)
        data[split] = {k: original[k][positions] for k in ('ids', 'patients', 'groups', 'labels')}
        data[split].update(student=np.concatenate(bags), offsets=np.cumsum([0, *lengths]),
            image_indices=np.arange(sum(lengths)), clinical=np.empty((len(rows), 0), dtype=np.float32))
    return SimpleNamespace(data=data, identity=object_hash([study.protocol, identity, 'full']),
        metadata={'dimensions': {'student': data['train']['student'].shape[-1]}, 'class_names': study.classes})


def bag_weights(records):
    """Each recorded full pixel-bag hash contributes equal total weight; keep every label."""
    count = Counter(r['bag_signature'] for r in records)
    raw = np.asarray([1. / count[r['bag_signature']] for r in records], dtype=np.float32)
    return raw / raw.mean()


def cohort_summary(rows, classes):
    by_bag = defaultdict(list)
    for r in rows:
        by_bag[r['bag_signature']].append(r)
    weight = bag_weights(rows)
    return {'visits': len(rows), 'patients': len({r['patient_id'] for r in rows}),
        'split_groups': len({r['split_group'] for r in rows}), 'unique_full_bags': len(by_bag),
        'conflicting_full_bags': sum(len({r['single_label_index'] for r in group}) > 1 for group in by_bag.values()),
        'by_class': {c: {'cases': sum(r['single_label_index'] == i for r in rows),
            'paired': sum(r['single_label_index'] == i and bool(r['radiograph_paths']) for r in rows),
            'bag_weight_mass': float(sum(w for r, w in zip(rows, weight) if r['single_label_index'] == i)/weight.sum())}
            for i, c in enumerate(classes)}}


def epoch_draws(size, draws, seed, epochs):
    """Cycle independently shuffled visits, covering the full population before repeating."""
    rng = np.random.default_rng(seed)
    pool = np.array([], dtype=np.int64)
    for _ in range(epochs):
        while len(pool) < draws:
            pool = np.concatenate((pool, rng.permutation(size)))
        yield pool[:draws].tolist()
        pool = pool[draws:]


def fit_full(study, full, paired, directory, seed, factory, targets, available, weights, dropout, draws):
    """Same update budget and validation selection as paired controls."""
    config, device = study.config, study.device
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = factory(full.metadata['dimensions']['student']-1, config, len(study.classes)).to(device)
    train = dataset_for(full, 'train', 'student', 'student', 'student_mean', seed)
    val = dataset_for(paired, 'validation', 'student', 'student', 'student_mean', seed)
    identity = object_hash([full.identity, seed, dropout, draws, weights.tolist(),
        None if targets is None else object_hash(targets.tolist()), available.tolist()])
    checkpoint, report = directory/'best.pt', directory/'result.json'
    if report.is_file():
        info = read_json(report)
        if info['identity'] != identity or info['checkpoint_sha256'] != file_hash(checkpoint):
            raise ValueError('Full-cohort checkpoint identity mismatch.')
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        return model, info['best_epoch']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    ce_norm = float(weights.mean())
    kd_norm = float((weights * available).mean())
    if targets is not None and kd_norm <= 0:
        raise ValueError('No audited OOF Teacher coverage.')
    best, best_epoch, bad, history = -1., 0, 0, []
    seen = set()
    drawn, masked = 0, 0
    for epoch, indices in enumerate(epoch_draws(len(train), draws, seed, config['epochs'])):
        seen.update(indices)
        drawn += len(indices)
        batches = DataLoader(train, batch_size=config['batch_size'], sampler=indices, collate_fn=collate_visits,
            num_workers=0, pin_memory=device.type == 'cuda')
        model.train()
        for batch in batches:
            y = batch['labels'].to(device)
            visual, mask = batch['visual'].to(device), batch['mask'].to(device)
            ix = batch['indices'].numpy()
            if dropout:
                xray = visual[..., -1].bool() & mask
                drop = xray.any(1) & (torch.rand(len(y), device=device) < dropout)
                mask = mask & ~(drop[:, None] & xray)
                masked += int(drop.sum().item())
            optimizer.zero_grad(set_to_none=True)
            logits = model(visual, mask)['logits']
            w = torch.from_numpy(weights[ix]).to(device)
            loss = (F.cross_entropy(logits, y, reduction='none') * w).mean() / ce_norm
            if targets is not None:
                valid = torch.from_numpy(available[ix]).to(device)
                teacher = torch.from_numpy(targets[ix]).to(device)
                kd = per_case_kl(logits, teacher, TEMPERATURE)
                loss = loss + (kd*w*valid).mean()/kd_norm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        logits, ids = predict(model, val, config, device)
        if ids != paired.data['validation']['ids'].tolist():
            raise ValueError('Paired validation order changed.')
        score = classification_metrics(paired.data['validation']['labels'], probabilities(logits), study.classes)['macro_f1']
        history.append({'epoch': epoch+1, 'validation_macro_f1': score, 'unique_visits_seen': len(seen)})
        print(f'{directory.parent.name}/{directory.name} epoch={epoch+1} F1={score:.4f} seen={len(seen)}/{len(train)}', flush=True)
        if score > best:
            best, best_epoch, bad = score, epoch+1, 0
            save_checkpoint(checkpoint, model.state_dict())
        else:
            bad += 1
            if bad >= config['patience']:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(directory/'history.csv', index=False)
    write_json(report, {'identity': identity, 'checkpoint_sha256': file_hash(checkpoint), 'best_epoch': best_epoch,
        'drawn_visits': drawn, 'unique_visits_seen': len(seen), 'train_visits': len(train),
        'seen_by_class': dict(zip(study.classes, np.bincount(full.data['train']['labels'][sorted(seen)],
                                                            minlength=len(study.classes)).tolist())),
        'dropped_xray_visits': masked, 'kd_covered_visits': int(available.sum())})
    return model, best_epoch


def evaluate(study, model, store, dataset, records, arm, seed, epoch, cohort, rows, frames, details):
    logits, ids = predict(model, dataset, study.config, study.device)
    val = store.data['validation']
    if ids != val['ids'].tolist() or ids != [r['case_id'] for r in records]:
        raise ValueError('Evaluation ID order mismatch.')
    prob, labels = probabilities(logits), val['labels']
    predicted = prob.argmax(1)
    metrics = classification_metrics(labels, prob, study.classes)
    metrics['per_class_average_precision'] = {name: float(average_precision_score(labels == i, prob[:, i]))
        if np.any(labels == i) else None for i, name in enumerate(study.classes)}
    weights = bag_weights(records)
    metrics['duplicate_weighted_macro_f1'] = float(f1_score(labels, predicted, labels=np.arange(len(study.classes)),
        average='macro', zero_division=0, sample_weight=weights))
    metrics['duplicate_weighted_accuracy'] = float(accuracy_score(labels, predicted, sample_weight=weights))
    details[f'{cohort}/{arm}/{seed}'] = metrics
    rows.append({'cohort': cohort, 'method': arm, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
        'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy'],
        'duplicate_weighted_macro_f1': metrics['duplicate_weighted_macro_f1']})
    frames[cohort, arm, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'], 'split_group': val['groups'],
        'label': labels, 'prediction': predicted})
    if cohort == 'all_photo':
        photo_only = np.asarray([not r['radiograph_paths'] for r in records])
        if photo_only.any():
            metrics = classification_metrics(labels[photo_only], prob[photo_only], study.classes)
            details[f'photo_only/{arm}/{seed}'] = metrics
            rows.append({'cohort': 'photo_only', 'method': arm, 'seed': seed, 'best_epoch': epoch,
                'cases': int(photo_only.sum()), 'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy'],
                'duplicate_weighted_macro_f1': None})
            frames['photo_only', arm, seed] = frames[cohort, arm, seed].loc[photo_only].reset_index(drop=True)


def run_full_cohort(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    from transformers import AutoModel

    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
        'code_run20_full_cohort_v1', ARMS, __file__, image_batch=image_batch,
        extra={'xray_dropout': XRAY_DROPOUT, 'matched_update_budget': True, 'duplicate_weight_key': 'bag_signature'})
    records = {s: load_records(prepared, s, 'photo_attention') for s in ('train', 'validation')}
    for key in ('case_id', 'patient_id', 'split_group', 'bag_signature'):
        if {r[key] for r in records['train']} & {r[key] for r in records['validation']}:
            raise ValueError(f'Full cohort overlap in {key}.')
    if len(records['train']) == len(study.records['train']):
        raise ValueError('Expected additional photo-only training visits.')
    for split in records:
        if [r['case_id'] for r in records[split] if r['radiograph_paths']] != [r['case_id'] for r in study.records[split]]:
            raise ValueError('Full cohort does not preserve the paired subset.')
    source = verified_photo_sources(study.photos, prepared, photo_roots)
    write_json(study.output/'cohort_summary.json', {s: {'full': cohort_summary(records[s], study.classes),
        'paired': cohort_summary(study.records[s], study.classes)} for s in records})
    weights = bag_weights(records['train'])
    natural = np.ones(len(weights), dtype=np.float32)
    rows, frames, details, proofs = [], {}, {}, {}
    base_train = study.base.data['train']
    draws = len(base_train['ids'])
    full_positions = {r['case_id']: i for i, r in enumerate(records['train'])}
    paired_ix = np.asarray([full_positions[case] for case in base_train['ids']])
    available = np.zeros(len(weights), dtype=bool)
    available[paired_ix] = True
    for seed in study.config['seeds']:
        plan = grouped_folds(base_train['labels'], base_train['groups'], study.config['folds'], seed)
        mm, target_sha = checked_oof(study.run13, 'multimodal', seed, base_train, plan, len(study.classes))
        bkd, _ = balanced_teacher_logits(mm, base_train['labels'])
        targets = np.zeros((len(weights), len(study.classes)), dtype=np.float32)
        targets[paired_ix] = bkd
        checkpoint = study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        info = read_json(checkpoint.parent/'completed.json')
        sha = file_hash(checkpoint)
        if (sha != info['checkpoint_sha256'] or info['identity'] != object_hash([study.previous, 'adapted_photo', seed])
                or info['trainable_encoder_parameters'] <= 0):
            raise ValueError('Run 12 photo checkpoint differs.')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
        if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size*2 != study.photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected DINOv3 encoder.')
        encoder.load_state_dict(state['encoder'], strict=False)
        adapted = paired_photo_features(encoder, study.photos, records, source, study.processor, study.size,
            study.device, study.precision, study.image_batch)
        del encoder
        torch.cuda.empty_cache()
        proof = {'photo_sha256': sha, 'multimodal_oof_sha256': target_sha}
        proofs[str(seed)] = proof
        paired = visual_store(study, adapted, study.xrays, proof)
        full = full_visual_store(study, adapted, records, proof)
        del adapted
        if not np.array_equal(full.data['train']['labels'][paired_ix], base_train['labels']):
            raise ValueError('Full labels differ from paired OOF.')
        def factory(d, cfg, n):
            model = TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, 'max')
            model.photo.load_state_dict(state['photo'])
            return model
        base_identity = paired.identity
        for mode in MODES:
            for loss in OBJECTIVES:
                arm = f'{mode}_{loss}'
                directory = study.output/arm/f'seed_{seed}'
                if mode == 'paired':
                    paired.identity = object_hash([base_identity, arm])
                    model, paired_val, epoch = fit_head(paired, directory, study.config, seed, study.device,
                        factory, target=bkd if loss == 'bkd' else None)
                else:
                    model, epoch = fit_full(study, full, paired, directory, seed, factory,
                        targets if loss == 'bkd' else None, available, weights if 'bag' in mode else natural,
                        XRAY_DROPOUT if 'dropout' in mode else 0., draws)
                    paired_val = dataset_for(paired, 'validation', 'student', 'student', 'student_mean', seed)
                full_val = dataset_for(full, 'validation', 'student', 'student', 'student_mean', seed)
                evaluate(study, model, paired, paired_val, study.records['validation'], arm, seed, epoch,
                    'paired', rows, frames, details)
                evaluate(study, model, full, full_val, records['validation'], arm, seed, epoch,
                    'all_photo', rows, frames, details)
                del model, paired_val, full_val
        del state, full, paired
        torch.cuda.empty_cache()
    comparisons = {}
    pairs = [(f'paired_{loss}', f'{mode}_{loss}') for mode in MODES[1:] for loss in OBJECTIVES]
    pairs += [(f'full_{loss}', f'full_bag_{loss}') for loss in OBJECTIVES]
    pairs += [(f'full_{loss}', f'full_dropout_{loss}') for loss in OBJECTIVES]
    pairs += [(f'full_bag_{loss}', f'full_bag_dropout_{loss}') for loss in OBJECTIVES]
    pairs += [(f'{mode}_ce', f'{mode}_bkd') for mode in MODES]
    cohorts = list(dict.fromkeys(row['cohort'] for row in rows))
    for cohort in cohorts:
        for ref, candidate in pairs:
            a, b = [[frames[cohort, arm, seed] for seed in study.config['seeds']] for arm in (ref, candidate)]
            comparisons[f'{cohort}/{candidate}_minus_{ref}'] = paired_bootstrap(a,b,len(study.classes),
                study.config['bootstrap_repetitions'],study.config['seeds'][0])
    table = pd.DataFrame(rows)
    summary = table.groupby(['cohort','method'])[['macro_f1','accuracy','duplicate_weighted_macro_f1']].agg(['mean','std','count'])
    table.to_csv(study.output/'per_seed.csv',index=False)
    summary.to_csv(study.output/'mean_std.csv')
    write_json(study.output/'metrics.json',details)
    write_json(study.output/'paired_comparisons.json',comparisons)
    write_json(study.output/'input_proof.json',proofs)
    write_json(study.output/'completed.json',{'student_fits':len(ARMS)*len(study.config['seeds']),
        'evaluated_cohorts':cohorts,'full_train_visits':len(records['train']),'paired_train_visits':draws,
        'train_draws_per_epoch':draws,'test_opened':False,'runtime':study.protocol['runtime'],'release':study.protocol['release']})
    return summary, comparisons
