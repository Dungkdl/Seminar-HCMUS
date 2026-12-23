"""Run 24: weak positive supervision and class-specific multimodal evidence."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import load_records, deterministic_paths
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import collate_visits
from clindistill.research.training import dataset_for, predict, probabilities
from run5_xray import selected_xrays
from run12_photo_adaptation import paired_photo_features, verified_photo_sources
from run15_mil_pooling import TwoBranchMIL, masked_max, prepare_visual_study, visual_store
from run20_full_cohort import full_visual_store, evaluate, epoch_draws
from run22_multitarget import multi_records, verified_extra_sources, encode_selected, mixed_store, observed_loss, fit_mixed
from run23_specialists import fractional_group_weights, PhotoMaskedStudent
import run23_specialists


ARMS = ('group_multi_ce', 'group_multi_wan', 'group_multi_set_wan',
        'class_attention_ce', 'class_attention_set_wan')
WAN_WEIGHT = .5
UNKNOWN_WEIGHT = .5


def weak_positive_loss(logits, known):
    """Mean positive logistic loss plus downweighted mean unknown-label loss.

    An unrecorded target is weak negative evidence; there are no verified negatives.
    The independent sigmoid terms can reward every recorded disease simultaneously.
    """
    logits = logits.float()
    positive = known.bool()
    unknown = ~positive
    pos = (F.softplus(-logits) * positive).sum(1) / positive.sum(1).clamp_min(1)
    neg = (F.softplus(logits) * unknown).sum(1) / unknown.sum(1).clamp_min(1)
    return pos + UNKNOWN_WEIGHT * neg


def class_pool(features, mask, scorer):
    """One normalized image-attention distribution per disease and modality."""
    scores = scorer(features).masked_fill(~mask.unsqueeze(-1), torch.finfo(features.dtype).min)
    weights = scores.softmax(1) * mask.unsqueeze(-1)
    weights = weights / weights.sum(1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    return torch.einsum('bic,biw->bcw', weights, features)


class ClassEvidence(TwoBranchMIL):
    """Preserve max pooling and add a disease-specific evidence correction."""
    def __init__(self, dimension, width, dropout, classes):
        super().__init__(dimension, width, dropout, classes, 'max')
        self.photo_score = nn.Linear(width, classes, bias=False)
        self.xray_score = nn.Linear(width, classes, bias=False)
        self.evidence_weight = nn.Parameter(torch.zeros(classes, 2 * width))

    def forward(self, visual, mask):
        is_xray = visual[..., -1].bool()
        pm, xm = mask & ~is_xray, mask & is_xray
        photo = self.photo(visual[..., :-1])
        xray = self.xray(visual[..., :-1])
        base = torch.cat((masked_max(photo, pm), masked_max(xray, xm)), dim=-1)
        logits = self.head(self.dropout(base))
        evidence = torch.cat((class_pool(photo, pm, self.photo_score),
                              class_pool(xray, xm, self.xray_score)), dim=-1)
        correction = (self.dropout(evidence) * self.evidence_weight).sum(-1)
        return {'logits': logits + correction}


def fit_positive(study, mixed, paired, directory, seed, factory, known, weights, arm, draws):
    """Keep the Run 23 matched schedule while changing positive supervision."""
    cfg, device = study.config, study.device
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = factory(mixed.metadata['dimensions']['student'] - 1, cfg, len(study.classes)).to(device)
    train = dataset_for(mixed, 'train', 'student', 'student', 'student_mean', seed)
    val = dataset_for(paired, 'validation', 'student', 'student', 'student_mean', seed)
    identity = object_hash([mixed.identity, seed, arm, weights.tolist(), draws,
                            file_hash(__file__), WAN_WEIGHT, UNKNOWN_WEIGHT])
    checkpoint, report = directory / 'best.pt', directory / 'result.json'
    if report.is_file():
        info = read_json(report)
        if info['identity'] != identity or info['checkpoint_sha256'] != file_hash(checkpoint):
            raise ValueError('Partial-positive checkpoint mismatch.')
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        return model, info['best_epoch']

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    norm = float(weights.mean())
    best, best_epoch, bad, history = -1., 0, 0, []
    seen = set()
    for epoch, indices in enumerate(epoch_draws(len(train), draws, seed, cfg['epochs'])):
        seen.update(indices)
        batches = DataLoader(train, batch_size=cfg['batch_size'], sampler=indices, collate_fn=collate_visits,
                             num_workers=0, pin_memory=device.type == 'cuda')
        model.train()
        for batch in batches:
            ix = batch['indices'].numpy()
            visual, mask = batch['visual'].to(device), batch['mask'].to(device)
            positive = torch.from_numpy(known[ix]).to(device)
            w = torch.from_numpy(weights[ix]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(visual, mask)['logits']
            weak = weak_positive_loss(logits, positive)
            per_visit = weak if arm == 'group_multi_wan' else (
                observed_loss(logits, positive, 'multi_set', None) + WAN_WEIGHT * weak)
            loss = (per_visit * w).mean() / norm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        logits, ids = predict(model, val, cfg, device)
        if ids != paired.data['validation']['ids'].tolist():
            raise ValueError('Paired validation order mismatch.')
        score = classification_metrics(paired.data['validation']['labels'], probabilities(logits),
                                       study.classes)['macro_f1']
        history.append({'epoch': epoch + 1, 'validation_macro_f1': score, 'unique_visits_seen': len(seen)})
        print(f'{arm}/{seed} epoch={epoch+1} F1={score:.4f} seen={len(seen)}/{len(train)}', flush=True)
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            save_checkpoint(checkpoint, model.state_dict())
        else:
            bad += 1
            if bad >= cfg['patience']:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
    write_json(report, {'identity': identity, 'checkpoint_sha256': file_hash(checkpoint),
                        'best_epoch': best_epoch, 'unique_visits_seen': len(seen), 'draws_per_epoch': draws})
    return model, best_epoch


def run_with_assets(study, prepared, photo_roots, asset_root, temp):
    from transformers import AutoModel

    records = {s: load_records(prepared, s, 'photo_attention') for s in ('train', 'validation')}
    for key in ('case_id', 'patient_id', 'split_group', 'bag_signature'):
        if {r[key] for r in records['train']} & {r[key] for r in records['validation']}:
            raise ValueError(f'Single cohort overlap in {key}.')
    multi = multi_records(prepared, study, records)
    sources, asset_sha = verified_extra_sources(asset_root, temp, study, multi)
    photo_source = verified_photo_sources(study.photos, prepared, photo_roots)
    photo_names = {p for r in multi for p in deterministic_paths(r['photo_paths'], study.protocol['max_photos'])}
    xray_names = {p for r in multi for p in selected_xrays(r)}
    encoder = AutoModel.from_pretrained(study.encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
    if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != study.photos.metadata['dimensions']['student']:
        raise ValueError('Unexpected DINOv3 architecture.')
    multi_xrays = encode_selected(encoder, xray_names, sources, study)
    del encoder
    torch.cuda.empty_cache()

    draws = len(study.base.data['train']['ids'])
    rows, frames, details, proofs = [], {}, {}, {}
    for seed in study.config['seeds']:
        checkpoint = study.run12 / 'adapted_photo' / f'seed_{seed}' / 'photo_pretrain/photo.pt'
        info = read_json(checkpoint.parent / 'completed.json')
        sha = file_hash(checkpoint)
        if (sha != info['checkpoint_sha256'] or info['identity'] != object_hash([study.previous, 'adapted_photo', seed])
                or info['trainable_encoder_parameters'] <= 0):
            raise ValueError('Run 12 checkpoint mismatch.')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder = AutoModel.from_pretrained(study.encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
        encoder.load_state_dict(state['encoder'], strict=False)
        adapted = paired_photo_features(encoder, study.photos, records, photo_source, study.processor,
                                        study.size, study.device, study.precision, study.image_batch)
        multi_photos = encode_selected(encoder, photo_names, sources, study)
        del encoder
        torch.cuda.empty_cache()
        proof = {'photo_sha256': sha, 'extra_image_index_sha256': asset_sha}
        proofs[str(seed)] = proof
        paired = visual_store(study, adapted, study.xrays, proof)
        full = full_visual_store(study, adapted, records, proof)
        del adapted
        mixed, known = mixed_store(study, full, multi, multi_photos, multi_xrays, asset_sha)
        del multi_photos
        weights, mass = fractional_group_weights(known, mixed.data['train']['groups'])
        write_json(study.output / 'training_mass.json', {
            'single_train_visits': len(records['train']), 'extra_train_visits': len(multi),
            'mixed_train_visits': len(known), 'draws_per_epoch': draws,
            'adjusted_fractional_class_mass': dict(zip(study.classes, mass.tolist())),
            'recorded_positive_counts': dict(zip(study.classes, known.sum(0).astype(int).tolist()))})
        available = np.zeros(len(known), dtype=bool)
        prior = np.ones(len(study.classes), dtype=np.float32)
        for arm in ARMS:
            def factory(d, cfg, n):
                model = (ClassEvidence(d, cfg['feature_dim'], cfg['dropout'], n)
                         if arm.startswith('class_attention') else
                         TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, 'max'))
                model.photo.load_state_dict(state['photo'])
                return model

            directory = study.output / arm / f'seed_{seed}'
            if arm.endswith('_ce'):
                model, epoch = fit_mixed(study, mixed, paired, directory, seed, factory,
                                         None, available, known, weights, 'multi_set', prior, draws)
            else:
                model, epoch = fit_positive(study, mixed, paired, directory, seed, factory,
                                            known, weights, arm, draws)
            for cohort, store, validation in (
                    ('paired', paired, study.records['validation']),
                    ('all_photo', full, records['validation']),
                    ('paired_photo_masked', paired, study.records['validation'])):
                ds = dataset_for(store, 'validation', 'student', 'student', 'student_mean', seed)
                evaluated = PhotoMaskedStudent(model) if cohort == 'paired_photo_masked' else model
                evaluate(study, evaluated, store, ds, validation, arm, seed, epoch, cohort, rows, frames, details)
            del evaluated, model
        del full, mixed, paired, state
        torch.cuda.empty_cache()

    pairs = [(ARMS[0], arm) for arm in ARMS[1:]] + [
        ('group_multi_set_wan', 'class_attention_set_wan'),
        ('class_attention_ce', 'class_attention_set_wan')]
    comparisons = {}
    for cohort in dict.fromkeys(row['cohort'] for row in rows):
        for ref, candidate in pairs:
            a, b = [[frames[cohort, arm, seed] for seed in study.config['seeds']] for arm in (ref, candidate)]
            comparisons[f'{cohort}/{candidate}_minus_{ref}'] = paired_bootstrap(
                a, b, len(study.classes), study.config['bootstrap_repetitions'], study.config['seeds'][0])
    table = pd.DataFrame(rows)
    summary = table.groupby(['cohort', 'method'])[
        ['macro_f1', 'accuracy', 'duplicate_weighted_macro_f1']].agg(['mean', 'std', 'count'])
    table.to_csv(study.output / 'per_seed.csv', index=False)
    summary.to_csv(study.output / 'mean_std.csv')
    write_json(study.output / 'metrics.json', details)
    write_json(study.output / 'paired_comparisons.json', comparisons)
    write_json(study.output / 'input_proof.json', proofs)
    write_json(study.output / 'completed.json', {
        'student_fits': len(ARMS) * len(study.config['seeds']), 'test_opened': False,
        'runtime': study.protocol['runtime'], 'release': study.protocol['release']})
    return summary, comparisons


def run_partial_positive(run7, run12, run13, run23, prepared, features, photo_roots, images,
                         asset_root, encoder_root, output, *, image_batch=8):
    run23 = Path(run23)
    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root,
        output, 'code_run24_partial_positive_v1', ARMS, __file__, image_batch=image_batch,
        extra={'run23_protocol_sha256': file_hash(run23 / '_inputs/run7_protocol.json'),
               'extra_image_index_sha256': file_hash(Path(asset_root) / 'image_index.json'),
               'wan_weight': WAN_WEIGHT, 'unknown_weight': UNKNOWN_WEIGHT})
    previous = read_json(run23 / '_inputs/run7_protocol.json')
    completed = read_json(run23 / 'completed.json')
    if (previous['config']['run_name'] != 'code_run23_specialists_v1' or previous['test_opened']
            or completed['test_opened'] or completed['release'] != study.protocol['release']
            or previous['experiment_source_sha256'] != file_hash(run23_specialists.__file__)
            or previous['run13_protocol_sha256'] != study.protocol['run13_protocol_sha256']
            or previous['extra_image_index_sha256'] != study.protocol['extra_image_index_sha256']):
        raise ValueError('Attach matching completed Run 23 and train image bundle.')
    with tempfile.TemporaryDirectory(prefix='clindistill-positive-') as temp:
        return run_with_assets(study, prepared, photo_roots, asset_root, temp)
