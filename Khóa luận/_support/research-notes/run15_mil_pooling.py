"""Run 15: matched two-branch MIL pooling experiments."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.training import grouped_folds, predict, probabilities
from run5_xray import matched_store
from run6_xray_fusion import TwoBranchMean, branch_store, prepare_paired_inputs
from run10_extra_photo_data import photo_subsets
from run12_photo_adaptation import paired_photo_features
from run13_balanced_clinical_kd import balanced_teacher_logits, fit_head, paired_sources, TEMPERATURE
from run14_class_aware_kd import checked_oof
import run12_photo_adaptation
import run13_balanced_clinical_kd

POOLINGS = ('mean', 'max', 'gated', 'cross_gated')
OBJECTIVES = ('ce', 'bkd')
ARMS = tuple(f'{p}_{loss}' for p in POOLINGS for loss in OBJECTIVES)


class GatedPool(nn.Module):
    """Ilse et al. gated MIL (Eq. 9), optionally conditioned on the other modality."""
    def __init__(self, width, *, conditioned=False):
        super().__init__()
        hidden = width // 2
        self.v = nn.Linear(width, hidden)
        self.u = nn.Linear(width, hidden)
        self.score = nn.Linear(hidden, 1, bias=False)
        self.conditioned = conditioned
        if conditioned:
            self.context_v = nn.Linear(width, hidden, bias=False)
            self.context_u = nn.Linear(width, hidden, bias=False)
        # At initialization the attention calculation reproduces uniform pooling.
        nn.init.zeros_(self.score.weight)

    def forward(self, features, mask, context):
        v, u = self.v(features), self.u(features)
        if self.conditioned:
            v = v + self.context_v(context).unsqueeze(1)
            u = u + self.context_u(context).unsqueeze(1)
        scores = self.score(v.tanh() * u.sigmoid()).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(1) * mask
        weights = weights / weights.sum(1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        return (features * weights.unsqueeze(-1)).sum(1)


def masked_mean(features, mask):
    return (features * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def masked_max(features, mask):
    pooled = features.masked_fill(~mask.unsqueeze(-1), torch.finfo(features.dtype).min).max(1).values
    return torch.where(mask.any(1, keepdim=True), pooled, torch.zeros_like(pooled))


class TwoBranchMIL(TwoBranchMean):
    def __init__(self, dimension, width, dropout, classes, pooling):
        super().__init__(dimension, width, dropout, classes, use_xray=True)
        self.pooling = pooling
        if pooling in ('gated', 'cross_gated'):
            self.photo_pool = GatedPool(width, conditioned=pooling == 'cross_gated')
            self.xray_pool = GatedPool(width, conditioned=pooling == 'cross_gated')

    def pooled_features(self, visual, mask):
        features, is_xray = visual[..., :-1], visual[..., -1].bool()
        pm, xm = mask & ~is_xray, mask & is_xray
        photo, xray = self.photo(features), self.xray(features)
        if self.pooling == 'max':
            p, x = masked_max(photo, pm), masked_max(xray, xm)
        else:
            p, x = self.photo_pool(photo, pm, masked_mean(xray, xm)), self.xray_pool(xray, xm, masked_mean(photo, pm))
        return self.dropout(torch.cat((p, x), -1))


def prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
                         run_name, arms, experiment, *, image_batch=8, extra=None):
    """Reuse the identical Run 13 release, paired cohort, frozen descriptors and audited OOF teachers."""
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
        raise ValueError('Attach matching Run 13 PRO 6000 and Run 12 outputs.')
    photos, records, xrays, early, protocol = prepare_paired_inputs(prepared, features, images, encoder_root,
        output / '_inputs', prior['config'], image_batch=image_batch, run_name=run_name,
        protocol_extra={'arms': list(arms), 'temperature': TEMPERATURE, 'experiment_source_sha256': file_hash(experiment),
            'visual_helper_sha256': file_hash(__file__), 'run13_protocol_sha256': file_hash(run13 / '_inputs/run7_protocol.json'),
            **(extra or {})})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != prior[key] or protocol[key] != previous[key] or protocol[key] != original[key]:
            raise ValueError(f'Input identity differs: {key}.')
    if read_json(output / '_inputs/paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Paired cohort changed.')
    photo_subsets(photos, records, prepared, protocol['max_photos'])
    source = paired_sources(photos, records, prepared, photo_roots)
    base = branch_store(early, records, xrays, protocol, 'frozen')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    precision = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    return SimpleNamespace(run12=run12, run13=run13, previous=previous, output=output, photos=photos,
        records=records, xrays=xrays, base=base, protocol=protocol, source=source, encoder_root=encoder_root,
        image_batch=image_batch, device=device, precision=precision, config=protocol['config'],
        classes=photos.metadata['class_names'], processor=read_json(Path(encoder_root) / 'preprocessor_config.json'),
        size=photos.metadata['request']['image_size'], reference=read_json(run13 / 'metrics.json'))


def adapted_photo_and_target(study, seed):
    from transformers import AutoModel

    train = study.base.data['train']
    labels = train['labels']
    plan = grouped_folds(labels, train['groups'], study.config['folds'], seed)
    mm, mm_sha = checked_oof(study.run13, 'multimodal', seed, train, plan, len(study.classes))
    bkd, _ = balanced_teacher_logits(mm, labels)
    checkpoint = study.run12 / 'adapted_photo' / f'seed_{seed}' / 'photo_pretrain/photo.pt'
    info = read_json(checkpoint.parent / 'completed.json')
    sha = file_hash(checkpoint)
    if (sha != info['checkpoint_sha256'] or info['identity'] != object_hash([study.previous, 'adapted_photo', seed])
            or info['trainable_encoder_parameters'] <= 0):
        raise ValueError('Run 12 photo checkpoint differs.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    encoder = AutoModel.from_pretrained(study.encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
    if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != study.photos.metadata['dimensions']['student']:
        raise ValueError('Unexpected photo encoder architecture.')
    encoder.load_state_dict(state['encoder'], strict=False)
    adapted = paired_photo_features(encoder, study.photos, study.records, study.source, study.processor, study.size,
                                    study.device, study.precision, study.image_batch)
    del encoder
    torch.cuda.empty_cache()
    return adapted, state['photo'], bkd, {'photo_sha256': sha, 'multimodal_oof_sha256': mm_sha}


def visual_store(study, adapted, xrays, identity):
    early = matched_store(adapted, study.records, xrays, study.protocol, 'photo_xray_mean')
    store = branch_store(early, study.records, xrays, study.protocol, 'adapted')
    if any(store.data[s]['ids'].tolist() != study.base.data[s]['ids'].tolist() for s in ('train', 'validation')):
        raise ValueError('Student and OOF cohort mismatch.')
    store.identity = object_hash([store.identity, identity])
    return store


def evaluate_head(study, store, arm, seed, factory, bkd, rows, frames, details):
    base_identity = store.identity
    store.identity = object_hash([base_identity, arm])
    model, ds, epoch = fit_head(store, study.output / arm / f'seed_{seed}', study.config, seed, study.device,
                                factory, target=bkd if arm.endswith('_bkd') else None)
    store.identity = base_identity
    logits, ids = predict(model, ds, study.config, study.device)
    val = store.data['validation']
    if ids != val['ids'].tolist():
        raise ValueError('Validation order mismatch.')
    prob = probabilities(logits)
    metrics = classification_metrics(val['labels'], prob, study.classes)
    metrics['per_class_average_precision'] = {name: float(average_precision_score(val['labels'] == i, prob[:, i]))
        if np.any(val['labels'] == i) else None for i, name in enumerate(study.classes)}
    details[f'{arm}/{seed}'] = metrics
    rows.append({'method': arm, 'seed': seed, 'best_epoch': epoch, 'cases': len(ids),
        'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy'],
        'parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)})
    frames[arm, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'], 'split_group': val['groups'],
        'label': val['labels'], 'prediction': prob.argmax(1)})


def finish_study(study, arms, rows, frames, details, proofs, contrasts, extra=None):
    comparisons = {}
    for ref, candidate in contrasts:
        a, b = [[frames[arm, seed] for seed in study.config['seeds']] for arm in (ref, candidate)]
        comparisons[f'{candidate}_minus_{ref}'] = paired_bootstrap(a, b, len(study.classes),
            study.config['bootstrap_repetitions'], study.config['seeds'][0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(study.output / 'per_seed.csv', index=False)
    summary.to_csv(study.output / 'mean_std.csv')
    write_json(study.output / 'metrics.json', details)
    write_json(study.output / 'paired_comparisons.json', comparisons)
    write_json(study.output / 'input_proof.json', proofs)
    replicas = []
    for seed in study.config['seeds']:
        for arm, ref in [('mean_ce', 'ce'), ('mean_bkd', 'balanced_kd')]:
            old, new = study.reference[f'{ref}/{seed}'], details[f'{arm}/{seed}']
            replicas.append({'seed': seed, 'method': arm, 'run13_f1': old['macro_f1'], 'current_f1': new['macro_f1'],
                             'same_confusion_matrix': old['confusion_matrix'] == new['confusion_matrix']})
    write_json(study.output / 'run13_reproduction.json', replicas)
    bags = study.base.data['validation']
    multi = {'multi_photo': [], 'multi_xray': []}
    for start, end in zip(bags['offsets'][:-1], bags['offsets'][1:]):
        modalities = bags['student'][start:end, -1]
        multi['multi_photo'].append(int((modalities == 0).sum()) > 1)
        multi['multi_xray'].append(int((modalities == 1).sum()) > 1)
    subgroups = []
    for name, values in multi.items():
        for is_multiple in (False, True):
            mask = np.asarray(values) == is_multiple
            if not mask.any():
                continue
            for arm, seed in frames:
                selected = frames[arm, seed].loc[mask]
                subgroups.append({'subgroup': name, 'multiple': is_multiple, 'method': arm, 'seed': seed,
                                  'cases': int(mask.sum()), 'accuracy': float((selected.label == selected.prediction).mean())})
    pd.DataFrame(subgroups).to_csv(study.output / 'bag_subgroups.csv', index=False)
    write_json(study.output / 'completed.json', {'student_fits': len(arms)*len(study.config['seeds']),
        'test_opened': False, 'runtime': study.protocol['runtime'], 'release': study.protocol['release'], **(extra or {})})
    return summary, comparisons


def run_pooling(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
                                 'code_run15_mil_pooling_v1', ARMS, __file__, image_batch=image_batch)
    rows, frames, details, proofs = [], {}, {}, {}
    for seed in study.config['seeds']:
        adapted, photo, bkd, proof = adapted_photo_and_target(study, seed)
        proofs[str(seed)] = proof
        store = visual_store(study, adapted, study.xrays, proof)
        del adapted
        for pooling in POOLINGS:
            def factory(d, cfg, n):
                model = (TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True) if pooling == 'mean'
                         else TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, pooling))
                model.photo.load_state_dict(photo)
                return model
            for loss in OBJECTIVES:
                evaluate_head(study, store, f'{pooling}_{loss}', seed, factory, bkd, rows, frames, details)
    pairs = [(f'mean_{loss}', f'{pool}_{loss}') for pool in POOLINGS[1:] for loss in OBJECTIVES]
    pairs += [(f'{pool}_ce', f'{pool}_bkd') for pool in POOLINGS]
    return finish_study(study, ARMS, rows, frames, details, proofs, pairs)
