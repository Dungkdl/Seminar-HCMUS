"""Run 25: transfer tooth-level DENTEX supervision to CODe X-ray evidence."""
from contextlib import nullcontext
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import deterministic_paths, load_records
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import resolve_image_sources
from clindistill.research.training import dataset_for
from prepare_run25_dentex import CLASSES, REPO, REVISION, SOURCE_FILE, SOURCE_SHA256, SIZE, pad_film
from run5_xray import selected_xrays
from run12_photo_adaptation import paired_photo_features, verified_photo_sources
from run15_mil_pooling import TwoBranchMIL, masked_max, prepare_visual_study, visual_store
from run20_full_cohort import full_visual_store, evaluate
from run22_multitarget import multi_records, verified_extra_sources, encode_selected, mixed_store, fit_mixed
from run23_specialists import fractional_group_weights, PhotoMaskedStudent
import run23_specialists


ARMS = ('group_multi_ce', 'highres_ce', 'dentex_ce', 'highres_dentex_ce')
PATCH = 16
EVIDENCE_DIM = 4 * len(CLASSES)
WINDOWS = ((1, 1), (3, 3), (5, 3))


def pixel_tensor(image, processor):
    return TF.normalize(TF.to_tensor(image.convert('RGB')), processor['image_mean'], processor['image_std'])


@torch.inference_mode()
def dense_features(encoder, images, study):
    pixels = torch.stack([pixel_tensor(image, study.processor) for image in images]).to(study.device)
    with torch.autocast(study.device.type, dtype=study.precision, enabled=study.device.type == 'cuda'):
        hidden = encoder(pixel_values=pixels).last_hidden_state.float()
    tokens = hidden[:, 1 + encoder.config.num_register_tokens:]
    grid = SIZE // PATCH
    if tokens.shape[1] != grid * grid:
        raise ValueError('Unexpected dense DINOv3 patch grid.')
    global_vectors = F.normalize(torch.cat((hidden[:, 0], tokens.mean(1)), -1), dim=-1)
    return tokens.reshape(len(images), grid, grid, -1), global_vectors


def region_features(grid, boxes):
    """Average patch tokens by their geometric intersection with each source tooth box."""
    if not boxes:
        return grid.new_empty((0, grid.shape[-1]))
    box = torch.as_tensor(boxes, device=grid.device, dtype=grid.dtype)
    xs = torch.arange(grid.shape[1], device=grid.device, dtype=grid.dtype) * PATCH
    ys = torch.arange(grid.shape[0], device=grid.device, dtype=grid.dtype) * PATCH
    wx = (torch.minimum(box[:, 2, None], xs + PATCH) - torch.maximum(box[:, 0, None], xs)).clamp_min(0)
    wy = (torch.minimum(box[:, 3, None], ys + PATCH) - torch.maximum(box[:, 1, None], ys)).clamp_min(0)
    area = wy.unsqueeze(2) * wx.unsqueeze(1)
    norm = area.sum((1, 2))
    if (norm <= 0).any():
        raise ValueError('A source tooth box has no patch overlap.')
    pooled = torch.einsum('nhw,hwd->nd', area, grid) / norm[:, None]
    return F.normalize(pooled, dim=-1)


def window_features(grid, bounds):
    """Sample normalized local descriptors inside the real image, excluding letterbox padding."""
    x1, y1, x2, y2 = bounds
    xs = (torch.arange(grid.shape[1], device=grid.device) + .5) * PATCH
    ys = (torch.arange(grid.shape[0], device=grid.device) + .5) * PATCH
    valid = ((ys[:, None] >= y1) & (ys[:, None] < y2) & (xs[None, :] >= x1) & (xs[None, :] < x2))
    # A very thin image can miss the patch centers; use intersecting patches in that case.
    if not valid.any():
        valid = ((ys[:, None] + PATCH / 2 > y1) & (ys[:, None] - PATCH / 2 < y2)
                 & (xs[None, :] + PATCH / 2 > x1) & (xs[None, :] - PATCH / 2 < x2))
    mask = valid.float()[None, None]
    tokens = grid.permute(2, 0, 1)[None] * mask
    windows = []
    for h, w in WINDOWS:
        coverage = F.avg_pool2d(mask, (h, w), stride=1)[0, 0]
        keep = coverage >= .8
        pooled = F.avg_pool2d(tokens, (h, w), stride=1)[0].permute(1, 2, 0)
        if keep.any():
            windows.append(pooled[keep] / coverage[keep].unsqueeze(-1))
    return F.normalize(torch.cat(windows), dim=-1)


def source_probe(encoder, source_root, study):
    manifest = read_json(source_root / 'manifest.json')
    if (manifest['source'] != REPO or manifest['revision'] != REVISION or manifest['source_file'] != SOURCE_FILE
            or manifest['source_sha256'] != SOURCE_SHA256 or manifest['source_split'] != 'train'
            or manifest['external_validation_or_test_opened'] or manifest['size'] != SIZE
            or tuple(manifest['classes']) != CLASSES or len(manifest['films']) != 565):
        raise ValueError('Unexpected external training release.')
    films, values, labels, groups = manifest['films'], [], [], []
    # Kaggle expands an uploaded films.zip to films/; support the original local bundle too.
    expanded = source_root / 'films'
    archive_context = nullcontext(None) if expanded.is_dir() else zipfile.ZipFile(source_root / 'films.zip')
    with archive_context as archive:
        actual = ({path.name for path in expanded.iterdir() if path.is_file()}
                  if archive is None else set(archive.namelist()))
        if actual != {r['file'] for r in films}:
            raise ValueError('External film archive differs from manifest.')
        for start in range(0, len(films), study.image_batch):
            batch = films[start:start + study.image_batch]
            images = []
            for row in batch:
                content = (expanded / row['file']).read_bytes() if archive is None else archive.read(row['file'])
                if hashlib.sha256(content).hexdigest() != row['sha256']:
                    raise ValueError('External film checksum mismatch.')
                with Image.open(io.BytesIO(content)) as image:
                    if image.size != (SIZE, SIZE):
                        raise ValueError('Unexpected external film size.')
                    images.append(image.convert('RGB'))
            dense, _ = dense_features(encoder, images, study)
            for grid, row in zip(dense, batch):
                annotations = row['annotations']
                values.append(region_features(grid, [a['box'] for a in annotations]).cpu().numpy())
                labels.extend(a['class'] for a in annotations)
                groups.extend([row['file']] * len(annotations))
    x, y, groups = np.concatenate(values), np.asarray(labels), np.asarray(groups)
    counts = np.bincount(y, minlength=len(CLASSES))
    if counts.tolist() != manifest['class_counts'] or len(y) != 2879:
        raise ValueError('External annotation counts differ from manifest.')

    def new_classifier():
        return LogisticRegression(C=10., class_weight='balanced', max_iter=500, random_state=2026)

    # Evaluate the source probe via film-grouped cross-validation inside external train.
    oof = np.full(len(y), -1, dtype=int)
    for train, hold in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(x, y, groups):
        if set(groups[train]) & set(groups[hold]):
            raise ValueError('External probe fold overlaps films.')
        oof[hold] = new_classifier().fit(x[train], y[train]).predict(x[hold])
    if (oof < 0).any():
        raise ValueError('Missing external train OOF predictions.')
    write_json(study.output / 'external_probe.json', {
        'films': len(films), 'annotated_regions': len(y), 'class_counts': dict(zip(CLASSES, counts.tolist())),
        'film_grouped_train_oof_macro_f1': float(f1_score(y, oof, average='macro')),
        'film_grouped_train_oof_per_class_f1': dict(zip(CLASSES, f1_score(y, oof, average=None).tolist())),
        'source_split': 'train', 'external_validation_or_test_opened': False})
    model = new_classifier().fit(x, y)
    if model.classes_.tolist() != list(range(len(CLASSES))):
        raise ValueError('External probe class order differs.')
    prototypes = np.stack([x[y == c].mean(0) for c in range(len(CLASSES))])
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=study.device) for a in
                 (model.coef_, model.intercept_, prototypes))


def lesion_evidence(grid, bounds, probe):
    weight, bias, prototypes = probe
    windows = window_features(grid, bounds)
    probabilities = (windows @ weight.T + bias).softmax(-1)
    similarity = windows @ F.normalize(prototypes, dim=-1).T
    scores = [stat for values in (probabilities, similarity)
              for stat in (values.max(0).values, values.topk(min(5, len(values)), dim=0).values.mean(0))]
    return torch.cat(scores)


def target_features(encoder, sources, study, probe):
    high, evidence = {}, {}
    names = sorted(sources)
    for start in range(0, len(names), study.image_batch):
        paths = names[start:start + study.image_batch]
        images, bounds = [], []
        for path in paths:
            with Image.open(sources[path]) as original:
                image, _, region = pad_film(original)
                images.append(image)
                bounds.append(region)
        dense, global_vectors = dense_features(encoder, images, study)
        vectors = torch.stack([lesion_evidence(grid, region, probe) for grid, region in zip(dense, bounds)])
        if not torch.isfinite(vectors).all() or not torch.isfinite(global_vectors).all():
            raise ValueError('Non-finite external evidence or high-resolution descriptor.')
        high.update(zip(paths, global_vectors.cpu().numpy().astype(np.float16)))
        evidence.update(zip(paths, vectors.cpu().numpy().astype(np.float16)))
    return high, evidence


def standardize_evidence(evidence, train_names):
    """Fit scale on unique CODe training radiographs; apply it to every selected film."""
    train = np.stack([evidence[name] for name in sorted(train_names)]).astype(np.float32)
    center = train.mean(0)
    scale = train.std(0).clip(min=.01)
    standardized = {name: ((value.astype(np.float32) - center) / scale).clip(-5., 5.).astype(np.float16)
                    for name, value in evidence.items()}
    return standardized, {'unique_train_radiographs': len(train), 'center': center.tolist(), 'scale': scale.tolist()}


def augmented_store(store, records, high, evidence, *, use_high, use_evidence):
    """Change X-ray descriptors by verified row order; photographs have zero evidence features."""
    if not use_high and not use_evidence:
        return store
    data = {}
    for split, source in store.data.items():
        rows = records[split]
        if [r['case_id'] for r in rows] != source['ids'].tolist():
            raise ValueError('X-ray feature augmentation cohort order mismatch.')
        original = source['student']
        dim = original.shape[-1] - 1
        width = dim + EVIDENCE_DIM + 1 if use_evidence else dim + 1
        out = np.zeros((len(original), width), dtype=original.dtype)
        out[:, :dim] = original[:, :dim]
        out[:, -1] = original[:, -1]
        for i, row in enumerate(rows):
            start, end = source['offsets'][i:i+2]
            ix = source['image_indices'][start:end]
            ix = ix[original[ix, -1].astype(bool)]
            paths = selected_xrays(row)
            if len(ix) != len(paths):
                raise ValueError('X-ray descriptor bag does not match selected paths.')
            if paths and use_high:
                out[ix, :dim] = np.stack([high[p] for p in paths])
            if paths and use_evidence:
                out[ix, dim:-1] = np.stack([evidence[p] for p in paths])
        data[split] = {**source, 'student': out}
    metadata = {**store.metadata, 'dimensions': {'student': width}}
    return SimpleNamespace(data=data, metadata=metadata,
                           identity=object_hash([store.identity, use_high, use_evidence]))


class DentexEvidence(TwoBranchMIL):
    """Original multimodal max classifier plus a radiograph-only evidence correction."""
    def __init__(self, dimension, width, dropout, classes):
        super().__init__(dimension - EVIDENCE_DIM, width, dropout, classes, 'max')
        self.evidence_head = nn.Linear(EVIDENCE_DIM, classes, bias=False)
        nn.init.zeros_(self.evidence_head.weight)

    def forward(self, visual, mask):
        base = torch.cat((visual[..., :-(EVIDENCE_DIM + 1)], visual[..., -1:]), dim=-1)
        xray = mask & visual[..., -1].bool()
        evidence = masked_max(visual[..., -(EVIDENCE_DIM + 1):-1], xray)
        return {'logits': super().forward(base, mask)['logits'] + self.evidence_head(evidence)}


def run_with_assets(study, prepared, photo_roots, images, asset_root, source_root, temp):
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
    encoder = AutoModel.from_pretrained(study.encoder_root, local_files_only=True, trust_remote_code=False)
    encoder.eval().requires_grad_(False).to(study.device)
    if (encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size * 2 != study.photos.metadata['dimensions']['student']
            or encoder.config.patch_size != PATCH):
        raise ValueError('Unexpected DINOv3 architecture.')
    multi_xrays = encode_selected(encoder, xray_names, sources, study)
    source_root = Path(source_root)
    probe = source_probe(encoder, source_root, study)
    xray_sources = resolve_image_sources(sorted(study.xrays), images)
    for name in xray_names:
        if name in xray_sources and file_hash(xray_sources[name]) != file_hash(sources[name]):
            raise ValueError('Shared X-ray path has inconsistent bytes.')
        xray_sources[name] = sources[name]
    high, evidence = target_features(encoder, xray_sources, study, probe)
    train_xrays = {p for row in records['train'] + multi for p in selected_xrays(row)}
    evidence, normalization = standardize_evidence(evidence, train_xrays)
    write_json(study.output / 'evidence_normalization.json', normalization)
    del encoder, probe
    torch.cuda.empty_cache()
    print(f'External evidence extracted for {len(evidence)} selected train/validation radiographs.', flush=True)

    mixed_records = {'train': records['train'] + multi, 'validation': records['validation']}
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
        proof = {'photo_sha256': sha, 'extra_image_index_sha256': asset_sha,
                 'external_manifest_sha256': file_hash(source_root / 'manifest.json')}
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
            'external_evidence_radiographs': len(evidence),
            'adjusted_fractional_class_mass': dict(zip(study.classes, mass.tolist()))})
        available = np.zeros(len(known), dtype=bool)
        prior = np.ones(len(study.classes), dtype=np.float32)
        for arm in ARMS:
            use_high, use_evidence = 'highres' in arm, 'dentex' in arm
            with_mixed = augmented_store(mixed, mixed_records, high, evidence,
                                         use_high=use_high, use_evidence=use_evidence)
            with_paired = augmented_store(paired, study.records, high, evidence,
                                          use_high=use_high, use_evidence=use_evidence)
            with_full = augmented_store(full, records, high, evidence,
                                        use_high=use_high, use_evidence=use_evidence)

            def factory(d, cfg, n):
                model = (DentexEvidence(d, cfg['feature_dim'], cfg['dropout'], n) if use_evidence else
                         TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, 'max'))
                model.photo.load_state_dict(state['photo'])
                return model

            model, epoch = fit_mixed(study, with_mixed, with_paired, study.output / arm / f'seed_{seed}', seed,
                                     factory, None, available, known, weights, 'multi_set', prior, draws)
            for cohort, store, validation in (
                    ('paired', with_paired, study.records['validation']),
                    ('all_photo', with_full, records['validation']),
                    ('paired_photo_masked', with_paired, study.records['validation'])):
                ds = dataset_for(store, 'validation', 'student', 'student', 'student_mean', seed)
                evaluated = PhotoMaskedStudent(model) if cohort == 'paired_photo_masked' else model
                evaluate(study, evaluated, store, ds, validation, arm, seed, epoch, cohort, rows, frames, details)
            del evaluated, ds, model, with_mixed, with_paired, with_full
        del full, mixed, paired, state
        torch.cuda.empty_cache()

    pairs = [(ARMS[0], arm) for arm in ARMS[1:]] + [('highres_ce', 'highres_dentex_ce'), ('dentex_ce', 'highres_dentex_ce')]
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
        'external_validation_or_test_opened': False, 'runtime': study.protocol['runtime'],
        'release': study.protocol['release']})
    return summary, comparisons


def run_tooth_evidence(run7, run12, run13, run23, prepared, features, photo_roots, images,
                       asset_root, source_root, encoder_root, output, *, image_batch=8):
    run23 = Path(run23)
    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root,
        output, 'code_run25_tooth_evidence_v1', ARMS, __file__, image_batch=image_batch,
        extra={'run23_protocol_sha256': file_hash(run23 / '_inputs/run7_protocol.json'),
               'extra_image_index_sha256': file_hash(Path(asset_root) / 'image_index.json'),
               'external_manifest_sha256': file_hash(Path(source_root) / 'manifest.json'),
               'external_source': REPO, 'external_revision': REVISION, 'xray_resolution': SIZE,
               'windows': [list(window) for window in WINDOWS]})
    previous = read_json(run23 / '_inputs/run7_protocol.json')
    completed = read_json(run23 / 'completed.json')
    if (previous['config']['run_name'] != 'code_run23_specialists_v1' or previous['test_opened']
            or completed['test_opened'] or completed['release'] != study.protocol['release']
            or previous['experiment_source_sha256'] != file_hash(run23_specialists.__file__)
            or previous['run13_protocol_sha256'] != study.protocol['run13_protocol_sha256']
            or previous['extra_image_index_sha256'] != study.protocol['extra_image_index_sha256']):
        raise ValueError('Attach matching completed Run 23 and train image bundle.')
    with tempfile.TemporaryDirectory(prefix='clindistill-external-') as temp:
        return run_with_assets(study, prepared, photo_roots, images, asset_root, source_root, temp)
