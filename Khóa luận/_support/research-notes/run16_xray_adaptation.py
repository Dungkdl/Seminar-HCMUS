"""Run 16: controlled X-ray domain adaptation with a fixed adapted photograph encoder."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from clindistill.artifacts import file_hash, object_hash
from clindistill.research.data import resolve_image_sources
from run5_xray import selected_xrays
from run6_xray_fusion import TwoBranchMean
from run12_photo_adaptation import RawPhotoVisits, photo_pretrain, paired_photo_features, PRETRAIN_EPOCHS
from run15_mil_pooling import (
    OBJECTIVES, prepare_visual_study, adapted_photo_and_target, visual_store, evaluate_head, finish_study,
)

STAGES = ('mean', 'frozen_xray_init', 'adapted_xray_init')
ARMS = tuple(f'{stage}_{loss}' for stage in STAGES for loss in OBJECTIVES)


def raw_xray_store(study, image_root):
    """Make a raw X-ray visit bag with precisely the original selected films."""
    names = sorted(study.xrays)
    sources = resolve_image_sources(names, image_root)
    if object_hash({p: file_hash(sources[p]) for p in names}) != study.protocol['xray_bytes']:
        raise ValueError('Raw X-ray bytes differ from the Run 13 cohort.')
    data = {}
    for split, rows in study.records.items():
        paths = [selected_xrays(row) for row in rows]
        unique = sorted({p for bag in paths for p in bag})
        by_name = {p: i for i, p in enumerate(unique)}
        original = study.base.data[split]
        if original['ids'].tolist() != [row['case_id'] for row in rows]:
            raise ValueError('X-ray visit alignment changed.')
        data[split] = {'ids': original['ids'], 'labels': original['labels'], 'image_paths': np.asarray(unique),
            'image_indices': np.asarray([by_name[p] for bag in paths for p in bag]),
            'offsets': np.cumsum([0, *map(len, paths)]), 'student': np.stack([study.xrays[p] for p in unique])}
    store = SimpleNamespace(data=data, metadata=study.photos.metadata)
    return store, sources


def run_xray_adaptation(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output, *, image_batch=8):
    from transformers import AutoModel

    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
        'code_run16_xray_adaptation_v1', ARMS, __file__, image_batch=image_batch,
        extra={'xray_pretrain_epochs': PRETRAIN_EPOCHS, 'pretrain_only_train': True, 'xray_pretrain_helper_sha256':
               file_hash(Path(__file__).with_name('run12_photo_adaptation.py'))})
    raw, sources = raw_xray_store(study, images)
    raw_train = RawPhotoVisits(raw.data['train'], sources, study.processor, study.size)
    rows, frames, details, proofs = [], {}, {}, {}
    for seed in study.config['seeds']:
        adapted, photo, bkd, proof = adapted_photo_and_target(study, seed)
        proofs[str(seed)] = {**proof, 'xray_pretrain': {}}
        for stage in STAGES:
            xray_projection = None
            xrays = study.xrays
            identity = dict(proof)
            if stage != 'mean':
                encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
                if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size*2 != raw.metadata['dimensions']['student']:
                    raise ValueError('Unexpected X-ray encoder architecture.')
                directory = study.output / stage / f'seed_{seed}' / 'xray_pretrain'
                update_encoder = stage == 'adapted_xray_init'
                xray_projection, sha = photo_pretrain(encoder, raw, raw_train, directory, study.config, seed,
                    update_encoder, study.device, study.precision, object_hash([study.protocol, stage, seed]))
                identity['xray_pretrain_sha256'] = sha
                proofs[str(seed)]['xray_pretrain'][stage] = sha
                if update_encoder:
                    encoded = paired_photo_features(encoder, raw, study.records, sources, study.processor, study.size,
                        study.device, study.precision, study.image_batch)
                    xrays = {name: value for data in encoded.data.values()
                             for name, value in zip(data['image_paths'], data['student'])}
                    if set(xrays) != set(study.xrays):
                        raise ValueError('Adapted X-ray descriptors differ in coverage.')
                del encoder
                torch.cuda.empty_cache()
            store = visual_store(study, adapted, xrays, identity)

            def factory(d, cfg, n):
                model = TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True)
                model.photo.load_state_dict(photo)
                if xray_projection is not None:
                    model.xray.load_state_dict(xray_projection)
                return model

            for loss in OBJECTIVES:
                evaluate_head(study, store, f'{stage}_{loss}', seed, factory, bkd, rows, frames, details)
        del adapted
    pairs = [(f'mean_{loss}', f'{stage}_{loss}') for stage in STAGES[1:] for loss in OBJECTIVES]
    pairs += [(f'frozen_xray_init_{loss}', f'adapted_xray_init_{loss}') for loss in OBJECTIVES]
    pairs += [(f'{stage}_ce', f'{stage}_bkd') for stage in STAGES]
    return finish_study(study, ARMS, rows, frames, details, proofs, pairs,
                        extra={'xray_pretrain_fits': 2*len(study.config['seeds'])})
