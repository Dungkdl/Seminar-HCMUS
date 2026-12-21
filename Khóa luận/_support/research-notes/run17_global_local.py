"""Run 17: regional and whole-image evidence with the Run 15 Max Pooling Student."""
from pathlib import Path
from types import SimpleNamespace
import math

import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import deterministic_paths
from clindistill.research.data import adaptive_image_forward, resolve_image_sources
from run5_xray import selected_xrays
from run6_xray_fusion import TwoBranchMean
from run12_photo_adaptation import photo_descriptors
from run15_mil_pooling import (
    OBJECTIVES, TwoBranchMIL, masked_max, prepare_visual_study, adapted_photo_and_target,
    visual_store, evaluate_head, finish_study,
)
import run15_mil_pooling

REGION_FRACTION = .60
REGIONS = 4
TILE_BATCH = 32
MODES = ('mean', 'max', 'local_photo', 'local_xray', 'local_both', 'local_fused')
ARMS = tuple(f'{mode}_{loss}' for mode in MODES for loss in OBJECTIVES)


def crop_boxes(width, height):
    """Four overlapping corners covering the entire oriented original image."""
    w, h = math.ceil(width * REGION_FRACTION), math.ceil(height * REGION_FRACTION)
    return [(x, y, x+w, y+h) for y in (0, height-h) for x in (0, width-w)]


class RegionalImages(Dataset):
    def __init__(self, names, sources, size, processor):
        self.names, self.sources, self.size = names, sources, size
        self.mean, self.std = processor['image_mean'], processor['image_std']

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(self.sources[self.names[i]]) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        tiles = [ImageOps.pad(image.crop(box), (self.size, self.size), method=Image.Resampling.BILINEAR,
                              color=(0, 0, 0)) for box in crop_boxes(*image.size)]
        return torch.stack([TF.normalize(TF.to_tensor(tile), self.mean, self.std) for tile in tiles])


def regional_features(encoder, names, sources, study):
    encoder.eval().requires_grad_(False).to(study.device)
    names = sorted(names)
    dataset = RegionalImages(names, sources, study.size, study.processor)
    batches = DataLoader(dataset, batch_size=max(1, TILE_BATCH//REGIONS), shuffle=False,
                         num_workers=2 if study.device.type == 'cuda' else 0,
                         pin_memory=study.device.type == 'cuda')
    retry = {'batch_size': TILE_BATCH}
    descriptors = []
    def forward(pixels):
        with torch.inference_mode(), torch.autocast(study.device.type, dtype=study.precision,
                                                  enabled=study.device.type == 'cuda'):
            return photo_descriptors(encoder, pixels)
    for step, tiles in enumerate(batches, 1):
        flat = tiles.flatten(0, 1)
        features = adaptive_image_forward(flat, forward, device=study.device, state=retry)
        descriptors.append(features.reshape(len(tiles), REGIONS, -1).numpy().astype(np.float16))
        if step % 100 == 0 or step == len(batches):
            print(f'Regional features: {min(step*batches.batch_size, len(names))}/{len(names)} images', flush=True)
    values = np.concatenate(descriptors)
    if values.shape != (len(names), REGIONS, study.photos.metadata['dimensions']['student']) or not np.isfinite(values).all():
        raise ValueError('Invalid local descriptor dimensions or values.')
    return dict(zip(names, values))


class GlobalLocalMax(TwoBranchMean):
    """Pool whole images and local crops separately; learn a per-modality mixture."""
    def __init__(self, dimension, width, dropout, classes):
        super().__init__(dimension, width, dropout, classes, use_xray=True)
        self.photo_mix = nn.Linear(width*2, 1)
        self.xray_mix = nn.Linear(width*2, 1)
        for gate in (self.photo_mix, self.xray_mix):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.)

    @staticmethod
    def blend(projected, mask, kind, modality, mix):
        whole = masked_max(projected, mask & (kind == modality))
        regional_mask = mask & (kind == modality + 2)
        region = masked_max(projected, regional_mask)
        gate = mix(torch.cat((whole, region), -1)).sigmoid() * regional_mask.any(1, keepdim=True)
        return whole + gate * (region - whole)

    def pooled_features(self, visual, mask):
        features, kind = visual[..., :-1], visual[..., -1].long()
        photo = self.blend(self.photo(features), mask, kind, 0, self.photo_mix)
        xray = self.blend(self.xray(features), mask, kind, 1, self.xray_mix)
        return self.dropout(torch.cat((photo, xray), -1))


def expanded_store(study, global_store, photo_regions=None, xray_regions=None, *, separate_regions=False):
    """Add crop instances only to their original visit and modality; preserve global descriptors."""
    data = {}
    for split, records in study.records.items():
        source = global_store.data[split]
        bags, sizes = [], []
        for i, row in enumerate(records):
            start, end = source['offsets'][i:i+2]
            original = source['student'][start:end]
            photos = deterministic_paths(row['photo_paths'], study.protocol['max_photos'])
            xrays = selected_xrays(row)
            if (len(photos) != int((original[:, -1] == 0).sum())
                    or len(xrays) != int((original[:, -1] == 1).sum())):
                raise ValueError('Local images do not match the global bag.')
            parts = [original]
            for names, regions, modality in ((photos, photo_regions, 0), (xrays, xray_regions, 1)):
                if regions is not None:
                    vectors = np.concatenate([regions[path] for path in names], axis=0)
                    tag = np.full((len(vectors), 1), modality+2 if separate_regions else modality, dtype=vectors.dtype)
                    parts.append(np.concatenate((vectors, tag), axis=1))
            bag = np.concatenate(parts, axis=0)
            bags.append(bag)
            sizes.append(len(bag))
        data[split] = {**source, 'student': np.concatenate(bags), 'offsets': np.cumsum([0, *sizes]),
                       'image_indices': np.arange(sum(sizes))}
    identity = object_hash([global_store.identity, photo_regions is not None, xray_regions is not None, separate_regions])
    return SimpleNamespace(data=data, metadata=global_store.metadata, identity=identity)


def run_global_local(run7, run12, run13, run15, prepared, features, photo_roots, images, encoder_root, output,
                     *, image_batch=8):
    from transformers import AutoModel

    run15 = Path(run15)
    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
        'code_run17_global_local_v1', ARMS, __file__, image_batch=image_batch,
        extra={'region_count': REGIONS, 'region_fraction': REGION_FRACTION, 'tile_batch': TILE_BATCH,
               'run15_protocol_sha256': file_hash(run15/'_inputs/run7_protocol.json')})
    reference_protocol = read_json(run15/'_inputs/run7_protocol.json')
    reference_done = read_json(run15/'completed.json')
    if (reference_done['test_opened'] or reference_done['student_fits'] != 8*len(study.config['seeds'])
            or reference_protocol['config']['run_name'] != 'code_run15_mil_pooling_v1'
            or reference_protocol['experiment_source_sha256'] != file_hash(run15_mil_pooling.__file__)
            or reference_protocol['run13_protocol_sha256'] != study.protocol['run13_protocol_sha256']):
        raise ValueError('Attach matching completed Run 15.')
    xray_sources = resolve_image_sources(sorted(study.xrays), images)
    if object_hash({path: file_hash(src) for path, src in xray_sources.items()}) != study.protocol['xray_bytes']:
        raise ValueError('X-ray source differs from paired cohort.')
    encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
    if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size*2 != study.photos.metadata['dimensions']['student']:
        raise ValueError('Unexpected DINOv3 encoder.')
    xray_regions = regional_features(encoder, list(study.xrays), xray_sources, study)
    del encoder
    torch.cuda.empty_cache()
    rows, frames, details, proofs = [], {}, {}, {}
    for seed in study.config['seeds']:
        adapted, photo, bkd, proof = adapted_photo_and_target(study, seed)
        proofs[str(seed)] = proof
        store = visual_store(study, adapted, study.xrays, proof)
        del adapted
        checkpoint = study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        if file_hash(checkpoint) != proof['photo_sha256']:
            raise ValueError('Photo checkpoint changed during inference.')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        encoder = AutoModel.from_pretrained(encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
        encoder.load_state_dict(state['encoder'], strict=False)
        photo_regions = regional_features(encoder, list(study.source), study.source, study)
        del encoder, state
        torch.cuda.empty_cache()
        for mode in MODES:
            selected = store
            if mode.startswith('local'):
                selected = expanded_store(study, store,
                    photo_regions if mode in ('local_photo', 'local_both', 'local_fused') else None,
                    xray_regions if mode in ('local_xray', 'local_both', 'local_fused') else None,
                    separate_regions=mode == 'local_fused')

            def factory(d, cfg, n):
                if mode == 'local_fused':
                    model = GlobalLocalMax(d, cfg['feature_dim'], cfg['dropout'], n)
                elif mode == 'mean':
                    model = TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True)
                else:
                    model = TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, 'max')
                model.photo.load_state_dict(photo)
                return model

            for loss in OBJECTIVES:
                evaluate_head(study, selected, f'{mode}_{loss}', seed, factory, bkd, rows, frames, details)
            del selected
        del photo_regions
    pairs = [(f'max_{loss}', f'{mode}_{loss}') for mode in MODES[2:] for loss in OBJECTIVES]
    pairs += [(f'{mode}_ce', f'{mode}_bkd') for mode in MODES]
    pairs += [(f'local_photo_{loss}', f'local_both_{loss}') for loss in OBJECTIVES]
    pairs += [(f'local_both_{loss}', f'local_fused_{loss}') for loss in OBJECTIVES]
    old = read_json(run15/'metrics.json')
    replicas = []
    for seed in study.config['seeds']:
        for arm in ('max_ce', 'max_bkd'):
            before, after = old[f'{arm}/{seed}'], details[f'{arm}/{seed}']
            replicas.append({'method': arm, 'seed': seed, 'run15_f1': before['macro_f1'], 'run17_f1': after['macro_f1'],
                             'same_confusion_matrix': before['confusion_matrix'] == after['confusion_matrix']})
    write_json(study.output/'run15_reproduction.json', replicas)
    return finish_study(study, ARMS, rows, frames, details, proofs, pairs,
                        extra={'regional_photo_images': len(study.source), 'regional_xray_images': len(study.xrays)})
