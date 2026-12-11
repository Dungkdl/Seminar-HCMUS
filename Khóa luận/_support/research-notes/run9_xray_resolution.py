"""Compare radiograph resolution with matched two-branch CE Students."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import encode_images, resolve_image_sources
from clindistill.research.training import predict, probabilities

from run6_xray_fusion import branch_store, fit_branches, prepare_paired_inputs


def run_resolution(run7, prepared, features, images, encoder, output, *, image_batch=8):
    run7, output = Path(run7), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    config = original['config']
    if original['test_opened'] or config['run_name'] != 'code_run7_xray_kd_v1':
        raise ValueError('Attach the original validation-only Run 7 output.')
    photos, records, base_xrays, early, protocol = prepare_paired_inputs(
        prepared, features, images, encoder, output / '_inputs', config, image_batch=image_batch,
        run_name='code_run9_xray_resolution_v1', protocol_extra={
            'xray_sizes': [224, 448], 'run7_protocol_sha256': file_hash(run7 / 'run7_protocol.json'),
            'run9_sha256': file_hash(__file__)})
    for key in ('release', 'photo_cache', 'encoder', 'xray_bytes', 'max_photos', 'max_xrays', 'source',
                'experiment_sha256', 'run5_helper_sha256'):
        if protocol[key] != original[key]:
            raise ValueError(f'Run 9 input differs from Run 7: {key}.')
    if photos.metadata['request']['image_size'] != 224:
        raise ValueError('The original photo cache must use 224-pixel inputs.')
    if read_json(output / '_inputs' / 'paired_cohort.json') != read_json(run7 / 'paired_cohort.json'):
        raise ValueError('Run 9 paired cohort differs from Run 7.')
    config = protocol['config']
    classes = photos.metadata['class_names']
    paths = sorted(base_xrays)
    sources = resolve_image_sources(paths, images)
    cache_id = object_hash([protocol, 448])[:24]
    high = encode_images(paths, images, encoder, 'student', 448, image_batch,
                         output / '_inputs' / '_chunks' / cache_id, image_sources=sources,
                         workers=0, chunk_size=256)
    if high.shape != (len(paths), photos.metadata['dimensions']['student']) or not np.isfinite(high).all():
        raise ValueError('Unexpected 448-pixel X-ray descriptors.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows, frames, details = [], {}, {}
    for size, xrays in ((224, base_xrays), (448, dict(zip(paths, high)))):
        arm = f'xray_{size}'
        store = branch_store(early, records, xrays, protocol, arm)
        val = store.data['validation']
        labels = val['labels']
        for seed in config['seeds']:
            model, ds, epoch = fit_branches(store, output / arm / f'seed_{seed}', config, seed, True, device)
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
            frames[size, seed] = pd.DataFrame({'case_id': ids, 'patient_id': val['patients'],
                'split_group': val['groups'], 'label': labels, 'prediction': prob.argmax(1)})
    a, b = [[frames[size, seed] for seed in config['seeds']] for size in (224, 448)]
    contrast = paired_bootstrap(a, b, len(classes), config['bootstrap_repetitions'], config['seeds'][0])
    table = pd.DataFrame(rows)
    summary = table.groupby('method')[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    table.to_csv(output / 'per_seed.csv', index=False)
    summary.to_csv(output / 'mean_std.csv')
    write_json(output / 'metrics.json', details)
    write_json(output / 'paired_comparisons.json', {'xray_448_minus_xray_224': contrast})
    write_json(output / 'completed.json', {'fits': len(table), 'release': protocol['release'], 'test_opened': False})
    return summary, contrast
