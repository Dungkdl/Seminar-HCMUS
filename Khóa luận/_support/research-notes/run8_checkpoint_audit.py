"""Audit frozen Run 7 Students on the original paired validation cohort."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.training import dataset_for, predict, probabilities

from run6_xray_fusion import TwoBranchMean, branch_store, prepare_paired_inputs
from run7_xray_kd import LOSSES
import run7_xray_kd


def score(logits, labels, classes):
    prob = probabilities(logits)
    metrics = classification_metrics(labels, prob, classes)
    matrix = np.asarray(metrics['confusion_matrix'])
    rows = []
    for i, name in enumerate(classes):
        positive = labels == i
        other = np.arange(len(classes)) != i
        margin = logits[:, i] - logits[:, other].max(axis=1)
        rows.append({'class': name, 'support': int(positive.sum()),
                     'average_precision': average_precision_score(positive, prob[:, i]),
                     'median_margin_positive': float(np.median(margin[positive])),
                     'median_margin_negative': float(np.median(margin[~positive])),
                     'predicted': int(matrix[:, i].sum()), 'true_positive': int(matrix[i, i]),
                     'precision': metrics['per_class_precision'][name],
                     'recall': metrics['per_class_recall'][name], 'f1': metrics['per_class_f1'][name]})
    return metrics, rows, logits.argmax(1)


def audit(run7, prepared, features, images, encoder, output):
    run7, output = Path(run7), Path(output)
    original = read_json(run7 / 'run7_protocol.json')
    reference = read_json(run7 / 'metrics.json')
    completed = read_json(run7 / 'completed.json')
    config = original['config']
    seeds = config['seeds']
    if (config['run_name'] != 'code_run7_xray_kd_v1' or original['test_opened']
            or completed['test_opened'] or completed['student_fits'] != len(seeds) * len(LOSSES)):
        raise ValueError('Attach the completed validation-only Run 7 output.')
    oof = {seed: read_json(run7 / '_oof' / f'seed_{seed}' / 'targets.json') for seed in seeds}
    checkpoint_dirs = {(arm, seed): run7 / arm / f'seed_{seed}' for arm in LOSSES for seed in seeds}
    results = {key: read_json(folder / 'result.json') for key, folder in checkpoint_dirs.items()}
    for key, folder in checkpoint_dirs.items():
        if file_hash(folder / 'best.pt') != results[key]['checkpoint_sha256']:
            raise ValueError(f'Run 7 checkpoint hash mismatch: {key}.')

    with TemporaryDirectory() as scratch:
        _, records, xrays, early, rebuilt = prepare_paired_inputs(prepared, features, images, encoder,
            scratch, config, image_batch=original['runtime'][-1], run_name=config['run_name'],
            protocol_extra={'student_losses': LOSSES, 'teacher': 'Run 6 two branches plus cached clinical gated residual',
                            'run7_sha256': file_hash(run7_xray_kd.__file__)})
    differences = sorted(k for k in original.keys() | rebuilt.keys()
                         if k != 'runtime' and original.get(k) != rebuilt.get(k))
    if differences:
        raise ValueError(f'Inputs differ from Run 7: {differences}. Check the exact Kaggle input versions.')
    store = branch_store(early, records, xrays, original, 'photo_xray')
    del early, xrays
    train, val = store.data['train'], store.data['validation']
    classes = store.metadata['class_names']
    labels = val['labels']
    counts = np.bincount(train['labels'], minlength=len(classes))
    if min(counts) == 0 or len(set(labels)) != len(classes):
        raise ValueError('All classes are required in train and validation.')
    # Menon et al. Eq. 9, with tau fixed at 0.5 before evaluation.
    offsets = -0.5 * np.log(counts / counts.sum())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = dataset_for(store, 'validation', 'student', 'student', 'student_mean')
    summary, per_class, frames, comparisons, oof_rows = [], [], {}, {}, []
    for seed, targets in oof.items():
        for name, count in zip(classes, counts):
            row = targets['correct_by_class'][name]
            if row['cases'] != count or not 0 <= row['correct'] <= count:
                raise ValueError(f'OOF class counts differ from Run 7 train: {seed}, {name}.')
            oof_rows.append({'seed': seed, 'class': name, **row, 'correct_rate': row['correct'] / int(count)})
    pair_base = pd.DataFrame({'case_id': val['ids'], 'patient_id': val['patients'],
                              'split_group': val['groups'], 'label': labels})
    for (arm, seed), folder in checkpoint_dirs.items():
        mode = LOSSES[arm]
        identity = object_hash([store.identity, seed, True, original['source'], 'student', None, None,
                                mode, oof[seed]['sha256'] if mode else None])
        if results[arm, seed]['identity'] != identity:
            raise ValueError(f'Run 7 checkpoint provenance mismatch: {arm}, {seed}.')
        model = TwoBranchMean(train['student'].shape[-1] - 1, config['feature_dim'], config['dropout'],
                              len(classes), use_xray=True).to(device)
        model.load_state_dict(torch.load(folder / 'best.pt', map_location='cpu', weights_only=True))
        logits, ids = predict(model, ds, config, device)
        if ids != val['ids'].tolist():
            raise ValueError('Unexpected validation visit order.')
        for rule, scores in (('original', logits), ('adjusted', logits + offsets.astype(logits.dtype))):
            metrics, rows, predictions = score(scores, labels, classes)
            if rule == 'original' and metrics['confusion_matrix'] != reference[f'{arm}/{seed}']['confusion_matrix']:
                raise ValueError(f'Run 7 predictions fail the confusion-matrix reproduction check: {arm}, {seed}.')
            summary.append({'arm': arm, 'seed': seed, 'rule': rule, 'macro_f1': metrics['macro_f1'],
                            'accuracy': metrics['accuracy']})
            per_class.extend({'arm': arm, 'seed': seed, 'rule': rule, **row} for row in rows)
            frames[arm, seed, rule] = pair_base.assign(prediction=predictions)
    for arm in LOSSES:
        comparisons[arm] = paired_bootstrap([frames[arm, s, 'original'] for s in seeds],
            [frames[arm, s, 'adjusted'] for s in seeds], len(classes), config['bootstrap_repetitions'], seeds[0])
    table = pd.DataFrame(summary)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'per_seed.csv', index=False)
    pd.DataFrame(per_class).to_csv(output / 'per_class.csv', index=False)
    pd.DataFrame(oof_rows).to_csv(output / 'teacher_oof_by_class.csv', index=False)
    write_json(output / 'comparisons.json', comparisons)
    write_json(output / 'completed.json', {'tau': 0.5, 'test_opened': False, 'checkpoint_count': len(results),
        'release': original['release'], 'original_runtime': original['runtime'], 'audit_runtime': rebuilt['runtime'],
        'original_confusion_matrices_reproduced': True})
    return table.groupby(['arm', 'rule'])[['macro_f1', 'accuracy']].mean(), pd.DataFrame(per_class)
