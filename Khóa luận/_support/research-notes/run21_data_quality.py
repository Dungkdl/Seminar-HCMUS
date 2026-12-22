"""Run 21: independent train-only label-quality audit and group-aware weighting."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import load_records
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import clinical_input
from clindistill.research.training import dataset_for, grouped_folds, probabilities
from run7_xray_kd import teacher_targets
from run12_photo_adaptation import paired_photo_features, verified_photo_sources
from run13_balanced_clinical_kd import balanced_teacher_logits
from run14_class_aware_kd import checked_oof
from run15_mil_pooling import TwoBranchMIL, prepare_visual_study, visual_store
from run20_full_cohort import full_visual_store, cohort_summary, fit_full, evaluate
import run20_full_cohort

MODES = ('full', 'group', 'quality', 'group_quality')
OBJECTIVES = ('ce', 'bkd')
ARMS = tuple(f'{mode}_{loss}' for mode in MODES for loss in OBJECTIVES)
OOF_EPOCHS = 8
REVIEW_WEIGHT = .5


def class_normalize(weight, labels, classes):
    """Keep the total CE mass for every recorded class fixed."""
    counts = np.bincount(labels, minlength=classes)
    mass = np.bincount(labels, weights=weight, minlength=classes)
    if np.any(counts == 0) or np.any(mass <= 0) or not np.isfinite(weight).all():
        raise ValueError('Invalid class normalization.')
    return (weight * (counts/mass)[labels]).astype(np.float32)


def group_weights(labels, groups, classes):
    """Each patient/duplicate-linked group contributes equal weight within its recorded class."""
    sizes = Counter(zip(labels.tolist(), groups.tolist()))
    raw = np.asarray([1./sizes[y,g] for y,g in zip(labels,groups)], dtype=np.float32)
    return class_normalize(raw, labels, classes)


def consensus_flags(visual, clinical, labels):
    """Class-conditional confident-disagreement review candidates; never relabel."""
    classes = visual.shape[1]
    thresholds = [np.asarray([p[labels == c, c].mean() for c in range(classes)]) for p in (visual, clinical)]
    v, t = visual.argmax(1), clinical.argmax(1)
    ix = np.arange(len(labels))
    flag = ((v == t) & (v != labels)
        & (visual[ix,v] >= thresholds[0][v]) & (clinical[ix,t] >= thresholds[1][t])
        & (visual[ix,labels] < thresholds[0][labels]) & (clinical[ix,labels] < thresholds[1][labels]))
    return flag, v, thresholds


def clinical_oof(texts, demographics, labels, plan, classes, seed):
    """Fit text and demographic preprocessing separately in each held-out group fold."""
    pred = np.full((len(labels), classes), np.nan, dtype=np.float32)
    for training, heldout in plan:
        vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, max_features=12000)
        x = vectorizer.fit_transform([texts[i] for i in training])
        z = vectorizer.transform([texts[i] for i in heldout])
        scaler = StandardScaler().fit(demographics[training])
        x = hstack([x, csr_matrix(scaler.transform(demographics[training]))]).tocsr()
        z = hstack([z, csr_matrix(scaler.transform(demographics[heldout]))]).tocsr()
        model = LogisticRegression(max_iter=1000, C=1., class_weight='balanced', random_state=seed)
        model.fit(x,labels[training])
        if model.classes_.tolist() != list(range(classes)):
            raise ValueError('Clinical audit fold lacks a class.')
        pred[heldout] = model.predict_proba(z)
    if not np.isfinite(pred).all():
        raise ValueError('Clinical OOF probabilities incomplete.')
    return pred


def audit_train(study, frozen, records, prepared):
    """Use original frozen visual features and screened clinical context for independent OOF scores."""
    import json
    train = frozen.data['train']
    labels, groups = train['labels'], train['groups']
    path = Path(prepared)/'teacher_context_train.jsonl'
    release = read_json(Path(prepared)/'release.json')
    if file_hash(path) != release['file_checksums'][path.name]:
        raise ValueError('Clinical audit source checksum mismatch.')
    with path.open(encoding='utf8') as stream:
        contexts = {r['case_id']: r for r in map(json.loads, stream)}
    clinical = [clinical_input(contexts[case], ['age','gender','chief_complaint']) for case in train['ids']]
    texts = [r[0] for r in clinical]
    demographics = np.stack([r[1] for r in clinical])
    all_visual, all_clinical, proof = [], [], {}
    def factory(d,cfg,n):
        return TwoBranchMIL(d,cfg['feature_dim'],cfg['dropout'],n,'max')
    for seed in study.config['seeds']:
        plan = grouped_folds(labels,groups,study.config['folds'],seed)
        directory = study.output/'_audit_visual'/f'seed_{seed}'
        oof, sha = teacher_targets(frozen,directory,study.config,seed,study.device,
            factory,plan,min(OOF_EPOCHS,study.config['epochs']))
        vp = probabilities(oof['logits'])
        cp = clinical_oof(texts,demographics,labels,plan,len(study.classes),seed)
        all_visual.append(vp)
        all_clinical.append(cp)
        proof[str(seed)] = {'visual_oof_sha256': sha, 'clinical_source_sha256': file_hash(path),
            'folds': len(plan), 'visual_oof_accuracy': float((vp.argmax(1)==labels).mean()),
            'clinical_oof_accuracy': float((cp.argmax(1)==labels).mean())}
    visual, clinical = np.mean(all_visual,axis=0), np.mean(all_clinical,axis=0)
    flags, alt, thresholds = consensus_flags(visual,clinical,labels)
    quality = class_normalize(np.where(flags,REVIEW_WEIGHT,1.).astype(np.float32),labels,len(study.classes))
    group = group_weights(labels,groups,len(study.classes))
    combined = class_normalize(quality*group,labels,len(study.classes))
    bags = defaultdict(set)
    for r in records: bags[r['bag_signature']].add(r['single_label_index'])
    conflict = np.array([len(bags[r['bag_signature']])>1 for r in records])
    rows = []
    for c,name in enumerate(study.classes):
        selected = labels==c
        rows.append({'class': name,'cases': int(selected.sum()),'groups':len(set(groups[selected])),
            'visual_oof_accuracy':float((visual[selected].argmax(1)==c).mean()),
            'clinical_oof_accuracy':float((clinical[selected].argmax(1)==c).mean()),
            'visual_threshold':float(thresholds[0][c]),'clinical_threshold':float(thresholds[1][c]),
            'consensus_review_candidates':int((selected&flags).sum()),
            'conflicting_full_bag_visits':int((selected&conflict).sum()),
            'both_flags':int((selected&conflict&flags).sum()),
            'quality_weight_mass':float(quality[selected].sum()/quality.sum()),
            'group_weight_mass':float(group[selected].sum()/group.sum())})
    pd.DataFrame(rows).to_csv(study.output/'label_quality_by_class.csv',index=False)
    queue=[]
    for i in np.flatnonzero(flags|conflict):
        queue.append({'case_id':str(train['ids'][i]),'recorded_target':study.classes[labels[i]],
            'visual_suggested_target':study.classes[visual[i].argmax()],
            'clinical_suggested_target':study.classes[clinical[i].argmax()],
            'visual_recorded_probability':float(visual[i,labels[i]]),
            'clinical_recorded_probability':float(clinical[i,labels[i]]),
            'consensus_flag':bool(flags[i]),'conflicting_full_bag':bool(conflict[i]),
            'review_decision':'','reviewer':''})
    pd.DataFrame(queue,columns=['case_id','recorded_target','visual_suggested_target','clinical_suggested_target',
        'visual_recorded_probability','clinical_recorded_probability','consensus_flag','conflicting_full_bag',
        'review_decision','reviewer']).to_csv(study.output/'private_train_review_candidates.csv',index=False)
    write_json(study.output/'audit_proof.json',{'seeds':proof,'consensus_candidates':int(flags.sum()),
        'conflicting_bag_visits':int(conflict.sum()),'label_changes':0,'clinical_temporal_review_verified':False})
    return {'full':np.ones(len(labels),dtype=np.float32),'group':group,'quality':quality,'group_quality':combined}


def run_data_quality(run7,run12,run13,run20,prepared,features,photo_roots,images,encoder_root,output,*,image_batch=8):
    from transformers import AutoModel
    run20=Path(run20)
    study=prepare_visual_study(run7,run12,run13,prepared,features,photo_roots,images,encoder_root,output,
        'code_run21_data_quality_v1',ARMS,__file__,image_batch=image_batch,
        extra={'run20_protocol_sha256':file_hash(run20/'_inputs/run7_protocol.json'),
               'oof_epochs':OOF_EPOCHS,'review_weight':REVIEW_WEIGHT})
    old=read_json(run20/'_inputs/run7_protocol.json')
    done=read_json(run20/'completed.json')
    if (done['test_opened'] or old['config']['run_name']!='code_run20_full_cohort_v1'
            or old['experiment_source_sha256']!=file_hash(run20_full_cohort.__file__)
            or old['run13_protocol_sha256']!=study.protocol['run13_protocol_sha256']):
        raise ValueError('Attach matching Run 20.')
    records={s:load_records(prepared,s,'photo_attention') for s in ('train','validation')}
    for key in ('case_id','patient_id','split_group','bag_signature'):
        if {r[key] for r in records['train']} & {r[key] for r in records['validation']}:
            raise ValueError(f'Full cohort overlap in {key}.')
    if len(records['train'])!=done['full_train_visits']:
        raise ValueError('Full cohort changed from Run 20.')
    frozen=full_visual_store(study,study.photos,records,'frozen_audit')
    weights=audit_train(study,frozen,records['train'],prepared)
    del frozen
    source=verified_photo_sources(study.photos,prepared,photo_roots)
    write_json(study.output/'cohort_summary.json',{s:cohort_summary(records[s],study.classes) for s in records})
    base_train=study.base.data['train']
    draws=len(base_train['ids'])
    full_positions={r['case_id']:i for i,r in enumerate(records['train'])}
    paired_ix=np.asarray([full_positions[case] for case in base_train['ids']])
    available=np.zeros(len(records['train']),dtype=bool)
    available[paired_ix]=True
    rows,frames,details,proofs=[],{},{},{}
    for seed in study.config['seeds']:
        plan=grouped_folds(base_train['labels'],base_train['groups'],study.config['folds'],seed)
        mm,sha_oof=checked_oof(study.run13,'multimodal',seed,base_train,plan,len(study.classes))
        bkd,_=balanced_teacher_logits(mm,base_train['labels'])
        targets=np.zeros((len(available),len(study.classes)),dtype=np.float32)
        targets[paired_ix]=bkd
        checkpoint=study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        info=read_json(checkpoint.parent/'completed.json')
        sha=file_hash(checkpoint)
        if (sha!=info['checkpoint_sha256'] or info['identity']!=object_hash([study.previous,'adapted_photo',seed])
                or info['trainable_encoder_parameters']<=0):
            raise ValueError('Run 12 checkpoint mismatch.')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        encoder=AutoModel.from_pretrained(encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
        if encoder.config.model_type!='dinov3_vit' or encoder.config.hidden_size*2!=study.photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected photo encoder.')
        encoder.load_state_dict(state['encoder'],strict=False)
        adapted=paired_photo_features(encoder,study.photos,records,source,study.processor,study.size,
            study.device,study.precision,study.image_batch)
        del encoder
        torch.cuda.empty_cache()
        proof={'photo_sha256':sha,'multimodal_oof_sha256':sha_oof}
        proofs[str(seed)]=proof
        paired=visual_store(study,adapted,study.xrays,proof)
        full=full_visual_store(study,adapted,records,proof)
        del adapted
        if not np.array_equal(full.data['train']['labels'][paired_ix],base_train['labels']):
            raise ValueError('OOF training labels differ.')
        def factory(d,cfg,n):
            model=TwoBranchMIL(d,cfg['feature_dim'],cfg['dropout'],n,'max')
            model.photo.load_state_dict(state['photo'])
            return model
        for mode in MODES:
            for loss in OBJECTIVES:
                arm=f'{mode}_{loss}'
                model,epoch=fit_full(study,full,paired,study.output/arm/f'seed_{seed}',seed,factory,
                    targets if loss=='bkd' else None,available,weights[mode],0.,draws)
                for cohort,store,validation_rows in [('paired',paired,study.records['validation']),
                                                     ('all_photo',full,records['validation'])]:
                    ds=dataset_for(store,'validation','student','student','student_mean',seed)
                    evaluate(study,model,store,ds,validation_rows,arm,seed,epoch,cohort,rows,frames,details)
                del model
        del state,full,paired
        torch.cuda.empty_cache()
    pairs=[(f'full_{loss}',f'{mode}_{loss}') for mode in MODES[1:] for loss in OBJECTIVES]
    pairs += [(f'group_{loss}',f'group_quality_{loss}') for loss in OBJECTIVES]
    pairs += [(f'{mode}_ce',f'{mode}_bkd') for mode in MODES]
    comparisons={}
    cohorts=list(dict.fromkeys(row['cohort'] for row in rows))
    for cohort in cohorts:
        for ref,candidate in pairs:
            a,b=[[frames[cohort,arm,seed] for seed in study.config['seeds']] for arm in (ref,candidate)]
            comparisons[f'{cohort}/{candidate}_minus_{ref}']=paired_bootstrap(a,b,len(study.classes),
                study.config['bootstrap_repetitions'],study.config['seeds'][0])
    table=pd.DataFrame(rows)
    summary=table.groupby(['cohort','method'])[['macro_f1','accuracy','duplicate_weighted_macro_f1']].agg(['mean','std','count'])
    table.to_csv(study.output/'per_seed.csv',index=False)
    summary.to_csv(study.output/'mean_std.csv')
    write_json(study.output/'metrics.json',details)
    write_json(study.output/'paired_comparisons.json',comparisons)
    write_json(study.output/'input_proof.json',proofs)
    write_json(study.output/'completed.json',{'student_fits':len(ARMS)*len(study.config['seeds']),
        'visual_oof_fits':study.config['folds']*len(study.config['seeds']),'test_opened':False,
        'runtime':study.protocol['runtime'],'release':study.protocol['release']})
    return summary,comparisons
