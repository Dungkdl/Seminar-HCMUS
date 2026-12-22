"""Run 22: use genuinely co-occurring recorded targets as weak single-target supervision."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json
import tempfile
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash,object_hash,read_json,write_json
from clindistill.data import deterministic_paths,load_records
from clindistill.engine import save_checkpoint,seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import FrozenImageDataset,adaptive_image_forward,collate_visits
from clindistill.research.losses import per_case_kl
from clindistill.research.training import dataset_for,grouped_folds,predict,probabilities
from run5_xray import selected_xrays
from run12_photo_adaptation import paired_photo_features,verified_photo_sources,photo_descriptors
from run13_balanced_clinical_kd import balanced_teacher_logits,TEMPERATURE
from run14_class_aware_kd import checked_oof
from run15_mil_pooling import TwoBranchMIL,prepare_visual_study,visual_store
from run20_full_cohort import full_visual_store,bag_weights,epoch_draws,fit_full,evaluate,cohort_summary
import run20_full_cohort

MODES=('full','multi_set','multi_uniform','multi_tail','multi_bag')
OBJECTIVES=('ce','bkd')
ARMS=tuple(f'{mode}_{loss}' for mode in MODES for loss in OBJECTIVES)


def multi_records(prepared,study,records):
    path=Path(prepared)/'student_multilabel_candidate_train.jsonl'
    release=read_json(Path(prepared)/'release.json')
    if file_hash(path)!=release['file_checksums'][path.name]:
        raise ValueError('Multi-target train manifest checksum mismatch.')
    with path.open(encoding='utf8') as stream:
        rows=sorted((r for r in map(json.loads,stream) if r['photo_paths'] and len(r['target_labels'])>1),key=lambda r:r['case_id'])
    for r in rows:
        expected=[int(c in r['target_labels']) for c in study.classes]
        if r['split']!='train' or r['labels_multihot']!=expected or sum(expected)<2:
            raise ValueError('Invalid recorded multi-target row.')
    if not rows or len({r['case_id'] for r in rows})!=len(rows):
        raise ValueError('Multi-target cohort empty or duplicate IDs.')
    if {r['case_id'] for r in rows}&{r['case_id'] for r in records['train']}:
        raise ValueError('Multi-target cohort overlaps single-target visits.')
    for key in ('case_id','patient_id','split_group','bag_signature'):
        if {r[key] for r in rows}&{r[key] for r in records['validation']}:
            raise ValueError(f'Multi-target train overlap in {key}.')
    return rows


def verified_extra_sources(asset_root, temp, study, rows):
    root=Path(asset_root)
    index=read_json(root/'image_index.json')
    expected={p for r in rows for field,num in [('photo_paths',study.protocol['max_photos']),('radiograph_paths',study.protocol['max_xrays'])]
        for p in deterministic_paths(r[field],num)}
    if index['release_id']!=study.protocol['release'] or expected!=set(index['images']):
        raise ValueError('Private multi-target image bundle identity differs.')
    if (root/'multi_target_images/Images').is_dir():
        root=root/'multi_target_images'
    if not (root/'Images').is_dir():
        archive=root/'multi_target_images.zip'
        with zipfile.ZipFile(archive) as z:
            if set(z.namelist())!=expected:
                raise ValueError('Multi-target archive contents differ from index.')
            for name in sorted(expected):
                path=(Path(temp)/name).resolve()
                if Path(temp).resolve() not in path.parents:
                    raise ValueError('Unsafe image archive member.')
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(z.read(name))
        root=Path(temp)
    sources={name:str(root/name) for name in expected}
    for name,path in sources.items():
        if file_hash(path)!=index['images'][name]:
            raise ValueError('Multi-target image checksum mismatch.')
    return sources,file_hash(Path(asset_root)/'image_index.json')


def encode_selected(encoder,names,sources,study):
    encoder.eval().requires_grad_(False).to(study.device)
    names=sorted(set(names))
    if not names:return {}
    ds=FrozenImageDataset(names,sources,study.size,study.processor['image_mean'],study.processor['image_std'])
    batches=DataLoader(ds,batch_size=study.image_batch,num_workers=2 if study.device.type=='cuda' else 0,
                       pin_memory=study.device.type=='cuda')
    values=[]
    retry={'batch_size':study.image_batch}
    def forward(pixels):
        with torch.inference_mode(),torch.autocast(study.device.type,dtype=study.precision,enabled=study.device.type=='cuda'):
            return photo_descriptors(encoder,pixels)
    for batch in batches:
        values.append(adaptive_image_forward(batch,forward,device=study.device,state=retry).numpy().astype(np.float16))
    array=np.concatenate(values)
    if array.shape!=(len(names),study.photos.metadata['dimensions']['student']) or not np.isfinite(array).all():
        raise ValueError('Unexpected multi-target descriptor dimensions.')
    return dict(zip(names,array))


def mixed_store(study,full,multi,photos,xrays,identity):
    base=full.data['train']
    bags=[]
    for row in multi:
        p=np.stack([photos[name] for name in deterministic_paths(row['photo_paths'],study.protocol['max_photos'])])
        if row['radiograph_paths']:
            x=np.stack([xrays[name] for name in selected_xrays(row)])
            vectors=np.concatenate((p,x))
            tags=np.r_[np.zeros(len(p)),np.ones(len(x))]
        else:
            vectors,tags=p,np.zeros(len(p))
        bags.append(np.concatenate((vectors,tags[:,None].astype(vectors.dtype)),axis=1))
    multi_lengths=[len(bag) for bag in bags]
    old_lengths=np.diff(base['offsets'])
    extra=np.asarray([r['labels_multihot'] for r in multi],dtype=np.float32)
    known=np.concatenate((np.eye(len(study.classes),dtype=np.float32)[base['labels']],extra))
    # Placeholder index is never used as a multi-target training label; known mask drives the loss.
    train={'ids':np.r_[base['ids'],[r['case_id'] for r in multi]],
           'patients':np.r_[base['patients'],[r['patient_id'] for r in multi]],
           'groups':np.r_[base['groups'],[r['split_group'] for r in multi]],
           'labels':np.r_[base['labels'],extra.argmax(1)],
           'student':np.concatenate((base['student'],*bags)),
           'offsets':np.cumsum([0,*old_lengths,*multi_lengths]),
           'image_indices':np.arange(int(old_lengths.sum()+sum(multi_lengths))),
           'clinical':np.empty((len(known),0),dtype=np.float32)}
    return SimpleNamespace(data={'train':train,'validation':full.data['validation']},metadata=full.metadata,
                           identity=object_hash([full.identity,identity])),known


def observed_loss(logits,known,mode,prior):
    """Single recorded target objective with multiple observed positives for extra visits."""
    logp=logits.float().log_softmax(-1)
    if mode=='multi_set':
        return -logp.masked_fill(~known.bool(),-torch.inf).logsumexp(1)
    target=known*prior if mode=='multi_tail' else known
    target=target/target.sum(1,keepdim=True)
    return -(target*logp).sum(1)


def fit_mixed(study,mixed,paired,directory,seed,factory,targets,available,known,weights,mode,prior,draws):
    config,device=study.config,study.device
    directory.mkdir(parents=True,exist_ok=True)
    seed_everything(seed)
    model=factory(mixed.metadata['dimensions']['student']-1,config,len(study.classes)).to(device)
    train=dataset_for(mixed,'train','student','student','student_mean',seed)
    val=dataset_for(paired,'validation','student','student','student_mean',seed)
    identity=object_hash([mixed.identity,seed,mode,weights.tolist(),draws,
        None if targets is None else object_hash(targets.tolist())])
    checkpoint,report=directory/'best.pt',directory/'result.json'
    if report.is_file():
        info=read_json(report)
        if info['identity']!=identity or info['checkpoint_sha256']!=file_hash(checkpoint):
            raise ValueError('Multi-target checkpoint mismatch.')
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        return model,info['best_epoch']
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'])
    ce_norm=float(weights.mean())
    kd_norm=float((weights*available).mean())
    prior=torch.as_tensor(prior,dtype=torch.float32,device=device)
    best,best_epoch,bad,history=-1.,0,0,[]
    seen=set()
    for epoch,indices in enumerate(epoch_draws(len(train),draws,seed,config['epochs'])):
        seen.update(indices)
        batches=DataLoader(train,batch_size=config['batch_size'],sampler=indices,collate_fn=collate_visits,
                           num_workers=0,pin_memory=device.type=='cuda')
        model.train()
        for batch in batches:
            ix=batch['indices'].numpy()
            visual,mask=batch['visual'].to(device),batch['mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(visual,mask)['logits']
            w=torch.from_numpy(weights[ix]).to(device)
            positive=torch.from_numpy(known[ix]).to(device)
            loss=(observed_loss(logits,positive,mode,prior)*w).mean()/ce_norm
            if targets is not None:
                teacher=torch.from_numpy(targets[ix]).to(device)
                valid=torch.from_numpy(available[ix]).to(device)
                loss=loss+(per_case_kl(logits,teacher,TEMPERATURE)*w*valid).mean()/kd_norm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        logits,ids=predict(model,val,config,device)
        if ids!=paired.data['validation']['ids'].tolist():
            raise ValueError('Paired validation order mismatch.')
        score=classification_metrics(paired.data['validation']['labels'],probabilities(logits),study.classes)['macro_f1']
        history.append({'epoch':epoch+1,'validation_macro_f1':score,'unique_visits_seen':len(seen)})
        print(f'{directory.parent.name}/{directory.name} epoch={epoch+1} F1={score:.4f} seen={len(seen)}/{len(train)}',flush=True)
        if score>best:
            best,best_epoch,bad=score,epoch+1,0
            save_checkpoint(checkpoint,model.state_dict())
        else:
            bad+=1
            if bad>=config['patience']:break
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
    seen_mask=np.zeros(len(known),dtype=bool)
    seen_mask[list(seen)]=True
    multi_mask=known.sum(1)>1
    write_json(report,{'identity':identity,'checkpoint_sha256':file_hash(checkpoint),'best_epoch':best_epoch,
        'unique_visits_seen':len(seen),'multi_target_visits_seen':int((seen_mask&multi_mask).sum()),
        'recorded_multi_positives_seen':dict(zip(study.classes,known[seen_mask&multi_mask].sum(0).astype(int).tolist()))})
    return model,best_epoch


def run_with_assets(study,prepared,photo_roots,asset_root,temp):
    from transformers import AutoModel
    records={s:load_records(prepared,s,'photo_attention') for s in ('train','validation')}
    multi=multi_records(prepared,study,records)
    sources,asset_sha=verified_extra_sources(asset_root,temp,study,multi)
    photo_source=verified_photo_sources(study.photos,prepared,photo_roots)
    photo_names={p for r in multi for p in deterministic_paths(r['photo_paths'],study.protocol['max_photos'])}
    xray_names={p for r in multi for p in selected_xrays(r)}
    counts=np.bincount([r['single_label_index'] for r in records['train']],minlength=len(study.classes))
    prior=counts.astype(np.float32)**(-.5)
    write_json(study.output/'cohort_summary.json',{'single_train':cohort_summary(records['train'],study.classes),
        'additional_multi_train_visits':len(multi),'additional_paired_visits':sum(bool(r['radiograph_paths']) for r in multi),
        'additional_recorded_positives':dict(Counter(c for r in multi for c in r['target_labels'])),
        'verified_extra_images':len(sources),'asset_index_sha256':asset_sha})
    encoder=AutoModel.from_pretrained(study.encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
    if encoder.config.model_type!='dinov3_vit' or encoder.config.hidden_size*2!=study.photos.metadata['dimensions']['student']:
        raise ValueError('Unexpected DINOv3 X-ray model.')
    multi_xrays=encode_selected(encoder,xray_names,sources,study)
    del encoder
    torch.cuda.empty_cache()
    draw_count=len(study.base.data['train']['ids'])
    full_positions={r['case_id']:i for i,r in enumerate(records['train'])}
    base_train=study.base.data['train']
    paired_ix=np.asarray([full_positions[case] for case in base_train['ids']])
    full_n=len(records['train'])
    available=np.zeros(full_n,dtype=bool)
    available[paired_ix]=True
    mixed_available=np.r_[available,np.zeros(len(multi),dtype=bool)]
    mixed_bag=bag_weights(records['train']+multi)
    rows,frames,details,proofs=[],{},{},{}
    for seed in study.config['seeds']:
        plan=grouped_folds(base_train['labels'],base_train['groups'],study.config['folds'],seed)
        mm,target_sha=checked_oof(study.run13,'multimodal',seed,base_train,plan,len(study.classes))
        bkd,_=balanced_teacher_logits(mm,base_train['labels'])
        targets=np.zeros((full_n,len(study.classes)),dtype=np.float32)
        targets[paired_ix]=bkd
        mixed_targets=np.concatenate((targets,np.zeros((len(multi),len(study.classes)),dtype=np.float32)))
        checkpoint=study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        info=read_json(checkpoint.parent/'completed.json')
        sha=file_hash(checkpoint)
        if (sha!=info['checkpoint_sha256'] or info['identity']!=object_hash([study.previous,'adapted_photo',seed])
                or info['trainable_encoder_parameters']<=0):
            raise ValueError('Adapted photo checkpoint mismatch.')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        encoder=AutoModel.from_pretrained(study.encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
        encoder.load_state_dict(state['encoder'],strict=False)
        adapted=paired_photo_features(encoder,study.photos,records,photo_source,study.processor,study.size,
            study.device,study.precision,study.image_batch)
        multi_photos=encode_selected(encoder,photo_names,sources,study)
        del encoder
        torch.cuda.empty_cache()
        proof={'photo_sha256':sha,'multimodal_oof_sha256':target_sha,'extra_image_index_sha256':asset_sha}
        proofs[str(seed)]=proof
        paired=visual_store(study,adapted,study.xrays,proof)
        full=full_visual_store(study,adapted,records,proof)
        if not np.array_equal(full.data['train']['labels'][paired_ix],base_train['labels']):
            raise ValueError('Paired OOF labels differ.')
        del adapted
        mixed,known=mixed_store(study,full,multi,multi_photos,multi_xrays,asset_sha)
        del multi_photos
        def factory(d,cfg,n):
            model=TwoBranchMIL(d,cfg['feature_dim'],cfg['dropout'],n,'max')
            model.photo.load_state_dict(state['photo'])
            return model
        for mode in MODES:
            for loss in OBJECTIVES:
                arm=f'{mode}_{loss}'
                directory=study.output/arm/f'seed_{seed}'
                if mode=='full':
                    model,epoch=fit_full(study,full,paired,directory,seed,factory,targets if loss=='bkd' else None,
                        available,np.ones(full_n,dtype=np.float32),0.,draw_count)
                else:
                    model,epoch=fit_mixed(study,mixed,paired,directory,seed,factory,
                        mixed_targets if loss=='bkd' else None,mixed_available,known,
                        mixed_bag if mode=='multi_bag' else np.ones(len(known),dtype=np.float32),mode,prior,draw_count)
                for cohort,store,validation in [('paired',paired,study.records['validation']),('all_photo',full,records['validation'])]:
                    ds=dataset_for(store,'validation','student','student','student_mean',seed)
                    evaluate(study,model,store,ds,validation,arm,seed,epoch,cohort,rows,frames,details)
                del model
        del state,mixed,full,paired
        torch.cuda.empty_cache()
    comparisons={}
    pairs=[(f'full_{loss}',f'{mode}_{loss}') for mode in MODES[1:] for loss in OBJECTIVES]
    pairs += [(f'multi_uniform_{loss}',f'{mode}_{loss}') for mode in ('multi_tail','multi_bag') for loss in OBJECTIVES]
    pairs += [(f'{mode}_ce',f'{mode}_bkd') for mode in MODES]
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
        'additional_multi_train_visits':len(multi),'verified_extra_images':len(sources),
        'test_opened':False,'runtime':study.protocol['runtime'],'release':study.protocol['release']})
    return summary,comparisons


def run_multitarget(run7,run12,run13,run20,prepared,features,photo_roots,images,asset_root,encoder_root,output,*,image_batch=8):
    run20=Path(run20)
    study=prepare_visual_study(run7,run12,run13,prepared,features,photo_roots,images,encoder_root,output,
        'code_run22_multitarget_v1',ARMS,__file__,image_batch=image_batch,
        extra={'run20_protocol_sha256':file_hash(run20/'_inputs/run7_protocol.json'),
               'extra_image_index_sha256':file_hash(Path(asset_root)/'image_index.json'),'tail_target_power':.5})
    old=read_json(run20/'_inputs/run7_protocol.json')
    done=read_json(run20/'completed.json')
    if (done['test_opened'] or old['config']['run_name']!='code_run20_full_cohort_v1'
            or old['experiment_source_sha256']!=file_hash(run20_full_cohort.__file__)
            or old['run13_protocol_sha256']!=study.protocol['run13_protocol_sha256']):
        raise ValueError('Attach matching Run 20.')
    with tempfile.TemporaryDirectory(prefix='clindistill-multitarget-') as temp:
        return run_with_assets(study,prepared,photo_roots,asset_root,temp)
