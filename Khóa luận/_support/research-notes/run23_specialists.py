"""Run 23: combine data improvements and specialize multimodal prediction by availability."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from clindistill.artifacts import file_hash,object_hash,read_json,write_json
from clindistill.data import load_records,deterministic_paths
from clindistill.engine import save_checkpoint,seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import collate_visits
from clindistill.research.losses import per_case_kl
from clindistill.research.training import dataset_for,grouped_folds,predict,probabilities
from run5_xray import selected_xrays
from run6_xray_fusion import TwoBranchMean
from run12_photo_adaptation import paired_photo_features,verified_photo_sources
from run13_balanced_clinical_kd import balanced_teacher_logits,TEMPERATURE
from run14_class_aware_kd import checked_oof
from run15_mil_pooling import TwoBranchMIL,masked_max,prepare_visual_study,visual_store
from run20_full_cohort import full_visual_store,fit_full,evaluate,epoch_draws
from run21_data_quality import group_weights
from run22_multitarget import multi_records,verified_extra_sources,encode_selected,mixed_store,observed_loss,fit_mixed
import run21_data_quality
import run22_multitarget

MODES=('group_single','multi_set','group_multi','routed_group_multi','residual_group_multi')
OBJECTIVES=('ce','bkd')
ARMS=tuple(f'{mode}_{loss}' for mode in MODES for loss in OBJECTIVES)+(
    'group_multi_ce_full_epoch','residual_group_multi_ce_full_epoch')
PHOTO_AUX_WEIGHT=.5


def fractional_group_weights(known,groups):
    """Equalize group contributions separately per positive class, then sum fractional mass per visit."""
    responsibility=known.astype(np.float64)/known.sum(1,keepdims=True)
    weighted=np.zeros_like(responsibility)
    for c in range(known.shape[1]):
        mask=responsibility[:,c]>0
        group_ids, inverse=np.unique(groups[mask],return_inverse=True)
        if not len(group_ids):
            raise ValueError('Class missing from combined train.')
        mass=np.bincount(inverse,weights=responsibility[mask,c])
        weighted[mask,c]=responsibility[mask,c]*(responsibility[:,c].sum()/len(group_ids))/mass[inverse]
    return weighted.sum(1).astype(np.float32),weighted.sum(0)


class SpecialistMax(TwoBranchMean):
    """Shared image projections, photo-only classifier and availability-aware fusion."""
    def __init__(self,dimension,width,dropout,classes,residual):
        super().__init__(dimension,width,dropout,classes,use_xray=True)
        self.photo_head=nn.Sequential(nn.Dropout(dropout),nn.Linear(width,classes))
        self.residual=residual
        if residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self,visual,mask):
        xray_mask=mask & visual[...,-1].bool()
        photo_mask=mask & ~visual[...,-1].bool()
        present=xray_mask.any(1)
        photo=masked_max(self.photo(visual[...,:-1]),photo_mask)
        xray=masked_max(self.xray(visual[...,:-1]),xray_mask)
        photo_logits=self.photo_head(self.dropout(photo))
        fused=self.head(self.dropout(torch.cat((photo,xray),dim=-1)))
        if self.residual:
            fused=photo_logits+fused
        logits=torch.where(present[:,None],fused,photo_logits)
        return {'logits':logits,'photo_logits':photo_logits,'xray_present':present}


class PhotoMaskedStudent(nn.Module):
    role='student'
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,visual,mask):
        return self.model(visual,mask & ~visual[...,-1].bool())


def fit_specialized(study,mixed,paired,directory,seed,factory,targets,kd_available,known,weights,has_xray,draws):
    """Same optimizer and set loss; photo head receives auxiliary supervision on paired visits."""
    cfg,device=study.config,study.device
    directory.mkdir(parents=True,exist_ok=True)
    seed_everything(seed)
    model=factory(mixed.metadata['dimensions']['student']-1,cfg,len(study.classes)).to(device)
    train=dataset_for(mixed,'train','student','student','student_mean',seed)
    val=dataset_for(paired,'validation','student','student','student_mean',seed)
    identity=object_hash([mixed.identity,directory.parent.name,seed,draws,weights.tolist(),PHOTO_AUX_WEIGHT,
        None if targets is None else object_hash(targets.tolist())])
    checkpoint,report=directory/'best.pt',directory/'result.json'
    if report.is_file():
        info=read_json(report)
        if info['identity']!=identity or info['checkpoint_sha256']!=file_hash(checkpoint):
            raise ValueError('Specialist checkpoint mismatch.')
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        return model,info['best_epoch']
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'])
    ce_norm=float(weights.mean())
    photo_norm=float((weights*has_xray).mean())
    kd_norm=float((weights*kd_available).mean())
    if photo_norm<=0 or (targets is not None and kd_norm<=0):
        raise ValueError('Insufficient paired cases.')
    best,best_epoch,bad,history=-1.,0,0,[]
    seen=set()
    for epoch,indices in enumerate(epoch_draws(len(train),draws,seed,cfg['epochs'])):
        seen.update(indices)
        batches=DataLoader(train,batch_size=cfg['batch_size'],sampler=indices,collate_fn=collate_visits,
                           num_workers=0,pin_memory=device.type=='cuda')
        model.train()
        for batch in batches:
            ix=batch['indices'].numpy()
            visual,mask=batch['visual'].to(device),batch['mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            out=model(visual,mask)
            logits=out['logits']
            w=torch.from_numpy(weights[ix]).to(device)
            positive=torch.from_numpy(known[ix]).to(device)
            present=torch.from_numpy(has_xray[ix]).to(device)
            if not torch.equal(present,out['xray_present']):
                raise ValueError('Specialist routing differs from the recorded input bag.')
            loss=(observed_loss(logits,positive,'multi_set',None)*w).mean()/ce_norm
            auxiliary=observed_loss(out['photo_logits'],positive,'multi_set',None)
            loss=loss+PHOTO_AUX_WEIGHT*(auxiliary*w*present).mean()/photo_norm
            if targets is not None:
                teacher=torch.from_numpy(targets[ix]).to(device)
                valid=torch.from_numpy(kd_available[ix]).to(device)
                loss=loss+(per_case_kl(logits,teacher,TEMPERATURE)*w*valid).mean()/kd_norm
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        logits,ids=predict(model,val,cfg,device)
        if ids!=paired.data['validation']['ids'].tolist():
            raise ValueError('Validation order mismatch.')
        score=classification_metrics(paired.data['validation']['labels'],probabilities(logits),study.classes)['macro_f1']
        history.append({'epoch':epoch+1,'validation_macro_f1':score,'unique_visits_seen':len(seen)})
        print(f'{directory.parent.name}/{directory.name} epoch={epoch+1} F1={score:.4f} seen={len(seen)}/{len(train)}',flush=True)
        if score>best:
            best,best_epoch,bad=score,epoch+1,0
            save_checkpoint(checkpoint,model.state_dict())
        else:
            bad+=1
            if bad>=cfg['patience']:break
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
    write_json(report,{'identity':identity,'checkpoint_sha256':file_hash(checkpoint),'best_epoch':best_epoch,
        'unique_visits_seen':len(seen),'draws_per_epoch':draws,'photo_aux_weight':PHOTO_AUX_WEIGHT})
    return model,best_epoch


def run_with_assets(study,prepared,photo_roots,asset_root,temp):
    from transformers import AutoModel
    records={s:load_records(prepared,s,'photo_attention') for s in ('train','validation')}
    for key in ('case_id','patient_id','split_group','bag_signature'):
        if {r[key] for r in records['train']} & {r[key] for r in records['validation']}:
            raise ValueError(f'Single cohort overlap in {key}.')
    multi=multi_records(prepared,study,records)
    sources,asset_sha=verified_extra_sources(asset_root,temp,study,multi)
    photo_source=verified_photo_sources(study.photos,prepared,photo_roots)
    photo_names={p for r in multi for p in deterministic_paths(r['photo_paths'],study.protocol['max_photos'])}
    xray_names={p for r in multi for p in selected_xrays(r)}
    encoder=AutoModel.from_pretrained(study.encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
    multi_xrays=encode_selected(encoder,xray_names,sources,study)
    del encoder
    torch.cuda.empty_cache()
    base_train=study.base.data['train']
    draw_count=len(base_train['ids'])
    full_n=len(records['train'])
    full_positions={r['case_id']:i for i,r in enumerate(records['train'])}
    paired_ix=np.asarray([full_positions[case] for case in base_train['ids']])
    available=np.zeros(full_n,dtype=bool)
    available[paired_ix]=True
    mixed_available=np.r_[available,np.zeros(len(multi),dtype=bool)]
    has_xray=np.array([bool(r['radiograph_paths']) for r in records['train']+multi],dtype=bool)
    rows,frames,details,proofs=[],{},{},{}
    for seed in study.config['seeds']:
        plan=grouped_folds(base_train['labels'],base_train['groups'],study.config['folds'],seed)
        mm,target_sha=checked_oof(study.run13,'multimodal',seed,base_train,plan,len(study.classes))
        bkd,_=balanced_teacher_logits(mm,base_train['labels'])
        target=np.zeros((full_n,len(study.classes)),dtype=np.float32)
        target[paired_ix]=bkd
        mixed_target=np.concatenate((target,np.zeros((len(multi),len(study.classes)),dtype=np.float32)))
        checkpoint=study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        info=read_json(checkpoint.parent/'completed.json')
        sha=file_hash(checkpoint)
        if (sha!=info['checkpoint_sha256'] or info['identity']!=object_hash([study.previous,'adapted_photo',seed])
                or info['trainable_encoder_parameters']<=0):
            raise ValueError('Run 12 checkpoint mismatch.')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        encoder=AutoModel.from_pretrained(study.encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
        if encoder.config.model_type!='dinov3_vit' or encoder.config.hidden_size*2!=study.photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected DINOv3 architecture.')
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
        del adapted
        if not np.array_equal(full.data['train']['labels'][paired_ix],base_train['labels']):
            raise ValueError('Paired OOF alignment mismatch.')
        mixed,known=mixed_store(study,full,multi,multi_photos,multi_xrays,asset_sha)
        del multi_photos
        group_single=group_weights(full.data['train']['labels'],full.data['train']['groups'],len(study.classes))
        group_multi,mass=fractional_group_weights(known,mixed.data['train']['groups'])
        weights={'group_single':group_single,'multi_set':np.ones(len(known),dtype=np.float32),'group_multi':group_multi}
        write_json(study.output/'training_mass.json',{'single_train_visits':full_n,'extra_train_visits':len(multi),
            'mixed_train_visits':len(known),'paired_mixed_visits':int(has_xray.sum()),
            'adjusted_fractional_class_mass':dict(zip(study.classes,mass.tolist()))})
        prior=np.ones(len(study.classes),dtype=np.float32)
        for arm in ARMS:
            long_epoch=arm.endswith('_full_epoch')
            stem=arm.removesuffix('_full_epoch')
            mode,objective=stem.rsplit('_',1)
            specialized=mode.startswith(('routed_','residual_'))
            budget=len(known) if long_epoch else draw_count
            def factory(d,cfg,n):
                model=(SpecialistMax(d,cfg['feature_dim'],cfg['dropout'],n,mode.startswith('residual_')) if specialized
                    else TwoBranchMIL(d,cfg['feature_dim'],cfg['dropout'],n,'max'))
                model.photo.load_state_dict(state['photo'])
                return model
            directory=study.output/arm/f'seed_{seed}'
            if mode=='group_single':
                model,epoch=fit_full(study,full,paired,directory,seed,factory,
                    target if objective=='bkd' else None,available,group_single,0.,budget)
            elif specialized:
                model,epoch=fit_specialized(study,mixed,paired,directory,seed,factory,
                    mixed_target if objective=='bkd' else None,mixed_available,known,group_multi,has_xray,budget)
            else:
                model,epoch=fit_mixed(study,mixed,paired,directory,seed,factory,
                    mixed_target if objective=='bkd' else None,mixed_available,known,weights[mode],
                    'multi_set',prior,budget)
            for cohort,store,validation in [('paired',paired,study.records['validation']),('all_photo',full,records['validation']),
                                             ('paired_photo_masked',paired,study.records['validation'])]:
                ds=dataset_for(store,'validation','student','student','student_mean',seed)
                evaluated=PhotoMaskedStudent(model) if cohort=='paired_photo_masked' else model
                evaluate(study,evaluated,store,ds,validation,arm,seed,epoch,cohort,rows,frames,details)
            del model
        del full,mixed,paired,state
        torch.cuda.empty_cache()
    pairs=[(f'{ref}_{loss}',f'group_multi_{loss}') for ref in ('group_single','multi_set') for loss in OBJECTIVES]
    pairs += [(f'group_multi_{loss}',f'{mode}_group_multi_{loss}') for mode in ('routed','residual') for loss in OBJECTIVES]
    pairs += [(f'{mode}_ce',f'{mode}_bkd') for mode in MODES]
    pairs += [('group_multi_ce','group_multi_ce_full_epoch'),
              ('residual_group_multi_ce','residual_group_multi_ce_full_epoch'),
              ('group_multi_ce_full_epoch','residual_group_multi_ce_full_epoch')]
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
        'test_opened':False,'runtime':study.protocol['runtime'],'release':study.protocol['release']})
    return summary,comparisons


def run_specialists(run7,run12,run13,run21,run22,prepared,features,photo_roots,images,asset_root,encoder_root,output,*,image_batch=8):
    run21,run22=Path(run21),Path(run22)
    study=prepare_visual_study(run7,run12,run13,prepared,features,photo_roots,images,encoder_root,output,
        'code_run23_specialists_v1',ARMS,__file__,image_batch=image_batch,
        extra={'run21_protocol_sha256':file_hash(run21/'_inputs/run7_protocol.json'),
               'run22_protocol_sha256':file_hash(run22/'_inputs/run7_protocol.json'),
               'extra_image_index_sha256':file_hash(Path(asset_root)/'image_index.json'),'photo_aux_weight':PHOTO_AUX_WEIGHT})
    p21,p22=[read_json(p/'_inputs/run7_protocol.json') for p in (run21,run22)]
    for prior,module,expected in [(p21,run21_data_quality,'code_run21_data_quality_v1'),
                                  (p22,run22_multitarget,'code_run22_multitarget_v1')]:
        if (prior['config']['run_name']!=expected or prior['test_opened']
                or prior['experiment_source_sha256']!=file_hash(module.__file__)
                or prior['run13_protocol_sha256']!=study.protocol['run13_protocol_sha256']):
            raise ValueError('Previous protocol mismatch.')
    if (read_json(run21/'completed.json')['test_opened'] or read_json(run22/'completed.json')['test_opened']
            or p21['run20_protocol_sha256']!=p22['run20_protocol_sha256']
            or p22['extra_image_index_sha256']!=study.protocol['extra_image_index_sha256']):
        raise ValueError('Attach matching completed previous runs and extra image bundle.')
    with tempfile.TemporaryDirectory(prefix='clindistill-specialists-') as temp:
        return run_with_assets(study,prepared,photo_roots,asset_root,temp)
