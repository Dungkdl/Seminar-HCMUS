"""Run 19: joint paired-visit fine-tuning after initializing both adapted image encoders."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.data import deterministic_paths
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.reporting import paired_bootstrap
from clindistill.research.data import FrozenImageDataset, collate_visits
from clindistill.research.losses import per_case_kl
from clindistill.research.training import dataset_for, predict, probabilities
from run5_xray import selected_xrays
from run12_photo_adaptation import photo_descriptors, configure_encoder, TRAINABLE_BLOCKS
from run13_balanced_clinical_kd import fit_head, TEMPERATURE
from run15_mil_pooling import OBJECTIVES, adapted_photo_and_target, visual_store
from run18_dual_representation import prepare_dual_study, xray_state, adapted_xrays, head_factory, record_scores

MICROBATCH = 4
ACCUMULATION = 4
EPOCHS = 3
HEAD_LR = 1e-4
ENCODER_LR = 1e-5
STAGES = ('warm', 'head_continuation', 'joint')
ARMS = tuple(f'{stage}_{loss}' for stage in STAGES for loss in OBJECTIVES)


class RawPairedVisits(Dataset):
    """Keep exactly the selected verified images in each visit bag."""
    def __init__(self,study,split):
        self.ids=study.base.data[split]['ids'].tolist()
        self.labels=study.base.data[split]['labels']
        rows=study.records[split]
        if self.ids != [row['case_id'] for row in rows]:
            raise ValueError('Raw paired visit alignment mismatch.')
        photo_paths=[deterministic_paths(row['photo_paths'],study.protocol['max_photos']) for row in rows]
        xray_paths=[selected_xrays(row) for row in rows]
        self.photos,self.photo_indices=self._images(photo_paths,study.source,study)
        self.xrays,self.xray_indices=self._images(xray_paths,study.xray_sources,study)

    @staticmethod
    def _images(bags,sources,study):
        names=sorted({p for bag in bags for p in bag})
        if any(not bag for bag in bags):
            raise ValueError('Joint training requires both modalities.')
        index={p:i for i,p in enumerate(names)}
        dataset=FrozenImageDataset(names,sources,study.size,study.processor['image_mean'],study.processor['image_std'])
        return dataset,[[index[p] for p in bag] for bag in bags]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,i):
        return (torch.stack([self.photos[j] for j in self.photo_indices[i]]),
                torch.stack([self.xrays[j] for j in self.xray_indices[i]]),int(self.labels[i]),i,self.ids[i])


def collate_raw(items):
    p,x,y,ix,ids=zip(*items)
    return {'photos':torch.cat(p),'xrays':torch.cat(x),'photo_lengths':[len(b) for b in p],
            'xray_lengths':[len(b) for b in x],'labels':torch.tensor(y,dtype=torch.long),
            'indices':torch.tensor(ix,dtype=torch.long),'ids':list(ids)}


def pack_modalities(photo,xray,photo_lengths,xray_lengths):
    """Differentiable descriptor packing; valid positions keep their unique modality tag."""
    photo_bags=photo.split(photo_lengths)
    xray_bags=xray.split(xray_lengths)
    bags=[]
    for p,x in zip(photo_bags,xray_bags):
        p=F.pad(p,(0,1))
        x=F.pad(x,(0,1),value=1.)
        bags.append(torch.cat((p,x),0))
    visual=pad_sequence(bags,batch_first=True)
    mask=torch.arange(visual.shape[1],device=visual.device)[None,:] < torch.tensor(
        [len(b) for b in bags],device=visual.device)[:,None]
    return visual,mask


def joint_forward(model,photo_encoder,xray_encoder,batch,device):
    photo=photo_descriptors(photo_encoder,batch['photos'].to(device,non_blocking=True))
    xray=photo_descriptors(xray_encoder,batch['xrays'].to(device,non_blocking=True))
    visual,mask=pack_modalities(photo,xray,batch['photo_lengths'],batch['xray_lengths'])
    return model(visual,mask)['logits']


def raw_loader(dataset,study,indices=None):
    return DataLoader(dataset,batch_size=MICROBATCH,sampler=indices,shuffle=False,
                      num_workers=2 if study.device.type=='cuda' else 0,pin_memory=study.device.type=='cuda',
                      collate_fn=collate_raw)


def raw_predict(study,model,encoders,dataset):
    model.eval()
    values,ids=[],[]
    with torch.inference_mode():
        for batch in raw_loader(dataset,study):
            with torch.autocast(study.device.type,dtype=study.precision,enabled=study.device.type=='cuda'):
                logits=joint_forward(model,*encoders,batch,study.device)
            values.append(logits.float().cpu().numpy())
            ids.extend(batch['ids'])
    if ids!=dataset.ids:
        raise ValueError('Raw validation order mismatch.')
    return np.concatenate(values),ids


def partial_state(encoder):
    return {name:p.detach().cpu() for name,p in encoder.named_parameters() if p.requires_grad}


def open_encoders(study,photo_state,xray_checkpoint):
    from transformers import AutoModel
    encoders=[]
    for state in (photo_state,xray_checkpoint):
        model=AutoModel.from_pretrained(study.encoder_root,local_files_only=True,trust_remote_code=False).to(study.device)
        if model.config.model_type!='dinov3_vit' or model.config.hidden_size*2!=study.photos.metadata['dimensions']['student']:
            raise ValueError('Unexpected joint DINOv3 encoder architecture.')
        model.load_state_dict(state['encoder'],strict=False)
        configure_encoder(model,True)
        encoders.append(model)
    return encoders


def continue_fit(study,store,directory,seed,factory,initial_path,bkd,objective,*,encoders=None,raw=None):
    """Start from the same selected warm head; compare head-only and joint encoder updates."""
    directory.mkdir(parents=True,exist_ok=True)
    seed_everything(seed)
    model=factory(store.metadata['dimensions']['student']-1,study.config,len(study.classes)).to(study.device)
    model.load_state_dict(torch.load(initial_path,map_location=study.device,weights_only=True))
    cached_train=dataset_for(store,'train','student','student','student_mean',seed)
    cached_val=dataset_for(store,'validation','student','student','student_mean',seed)
    joint=encoders is not None
    identity=object_hash([store.identity,seed,file_hash(initial_path),objective,joint,EPOCHS,MICROBATCH,ACCUMULATION,
                          HEAD_LR,ENCODER_LR])
    checkpoint,report=directory/'best.pt',directory/'result.json'

    def evaluate():
        if joint:
            return raw_predict(study,model,encoders,raw['validation'])
        return predict(model,cached_val,study.config,study.device)

    def restore():
        state=torch.load(checkpoint,map_location=study.device,weights_only=True)
        model.load_state_dict(state['head'])
        if joint:
            for encoder,key in zip(encoders,('photo','xray')):
                encoder.load_state_dict(state[key],strict=False)

    def save():
        state={'head':model.state_dict()}
        if joint:
            state.update(photo=partial_state(encoders[0]),xray=partial_state(encoders[1]))
        save_checkpoint(checkpoint,state)

    if report.is_file():
        info=read_json(report)
        if info['identity']!=identity or info['checkpoint_sha256']!=file_hash(checkpoint):
            raise ValueError('Continuation checkpoint identity mismatch.')
        restore()
        logits,ids=evaluate()
        return model,logits,ids,info['best_epoch']
    parameters=list(model.parameters())
    groups=[{'params':parameters,'lr':HEAD_LR}]
    encoder_params=[]
    if joint:
        encoder_params=[p for encoder in encoders for p in encoder.parameters() if p.requires_grad]
        groups.append({'params':encoder_params,'lr':ENCODER_LR})
    optimizer=torch.optim.AdamW(groups,weight_decay=study.config['weight_decay'])
    effective=MICROBATCH*ACCUMULATION
    total=len(cached_train)
    updates_per_epoch=math.ceil(total/effective)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS*updates_per_epoch)
    scaler=torch.amp.GradScaler('cuda',enabled=joint and study.device.type=='cuda' and study.precision==torch.float16)
    labels=store.data['validation']['labels']
    logits,ids=evaluate()
    best=classification_metrics(labels,probabilities(logits),study.classes)['macro_f1']
    history=[{'epoch':0,'validation_macro_f1':best,'updates':0}]
    best_epoch,updates=0,0
    save()
    for epoch in range(EPOCHS):
        model.train()
        order=torch.randperm(total,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        batches=(raw_loader(raw['train'],study,order) if joint else
                 DataLoader(cached_train,batch_size=MICROBATCH,sampler=order,collate_fn=collate_visits))
        optimizer.zero_grad(set_to_none=True)
        for step,batch in enumerate(batches):
            y=batch['labels'].to(study.device)
            # Scale by the actual number of visits in the accumulation group, including its final partial batch.
            group_start=(step//ACCUMULATION)*effective
            group_count=min(effective,total-group_start)
            with torch.autocast(study.device.type,dtype=study.precision,enabled=joint and study.device.type=='cuda'):
                if joint:
                    logits=joint_forward(model,*encoders,batch,study.device)
                else:
                    logits=model(batch['visual'].to(study.device),batch['mask'].to(study.device))['logits']
                loss=F.cross_entropy(logits.float(),y)
                if objective=='bkd':
                    teacher=torch.from_numpy(bkd[batch['indices'].numpy()]).to(study.device)
                    loss=loss+per_case_kl(logits,teacher,TEMPERATURE).mean()
                loss=loss*len(y)/group_count
            scaler.scale(loss).backward()
            if (step+1)%ACCUMULATION==0 or step+1==len(batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(parameters+encoder_params,5.,error_if_nonfinite=not scaler.is_enabled())
                old_scale=scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if scaler.get_scale()>=old_scale:
                    updates+=1
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step+1)%100==0 or step+1==len(batches):
                print(f'{directory.parent.name}/{directory.name} epoch {epoch+1}/{EPOCHS} batch {step+1}/{len(batches)}',flush=True)
        logits,ids=evaluate()
        score=classification_metrics(labels,probabilities(logits),study.classes)['macro_f1']
        history.append({'epoch':epoch+1,'validation_macro_f1':score,'updates':updates})
        print(f'{directory.parent.name}/{directory.name} epoch {epoch+1} F1={score:.4f}',flush=True)
        if score>best:
            best,best_epoch=score,epoch+1
            save()
    if updates==0:
        raise ValueError('Continuation performed no successful optimizer updates.')
    restore()
    logits,ids=evaluate()
    pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
    write_json(report,{'identity':identity,'checkpoint_sha256':file_hash(checkpoint),'best_epoch':best_epoch,
                       'optimizer_updates':updates,'trainable_encoder_parameters':sum(p.numel() for p in encoder_params),
                       'epoch0_f1':history[0]['validation_macro_f1'],'final_epoch_f1':history[-1]['validation_macro_f1']})
    return model,logits,ids,best_epoch


def run_joint_fine_tuning(run7,run12,run13,run16,prepared,features,photo_roots,images,encoder_root,output,*,image_batch=8):
    study=prepare_dual_study(run7,run12,run13,run16,prepared,features,photo_roots,images,encoder_root,output,
        'code_run19_joint_fine_tuning_v1',ARMS,__file__,image_batch=image_batch,
        extra={'microbatch':MICROBATCH,'accumulation':ACCUMULATION,'epochs':EPOCHS,
               'head_lr':HEAD_LR,'encoder_lr':ENCODER_LR,'trainable_blocks':TRAINABLE_BLOCKS})
    raw={split:RawPairedVisits(study,split) for split in ('train','validation')}
    rows,frames,details,proofs=[],{},{},{}
    for seed in study.config['seeds']:
        adapted,photo,bkd,proof=adapted_photo_and_target(study,seed)
        xstate,xsha=xray_state(study,seed,'adapted_xray_init')
        xrays=adapted_xrays(study,xstate)
        proofs[str(seed)]={**proof,'adapted_xray_sha256':xsha}
        store=visual_store(study,adapted,xrays,proofs[str(seed)])
        del adapted,xrays
        photo_checkpoint=study.run12/'adapted_photo'/f'seed_{seed}'/'photo_pretrain/photo.pt'
        if file_hash(photo_checkpoint)!=proof['photo_sha256']:
            raise ValueError('Photo checkpoint changed.')
        pstate=torch.load(photo_checkpoint,map_location='cpu',weights_only=True)
        factory=head_factory('max',photo,xstate['photo'])
        base_identity=store.identity
        for objective in OBJECTIVES:
            arm=f'warm_{objective}'
            store.identity=object_hash([base_identity,arm])
            directory=study.output/arm/f'seed_{seed}'
            model,val,epoch=fit_head(store,directory,study.config,seed,study.device,factory,
                                     target=bkd if objective=='bkd' else None)
            logits,ids=predict(model,val,study.config,study.device)
            record_scores(study,store,arm,seed,logits,ids,epoch,model,rows,frames,details)
            initial=directory/'best.pt'
            del model
            store.identity=base_identity
            for stage in ('head_continuation','joint'):
                arm=f'{stage}_{objective}'
                encoders=open_encoders(study,pstate,xstate) if stage=='joint' else None
                model,logits,ids,epoch=continue_fit(study,store,study.output/arm/f'seed_{seed}',seed,factory,
                    initial,bkd,objective,encoders=encoders,raw=raw if stage=='joint' else None)
                record_scores(study,store,arm,seed,logits,ids,epoch,model,rows,frames,details)
                del model,encoders
                torch.cuda.empty_cache()
    comparisons={}
    for loss in OBJECTIVES:
        for ref,candidate in ((f'warm_{loss}',f'head_continuation_{loss}'),(f'warm_{loss}',f'joint_{loss}'),
                              (f'head_continuation_{loss}',f'joint_{loss}')):
            a,b=[[frames[arm,seed] for seed in study.config['seeds']] for arm in (ref,candidate)]
            comparisons[f'{candidate}_minus_{ref}']=paired_bootstrap(a,b,len(study.classes),
                study.config['bootstrap_repetitions'],study.config['seeds'][0])
    a,b=[[frames[arm,seed] for seed in study.config['seeds']] for arm in ('joint_ce','joint_bkd')]
    comparisons['joint_bkd_minus_joint_ce']=paired_bootstrap(a,b,len(study.classes),
        study.config['bootstrap_repetitions'],study.config['seeds'][0])
    table=pd.DataFrame(rows)
    summary=table.groupby('method')[['macro_f1','accuracy']].agg(['mean','std','count'])
    table.to_csv(study.output/'per_seed.csv',index=False)
    summary.to_csv(study.output/'mean_std.csv')
    write_json(study.output/'metrics.json',details)
    write_json(study.output/'paired_comparisons.json',comparisons)
    write_json(study.output/'input_proof.json',proofs)
    write_json(study.output/'completed.json',{'student_fits':len(table),'joint_encoder_fits':2*len(study.config['seeds']),
        'test_opened':False,'runtime':study.protocol['runtime'],'release':study.protocol['release']})
    return summary,comparisons
