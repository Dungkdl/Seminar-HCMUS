"""Run 18: dual-adapted max pooling, balanced contrastive learning and classifier re-training."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from clindistill.artifacts import file_hash, object_hash, read_json, write_json
from clindistill.engine import save_checkpoint, seed_everything
from clindistill.metrics import classification_metrics
from clindistill.research.losses import per_case_kl
from clindistill.research.training import dataset_for, loader, predict, probabilities
from run6_xray_fusion import TwoBranchMean
from run12_photo_adaptation import paired_photo_features
from run13_balanced_clinical_kd import fit_head, TEMPERATURE
from run15_mil_pooling import (
    OBJECTIVES, TwoBranchMIL, prepare_visual_study, adapted_photo_and_target, visual_store, evaluate_head, finish_study,
)
from run16_xray_adaptation import raw_xray_store
import run16_xray_adaptation

STAGES = ('mean', 'max', 'frozen_xray_max', 'dual_max')
BCL_ARMS = ('dual_bcl_ce', 'dual_bcl_bkd', 'dual_bcl_balanced_ce')
BASE_ARMS = tuple(f'{stage}_{loss}' for stage in STAGES for loss in OBJECTIVES)
CRT_SOURCES = ('dual_max_ce', 'dual_bcl_ce')
CRT_POWERS = (.5, 1.)
ARMS = BASE_ARMS + ('dual_balanced_ce',) + BCL_ARMS + tuple(
    f'{source}_crt{power:g}' for source in CRT_SOURCES for power in CRT_POWERS)
BCL_TEMPERATURE = .1
BCL_WEIGHT = .3
CRT_EPOCHS = 10
VIEW_DROP = .15


def prepare_dual_study(run7, run12, run13, run16, prepared, features, photo_roots, images, encoder_root, output,
                       run_name, arms, source, *, image_batch=8, extra=None):
    run16 = Path(run16)
    old = read_json(run16/'_inputs/run7_protocol.json')
    done = read_json(run16/'completed.json')
    study = prepare_visual_study(run7, run12, run13, prepared, features, photo_roots, images, encoder_root, output,
        run_name, arms, source, image_batch=image_batch,
        extra={'run16_protocol_sha256': file_hash(run16/'_inputs/run7_protocol.json'), **(extra or {})})
    if (done['test_opened'] or done['xray_pretrain_fits'] != 2*len(study.config['seeds'])
            or old['config']['run_name'] != 'code_run16_xray_adaptation_v1'
            or old['experiment_source_sha256'] != file_hash(run16_xray_adaptation.__file__)
            or old['run13_protocol_sha256'] != study.protocol['run13_protocol_sha256']):
        raise ValueError('Attach the completed matching Run 16.')
    for key in ('release','photo_cache','encoder','xray_bytes','max_photos','max_xrays'):
        if old[key] != study.protocol[key]:
            raise ValueError(f'Run 16 input differs: {key}')
    study.run16, study.run16_protocol = run16, old
    study.raw_xray, study.xray_sources = raw_xray_store(study, images)
    return study


def xray_state(study, seed, stage):
    root = study.run16/stage/f'seed_{seed}'/'xray_pretrain'
    info = read_json(root/'completed.json')
    path = root/'photo.pt'
    sha = file_hash(path)
    adapted = stage == 'adapted_xray_init'
    if (info['checkpoint_sha256'] != sha or info['identity'] != object_hash([study.run16_protocol, stage, seed])
            or (info['trainable_encoder_parameters'] > 0) != adapted):
        raise ValueError('Run 16 X-ray checkpoint identity mismatch.')
    state = torch.load(path, map_location='cpu', weights_only=True)
    return state, sha


def adapted_xrays(study, state):
    from transformers import AutoModel
    encoder = AutoModel.from_pretrained(study.encoder_root, local_files_only=True, trust_remote_code=False).to(study.device)
    if encoder.config.model_type != 'dinov3_vit' or encoder.config.hidden_size*2 != study.photos.metadata['dimensions']['student']:
        raise ValueError('Unexpected DINOv3 X-ray architecture.')
    encoder.load_state_dict(state['encoder'], strict=False)
    encoded = paired_photo_features(encoder, study.raw_xray, study.records, study.xray_sources, study.processor,
                                    study.size, study.device, study.precision, study.image_batch)
    xrays = {name: value for data in encoded.data.values() for name, value in zip(data['image_paths'], data['student'])}
    if set(xrays) != set(study.xrays):
        raise ValueError('Adapted X-ray descriptor coverage mismatch.')
    del encoder
    torch.cuda.empty_cache()
    return xrays


def head_factory(pooling, photo, xray=None):
    def factory(d, cfg, n):
        model = (TwoBranchMean(d, cfg['feature_dim'], cfg['dropout'], n, use_xray=True) if pooling == 'mean'
                 else TwoBranchMIL(d, cfg['feature_dim'], cfg['dropout'], n, 'max'))
        model.photo.load_state_dict(photo)
        if xray is not None:
            model.xray.load_state_dict(xray)
        return model
    return factory


def view_mask(visual, mask):
    """Drop some images for the contrastive views while retaining each present modality."""
    kept = mask & (torch.rand(mask.shape, device=mask.device) >= VIEW_DROP)
    is_xray = visual[..., -1].bool()
    for modality in (mask & ~is_xray, mask & is_xray):
        missing = modality.any(1) & ~(kept & modality).any(1)
        fallback = F.one_hot(modality.float().argmax(1), mask.shape[1]).bool()
        kept = kept | (missing[:, None] & fallback)
    return kept


def balanced_contrastive(z, labels, prototypes, temperature=BCL_TEMPERATURE):
    """Class complement and averaging, BCL Eq. 9, excluding the anchor itself."""
    z, prototypes = F.normalize(z.float(), dim=-1), F.normalize(prototypes.float(), dim=-1)
    all_labels = torch.cat((labels, torch.arange(len(prototypes), device=labels.device)))
    sim = z @ torch.cat((z, prototypes)).T / temperature
    allowed = torch.ones_like(sim, dtype=torch.bool)
    allowed[:, :len(z)].fill_diagonal_(False)
    membership = F.one_hot(all_labels, len(prototypes)).float()
    class_counts = allowed.float() @ membership
    per_candidate = class_counts[:, all_labels].clamp_min(1)
    log_denominator = (sim - per_candidate.log()).masked_fill(~allowed, -torch.inf).logsumexp(1)
    positives = allowed & (labels[:, None] == all_labels[None, :])
    attraction = (sim * positives).sum(1) / positives.sum(1)
    return (log_denominator - attraction).mean()


def fit_bcl(study, store, directory, seed, factory, target, *, use_kd, balanced_ce):
    config, device = study.config, study.device
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = factory(store.metadata['dimensions']['student']-1, config, len(study.classes)).to(device)
    width = config['feature_dim']*2
    projector = nn.Sequential(nn.Linear(width, 512), nn.ReLU(), nn.Linear(512,128)).to(device)
    prototype_projector = nn.Sequential(nn.Linear(width,512), nn.ReLU(), nn.Linear(512,128)).to(device)
    train = dataset_for(store,'train','student','student','student_mean',seed)
    val = dataset_for(store,'validation','student','student','student_mean',seed)
    config_hash = object_hash([store.identity, seed, use_kd, balanced_ce, BCL_WEIGHT, BCL_TEMPERATURE, VIEW_DROP])
    checkpoint, report = directory/'best.pt', directory/'result.json'
    if report.is_file():
        info=read_json(report)
        if info['identity']!=config_hash or info['checkpoint_sha256']!=file_hash(checkpoint):
            raise ValueError('BCL checkpoint identity mismatch.')
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        return model, val, info['best_epoch']
    counts = np.bincount(store.data['train']['labels'], minlength=len(study.classes))
    offset = torch.as_tensor(np.log(counts/counts.sum()), dtype=torch.float32,device=device) if balanced_ce else 0.
    params = [*model.parameters(), *projector.parameters(), *prototype_projector.parameters()]
    opt = torch.optim.AdamW(params,lr=config['learning_rate'],weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=config['epochs'])
    best, best_epoch, bad, history = -1.,0,0,[]
    for epoch in range(config['epochs']):
        model.train(); projector.train(); prototype_projector.train()
        for batch in loader(train,config,shuffle=True,epoch=epoch,seed=seed,device=device):
            visual, mask, y = batch['visual'].to(device), batch['mask'].to(device), batch['labels'].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(visual,mask)['logits']
            loss = F.cross_entropy(logits+offset,y)
            contrast = torch.cat([projector(model.pooled_features(visual,view_mask(visual,mask))) for _ in range(2)])
            proto = prototype_projector(model.head[-1].weight)
            loss = loss + BCL_WEIGHT*balanced_contrastive(contrast,y.repeat(2),proto)
            if use_kd:
                teacher = torch.from_numpy(target[batch['indices'].numpy()]).to(device)
                loss = loss + per_case_kl(logits,teacher,TEMPERATURE).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
        schedule.step()
        logits, ids = predict(model,val,config,device)
        if ids != store.data['validation']['ids'].tolist():
            raise ValueError('Validation order mismatch.')
        score = classification_metrics(store.data['validation']['labels'],probabilities(logits),study.classes)['macro_f1']
        history.append({'epoch':epoch+1,'validation_macro_f1':score})
        print(f'{directory.parent.name}/{directory.name} epoch={epoch+1} F1={score:.4f}',flush=True)
        if score>best:
            best,best_epoch,bad=score,epoch+1,0
            save_checkpoint(checkpoint,model.state_dict())
        else:
            bad+=1
            if bad>=config['patience']:
                break
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
    write_json(report,{'identity':config_hash,'best_epoch':best_epoch,'checkpoint_sha256':file_hash(checkpoint)})
    return model,val,best_epoch


def record_scores(study, store, arm, seed, logits, ids, epoch, model, rows, frames, details):
    val = store.data['validation']
    if ids != val['ids'].tolist():
        raise ValueError('Validation order mismatch.')
    prob = probabilities(logits)
    metrics = classification_metrics(val['labels'],prob,study.classes)
    metrics['per_class_average_precision']={name:float(average_precision_score(val['labels']==i,prob[:,i]))
        if np.any(val['labels']==i) else None for i,name in enumerate(study.classes)}
    details[f'{arm}/{seed}']=metrics
    rows.append({'method':arm,'seed':seed,'best_epoch':epoch,'cases':len(ids),'macro_f1':metrics['macro_f1'],
                 'accuracy':metrics['accuracy'],'parameters':sum(p.numel() for p in model.parameters())})
    frames[arm,seed]=pd.DataFrame({'case_id':ids,'patient_id':val['patients'],'split_group':val['groups'],
                                 'label':val['labels'],'prediction':prob.argmax(1)})


def embeddings(study, store, model, split):
    model.eval()
    ds=dataset_for(store,split,'student','student','student_mean')
    vectors,ids=[],[]
    with torch.no_grad():
        for batch in loader(ds,study.config,evaluation=True,device=study.device):
            vectors.append(model.pooled_features(batch['visual'].to(study.device),batch['mask'].to(study.device)).cpu())
            ids.extend(batch['ids'])
    if ids!=store.data[split]['ids'].tolist():
        raise ValueError('Classifier representation order mismatch.')
    return torch.cat(vectors).to(study.device)


def retrain_classifier(study, store, model, seed, power, directory, source_sha):
    """Kang et al. cRT; freeze all representations, reset and optimize only the linear classifier."""
    directory.mkdir(parents=True,exist_ok=True)
    train, val = embeddings(study,store,model,'train'), embeddings(study,store,model,'validation')
    y = torch.as_tensor(store.data['train']['labels'],device=study.device)
    counts = torch.bincount(y,minlength=len(study.classes)).float()
    sample_weight = counts[y].pow(-power).cpu()
    seed_everything(seed)
    classifier = nn.Linear(train.shape[-1],len(study.classes)).to(study.device)
    identity=object_hash([store.identity,source_sha,seed,power,CRT_EPOCHS])
    checkpoint,report=directory/'best.pt',directory/'result.json'
    if report.is_file():
        info=read_json(report)
        if info['identity']!=identity or info['checkpoint_sha256']!=file_hash(checkpoint):
            raise ValueError('cRT checkpoint identity mismatch.')
        classifier.load_state_dict(torch.load(checkpoint,map_location=study.device,weights_only=True))
        return classifier(val).detach().cpu().numpy(),info['best_epoch']
    opt=torch.optim.AdamW(classifier.parameters(),lr=study.config['learning_rate'],weight_decay=study.config['weight_decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=CRT_EPOCHS)
    generator=torch.Generator().manual_seed(seed)
    best,best_epoch,history=-1.,0,[]
    for epoch in range(CRT_EPOCHS):
        indices=torch.multinomial(sample_weight,len(y),replacement=True,generator=generator)
        for ix in indices.split(study.config['batch_size']):
            ix=ix.to(study.device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(classifier(train[ix]),y[ix]).backward()
            opt.step()
        schedule.step()
        logits=classifier(val).detach().cpu().numpy()
        score=classification_metrics(store.data['validation']['labels'],probabilities(logits),study.classes)['macro_f1']
        history.append({'epoch':epoch+1,'validation_macro_f1':score})
        if score>best:
            best,best_epoch=score,epoch+1
            save_checkpoint(checkpoint,classifier.state_dict())
    classifier.load_state_dict(torch.load(checkpoint,map_location=study.device,weights_only=True))
    pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
    write_json(report,{'identity':identity,'best_epoch':best_epoch,'checkpoint_sha256':file_hash(checkpoint)})
    return classifier(val).detach().cpu().numpy(),best_epoch


def run_dual_representation(run7,run12,run13,run16,prepared,features,photo_roots,images,encoder_root,output,*,image_batch=8):
    study=prepare_dual_study(run7,run12,run13,run16,prepared,features,photo_roots,images,encoder_root,output,
        'code_run18_dual_representation_v1',ARMS,__file__,image_batch=image_batch,
        extra={'bcl_temperature':BCL_TEMPERATURE,'bcl_weight':BCL_WEIGHT,'crt_epochs':CRT_EPOCHS,'crt_powers':CRT_POWERS})
    rows,frames,details,proofs=[],{},{},{}
    for seed in study.config['seeds']:
        adapted, photo, bkd, proof = adapted_photo_and_target(study,seed)
        frozen_state, frozen_sha=xray_state(study,seed,'frozen_xray_init')
        xstate,xsha=xray_state(study,seed,'adapted_xray_init')
        xrays=adapted_xrays(study,xstate)
        proofs[str(seed)]={**proof,'frozen_xray_sha256':frozen_sha,'adapted_xray_sha256':xsha}
        original=visual_store(study,adapted,study.xrays,proof)
        dual=visual_store(study,adapted,xrays,proofs[str(seed)])
        del adapted
        stages={
            'mean':(original,head_factory('mean',photo)),
            'max':(original,head_factory('max',photo)),
            'frozen_xray_max':(original,head_factory('max',photo,frozen_state['photo'])),
            'dual_max':(dual,head_factory('max',photo,xstate['photo']))}
        for stage,(store,factory) in stages.items():
            for objective in OBJECTIVES:
                evaluate_head(study,store,f'{stage}_{objective}',seed,factory,bkd,rows,frames,details)
        factory=stages['dual_max'][1]
        identity=dual.identity
        dual.identity=object_hash([identity,'dual_balanced_ce'])
        model,val,epoch=fit_head(dual,study.output/'dual_balanced_ce'/f'seed_{seed}',study.config,seed,study.device,
                                 factory,balanced=True)
        logits,ids=predict(model,val,study.config,study.device)
        record_scores(study,dual,'dual_balanced_ce',seed,logits,ids,epoch,model,rows,frames,details)
        for arm in BCL_ARMS:
            dual.identity=object_hash([identity,arm])
            model,val,epoch=fit_bcl(study,dual,study.output/arm/f'seed_{seed}',seed,factory,bkd,
                                   use_kd=arm.endswith('_bkd'),balanced_ce=arm=='dual_bcl_balanced_ce')
            logits,ids=predict(model,val,study.config,study.device)
            record_scores(study,dual,arm,seed,logits,ids,epoch,model,rows,frames,details)
        dual.identity=identity
        for source in CRT_SOURCES:
            model=factory(dual.metadata['dimensions']['student']-1,study.config,len(study.classes)).to(study.device)
            ck=study.output/source/f'seed_{seed}'/'best.pt'
            model.load_state_dict(torch.load(ck,map_location=study.device,weights_only=True))
            for power in CRT_POWERS:
                arm=f'{source}_crt{power:g}'
                logits,epoch=retrain_classifier(study,dual,model,seed,power,study.output/arm/f'seed_{seed}',file_hash(ck))
                record_scores(study,dual,arm,seed,logits,dual.data['validation']['ids'].tolist(),epoch,model,rows,frames,details)
    pairs=[(f'max_{loss}',f'{stage}_{loss}') for stage in ('frozen_xray_max','dual_max') for loss in OBJECTIVES]
    pairs += [(f'frozen_xray_max_{loss}',f'dual_max_{loss}') for loss in OBJECTIVES]
    pairs += [('dual_max_ce',a) for a in ARMS if a not in ('dual_max_ce','mean_ce','mean_bkd','max_ce','max_bkd','frozen_xray_max_ce','frozen_xray_max_bkd')]
    pairs += [('dual_max_bkd','dual_bcl_bkd'),('dual_balanced_ce','dual_bcl_balanced_ce')]
    pairs += [(source,f'{source}_crt{power:g}') for source in CRT_SOURCES for power in CRT_POWERS if source!='dual_max_ce']
    return finish_study(study,ARMS,rows,frames,details,proofs,list(dict.fromkeys(pairs)),
                        extra={'head_fits':len(BASE_ARMS+('dual_balanced_ce',)+BCL_ARMS)*len(study.config['seeds']),
                               'classifier_retraining_fits':len(CRT_SOURCES)*len(CRT_POWERS)*len(study.config['seeds'])})
