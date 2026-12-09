"""Validation-selected training; atomic epoch checkpoints and deterministic resume."""
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from obc_lt.common import file_hash, save_json, start_run, finish_run, load_config
from obc_lt.data.dataset import CharacterDataset, make_loader
from obc_lt.models.resnet import ResNetClassifier, restore_checkpoint
from obc_lt.evaluation.metrics import classification_metrics


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)


def atomic_torch(value, path):
    path=Path(path); temp=path.with_suffix('.tmp')
    torch.save(value,temp); os.replace(temp,path)


def write_train_log(out, logs):
    if not logs: return
    with open(Path(out)/'train_log.csv.tmp','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(logs[0])); writer.writeheader(); writer.writerows(logs)
    os.replace(Path(out)/'train_log.csv.tmp',Path(out)/'train_log.csv')


def export_outputs(model,loader,device):
    logits,features,labels,paths=[],[],[],[]
    model.eval()
    with torch.inference_mode():
        for x,y,p in loader:
            z,f=model(x.to(device))
            logits.append(z.cpu().numpy()); features.append(f.cpu().numpy()); labels.append(y.numpy()); paths.extend(p)
    result={'logits':np.concatenate(logits),'features':np.concatenate(features),'labels':np.concatenate(labels),'paths':np.asarray(paths)}
    if not np.isfinite(result['logits']).all() or not np.isfinite(result['features']).all(): raise ValueError('Non-finite exported model output')
    return result


def validate_output(values, frame, name, nclasses):
    expected=frame[frame.split==name]
    if values['paths'].tolist()!=expected.path.tolist(): raise ValueError('Output path/order mismatch')
    if len(set(values['paths']))!=len(expected): raise ValueError('Duplicate output path')
    if not np.array_equal(values['labels'],expected.label.to_numpy()): raise ValueError('Label mismatch')
    if len(np.unique(values['labels']))!=nclasses: raise ValueError('Missing class')
    if values['logits'].shape!=(len(expected),nclasses) or values['features'].shape!=(len(expected),512): raise ValueError('Output shape mismatch')
    if not np.isfinite(values['logits']).all() or not np.isfinite(values['features']).all(): raise ValueError('Nonfinite output')


def train(config_path,split_seed,train_seed,run_dir=None,resume=False,stop_after_epoch=None):
    cfg=load_config(config_path)
    if resume:
        out=Path(run_dir)
        previous=yaml.safe_load((out/'config.yaml').read_text())
        if {k:v for k,v in cfg.items() if k not in (('epochs','defer_export') if cfg['purpose']=='development' else ())}!={k:v for k,v in previous.items() if k not in (('epochs','defer_export') if cfg['purpose']=='development' else ())}: raise ValueError('Resume config changed')
        if cfg['epochs']!=previous['epochs'] and cfg['purpose']!='development': raise ValueError('Only development can extend epochs')
        env=json.loads((out/'env.json').read_text())
        if env['split_seed']!=split_seed or env['train_seed']!=train_seed: raise ValueError('Resume seed mismatch')
        save_json(out/'env.json',dict(env,status='resuming'))
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True))
    else:
        cfg,out,env=start_run(config_path,split_seed,train_seed,run_dir)
    if (out/'TRAIN_COMPLETE.json').exists(): return out
    try:
        seed_everything(train_seed)
        torch.set_num_threads(cfg.get('cpu_threads',4))
        device=cfg.get('device','cuda')
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
        split_path=Path(cfg['split_template'].format(split_seed=split_seed))
        frame=pd.read_csv(split_path,dtype={'class_id':str})
        nclasses=frame.label.nunique()
        if cfg['purpose'] in ('formal','development','gpu_pilot_not_formal') and nclasses!=1466: raise ValueError('Main experiment requires C=1466')
        if frame.groupby('dup_group').split.nunique().max()!=1: raise ValueError('Duplicate-group leakage')
        if resume and env['split_sha256']!=file_hash(split_path): raise ValueError('Resume split changed')
        env.update(gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,device=device,split_sha256=file_hash(split_path),
                   purpose=cfg['purpose'],test_exported=False,precision='FP32',status='running',pid=os.getpid())
        source_files=sorted(list(Path('src/obc_lt').rglob('*.py'))+list(Path('scripts').glob('*.py')))
        env['source_hashes']={str(p):file_hash(p) for p in source_files}
        env['weight_sha256']=file_hash('data/cache/torch/hub/checkpoints/resnet18-f37072fd.pth') if cfg['pretrained'] else None
        env['torch_version']=str(torch.__version__)
        env['cuda_version']=torch.version.cuda
        env['CUBLAS_WORKSPACE_CONFIG']=os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        if cfg['purpose']=='formal':
            protocol=json.loads(Path('experiments/overnight/protocol.json').read_text())
            if cfg!=protocol['config'] or env['source_hashes']!=protocol['source_hashes']: raise ValueError('Frozen protocol/code changed')
            env['protocol_hash']=protocol['protocol_hash']
        save_json(out/'env.json',env)
        size=cfg['image_size']; batch=cfg['batch_size']; workers=cfg.get('workers',0)
        trainset=CharacterDataset(cfg['raw_dir'],split_path,'train',size,augment=True)
        valset=CharacterDataset(cfg['raw_dir'],split_path,'val',size)
        valloader=make_loader(valset,batch,train_seed,False,workers)
        model=ResNetClassifier(nclasses,cfg['architecture'],cfg['pretrained']).to(device)
        initial=model.classifier.weight.detach().clone()
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        best=-1.0; logs=[]; first=1
        if resume and (out/'last.pt').exists():
            state=torch.load(out/'last.pt',map_location=device,weights_only=False) # own trusted checkpoint only
            model.load_state_dict(state['state_dict']); optimizer.load_state_dict(state['optimizer'])
            best=state['best']; logs=state['logs']; first=state['epoch']+1
            if [r['epoch'] for r in logs]!=list(range(1,state['epoch']+1)): raise ValueError('Checkpoint history is incomplete')
            # last.pt is the commit journal; CSV can lag it if interruption falls between replacements.
            write_train_log(out,logs)
            save_json(out/'log_recovery.json',{'checkpoint_epoch':state['epoch'],'csv_epochs':[r['epoch'] for r in logs],'rebuilt_from_last_checkpoint':True})
            if (out/'TRAIN_COMPLETE.json').exists(): return out
        for epoch in range(first,cfg['epochs']+1):
            # Epoch-specific seed makes restarting an incomplete epoch reproducible, including worker augmentation.
            epoch_seed=train_seed*100003+epoch
            seed_everything(epoch_seed)
            trainloader=make_loader(trainset,batch,epoch_seed,True,workers)
            began=time.perf_counter(); model.train(); loss_sum=0; seen=0
            if device=='cuda': torch.cuda.reset_peak_memory_stats()
            for step,(x,y,_) in enumerate(trainloader,1):
                x,y=x.to(device),y.to(device)
                optimizer.zero_grad(set_to_none=True)
                z,_=model(x); loss=torch.nn.functional.cross_entropy(z,y)
                if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
                loss.backward(); optimizer.step()
                loss_sum+=loss.item()*len(y); seen+=len(y)
                if step==1 or step%50==0:
                    save_json(out/'progress.json',{'pid':os.getpid(),'epoch':epoch,'batch':step,'batches':len(trainloader),'seen':seen,'time':time.time()})
            outputs=export_outputs(model,valloader,device)
            metrics=classification_metrics(outputs['labels'],outputs['logits'].argmax(axis=1),nclasses)
            if metrics['covered_classes']!=nclasses: raise ValueError('Missing validation class')
            if device=='cuda': torch.cuda.synchronize()
            record={'epoch':epoch,'train_loss':loss_sum/seen,'val_balanced_accuracy':metrics['balanced_accuracy'],
                    'epoch_seconds':time.perf_counter()-began,'peak_cuda_bytes':int(torch.cuda.max_memory_allocated()) if device=='cuda' else 0}
            logs.append(record)
            if metrics['balanced_accuracy']>best:
                best=metrics['balanced_accuracy']
                atomic_torch({'state_dict':model.state_dict(),'architecture':cfg['architecture'],'num_classes':nclasses,
                    'image_size':size,'normalization':'ImageNet RGB mean/std','epoch':epoch,'split_seed':split_seed,'train_seed':train_seed,
                    'split_sha256':env['split_sha256'],'class_ids':frame.groupby('label').class_id.first().astype(str).to_dict()},out/'best.pt')
            atomic_torch({'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'logs':logs,
                          'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                          'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,'epoch_seed':epoch_seed},out/'last.pt')
            write_train_log(out,logs)
            print(record,flush=True)
            if stop_after_epoch==epoch:
                save_json(out/'interruption_probe.json',{'epoch':epoch,'last_sha256':file_hash(out/'last.pt')})
                return out
        if cfg.get('defer_export',False):
            save_json(out/'epochs_complete.json',{'epochs':len(logs),'best':best})
            return out
        restored,checkpoint=restore_checkpoint(out/'best.pt',device)
        (out/'outputs').mkdir(exist_ok=True)
        names=['train','val']+(['test'] if cfg.get('export_test',False) else [])
        checks={}
        for name in names:
            dataset=CharacterDataset(cfg['raw_dir'],split_path,name,size,augment=False)
            loader=make_loader(dataset,batch,train_seed,False,workers)
            values=export_outputs(restored,loader,device)
            validate_output(values,frame,name,nclasses)
            # Re-run first batch independently after checkpoint restore, compare saved export.
            x,_,_=next(iter(loader))
            with torch.inference_mode(): zz,ff=restored(x.to(device))
            np.testing.assert_allclose(zz.cpu().numpy(),values['logits'][:len(x)],rtol=1e-5,atol=1e-5)
            np.testing.assert_allclose(ff.cpu().numpy(),values['features'][:len(x)],rtol=1e-5,atol=1e-5)
            target=out/'outputs'/('{}.npz'.format(name))
            with open(str(target)+'.tmp','wb') as f: np.savez_compressed(f,**values)
            os.replace(str(target)+'.tmp',target)
            checks[name]={'sha256':file_hash(target),'N':len(values['labels']),'zero_features':int((np.linalg.norm(values['features'],axis=1)==0).sum()),'restore_match':True,'dtype':str(values['features'].dtype)}
        save_json(out/'selection.json',{'checkpoint_rule':'maximum validation balanced accuracy; ties choose earliest epoch',
                   'selected_epoch':checkpoint['epoch'],'validation_balanced_accuracy':best,'test_used_for_selection':False})
        env.update(epoch_seconds=[r['epoch_seconds'] for r in logs],test_exported=cfg.get('export_test',False),
                   classifier_updated=not torch.equal(initial,model.classifier.weight),output_validation=checks)
        finish_run(out,env)
        save_json(out/'TRAIN_COMPLETE.json',{'outputs':checks,'epochs':len(logs),'best_sha256':file_hash(out/'best.pt')})
        return out
    except BaseException as e:
        finish_run(out,env,e)
        raise
