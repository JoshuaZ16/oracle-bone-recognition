"""Finite, locked, SSH-independent experiment queue. Re-enter to recover failed work."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import yaml
import pandas as pd
from obc_lt.common import save_json, file_hash

ROOT=Path('experiments/overnight')


def event(kind, **fields):
    ROOT.mkdir(parents=True,exist_ok=True)
    with open(ROOT/'events.jsonl','a') as f: f.write(json.dumps(dict(time=time.time(),event=kind,**fields),ensure_ascii=False)+'\n')


def status(task, **fields):
    save_json(ROOT/'status.json',dict(task=task,pid=os.getpid(),time=time.time(),**fields))


def call_train(config, out, split, seed, interrupt=False):
    out=Path(out)
    # A scheduler may have died while its detached training child survived. Adopt its wait.
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args=(proc/'cmdline').read_bytes().split(b'\0')
            words=[x.decode() for x in args if x]
        except (OSError,UnicodeError): continue
        if 'scripts/train.py' in words and '--run-dir' in words and words[words.index('--run-dir')+1]==str(out):
            pid=int(proc.name);event('adopt_live_training',run=str(out),child_pid=pid)
            while proc.exists():
                try:
                    if (proc/'stat').read_text().split()[2]=='Z': break
                except OSError: break
                progress={}
                try:progress=json.loads((out/'progress.json').read_text())
                except (FileNotFoundError,json.JSONDecodeError):pass
                status(out.name,child_pid=pid,adopted=True,progress=progress)
                time.sleep(5)
    if (out/'TRAIN_COMPLETE.json').exists():
        event('skip_complete_training',run=str(out)); return
    cmd=[sys.executable,'-I','scripts/train.py','--config',str(config),'--split-seed',str(split),'--train-seed',str(seed),'--run-dir',str(out)]
    if (out/'env.json').exists(): cmd+=['--resume']
    for attempt in range(1,4):
        out.parent.mkdir(parents=True,exist_ok=True)
        logfile=ROOT/(out.name+'.log')
        with open(logfile,'a') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            event('start_training',run=str(out),child_pid=p.pid,command=cmd,attempt=attempt)
            killed=False
            while p.poll() is None:
                progress={}
                try: progress=json.loads((out/'progress.json').read_text())
                except (FileNotFoundError,json.JSONDecodeError): pass
                status(out.name,child_pid=p.pid,progress=progress,log=str(logfile))
                if interrupt and not (ROOT/'resume_verified.json').exists() and progress.get('pid')==p.pid and progress.get('epoch',0)==2 and progress.get('batch',0)>=50:
                    os.killpg(p.pid,signal.SIGKILL); killed=True
                    event('intentional_sigkill',run=str(out),progress=progress)
                    break
                time.sleep(5)
            code=p.wait()
        if killed:
            import torch
            last=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
            assert last['epoch']==1
            save_json(ROOT/'resume_verified.json',{'interrupted_epoch':2,'checkpoint_epoch':1,'signal':'SIGKILL','killed_pid':p.pid,'checkpoint_sha256':file_hash(out/'last.pt'),'pending_resume':True})
            interrupt=False
            if '--resume' not in cmd: cmd+=['--resume']
            continue
        if code==0:
            if (ROOT/'resume_verified.json').exists() and out.name=='health_s42_t0':
                records=pd.read_csv(out/'train_log.csv')
                assert records.epoch.tolist()==[1,2]
                evidence=json.loads((ROOT/'resume_verified.json').read_text()); evidence.update(pending_resume=False,epochs=records.epoch.tolist(),outputs_validated=(out/'TRAIN_COMPLETE.json').exists())
                save_json(ROOT/'resume_verified.json',evidence)
            event('training_finished',run=str(out)); return
        event('training_error',run=str(out),returncode=code,attempt=attempt)
        if '--resume' not in cmd: cmd+=['--resume']
        time.sleep(5)
    raise RuntimeError('Training failed after bounded retries: '+str(out))


def snapshot():
    files=sorted(list(Path('src/obc_lt').rglob('*.py'))+list(Path('scripts').glob('*.py')))
    hashes={str(p):file_hash(p) for p in files}
    return hashes,hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=open(ROOT/'queue.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    event('queue_start',pid=os.getpid())
    base=yaml.safe_load(Path('experiments/configs/resnet18_pilot.yaml').read_text())
    pilot=ROOT/'health.yaml'; pilot.write_text(yaml.safe_dump(base))
    call_train(pilot,'experiments/runs/health_s42_t0',42,0,interrupt=True)
    dev=ROOT/'development.yaml'
    protocol_path=ROOT/'protocol.json'
    if not protocol_path.exists():
        decisions=[]
        for epochs in (30,60,90):
            cfg=dict(base,purpose='development',epochs=epochs,defer_export=True)
            dev.write_text(yaml.safe_dump(cfg))
            call_train(dev,'experiments/runs/development_s42_t2026',42,2026)
            history=pd.read_csv('experiments/runs/development_s42_t2026/train_log.csv')
            gain=float(history.val_balanced_accuracy.iloc[epochs-5:epochs].max()-history.val_balanced_accuracy.iloc[:epochs-5].max())
            decisions.append({'E':epochs,'gain':gain,'extend':gain>=.005 and epochs<90})
            event('development_decision',**decisions[-1])
            if gain<.005 or epochs==90: break
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].plot(history.epoch,history.train_loss);axes[0].set(xlabel='Epoch',ylabel='Train cross entropy')
        axes[1].plot(history.epoch,history.val_balanced_accuracy*100);axes[1].set(xlabel='Epoch',ylabel='Validation balanced accuracy (%)')
        fig.tight_layout();fig.savefig(ROOT/'development_curves.png',dpi=200);fig.savefig(ROOT/'development_curves.pdf');plt.close(fig)
        cfg.update(defer_export=False)
        dev.write_text(yaml.safe_dump(cfg))
        call_train(dev,'experiments/runs/development_s42_t2026',42,2026)
        formal=dict(base,purpose='formal',epochs=epochs,export_test=True)
        formal_path=ROOT/'formal.yaml'; formal_path.write_text(yaml.safe_dump(formal))
        hashes,codehash=snapshot()
        import tarfile
        with tarfile.open(ROOT/'source_snapshot.tar.gz','w:gz') as archive:
            for path in hashes: archive.add(path,arcname=path)
            for path in ['选题与实验方案.md','主线实验执行规格.md','无人值守训练执行书.md',str(formal_path)]: archive.add(path,arcname=path)
        protocol={'version':'obc-main-v2','config':formal,'code_sha256':codehash,'source_hashes':hashes,
                  'split_hashes':{str(s):file_hash('data/meta/splits/split_s{}/split.csv'.format(s)) for s in (42,43,44)},
                  'metadata_hashes':{str(p):file_hash(p) for p in [Path('data/meta/manifest.csv')]+[p for s in (42,43,44) for p in Path('data/meta/splits/split_s{}'.format(s)).iterdir() if p.is_file()]},
                  'group_thresholds':{'tail_max':20,'head_min':80},
                  'source_archive_sha256':file_hash(ROOT/'source_snapshot.tar.gz'),
                  'weight_sha256':file_hash('data/cache/torch/hub/checkpoints/resnet18-f37072fd.pth'),
                  'development_decisions':decisions,'development_seed':2026,'tau_grid':[0,.25,.5,.75,1,1.5,2],
                  'prototype':'L2 each train feature; class arithmetic mean; L2 prototype; cosine query; epsilon=1e-12',
                  'checkpoint':'max validation BA; earliest tie','normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},'precision':'FP32',
                  'augmentation':{'RandomAffine_degrees':8,'translate':[.04,.04],'fill':255,'export_augmentation':False},
                  'optimizer':{'name':'AdamW','lr':.0003,'weight_decay':.0001,'betas':[.9,.999],'scheduler':None},
                  'baseline':{'PCA':[64,128],'k':[1,3,5],'pca_seed':0},
                  'matrix':[[s,t] for s in (42,43,44) for t in (0,1,2)]}
        protocol['protocol_hash']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        save_json(protocol_path,protocol); event('protocol_frozen',protocol_hash=protocol['protocol_hash'])
    protocol=json.loads(protocol_path.read_text())
    tasks=[]
    for split,seed in protocol['matrix']:
        tasks.append({'split_seed':split,'train_seed':seed,'run':'experiments/runs/main_v2_s{}_t{}'.format(split,seed),'key':[protocol['protocol_hash'],split,seed],'state':'evaluated' if (Path('experiments/runs/main_v2_s{}_t{}'.format(split,seed))/'EVAL_COMPLETE.json').exists() else 'pending'})
    save_json(ROOT/'queue.json',{'protocol_hash':protocol['protocol_hash'],'tasks':tasks,'baseline_splits':[42,43,44]})
    for task in tasks:
        task['state']='training_or_resuming'
        save_json(ROOT/'queue.json',{'protocol_hash':protocol['protocol_hash'],'tasks':tasks,'baseline_splits':[42,43,44]})
        call_train(ROOT/'formal.yaml',task['run'],task['split_seed'],task['train_seed'])
        subprocess.run([sys.executable,'-I','scripts/evaluate.py','--run',task['run'],'--protocol',str(protocol_path)],check=True)
        task['state']='evaluated'
        save_json(ROOT/'queue.json',{'protocol_hash':protocol['protocol_hash'],'tasks':tasks,'baseline_splits':[42,43,44]})
    for split in (42,43,44):
        subprocess.run([sys.executable,'-I','scripts/run_baseline_final.py','--split-seed',str(split),'--protocol',str(protocol_path)],check=True)
    subprocess.run([sys.executable,'-I','scripts/aggregate.py','--manifest',str(ROOT/'queue.json'),'--out','experiments/results/main_v2'],check=True)
    subprocess.run([sys.executable,'-I','scripts/audit_experiment.py','--protocol',str(protocol_path),'--manifest',str(ROOT/'queue.json'),'--out',str(ROOT/'artifact_audit.json')],check=True)
    status('compute_finished',state='awaiting_local_sync_visual_and_analysis_review')
    event('queue_compute_finished')


if __name__=='__main__':
    try: main()
    except BaseException as e:
        status('failed',error=repr(e)); event('queue_error',error=repr(e)); raise
