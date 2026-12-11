"""Select a synthetic competing-risk FT-Transformer on CUDA and evaluate once."""
import json, hashlib, subprocess
from time import perf_counter
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score,average_precision_score,roc_curve,precision_recall_curve,
                             confusion_matrix)
from transition_data import DATA,ART,GRID,HORIZONS,NUM,CAT
from transition_model import FTTransformer,prep,encode,predict,targets,objective


def splits():
    primary=pd.read_csv(DATA/"processed"/"model_training_dataset.csv")
    stress=pd.read_csv(DATA/"processed"/"stress_test_dataset.csv")
    assert primary.patient_id.is_unique and stress.patient_id.is_unique
    assert not set(primary.patient_id)&set(stress.patient_id)
    dev,test=train_test_split(primary,test_size=.15,stratify=primary.outcome,random_state=42)
    train,val=train_test_split(dev,test_size=.15/.85,stratify=dev.outcome,random_state=42)
    assert sum(len(x) for x in (train,val,test))==len(set(train.patient_id)|set(val.patient_id)|set(test.patient_id))
    return train,val,test,stress


def weights(train,frame,horizon):
    times=train.time.to_numpy()
    days=np.unique(times)
    n=np.array([(times>=d).sum() for d in days])
    cens=np.array([((times==d)&(train.outcome=="censored")).sum() for d in days])
    km=np.r_[1.,np.cumprod(1-cens/n)]
    exp=frame.time.to_numpy()
    event=frame.event.to_numpy()
    decided=(event>0)&(exp<=horizon)
    observed=(exp>=horizon)&~decided
    w=np.where(decided,1/np.maximum(km[np.searchsorted(days,exp,side="left")],1e-6),
               np.where(observed,1/max(km[np.searchsorted(days,horizon,side="left")],1e-6),0))
    return w,(event==1)&(exp<=horizon)


def aj(frame):
    s=1.; state=np.zeros(2); path=[]
    for day in range(91):
        at_risk=(frame.time>=day).sum()
        if at_risk:
            hazards=np.array([((frame.time==day)&(frame.event==k)).sum()/at_risk for k in (1,2)])
            state+=s*hazards
            s*=1-hazards.sum()
        if day in GRID: path.append([*state,s])
    return np.array(path)


def metrics(train,frame,risk,horizon,bootstrap=0,threshold=.25):
    w,y=weights(train,frame,horizon)
    valid=w>0
    w,y,p=w[valid],y[valid],np.asarray(risk)[valid]
    confusion=confusion_matrix(y,p>=threshold,sample_weight=w,labels=[False,True])
    tn,fp,fn,tp=confusion.ravel()
    fpr,tpr,_=roc_curve(y,p,sample_weight=w)
    precision,recall,_=precision_recall_curve(y,p,sample_weight=w)
    bins=np.searchsorted(np.unique(np.quantile(p,[.2,.4,.6,.8])),p)
    calibration=[{"predicted":float(np.average(p[bins==i],weights=w[bins==i])),
                  "observed":float(np.average(y[bins==i],weights=w[bins==i])),"n":int((bins==i).sum())}
                 for i in np.unique(bins)]
    out={"auroc":roc_auc_score(y,p,sample_weight=w),"auprc":average_precision_score(y,p,sample_weight=w),
         "brier":float(np.sum(w*(y-p)**2)/len(frame)),"known":int(valid.sum()),
         "observed":float(aj(frame)[horizon//10-1,0]),"predicted":float(np.asarray(risk).mean()),
         "calibration":calibration,"roc":[fpr.tolist(),tpr.tolist()],"pr":[recall.tolist(),precision.tolist()],
         "accuracy":(tp+tn)/(tp+tn+fp+fn),"precision":tp/max(tp+fp,1e-8),"recall":tp/max(tp+fn,1e-8),
         "specificity":tn/max(tn+fp,1e-8),"f1":2*tp/max(2*tp+fp+fn,1e-8),"threshold":threshold,
         "confusion_ipcw":confusion.tolist()}
    out["calibration_error"]=abs(out["observed"]-out["predicted"])
    if bootstrap:
        rng=np.random.default_rng(42)
        samples=[]
        for _ in range(bootstrap):
            i=rng.integers(len(y),size=len(y))
            if y[i].min()!=y[i].max():
                samples.append((roc_auc_score(y[i],p[i],sample_weight=w[i]),
                                average_precision_score(y[i],p[i],sample_weight=w[i])))
        out["ci95"]=dict(zip(("auroc","auprc"),np.percentile(samples,[2.5,97.5],axis=0).T.tolist()))
    return out


def run():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    started=perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    ART.mkdir(parents=True,exist_ok=True)
    if (ART/"evaluation.json").exists(): raise RuntimeError("Frozen evaluation already exists")
    train,val,test,stress=splits()
    p=prep(train)
    val_encoded=encode(val,p)
    bg=train.sample(12,random_state=42)[list(NUM)+list(CAT)]
    bg.to_json(ART/"background.json",orient="records")
    manifest={name:sorted(frame.patient_id) for name,frame in zip(("train","validation","test"),(train,val,test))}
    (ART/"splits.json").write_text(json.dumps(manifest),encoding="utf-8")
    trial_results=[]
    telemetry=[]
    best=None
    def train_trial(trial):
        nonlocal best
        cfg={"width":trial.suggest_categorical("width",[24,40,64]),"heads":trial.suggest_categorical("heads",[2,4]),
             "layers":trial.suggest_int("layers",2,3),"dropout":trial.suggest_float("dropout",.08,.24),
             "lr":trial.suggest_float("lr",.0003,.0018,log=True),"decay":trial.suggest_float("decay",.001,.025,log=True),
             "batch":trial.suggest_categorical("batch",[256,512]),"days":trial.suggest_categorical("days",[10,30])}
        torch.manual_seed(42)
        model=FTTransformer(cfg,p).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10)
        scaler=torch.amp.GradScaler("cuda")
        x,c=[torch.as_tensor(k,device="cuda") for k in encode(train,p)]
        y=torch.tensor(targets(train,cfg["days"]),device="cuda")
        vx,vc=[torch.as_tensor(k,device="cuda") for k in val_encoded]
        vy=torch.tensor(targets(val,cfg["days"]),device="cuda")
        curves_weights=[weights(train,val,h) for h in HORIZONS]
        records=[]
        winner=None
        for epoch in range(10):
            model.train()
            losses=[]
            for ix in torch.randperm(len(train),device="cuda").split(cfg["batch"]):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    loss=objective(model(x[ix],c[ix]),y[ix])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.detach())
            schedule.step()
            model.eval()
            curve=predict(model,val_encoded,cfg,"cuda")
            valid_brier=np.mean([np.mean(w*(y0-curve[:,h//10-1,0])**2)
                                 for h,(w,y0) in zip(HORIZONS,curves_weights)])
            with torch.inference_mode():
                losses_val=[objective(model(xx,cc),yy).item() for xx,cc,yy in zip(vx.split(512),vc.split(512),vy.split(512))]
            records.append({"epoch":epoch+1,"loss":float(torch.stack(losses).mean()),
                            "validation_loss":float(np.mean(losses_val)),"validation_brier":float(valid_brier)})
            try:
                value=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],
                                              text=True,timeout=3).strip().split(",")
                telemetry.append([int(v) for v in value])
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            if winner is None or valid_brier<winner[0]:
                winner=(valid_brier,epoch+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            elif epoch+1-winner[1]>=3: break
        trial_results.append({"config":cfg,"epochs":records,"best_epoch":winner[1],"best_brier":winner[0]})
        print("trial",trial.number,"validation Brier",winner[0],flush=True)
        if best is None or winner[0]<best[0]:
            best=(winner[0],cfg,winner[2],records,winner[1])
        return winner[0]
    study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({"width":24,"heads":2,"days":10,"batch":512,"layers":2,"lr":.0015})
    study.enqueue_trial({"width":40,"heads":4,"days":30,"batch":512,"layers":2,"lr":.001})
    study.enqueue_trial({"width":64,"heads":4,"days":10,"batch":512,"layers":3,"lr":.0006})
    study.optimize(train_trial,n_trials=3)
    _,cfg,state,log,epoch=best
    path=ART/"transition-ft.pt"
    torch.save({"config":cfg,"prep":p,"weights":state},path)
    model=FTTransformer(cfg,p).cuda()
    model.load_state_dict(state)
    model.eval()
    output={"dataset":"Synth-MBC-50K","synthetic":True,"device":torch.cuda.get_device_name(),
            "peak_mib":torch.cuda.max_memory_allocated()/2**20,
            "gpu_utilization_samples":telemetry,"training_seconds":perf_counter()-started,
            "config":cfg,"selected_epoch":epoch,"training":log,"trials":trial_results,
            "split_counts":{k:len(v) for k,v in manifest.items()},
            "split_sha256":hashlib.sha256((ART/"splits.json").read_bytes()).hexdigest(),
            "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    for label,frame in (("test",test),("stress",stress)):
        curve=predict(model,encode(frame,p),cfg,"cuda")
        output[label]={h:metrics(train,frame,curve[:,h//10-1,0],h,150) for h in HORIZONS}
        output[label]["observed_curve"]=aj(frame).tolist()
        output[label]["mean_curve"]=curve.mean(0).tolist()
        output[label]["outcomes"]=frame.outcome.value_counts().to_dict()
        if label=="test":
            sample=encode(frame.iloc[:256],p)
            gpu=predict(model,sample,cfg,"cuda")
            cpu=predict(model.cpu(),sample,cfg,"cpu")
            np.testing.assert_allclose(gpu,cpu,atol=5e-5,rtol=1e-4)
            output["cpu_cuda_max_abs_error"]=float(abs(cpu-gpu).max())
            model.cuda()
            output["subgroups"]={group:metrics(train,frame[frame.subtype==group],curve[frame.subtype==group,-1,0],90)
                                 for group in CAT["subtype"]}
            output["ablation"]={}
            for field in ("response","ecog","toxicity","marker_change","sites"):
                changed=frame.copy()
                changed[field]=None
                prob=predict(model,encode(changed,p),cfg,"cuda")[:,-1,0]
                output["ablation"][field]=metrics(train,frame,prob,90)["brier"]-output[label][90]["brier"]
    (ART/"evaluation.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print("Synthetic FT metrics",[(h,output["test"][h]["auroc"]) for h in HORIZONS],flush=True)

if __name__=="__main__": run()
