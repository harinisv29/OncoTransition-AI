"""Read-only audit of the frozen synthetic test split and FT-Transformer."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT=Path(__file__).resolve().parent
ART=ROOT/"artifacts"/"onco-transition-v1"
DATA=ROOT/"data"/"synth_mbc"
HORIZONS=(30,60,90)
METRICS=("accuracy","balanced_accuracy","precision","recall","specificity","f1","auroc","auprc","brier")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_frozen():
    checkpoint=ART/"transition-ft.pt"
    split_path=ART/"splits.json"
    dataset_path=DATA/"processed"/"model_training_dataset.csv"
    archive=json.loads((ART/"evaluation.json").read_text())
    manifest=json.loads((DATA/"metadata"/"generation_manifest.json").read_text())
    hashes={path.name:digest(path) for path in (checkpoint,split_path,dataset_path)}
    assert hashes[checkpoint.name]==archive["checkpoint_sha256"]
    assert hashes[split_path.name]==archive["split_sha256"]
    assert hashes[dataset_path.name]==manifest["sha256"]["processed\\model_training_dataset.csv"]
    split=json.loads(split_path.read_text())
    groups=[set(split[key]) for key in ("train","validation","test")]
    assert all(len(split[key])==len(group) for key,group in zip(("train","validation","test"),groups))
    assert sum(map(len,groups))==len(set.union(*groups))
    with dataset_path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert len({row["patient_id"] for row in rows})==len(rows)
    assert set.union(*groups)=={row["patient_id"] for row in rows}
    train=[row for row in rows if row["patient_id"] in groups[0]]
    test=[row for row in rows if row["patient_id"] in groups[2]]
    return archive,hashes,train,test


def native_predictions(test,checkpoint_sha256):
    import pandas as pd
    from transition_inference import load_model
    from transition_model import encode,predict
    model,config,prep=load_model(checkpoint_sha256)
    frame=pd.DataFrame(test)
    for key in ("age","line_days","metastatic_days","sites","ecog","ecog_change","toxicity","marker_change",
                "albumin","haemoglobin","hospitalizations","severity"):
        frame[key]=pd.to_numeric(frame[key].replace("",float("nan")),errors="raise")
    curve=predict(model,encode(frame,prep),config)
    return {row["patient_id"]:[float(curve[i,day//10-1,0]) for day in HORIZONS] for i,row in enumerate(test)}


def weighted_labels(train,rows,horizon):
    at_risk=len(train)
    totals=Counter(int(row["time"]) for row in train)
    censored=Counter(int(row["time"]) for row in train if row["outcome"]=="censored")
    days=sorted(totals);km=[1.]
    for day in days:
        km.append(km[-1]*(1-censored[day]/at_risk))
        at_risk-=totals[day]
    result=[]
    for row in rows:
        time,event=int(row["time"]),int(row["event"])
        decided=event>0 and time<=horizon
        observed=time>=horizon and not decided
        weight=1/max(km[bisect_left(days,time if decided else horizon)],1e-6) if decided or observed else 0.
        result.append((weight,event==1 and time<=horizon))
    return result


def metrics(groups,counts,threshold,n,baseline_positive=False):
    tn=fp=fn=tp=brier=0.
    pos=neg=roc=ap=0.
    group_stats=[]
    for probability,items in groups:
        gp=gn=0.
        for index,weight,label in items:
            value=weight*counts[index]
            if label:gp+=value
            else:gn+=value
        group_stats.append((gp,gn))
        pos+=gp;neg+=gn
        brier+=gp*(1-probability)**2+gn*probability**2
        if probability>=threshold:tp+=gp;fp+=gn
        else:fn+=gp;tn+=gn
    elapsed_positive=elapsed_negative=0.
    for gp,gn in group_stats:
        roc+=gn*(elapsed_positive+gp/2)
        elapsed_positive+=gp;elapsed_negative+=gn
        if gp:
            ap+=gp*elapsed_positive/(elapsed_positive+elapsed_negative)
    recall=tp/pos if pos else 0.
    specificity=tn/neg if neg else 0.
    return {"accuracy":(tp+tn)/(pos+neg),"balanced_accuracy":(recall+specificity)/2,
            "precision":tp/(tp+fp) if tp+fp else 0.,"recall":recall,"specificity":specificity,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            "auroc":roc/(pos*neg) if pos and neg else .5,"auprc":ap/pos if pos else 0.,"brier":brier/n,
            "confusion_ipcw":[[tn,fp],[fn,tp]],"majority_accuracy":(pos if baseline_positive else neg)/(pos+neg),
            "majority_brier":(neg if baseline_positive else pos)/n,"weighted_prevalence":pos/(pos+neg)}


def interval(values):
    values=sorted(values)
    def quantile(q):
        x=(len(values)-1)*q
        i=int(x)
        return values[i]+(x-i)*(values[min(i+1,len(values)-1)]-values[i])
    return [quantile(.025),quantile(.975)]


def audit(archive,hashes,train,test,risks,bootstrap,engine):
    assert set(risks)=={row["patient_id"] for row in test}
    result={"engine":engine,"hashes":hashes,"evaluated_patients":len(test),
            "frozen_split_counts":archive["split_counts"],"bootstrap":{"draws":bootstrap,"seed":42},
            "serving_threshold":None,"horizons":{}}
    for column,horizon in enumerate(HORIZONS):
        historical=archive["test"][str(horizon)]
        threshold=historical["threshold"]
        targets=weighted_labels(train,test,horizon)
        training=weighted_labels(train,train,horizon)
        majority_positive=sum(w for w,y in training if y)>sum(w for w,y in training if not y)
        ordered={}
        raw=[[0,0],[0,0]]
        rows=sorted(((risks[row["patient_id"]][column],i,w,y) for i,(row,(w,y)) in enumerate(zip(test,targets))),
                    reverse=True)
        for probability,i,weight,label in rows:
            assert 0<=probability<=1
            if weight:
                ordered.setdefault(probability,[]).append((i,weight,label))
                raw[int(label)][int(probability>=threshold)]+=1
        groups=list(ordered.items())
        n=len(test)
        point=metrics(groups,[1]*n,threshold,n,majority_positive)
        assert sum(map(sum,raw))==historical["known"]
        samples={key:[] for key in (*METRICS,"majority_accuracy","majority_brier")}
        rng=Random(42)
        for _ in range(bootstrap):
            counts=[0]*n
            for _ in range(n):counts[rng.randrange(n)]+=1
            score=metrics(groups,counts,threshold,n,majority_positive)
            for name in samples:samples[name].append(score[name])
        result["horizons"][str(horizon)]={"historical_audit_threshold":threshold,"known":historical["known"],
            "censored_before_horizon":n-historical["known"],"metrics":point,"confusion_unweighted":raw,
            "majority_class":"positive" if majority_positive else "negative",
            "ci95":{key:interval(values) for key,values in samples.items()},
            "archived":{key:historical[key] for key in (*[key for key in METRICS if key!="balanced_accuracy"],"ci95","confusion_ipcw","predicted")},
            "mean_prediction":sum(row[0] for row in rows)/n}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-predictions",type=Path,help="Independent numeric replay, JSON rows [patient ID, p30, p60, p90]")
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.bootstrap<1:
        parser.error("--bootstrap must be positive")
    archive,hashes,train,test=load_frozen()
    if args.reference_predictions:
        rows=[json.loads(line) for line in args.reference_predictions.read_text().splitlines() if line.strip()]
        risks={row[0]:row[1:] for row in rows}
        assert len(rows)==len(risks) and all(len(row)==3 for row in risks.values())
        engine="Independent V8 numerical replay of frozen weights; native parity not exercised in this environment"
    else:
        risks=native_predictions(test,hashes["transition-ft.pt"])
        engine="Native PyTorch CPU inference via the application serving code"
    result=audit(archive,hashes,train,test,risks,args.bootstrap,engine)
    assert digest(ART/"transition-ft.pt")==hashes["transition-ft.pt"]
    assert digest(ART/"splits.json")==hashes["splits.json"]
    assert digest(DATA/"processed"/"model_training_dataset.csv")==hashes["model_training_dataset.csv"]
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
