"""Frozen predictions and additive permutation SHAP on the probability scale."""
from functools import lru_cache
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from transition_data import ART,NUM,CAT
from transition_model import FTTransformer,predict,encode


@lru_cache(maxsize=2)
def load_model(digest):
    path=ART/"transition-ft.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Checkpoint integrity failure")
    torch.set_num_threads(4)
    data=torch.load(path,map_location="cpu",weights_only=True)
    m=FTTransformer(data["config"],data["prep"])
    m.load_state_dict(data["weights"])
    return m.eval(),data["config"],data["prep"]


def model_output(features,digest,explain=True):
    model,cfg,prep=load_model(digest)
    columns=(*NUM,*CAT)
    row=pd.DataFrame([features],columns=columns)
    actual=predict(model,encode(row,prep),cfg)[0]
    if not explain: return actual,None
    bg=pd.read_json(ART/"background.json").reindex(columns=columns)
    x,c=encode(row,prep)
    bx,bc=encode(bg,prep)
    orders=np.random.default_rng(42).permutation(len(columns))
    choices=np.random.default_rng(43)
    orders=[orders,orders[::-1]]
    for _ in range(5):
        candidate=choices.permutation(len(columns))
        orders.extend([candidate,candidate[::-1]])
    numeric=[]; categorical=[]
    for order in orders:
        a,b=bx.copy(),bc.copy()
        numeric.append(a.copy());categorical.append(b.copy())
        for index in order:
            if index<len(NUM): a[:,index]=x[0,index]
            else: b[:,index-len(NUM)]=c[0,index-len(NUM)]
            numeric.append(a.copy());categorical.append(b.copy())
    estimate=predict(model,(np.concatenate(numeric),np.concatenate(categorical)),cfg)[:,-1,0]
    paths=estimate.reshape(len(orders),len(columns)+1,len(bg)).mean(2)
    deltas=np.zeros(len(columns))
    for order,delta in zip(orders,np.diff(paths,axis=1)):
        deltas[order]+=delta/len(orders)
    baseline=float(paths[:,0].mean())
    residual=float(actual[-1,0]-baseline-deltas.sum())
    if abs(residual)>1e-6: raise ValueError("SHAP additivity check failed")
    return actual,{"baseline":baseline,"residual":residual,"target":"90-day initiation before death",
                   "scale":"absolute probability","contributions":[{"feature":key,"value":features.get(key),
                       "shap":float(delta),"direction":"increase" if delta>0 else "decrease" if delta<0 else "neutral"}
                    for key,delta in zip(columns,deltas)]}
