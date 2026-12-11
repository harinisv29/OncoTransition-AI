"""FT-Transformer for fictional second-line initiation and competing mortality."""
import numpy as np
import torch
from torch import nn
from transition_data import NUM,CAT,GRID


def prep(data):
    columns=data[list(NUM)]
    values=columns.to_numpy(np.float32)
    return {"center":np.nanmedian(values,axis=0).tolist(),
            "scale":np.maximum(np.nanstd(values,axis=0),1e-5).tolist(),
            "categories":{name:sorted(set(data[name].dropna())&set(options)) for name,options in CAT.items()}}


def encode(data,p):
    values=data.reindex(columns=NUM).to_numpy(np.float32)
    mask=~np.isfinite(values)
    x=np.clip((values-np.array(p["center"]))/np.array(p["scale"]),-8,8)
    x=np.stack((np.where(mask,0,x),mask),axis=-1).astype(np.float32)
    c=np.stack([data.reindex(columns=[name])[name].map({v:i+1 for i,v in enumerate(p["categories"][name])})
                .fillna(0).to_numpy(np.int64) for name in CAT],axis=-1)
    return x,c


class FTTransformer(nn.Module):
    def __init__(self,config,p):
        super().__init__()
        width=config["width"]
        self.weight=nn.Parameter(torch.empty(len(NUM),2,width))
        nn.init.normal_(self.weight,std=.08)
        self.bias=nn.Parameter(torch.zeros(len(NUM),width))
        self.categories=nn.ModuleList(nn.Embedding(len(p["categories"][k])+1,width) for k in CAT)
        self.cls=nn.Parameter(torch.zeros(1,1,width))
        layer=nn.TransformerEncoderLayer(width,config["heads"],width*2,config["dropout"],
                                         activation="gelu",batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,config["layers"],enable_nested_tensor=False)
        self.bins=90//config["days"]
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,self.bins*3))
        with torch.no_grad():
            self.head[-1].bias.reshape(-1,3)[:,1:].fill_(-3.4 if self.bins==9 else -2.5)

    def forward(self,x,c):
        return self.head(self.encoder(torch.cat((self.cls.expand(len(x),-1,-1),
                           torch.einsum("bnk,nkd->bnd",x,self.weight)+self.bias,
                           torch.stack([e(c[:,i]) for i,e in enumerate(self.categories)],dim=1)),dim=1))[:,0]).reshape(len(x),self.bins,3)


def curves(logits,days):
    p=logits.double().softmax(-1)
    if days==30:
        remain=p[...,:1].pow(1/3)
        p=torch.cat((remain,(1-remain)*p[...,1:]/p[...,1:].sum(-1,keepdim=True)),dim=-1).repeat_interleave(3,dim=1)
    s=p[...,0].cumprod(1)
    at_risk=torch.cat((torch.ones_like(s[:,:1]),s[:,:-1]),dim=1)
    result=torch.cat(((at_risk[...,None]*p[...,1:]).cumsum(1),s[...,None]),dim=-1).cpu().numpy()
    assert np.max(abs(result.sum(-1)-1))<1e-7 and np.diff(result[...,:2],axis=1).min()>=-1e-8
    return result


def predict(model,encoded,config,device="cpu"):
    with torch.inference_mode():
        return np.concatenate([curves(model(*[torch.as_tensor(v[i:i+512],device=device) for v in encoded]),
                                      config["days"]) for i in range(0,len(encoded[0]),512)])


def targets(frame,days):
    grid=np.arange(days,91,days)
    times=frame.time.to_numpy()
    return np.stack((np.searchsorted(grid,times,"left"),frame.event.to_numpy(),
                     np.searchsorted(grid,times,"right")),axis=1)


def objective(logits,y):
    index,event,complete=y.T
    index=index.clamp(max=logits.shape[1]-1)
    lp=logits.float().log_softmax(-1)
    prefix=torch.nn.functional.pad(lp[...,0].cumsum(1),(1,0))
    r=torch.arange(len(y),device=y.device)
    return -torch.where(event>0,prefix[r,index]+lp[r,index,event],prefix[r,complete]).mean()
