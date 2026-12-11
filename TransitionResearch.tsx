import { useEffect, useState } from 'react'
import { Chart as Graph } from './OncoWorkspace'
type Value = string | number | null
export type Paper = {id:string;title:string;authors:string;year:number;url:string;doi:string;section:string;passage:string;limits:string}
type Metric = {accuracy:number;precision:number;recall:number;specificity:number;f1:number;threshold:number;auroc:number;auprc:number;brier:number;confusion_ipcw:number[][];observed:number;predicted:number;
 calibration:{observed:number;predicted:number}[];roc:number[][];pr:number[][]}
type Evaluation = {device:string;training_seconds:number;training:{epoch:number;loss:number;validation_loss:number}[];
 test:Record<string,Metric>;stress:Record<string,Metric>;ablation:Record<string,number>;subgroups:Record<string,Metric>}
export type System = {available:boolean;ollama:boolean;faiss:boolean;checkpoint?:string|null;data:Record<string,{patients:number;eligible:number;outcomes:Record<string,number>}>|null;
 report:Evaluation|null;baselines:Record<string,{test:Metric;stress:Metric}>|null;global_shap:Record<string,number>|null}
export type Schema={labels:Record<string,string>;categories:Record<string,string[]>;units:Record<string,string>;notice:string}
export type Prediction={curve:number[][];shap:{baseline:number;residual:number;contributions:{feature:string;value:Value;shap:number;direction:string}[]};
 explanation:{mode:string;summary:string;limits:string;evidence:Paper[];missing:string[]}}
const percent=(value:number)=> (100*value).toFixed(1)+'%'
const dec=(value:number)=>value.toFixed(3)
const count=(value:number)=>value.toLocaleString('en')
const horizonOptions=[30,60,90]

export async function api<T>(path:string,init?:RequestInit):Promise<T>{
 const r=await fetch('/api/transition/'+path,{cache:'no-store',...init})
 if(!r.ok){const err=await r.json().catch(()=>({}));throw new Error(typeof err.detail==='string'?err.detail:'Please verify the submitted fields.')}
 return r.status===204?undefined as T:r.json()
}

export function Waterfall({shap,labels}:{shap:Prediction['shap'];labels:Record<string,string>}) {
 const [focused,setFocused]=useState<string>()
 const ranked=[...shap.contributions].sort((a,b)=>Math.abs(b.shap)-Math.abs(a.shap))
 const entries=[...ranked.slice(0,7).map(r=>({key:labels[r.feature]||r.feature,value:r.shap})),
  {key:'Other inputs',value:ranked.slice(7).reduce((sum,r)=>sum+r.shap,0)}]
 let position=shap.baseline
 const bars=entries.map(entry=>{const start=position;position+=entry.value;return {...entry,start,end:position}})
 const end=position
 const min=Math.min(0,shap.baseline,...bars.map(b=>b.end))
 const max=Math.max(1,shap.baseline,...bars.map(b=>b.end))
 const x=(v:number)=>166+340*(v-min)/(max-min)
 return <figure className="scan-chart"><svg role="img" aria-label="SHAP waterfall from baseline to the day-90 prediction" viewBox="0 0 560 286">
  {[0,.25,.5,.75,1].map(v=><g key={v}><line x1={x(v)} x2={x(v)} y1="22" y2="265" stroke="#deebef"/><text x={x(v)} y="282" textAnchor="middle" fontSize="11">{percent(v)}</text></g>)}
  {bars.map((b,i)=><g key={b.key} tabIndex={0} aria-label={b.key+' '+(b.value*100).toFixed(2)+' percentage points'} onFocus={()=>setFocused(b.key)} onBlur={()=>setFocused(undefined)} onMouseEnter={()=>setFocused(b.key)} onMouseLeave={()=>setFocused(undefined)}><title>{b.key} · {percent(b.start)} to {percent(b.end)}</title><text x="4" y={37+i*27} fill="#254b5c" fontSize="12">{b.key}</text>
    <rect x={x(Math.min(b.start,b.end))} y={24+i*27} width={Math.max(1,Math.abs(x(b.end)-x(b.start)))} height="16" rx="3" opacity={focused&&focused!==b.key ? .55:1} fill={b.value>=0?'#488e9c':'#b37a84'}/>
    <text x="555" y={37+i*27} textAnchor="end" fill="#254b5c" fontSize="12">{(b.value*100).toFixed(1)} pp</text></g>)}
  <text x="4" y="253" fontSize="12" fill="#254b5c">{percent(shap.baseline)} baseline → {percent(end)} estimate</text>
 </svg></figure>
}

type OptimMetric = {accuracy:number;balanced_accuracy:number;auroc:number;auprc:number;brier:number;
 precision:number;recall:number;f1:number;ece:number;confusion_weighted:number[];calibration:number[][];
 roc?:number[][];pr?:number[][]}
type OptimReport = {available:boolean;chosen:string;experiments:(OptimMetric&{id:string;seconds?:number;peak_mib?:number;selection_brier?:number})[];
  development:OptimMetric;thresholds:Record<string,OptimMetric>;telemetry:number[][];training_id:string;training:{train_loss:number;val_loss:number}[];
  independent:Record<string,{optimized:OptimMetric;original:OptimMetric;n:number;observed_aj:number;
    differences:Record<string,{estimate:number;ci95:number[]}>}>;
  ablation:Record<string,{masked_delta:number;permuted_delta:number}>;passes_gate:boolean;deployed:boolean;
  latest?:{n:number;seed:number;original:OptimMetric;candidate:OptimMetric}}

function Optimization() {
 const [result,setResult]=useState<OptimReport>(),[error,setError]=useState(false)
 const [cohort,setCohort]=useState('fresh_primary')
 useEffect(()=>{let cancelled=false;void api<OptimReport>('optimization').then(v=>{if(!cancelled)setResult(v)})
  .catch(()=>{if(!cancelled)setError(true)});return()=>{cancelled=true}},[])
 if(error)return <p role="alert">Optimization results could not be loaded.</p>
 if(!result)return <p role="status">Loading optimization results…</p>
 if(!result.available)return <section className="card"><h2>FT-Transformer experiments</h2><p>Verified optimization results are pending. The original checkpoint remains active.</p></section>
 const independent=result.independent[cohort], selected=independent?.optimized
 const original=independent?.original
 const optuna=result.experiments.filter(e=>e.id.startsWith('E3-')).sort((a,b)=>Number(a.id.split('-').pop())-Number(b.id.split('-').pop()))
 const trainMax=Math.max(1,...result.training.flatMap(r=>[r.train_loss,r.val_loss]))
 return <>
  <section className="card"><h2>FT-Transformer optimization</h2><p>{result.experiments.length} development comparisons · selected experiment {result.chosen}</p>
   <p>The original FT-Transformer serves all fictional assessments. These archived experiments compare models on synthetic data.</p>
   <dl className="scan-data"><div><dt>Development accuracy</dt><dd>{percent(result.development.accuracy)}</dd></div>
    <div><dt>Balanced accuracy</dt><dd>{percent(result.development.balanced_accuracy)}</dd></div>
    <div><dt>Recall</dt><dd>{percent(result.development.recall)}</dd></div>
    <div><dt>Precision</dt><dd>{percent(result.development.precision)}</dd></div></dl>
  </section>
  {result.latest&&<section className="card"><h2>Final independent synthetic evaluation</h2>
    <p>{count(result.latest.n)} eligible fictional patients · seed {result.latest.seed} · development-selected thresholds</p>
    <div className="scan-table"><table><thead><tr><th>FT-Transformer</th><th>Accuracy</th><th>Recall</th><th>AUROC</th><th>Brier</th></tr></thead>
     <tbody>{([{label:'Original',metric:result.latest.original},{label:'Research ensemble',metric:result.latest.candidate}]).map(({label,metric})=>
      <tr key={label}><td>{label}</td><td>{percent(metric.accuracy)}</td><td>{percent(metric.recall)}</td><td>{dec(metric.auroc)}</td><td>{dec(metric.brier)}</td></tr>)}</tbody></table></div>
    <p>The research ensemble fell short of the 70% recall requirement and showed no improvement in mean Brier score across 30, 60 and 90 days.</p>
   </section>}
  {independent&&selected&&original&&<section className="card"><h2>Independent simulation</h2>
    <label>Simulation cohort <select value={cohort} onChange={e=>setCohort(e.target.value)}><option value="fresh_primary">Fresh primary</option><option value="fresh_shifted">Fresh shifted</option></select></label>
    <p>{count(independent.n)} eligible fictional patients · observed second-line initiation incidence {percent(independent.observed_aj)}</p>
    <div className="scan-table"><table><thead><tr><th>FT-Transformer</th><th>Accuracy</th><th>AUROC</th><th>AUPRC</th><th>Brier</th></tr></thead>
    <tbody>{[['Original',original],['Optimized',selected]].map(([label,m])=><tr key={String(label)}><td>{String(label)}</td><td>{percent((m as OptimMetric).accuracy)}</td><td>{dec((m as OptimMetric).auroc)}</td><td>{dec((m as OptimMetric).auprc)}</td><td>{dec((m as OptimMetric).brier)}</td></tr>)}</tbody></table></div>
    <p>Optimized confusion, IPCW-weighted TN / FP / FN / TP: {selected.confusion_weighted.map(v=>v.toFixed(0)).join(' / ')}</p>
    <div className="scan-grid">
     {selected.roc&&original.roc&&<div><h3>ROC</h3><Graph label="Independent simulation ROC" lines={[{name:'Original',color:'#7f9aac',x:original.roc[0],data:original.roc[1]},{name:'Optimized',color:'#147b83',x:selected.roc[0],data:selected.roc[1]}]}/></div>}
     {selected.pr&&original.pr&&<div><h3>Precision–recall</h3><Graph label="Independent simulation precision–recall" lines={[{name:'Original',color:'#7f9aac',x:original.pr[0],data:original.pr[1]},{name:'Optimized',color:'#147b83',x:selected.pr[0],data:selected.pr[1]}]}/></div>}
     <div><h3>Calibration</h3><Graph label="Independent simulation calibration" lines={[{name:'Ideal',color:'#a5bdcc',data:[0,1]},{name:'Optimized',color:'#147b83',x:selected.calibration.map(v=>v[0]),data:selected.calibration.map(v=>v[1])}]}/></div>
    </div>
   </section>}
  <div className="scan-grid">
   <section className="card"><h2>Optuna completed trials</h2><Graph label="Development optimization Brier history" max={Math.max(.12,...optuna.map(e=>e.selection_brier||0))*1.05} lines={[{name:'Mean horizon Brier',color:'#13777e',data:optuna.map(e=>e.selection_brier||0)}]}/></section>
   <section className="card"><h2>GPU utilization</h2><Graph label="GPU utilization over the optimization sweep" max={100} lines={[{name:'Board utilization %',color:'#39537b',data:result.telemetry.map(row=>row[1])}]}/></section>
   {!!result.training.length&&<section className="card"><h2>Selected member training</h2><p>{result.training_id}</p><Graph label="Optimization training curves" max={trainMax*1.1} lines={[{name:'Training loss',color:'#13777e',data:result.training.map(v=>v.train_loss)},{name:'Validation loss',color:'#39537b',data:result.training.map(v=>v.val_loss)}]}/></section>}
   <section className="card"><h2>Feature dependence</h2>{Object.entries(result.ablation).map(([k,v])=><p key={k}>{k} · masked Brier change {v.masked_delta.toFixed(5)} · permuted {v.permuted_delta.toFixed(5)}</p>)}</section>
  </div>
  <section className="card"><h2>Development experiment table</h2><div className="scan-table"><table><thead><tr><th>Experiment</th><th>Accuracy</th><th>Balanced</th><th>AUROC</th><th>AUPRC</th><th>Brier</th><th>Seconds</th></tr></thead>
   <tbody>{result.experiments.map(e=><tr key={e.id}><td>{e.id}</td><td>{percent(e.accuracy)}</td><td>{percent(e.balanced_accuracy)}</td><td>{dec(e.auroc)}</td><td>{dec(e.auprc)}</td><td>{dec(e.brier)}</td><td>{e.seconds?.toFixed(1)??'—'}</td></tr>)}</tbody></table></div></section>
 </>
}


export const settingsPages=['Model Information','Model Performance','Experiment History','Dataset Information','System Status','About']
export function Research({tab,schema}:{tab:string;schema?:Schema}){
 const [system,setSystem]=useState<System>(),[error,setError]=useState('')
 const [day,setDay]=useState(90),[dataset,setDataset]=useState<'test'|'stress'>('test')
 useEffect(()=>{
  if(!['Model Information','Model Performance','Dataset Information','System Status'].includes(tab))return
  let active=true
  void api<System>('status').then(v=>{if(active)setSystem(v)}).catch(e=>{if(active)setError(e.message)})
  return()=>{active=false}
 },[tab])
 const model=system?.report, metric=model?.[dataset][day]
 const dayControl=<div className="scan-horizons" aria-label="Prediction horizon">{horizonOptions.map(v=><button key={v} aria-pressed={day===v} onClick={()=>setDay(v)}>{v} days</button>)}</div>
 const data=system?.data
 return <>
 {error&&<p role="alert">{error}</p>}
 {tab==='Model Information'&&<section className="card"><h2>Original FT-Transformer</h2><p>The active checkpoint estimates competing outcomes in fictional metastatic breast cancer assessments. It was trained and evaluated on synthetic data and is not clinically validated.</p>{system?.checkpoint&&<p>Checkpoint SHA-256 <code className="workspace-checksum">{system.checkpoint}</code></p>}<p>Use the settings pages to inspect model performance, experiment history, dataset information and local services.</p></section>}
 {tab==='Dataset Information'&&<section className="card"><h2>Synthetic cohorts</h2>{data?Object.entries(data).map(([key,cohort])=><div key={key}><h3>{key==='primary'?'Primary simulation':'Shifted simulation'}</h3><p>{count(cohort.patients)} fictional patients · {count(cohort.eligible)} eligible assessments</p><dl className="scan-data">{Object.entries(cohort.outcomes).map(([label,value])=><div key={label}><dt>{label.replaceAll('_',' ')}</dt><dd>{count(value)}</dd></div>)}</dl></div>):<p>{error?'Dataset information unavailable.':'Loading dataset information…'}</p>}</section>}
 {tab==='System Status'&&<section className="card"><h2>Local services</h2>{system?<dl className="scan-data"><div><dt>Original FT-Transformer</dt><dd>{system.available?'Ready':'Unavailable'}</dd></div><div><dt>Qwen2.5 7B</dt><dd>{system.ollama?'Ready':'Unavailable'}</dd></div><div><dt>Literature retrieval</dt><dd>{system.faiss?'FAISS configured':'Lexical fallback'}</dd></div></dl>:<p>{error?'Service status unavailable.':'Checking local services…'}</p>}</section>}
 {tab==='About'&&<section className="card"><h2>OncoTransition AI</h2><p>Review clinical documents and explore published evidence locally. Clinical assessments remain unscored. Fictional predictions are for synthetic research only.</p></section>}
   {tab==='Model Performance'&&<>{model&&metric?<>
    <section className="card"><h2>Synthetic evaluation</h2><p>{model.device} · {Math.round(model.training_seconds)} s · Synthetic metrics only</p>
     <div className="scan-actions"><label>Evaluation cohort <select value={dataset} onChange={e=>setDataset(e.target.value as 'test'|'stress')}><option value="test">Archived synthetic test split</option><option value="stress">Archived shifted simulation</option></select></label></div>
     {dayControl}<dl className="scan-data">{([['Accuracy','accuracy'],['Precision','precision'],['Recall','recall'],['Specificity','specificity'],['F1','f1'],['AUROC','auroc'],['AUPRC','auprc'],['Brier','brier']] as const).map(([label,k])=><div key={k}><dt>{label}</dt><dd>{dec(metric[k])}</dd></div>)}
      <div><dt>Observed vs predicted</dt><dd>{percent(metric.observed)} / {percent(metric.predicted)}</dd></div></dl>
     <details className="onco-confusion"><summary>Confusion matrix · threshold {dec(metric.threshold)}</summary><table><thead><tr><th>Observed / predicted</th><th>Negative</th><th>Positive</th></tr></thead><tbody>{metric.confusion_ipcw.map((row,i)=><tr key={i}><th>{i?'Positive':'Negative'}</th>{row.map((v,j)=><td key={j} style={{background:j===i?'#dcebfa':'#f5f8fc'}}>{count(Math.round(v))}</td>)}</tr>)}</tbody></table><small>Censoring-weighted counts</small></details></section>
    <div className="scan-grid"><section className="card"><h2>Training and validation loss</h2><Graph label="Training and validation loss" max={Math.max(...model.training.flatMap(v=>[v.loss,v.validation_loss]))*1.1} lines={[{name:'Training',color:'#13777e',data:model.training.map(v=>v.loss)},{name:'Validation',color:'#39537b',data:model.training.map(v=>v.validation_loss)}]}/></section>
     <section className="card"><h2>Calibration at {day} days</h2><Graph label="Calibration of synthetic outcomes" lines={[{name:'Ideal',color:'#a7bac6',data:[0,1]},{name:'Observed by predicted bin',color:'#13777e',x:metric.calibration.map(v=>v.predicted),data:metric.calibration.map(v=>v.observed)}]}/></section>
     <section className="card"><h2>ROC</h2><Graph label="Receiver operating characteristic" lines={[{name:'FT-Transformer',color:'#13777e',x:metric.roc[0],data:metric.roc[1]}]}/></section>
     <section className="card"><h2>Precision–recall</h2><Graph label="Precision recall curve" lines={[{name:'FT-Transformer',color:'#39537b',x:metric.pr[0],data:metric.pr[1]}]}/></section></div>
    <section className="card"><h2>90-day model comparison</h2><div className="scan-table"><table><thead><tr><th>Model</th><th>AUROC</th><th>AUPRC</th><th>Brier</th></tr></thead><tbody>
     <tr><td>FT-Transformer</td><td>{dec(model[dataset][90].auroc)}</td><td>{dec(model[dataset][90].auprc)}</td><td>{dec(model[dataset][90].brier)}</td></tr>
     {Object.entries(system?.baselines||{}).map(([k,v])=><tr key={k}><td>{k}</td><td>{dec(v[dataset].auroc)}</td><td>{dec(v[dataset].auprc)}</td><td>{dec(v[dataset].brier)}</td></tr>)}</tbody></table></div></section>
    <div className="scan-grid"><section className="card"><h2>Feature masking</h2>{Object.entries(model.ablation).map(([k,v])=><p key={k}>{schema?.labels[k]} · Brier change {v.toFixed(4)}</p>)}</section>
     <section className="card"><h2>Subgroups</h2>{Object.entries(model.subgroups).map(([k,v])=><p key={k}>{k} · AUROC {dec(v.auroc)} · Brier {dec(v.brier)}</p>)}</section></div>
    {!!system?.global_shap&&<section className="card"><h2>Global SHAP</h2>{Object.entries(system.global_shap).sort((a,b)=>b[1]-a[1]).slice(0,8).map(([k,v])=><p key={k}>{schema?.labels[k]} · mean absolute contribution {(v*100).toFixed(2)} pp</p>)}</section>}
   </>:<p>Verified synthetic evaluation is unavailable.</p>}</>}
   {tab==='Experiment History'&&<Optimization/>}
 </>
}
